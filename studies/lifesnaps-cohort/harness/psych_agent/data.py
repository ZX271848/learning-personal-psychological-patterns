"""Local SENTIP observations and chronological, target-blind feature inputs.

Hourly foreground increments are not sessions. Unrecorded hours are represented
as zero only for arithmetic, with missingness stated separately. They must never
be interpreted as confirmed phone inactivity. Steps and diary sleep are excluded.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


OBSERVATION_KEYS = ("date", "weekday", "hours", "apps", "app_hours", "total_minutes",
                    "observed_hours", "history", "quality", "wearable")
OUTCOME_KEYS = {"label", "labels", "target", "targets", "target_value", "actual", "actual_label",
                "outcome", "outcomes", "evidence_refs", "training_feedback", "stress", "happiness",
                "loneliness", "bonding", "overwhelmed", "socialsupport", "sleep", "diary",
                "stress_intensity", "mood_valence", "raw"}

# Device measurements have their own schema. Never copy arbitrary nested fields
# from a wearable payload: self-reports and derived stress scores are not sensors.
WEARABLE_DAILY_FIELDS = (                                          # LifeSnaps daily Fitbit fields (no self-report, no stress score)
    "steps", "calories", "distance", "bpm", "resting_hr", "sedentary_minutes", "lightly_active_minutes",
    "moderately_active_minutes", "very_active_minutes", "minutes_in_default_zone_1", "minutes_in_default_zone_2",
    "minutes_in_default_zone_3", "minutes_below_default_zone_1", "minutesAsleep", "minutesAwake", "minutesToFallAsleep",
    "minutesAfterWakeup", "sleep_duration", "sleep_efficiency", "sleep_deep_ratio", "sleep_light_ratio", "sleep_rem_ratio",
    "sleep_wake_ratio", "rmssd", "nremhr", "full_sleep_breathing_rate", "spo2", "nightly_temperature",
    "daily_temperature_variation", "scl_avg")
WEARABLE_HOURLY_FIELDS = ("steps", "calories", "distance", "bpm", "temperature", "scl_avg")   # hourly zone fields repeat the daily total: left out
SIGNED_FIELDS = {"daily_temperature_variation", "temperature"}                             # deviations, legitimately negative
WEARABLE_SLEEP_NUMERIC_FIELDS = (
    "duration", "minutesAsleep", "minutesAwake", "timeInBed", "efficiency")


def _sensor_number(value):
    value = None if isinstance(value, bool) else _number(value)
    return value if value is not None and value >= 0 else None


def _sensor_value(name, value):
    """A device value for a named field: deviations may be negative, every other field may not."""
    if name in SIGNED_FIELDS:
        return None if isinstance(value, bool) else _number(value)
    return _sensor_number(value)


def _clean_wearable(value):
    if not isinstance(value, dict):
        raise ValueError("wearable must be a dictionary")
    daily = value.get("measurements", {})
    hourly = value.get("hourly", {})
    if not isinstance(daily, dict) or not isinstance(hourly, dict):
        raise ValueError("wearable measurements and hourly must be dictionaries")
    result = {"measurements": {k: _sensor_value(k, daily[k]) for k in WEARABLE_DAILY_FIELDS if k in daily},
              "hourly": {}, "sleep_events": []}
    for key in WEARABLE_HOURLY_FIELDS:
        if key in hourly:
            values = hourly[key]
            if not isinstance(values, list) or len(values) != 24:
                raise ValueError("wearable hourly series must contain 24 values")
            result["hourly"][key] = [_sensor_value(key, v) for v in values]
    for event in value.get("sleep_events", []):
        if not isinstance(event, dict):
            raise ValueError("wearable sleep event must be a dictionary")
        clean = {k: str(event[k]) for k in ("dateOfSleep", "startTime", "endTime", "type") if k in event and event[k] is not None}
        clean.update({k: _sensor_number(event[k]) for k in WEARABLE_SLEEP_NUMERIC_FIELDS if k in event})
        stages = event.get("stages", {})
        clean["stages"] = {k: {name: _sensor_number(stages[k][name]) for name in ("count", "minutes")
                              if name in stages[k]}
                           for k in ("wake", "light", "deep", "rem", "asleep", "restless", "awake")
                           if k in stages and isinstance(stages[k], dict)}
        result["sleep_events"].append(clean)
    return result


def _clean_quality(value):
    if isinstance(value, dict):
        return {key: _clean_quality(item) for key, item in value.items()
                if str(key).lower() not in OUTCOME_KEYS and not str(key).lower().startswith("mood_")}
    if isinstance(value, list):
        return [_clean_quality(item) for item in value]
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def clean_observation(observation):
    """One shared allow-list, including recursive history, strips outcome fields."""
    if not isinstance(observation, dict):
        raise ValueError("observation must be a dictionary")
    result = {k: observation[k] for k in OBSERVATION_KEYS
              if k in observation and k != "history"}
    if "quality" in result:
        result["quality"] = _clean_quality(result["quality"])
    if "wearable" in result:
        result["wearable"] = _clean_wearable(result["wearable"])
    result["history"] = [clean_observation(h) for h in observation.get("history", [])]
    # JSON roundtrip gives the worker plain data rather than arbitrary Python objects.
    return json.loads(json.dumps(result, allow_nan=False))


def _day_observation(day, rows, history):
    hours = [0.0] * 24
    apps = defaultdict(float)
    app_hours = defaultdict(lambda: [0.0] * 24)
    seen_hours = set()
    keys = Counter()
    valid = invalid = 0
    for row in rows:
        try:
            hour = int(row["hour"])
            milliseconds = _number(row["foreground_ms"])
            package = str(row["package"])
            if not (0 <= hour < 24) or milliseconds is None or milliseconds < 0:
                raise ValueError("invalid foreground row")
            minutes = milliseconds / 60000.0
            hours[hour] += minutes
            apps[package] += minutes
            app_hours[package][hour] += minutes
            seen_hours.add(hour)
            keys[(hour, package)] += 1
            valid += 1
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid += 1
    previous = [{k: v for k, v in item.items() if k != "history"} for item in history]
    return {
        "date": day,
        "weekday": date.fromisoformat(day).weekday(),
        "hours": hours,
        "apps": dict(sorted(apps.items())),
        "app_hours": dict(sorted(app_hours.items())),
        "total_minutes": sum(hours) if valid else None,
        "observed_hours": sorted(seen_hours),
        "history": previous,
        "quality": {
            "source": "SENTIP Android foreground increments; hourly aggregation",
            "valid_rows": valid,
            "invalid_rows": invalid,
            "no_record_hours": [h for h in range(24) if h not in seen_hours],
            "zero_fill_meaning": "no record is not confirmed zero use; sensor coverage unknown",
            "hours_over_60_minutes": [h for h, value in enumerate(hours) if value > 60],
            "repeated_app_hour_keys": sum(n > 1 for n in keys.values()),
            "sessions_or_switches_observed": False,
            "questionnaire_time_known": False,
            "association_only": True,
            "steps_excluded": "calendar and units unresolved",
            "history_calendar_span_days": (
                (date.fromisoformat(day) - date.fromisoformat(previous[0]["date"])).days
                if previous else 0),
        },
    }


def load_cases(path, target="stress", band=5.0, history_days=7, provenance_path=None):
    """Return participant -> chronological cases; never expose diary in observation.

    For each observed day, compare its target with the median of the preceding
    ``history_days`` finite target observations. >= median+band is up; <= median-band
    is down; the interior is flat. No current/future target enters the reference.
    The initial history period has null labels. Band 5 is an explicit provisional
    scale choice, not an established clinical threshold.
    """
    band = float(band)
    if not math.isfinite(band) or band <= 0:
        raise ValueError("band must be a finite positive value")
    if history_days < 1:
        raise ValueError("history_days must be positive")
    path = Path(path)
    if provenance_path is not None:
        provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8-sig"))
        if (provenance.get("dataset") != "SENTIP" or not provenance.get("verified")
                or provenance.get("selected_sha256") != file_sha256(path)):
            raise ValueError("SENTIP provenance missing, unverified or does not match extract")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    result = {}
    for participant, source in sorted(raw.items()):
        app_days, diary_days = source.get("apps", {}), source.get("diary", {})
        days = sorted(set(app_days) | set(diary_days))
        cases, observations, prior_targets = [], [], []
        for day in days:
            observation = _day_observation(day, app_days.get(day, []), observations[-history_days:])
            value = _number(diary_days.get(day, {}).get(target))
            label = None
            if value is not None and len(prior_targets) >= history_days:
                reference = statistics.median(prior_targets[-history_days:])
                label = "up" if value >= reference + band else "down" if value <= reference - band else "flat"
            cases.append({"id": f"{participant}:{day}:{target}", "participant": participant,
                          "date": day, "observation": observation, "label": label})
            observations.append(observation)
            if value is not None:
                prior_targets.append(value)
        result[participant] = cases
    return result


def split_cases(cases, baseline_days=7, learning_days=35, holdout_days=21, discovery_days=21):
    """Availability-only chronological split. Feedback may use discovery/validation.

    Holdout is for the frozen final model. Its rolling references can include earlier
    target answers under the same sequential daily protocol, never future answers.
    """
    if min(baseline_days, learning_days, holdout_days, discovery_days) < 1:
        raise ValueError("split sizes must be positive")
    if discovery_days >= learning_days:
        raise ValueError("learning period must include a validation period")
    total = baseline_days + learning_days + holdout_days
    if len(cases) < total:
        raise ValueError(f"need {total} observed dates; received {len(cases)}")
    ordered = sorted(cases, key=lambda c: c["date"])
    if len({c["date"] for c in ordered}) != len(ordered):
        raise ValueError("duplicate case dates")
    if len({c["participant"] for c in ordered}) != 1:
        raise ValueError("split requires one participant")
    learning = ordered[baseline_days:baseline_days + learning_days]
    return {"baseline": ordered[:baseline_days], "learning": learning,
            "discovery": learning[:discovery_days], "validation": learning[discovery_days:],
            "holdout": ordered[baseline_days + learning_days:total]}


def summarize_cases(groups):
    """Only aggregate counts; suitable for logs that must not print source rows."""
    cases = [c for group in groups.values() for c in group]
    return {"participants": len(groups), "cases": len(cases),
            "labels": dict(Counter(c["label"] or "unavailable" for c in cases)),
            "invalid_app_rows": sum(c["observation"]["quality"]["invalid_rows"] for c in cases),
            "days_without_app_records": sum(not c["observation"]["quality"]["valid_rows"] for c in cases),
            "same_day_association_only": True, "steps_used": False,
            "band_status": "provisional; questionnaire scale and sensitivity not established"}


def verify_sentip_provenance(selected_path, mapping_path, source_root):
    """Compare every selected app row/diary value against named SENTIP sources.

    Uses the existing trusted local workbook reader, not its feature or label logic.
    Returns only aliases/counts/hashes. Source IDs remain in local private inputs.
    No STABLE source is read; steps in the old extract are deliberately not verified.
    """
    import csv
    import importlib.util
    source_root = Path(source_root).resolve()
    module_path = source_root / "single_target_signedmi_prototype_20260325" / "data_utils.py"
    spec = importlib.util.spec_from_file_location("sentip_source_reader", module_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    app_path = source_root / "sentip_android_appstats_increments.xlsx"
    diary_path = source_root / "diary_sentip.zimu3.xlsx"
    if reader.APP_XLSX.resolve() != app_path or reader.DIARY_XLSX.resolve() != diary_path:
        raise ValueError("legacy reader does not point exclusively to expected SENTIP sources")
    selected = json.loads(Path(selected_path).read_text(encoding="utf-8-sig"))
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8-sig"))
    if set(selected) != set(mapping):
        raise ValueError("participant alias mapping does not match selected extract")
    lookup = {str(value["source_id"]): alias for alias, value in mapping.items()}
    dates = {alias: set(value["dates"]) for alias, value in mapping.items()}
    found_apps = {alias: defaultdict(list) for alias in selected}
    rows = reader.iter_sheet_rows(app_path)
    for row in csv.DictReader(row[0] for row in rows if row and row[0]):
        alias = lookup.get(str(row.get("userid")))
        if alias is not None and row.get("date") in dates[alias]:
            found_apps[alias][row["date"]].append(row)
    found_diary = {alias: {} for alias in selected}
    rows = reader.iter_sheet_rows(diary_path)
    headers = next(rows)
    for row in rows:
        item = dict(zip(headers, row))
        alias = lookup.get(str(item.get("user_code")))
        if alias is None:
            continue
        day = reader.excel_date_to_iso(item["entry_date"])
        if day in dates[alias]:
            found_diary[alias][day] = {key: float(item[key]) for key in reader.ALL_TARGETS
                                      if item.get(key, "") != ""}
    for alias, source in selected.items():
        if dict(found_apps[alias]) != source["apps"] or found_diary[alias] != source["diary"]:
            raise ValueError(f"SENTIP source comparison failed for alias {alias}")
    return {
        "dataset": "SENTIP", "population": "pregnant mothers; employment unknown",
        "verified": True, "verification": "all selected app rows and all diary target values equal source extraction",
        "selected_sha256": file_sha256(selected_path), "mapping_sha256": file_sha256(mapping_path),
        "sources": [{"filename": p.name, "sha256": file_sha256(p)} for p in (app_path, diary_path)],
        "reader_sha256": file_sha256(module_path),
        "participants": {alias: {"app_days": len(source["apps"]), "diary_days": len(source["diary"])}
                         for alias, source in selected.items()},
        "steps": "not verified and never loaded into observations", "stable_used": False,
    }
