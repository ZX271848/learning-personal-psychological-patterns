"""PMData retrospective association on source-export calendar dates.

The effective report date indexes the reported state, not verified submission time.
Same-date joins follow an explicit published research convention; they do not
establish a common personal timezone, instantaneous state or future prediction.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .data import (WEARABLE_DAILY_FIELDS, WEARABLE_HOURLY_FIELDS,
                   clean_observation, _sensor_number)


PMDATA_PROTOCOL_VERSION = "pmdata-source-export-calendar-day-20260919-v2"
PMDATA_CONTEXT = (
    "PMData adults; occupation and individual timezone unknown. This is an offline "
    "retrospective same-source-export-calendar-day association/classification study. "
    "The stress item asks 'How stressed are you?' without a stated recall interval. "
    "Its effective UTC export date D denotes the date to which the report applies, "
    "not verified submission time or an all-day average. Inputs are full sensor "
    "archive day D and its preceding seven calendar days. Device sleep is assigned "
    "by its source dateOfSleep, including overnight events. This same-export-date "
    "join follows the CHIL 2025 stress baseline's research convention, not verified "
    "individual time-zone alignment. Offset-free device timestamps need not be local "
    "time; different streams can use different clock conventions. Hour bins denote "
    "export-clock hours, not confirmed local morning/evening. Do not infer that "
    "full-day inputs preceded the reported state, were available at report time, "
    "or forecast future stress. "
    "stress_intensity=6-original stress on the 1-5 scale: higher means more stress. "
    "Available inputs describe device-recorded activity, heart rate and sleep. "
    "Missing device records are unknown, not inactivity. Labels and previous "
    "questionnaire scores are never feature inputs."
)


def pmdata_protocol(band=0.5, history_days=7):
    band = float(band)
    if not math.isfinite(band) or not 0 < band <= 4:
        raise ValueError("PMData band must be in (0, 4] on its 1-5 scale; SENTIP band 5 is invalid")
    if not isinstance(history_days, int) or isinstance(history_days, bool) or history_days != 7:
        raise ValueError("this PMData protocol uses exactly seven previous valid target days and sensor history days")
    result = {
        "version": PMDATA_PROTOCOL_VERSION, "study": "retrospective_same_source_export_calendar_day_association",
        "target": "stress_intensity", "transform": "6 - original stress (1 high stress, 5 relaxed)",
        "target_recall_interval": "unspecified by the released item",
        "report_timestamp": "effective_time_frame UTC export date identifies the report's effective day; not submitted_at or available_at",
        "sensor_timestamp": "use source export calendar date; offset-free timestamps are not proven local time",
        "calendar_lag_days": 0, "history_calendar_days": 7,
        "input_window": "full source-export day D plus D-7 through D-1; retrospective association, not temporal precedence",
        "hour_interpretation": "export-clock hour; local morning/evening and cross-stream clock synchronization unverified",
        "sleep_assignment": "source dateOfSleep (prepared sleep-events.date); no shift by startTime or endTime",
        "window_basis": "CHIL 2025 author baseline same participant_id/date join; research convention, not a personal timezone guarantee",
        "window_source": "https://github.com/comp-well-org/clip-stress-detection/blob/47ab889b5f804c82aaa3adff338008e38ecc75b0/pmdata.py#L458-L462",
        "forecast_claim": False, "instantaneous_state_claim": False,
        "target_reference": "median of previous seven valid, unambiguous UTC-day scores, excluding current day",
        "target_band": band, "clinical_threshold": False,
        "duplicate_reports": "same valid value on UTC day collapses; conflicting valid values exclude that day",
        "sensor_missingness": "retain missing days explicitly; no imputation to zero",
        "split": "first seven valid report days baseline; last H heldout, preceding V validation, rest discovery",
        "default_split_sizes": "V=H=max(14,floor(0.2*N)); N is labeled days after the seven baseline days",
    }
    result["fingerprint"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def _rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("PMData JSONL rows must be objects")
                yield row


def _calendar(value):
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError):
        return None


def _effective_day(value):
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            return None
        return stamp.astimezone(timezone.utc).date().isoformat()
    except (AttributeError, TypeError, ValueError):
        return None


def _merged_measurements(rows, fields):
    result, conflicts = {}, []
    for key in fields:
        values = {_sensor_number(row.get("measurements", {}).get(key)) for row in rows}
        valid = values - {None}
        result[key] = next(iter(valid)) if len(valid) == 1 else None
        if len(valid) > 1:
            conflicts.append(key)
    return result, conflicts


def _sensor_days(root, participant):
    folder = root / participant
    daily, hourly, sleeps = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in _rows(folder / "sensors-daily.jsonl"):
        if row.get("participant") != participant:
            raise ValueError("PMData sensor participant mismatch")
        day = _calendar(row.get("date"))
        if day is not None:
            daily[day].append(row)
    for row in _rows(folder / "sensors-hourly.jsonl"):
        if row.get("participant") != participant:
            raise ValueError("PMData sensor participant mismatch")
        day, hour = _calendar(row.get("date")), row.get("hour")
        if day is not None and isinstance(hour, int) and not isinstance(hour, bool) and 0 <= hour < 24:
            hourly[(day, hour)].append(row)
    for row in _rows(folder / "sleep-events.jsonl"):
        if row.get("participant") != participant:
            raise ValueError("PMData sleep participant mismatch")
        try:
            start, end = (datetime.fromisoformat(row[key]) for key in ("startTime", "endTime"))
            if start >= end:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        # Preparation preserves Fitbit dateOfSleep as row.date. An overnight
        # event belongs to that archive day, regardless of its start/end dates.
        day = _calendar(row.get("date"))
        if day is not None:
            sleeps[day].append(row)
    return daily, hourly, sleeps


def _observation(day, sources):
    daily, hourly, sleeps = sources
    measurements, conflicts = _merged_measurements(daily.get(day, []), WEARABLE_DAILY_FIELDS)
    series = {key: [None] * 24 for key in WEARABLE_HOURLY_FIELDS}
    hours, hourly_conflicts = [], []
    for hour in range(24):
        rows = hourly.get((day, hour), [])
        if rows:
            hours.append(hour)
        values, bad = _merged_measurements(rows, WEARABLE_HOURLY_FIELDS)
        hourly_conflicts.extend({"hour": hour, "field": key} for key in bad)
        for key, value in values.items():
            series[key][hour] = value
    events, seen = [], set()
    for row in sleeps.get(day, []):
        event = dict(row, dateOfSleep=day)
        safe = clean_observation({"wearable": {"sleep_events": [event]}})["wearable"]["sleep_events"][0]
        identity = json.dumps(safe, sort_keys=True)
        if identity not in seen:
            events.append(safe)
            seen.add(identity)
    return clean_observation({
        "date": day, "weekday": date.fromisoformat(day).weekday(),
        "wearable": {"measurements": measurements, "hourly": series, "sleep_events": events},
        "quality": {
            "source": "PMData Fitbit measurements", "dataset": "PMData",
            "temporal_protocol": PMDATA_PROTOCOL_VERSION, "calendar_lag_days": 0,
            "daily_record_present": bool(daily.get(day)), "hourly_observed_hours": hours,
            "missing_daily_fields": [key for key, value in measurements.items() if value is None],
            "daily_duplicate_rows": max(0, len(daily.get(day, [])) - 1),
            "daily_conflicting_fields": conflicts, "hourly_conflicting_fields": hourly_conflicts,
            "sleep_events_recorded": len(events),
            "sleep_coverage": "no event is not confirmed no sleep; selected by source dateOfSleep, without temporal shifting",
            "sensor_available": bool(daily.get(day) or hours or events),
            "association_only": True, "time_zone_known": False, "measurement_availability_known": False,
            "clock_interpretation": "source export clock; hour bins are not verified local dayparts or aligned across streams",
            "input_window": "whole archived day; no precedence relative to the reported state is established",
            "zero_meaning": "recorded zero is zero; null or absent record is missing, not inactivity",
        }})


def load_pmdata_cases(prepared_root, target="stress_intensity", band=0.5, history_days=7, participants=None, audit=None):
    """Return participant -> cases, keeping target reports outside observations.

    The first seven valid unambiguous report days are reference-only, independently
    of sensor coverage. Later missing sensor days remain explicit missing cases.
    Same-date multiple equal valid answers count once; conflicting days count zero.
    """
    protocol = pmdata_protocol(band, history_days)
    if target != "stress_intensity":
        raise ValueError("PMData adapter currently supports only stress_intensity")
    root = Path(prepared_root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("dataset") != "PMData":
        raise ValueError("expected PMData prepared manifest")
    available = set(manifest.get("participants", {}))
    selected = sorted(available if participants is None else set(participants))
    if not selected or not set(selected) <= available or any(not re.fullmatch(r"p\d{2}", p) for p in selected):
        raise ValueError("unknown or invalid PMData participant selection")
    reports = {p: defaultdict(list) for p in selected}
    invalid = Counter()
    for row in _rows(root / "outcomes" / "wellness.jsonl"):
        p = row.get("participant")
        if p not in reports:
            continue
        day = _effective_day(row.get("timestamp"))
        raw = (row.get("raw") or {}).get("stress")
        original = _sensor_number(raw)
        if day is None or original not in (1, 2, 3, 4, 5):
            invalid[p] += 1
            continue
        value = 6 - original
        prepared = row.get("stress_intensity")
        if prepared is not None and prepared != value:
            raise ValueError("PMData prepared stress transform does not match original item")
        reports[p][day].append(value)
    groups, availability = {}, {}
    for p in selected:
        sources = _sensor_days(root, p)
        prior, cases, observation_cache = [], [], {}
        for day, values in sorted(reports[p].items()):
            if len(set(values)) != 1:
                continue
            value = values[0]
            sensor_day = date.fromisoformat(day)
            observation_days = [(sensor_day - timedelta(days=i)).isoformat() for i in range(history_days, -1, -1)]
            for d in observation_days:
                if d not in observation_cache:
                    observation_cache[d] = _observation(d, sources)
            obs = dict(observation_cache[observation_days[-1]])
            obs["history"] = [observation_cache[d] for d in observation_days[:-1]]
            obs = clean_observation(obs)
            label = None
            if len(prior) >= history_days:
                reference = statistics.median(prior[-history_days:])
                label = "up" if value >= reference + protocol["target_band"] else "down" if value <= reference - protocol["target_band"] else "flat"
            cases.append({"id": f"pmdata:{p}:{day}:{target}", "participant": p, "date": day,
                          "observation": obs, "label": label,
                          "source_quality": {"same_day_valid_reports": len(values),
                                             "duplicate_policy": "equal values collapsed; conflicting days excluded"}})
            prior.append(value)
        groups[p] = cases
        availability[p] = {
            "invalid_or_unstamped_reports": invalid[p],
            "excluded_conflicting_report_days": sum(len(set(v)) > 1 for v in reports[p].values()),
            "collapsed_extra_equal_reports": sum(len(v) - 1 for v in reports[p].values() if len(set(v)) == 1),
            "retained_valid_report_days": len(cases),
        }
    if audit is not None:
        audit.update({"protocol": protocol, "availability": availability})
    return groups


def split_pmdata_cases(cases, baseline_days=7, validation_days=None, holdout_days=None):
    """Chronological, coverage-only split; no label-balance selection or reshuffle."""
    if baseline_days != 7:
        raise ValueError("PMData baseline must match its seven-report label reference")
    ordered = sorted(cases, key=lambda c: c["date"])
    if len({c["date"] for c in ordered}) != len(ordered) or len({c["participant"] for c in ordered}) != 1:
        raise ValueError("PMData split requires unique dates from one participant")
    if any(c.get("label") is not None for c in ordered[:7]) or any(c.get("label") not in {"up", "down", "flat"} for c in ordered[7:]):
        raise ValueError("PMData baseline/labels do not follow the frozen seven-day reference")
    labeled = ordered[7:]
    default = max(14, len(labeled) // 5)
    v = default if validation_days is None else validation_days
    h = default if holdout_days is None else holdout_days
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in (v, h)):
        raise ValueError("PMData validation/holdout sizes must be positive integers")
    if len(labeled) - v - h < 1:
        raise ValueError("not enough PMData dates for baseline, discovery, validation and holdout")
    discovery, validation, holdout = labeled[:-(v + h)], labeled[-(v + h):-h], labeled[-h:]
    return {"baseline": ordered[:7], "discovery": discovery, "validation": validation,
            "learning": discovery + validation, "holdout": holdout}


def summarize_pmdata_cases(groups):
    """Coverage counts only: no target values, labels or heldout distribution."""
    return {"dataset": "PMData", "protocol": PMDATA_PROTOCOL_VERSION,
            "participants": {p: {"valid_report_days": len(cases), "labeled_days": sum(c["label"] is not None for c in cases),
                                  "missing_main_sensor_days": sum(not c["observation"]["quality"]["sensor_available"] for c in cases),
                                  "collapsed_extra_equal_reports": sum(c["source_quality"]["same_day_valid_reports"] - 1 for c in cases)}
                             for p, cases in groups.items()},
            "association_only": True, "timezone_inferred": False}
