"""LifeSnaps for the cohort study: a daily label summarizing the day's mood check-ins (chosen by PSY_TARGET, see
targets.py) and an observation of the same calendar day's Fitbit data (daily scalars, 24-bin hourly series) with
the seven previous calendar days as history. No outcome is ever inserted into an observation.
"""
from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path

from .data import WEARABLE_DAILY_FIELDS, WEARABLE_HOURLY_FIELDS, clean_observation, _sensor_value

from targets import TARGET, NAME as TARGET_NAME, day_label  # noqa: E402  (the harness directory is on sys.path)

VERSION = "lifesnaps-daily-v1"


def protocol():
    return {
        "version": VERSION, "target": TARGET_NAME, "classes": TARGET["classes"],
        "meaning": TARGET["scale"],
        "task": "retrospective same-calendar-day association, NOT future or check-in-time prediction",
        "input_window": "full day D and previous 7 calendar sensor days; no check-in history",
        "time_semantics": "local calendar date of the check-in timestamp and of the Fitbit daily row; check-ins happen at "
                          "various hours (median 15:00), so day D's sensors include hours after some check-ins",
    }


def _rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sensor_days(root, participant):
    daily = {r["date"]: r["measurements"] for r in _rows(Path(root) / participant / "sensors-daily.jsonl")}
    hourly = defaultdict(dict)
    for r in _rows(Path(root) / participant / "sensors-hourly.jsonl"):
        hourly[r["date"]][int(r["hour"])] = r["measurements"]
    return daily, hourly


def _observation(day, daily, hourly):
    measurements = daily.get(day)
    hours = hourly.get(day, {})
    series = {name: [_sensor_value(name, (hours.get(h) or {}).get(name)) for h in range(24)] for name in WEARABLE_HOURLY_FIELDS}
    observed = sorted(h for h in range(24) if hours.get(h))
    return {
        "date": day, "weekday": date.fromisoformat(day).weekday(),
        "quality": {"dataset": "LifeSnaps", "daily_record_present": measurements is not None, "hourly_observed_hours": observed,
                    "temporal_protocol": VERSION,
                    "clock_interpretation": "local Fitbit day; hour bins are the source's hours",
                    "zero_meaning": "recorded zero is zero; null or absent record is missing, not inactivity"},
        "wearable": {"measurements": {k: _sensor_value(k, (measurements or {}).get(k)) for k in WEARABLE_DAILY_FIELDS},
                     "hourly": series, "sleep_events": []},
    }


def load_cases(root, participant):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if participant not in manifest.get("participants", {}):
        raise ValueError("Unknown participant")
    answers = defaultdict(list)
    for row in _rows(root / "outcomes" / "ema.jsonl"):
        if row.get("participant") == participant and row.get("mood_answered") and row.get("timestamp"):
            answers[str(row["timestamp"])[:10]].append(row.get("mood_category"))
    daily, hourly = _sensor_days(root, participant)
    cache, cases = {}, []
    for day, categories in sorted(answers.items()):
        if day not in daily:
            continue                            # a check-in day without the device's daily row is not used
        label = day_label(categories)
        if label is None:
            continue
        days = [(date.fromisoformat(day) - timedelta(days=i)).isoformat() for i in range(7, -1, -1)]
        for d in days:
            if d not in cache:
                cache[d] = _observation(d, daily, hourly)
        observation = clean_observation({**cache[day], "history": [cache[d] for d in days[:-1]]})
        cases.append({"id": f"{participant}:{day}:{TARGET_NAME}", "date": day, "participant": participant,
                      "observation": observation, "label": label})
    return {"train": cases, "validation": [], "test": []}   # the cohort study splits each person's days itself


def field_catalog():
    """Questions to investigate, not assertions of independent predictive value."""
    fields = []

    def add(path, shape, unit, idea, limit):
        fields.append(dict(path=path, shape=shape, unit=unit, research_question=idea, interpretation_limit=limit))
    add("date", "YYYY-MM-DD", "local calendar date", "Does season or a recurring calendar context distinguish states?",
        "Month is a proxy, not measured weather. Exact dates must not memorize labels.")
    add("weekday", "integer 0 Monday .. 6 Sunday", "day of week", "Does a weekly routine distinguish states?",
        "Occupation and individual schedule are unknown.")
    units = {"steps": "steps", "calories": "kcal (device estimate)", "distance": "metres (device estimate)", "bpm": "beats per minute (mean)",
             "resting_hr": "bpm (device estimate)", "sedentary_minutes": "minutes", "lightly_active_minutes": "minutes",
             "moderately_active_minutes": "minutes", "very_active_minutes": "minutes", "minutes_in_default_zone_1": "minutes",
             "minutes_in_default_zone_2": "minutes", "minutes_in_default_zone_3": "minutes", "minutes_below_default_zone_1": "minutes",
             "minutesAsleep": "minutes", "minutesAwake": "minutes", "minutesToFallAsleep": "minutes", "minutesAfterWakeup": "minutes",
             "sleep_duration": "milliseconds", "sleep_efficiency": "percent", "sleep_deep_ratio": "ratio to the person's 30-day deep-sleep average (source)",
             "sleep_light_ratio": "ratio to the 30-day light-sleep average (source)", "sleep_rem_ratio": "ratio to the 30-day REM average (source)",
             "sleep_wake_ratio": "ratio to the 30-day wake average (source)", "rmssd": "ms (heart-rate variability during sleep)",
             "nremhr": "bpm during non-REM sleep", "full_sleep_breathing_rate": "breaths per minute", "spo2": "percent",
             "nightly_temperature": "degrees C (skin, nightly)", "daily_temperature_variation": "degrees C, may be negative",
             "scl_avg": "skin conductance level (on-demand EDA scan)", "temperature": "degrees C deviation, may be negative"}
    for name in WEARABLE_DAILY_FIELDS:
        sleep = name.startswith(("minutes", "sleep_")) and name in units and ("sleep" in name or name in ("minutesAsleep", "minutesAwake", "minutesToFallAsleep", "minutesAfterWakeup"))
        add(f"wearable.measurements.{name}", "number|null", units.get(name, "device units"),
            "Which aspect of the day's or night's recorded behaviour or physiology distinguishes states?",
            ("Sleep fields describe the sleep the source assigns to this date (the night ending on it). " if sleep else "")
            + "Device estimate; null is unknown, not zero; correlated fields do not establish independent mechanisms.")
    for name in WEARABLE_HOURLY_FIELDS:
        add(f"wearable.hourly.{name}", "24 numbers|null, index = hour", units.get(name, "device units"),
            "Does the organization of the day distinguish states?", "Hour bins are the source's local hours; missing is unknown.")
    add("wearable.sleep_events", "always an empty list here", "-", "-", "LifeSnaps sleep is given as daily summary fields above.")
    add("quality", "object of coverage/provenance", "metadata", "Can the measurement be interpreted at all?",
        "Metadata are not psychological predictors; missingness can reflect device use.")
    add("history", "7 observations in chronological order D-7 .. D-1", "calendar days",
        "Does sensor history provide a personal reference or pattern?", "No earlier check-in answers; missing days retained.")
    return fields
