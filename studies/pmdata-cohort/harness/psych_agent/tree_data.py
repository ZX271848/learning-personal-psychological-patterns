"""Original-score PMData classification and a researcher-visible data contract.

No outcome is ever inserted into an observation. Inventory statistics describe
discovery only; validation/test inventory exposes sizes, never distributions.
"""
from collections import Counter, defaultdict
from datetime import date, timedelta
import json
from pathlib import Path

from .data import WEARABLE_DAILY_FIELDS, WEARABLE_HOURLY_FIELDS, clean_observation, _sensor_number
from .pmdata import _rows, _effective_day, _sensor_days, _observation

from targets import TARGET, NAME as TARGET_NAME  # noqa: E402  (the harness directory is on sys.path)
VERSION = "pmdata-original-stress-tree-v1"
ANCHOR = date(2019, 11, 1)
PATTERN = ("train", "train", "train", "validation", "train", "train", "train", "test")
CLASSES = [1, 2, 3, 4, 5]


def protocol():
    return {
        "version": VERSION, "target": "original_stress", "classes": CLASSES,
        "meaning": "Original answer: 1 high stress, 5 relaxed; intermediate categories kept as recorded, no invented names.",
        "task": "retrospective same-source-export-day classification, NOT future or report-time prediction",
        "input_window": "full day D and previous 7 calendar sensor days; no questionnaire history",
        "split_anchor": ANCHOR.isoformat(), "split_pattern": list(PATTERN),
        "split_basis": "calendar offset, before inspecting labels; missing report days do not shift the pattern",
        "test_interpretation": "interleaved same-period generalization, not future-period OOD; adjacent sensor windows overlap",
        "time_semantics": "UTC effective report date; device archive clock not verified local time; sleep uses dateOfSleep",
        "validation": "Validation feedback is part of learning: PI uses aggregate evidence to calibrate research direction; it is not an independent final generalization estimate",
        "heldout": "test labels used only after model freeze; no evaluation feedback to agents",
    }


def split_name(day):
    return PATTERN[(date.fromisoformat(day) - ANCHOR).days % len(PATTERN)]


def load_cases(root, participant):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if participant not in manifest.get("participants", {}):
        raise ValueError("Unknown participant")
    reports = defaultdict(list)
    for row in _rows(root / "outcomes" / "wellness.jsonl"):
        if row.get("participant") != participant:
            continue
        day = _effective_day(row.get("timestamp"))
        score = _sensor_number((row.get("raw") or {}).get(TARGET["field"]))
        if day and score in TARGET["classes"]:
            reports[day].append(int(score))
    sources = _sensor_days(root, participant)
    cache, result = {}, {key: [] for key in ("train", "validation", "test")}
    for day, scores in sorted(reports.items()):
        if len(set(scores)) != 1:
            continue
        days = [(date.fromisoformat(day) - timedelta(days=i)).isoformat() for i in range(7, -1, -1)]
        for d in days:
            if d not in cache:
                cache[d] = _observation(d, sources)
        observation = clean_observation({**cache[day], "history": [cache[d] for d in days[:-1]]})
        # Keep adapter provenance consistent with this experiment; no old label rule.
        for obs in [observation, *observation["history"]]:
            obs["quality"]["temporal_protocol"] = VERSION
        result[split_name(day)].append({"id": f"{participant}:{day}:original_{TARGET_NAME}", "date": day,
            "participant": participant, "observation": observation, "label": scores[0]})
    return result                            # the cohort study re-splits each person's labelled days itself


def field_catalog():
    """Questions to investigate, not assertions of independent predictive value."""
    fields = []
    def add(path, shape, unit, idea, limit):
        fields.append(dict(path=path, shape=shape, unit=unit, research_question=idea, interpretation_limit=limit))
    add("date", "YYYY-MM-DD", "archive date", "Does season or a recurring calendar context distinguish states?",
        "Month is a proxy, not measured weather/climate. Exact dates/row IDs must not memorize labels.")
    add("weekday", "integer 0 Monday .. 6 Sunday", "day of week", "Does a weekly routine distinguish states?",
        "Occupation, working days and individual schedule are unknown.")
    descriptions = {
        "steps": ("steps", "Does movement volume or organization distinguish states?", "Movement does not identify purpose, mood or employment."),
        "calories": ("Fitbit source calorie units", "Does estimated expenditure provide a distinct activity observation?", "Device estimate; not an independent physiological measurement of stress."),
        "distance_cm": ("cm", "Does recorded mobility add information to steps?", "No route, GPS or travel purpose; likely correlated with other activity fields."),
        "heart_rate_bpm": ("bpm", "Does heart-rate level/variation in observed activity context distinguish states?", "Activity, wear and measurement affect readings; not direct proof of psychological stress."),
    }
    for section, names, shape in (("measurements", WEARABLE_DAILY_FIELDS, "number|null"),
                                   ("hourly", WEARABLE_HOURLY_FIELDS, "24 numbers|null, index = export-clock hour")):
        for name in names:
            if name.endswith("_n_records"):
                unit, idea, limit = "record count", "Is apparent variation explained by measurement coverage?", "Quality information; not amount of behavior or a psychological state."
            elif name.endswith("_minutes"):
                unit, idea, limit = "minutes", "Does the organization of recorded activity/rest distinguish states?", "Sedentary is not equivalent to sleep or low mood; device activity categories are estimates."
            elif name == "resting_heart_rate":
                unit, idea, limit = "bpm", "Does device-estimated resting state distinguish observations?", "Not a clinical measurement or a direct psychological label."
            else:
                unit, idea, limit = next(v for k, v in descriptions.items() if name.startswith(k))
                if name.endswith("_mean"):
                    limit += " Mean is over recorded samples, not necessarily time-weighted."
            add(f"wearable.{section}.{name}", shape, unit, idea, limit)
    add("wearable.sleep_events", "list of events, possibly empty/multiple", "see nested fields",
        "Does sleep amount, continuity or organization distinguish states?",
        "Empty is unknown, not no sleep; no event is assumed to be the main sleep; sleep uses dateOfSleep.")
    for name, unit in (("duration", "milliseconds"), ("minutesAsleep", "minutes"), ("minutesAwake", "minutes"),
                       ("timeInBed", "minutes"), ("efficiency", "percent")):
        add(f"wearable.sleep_events[].{name}", "number|null", unit,
            "Which aspect of observed sleep is informative?", "Device estimate; correlated sleep quantities do not establish independent mechanisms.")
    add("wearable.sleep_events[].stages", "stage -> {count, minutes}; absent stages allowed", "counts/minutes",
        "Does recorded sleep composition matter beyond duration?", "Device estimates; missing stage is not zero; stages differ by event type.")
    for name in ("dateOfSleep", "startTime", "endTime", "type"):
        add(f"wearable.sleep_events[].{name}", "string", "source date/time or event type",
            "Can sleep timing or measurement type clarify an observation?", "Unverified personal timezone; type is measurement metadata, not a psychological category.")
    add("quality", "object of coverage/missingness/conflicts/provenance", "metadata",
        "Can the measurement be interpreted at all?", "Metadata are not automatically psychological predictors; missingness can reflect device use.")
    add("history", "7 observations in chronological order D-7 .. D-1", "calendar days",
        "Does sensor history provide a personal reference or pattern?", "No earlier questionnaire answers; missing calendar days retained, not skipped or replaced with zero.")
    return fields


def inventory(parts, participant):
    train = parts["train"]
    daily = {name: sum(c["observation"]["wearable"]["measurements"].get(name) is not None for c in train)
             for name in WEARABLE_DAILY_FIELDS}
    hourly = {name: sum(sum(v is not None for v in c["observation"]["wearable"]["hourly"].get(name, [])) for c in train)
              for name in WEARABLE_HOURLY_FIELDS}
    return {
        "participant": participant, "population": "PMData adult volunteers, not a pregnancy cohort; individual occupation unknown",
        "protocol": protocol(),
        "partitions": {key: {"labeled_days": len(cases), "first_date": cases[0]["date"], "last_date": cases[-1]["date"]} for key, cases in parts.items()},
        "training_class_counts": dict(Counter(str(c["label"]) for c in train)),
        "training_daily_nonnull_days": daily, "training_hourly_nonnull_bins": hourly,
        "training_sleep_observed_days": sum(bool(c["observation"]["wearable"]["sleep_events"]) for c in train),
        "per_prediction_window": {"current_day": 1, "sensor_history_calendar_days": 7, "questionnaire_history_days": 0},
        "available_formats": {"daily": "13 named scalar fields", "hourly": "10 named arrays of length 24", "sleep": "variable-length event list", "calendar": "date and weekday"},
        "not_exposed": ["minute-step archive", "full high-frequency heart-rate archive", "app/screen use", "AI conversations", "GPS/weather", "other or previous questionnaire answers", "employment status"],
        "catalog_tool": "data_info(detail=true) returns exact field paths, shape, units and interpretation limits",
        "raw_examples_tool": "read_training(offset, limit, paths) returns chosen fields from training dates only; default excludes history to avoid oversized context",
        "relevance_policy": "Research possibilities are questions, NOT proven relationships or a mandatory feature whitelist. Irrelevant fields/combinations are allowed to fail.",
    }
