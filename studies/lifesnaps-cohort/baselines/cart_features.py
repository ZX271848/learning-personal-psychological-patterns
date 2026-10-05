"""Fixed LifeSnaps conventional features, shared by regression and pairwise CART."""
from pathlib import Path
import sys

COMMON = Path(__file__).resolve().parents[2] / 'pmdata-cohort' / 'baselines'
sys.path.insert(0, str(COMMON))
from cart_regression import Encoder, number, observed
import numpy as np

# Frozen from the observation schema, not from agent cards or target associations.
DAILY = (
    'steps', 'calories', 'distance', 'bpm', 'resting_hr', 'sedentary_minutes',
    'lightly_active_minutes', 'moderately_active_minutes', 'very_active_minutes',
    'minutes_in_default_zone_1', 'minutes_in_default_zone_2', 'minutes_in_default_zone_3',
    'minutes_below_default_zone_1', 'minutesAsleep', 'minutesAwake', 'minutesToFallAsleep',
    'minutesAfterWakeup', 'sleep_duration', 'sleep_efficiency', 'sleep_deep_ratio',
    'sleep_light_ratio', 'sleep_rem_ratio', 'sleep_wake_ratio', 'rmssd', 'nremhr',
    'full_sleep_breathing_rate', 'spo2', 'nightly_temperature',
    'daily_temperature_variation', 'scl_avg')
HOURLY = ('steps', 'calories', 'distance', 'bpm', 'temperature', 'scl_avg')


def features(obs):
    wearable = obs.get('wearable') or {}
    daily, hourly = wearable.get('measurements') or {}, wearable.get('hourly') or {}
    out = {'daily_' + k: number(daily.get(k)) for k in DAILY}
    hr = observed(hourly.get('bpm', []))
    out['heart_sd_hourly_means'] = float(np.std(hr)) if len(hr) >= 2 else None
    out['heart_min_hourly_mean'] = min(hr) if hr else None
    out['heart_max_hourly_mean'] = max(hr) if hr else None
    out.update({'missing_' + k: float(v is None) for k, v in list(out.items())})
    wd = obs['weekday']
    out['calendar_weekend'] = float(wd >= 5)
    out.update({f'calendar_weekday_{d}': float(wd == d) for d in range(7)})
    out.update({'coverage_hours_' + k: float(len(observed(hourly.get(k, [])))) for k in HOURLY})
    assert len(out) == 80
    return out


class LifeSnapsEncoder(Encoder):
    def relative_feature_indices(self):
        return [i for i, name in enumerate(self.base_names) if name.startswith(('daily_', 'heart_'))]

    def snapshot(self):
        return {**super().snapshot(), 'kind': 'lifesnaps_conventional_113'}


FEATURE_PROTOCOL = {
    'daily_fields': DAILY,
    'day_feature_count': 113,
    'construction': '30 existing daily scalars + SD/min/max of available hourly mean bpm = 33 measurements; 33 missing flags, 8 calendar fields, 6 hourly coverage counts, 33 train-only personal z-scores.',
    'preprocess': 'Pooled TRAIN median imputation (all-missing=0); own TRAIN mean/std for measurement z-scores; zero std uses 1; absent personal reference falls back to pooled training median and scale 1. Missing z=0, accompanied by missing flag.',
    'sleep': 'Use source daily sleep summaries. No sleep events, clocks, midpoint, window search or constructed stage minutes. Source sleep ratios already refer to a vendor 30-day baseline; retained as supplied, not recomputed.',
    'heart': 'SD/min/max of hourly MEAN bpm, not beat-to-beat HRV or instantaneous HR extrema. SD needs >=2 finite hours. Actual source rmssd is a separate daily field.',
    'coverage': 'Finite-hour counts for six schema series; zero is observed. Missing is not zero. Negative temperature deviations retained.',
    'excluded': 'No labels/check-in counts/history, IDs as features, exact dates, learned feature definitions, agent measurements, lagged-day inputs, interactions or outcome-selected fields.',
    'temporal_scope': 'Retrospective same-calendar-day association, full D may include sensors after the check-ins; not forecasting. Daily source-derived summaries are used as supplied.',
    'provenance': 'Same fixed-summary/personal-normalization principles as the PMData conventional baseline, adapted to LifeSnaps schema. Not a preregistered or exact published baseline reproduction.'}
