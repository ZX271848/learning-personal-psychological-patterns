"""Compact conventional wearable feature bank, identical for every target.

25 measurement features + 25 missing flags + 8 calendar fields + 4 coverage
fields + 25 training-only personal z-scores = 87 inputs. No history windows,
measurement search, interactions, agent-selected code, or inferred mechanisms.
"""
import numpy as np

from cart_regression import DAILY, STAGES, Encoder, clock, number, observed


REFERENCES = [
    {'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC9329827/',
     'use': 'Precedent for fixed sleep/activity/heart-rate summaries and longest-night selection; not an exact reproduction of its chronic-stress task or feature set.'},
    {'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC6550211/',
     'use': 'Precedent for per-subject z-normalization. Here references use only each participant training period.'},
]


def conventional_features(obs):
    wearable = obs.get('wearable', {})
    daily = wearable.get('measurements', {})
    hourly = wearable.get('hourly', {})
    out = {'daily_' + k: number(daily.get(k)) for k in DAILY}

    # Available inputs are hourly summaries, not beat-to-beat intervals.
    hourly_hr = observed(hourly.get('heart_rate_bpm_mean', []))
    out['heart_sd_hourly_means'] = float(np.std(hourly_hr)) if len(hourly_hr) >= 2 else None
    hr_min = observed(hourly.get('heart_rate_bpm_min', []))
    hr_max = observed(hourly.get('heart_rate_bpm_max', []))
    out['heart_min'] = min(hr_min) if hr_min else None
    out['heart_max'] = max(hr_max) if hr_max else None

    events = [e for e in wearable.get('sleep_events', [])
              if e.get('dateOfSleep') == obs.get('date')
              and number(e.get('timeInBed')) is not None and e['timeInBed'] > 0]
    main = max(events, key=lambda e: (e['timeInBed'], str(e.get('startTime', '')))) if events else {}
    for k in ('minutesAsleep', 'minutesAwake', 'timeInBed', 'efficiency'):
        out['sleep_' + k] = number(main.get(k))
    for k in STAGES:
        out['sleep_stage_' + k] = number(main.get('stages', {}).get(k, {}).get('minutes'))
    # Noon-to-noon onset axis keeps 23:30 and 00:30 adjacent (-30 and +30).
    out['sleep_onset_minutes'] = clock(main.get('startTime'), noon_axis=True)
    out['sleep_wake_minutes'] = clock(main.get('endTime'))
    assert len(out) == 25
    out.update({'missing_' + k: float(v is None) for k, v in list(out.items())})

    weekday = obs['weekday']
    out['calendar_weekend'] = float(weekday >= 5)
    out.update({f'calendar_weekday_{d}': float(weekday == d) for d in range(7)})
    # A zero value is still observed. These count finite hours, not active hours.
    for k in ('steps_sum', 'calories_sum', 'distance_cm_sum', 'heart_rate_bpm_mean'):
        out['coverage_hours_' + k] = float(len(observed(hourly.get(k, []))))
    return out


class ConventionalEncoder(Encoder):
    def relative_feature_indices(self):
        return [i for i, name in enumerate(self.base_names)
                if name.startswith(('daily_', 'heart_', 'sleep_'))]

    def snapshot(self):
        return {**super().snapshot(), 'kind': 'conventional_daily_features'}
