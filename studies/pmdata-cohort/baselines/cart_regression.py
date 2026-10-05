"""Pooled CART: regress the original outcome, then compare predictions within person.

Run once per target in a fresh interpreter, e.g.:
  python -X utf8 baselines/cart_regression.py --target stress --output baselines/runs/RUN/stress

This is a fixed-feature, direct-regression comparator, NOT a reproduction of the
agent's feature search and NOT an isolated ablation of the pairwise objective.
No API calls. One CPU, no writes to agent runs. See protocol.json in each output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

# Set before importing numerical libraries. The CLI also pins its process to one CPU.
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import sklearn
from sklearn.tree import DecisionTreeRegressor, export_text
from threadpoolctl import threadpool_limits

STUDY = Path(__file__).resolve().parents[1]
HARNESS = STUDY / 'harness'
DAILY = ('steps_sum', 'calories_sum', 'distance_cm_sum', 'heart_rate_bpm_mean',
         'sedentary_minutes', 'lightly_active_minutes', 'moderately_active_minutes',
         'very_active_minutes', 'resting_heart_rate')
STAGES = ('wake', 'light', 'deep', 'rem', 'asleep', 'restless', 'awake')
HOURLY = ('steps_sum', 'calories_sum', 'distance_cm_sum', 'heart_rate_bpm_mean',
          'heart_rate_bpm_min', 'heart_rate_bpm_max')
DEPTHS = (1, 2, 3, 4, 6)
MIN_LEAVES = (8, 16, 32)
SEED = 1729
AGENT_RUNS = {'stress': 'multi-20261003-232604', 'mood': 'multi-mood-20261004-031417',
              'readiness': 'multi-readiness-20261004-031419'}


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one_cpu():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        lib = ctypes.WinDLL('kernel32', use_last_error=True)
        lib.GetCurrentProcess.restype = wintypes.HANDLE
        lib.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        lib.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        lib.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        handle = lib.GetCurrentProcess()
        allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not lib.GetProcessAffinityMask(handle, ctypes.byref(allowed), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        mask = allowed.value & -allowed.value
        if not lib.SetProcessAffinityMask(handle, mask):
            raise ctypes.WinError(ctypes.get_last_error())
        lib.SetPriorityClass(handle, 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
        return {'affinity_mask': mask, 'numerical_threads': 1}
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed)
    os.sched_setaffinity(0, {cpu})
    return {'cpu': cpu, 'numerical_threads': 1}


def number(x):
    return float(x) if type(x) in (int, float) and math.isfinite(x) else None


def observed(xs):
    return [v for x in xs if (v := number(x)) is not None]


def mean(xs):
    vals = observed(xs)
    return sum(vals) / len(vals) if vals else None


def total(xs):
    vals = observed(xs)
    return sum(vals) if vals else None


def difference(a, b):
    return a - b if a is not None and b is not None else None


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def clock(value, noon_axis=False):
    try:
        dt = datetime.fromisoformat(value)
        minute = dt.hour * 60 + dt.minute + dt.second / 60
        return minute - 1440 if noon_axis and minute >= 720 else minute
    except (TypeError, ValueError):
        return None


def day_features(obs):
    """Fixed generic summaries; no exact dates, participant IDs, or questionnaire values."""
    wearable = obs.get('wearable', {})
    daily = wearable.get('measurements', {})
    out = {'daily_' + key: number(daily.get(key)) for key in DAILY}
    # Sleep already attributed to D by the source adapter; enforce that attribution.
    events = [e for e in wearable.get('sleep_events', []) if e.get('dateOfSleep') == obs.get('date')]
    out['sleep_episode_count'] = float(len(events)) if events else None
    for key in ('minutesAsleep', 'minutesAwake', 'timeInBed'):
        out['sleep_total_' + key] = total(e.get(key) for e in events)
    duration = total(e.get('duration') for e in events)
    out['sleep_total_duration_minutes'] = duration / 60000 if duration is not None else None
    for stage in STAGES:
        out['sleep_total_stage_' + stage] = total(e.get('stages', {}).get(stage, {}).get('minutes') for e in events)
    weighted = [(number(e.get('efficiency')), number(e.get('timeInBed'))) for e in events]
    weighted = [(v, w) for v, w in weighted if v is not None and w is not None and w > 0]
    out['sleep_weighted_efficiency'] = sum(v*w for v, w in weighted) / sum(w for _, w in weighted) if weighted else None
    eligible = [e for e in events if number(e.get('timeInBed')) is not None]
    main = max(eligible, key=lambda e: (e['timeInBed'], str(e.get('startTime', '')))) if eligible else {}
    for key in ('minutesAsleep', 'minutesAwake', 'timeInBed', 'efficiency'):
        out['main_sleep_' + key] = number(main.get(key))
    out['main_sleep_onset_minutes'] = clock(main.get('startTime'), noon_axis=True)
    out['main_sleep_wake_minutes'] = clock(main.get('endTime'))
    out['main_sleep_midpoint_minutes'] = None
    try:
        start, end = (datetime.fromisoformat(main[k]) for k in ('startTime', 'endTime'))
        delta = (end - start).total_seconds() / 60
        if 0 < delta <= 1440:
            # Midpoint on a noon-to-noon axis, derived only from this event's clocks.
            mid = ((start.hour * 60 + start.minute + start.second / 60) + delta / 2) % 1440
            out['main_sleep_midpoint_minutes'] = mid - 1440 if mid >= 720 else mid
    except (KeyError, TypeError, ValueError):
        pass
    out['main_sleep_awake_fraction'] = ratio(number(main.get('minutesAwake')), number(main.get('timeInBed')))
    hourly = wearable.get('hourly', {})
    for key in HOURLY:
        vals = hourly.get(key, [None] * 24)
        for start in (0, 6, 12, 18):
            block = vals[start:start + 6]
            fn = mean if key.startswith('heart_rate') else total
            out[f'hourly_{key}_{start:02d}_{start+6:02d}'] = fn(block)
    for key, fn in (('heart_rate_bpm_min', min), ('heart_rate_bpm_max', max)):
        vals = observed(hourly.get(key, []))
        out['hourly_day_' + key] = fn(vals) if vals else None
    return out


def features(obs):
    out = day_features(obs)
    today_keys = tuple(out)
    history = sorted(obs.get('history', []), key=lambda h: h['date'])
    assert all(h['date'] < obs['date'] for h in history), 'history must precede D'
    # Means and deviations for fixed 3/7 preceding CALENDAR-day windows, no target selection.
    for window in (3, 7):
        past = [day_features(h) for h in history if 1 <= (datetime.fromisoformat(obs['date']) - datetime.fromisoformat(h['date'])).days <= window]
        for key in today_keys:
            ref = mean(h[key] for h in past)
            out[f'past{window}_mean_{key}'] = ref
            out[f'today_minus_past{window}_{key}'] = difference(out[key], ref)
    wd = obs['weekday']
    out['calendar_weekend'] = float(wd >= 5)
    for day in range(7):
        out[f'calendar_weekday_{day}'] = float(wd == day)
    return out


def median_or_zero(arr):
    return np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0 for col in arr.T])


class Encoder:
    """Imputation and personal z-scores learned strictly from training observations."""
    def relative_feature_indices(self):
        return [i for i, k in enumerate(self.base_names)
                if not k.startswith(('past', 'today_minus_', 'calendar_'))]

    def fit(self, rows):
        self.base_names = sorted(rows[0]['features'])
        self.relative_indices = self.relative_feature_indices()
        self.names = self.base_names + ['personal_z_' + self.base_names[i] for i in self.relative_indices]
        raw = self.raw(rows)
        self.global_medians = median_or_zero(raw)
        self.personal = {}
        for person in sorted({r['participant'] for r in rows}):
            subset = raw[[r['participant'] == person for r in rows]][:, self.relative_indices]
            means, scales = [], []
            for idx, col in zip(self.relative_indices, subset.T):
                vals = col[np.isfinite(col)]
                means.append(float(vals.mean()) if len(vals) else float(self.global_medians[idx]))
                sd = float(vals.std()) if len(vals) else 0.0
                scales.append(sd if sd > 1e-12 else 1.0)
            self.personal[person] = {'mean': means, 'scale': scales}
        return self

    def raw(self, rows):
        return np.array([[r['features'][k] if r['features'][k] is not None else np.nan for k in self.base_names] for r in rows], dtype=float)

    def transform(self, rows):
        raw = self.raw(rows)
        relative = raw[:, self.relative_indices].copy()
        for i, row in enumerate(rows):
            p = self.personal[row['participant']]
            relative[i] = (relative[i] - p['mean']) / p['scale']
        # Unobserved relative measurement -> personal-mean deviation of zero.
        relative = np.where(np.isfinite(relative), relative, 0.0)
        raw = np.where(np.isfinite(raw), raw, self.global_medians)
        return np.concatenate([raw, relative], axis=1)

    def snapshot(self):
        return {'base_names': self.base_names, 'relative_indices': self.relative_indices, 'names': self.names,
                'global_medians': self.global_medians.tolist(), 'personal': self.personal}


def user_weights(rows):
    counts = {}
    for row in rows:
        counts[row['participant']] = counts.get(row['participant'], 0) + 1
    return np.array([1 / counts[r['participant']] for r in rows], dtype=float)


def pair_score(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    i, j = np.triu_indices(len(labels), 1)
    delta = predictions[i] - predictions[j]
    keep = np.abs(delta) > 1e-12  # equal predictions abstain; never break ties with truth
    truth = labels[i] - labels[j]
    sign = np.sign(delta[keep]) * np.sign(truth[keep])
    w, t, l = (int((sign == x).sum()) for x in (1, 0, -1))
    total_pairs = len(i)
    return {'days': len(labels), 'possible_pairs': total_pairs, 'declared_pairs': int(keep.sum()),
            'wins': w, 'ties': t, 'losses': l, 'conflict_pairs': 0,
            'all_pair_excess': (w - l) / (2 * total_pairs) if total_pairs else 0.0,
            'in_claim_accuracy': (w + .5*t) / (w+t+l) if w+t+l else None,
            'mae': float(np.mean(np.abs(labels - predictions))),
            'mse': float(np.mean((labels - predictions)**2))}


def evaluate(rows, predictions):
    per = {}
    for person in sorted({r['participant'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['participant'] == person]
        per[person] = pair_score([rows[i]['label'] for i in idx], np.asarray(predictions)[idx])
    answered = [v for v in per.values() if v['declared_pairs']]
    w, t, l = [sum(v[k] for v in per.values()) for k in ('wins', 'ties', 'losses')]
    n_pairs = sum(v['possible_pairs'] for v in per.values())
    return {'summary': {'participants_answered': len(answered), 'participants_total': len(per),
                        'positive': sum(v['all_pair_excess'] > 0 for v in answered),
                        'negative': sum(v['all_pair_excess'] < 0 for v in answered),
                        'zero_answered': sum(v['all_pair_excess'] == 0 for v in answered),
                        'mean_excess_over_answered': float(np.mean([v['all_pair_excess'] for v in answered])) if answered else None,
                        'mean_excess_over_all': float(np.mean([v['all_pair_excess'] for v in per.values()])),
                        'pooled_wins_ties_losses': [w, t, l],
                        'in_claim_accuracy': (w + .5*t)/(w+t+l) if w+t+l else None,
                        'pair_coverage': (w+t+l)/n_pairs if n_pairs else None,
                        'macro_mae': float(np.mean([v['mae'] for v in per.values()])),
                        'macro_mse': float(np.mean([v['mse'] for v in per.values()]))},
            'per_participant': per}


def agent_reference(target):
    path = STUDY / 'runs' / AGENT_RUNS[target] / 'evaluation.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    ref = dict(data['sweep']['0.5|own_direction'])
    # The stress artifact's default row remains T=.8; always read the T=.5 sweep.
    ref['participants_total'] = 16
    ref['mean_excess_over_all'] = ref['mean_excess_over_answered'] * ref['participants_answered'] / 16
    ref.pop('per_node', None)
    return {'source_run': AGENT_RUNS[target], 'evaluation_sha256': sha(path), 'reading': 'nested',
            'threshold': .5, 'summary': ref, 'note': 'All-person mean reconstructed from rounded sweep when necessary.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target', choices=tuple(AGENT_RUNS), required=True)
    ap.add_argument('--feature-mode', choices=('engineered', 'raw', 'conventional'), default='engineered')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    feature_fn, encoder_type = features, Encoder
    if args.feature_mode == 'raw':
        from cart_raw_features import RawEncoder, raw_features
        feature_fn, encoder_type = raw_features, RawEncoder
    elif args.feature_mode == 'conventional':
        from cart_conventional_features import ConventionalEncoder, conventional_features, REFERENCES
        feature_fn, encoder_type = conventional_features, ConventionalEncoder
    cpu = one_cpu()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ['PSY_TARGET'] = args.target
    sys.path.insert(0, str(HARNESS))
    from psych_agent.tree_data import load_cases
    from targets import TARGET
    data_root = STUDY / 'data'
    source_hashes = {str(p.relative_to(STUDY)): sha(p) for p in (
        HARNESS/'psych_agent/tree_data.py', HARNESS/'psych_agent/pmdata.py', HARNESS/'psych_agent/data.py',
        HARNESS/'targets.py', data_root/'manifest.json', data_root/'outcomes/wellness.jsonl')}
    protocol = {'created_utc': datetime.now(timezone.utc).isoformat(), 'target': args.target, 'scale': TARGET['scale'],
                'model': 'one pooled CART regressor, original numeric labels, squared_error criterion',
                'split': 'per participant, sorted target-labelled days: floor(.6*n), floor(.8*n); same as Cohort',
                'feature_design': 'Fixed daily/sleep/hourly six-hour summaries, previous 3/7 calendar-day means and deviations, weekday indicators, training-only personal z-scores of current-day sensor features.',
                'exclusions': 'No participant identifier as a feature, exact date, questionnaire history, agent-generated measurements, or device record counts.',
                'sleep': 'Source dateOfSleep=D. Main episode longest timeInBed, tie latest start. No event is missing, not no sleep.',
                'preprocess': 'Train-only global median imputation (all-missing=0), train-only personal mean/std; missing personal deviation=0.',
                'weights': 'Equal total weight per participant for training squared error and validation MSE.',
                'grid': {'max_depth': DEPTHS, 'min_samples_leaf': MIN_LEAVES, 'constant_mean_candidate': True},
                'selection': 'Lowest macro validation MSE; tie fewer leaves, shallower depth, larger min leaf. No test-based selection.',
                'seed': SEED, 'refit_after_validation': False,
                'test_scoring': 'Within-person pairs only; equal predictions abstain; equal true labels half correct; no post-hoc direction flip or delivery filter.',
                'temporal_scope': 'Retrospective same-source-date association, full D + previous seven days, not report-time forecasting.',
                'comparison_limit': 'End-to-end comparator with a fixed feature bank, not a controlled pairwise-loss-only ablation.',
                'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__, 'cpu': cpu,
                'model_api_calls': 0, 'source_hashes': source_hashes, 'script_sha256': sha(Path(__file__))}
    protocol['feature_mode'] = args.feature_mode
    if args.feature_mode == 'raw':
        protocol.update({
            'feature_design': 'Numeric leaves of existing weekday, wearable.measurements, wearable.hourly and wearable.sleep_events. Each source list index and each prior calendar day D-1..D-7 remains a separate column. No derived measurement, personal normalization, rolling summaries, differences, ratios or selected main sleep.',
            'exclusions': 'Identifiers, exact dates, questionnaire fields/history, provenance/quality object, and all string fields (including sleep timestamps and type). Existing numeric device record counts are retained unchanged.',
            'sleep': 'All events kept in adapter source order, numeric leaves only. No longest-event selection, event count, clock conversion, pooling or derived sleep metric.',
            'preprocess': 'Train-only vocabulary of observed numeric paths; pooled train median imputation. Paths never observed numerically in training are ignored. No personal transformation or missingness indicators.',
            'comparison_limit': 'Raw numeric observation comparator, not raw sensor waveforms. Same observation adapter and time window as the agent, but string-valued information is not encoded. End-to-end comparison, not pairwise-loss-only ablation.',
            'raw_encoder_sha256': sha(Path(__file__).with_name('cart_raw_features.py'))})
    elif args.feature_mode == 'conventional':
        protocol.update({
            'feature_design': '25 daily measurement summaries (9 existing daily fields; SD of observed hourly heart-rate means, daily min/max heart rate; 13 longest-source-date-sleep features). Add 25 missing flags, 8 calendar fields, 4 observed-hour coverage fields, and 25 personal z-scores: 87 columns total.',
            'exclusions': 'No history windows, learned feature definitions, interaction products, participant-ID columns, absolute dates, labels or questionnaire history. No raw hourly bins, sleep midpoint, episode count or agent-selected measurement code.',
            'sleep': 'Source dateOfSleep=D; longest positive timeInBed, tie latest start. Main sleep minutesAsleep/minutesAwake/timeInBed/efficiency, 7 stage minute fields, onset minutes relative to midnight on noon-to-noon axis, wake minutes from midnight. Absent events/stages are missing, not zero.',
            'heart_rate_sd': 'Population SD across finite hourly heart-rate means, at least two hours required. This is variation across hours, NOT beat-to-beat HRV.',
            'preprocess': 'Pooled training median imputation (all-missing=0) with measurement missing flags. Personal mean/std fitted on own training days only for 25 measurement features, no normalization of calendar/coverage/missing flags. Missing z-score=0; zero SD uses scale 1; no personal training observations falls back to pooled median and scale 1.',
            'temporal_scope': 'Retrospective same-source-date D only (including source-attributed prior-night sleep). No D-1..D-7 features. Full D may follow questionnaire response; not report-time forecasting.',
            'comparison_limit': 'Literature-informed compact feature bank chosen after prior project results, not a preregistered or exact paper reproduction. Different feature design, objective and delivery from agent; not a pairwise-loss-only ablation.',
            'feature_references': REFERENCES,
            'conventional_encoder_sha256': sha(Path(__file__).with_name('cart_conventional_features.py'))})
    write(output/'protocol.json', protocol)  # written before loading/tuning/scoring
    participants = sorted(json.loads((data_root/'manifest.json').read_text(encoding='utf-8-sig'))['participants'])
    parts = {s: [] for s in ('train', 'validation', 'test')}
    split_manifest = {}
    for person in participants:
        cases = sorted([c for part in load_cases(data_root, person).values() for c in part], key=lambda c: c['date'])
        n = len(cases)
        a, b = int(.6*n), int((.6+.2)*n)
        split = {'train': cases[:a], 'validation': cases[a:b], 'test': cases[b:]}
        split_manifest[person] = {s: [{'id': c['id'], 'date': c['date']} for c in rows] for s, rows in split.items()}
        for s, rows in split.items():
            parts[s].extend(rows)
        print(json.dumps({'target': args.target, 'loaded_people': len(split_manifest), 'total_people': len(participants)}), flush=True)
    write(output/'split.json', split_manifest)
    # No test features or labels are used by preprocessing or model selection below.
    for s in ('train', 'validation'):
        for r in parts[s]:
            r['features'] = feature_fn(r['observation'])
    encoder = encoder_type().fit(parts['train'])
    matrices = {s: encoder.transform(parts[s]) for s in ('train', 'validation')}
    labels = {s: np.array([r['label'] for r in parts[s]], dtype=float) for s in ('train', 'validation')}
    weights = {s: user_weights(parts[s]) for s in ('train', 'validation')}
    baseline_mean = float(np.average(labels['train'], weights=weights['train']))
    records, models = [], []
    # Constant is the zero-split CART candidate, selected by the same validation loss.
    for depth, leaf in [(0, 0)] + [(d, l) for d in DEPTHS for l in MIN_LEAVES]:
        with threadpool_limits(limits=1):
            model = None if depth == 0 else DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=SEED)
            if model is not None:
                model.fit(matrices['train'], labels['train'], sample_weight=weights['train'])
            pred = np.full(len(parts['validation']), baseline_mean) if model is None else model.predict(matrices['validation'])
        records.append({'max_depth': depth, 'min_samples_leaf': leaf,
                        'actual_depth': 0 if model is None else int(model.get_depth()),
                        'leaves': 1 if model is None else int(model.get_n_leaves()),
                        'validation_macro_mse': float(np.average((labels['validation']-pred)**2, weights=weights['validation']))})
        models.append(model)
    winner = min(range(len(records)), key=lambda i: (records[i]['validation_macro_mse'], records[i]['leaves'], records[i]['actual_depth'], -records[i]['min_samples_leaf']))
    model = models[winner]
    selection = records[winner]
    tree = {k: getattr(model.tree_, k).tolist() for k in ('children_left', 'children_right', 'feature', 'threshold', 'value', 'n_node_samples', 'weighted_n_node_samples')} if model is not None else {'constant': baseline_mean}
    frozen = {'selected': selection, 'candidates': records, 'encoder': encoder.snapshot(), 'tree': tree}
    write(output/'frozen-model.json', frozen)
    frozen_sha = sha(output/'frozen-model.json')
    explanation = export_text(model, feature_names=encoder.names, decimals=4) if model is not None else f'Constant prediction: {baseline_mean:.6f}\n'
    (output/'tree.txt').write_text(explanation, encoding='utf-8')
    print(json.dumps({'target': args.target, 'frozen': selection, 'features': len(encoder.names)}), flush=True)
    # Model and preprocessing are now frozen. Test enters computation only here.
    for r in parts['test']:
        r['features'] = feature_fn(r['observation'])
    x_test = encoder.transform(parts['test'])
    test_pred = np.full(len(parts['test']), baseline_mean) if model is None else model.predict(x_test)
    result = {'target': args.target, 'feature_mode': args.feature_mode, 'selection': selection, 'feature_count': len(encoder.names),
              'train': evaluate(parts['train'], np.full(len(parts['train']), baseline_mean) if model is None else model.predict(matrices['train'])),
              'validation': evaluate(parts['validation'], np.full(len(parts['validation']), baseline_mean) if model is None else model.predict(matrices['validation'])),
              'test': evaluate(parts['test'], test_pred),
              'mean_predictor_test': evaluate(parts['test'], np.full(len(parts['test']), baseline_mean)),
              'agent_reference': agent_reference(args.target),
              'used_features': sorted({encoder.names[i] for i in model.tree_.feature if i >= 0}) if model is not None else [],
              'frozen_sha256': frozen_sha,
              'test_predictions': [{'id': r['id'], 'participant': r['participant'], 'label': r['label'], 'prediction': float(p)} for r, p in zip(parts['test'], test_pred)]}
    # These day counts must agree with the official agent evaluation, irrespective of T.
    agent = json.loads((STUDY/'runs'/AGENT_RUNS[args.target]/'evaluation.json').read_text(encoding='utf-8'))
    for person, row in result['test']['per_participant'].items():
        assert row['days'] == agent['test']['fitted']['per_participant'][person]['nested']['days'], (person, 'test day mismatch')
    assert sha(output/'frozen-model.json') == frozen_sha
    write(output/'evaluation.json', result)
    print(json.dumps({'target': args.target, 'test': result['test']['summary'], 'output': str(output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
