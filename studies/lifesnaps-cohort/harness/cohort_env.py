"""Cohort environment: one researcher studies stress mechanisms across many people and sees only numbers pooled
over participants.

Mechanisms are nodes of one tree. Two kinds of node, symmetric (discussion/population-referee-model.md):
- Day node: a measurement (observation -> one named quantity; measure(observation, theta), optional fit(rows)
  that may make the quantity relative to the person without changing what it measures) plus a situation (a
  personal quantile cut or a fixed cut at a natural zero), plus the side that carries higher stress and an
  account. It splits each person's days and makes a claim.
- Person node: a profile (one person -> one named quantity; profile(rows) on the person's training days within
  the ancestor day conditions) plus a population cut (a quantile over the people in scope, or a fixed value).
  It splits the people and makes no claim; its children are studied within one side.
A path mixes both kinds: the full condition of a node is "these people, on these days".

Decisions at freeze (validation days, once): a day node enters the delivered set when the population evidence
supports it (layer 1: P(mu > 0) > ENTER_T from all people's validation days pooled by a random-effects model;
layer 2, the predictive probability that a new person is positive, is reported, not gated). An entered node is
delivered to a person when that person's own validation excess for it is positive. A node's split stays as a
situation for its children whether or not the node itself is delivered. Test days are loaded only by the
offline evaluator.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent             # this harness carries its own psych_agent copy
sys.path.insert(0, str(HERE))
from psych_agent.analysis_tools import write  # noqa: E402
from psych_agent.data import clean_observation  # noqa: E402
from psych_agent.features import FeatureStore, FeatureError  # noqa: E402
from psych_agent.measurement_scope import normalize_scope, scoped_observation  # noqa: E402
from psych_agent.research_significance import test_relation  # noqa: E402
from psych_agent.tree_data import field_catalog, load_cases, protocol as data_protocol  # noqa: E402
from psych_agent.worker import validate_code  # noqa: E402
from targets import NAME as TARGET_NAME, TARGET, render, worse_side  # noqa: E402

SPLIT = (0.6, 0.2)             # first 60% of a person's labelled days train, next 20% validation, the rest test
K_MIN_USERS = 5                # no pooled number is returned from fewer participants; a person split needs this per side
PERSONALIZATION = os.environ.get('PSY_PERSONALIZATION', 'on') != 'off'   # off: the ablation, shared rules only (no fit, one fixed cut for everyone)
MIN_GROUP_DAYS = 4             # a person's cut must leave at least this many days on each side
QUANTILES = (0.3, 0.4, 0.5, 0.6, 0.7)
FOLDS = 5
ENTER_T = 0.5                  # layer 1: a day node enters the delivered set when P(mu > 0) on validation exceeds this
                               # (user, 2026-10-04: 0.5, the posterior mean effect is positive, an approximation to
                               # maximizing the expected test score; stricter thresholds are reported as sensitivity)
REPORT_T = (0.5, 0.6, 0.7, 0.8, 0.9)
MAX_DEPTH = 4
MAX_NODES = int(os.environ.get('PSY_MAX_NODES', '20'))   # one researcher's tree; a multi-researcher study raises it (multi.py)
MAX_THETA = 16
WORKERS = int(os.environ.get('PSY_WORKERS', '12'))   # sandbox processes at a time; the multi-researcher controller lowers it
SE_FLOOR = 0.02
MU_GRID = np.linspace(-0.5, 0.5, 201)
SIGMA_GRID = np.linspace(0.0, 0.5, 51)
SIDES = ('low', 'high')
FIT_WRAPPER = "\n\ndef analyze(data):\n    return fit(data['rows'])\n"
PROFILE_WRAPPER = "\n\ndef analyze(data):\n    return profile(data['rows'])\n"
MEASURE_WRAPPER = "\n\ndef compute(observation):\n    return measure(observation, theta)\n"


def now():
    return datetime.now(timezone.utc).isoformat()


def r3(x):
    return None if x is None else round(float(x), 3)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


_erf = np.vectorize(math.erf)


# ------------------------------------------------------------------ the random-effects model
def pool(xs, ss):
    """Posterior summary of mu, sigma and each participant's theta from (x_u, s_u) pairs; None with fewer than
    K_MIN_USERS participants. Priors mu ~ N(0, 0.15^2), sigma ~ HalfNormal(0.1); grid posterior."""
    xs, ss = np.asarray(xs, float), np.asarray(ss, float)
    keep = np.isfinite(xs) & np.isfinite(ss)
    xs, ss = xs[keep], np.maximum(ss[keep], SE_FLOOR)
    n = len(xs)
    if n < K_MIN_USERS:
        return None
    mu, sg = np.meshgrid(MU_GRID, SIGMA_GRID, indexing='ij')
    logp = -0.5 * (mu / 0.15) ** 2 - 0.5 * (sg / 0.1) ** 2
    var = sg[..., None] ** 2 + ss[None, None, :] ** 2
    logp = logp + (-0.5 * (np.log(var) + (xs[None, None, :] - mu[..., None]) ** 2 / var)).sum(-1)
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mu_mean = float((w * mu).sum())
    mu_sd = float(math.sqrt(max(0.0, (w * mu ** 2).sum() - mu_mean ** 2)))
    p_mu = float(w[MU_GRID > 0, :].sum())
    sigma_median = float(SIGMA_GRID[np.searchsorted(np.cumsum(w.sum(0)), 0.5)])
    safe_sg = np.where(sg > 0, sg, 1.0)
    pred = np.where(sg > 0, 0.5 * (1 + _erf(mu / safe_sg / math.sqrt(2))), (mu > 0).astype(float))
    p_new = float((w * pred).sum())
    sg3 = sg[..., None]
    prior_prec = np.where(sg3 > 0, 1 / np.where(sg3 > 0, sg3 ** 2, 1.0), 0.0)
    prec = prior_prec + 1 / ss[None, None, :] ** 2
    mean_u = (mu[..., None] * prior_prec + xs[None, None, :] / ss[None, None, :] ** 2) / prec
    p_u = np.where(sg3 == 0, (mu[..., None] > 0).astype(float), 0.5 * (1 + _erf(mean_u * np.sqrt(prec) / math.sqrt(2))))
    p_users = (w[..., None] * p_u).sum((0, 1))
    return {'participants': int(n), 'mean_effect': r3(mu_mean), 'mean_effect_sd': r3(mu_sd), 'p_positive': r3(p_mu),
            'heterogeneity_sd': r3(sigma_median), 'p_new_participant_positive': r3(p_new),
            'share_positive_sign': f'{int((xs > 0).sum())}/{n}', '_p_users': [float(p) for p in p_users]}


def public(summary):
    return None if summary is None else {k: v for k, v in summary.items() if not k.startswith('_')}


def pooled_numbers(per_values):
    """Pooled summary of one value per participant; a count table when the values are strings."""
    vals = [v for v in per_values if v is not None]
    if len(vals) < K_MIN_USERS:
        return f'fewer than {K_MIN_USERS} participants'
    if all(isinstance(v, str) for v in vals):
        counts = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        return {'participants': len(vals), 'counts': counts}
    arr = np.array([float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)], float)
    if len(arr) < K_MIN_USERS:
        return f'fewer than {K_MIN_USERS} participants'
    out = {'participants': len(arr), 'mean': r3(arr.mean()), 'se': r3(arr.std(ddof=1) / math.sqrt(len(arr))),
           'between_participant_sd': r3(arr.std(ddof=1)), 'median': r3(np.median(arr)),
           'share_positive': f'{int((arr > 0).sum())}/{len(arr)}'}
    distinct = sorted(set(arr.tolist()))
    if len(distinct) <= 8:
        out['counts'] = {str(round(v, 4)): int((arr == v).sum()) for v in distinct}
    return out


def quantiles_over_people(values):
    vals = [float(v) for v in values if v is not None]
    if len(vals) < K_MIN_USERS:
        return f'fewer than {K_MIN_USERS} participants'
    return {'participants': len(vals), 'q25': r3(np.quantile(vals, .25)), 'median': r3(np.median(vals)), 'q75': r3(np.quantile(vals, .75))}


# ------------------------------------------------------------------------------ the cohort
class Cohort:
    def __init__(self, root, data, participants=None, include_test=False, person_splits=True, role=None, scope=None):
        self.person_splits = person_splits           # False: day nodes only; profiles and person cards are refused
        self.role = role                             # name of the researcher using this environment (multi-researcher studies)
        self.scope = tuple(scope) if scope else None  # (parent_id, side): this researcher registers only under that condition
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.data = Path(data)
        manifest = json.loads((self.data / 'manifest.json').read_text(encoding='utf-8-sig'))
        self.participants = list(participants or sorted(manifest['participants']))
        self.include_test = include_test
        self.parts = {}
        for p in self.participants:
            cases = [c for part in load_cases(self.data, p).values() for c in part]
            cases.sort(key=lambda c: c['date'])
            n = len(cases)
            a, b = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
            self.parts[p] = {'train': cases[:a], 'validation': cases[a:b], 'test': cases[b:] if include_test else []}
        self.lock = threading.RLock()
        self.sandbox = FeatureStore(self.root / 'features', timeout=6, max_parallel=WORKERS)   # used for its worker only
        self.measurements = self._load('measurements.json', {})
        self.profiles = self._load('profiles.json', {})
        self.values = {}
        self.cache_file = self.root / (f'values-cache-{role}.jsonl' if role else 'values-cache.jsonl')
        for cache in sorted(self.root.glob('values-cache*.jsonl')):
            for line in cache.read_text(encoding='utf-8', errors='ignore').splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue                        # a line cut by an interrupted write
                self.values.setdefault(row['k'], {})[row['c']] = row['v']
        self.thetas = {}
        self.tree = self._load('tree.json', {'nodes': {}})
        self.fits = self._load('fits.json', {})          # personal theta and cut per day node; members per person node

    def _load(self, name, default):
        path = self.root / name
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default

    def save(self):
        write(self.root / 'tree.json', self.tree)
        write(self.root / 'fits.json', self.fits)
        write(self.root / 'measurements.json', self.measurements)
        write(self.root / 'profiles.json', self.profiles)

    def reload(self):
        """Re-read the shared store (several researchers may write the same directory, one at a time under the lock)."""
        self.measurements = self._load('measurements.json', self.measurements)
        self.profiles = self._load('profiles.json', self.profiles)
        self.tree = self._load('tree.json', self.tree)
        self.fits = self._load('fits.json', self.fits)

    @contextmanager
    def locked(self):
        """Directory lock around a mutation of the shared store; waits for another process, never for itself."""
        with self.lock:
            lock = self.root / '.lock'
            for _ in range(6000):
                try:
                    lock.mkdir()
                    break
                except FileExistsError:
                    try:
                        if time.time() - lock.stat().st_mtime > 600:
                            lock.rmdir()            # left behind by a process that was killed while holding it
                            continue
                    except OSError:
                        pass
                    time.sleep(0.1)
            else:
                raise RuntimeError('the shared store is locked by another process')
            try:
                self.reload()
                yield
            finally:
                lock.rmdir()

    # ------------------------------------------------------- researcher scope
    def within_scope(self, parent_id, side):
        """Whether a card at (parent_id, side) lies inside this researcher's condition."""
        if self.scope is None:
            return True
        sp, ss = self.scope
        if parent_id == sp and side == ss:
            return True
        if parent_id is None:
            return False
        return any(n['parent_id'] == sp and n['side'] == ss for n in self.chain(parent_id))

    def own(self, node_id):
        node = self.node(node_id)
        if self.role is not None and node.get('role') not in (None, self.role):
            raise ValueError('this node was registered by another researcher; you may only change your own nodes')
        return node

    def describe_scope(self):
        """The condition a researcher works in: the path of cards above it, who has enough days there, the parent's evidence."""
        if self.scope is None:
            return None
        sp, ss = self.scope
        path = []
        for node, side in zip(self.chain(sp), [n['side'] for n in self.chain(sp)[1:]] + [ss]):
            card = node['card']
            entry = {'node_id': node['id'], 'title': card['title'], 'explanation': card['explanation'], 'unit': card.get('unit', 'day'),
                     'side_you_are_in': side}
            if card.get('unit', 'day') == 'day':
                record = self._record(card['measurement_id'])
                entry.update({'measurement': {k: record.get(k) for k in ('id', 'name', 'unit', 'description', 'has_fit')}, 'cut': card['cut'],
                              'worse_side': worse_side(card),
                              'meaning_of_your_side': ('the days this person\'s value is AT OR BELOW their cut' if side == 'low' else
                                                       'the days this person\'s value is ABOVE their cut')
                                                      + (f" (the side the card calls {TARGET['worse']})" if side == worse_side(card) else
                                                         f" (the side the card calls {TARGET['better']})")})
            else:
                entry.update({'profile_id': card['profile_id'], 'cut': card['cut']})
            path.append(entry)
        days = [len(self.condition_rows(p, 'train', sp, ss)) for p in self.participants]
        days = [d for d in days if d]
        parent_fit = self.fits.get(sp, {})
        parent_evidence = None
        if self.node(sp)['card'].get('unit', 'day') == 'day':
            parent_evidence = public(pool([f['cross_fitted']['excess'] for f in parent_fit.values()], [f['cross_fitted']['se'] for f in parent_fit.values()]))
        return {'path': path, 'participants_with_training_days_here': len(days),
                'participants_with_at_least_8_training_days_here': sum(d >= 2 * MIN_GROUP_DAYS for d in days),
                'training_days_here_per_participant': {'min': min(days) if days else 0, 'median': int(np.median(days)) if days else 0, 'max': max(days) if days else 0},
                'parent_card_training_evidence': parent_evidence,
                'meaning': 'Every card you register applies only inside this condition (it is applied by the harness; your code must not re-implement it). '
                           'The sides of your cards become conditions for researchers after you.'}

    # ------------------------------------------------------------------ data
    def schema(self):
        days = {p: {k: len(v) for k, v in parts.items() if k != 'test'} for p, parts in self.parts.items()}
        return {'participants': len(self.participants), 'days_per_participant': {
                    'train': {'min': min(d['train'] for d in days.values()), 'median': int(np.median([d['train'] for d in days.values()])),
                              'max': max(d['train'] for d in days.values())},
                    'validation': {'min': min(d['validation'] for d in days.values()), 'max': max(d['validation'] for d in days.values())}},
                'target': f'daily summary of LifeSnaps mood check-ins, {TARGET["question"]}: {TARGET["scale"]}; {TARGET["worse"]} (the worse state) means a SMALLER label',
                'split': 'per participant by calendar order: first 60% of labelled days train, next 20% validation, last 20% test (sealed)',
                'observation': 'date, weekday, wearable.measurements (daily scalars), wearable.hourly (24-bin arrays), wearable.sleep_events, '
                               'history (the 7 previous days, same shape without their own history); your input_scope selects what code receives',
                'fields': field_catalog(), 'protocol': {k: v for k, v in data_protocol().items() if k in ('time_semantics', 'input_window')},
                'policy': {'personalization': 'on' if PERSONALIZATION else 'off: shared rules only (no fit, one fixed cut for everyone)', 'k_min_participants': K_MIN_USERS, 'min_days_per_side': MIN_GROUP_DAYS, 'max_depth': MAX_DEPTH, 'max_nodes': MAX_NODES,
                           'enter_threshold_layer1': ENTER_T, 'person_splits': self.person_splits,
                           'meaning': 'Every number you receive is pooled over participants; nothing about one participant is returned.'}}

    # ----------------------------------------------------- measurements (days)
    def records(self):
        return self.measurements

    def save_measurement(self, spec):
        for key in ('name', 'description', 'unit', 'code', 'input_scope'):
            if not spec.get(key):
                raise ValueError(f'{key} is required')
        code = str(spec['code'])
        if 'def compute(' in code or 'def analyze(' in code:
            raise ValueError('define measure(observation, theta) and optionally fit(rows); compute and analyze are reserved')
        if 'def measure(' not in code:
            raise ValueError('define measure(observation, theta)')
        has_fit = 'def fit(' in code
        if has_fit and not PERSONALIZATION:
            raise ValueError('this study uses shared rules only: do not define fit(rows); measure(observation, theta) runs with theta = {}')
        validate_code('theta = {}\n' + code + MEASURE_WRAPPER, 'compute')
        if has_fit:
            validate_code(code + FIT_WRAPPER, 'analyze')
        scope = normalize_scope(spec['input_scope'])
        parameters = spec.get('parameters') or {}
        if not isinstance(parameters, dict) or len(parameters) > MAX_THETA or not all(isinstance(k, str) and isinstance(v, str) for k, v in parameters.items()):
            raise ValueError('parameters must map at most 16 parameter names to one-line meanings')
        mid = 'm_' + hashlib.sha256((code + json.dumps(scope, sort_keys=True)).encode()).hexdigest()[:20]
        if mid in self.measurements:
            return self.measurements[mid]
        record = {'id': mid, 'name': str(spec['name'])[:80], 'description': str(spec['description'])[:2000], 'unit': str(spec['unit'])[:40],
                  'code': code, 'input_scope': scope, 'parameters': parameters, 'has_fit': has_fit, 'saved_at': now()}
        p = self.participants[0]
        rows = self.parts[p]['train'][:8]
        theta = self.theta_for(record, rows)
        for case in rows[:3]:
            self._measure_one(record, theta, case)
        with self.locked():
            self.measurements[mid] = record
            self.save()
        return record

    def _record(self, mid):
        if mid not in self.measurements:
            raise ValueError(f'Unknown measurement_id {mid!r}; save it first')
        return self.measurements[mid]

    def _scoped(self, record, case):
        return scoped_observation(clean_observation(case['observation']), record['input_scope'])

    def _rows_payload(self, record, rows):
        return {'rows': [{'date': c['date'], 'observation': self._scoped(record, c), 'label': c['label']} for c in rows]}

    def theta_for(self, record, rows):
        if not record.get('has_fit'):
            return {}
        try:
            response = self.sandbox._execute(record['code'] + FIT_WRAPPER, self._rows_payload(record, rows), mode='analysis')
        except FeatureError as exc:
            raise ValueError(f'fit failed: {exc}') from None
        theta = response['value']
        if not isinstance(theta, dict) or len(theta) > MAX_THETA:
            raise ValueError('fit must return a dict of at most 16 parameters')
        for k, v in theta.items():
            ok = v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) or (isinstance(v, str) and len(v) <= 40)
            if not isinstance(k, str) or not ok:
                raise ValueError('fit parameters must be finite numbers or short strings')
        return theta

    def _measure_one(self, record, theta, case):
        code = 'theta = ' + json.dumps(theta) + '\n' + record['code'] + MEASURE_WRAPPER
        try:
            response = self.sandbox._execute(code, self._scoped(record, case), mode='feature')
        except FeatureError as exc:
            raise ValueError(f'measure failed on a day: {exc}') from None
        value = response['value']
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError('measure must return one finite number or None')
        return value

    def values_for(self, record, theta, cases):
        key = record['id'] + '|' + digest(theta)
        store = self.values.setdefault(key, {})
        todo = [c for c in cases if c['id'] not in store]
        if todo:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool_:
                rows = list(pool_.map(lambda c: (c['id'], self._measure_one(record, theta, c)), todo))
            with self.lock, self.cache_file.open('a', encoding='utf-8') as stream:
                for cid, value in rows:
                    store[cid] = value
                    stream.write(json.dumps({'k': key, 'c': cid, 'v': value}) + chr(10))
        return {c['id']: store[c['id']] for c in cases}

    def person_theta(self, record, p, parent_id=None, side=None):
        key = (record['id'], p, parent_id, side)
        if key not in self.thetas:
            self.thetas[key] = self.theta_for(record, self.condition_rows(p, 'train', parent_id, side))
        return self.thetas[key]

    # -------------------------------------------------------- profiles (people)
    def save_profile(self, spec):
        """A person-level quantity: profile(rows) -> one number or None, run on one person's training days within
        the ancestor day conditions. Validated and dry-run."""
        if not self.person_splits:
            raise ValueError('profiles and person splits are not part of this study')
        for key in ('name', 'description', 'unit', 'code', 'input_scope'):
            if not spec.get(key):
                raise ValueError(f'{key} is required')
        code = str(spec['code'])
        if 'def profile(' not in code or 'def analyze(' in code or 'def compute(' in code:
            raise ValueError('define profile(rows) -> one number or None; analyze and compute are reserved')
        validate_code(code + PROFILE_WRAPPER, 'analyze')
        scope = normalize_scope(spec['input_scope'])
        pid = 'p_' + hashlib.sha256((code + json.dumps(scope, sort_keys=True)).encode()).hexdigest()[:20]
        if pid in self.profiles:
            return self.profiles[pid]
        record = {'id': pid, 'name': str(spec['name'])[:80], 'description': str(spec['description'])[:2000], 'unit': str(spec['unit'])[:40],
                  'code': code, 'input_scope': scope, 'saved_at': now()}
        self._profile_one(record, self.parts[self.participants[0]]['train'][:12])
        with self.locked():
            self.profiles[pid] = record
            self.save()
        return record

    def _profile_record(self, pid):
        if pid not in self.profiles:
            raise ValueError(f'Unknown profile_id {pid!r}; save it first')
        return self.profiles[pid]

    def _profile_one(self, record, rows):
        try:
            response = self.sandbox._execute(record['code'] + PROFILE_WRAPPER, self._rows_payload(record, rows), mode='analysis')
        except FeatureError as exc:
            raise ValueError(f'profile failed: {exc}') from None
        value = response['value']
        if value is not None and (type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value)):
            raise ValueError('profile must return one finite number or None')
        return value

    def profile_values(self, record, parent_id=None, side=None, fits=None):
        """Each person's profile on their training days within the condition; people excluded or short of days are absent."""
        out = {}
        for p in self.participants:
            rows = self.condition_rows(p, 'train', parent_id, side, fits)
            if len(rows) >= MIN_GROUP_DAYS:
                out[p] = self._profile_one(record, rows)
        return out

    def profile_summary(self, pid, parent_id=None, side=None):
        if not self.person_splits:
            raise ValueError('profiles and person splits are not part of this study')
        record = self._profile_record(pid)
        vals = self.profile_values(record, parent_id, side)
        return {'profile': {k: record.get(k) for k in ('id', 'name', 'unit', 'description')},
                'participants_with_values': sum(v is not None for v in vals.values()), 'participants_in_scope': len(vals),
                'distribution_over_participants': quantiles_over_people(vals.values()),
                'meaning': 'One number per person on their training days in the condition, summarized over people only.'}

    # --------------------------------------------------------------- summaries
    def measurement_summary(self, mid):
        record = self._record(mid)
        medians, cover, by_class, cover_class, params = [], [], {}, {}, {}
        for p in self.participants:
            rows = self.parts[p]['train']
            theta = self.person_theta(record, p)
            vals = self.values_for(record, theta, rows)
            got = [v for v in vals.values() if v is not None]
            cover.append(len(got) / len(rows) if rows else 0)
            if got:
                medians.append(float(np.median(got)))
            for c in rows:
                v = vals[c['id']]
                cover_class.setdefault(str(c['label']), []).append((p, v is not None))
                if v is not None:
                    by_class.setdefault(str(c['label']), []).append((p, v))
            for k, v in theta.items():
                params.setdefault(k, []).append(v)
        enough = lambda v: len({u for u, _ in v}) >= K_MIN_USERS
        return {'measurement': {k: record.get(k) for k in ('id', 'name', 'unit', 'description', 'has_fit')},
                'participants_with_values': len(medians), 'coverage_mean': r3(np.mean(cover)),
                'participants_with_coverage_at_least_0.8': int(sum(c >= 0.8 for c in cover)),
                'coverage_by_answer': {k: (r3(np.mean([x for _, x in v])) if enough(v) else f'fewer than {K_MIN_USERS} participants')
                                              for k, v in sorted(cover_class.items())},
                'median_of_participant_medians': r3(np.median(medians)) if medians else None,
                'spread_of_participant_medians_sd': r3(np.std(medians)) if len(medians) > 1 else None,
                'pooled_mean_by_answer': {k: ({'days': len(v), 'participants': len({u for u, _ in v}), 'mean': r3(np.mean([x for _, x in v]))}
                                                     if enough(v) else f'fewer than {K_MIN_USERS} participants') for k, v in sorted(by_class.items())},
                'fitted_parameters_pooled': {k: pooled_numbers(v) for k, v in params.items()},
                'meaning': f"Pooled over participants. Coverage that differs by {TARGET['answer']} is a confound (a missing day is not a low day)."}

    def screen(self, mids):
        out = []
        for mid in mids:
            record = self._record(mid)
            zs, ses = [], []
            for p in self.participants:
                vals = self.values_for(record, self.person_theta(record, p), self.parts[p]['train'])
                pairs = [(vals[c['id']], c['label']) for c in self.parts[p]['train'] if vals[c['id']] is not None]
                if len(pairs) < 8:
                    continue
                x, y = np.array([a for a, _ in pairs], float), np.array([b for _, b in pairs], float)
                if x.std() == 0 or y.std() == 0:
                    continue
                r = max(-0.999, min(0.999, -float(np.corrcoef(_rank(x), _rank(y))[0, 1])))
                zs.append(math.atanh(r))
                ses.append(1 / math.sqrt(len(pairs) - 3))
            summary = pool(zs, ses)
            row = {'measurement_id': mid, 'name': record['name']}
            if summary is None:
                row['result'] = f'fewer than {K_MIN_USERS} participants with enough values'
            else:
                row.update({'pooled_association': r3(math.tanh(summary['mean_effect'])), 'p_positive': summary['p_positive'],
                            'heterogeneity_sd_z': summary['heterogeneity_sd'], 'share_positive_sign': summary['share_positive_sign'],
                            'participants': summary['participants']})
            out.append(row)
        return {'screen': out, 'meaning': 'Rank association within each participant, pooled by a random-effects model on Fisher z. '
                                          f"Positive: larger value, {TARGET['worse']}."}

    def observe(self, args, parent_id=None, side=None):
        """Observation: run analysis code on every participant's training days in the condition; pool its numeric
        outputs over people, optionally within two groups of people split by a profile."""
        spec = args.get('spec') or {}
        code = spec.get('code') if isinstance(spec, dict) else None
        if not code:
            raise ValueError('spec.code defining analyze(data) is required')
        bindings = args.get('bindings') or {}
        if not isinstance(bindings, dict) or len(bindings) > 8 or any(not isinstance(k, str) or not k.isidentifier() for k in bindings):
            raise ValueError('bindings map at most eight names to measurement ids')
        records = {name: self._record(mid) for name, mid in bindings.items()}
        scope = normalize_scope(args['input_scope']) if args.get('input_scope') else None
        if scope is None and not records:
            raise ValueError('give input_scope (fields your code reads from each day) and/or bindings to saved measurements')
        validate_code(code, 'analyze')
        include_labels = bool(args.get('include_labels', True))
        per, errors = {}, []
        for p in self.participants:
            rows = self.condition_rows(p, 'train', parent_id, side)
            if len(rows) < MIN_GROUP_DAYS * 2:
                continue
            features = {name: self.values_for(rec, self.person_theta(rec, p, parent_id, side), rows) for name, rec in records.items()}
            data = {'rows': [{'date': c['date'],
                              **({'observation': scoped_observation(clean_observation(c['observation']), scope)} if scope else {}),
                              'features': {name: {'value': features[name][c['id']]} for name in records},
                              **({'label': c['label']} if include_labels else {})} for c in rows],
                    'params': args.get('params') or {}}
            try:
                per[p] = _numeric_leaves(self.sandbox._execute(code, data, mode='analysis')['value'])
            except FeatureError as exc:
                errors.append(f'{type(exc).__name__}: {str(exc)[:200]}')
        if not per:
            raise ValueError('analysis failed for every participant: ' + (errors[0] if errors else 'no participant has enough days'))
        keys = sorted({k for v in per.values() for k in v})
        result = {'pooled': {key: pooled_numbers([v.get(key) for v in per.values()]) for key in keys},
                  'participants_run': len(per), 'participants_with_error': len(errors), 'first_error': errors[0] if errors else None,
                  'meaning': 'Your analysis ran separately on each participant; only the pooled numbers come back.'}
        if args.get('by_profile'):
            if not self.person_splits:
                raise ValueError('by_profile is not part of this study')
            record = self._profile_record(args['by_profile'])
            q = float(args.get('by_quantile', 0.5))
            prof = {p: v for p, v in self.profile_values(record, parent_id, side).items() if v is not None and p in per}
            if len(prof) < 2 * K_MIN_USERS:
                result['by_profile'] = f'fewer than {2 * K_MIN_USERS} participants with a profile value'
            else:
                cut = float(np.quantile(list(prof.values()), q))
                groups = {'low': [p for p, v in prof.items() if v <= cut], 'high': [p for p, v in prof.items() if v > cut]}
                result['by_profile'] = {'profile': record['name'], 'split_quantile': q, 'sizes': {g: len(ps) for g, ps in groups.items()},
                                        **{g: {key: pooled_numbers([per[p].get(key) for p in ps]) for key in keys} for g, ps in groups.items()},
                                        'meaning': 'The same outputs pooled within the people at or below the profile cut ("low") and above it ("high").'}
        return result

    # ------------------------------------------------------------ conditions
    def node(self, node_id):
        if node_id not in self.tree['nodes']:
            raise ValueError(f'Unknown node_id {node_id!r}; use view_tree for current IDs')
        return self.tree['nodes'][node_id]

    def chain(self, node_id):
        out = []
        while node_id is not None:
            n = self.node(node_id)
            out.append(n)
            node_id = n['parent_id']
        return list(reversed(out))

    def depth(self, node_id):
        return 0 if node_id is None else len(self.chain(node_id))

    def unit(self, node):
        return node['card'].get('unit', 'day')

    def sides_for(self, node, fit, cases):
        vals = self.values_for(self._record(node['card']['measurement_id']), fit['theta'], cases)
        return {c['id']: (None if vals[c['id']] is None else 'low' if vals[c['id']] <= fit['cut'] else 'high') for c in cases}

    def scope_rows(self, p, partition, parent_id=None, side=None, fits=None):
        """A person's rows of a partition inside the full condition, or None when a person node excludes them."""
        if (parent_id is None) != (side is None):
            raise ValueError('Give both parent_id and side ("low" or "high"), or neither for the root level')
        rows = self.parts[p][partition]
        if parent_id is None:
            return rows
        if side not in SIDES:
            raise ValueError('side must be "low" or "high"')
        fits = self.fits if fits is None else fits
        path = self.chain(parent_id)
        wants = [n['side'] for n in path[1:]] + [side]
        for node, want in zip(path, wants):
            fit = fits.get(node['id'], {})
            if self.unit(node) == 'person':
                if fit.get('members', {}).get(p) != want:
                    return None
                continue
            pf = fit.get(p)
            if pf is None:
                return None
            sides = self.sides_for(node, pf, rows)
            rows = [c for c in rows if sides[c['id']] == want]
        return rows

    def condition_rows(self, p, partition, parent_id=None, side=None, fits=None):
        rows = self.scope_rows(p, partition, parent_id, side, fits)
        return [] if rows is None else rows

    # ---------------------------------------------------------------- cards
    def clean_card(self, card):
        if not isinstance(card, dict):
            raise ValueError('card must be an object')
        unit = card.get('unit', 'day')
        if unit not in ('day', 'person'):
            raise ValueError('unit must be "day" (a mechanism over days) or "person" (a split of the people)')
        if unit == 'person' and not self.person_splits:
            raise ValueError('person splits are not part of this study; register a day card')
        for key in ('title', 'explanation'):
            if not card.get(key):
                raise ValueError(f'card.{key} is required')
        if unit == 'person':
            if not card.get('profile_id'):
                raise ValueError('a person card needs profile_id (save_profile first)')
            self._profile_record(card['profile_id'])
            cut = card.get('cut') or {'mode': 'quantile', 'value': 0.5}
            if not isinstance(cut, dict) or cut.get('mode') not in ('quantile', 'fixed') or not isinstance(cut.get('value'), (int, float)) or isinstance(cut['value'], bool):
                raise ValueError('a person card needs cut {"mode": "quantile", "value": q in 0.2..0.8} (over the people in scope) or {"mode": "fixed", "value": v}')
            if cut['mode'] == 'quantile' and not 0.2 <= cut['value'] <= 0.8:
                raise ValueError('a person split quantile must be between 0.2 and 0.8')
            return {'unit': 'person', 'title': str(card['title'])[:200], 'explanation': str(card['explanation'])[:4000],
                    'profile_id': card['profile_id'], 'cut': {'mode': cut['mode'], 'value': float(cut['value'])}}
        if not card.get('worse_side') and card.get('higher_stress_side'):
            card = {**card, 'worse_side': card['higher_stress_side']}      # the name used before targets other than stress
        for key in ('kind', 'measurement_id', 'worse_side'):
            if not card.get(key):
                raise ValueError(f'card.{key} is required')
        if card['kind'] not in ('natural', 'phenomenon'):
            raise ValueError('kind must be natural or phenomenon')
        if card['worse_side'] not in SIDES:
            raise ValueError(f'worse_side must be "low" (values at or below the cut carry {TARGET["worse"]}) or "high"')
        self._record(card['measurement_id'])
        cut = card.get('cut') or {'mode': 'quantile'}
        if not PERSONALIZATION and (not isinstance(cut, dict) or cut.get('mode') != 'fixed'):
            raise ValueError('this study uses shared rules only: cut must be {"mode": "fixed", "value": v}, one value for everyone')
        if not isinstance(cut, dict) or cut.get('mode') not in ('quantile', 'fixed'):
            raise ValueError('cut must be {"mode": "quantile", "candidates": [...]} or {"mode": "fixed", "value": number}')
        if cut['mode'] == 'quantile':
            qs = cut.get('candidates') or list(QUANTILES)
            if not all(isinstance(q, (int, float)) and 0.1 <= q <= 0.9 for q in qs) or not 1 <= len(qs) <= 9:
                raise ValueError('cut.candidates must be 1 to 9 quantiles between 0.1 and 0.9')
            cut = {'mode': 'quantile', 'candidates': [float(q) for q in qs]}
        else:
            if not isinstance(cut.get('value'), (int, float)) or isinstance(cut['value'], bool):
                raise ValueError('cut.value must be a number for a fixed cut')
            cut = {'mode': 'fixed', 'value': float(cut['value'])}
        return {'unit': 'day', 'title': str(card['title'])[:200], 'kind': card['kind'], 'explanation': str(card['explanation'])[:4000],
                'measurement_id': card['measurement_id'], 'cut': cut, 'worse_side': card['worse_side']}

    # ------------------------------------------------------ fitting (days)
    def excess(self, rows, sides, higher_side):
        high = [c['id'] for c in rows if sides[c['id']] == higher_side]
        low = [c['id'] for c in rows if sides[c['id']] in SIDES and sides[c['id']] != higher_side]
        if min(len(high), len(low)) < MIN_GROUP_DAYS:
            return None
        edges = {(a, b) for a in high for b in low}
        rel = test_relation(rows, edges)
        lab = {c['id']: c['label'] for c in rows}
        return {'excess': rel['net_wins'] / (2 * len(edges)), 'se': rel['standard_error'], 'n_high': len(high), 'n_low': len(low),
                'wins': int(sum(1 for a, b in edges if lab[a] < lab[b])), 'losses': int(sum(1 for a, b in edges if lab[a] > lab[b]))}

    @staticmethod
    def _cut(vals, cut, q):
        if cut['mode'] == 'fixed':
            return cut['value']
        got = [v for v in vals if v is not None]
        return float(np.quantile(got, q)) if got else None

    def fit_person(self, p, card, parent_id, side, fixed_quantile=None, fits=None):
        record = self._record(card['measurement_id'])
        rows = self.condition_rows(p, 'train', parent_id, side, fits)
        if len(rows) < 2 * MIN_GROUP_DAYS:
            return None
        folds = np.array_split(np.arange(len(rows)), min(FOLDS, len(rows) // MIN_GROUP_DAYS or 1))
        fold_vals = []
        for fold in folds:
            held = {int(i) for i in fold}
            theta = self.theta_for(record, [rows[i] for i in range(len(rows)) if i not in held])
            fold_vals.append((held, self.values_for(record, theta, rows)))
        if fixed_quantile is not None:
            candidates = [fixed_quantile]
        else:
            candidates = card['cut']['candidates'] if card['cut']['mode'] == 'quantile' else [None]
        best = None
        for q in candidates:
            sides = {}
            for held, vals in fold_vals:
                cut = self._cut([vals[rows[i]['id']] for i in range(len(rows)) if i not in held], card['cut'], q)
                for i in held:
                    v = vals[rows[i]['id']]
                    sides[rows[i]['id']] = None if v is None or cut is None else ('low' if v <= cut else 'high')
            ev = self.excess(rows, sides, worse_side(card))
            if ev is not None and (best is None or ev['excess'] > best[1]['excess']):
                best = (q, ev)
        if best is None:
            return None
        q, ev = best
        theta = self.theta_for(record, rows)
        cut = self._cut(list(self.values_for(record, theta, rows).values()), card['cut'], q)
        if cut is None:
            return None
        return {'theta': theta, 'cut': cut, 'quantile': q, 'train_days': len(rows), 'cross_fitted': ev}

    def assess(self, card, parent_id=None, side=None, fixed_quantile=None, fits=None):
        card = self.clean_card(card)
        if card['unit'] == 'person':
            return self.assess_person(card, parent_id, side, fits)
        record = self._record(card['measurement_id'])
        personal = {}
        for p in self.participants:
            fit = self.fit_person(p, card, parent_id, side, fixed_quantile, fits)
            if fit is not None:
                personal[p] = fit
        summary = pool([f['cross_fitted']['excess'] for f in personal.values()], [f['cross_fitted']['se'] for f in personal.values()])
        missing = []
        for p in self.participants:
            rows = self.condition_rows(p, 'train', parent_id, side, fits)
            if rows:
                theta = personal[p]['theta'] if p in personal else self.person_theta(record, p, parent_id, side)
                vals = self.values_for(record, theta, rows)
                missing.append(sum(v is None for v in vals.values()) / len(rows))
        params = {}
        for f in personal.values():
            for k, v in f['theta'].items():
                params.setdefault(k, []).append(v)
        result = {'card': card, 'parent_id': parent_id, 'side': side,
                  'participants_with_enough_days': len(personal), 'participants_in_scope': sum(bool(self.condition_rows(p, 'train', parent_id, side, fits)) for p in self.participants),
                  'training_evidence': public(summary) or f'fewer than {K_MIN_USERS} participants with enough days',
                  'quantiles_chosen': pooled_numbers([f['quantile'] for f in personal.values()]) if card['cut']['mode'] == 'quantile' else 'fixed cut',
                  'fitted_parameters_pooled': {k: pooled_numbers(v) for k, v in params.items()},
                  'share_of_condition_days_without_a_value': {'mean': r3(np.mean(missing)) if missing else None,
                                                              'participants_above_0.3': int(sum(m > 0.3 for m in missing))},
                  'meaning': 'Cross-fitted training evidence pooled over participants. Validation is applied once at freeze; test is sealed.'}
        return result, personal

    # ---------------------------------------------------- fitting (people)
    def assess_person(self, card, parent_id=None, side=None, fits=None):
        """A person split: each person's profile on their training days in the condition, the population cut,
        the two sides. Returns the pooled view and the members (never shown)."""
        record = self._profile_record(card['profile_id'])
        vals = self.profile_values(record, parent_id, side, fits)
        got = {p: v for p, v in vals.items() if v is not None}
        cut = card['cut']['value'] if card['cut']['mode'] == 'fixed' else (float(np.quantile(list(got.values()), card['cut']['value'])) if got else None)
        members = {p: ('low' if v <= cut else 'high') for p, v in got.items()} if cut is not None else {}
        sizes = {s: sum(1 for m in members.values() if m == s) for s in SIDES}
        result = {'card': card, 'parent_id': parent_id, 'side': side, 'participants_in_scope': len(vals),
                  'participants_with_a_profile_value': len(got), 'sides': sizes,
                  'profile_distribution': quantiles_over_people(got.values()),
                  'cut_over_people': r3(cut) if cut is not None else None,
                  'meaning': 'A person node splits the people; it makes no claim and is not delivered. Its children are studied within one side.'}
        personal = {'cut': cut, 'members': members, 'profiles': got}
        return result, personal

    # ------------------------------------------------------------ tree edits
    def resolve_scope(self, parent_id, side):
        """A scoped researcher's cards default to its condition and must stay inside it."""
        if self.scope is not None and parent_id is None and side is None:
            parent_id, side = self.scope
        if not self.within_scope(parent_id, side):
            raise ValueError('You register cards only inside your condition (omit parent_id and side to use it, or nest under your own nodes).')
        return parent_id, side

    def _room(self, parent_id):
        if parent_id is not None and self.depth(parent_id) >= MAX_DEPTH:
            raise ValueError(f'Maximum tree depth is {MAX_DEPTH}')
        if len(self.tree['nodes']) >= MAX_NODES:
            raise ValueError(f'Maximum number of nodes is {MAX_NODES}; delete a node first')
        if parent_id is not None:
            self.node(parent_id)

    def create_node(self, card, parent_id=None, side=None, assessment=None):
        self.reload()
        parent_id, side = self.resolve_scope(parent_id, side)
        self._room(parent_id)
        # the conditions above a new node are frozen, so its assessment needs no lock (parallel researchers)
        assessed, personal = assessment or self.assess(card, parent_id, side)
        self._enough(assessed, personal)
        with self.locked():
            parent_id, side = self.resolve_scope(parent_id, side)
            self._room(parent_id)
            node_id = 'node_' + uuid.uuid4().hex[:12]
            self.tree['nodes'][node_id] = {'id': node_id, 'parent_id': parent_id, 'side': side, 'card': assessed['card'],
                                           'created_at': now(), 'revisions': 0, 'role': self.role}
            self.fits[node_id] = personal
            self.save()
            self.log('create', node_id, role=self.role)
            return {'node_id': node_id, 'assessment': assessed}

    def _enough(self, assessed, personal):
        if assessed['card']['unit'] == 'person':
            if min(assessed['sides'].values()) < K_MIN_USERS:
                raise ValueError(f'A person split needs at least {K_MIN_USERS} people on each side; sides are {assessed["sides"]}')
        elif len(personal) < K_MIN_USERS:
            raise ValueError(f'Fewer than {K_MIN_USERS} participants have enough days in this condition')

    def revise_node(self, node_id, card):
        with self.locked():
            node = self.own(node_id)
            assessed, personal = self.assess(card, node['parent_id'], node['side'])
            self._enough(assessed, personal)
            if assessed['card']['unit'] != self.unit(node):
                raise ValueError('a revision keeps the unit of the node (day or person)')
            node.update(card=assessed['card'], revisions=node['revisions'] + 1, revised_at=now())
            self.fits[node_id] = personal
            for child in [n for n in self.tree['nodes'].values() if n['parent_id'] == node_id]:
                self.refit(child['id'])
            self.save()
            self.log('revise', node_id)
            return {'node_id': node_id, 'assessment': assessed, 'meaning': 'Descendants were refitted under the revised node.'}

    def refit(self, node_id):
        node = self.node(node_id)
        _, personal = self.assess(node['card'], node['parent_id'], node['side'])
        self.fits[node_id] = personal
        for child in [n for n in self.tree['nodes'].values() if n['parent_id'] == node_id]:
            self.refit(child['id'])

    def delete_node(self, node_id):
        with self.locked():
            self.own(node_id)
            removed, frontier = [], [node_id]
            while frontier:
                cur = frontier.pop()
                removed.append(cur)
                frontier.extend(n['id'] for n in self.tree['nodes'].values() if n['parent_id'] == cur)
            for nid in removed:
                del self.tree['nodes'][nid]
                self.fits.pop(nid, None)
            self.save()
            self.log('delete', node_id, removed=removed)
            return {'removed': removed}

    def visible_nodes(self):
        """All nodes, or for a scoped researcher the path above its condition and the nodes inside it."""
        nodes = list(self.tree['nodes'].values())
        if self.scope is None:
            return nodes
        above = {n['id'] for n in self.chain(self.scope[0])}
        return [n for n in nodes if n['id'] in above or (n['parent_id'] is not None and self.within_scope(n['parent_id'], n['side']))]

    def view_tree(self):
        rows = []
        for node in self.visible_nodes():
            personal = self.fits.get(node['id'], {})
            base = {'node_id': node['id'], 'parent_id': node['parent_id'], 'side': node['side'], 'depth': self.depth(node['id']),
                    'card': node['card'], 'revisions': node['revisions']}
            if self.unit(node) == 'person':
                members = personal.get('members', {})
                rows.append({**base, 'profile_name': self._profile_record(node['card']['profile_id'])['name'],
                             'sides': {s: sum(1 for m in members.values() if m == s) for s in SIDES},
                             'profile_distribution': quantiles_over_people(personal.get('profiles', {}).values())})
            else:
                summary = pool([f['cross_fitted']['excess'] for f in personal.values()], [f['cross_fitted']['se'] for f in personal.values()])
                rows.append({**base, 'measurement_name': self._record(node['card']['measurement_id'])['name'],
                             'participants_with_enough_days': len(personal), 'training_evidence': public(summary)})
        return {'nodes': rows, 'max_depth': MAX_DEPTH, 'max_nodes': MAX_NODES, **({'your_condition': self.scope} if self.scope else {}),
                'meaning': 'Pooled cross-fitted training evidence per day node; sizes per person node. Entry and delivery are decided once, at freeze, on validation.'}

    def log(self, action, node_id, **extra):
        with (self.root / 'tree-events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': now(), 'action': action, 'node_id': node_id, **extra}, ensure_ascii=False) + '\n')

    # ------------------------------------------------------- freeze and judge
    def judge(self, partition='validation', variant='fitted', enter_t=ENTER_T):
        """Every frozen day node on each person's days of a partition inside its full condition: excess and standard
        error per person; the random-effects fit per node (layer 1: P(mu > 0); layer 2: P(new person > 0)); a node
        enters when layer 1 exceeds enter_t; an entered node is delivered to a person when their own excess is
        positive. Person nodes only report their sides. 'fixed' refits every quantile cut at the median."""
        order = sorted(self.tree['nodes'].values(), key=lambda n: self.depth(n['id']))
        if variant == 'fitted':
            fits = self.fits
        else:
            fits = {}
            for n in order:
                if self.unit(n) == 'person':
                    fits[n['id']] = self.fits[n['id']]
                    continue
                q = 0.5 if n['card']['cut']['mode'] == 'quantile' else None
                with ThreadPoolExecutor(max_workers=WORKERS) as people:
                    got = list(people.map(lambda p: self.fit_person(p, n['card'], n['parent_id'], n['side'], q, fits), self.participants))
                fits[n['id']] = {p: f for p, f in zip(self.participants, got) if f}
        result = {'partition': partition, 'variant': variant, 'enter_threshold': enter_t, 'nodes': {}}
        delivered = {}
        for node in order:
            nid, card = node['id'], node['card']
            if self.unit(node) == 'person':
                members = fits.get(nid, {}).get('members', {})
                result['nodes'][nid] = {'unit': 'person', 'title': card['title'], 'depth': self.depth(nid),
                                        'sides': {s: sum(1 for m in members.values() if m == s) for s in SIDES}, 'label': 'split'}
                delivered[nid] = {}
                continue
            def one(p, node=node, nid=nid, card=card):
                fit = fits.get(nid, {}).get(p)
                if fit is None:
                    return None
                rows = self.condition_rows(p, partition, node['parent_id'], node['side'], fits)
                return self.excess(rows, self.sides_for(node, fit, rows), worse_side(card)) if rows else None
            with ThreadPoolExecutor(max_workers=WORKERS) as people:
                got = list(people.map(one, self.participants))
            per = {p: ev for p, ev in zip(self.participants, got) if ev is not None}
            ps = list(per)
            summary = pool([per[p]['excess'] for p in ps], [per[p]['se'] for p in ps])
            if summary is None:
                result['nodes'][nid] = {'unit': 'day', 'participants_with_evidence': len(ps), 'label': 'undecidable', 'entered': False,
                                        'delivered_to': 0, 'title': card['title'], 'depth': self.depth(nid)}
                delivered[nid] = {}
                continue
            entered = summary['p_positive'] > enter_t
            dl = {p: entered and per[p]['excess'] > 0 for p in ps}
            delivered[nid] = dl
            result['nodes'][nid] = {**public(summary), 'unit': 'day', 'participants_with_evidence': len(ps), 'entered': entered,
                                    'label': 'entered' if entered else 'not entered', 'delivered_to': int(sum(dl.values())),
                                    'title': card['title'], 'depth': self.depth(nid),
                                    '_per_participant': {p: {**per[p], 'p_positive': r3(pr), 'delivered': dl[p]} for p, pr in zip(ps, summary['_p_users'])}}
        result['_delivered'] = delivered
        result['_fits'] = fits
        return result

    # ------------------------------------------------------------ pooled claims
    def claims(self, p, partition, judged):
        fits, delivered = judged['_fits'], judged['_delivered']
        nodes = [n for n in self.tree['nodes'].values() if delivered.get(n['id'], {}).get(p)]
        rows = self.parts[p][partition]
        members = {}
        for n in nodes:
            scope = self.condition_rows(p, partition, n['parent_id'], n['side'], fits)
            sides = self.sides_for(n, fits[n['id']][p], scope)
            hi = {c['id'] for c in scope if sides[c['id']] == worse_side(n['card'])}
            lo = {c['id'] for c in scope if sides[c['id']] in SIDES and sides[c['id']] != worse_side(n['card'])}
            members[n['id']] = (hi, lo)
        out = {}
        for reading in ('flat', 'nested'):
            mem = {k: (set(a), set(b)) for k, (a, b) in members.items()}
            if reading == 'nested':
                for n in nodes:
                    for anc in self.chain(n['id'])[:-1]:
                        if anc['id'] in mem:
                            mem[anc['id']][0].difference_update(mem[n['id']][1])
                            mem[anc['id']][1].difference_update(mem[n['id']][0])
            edges = {(a, b) for hi, lo in mem.values() for a in hi for b in lo if a != b}
            conflicts = {e for e in edges if e[::-1] in edges}
            edges -= conflicts
            lab = {c['id']: c['label'] for c in rows}
            wins = sum(lab[a] < lab[b] for a, b in edges)
            losses = sum(lab[a] > lab[b] for a, b in edges)
            total = len(rows) * (len(rows) - 1) // 2
            out[reading] = {'days': len(rows), 'declared_pairs': len(edges), 'wins': wins, 'ties': len(edges) - wins - losses,
                            'losses': losses, 'conflict_pairs': len(conflicts) // 2,
                            'all_pair_excess': (wins - losses) / (2 * total) if total else 0.0,
                            'in_claim_accuracy': (wins + 0.5 * (len(edges) - wins - losses)) / len(edges) if edges else None}
        return out


# ------------------------------------------------------------------------------ helpers
def _rank(x):
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def _numeric_leaves(value, prefix=''):
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(_numeric_leaves(v, f'{prefix}{k}.'))
    elif isinstance(value, bool):
        pass
    elif isinstance(value, (int, float)) and math.isfinite(value):
        out[prefix.rstrip('.')] = float(value)
    elif isinstance(value, str) and len(value) <= 40:
        out[prefix.rstrip('.')] = value
    return out
