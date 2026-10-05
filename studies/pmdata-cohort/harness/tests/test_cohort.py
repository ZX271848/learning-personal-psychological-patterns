"""The cohort harness end to end on real PMData with a scripted researcher (no API): observation, measurements with
and without a learner, fixed and quantile cuts, a tree with a child, person splits interleaved with day splits,
freeze, validation (entry threshold, own-direction delivery), test; and the output policy (no per-person numbers)."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
import cohort_env as ce  # noqa: E402

DATA = HARNESS.parent / 'data'
SCOPE_SLEEP = {'current_paths': ['wearable.sleep_events', 'date'], 'history_paths': ['wearable.sleep_events', 'date'], 'history_days': 7}
SLEEP = {'name': 'sleep_minutes_D', 'description': 'Minutes asleep summed over sleep events whose dateOfSleep equals day D; None if none.',
         'unit': 'minutes', 'input_scope': {'current_paths': ['wearable.sleep_events', 'date'], 'history_paths': [], 'history_days': 0},
         'code': ('def minutes(obs):\n'
                  '    ev = obs["wearable"].get("sleep_events") or []\n'
                  '    d = str(obs.get("date"))[:10]\n'
                  '    vals = [e.get("minutesAsleep") for e in ev if str(e.get("dateOfSleep"))[:10] == d and e.get("minutesAsleep") is not None]\n'
                  '    return float(sum(vals)) if vals else None\n'
                  'def measure(observation, theta):\n'
                  '    return minutes(observation)\n')}
SLEEP_DEV = {'name': 'sleep_minus_baseline', 'description': 'Tonight\'s minutes asleep minus the median over the previous w nights (w learned per person from 3, 5, 7); None without enough history.',
             'unit': 'minutes', 'input_scope': SCOPE_SLEEP, 'parameters': {'window': 'nights of history in the baseline'},
             'code': ('import statistics\n'
                      'def minutes(obs):\n'
                      '    ev = obs["wearable"].get("sleep_events") or []\n'
                      '    d = str(obs.get("date"))[:10]\n'
                      '    vals = [e.get("minutesAsleep") for e in ev if str(e.get("dateOfSleep"))[:10] == d and e.get("minutesAsleep") is not None]\n'
                      '    return float(sum(vals)) if vals else None\n'
                      'def deviation(obs, w):\n'
                      '    today = minutes(obs)\n'
                      '    past = [minutes(h) for h in (obs.get("history") or [])[-w:]]\n'
                      '    past = [v for v in past if v is not None]\n'
                      '    if today is None or len(past) < 2:\n'
                      '        return None\n'
                      '    return today - statistics.median(past)\n'
                      'def fit(rows):\n'
                      '    best = None\n'
                      '    for w in (3, 5, 7):\n'
                      '        pairs = [(deviation(r["observation"], w), r["label"]) for r in rows]\n'
                      '        pairs = [(a, b) for a, b in pairs if a is not None]\n'
                      '        if len(pairs) < 8:\n'
                      '            continue\n'
                      '        xs = [a for a, _ in pairs]\n'
                      '        ys = [b for _, b in pairs]\n'
                      '        mx = statistics.mean(xs)\n'
                      '        my = statistics.mean(ys)\n'
                      '        c = sum((a - mx) * (b - my) for a, b in zip(xs, ys))\n'
                      '        if best is None or c > best[0]:\n'
                      '            best = (c, w)\n'
                      '    return {"window": best[1] if best else 5}\n'
                      'def measure(observation, theta):\n'
                      '    return deviation(observation, int(theta.get("window", 5)))\n')}
OBSERVE = ('import ml\n'
           'def analyze(data):\n'
           '    rows = [r for r in data["rows"] if r["features"]["x"]["value"] is not None]\n'
           '    xs = [r["features"]["x"]["value"] for r in rows]\n'
           '    ys = [r["label"] for r in rows]\n'
           '    t = ml.tree([[v] for v in xs], ys, 1, 4) or {}\n'
           '    s = t.get("split") or {}\n'
           '    return {"days": len(rows), "spearman": ml.spearman(xs, ys), "split_quantile": ml.quantile_of(xs, s.get("threshold")) if s else None}\n')
RAW_OBSERVE = ('def analyze(data):\n'
               '    steps = [r["observation"]["wearable"]["measurements"].get("steps_sum") for r in data["rows"]]\n'
               '    steps = [s for s in steps if s is not None]\n'
               '    return {"days": len(data["rows"]), "mean_steps_above_10k": sum(1 for s in steps if s > 10000) / len(steps) if steps else None}\n')
STEPS_SCOPE = {'current_paths': ['wearable.measurements.steps_sum'], 'history_paths': [], 'history_days': 0}
PROFILE = {'name': 'median_daily_steps', 'description': 'Median of steps_sum over the person\'s days with a value; None with fewer than 5.',
           'unit': 'steps', 'input_scope': STEPS_SCOPE,
           'code': ('import statistics\n'
                    'def profile(rows):\n'
                    '    xs = [r["observation"]["wearable"]["measurements"].get("steps_sum") for r in rows]\n'
                    '    xs = [x for x in xs if x is not None]\n'
                    '    return float(statistics.median(xs)) if len(xs) >= 5 else None\n')}


def forbidden(text, participants):
    return [p for p in participants if p in text]


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.mkdtemp()
        cls.env = ce.Cohort(Path(cls.temp) / 'env', DATA)
        cls.sleep = cls.env.save_measurement(SLEEP)['id']
        cls.dev = cls.env.save_measurement(SLEEP_DEV)['id']

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp, ignore_errors=True)

    def test_schema_split_and_measurement_rules(self):
        s = self.env.schema()
        self.assertEqual(s['participants'], 16)
        for p in self.env.participants:
            parts = self.env.parts[p]
            self.assertEqual(parts['test'], [])
            self.assertLess(parts['train'][-1]['date'], parts['validation'][0]['date'])
        self.assertTrue(self.env.records()[self.dev]['has_fit'])
        self.assertFalse(self.env.records()[self.sleep]['has_fit'])
        with self.assertRaises(ValueError):
            self.env.save_measurement({**SLEEP, 'code': 'def compute(observation):\n    return 1\n'})
        with self.assertRaises(ValueError):
            self.env.save_measurement({**SLEEP, 'code': 'import numpy\ndef measure(observation, theta):\n    return 1\n'})

    def test_observation_outputs_are_pooled_only(self):
        env = self.env
        texts = [json.dumps(env.measurement_summary(self.dev)), json.dumps(env.screen([self.sleep, self.dev]))]
        obs = env.observe({'spec': {'name': 'tree', 'description': 'split quantile', 'code': OBSERVE}, 'bindings': {'x': self.sleep}})
        self.assertIn('split_quantile', obs['pooled'])
        self.assertGreaterEqual(obs['pooled']['days']['participants'], ce.K_MIN_USERS)
        raw = env.observe({'spec': {'name': 'raw', 'description': 'steps share', 'code': RAW_OBSERVE},
                           'input_scope': {'current_paths': ['wearable.measurements.steps_sum'], 'history_paths': [], 'history_days': 0}})
        self.assertIn('mean_steps_above_10k', raw['pooled'])
        texts += [json.dumps(obs), json.dumps(raw)]
        for text in texts:
            self.assertEqual(forbidden(text, env.participants), [], text[:200])
        with self.assertRaises(ValueError):
            env.observe({'spec': {'name': 'x', 'description': 'x', 'code': RAW_OBSERVE}})        # neither scope nor bindings

    def test_tree_with_learner_and_fixed_cut(self):
        env = self.env
        root_card = {'title': 'Short sleep, higher stress', 'kind': 'natural', 'explanation': 'Less sleep, less capacity to cope.',
                     'measurement_id': self.sleep, 'higher_stress_side': 'low'}
        assessed, personal = env.assess(root_card)
        self.assertNotIn('_p_users', json.dumps(assessed))
        self.assertGreaterEqual(assessed['participants_with_enough_days'], ce.K_MIN_USERS)
        root = env.create_node(root_card)['node_id']
        dev_card = {'title': 'Sleeping less than one\'s own baseline, higher stress', 'kind': 'natural', 'explanation': 'A night below the usual leaves a deficit.',
                    'measurement_id': self.dev, 'higher_stress_side': 'low', 'cut': {'mode': 'fixed', 'value': 0}}
        assessed2, personal2 = env.assess(dev_card)
        self.assertEqual(assessed2['quantiles_chosen'], 'fixed cut')
        self.assertIn('window', assessed2['fitted_parameters_pooled'])
        self.assertTrue(all(f['cut'] == 0 and f['theta'].get('window') in (3, 5, 7) for f in personal2.values()))
        dev = env.create_node(dev_card)['node_id']
        child = {'title': 'Within short nights, below-baseline nights, higher stress', 'kind': 'natural', 'explanation': 'x',
                 'measurement_id': self.dev, 'higher_stress_side': 'low', 'cut': {'mode': 'fixed', 'value': 0}}
        try:
            cid = env.create_node(child, root, 'low')['node_id']
        except ValueError:
            cid = None
        tree_text = json.dumps(env.view_tree())
        for private in ('"theta"', 'cross_fitted', '"quantile":', '"train_days"'):              # personal cuts and thetas never shown
            self.assertNotIn(private, tree_text)
        self.assertEqual(forbidden(tree_text, env.participants), [])
        judged = env.judge('validation')
        for nid in (root, dev):
            row = judged['nodes'][nid]
            self.assertIn(row['label'], ('entered', 'not entered', 'undecidable'))
            self.assertEqual(row['label'] == 'entered', row.get('p_positive', 0) > ce.ENTER_T)
            for p, v in row.get('_per_participant', {}).items():
                self.assertEqual(v['delivered'], row['entered'] and v['excess'] > 0)
        fixed = env.judge('validation', 'fixed')
        self.assertTrue(all(f['quantile'] == 0.5 for f in fixed['_fits'][root].values()))
        full = ce.Cohort(Path(self.temp) / 'env', DATA, include_test=True)
        for p in full.participants:
            claims = full.claims(p, 'test', judged)
            self.assertEqual(len(full.parts[p]['test']), claims['nested']['days'])

    def test_multi_researcher_scopes_and_role_documents(self):
        from mcp_server import render_doc
        store = Path(self.temp) / 'env-multi'
        root_env = ce.Cohort(store, DATA, person_splits=False, role='root')
        sleep = root_env.save_measurement(SLEEP)['id']
        card = {'title': 'Short sleep, higher stress', 'kind': 'natural', 'explanation': 'x', 'measurement_id': sleep, 'higher_stress_side': 'low'}
        root = root_env.create_node(card)['node_id']
        self.assertEqual(root_env.tree['nodes'][root]['role'], 'root')
        cond = ce.Cohort(store, DATA, person_splits=False, role='c1', scope=(root, 'low'))       # a fresh process on the shared store
        self.assertIn(sleep, cond.records())                                                       # the measurement library is shared
        desc = cond.describe_scope()
        self.assertEqual(desc['path'][0]['side_you_are_in'], 'low')
        self.assertEqual(forbidden(json.dumps(desc), cond.participants), [])
        with self.assertRaises(ValueError):
            cond.create_node(card, root, 'high')                                                   # outside its condition
        with self.assertRaises(ValueError):
            cond.delete_node(root)                                                                 # another researcher's node
        dev = cond.save_measurement(SLEEP_DEV)['id']
        child_card = {'title': 'Within short nights, below-baseline nights', 'kind': 'natural', 'explanation': 'x', 'measurement_id': dev,
                      'higher_stress_side': 'low', 'cut': {'mode': 'fixed', 'value': 0}}
        child = cond.create_node(child_card)['node_id']                                            # no parent given: placed in the condition
        node = cond.tree['nodes'][child]
        self.assertEqual((node['parent_id'], node['side'], node['role']), (root, 'low', 'c1'))
        root_env.reload()
        self.assertIn(child, root_env.tree['nodes'])                                               # the other process sees it after reload
        self.assertIn(dev, root_env.records())
        other = root_env.create_node({**card, 'title': 'Another root'})['node_id']
        cond.reload()
        visible = {n['id'] for n in cond.visible_nodes()}
        self.assertIn(root, visible); self.assertIn(child, visible); self.assertNotIn(other, visible)   # other branches stay out of view
        self.assertEqual(forbidden(json.dumps(cond.view_tree()), cond.participants), [])
        for name in ('task', 'system-main'):
            text = (HARNESS / 'docs' / f'{name}.md').read_text(encoding='utf-8')
            single, rootdoc, conddoc = (render_doc(text, False, r) for r in (None, 'root', 'condition'))
            for rendered in (single, rootdoc, conddoc):
                self.assertNotIn('<!--', rendered)
            self.assertIn('root-level cards only', rootdoc if name == 'task' else rootdoc.lower().replace('root level of a tree', 'root-level cards only'))
            self.assertIn('Your situation', conddoc)
            self.assertNotIn('Your situation', single)
            self.assertNotIn('Your situation', rootdoc)

    def test_person_split_symmetric_to_day_split(self):
        env = ce.Cohort(Path(self.temp) / 'env-person', DATA)
        sleep = env.save_measurement(SLEEP)['id']
        with self.assertRaises(ValueError):
            env.save_profile({**PROFILE, 'code': 'def analyze(data):\n    return 1\n'})
        prof = env.save_profile(PROFILE)
        self.assertEqual(env.save_profile(PROFILE)['id'], prof['id'])
        summary = env.profile_summary(prof['id'])
        self.assertGreaterEqual(summary['participants_with_values'], ce.K_MIN_USERS)
        self.assertEqual(forbidden(json.dumps(summary), env.participants), [])
        # observe with a moderator view: the same outputs pooled within two groups of people
        obs = env.observe({'spec': {'name': 'raw', 'description': 'steps share', 'code': RAW_OBSERVE}, 'input_scope': STEPS_SCOPE, 'by_profile': prof['id']})
        self.assertEqual(obs['by_profile']['sizes']['low'] + obs['by_profile']['sizes']['high'], obs['participants_run'])
        self.assertIn('mean_steps_above_10k', obs['by_profile']['low'])
        # a person node at the root: no claim, members never shown, at least 5 people per side
        person_card = {'unit': 'person', 'title': 'More active people against less active people', 'explanation': 'Activity level may change what sleep means.',
                       'profile_id': prof['id'], 'cut': {'mode': 'quantile', 'value': 0.5}}
        assessed, members = env.assess(person_card)
        self.assertEqual(set(members['members'].values()) <= {'low', 'high'}, True)
        self.assertEqual(assessed['sides']['low'] + assessed['sides']['high'], assessed['participants_with_a_profile_value'])
        with self.assertRaises(ValueError):
            env.create_node({**person_card, 'cut': {'mode': 'fixed', 'value': 1e9}})          # everyone on one side
        pid = env.create_node(person_card)['node_id']
        tree_text = json.dumps(env.view_tree())
        self.assertEqual(forbidden(tree_text, env.participants), [])
        self.assertNotIn('members', tree_text)
        # a day node under one kind of people, then a person node under a day side (any interleaving)
        day_card = {'title': 'Short sleep, higher stress (active people)', 'kind': 'natural', 'explanation': 'x', 'measurement_id': sleep, 'higher_stress_side': 'low'}
        day = env.create_node(day_card, pid, 'high')['node_id']
        for p in env.participants:
            rows = env.condition_rows(p, 'train', pid, 'high')
            self.assertEqual(bool(rows), members['members'].get(p) == 'high')
        assessed_day, fits_day = env.assess(day_card, pid, 'high')
        self.assertTrue(set(fits_day) <= {p for p, s in members['members'].items() if s == 'high'})
        try:
            nested = env.create_node({**person_card, 'title': 'Active people split again within short nights'}, day, 'low')['node_id']
        except ValueError:
            nested = None                                                                        # too few people on a side: allowed outcome
        self.assertEqual(env.depth(day), 2)
        judged = env.judge('validation')
        self.assertEqual(judged['nodes'][pid]['label'], 'split')
        self.assertNotIn(pid, [nid for nid, d in judged['_delivered'].items() if any(d.values())])
        self.assertTrue(set(judged['nodes'][day].get('_per_participant', {})) <= {p for p, s in members['members'].items() if s == 'high'})
        if nested:
            self.assertEqual(judged['nodes'][nested]['label'], 'split')
        full = ce.Cohort(Path(self.temp) / 'env-person', DATA, include_test=True)
        for p in full.participants:
            self.assertEqual(len(full.parts[p]['test']), full.claims(p, 'test', judged)['nested']['days'])
        with self.assertRaises(ValueError):
            env.revise_node(pid, day_card)                                                        # a revision keeps the unit
        off = ce.Cohort(Path(self.temp) / 'env-off', DATA, person_splits=False)                    # the switch: day nodes only
        with self.assertRaises(ValueError):
            off.save_profile(PROFILE)
        with self.assertRaises(ValueError):
            off.clean_card(person_card)
        self.assertEqual(off.clean_card({**day_card, 'measurement_id': off.save_measurement(SLEEP)['id']})['unit'], 'day')


if __name__ == '__main__':
    unittest.main()
