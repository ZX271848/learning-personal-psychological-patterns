"""The cohort harness on LifeSnaps with a scripted researcher (no API): data contract, pooled-only observation,
a measurement with a learner, a root and a child node, freeze, validation and test; for the target in PSY_TARGET."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
import cohort_env as ce  # noqa: E402
import targets  # noqa: E402

DATA = HARNESS.parent / 'data'
SLEEP_DEV = {'name': 'sleep_minus_usual', 'description': 'minutesAsleep of day D minus the person\'s training median; None when missing.',
             'unit': 'minutes', 'input_scope': {'current_paths': ['wearable.measurements.minutesAsleep'], 'history_paths': [], 'history_days': 0},
             'parameters': {'usual': 'median minutesAsleep on training days'},
             'code': ('import statistics\n'
                      'def fit(rows):\n'
                      '    xs = [r["observation"]["wearable"]["measurements"].get("minutesAsleep") for r in rows]\n'
                      '    xs = [x for x in xs if x is not None]\n'
                      '    return {"usual": statistics.median(xs) if xs else None}\n'
                      'def measure(observation, theta):\n'
                      '    v = observation["wearable"]["measurements"].get("minutesAsleep")\n'
                      '    if v is None or theta.get("usual") is None:\n'
                      '        return None\n'
                      '    return v - theta["usual"]\n')}
WEEKEND = {'name': 'weekend', 'description': '1 on Saturday or Sunday, 0 otherwise.', 'unit': 'flag',
           'input_scope': {'current_paths': ['weekday'], 'history_paths': [], 'history_days': 0},
           'code': 'def measure(observation, theta):\n    return 1.0 if observation["weekday"] >= 5 else 0.0\n'}
STEPS_OBSERVE = ('def analyze(data):\n'
                 '    xs = [r["observation"]["wearable"]["measurements"].get("steps") for r in data["rows"]]\n'
                 '    xs = [x for x in xs if x is not None]\n'
                 '    return {"days": len(data["rows"]), "median_steps": sorted(xs)[len(xs) // 2] if xs else None}\n')


class LifeSnapsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.mkdtemp()
        cls.env = ce.Cohort(Path(cls.temp) / 'env', DATA, person_splits=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp, ignore_errors=True)

    def test_contract_and_tree(self):
        env = self.env
        s = env.schema()
        self.assertEqual(s['participants'], 33)
        for p in env.participants:
            parts = env.parts[p]
            self.assertEqual(parts['test'], [])
            self.assertLess(parts['train'][-1]['date'], parts['validation'][0]['date'])
            self.assertTrue(all(c['label'] in targets.TARGET['classes'] for c in parts['train']))
            for c in parts['train'][:3]:
                text = json.dumps(c['observation'])
                self.assertNotIn('mood', text.lower())                                # no check-in content in an observation
        obs = env.observe({'spec': {'name': 'steps', 'description': 'median steps', 'code': STEPS_OBSERVE},
                           'input_scope': {'current_paths': ['wearable.measurements.steps'], 'history_paths': [], 'history_days': 0}})
        self.assertGreaterEqual(obs['pooled']['median_steps']['participants'], ce.K_MIN_USERS)
        self.assertEqual([p for p in env.participants if p in json.dumps(obs)], [])
        sleep = env.save_measurement(SLEEP_DEV)['id']
        weekend = env.save_measurement(WEEKEND)['id']
        root = env.create_node({'title': 'Weekdays carry the worse state', 'kind': 'natural', 'explanation': 'x', 'measurement_id': weekend,
                                'worse_side': 'low', 'cut': {'mode': 'fixed', 'value': 0}})['node_id']
        try:
            child = env.create_node({'title': 'Less sleep than usual, worse', 'kind': 'natural', 'explanation': 'x', 'measurement_id': sleep,
                                     'worse_side': 'low', 'cut': {'mode': 'fixed', 'value': 0}}, root, 'low')['node_id']
        except ValueError:
            child = None
        view = json.dumps(env.view_tree())
        self.assertEqual([p for p in env.participants if p in view], [])
        judged = env.judge('validation')
        self.assertIn(judged['nodes'][root]['label'], ('entered', 'not entered', 'undecidable'))
        full = ce.Cohort(Path(self.temp) / 'env', DATA, include_test=True, person_splits=False)
        for p in full.participants:
            self.assertEqual(len(full.parts[p]['test']), full.claims(p, 'test', judged)['nested']['days'])
        if child:
            self.assertEqual(env.tree['nodes'][child]['parent_id'], root)


if __name__ == '__main__':
    unittest.main()
