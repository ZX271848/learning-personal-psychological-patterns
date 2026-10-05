import unittest
import numpy as np
from cart_features import features, LifeSnapsEncoder


def obs(steps=10, hours=None):
    return {'weekday': 2, 'wearable': {'measurements': {'steps': steps, 'daily_temperature_variation': -0.8},
            'hourly': {'bpm': hours or [60, 80, None], 'steps': [0, None, 3]}}}


class FeaturesTest(unittest.TestCase):
    def test_missing_zero_signed_and_schema(self):
        f = features(obs())
        self.assertEqual(len(f), 80)
        self.assertEqual(f['daily_daily_temperature_variation'], -0.8)
        self.assertEqual(f['coverage_hours_steps'], 2)
        self.assertEqual(f['heart_sd_hourly_means'], 10)
        self.assertEqual(f['missing_daily_minutesAsleep'], 1)
        self.assertEqual(features(obs(0))['missing_daily_steps'], 0)
        self.assertIsNone(features(obs(hours=[60, None]))['heart_sd_hourly_means'])

    def test_no_outcome_or_history_features(self):
        o = obs()
        before = features(o)
        o.update(label=3, participant='secret', date='2020-01-01', history=[obs(99999)])
        o['wearable']['measurements']['mood_score'] = 7
        self.assertEqual(features(o), before)

    def test_personal_train_reference_not_test(self):
        rows = [{'participant': 'a', 'features': features(obs(x))} for x in (10, 30)]
        enc = LifeSnapsEncoder().fit(rows)
        frozen = enc.snapshot()
        test = [{'participant': 'a', 'features': features(obs(50))}]
        transformed = enc.transform(test)
        self.assertEqual(len(enc.names), 113)
        self.assertEqual(transformed[0, enc.names.index('personal_z_daily_steps')], 3)
        self.assertEqual(enc.snapshot(), frozen)
        self.assertTrue(np.isfinite(transformed).all())


if __name__ == '__main__':
    unittest.main()
