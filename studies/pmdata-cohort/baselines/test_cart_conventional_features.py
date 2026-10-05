import copy
import unittest

from cart_conventional_features import ConventionalEncoder, conventional_features
import numpy as np


def observation(steps=10):
    return {'date': '2020-01-10', 'weekday': 4,
            'wearable': {'measurements': {'steps_sum': steps}}}


class ConventionalFeatureChecks(unittest.TestCase):
    def test_fixed_bank_no_history_outcome_or_id_dependency(self):
        obs = observation()
        initial = conventional_features(obs)
        self.assertEqual(len(initial), 62)
        obs.update(label=4, participant='p01', history=[{'date': '2020-01-09', 'wearable': {'measurements': {'steps_sum': 999}}}])
        self.assertEqual(conventional_features(obs), initial)

    def test_longest_source_day_sleep_and_midnight_onset(self):
        obs = observation()
        events = [
            {'dateOfSleep': '2020-01-09', 'timeInBed': 999, 'minutesAsleep': 999},
            {'dateOfSleep': '2020-01-10', 'timeInBed': 30, 'minutesAsleep': 20},
            {'dateOfSleep': '2020-01-10', 'timeInBed': 480, 'minutesAsleep': 450,
             'startTime': '2020-01-09T23:30:00', 'endTime': '2020-01-10T07:30:00'}]
        obs['wearable']['sleep_events'] = events
        f = conventional_features(obs)
        self.assertEqual(f['sleep_minutesAsleep'], 450)
        self.assertEqual(f['sleep_onset_minutes'], -30)
        self.assertEqual(f['sleep_wake_minutes'], 450)
        self.assertIsNone(f['sleep_stage_deep'])
        self.assertEqual(f['missing_sleep_stage_deep'], 1)
        events[-1]['startTime'] = '2020-01-10T00:30:00'
        self.assertEqual(conventional_features(obs)['sleep_onset_minutes'], 30)

    def test_missing_and_zero_coverage_and_hourly_variability(self):
        obs = observation(0)
        obs['wearable']['hourly'] = {'steps_sum': [0, None, 5], 'heart_rate_bpm_mean': [60, None, 80],
                                     'heart_rate_bpm_min': [55, None, 70], 'heart_rate_bpm_max': [65, None, 90]}
        f = conventional_features(obs)
        self.assertEqual(f['daily_steps_sum'], 0)
        self.assertEqual(f['missing_daily_steps_sum'], 0)
        self.assertEqual(f['coverage_hours_steps_sum'], 2)
        self.assertEqual(f['heart_sd_hourly_means'], 10)
        self.assertEqual((f['heart_min'], f['heart_max']), (55, 90))
        self.assertIsNone(f['sleep_minutesAsleep'])
        self.assertEqual(f['missing_sleep_minutesAsleep'], 1)

    def test_personal_reference_only_train_and_only_measurements(self):
        train = [{'participant': 'a', 'features': conventional_features(observation(v))} for v in (1, 3)]
        train.append({'participant': 'b', 'features': conventional_features(observation(10))})
        encoder = ConventionalEncoder().fit(train)
        self.assertEqual(len(encoder.names), 87)
        self.assertEqual(len(encoder.relative_indices), 25)
        self.assertFalse(any(k.startswith(('personal_z_calendar', 'personal_z_coverage', 'personal_z_missing')) for k in encoder.names))
        saved = copy.deepcopy(encoder.snapshot())
        rows = [{'participant': p, 'features': conventional_features(observation(v))}
                for p, v in [('a', 4), ('b', 4), ('a', None)]]
        result = encoder.transform(rows)
        z = encoder.names.index('personal_z_daily_steps_sum')
        np.testing.assert_allclose(result[:, z], [2, -6, 0])
        self.assertEqual(encoder.snapshot(), saved)


if __name__ == '__main__':
    unittest.main()
