import copy
import unittest

# Import the runner first so numerical thread limits precede numpy.
import cart_regression
from cart_raw_features import RawEncoder, raw_features
import numpy as np


class RawFeatureChecks(unittest.TestCase):
    def test_source_values_and_indices_are_preserved(self):
        obs = {'date': '2020-01-10', 'weekday': 4, 'label': 5,
               'participant': 999, 'quality': {'count': 99}, 'wearable': {
                   'measurements': {'steps_sum': 100, 'steps_n_records': 8},
                   'hourly': {'steps_sum': [2, None, 7]},
                   'sleep_events': [{'minutesAsleep': 30, 'startTime': '2020-01-10T12:00:00'},
                                    {'minutesAsleep': 400, 'stages': {'deep': {'minutes': 40}}}]}}
        self.assertEqual(raw_features(obs), {
            'D.weekday': 4., 'D.wearable.measurements.steps_sum': 100.,
            'D.wearable.measurements.steps_n_records': 8.,
            'D.wearable.hourly.steps_sum[0]': 2., 'D.wearable.hourly.steps_sum[2]': 7.,
            'D.wearable.sleep_events[0].minutesAsleep': 30.,
            'D.wearable.sleep_events[1].minutesAsleep': 400.,
            'D.wearable.sleep_events[1].stages.deep.minutes': 40.})

    def test_history_is_calendar_lag_not_average_or_list_position(self):
        obs = {'date': '2020-01-10', 'history': [
            {'date': '2020-01-03', 'wearable': {'measurements': {'steps_sum': 100}}},
            {'date': '2020-01-09', 'wearable': {'measurements': {'steps_sum': 4}}}]}
        self.assertEqual(raw_features(obs), {
            'D-7.wearable.measurements.steps_sum': 100.,
            'D-1.wearable.measurements.steps_sum': 4.})
        obs['history'].append({'date': '2020-01-10'})
        with self.assertRaises(ValueError):
            raw_features(obs)

    def test_train_only_columns_imputation_and_no_personal_transformation(self):
        enc = RawEncoder().fit([
            {'participant': 'a', 'features': {'x': 1., 'y': 4.}},
            {'participant': 'a', 'features': {'x': 3.}},
            {'participant': 'b', 'features': {'x': 100.}}])
        snapshot = copy.deepcopy(enc.snapshot())
        transformed = enc.transform([
            {'participant': 'a', 'features': {'x': 8., 'unseen': 999.}},
            {'participant': 'b', 'features': {'x': 8., 'y': None}},
            {'participant': 'new', 'features': {}}])
        np.testing.assert_allclose(transformed, [[8, 4], [8, 4], [3, 4]])
        self.assertEqual(enc.snapshot(), snapshot)
        self.assertNotIn('personal', snapshot)


if __name__ == '__main__':
    unittest.main()
