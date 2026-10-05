"""Checks for the comparison metric, temporal inputs and train-only normalization."""
import copy
import unittest
import numpy as np
from cart_regression import Encoder, day_features, evaluate, features, pair_score, user_weights


class CartChecks(unittest.TestCase):
    def test_ties_and_abstention_match_claim_metric(self):
        score = pair_score([1, 1, 3, 5], [1, 2, 2, 0])
        self.assertEqual((score['wins'], score['ties'], score['losses']), (1, 1, 3))
        self.assertEqual(score['possible_pairs'], 6)
        self.assertAlmostEqual(score['all_pair_excess'], -1/6)
        self.assertAlmostEqual(score['in_claim_accuracy'], .3)
        self.assertEqual(pair_score([1, 3], [2, 2])['declared_pairs'], 0)

    def test_pairs_never_cross_people_and_macro_keeps_abstainers(self):
        rows = [{'participant': 'a', 'label': 1}, {'participant': 'a', 'label': 5},
                {'participant': 'b', 'label': 1}, {'participant': 'b', 'label': 5}]
        r = evaluate(rows, [1, 5, 9, 9])
        self.assertEqual(r['summary']['participants_answered'], 1)
        self.assertEqual(r['summary']['mean_excess_over_answered'], .5)
        self.assertEqual(r['summary']['mean_excess_over_all'], .25)
        self.assertEqual(r['summary']['pooled_wins_ties_losses'], [1, 0, 0])

    def test_encoder_does_not_learn_from_test(self):
        train = [{'participant': 'a', 'features': {'daily_x': 1.0}},
                 {'participant': 'a', 'features': {'daily_x': 3.0}}]
        enc = Encoder().fit(train)
        frozen = copy.deepcopy(enc.snapshot())
        got = enc.transform([{'participant': 'a', 'features': {'daily_x': 100.0}},
                             {'participant': 'a', 'features': {'daily_x': None}}])
        np.testing.assert_allclose(got, [[100, 98], [2, 0]])
        self.assertEqual(enc.snapshot(), frozen)

    def test_equal_user_training_weight(self):
        rows = [{'participant': 'a'}] * 2 + [{'participant': 'b'}] * 5
        w = user_weights(rows)
        self.assertAlmostEqual(sum(w[:2]), sum(w[2:]))

    def test_source_sleep_date_and_history_window(self):
        obs = {'date': '2020-01-10', 'weekday': 4, 'wearable': {'measurements': {'steps_sum': 10},
            'sleep_events': [{'dateOfSleep': '2020-01-09', 'timeInBed': 9999}]},
            'history': [{'date': '2020-01-09', 'wearable': {'measurements': {'steps_sum': 4}}},
                        {'date': '2020-01-03', 'wearable': {'measurements': {'steps_sum': 100}}}]}
        f = features(obs)
        self.assertIsNone(f['main_sleep_timeInBed'])
        self.assertEqual(f['past3_mean_daily_steps_sum'], 4)
        self.assertEqual(f['past7_mean_daily_steps_sum'], 52)
        self.assertEqual(f['today_minus_past3_daily_steps_sum'], 6)
        obs['history'].append({'date': '2020-01-11', 'wearable': {}})
        with self.assertRaises(AssertionError):
            features(obs)

    def test_forbidden_fields_do_not_enter_features(self):
        obs = {'date': '2020-01-10', 'weekday': 4, 'wearable': {}, 'history': []}
        original = features(obs)
        obs.update(label=5, participant='someone', mood=1, stress=2)
        obs['wearable']['measurements'] = {'steps_n_records': 999}
        self.assertEqual(features(obs), original)


if __name__ == '__main__':
    unittest.main()
