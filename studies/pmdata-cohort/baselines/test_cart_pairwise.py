import unittest

from cart_pairwise import (decisions, frozen_probability, pair_features, pair_indices,
                           score_pairs, signed_scores, training_pairs)
from cart_regression import pair_score
import numpy as np
from sklearn.tree import DecisionTreeClassifier


class PairwiseChecks(unittest.TestCase):
    def test_pairs_do_not_cross_people_and_training_excludes_only_ties(self):
        rows = [{'participant': 'a', 'label': 1}, {'participant': 'a', 'label': 1},
                {'participant': 'a', 'label': 3}, {'participant': 'b', 'label': 2},
                {'participant': 'b', 'label': 4}]
        left, right, persons, counts = pair_indices(rows)
        self.assertEqual(list(zip(left, right)), [(0, 1), (0, 2), (1, 2), (3, 4)])
        x = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
        matrix, y, weights, counts = training_pairs(rows, x)
        self.assertEqual(counts, {'a': 2, 'b': 1})
        self.assertEqual(matrix.shape, (6, 6))
        np.testing.assert_array_equal(y[:3], 1-y[3:])
        self.assertAlmostEqual(float(weights[[0, 1, 3, 4]].sum()), 1.)
        self.assertAlmostEqual(float(weights[[2, 5]].sum()), 1.)
        np.testing.assert_array_equal(matrix[:3, 4:], -matrix[3:, 4:])
        # A second partition cannot reference the first partition's rows.
        l2, r2, _, _ = pair_indices(rows[3:])
        self.assertEqual(list(zip(l2, r2)), [(0, 1)])

    def test_scoring_matches_existing_metric_including_ties_and_abstention(self):
        rows = [{'participant': 'a', 'label': v} for v in (1, 1, 3, 5)]
        pred = np.array([1, 2, 2, 0])
        left, right, people, _ = pair_indices(rows)
        scores = np.sign(pred[left]-pred[right])
        scored = score_pairs(rows, left, right, people, scores, 0.)['per_participant']['a']
        old = pair_score([r['label'] for r in rows], pred)
        for key in ('possible_pairs', 'declared_pairs', 'wins', 'ties', 'losses', 'all_pair_excess', 'in_claim_accuracy'):
            self.assertEqual(scored[key], old[key])

    def test_macro_denominator_keeps_abstaining_people(self):
        rows = [{'participant': p, 'label': y} for p in ('a', 'b') for y in (1, 5)]
        left, right, people, _ = pair_indices(rows)
        result = score_pairs(rows, left, right, people, [-1., 0.], 0.)
        self.assertEqual(result['summary']['mean_excess_over_all'], .25)
        self.assertEqual(result['summary']['mean_excess_over_answered'], .5)
        self.assertEqual(result['summary']['participants_answered'], 1)

    def test_symmetry_margin_and_frozen_replay(self):
        rows = [{'participant': 'a', 'label': v} for v in (1, 3, 2, 4)]
        x = np.array([[1.], [4.], [3.], [2.]])
        matrix, y, weights, _ = training_pairs(rows, x)
        model = DecisionTreeClassifier(max_depth=2, random_state=1729).fit(matrix, y, sample_weight=weights)
        left, right, _, _ = pair_indices(rows)
        forward, reverse = pair_features(x, left, right), pair_features(x, right, left)
        s = signed_scores(model, forward, reverse)
        np.testing.assert_allclose(s, -signed_scores(model, reverse, forward))
        tree = {k: getattr(model.tree_, k).tolist() for k in ('children_left', 'children_right', 'feature', 'threshold', 'value')}
        tree['classes'] = model.classes_.tolist()
        np.testing.assert_allclose(s, frozen_probability(tree, forward)-frozen_probability(tree, reverse))
        np.testing.assert_array_equal(decisions([-.3, -.2, 0., .2, .3], .2), [-1, 0, 0, 0, 1])
        np.testing.assert_array_equal(signed_scores(None, forward, reverse), np.zeros(len(left)))


if __name__ == '__main__':
    unittest.main()
