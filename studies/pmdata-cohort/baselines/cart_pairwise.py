"""Conventional 87-feature CART trained on within-person day comparisons.

Separate target processes, one CPU. Reuses frozen train-only preprocessing and
day splits from the conventional regression comparator; never edits that run.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

# The shared runner sets numerical-library threads before numpy is loaded.
from cart_regression import (AGENT_RUNS, DEPTHS, HARNESS, SEED, STUDY,
                             agent_reference, one_cpu, sha, write)
from cart_conventional_features import ConventionalEncoder, conventional_features
import numpy as np
import sklearn
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

LEAF_FRACTIONS = (.01, .02, .04)
MARGINS = (0., .1, .2, .4)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pair_indices(rows, different_labels=False):
    """Only pairs inside the supplied day partition and inside one person."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['participant']].append(i)
    left, right, persons = [], [], []
    counts = {}
    for person, positions in sorted(groups.items()):
        positions = np.asarray(positions, dtype=int)
        i, j = np.triu_indices(len(positions), 1)
        a, b = positions[i], positions[j]
        if different_labels:
            labels = np.array([r['label'] for r in rows])
            keep = labels[a] != labels[b]
            a, b = a[keep], b[keep]
        counts[person] = len(a)
        left.extend(a)
        right.extend(b)
        persons.extend([person] * len(a))
    return np.array(left, dtype=int), np.array(right, dtype=int), persons, counts


def pair_features(x, left, right):
    # Difference is computed before float32 conversion, identically in both orders.
    return np.concatenate([x[left], x[right], x[left] - x[right]], axis=1).astype(np.float32)


def training_pairs(rows, x):
    left, right, persons, counts = pair_indices(rows, different_labels=True)
    if not len(left):
        raise ValueError('No non-tied training pairs')
    labels = np.array([r['label'] for r in rows])
    direction = (labels[left] > labels[right]).astype(int)
    half_weight = np.array([1 / (2 * counts[p]) for p in persons])
    matrix = np.concatenate([pair_features(x, left, right), pair_features(x, right, left)])
    return matrix, np.concatenate([direction, 1 - direction]), np.tile(half_weight, 2), counts


def p_first_better(model, matrix):
    if model is None:
        return np.full(len(matrix), .5)
    positive = list(model.classes_).index(1)
    return model.predict_proba(matrix)[:, positive]


def signed_scores(model, forward, reverse):
    # q = (p(A>B) + 1-p(B>A))/2; score = 2q-1. Exact antisymmetry.
    return p_first_better(model, forward) - p_first_better(model, reverse)


def decisions(scores, margin):
    scores = np.asarray(scores)
    return np.where(np.abs(scores) > margin + 1e-12, np.sign(scores), 0).astype(int)


def score_pairs(rows, left, right, persons, scores, margin):
    labels = np.array([r['label'] for r in rows])
    choice = decisions(scores, margin)
    truth = np.sign(labels[left] - labels[right])
    per = {}
    for person in sorted({r['participant'] for r in rows}):
        idx = np.array([p == person for p in persons], dtype=bool)
        n_days = sum(r['participant'] == person for r in rows)
        total = n_days * (n_days - 1) // 2
        assert int(idx.sum()) == total, 'Scoring requires all within-partition pairs'
        keep = idx & (choice != 0)
        net = choice[keep] * truth[keep]
        w, t, l = (int((net == n).sum()) for n in (1, 0, -1))
        per[person] = {'days': n_days, 'possible_pairs': total, 'declared_pairs': w+t+l,
                       'wins': w, 'ties': t, 'losses': l, 'conflict_pairs': 0,
                       'all_pair_excess': (w-l)/(2*total) if total else 0.,
                       'in_claim_accuracy': (w+.5*t)/(w+t+l) if w+t+l else None}
    answered = [r for r in per.values() if r['declared_pairs']]
    w, t, l = [sum(r[k] for r in per.values()) for k in ('wins', 'ties', 'losses')]
    total = sum(r['possible_pairs'] for r in per.values())
    return {'summary': {
        'participants_total': len(per), 'participants_answered': len(answered),
        'positive': sum(r['all_pair_excess'] > 0 for r in answered),
        'negative': sum(r['all_pair_excess'] < 0 for r in answered),
        'zero_answered': sum(r['all_pair_excess'] == 0 for r in answered),
        'mean_excess_over_all': float(np.mean([r['all_pair_excess'] for r in per.values()])),
        'mean_excess_over_answered': float(np.mean([r['all_pair_excess'] for r in answered])) if answered else None,
        'pooled_wins_ties_losses': [w, t, l],
        'in_claim_accuracy': (w+.5*t)/(w+t+l) if w+t+l else None,
        'pair_coverage': (w+t+l)/total if total else 0.}, 'per_participant': per}


def frozen_probability(tree, matrix):
    """Replay the exported tree independently of sklearn's predictor."""
    if tree.get('constant'):
        return np.full(len(matrix), .5)
    column = tree['classes'].index(1)
    result = []
    for row in np.asarray(matrix, dtype=np.float32):
        node = 0
        while tree['children_left'][node] != -1:
            branch = 'children_left' if row[tree['feature'][node]] <= tree['threshold'][node] else 'children_right'
            node = tree[branch][node]
        values = np.asarray(tree['value'][node]).ravel()
        result.append(float(values[column]/values.sum()))
    return np.array(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target', choices=tuple(AGENT_RUNS), required=True)
    ap.add_argument('--source-run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    cpu = one_cpu()
    source = args.source_run.resolve()/args.target
    source_protocol = load(source/'protocol.json')
    assert source_protocol['feature_mode'] == 'conventional'
    assert source_protocol['conventional_encoder_sha256'] == sha(Path(__file__).with_name('cart_conventional_features.py'))
    for relative, digest in source_protocol['source_hashes'].items():
        assert sha(STUDY/relative) == digest, f'Data/adapter changed: {relative}'
    source_frozen = load(source/'frozen-model.json')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'target': args.target,
        'model': 'pooled CART binary classifier on same-person day pairs, gini criterion',
        'source_run': str(source), 'source_model_sha256': sha(source/'frozen-model.json'),
        'source_split_sha256': sha(source/'split.json'),
        'source_hashes': source_protocol['source_hashes'],
        'preprocessing': 'Reuse exactly the frozen conventional 87-column encoder; no refit or feature change.',
        'pair_inputs': '[87 features of A, 87 features of B, 87 A-minus-B differences] = 261 columns',
        'train_pairs': 'All unordered pairs of different-label training days within a person; add both orders. y=1 when A original score > B, meaning A is better. Training ties omitted.',
        'weights': 'Each participant with informative training pairs has total weight 1, equally distributed over ordered pairs; no class balancing beyond reverse augmentation.',
        'partitions': 'Reuse chronological day splits BEFORE pairing. No cross-person or cross-partition pairs.',
        'grid': {'max_depth': DEPTHS, 'min_weight_fraction_leaf': LEAF_FRACTIONS, 'signed_score_abstention_margin': MARGINS, 'all_abstain_candidate': True},
        'leaf_support': 'A fixed fraction of equal-person training weight, rather than transferring a raw day-count cutoff to many dependent pairs.',
        'prediction': 's(A,B)=p_tree(A>B)-p_tree(B>A); choose sign(s) when abs(s)>margin+1e-12, otherwise abstain. q=(s+1)/2 is symmetrized classifier output, not a calibrated posterior.',
        'selection': 'Maximize mean all-pair excess across all validation participants, with abstainers contributing zero. Tie: fewer leaves, shallower depth, larger leaf weight fraction, larger abstention margin.',
        'test': 'All within-person test pairs including true ties (half credit). No individual delivery gate, test tuning, or direction flip. No post-validation refit.',
        'dependency': 'Pairs sharing days are dependent; pair count is not independent evidence count. No pair-level significance claims.',
        'temporal_scope': source_protocol['temporal_scope'],
        'comparison_limit': 'Day features/preprocessing/splits shared with conventional CART. Changes pair representation, learning loss, leaf-weight constraint and validation objective; not a pure loss-only ablation. Pair decisions need not yield a transitive global day ranking.',
        'seed': SEED, 'cpu': cpu, 'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__,
        'model_api_calls': 0, 'script_sha256': sha(Path(__file__)),
        'feature_module_sha256': sha(Path(__file__).with_name('cart_conventional_features.py')),
        'shared_helpers_sha256': sha(Path(__file__).with_name('cart_regression.py'))}
    write(output/'protocol.json', protocol)
    split = load(source/'split.json')
    write(output/'split.json', split)
    os.environ['PSY_TARGET'] = args.target
    sys.path.insert(0, str(HARNESS))
    from psych_agent.tree_data import load_cases
    parts = {k: [] for k in ('train', 'validation', 'test')}
    for person, partition in sorted(split.items()):
        cases = {r['id']: r for group in load_cases(STUDY/'data', person).values() for r in group}
        seen = set()
        for name in parts:
            for item in partition[name]:
                assert item['id'] not in seen
                row = cases[item['id']]
                assert row['date'] == item['date'] and row['participant'] == person
                seen.add(item['id'])
                parts[name].append(row)
    encoder = ConventionalEncoder()
    for key, value in source_frozen['encoder'].items():
        setattr(encoder, key, np.asarray(value) if key == 'global_medians' else value)
    x = {}
    for name in ('train', 'validation'):
        for row in parts[name]:
            row['features'] = conventional_features(row['observation'])
        x[name] = encoder.transform(parts[name])
    pair_names = [prefix+name for prefix in ('A.', 'B.', 'A_minus_B.') for name in encoder.names]
    matrix, labels, weights, pair_counts = training_pairs(parts['train'], x['train'])
    va, vb, vp, _ = pair_indices(parts['validation'])
    vf, vr = pair_features(x['validation'], va, vb), pair_features(x['validation'], vb, va)
    print(json.dumps({'target': args.target, 'training_ordered_pairs': len(labels), 'people_with_training_pairs': sum(n > 0 for n in pair_counts.values()), 'features': len(pair_names)}), flush=True)
    null_score = score_pairs(parts['validation'], va, vb, vp, np.zeros(len(va)), 0.)
    candidates = [{'model_index': 0, 'max_depth': 0, 'min_weight_fraction_leaf': 0., 'margin': 0.,
                   'actual_depth': 0, 'leaves': 1, 'validation': null_score['summary']}]
    models = [None]
    with threadpool_limits(limits=1):
        for depth in DEPTHS:
            for fraction in LEAF_FRACTIONS:
                model = DecisionTreeClassifier(max_depth=depth, min_weight_fraction_leaf=fraction, random_state=SEED)
                model.fit(matrix, labels, sample_weight=weights)
                models.append(model)
                scores = signed_scores(model, vf, vr)
                for margin in MARGINS:
                    metrics = score_pairs(parts['validation'], va, vb, vp, scores, margin)
                    candidates.append({'model_index': len(models)-1, 'max_depth': depth,
                        'min_weight_fraction_leaf': fraction, 'margin': margin,
                        'actual_depth': int(model.get_depth()), 'leaves': int(model.get_n_leaves()),
                        'validation': metrics['summary']})
            print(json.dumps({'target': args.target, 'completed_depth': depth, 'models_fitted': len(models)-1}), flush=True)
    winner = max(range(len(candidates)), key=lambda i: (
        candidates[i]['validation']['mean_excess_over_all'], -candidates[i]['leaves'],
        -candidates[i]['actual_depth'], candidates[i]['min_weight_fraction_leaf'], candidates[i]['margin']))
    selection = candidates[winner]
    model = models[selection['model_index']]
    tree = {'constant': True} if model is None else {
        **{k: getattr(model.tree_, k).tolist() for k in ('children_left', 'children_right', 'feature', 'threshold', 'value', 'n_node_samples', 'weighted_n_node_samples')},
        'classes': model.classes_.tolist()}
    frozen = {'selected': selection, 'candidates': candidates, 'encoder': encoder.snapshot(),
              'pair_feature_names': pair_names, 'tree': tree}
    assert frozen['encoder'] == source_frozen['encoder']
    write(output/'frozen-model.json', frozen)
    frozen_sha = sha(output/'frozen-model.json')
    tree_text = 'All comparisons abstain.\n' if model is None else export_text(model, feature_names=pair_names, decimals=4, show_weights=True)
    (output/'tree.txt').write_text('Raw classifier: class 1 = A better. Final decision combines both input orders; see protocol.\n'+tree_text, encoding='utf-8')
    print(json.dumps({'target': args.target, 'frozen': selection}), flush=True)
    # Only after selection and serialization do test features/pairs enter computation.
    for row in parts['test']:
        row['features'] = conventional_features(row['observation'])
    x_test = encoder.transform(parts['test'])
    ta, tb, tp, _ = pair_indices(parts['test'])
    tf, tr = pair_features(x_test, ta, tb), pair_features(x_test, tb, ta)
    test_scores = signed_scores(model, tf, tr)
    replay_scores = frozen_probability(tree, tf) - frozen_probability(tree, tr)
    np.testing.assert_allclose(test_scores, replay_scores, atol=1e-12, rtol=0)
    np.testing.assert_allclose(test_scores, -signed_scores(model, tr, tf), atol=1e-12, rtol=0)
    result = {'target': args.target, 'model': 'pairwise_conventional_cart', 'selection': selection,
        'day_feature_count': len(encoder.names), 'pair_feature_count': len(pair_names),
        'training_unordered_non_tied_pairs': pair_counts,
        'validation': score_pairs(parts['validation'], va, vb, vp, signed_scores(model, vf, vr), selection['margin']),
        'test': score_pairs(parts['test'], ta, tb, tp, test_scores, selection['margin']),
        'regression_reference': load(source/'evaluation.json')['test'],
        'agent_reference': agent_reference(args.target), 'frozen_sha256': frozen_sha,
        'checks': {'frozen_replay_matches': True, 'order_antisymmetry': True,
                   'encoder_identical_to_regression': True, 'split_identical_to_regression': True},
        'test_pair_predictions': [
            {'participant': person, 'a_id': parts['test'][a]['id'], 'b_id': parts['test'][b]['id'],
             'label_a': parts['test'][a]['label'], 'label_b': parts['test'][b]['label'],
             'signed_score': float(s), 'decision': int(c)}
            for a, b, person, s, c in zip(ta, tb, tp, test_scores, decisions(test_scores, selection['margin']))]}
    for p, row in result['test']['per_participant'].items():
        old = result['regression_reference']['per_participant'][p]
        assert row['days'] == old['days'] and row['possible_pairs'] == old['possible_pairs']
    assert sha(output/'frozen-model.json') == frozen_sha
    assert sha(source/'frozen-model.json') == protocol['source_model_sha256']
    write(output/'evaluation.json', result)
    print(json.dumps({'target': args.target, 'test': result['test']['summary'], 'output': str(output)}), flush=True)


if __name__ == '__main__':
    main()
