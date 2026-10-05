"""LifeSnaps CART baselines. Each CLI invocation handles one target and one method."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from cart_features import COMMON, FEATURE_PROTOCOL, LifeSnapsEncoder, features
import cart_regression as R
import cart_pairwise as P
import numpy as np
import sklearn
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

STUDY = Path(__file__).resolve().parents[1]
HARNESS = STUDY / 'harness'
RUNS = {'valence': 'multi-valence-20261004-041807', 'tiredness': 'multi-tiredness-20261004-041809'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def summarize(per):
    """Both person-equally-weighted accuracy and pooled-pair accuracy, clearly separated."""
    answered = [v for v in per.values() if v['declared_pairs']]
    w, t, l = [sum(v[k] for v in per.values()) for k in ('wins', 'ties', 'losses')]
    total = sum(v['days'] * (v['days'] - 1) // 2 for v in per.values())
    return {
        'participants_total': len(per), 'participants_answered': len(answered),
        'positive': sum(v['wins'] > v['losses'] for v in answered),
        'negative': sum(v['wins'] < v['losses'] for v in answered),
        'zero_answered': sum(v['wins'] == v['losses'] for v in answered),
        'no_comparison': len(per) - len(answered),
        'macro_in_claim_accuracy': float(np.mean([v['in_claim_accuracy'] for v in answered])) if answered else None,
        'pooled_in_claim_accuracy': (w + .5*t)/(w+t+l) if w+t+l else None,
        'mean_excess_over_all': float(np.mean([v['all_pair_excess'] for v in per.values()])),
        'mean_excess_over_answered': float(np.mean([v['all_pair_excess'] for v in answered])) if answered else None,
        'pooled_wins_ties_losses': [w, t, l], 'possible_pairs': total,
        'pair_coverage': (w+t+l)/total if total else 0,
        'macro_pair_coverage': float(np.mean([v['declared_pairs']/(v['days']*(v['days']-1)/2) if v['days'] > 1 else 0 for v in per.values()]))}


def agent_reference(target):
    path = STUDY / 'runs' / RUNS[target] / 'evaluation.json'
    d = load(path)
    assert d['enter_threshold'] == .5
    per = {p: v['nested'] for p, v in d['test']['fitted']['per_participant'].items()}
    return {'run': RUNS[target], 'evaluation_sha256': R.sha(path),
            'threshold': .5, 'reading': 'nested', 'delivery': 'own positive validation direction',
            'summary': summarize(per), 'per_participant': per}


def load_parts(target):
    os.environ['PSY_TARGET'] = target
    sys.path.insert(0, str(HARNESS))
    from psych_agent.tree_data import load_cases
    from targets import TARGET
    participants = sorted(load(STUDY/'data/manifest.json')['participants'])
    parts = {k: [] for k in ('train', 'validation', 'test')}
    split = {}
    for person in participants:
        rows = sorted([r for group in load_cases(STUDY/'data', person).values() for r in group], key=lambda r: r['date'])
        a, b = int(len(rows)*.6), int(len(rows)*(.6+.2))
        subsets = dict(train=rows[:a], validation=rows[a:b], test=rows[b:])
        split[person] = {k: [{'id': r['id'], 'date': r['date']} for r in v] for k, v in subsets.items()}
        for k, v in subsets.items():
            parts[k].extend(v)
        assert len({r['id'] for r in rows}) == len(rows)
    return parts, split, TARGET['scale']


def regression(parts, encoder, output):
    x = {k: encoder.transform(parts[k]) for k in ('train', 'validation')}
    y = {k: np.array([r['label'] for r in parts[k]]) for k in x}
    weights = {k: R.user_weights(parts[k]) for k in x}
    constant = float(np.average(y['train'], weights=weights['train']))
    models, records = [], []
    for depth, leaf in [(0, 0)] + [(d, l) for d in R.DEPTHS for l in R.MIN_LEAVES]:
        model = None if depth == 0 else DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=R.SEED)
        if model is not None:
            model.fit(x['train'], y['train'], sample_weight=weights['train'])
        pred = np.full(len(y['validation']), constant) if model is None else model.predict(x['validation'])
        models.append(model)
        records.append({'max_depth': depth, 'min_samples_leaf': leaf,
            'actual_depth': 0 if model is None else int(model.get_depth()), 'leaves': 1 if model is None else int(model.get_n_leaves()),
            'validation_macro_mse': float(np.average((y['validation']-pred)**2, weights=weights['validation']))})
    win = min(range(len(records)), key=lambda i: (records[i]['validation_macro_mse'], records[i]['leaves'], records[i]['actual_depth'], -records[i]['min_samples_leaf']))
    model, selected = models[win], records[win]
    tree = {'constant': constant} if model is None else {k: getattr(model.tree_, k).tolist() for k in ('children_left', 'children_right', 'feature', 'threshold', 'value', 'n_node_samples', 'weighted_n_node_samples')}
    R.write(output/'frozen-model.json', {'selected': selected, 'candidates': records, 'encoder': encoder.snapshot(), 'tree': tree})
    frozen_sha = R.sha(output/'frozen-model.json')
    (output/'tree.txt').write_text(f'Constant prediction: {constant:.6f}\n' if model is None else export_text(model, feature_names=encoder.names, decimals=4), encoding='utf-8')
    print(json.dumps({'phase': 'frozen', 'method': 'regression', 'selected': selected}), flush=True)
    # Test feature computation begins after model and all preprocessing are frozen.
    for row in parts['test']:
        row['features'] = features(row['observation'])
    x['test'] = encoder.transform(parts['test'])
    predictions = {k: np.full(len(parts[k]), constant) if model is None else model.predict(v) for k, v in x.items()}
    result = {'selection': selected, 'feature_count': len(encoder.names), 'frozen_sha256': frozen_sha,
        **{k: R.evaluate(parts[k], pred) for k, pred in predictions.items()},
        'test_predictions': [{'id': r['id'], 'participant': r['participant'], 'label': r['label'], 'prediction': float(v)} for r,v in zip(parts['test'],predictions['test'])]}
    replay = []
    for row in np.asarray(x['test'], dtype=np.float32):
        if model is None:
            replay.append(constant)
            continue
        node = 0
        while tree['children_left'][node] != -1:
            node = tree['children_left' if row[tree['feature'][node]] <= tree['threshold'][node] else 'children_right'][node]
        replay.append(float(np.array(tree['value'][node]).ravel()[0]))
    np.testing.assert_allclose(predictions['test'], replay, atol=1e-12, rtol=0)
    result['checks'] = {'frozen_tree_replay_matches': True}
    return result


def pairwise(parts, encoder, output):
    x = {k: encoder.transform(parts[k]) for k in ('train', 'validation')}
    matrix, labels, weights, pair_counts = P.training_pairs(parts['train'], x['train'])
    va, vb, vp, _ = P.pair_indices(parts['validation'])
    vf, vr = P.pair_features(x['validation'], va, vb), P.pair_features(x['validation'], vb, va)
    null = P.score_pairs(parts['validation'], va, vb, vp, np.zeros(len(va)), 0)['summary']
    models = [None]
    records = [{'model_index': 0, 'max_depth': 0, 'actual_depth': 0, 'leaves': 1, 'min_weight_fraction_leaf': 0, 'margin': 0, 'validation': null}]
    print(json.dumps({'ordered_training_pairs': len(labels), 'pair_features': matrix.shape[1]}), flush=True)
    for depth in R.DEPTHS:
        for fraction in P.LEAF_FRACTIONS:
            model = DecisionTreeClassifier(max_depth=depth, min_weight_fraction_leaf=fraction, random_state=R.SEED)
            model.fit(matrix, labels, sample_weight=weights)
            models.append(model)
            scores = P.signed_scores(model, vf, vr)
            for margin in P.MARGINS:
                metrics = P.score_pairs(parts['validation'], va, vb, vp, scores, margin)
                records.append({'model_index': len(models)-1, 'max_depth': depth, 'actual_depth': int(model.get_depth()),
                    'leaves': int(model.get_n_leaves()), 'min_weight_fraction_leaf': fraction, 'margin': margin, 'validation': metrics['summary']})
        print(json.dumps({'completed_depth': depth}), flush=True)
    win = max(range(len(records)), key=lambda i: (records[i]['validation']['mean_excess_over_all'], -records[i]['leaves'], -records[i]['actual_depth'], records[i]['min_weight_fraction_leaf'], records[i]['margin']))
    selected = records[win]
    model = models[selected['model_index']]
    tree = {'constant': True} if model is None else {**{k: getattr(model.tree_, k).tolist() for k in ('children_left','children_right','feature','threshold','value','n_node_samples','weighted_n_node_samples')}, 'classes': model.classes_.tolist()}
    names = [prefix + name for prefix in ('A.', 'B.', 'A_minus_B.') for name in encoder.names]
    R.write(output/'frozen-model.json', {'selected': selected, 'candidates': records, 'encoder': encoder.snapshot(), 'pair_feature_names': names, 'tree': tree})
    frozen_sha = R.sha(output/'frozen-model.json')
    text = 'All comparisons abstain.\n' if model is None else export_text(model, feature_names=names, decimals=4, show_weights=True)
    (output/'tree.txt').write_text('Raw classifier: class 1 = A better. Final prediction combines both orders.\n'+text, encoding='utf-8')
    print(json.dumps({'phase': 'frozen', 'method': 'pairwise', 'selected': selected}), flush=True)
    for row in parts['test']:
        row['features'] = features(row['observation'])
    xt = encoder.transform(parts['test'])
    ta, tb, tp, _ = P.pair_indices(parts['test'])
    tf, tr = P.pair_features(xt, ta, tb), P.pair_features(xt, tb, ta)
    scores = P.signed_scores(model, tf, tr)
    np.testing.assert_allclose(scores, P.frozen_probability(tree, tf)-P.frozen_probability(tree, tr), atol=1e-12, rtol=0)
    np.testing.assert_allclose(scores, -P.signed_scores(model, tr, tf), atol=1e-12, rtol=0)
    return {'selection': selected, 'feature_count': len(encoder.names), 'pair_feature_count': len(names), 'frozen_sha256': frozen_sha,
        'training_unordered_non_tied_pairs': pair_counts,
        'validation': P.score_pairs(parts['validation'], va, vb, vp, P.signed_scores(model, vf, vr), selected['margin']),
        'test': P.score_pairs(parts['test'], ta, tb, tp, scores, selected['margin']),
        'checks': {'frozen_tree_replay_matches': True, 'order_antisymmetry': True},
        'test_pair_predictions': [{'participant': p, 'a_id': parts['test'][a]['id'], 'b_id': parts['test'][b]['id'],
            'label_a': parts['test'][a]['label'], 'label_b': parts['test'][b]['label'], 'signed_score': float(s), 'decision': int(c)}
            for a,b,p,s,c in zip(ta,tb,tp,scores,P.decisions(scores,selected['margin']))]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target', choices=tuple(RUNS), required=True)
    ap.add_argument('--method', choices=('regression', 'pairwise'), required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--regression', type=Path, help='Frozen regression target directory; required for pairwise.')
    args = ap.parse_args()
    if args.method == 'pairwise' and not args.regression:
        ap.error('--regression is required for pairwise')
    cpu = R.one_cpu()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_paths = [HARNESS/'psych_agent/tree_data.py', HARNESS/'psych_agent/data.py', HARNESS/'targets.py', HARNESS/'cohort_env.py']
    source_paths += sorted((STUDY/'data').rglob('*.json')) + sorted((STUDY/'data').rglob('*.jsonl'))
    hashes = {p.relative_to(STUDY).as_posix(): R.sha(p) for p in source_paths}
    protocol = {'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset': 'LifeSnaps', 'target': args.target,
        'method': args.method, 'features': FEATURE_PROTOCOL, 'split': 'Within person, sorted target-labelled dates; first int(.6*n) train, next to int((.6+.2)*n) validation, remainder test. Exactly the Cohort formula.',
        'regression': {'training': 'Squared error, equal total weight per person', 'depth': R.DEPTHS, 'min_samples_leaf': R.MIN_LEAVES,
            'selection': 'Lowest equal-person validation MSE, ties fewer leaves/shallower/larger min leaf; constant train-mean candidate included. Equal predicted scores abstain in test pairs.'},
        'pairwise': {'training': 'Within-person non-tied train-day pairs, both orders, total weight one per informative person, CART gini.',
            'inputs': '113 columns of A, 113 of B, 113 A-minus-B differences = 339; reuse frozen regression encoder exactly.',
            'depth': R.DEPTHS, 'min_weight_fraction_leaf': P.LEAF_FRACTIONS, 'margin': P.MARGINS,
            'prediction': 's=p(A better)-p(B better); sign(s) only if abs(s)>margin+1e-12. Class 1 means higher original label/better state. Not a calibrated posterior.',
            'selection': 'Max equal-person validation all-pair excess, ties fewer leaves/shallower/larger leaf fraction/larger margin; all-abstain candidate included.'},
        'test': 'Frozen after validation, no refit. Every within-person test pair; true ties half credit, equal predictions abstain. No person delivery filter. Report macro accuracy among people with claims plus pooled accuracy and coverage.',
        'limitations': 'End-to-end comparators; pairwise changes representation, loss, leaf support and validation objective, not only loss. Dependent pairs are not independent sample size. No causal or forecasting claims.',
        'source_hashes': hashes, 'feature_sha256': R.sha(Path(__file__).with_name('cart_features.py')),
        'runner_sha256': R.sha(Path(__file__)), 'shared_sha256': {k: R.sha(COMMON/k) for k in ('cart_regression.py','cart_pairwise.py')},
        'seed': R.SEED, 'cpu': cpu, 'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__, 'model_api_calls': 0}
    source_frozen = None
    if args.regression:
        src = args.regression.resolve()
        sp = load(src/'protocol.json')
        assert sp['target'] == args.target and sp['method'] == 'regression'
        assert sp['source_hashes'] == hashes and sp['feature_sha256'] == protocol['feature_sha256']
        source_frozen = load(src/'frozen-model.json')
        protocol['regression_source'] = str(src)
        protocol['regression_frozen_sha256'] = R.sha(src/'frozen-model.json')
    R.write(out/'protocol.json', protocol)
    parts, split, scale = load_parts(args.target)
    if args.regression:
        assert split == load(src/'split.json')
    R.write(out/'split.json', split)
    for k in ('train','validation'):
        for row in parts[k]:
            row['features'] = features(row['observation'])
    encoder = LifeSnapsEncoder()
    if source_frozen:
        for k,v in source_frozen['encoder'].items():
            setattr(encoder, k, np.array(v) if k == 'global_medians' else v)
    else:
        encoder.fit(parts['train'])
    assert len(encoder.names) == 113
    print(json.dumps({'target': args.target, 'method': args.method, 'people': len(split), 'days': {k:len(v) for k,v in parts.items()}, 'scale': scale}), flush=True)
    with threadpool_limits(limits=1):
        result = regression(parts,encoder,out) if args.method == 'regression' else pairwise(parts,encoder,out)
    result.update(target=args.target, method=args.method, agent_reference=agent_reference(args.target))
    for k in ('train','validation','test'):
        if k in result:
            result[k]['comparison_summary'] = summarize(result[k]['per_participant'])
    for person, metric in result['test']['per_participant'].items():
        assert metric['days'] == result['agent_reference']['per_participant'][person]['days']
    assert R.sha(out/'frozen-model.json') == result['frozen_sha256']
    if source_frozen:
        assert load(out/'frozen-model.json')['encoder'] == source_frozen['encoder']
        assert R.sha(src/'frozen-model.json') == protocol['regression_frozen_sha256']
        result['checks'].update(encoder_identical_to_regression=True, split_identical_to_regression=True)
    result['checks']['agent_test_day_counts_match'] = True
    R.write(out/'evaluation.json', result)
    print(json.dumps({'completed': str(out), 'test': result['test']['comparison_summary']}), flush=True)


if __name__ == '__main__':
    main()
