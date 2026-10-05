"""Read frozen CART models; count validation/test support per person without refitting."""
import argparse
import json
import os
import sys
from pathlib import Path

from cart_regression import Encoder, HARNESS, STUDY, evaluate, features, one_cpu, sha, write
import numpy as np


def category(row):
    if not row['declared_pairs']:
        return 'no_comparison'
    if row['all_pair_excess'] > 0:
        return 'positive'
    if row['all_pair_excess'] < 0:
        return 'negative'
    return 'zero'


def counts(per):
    groups = {k: [] for k in ('positive', 'negative', 'zero', 'no_comparison')}
    for person, row in per.items():
        groups[category(row)].append(person)
    return {k: len(v) for k, v in groups.items()}


def frozen_predict(tree, x):
    if 'constant' in tree:
        return np.full(len(x), tree['constant'])
    # sklearn's tree prediction converts input to float32 before applying thresholds.
    x = np.asarray(x, dtype=np.float32)
    preds = []
    for row in x:
        node = 0
        while tree['children_left'][node] != -1:
            side = 'children_left' if row[tree['feature'][node]] <= tree['threshold'][node] else 'children_right'
            node = tree[side][node]
        preds.append(float(np.asarray(tree['value'][node]).ravel()[0]))
    return np.array(preds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target_dir', type=Path)
    a = ap.parse_args()
    one_cpu()
    result = json.loads((a.target_dir/'evaluation.json').read_text(encoding='utf-8'))
    target = result['target']
    encoder_type, feature_fn = Encoder, features
    if result.get('feature_mode') == 'raw':
        from cart_raw_features import RawEncoder, raw_features
        encoder_type, feature_fn = RawEncoder, raw_features
    elif result.get('feature_mode') == 'conventional':
        from cart_conventional_features import ConventionalEncoder, conventional_features
        encoder_type, feature_fn = ConventionalEncoder, conventional_features
    os.environ['PSY_TARGET'] = target
    sys.path.insert(0, str(HARNESS))
    from psych_agent.tree_data import load_cases
    snapshot = json.loads((a.target_dir/'frozen-model.json').read_text(encoding='utf-8'))
    saved_hash = sha(a.target_dir/'frozen-model.json')
    enc = encoder_type()
    for key, value in snapshot['encoder'].items():
        setattr(enc, key, np.asarray(value) if key == 'global_medians' else value)
    split = json.loads((a.target_dir/'split.json').read_text(encoding='utf-8'))
    rows = {'validation': [], 'test': []}
    for person, parts in sorted(split.items()):
        cases = {c['id']: c for pp in load_cases(STUDY/'data', person).values() for c in pp}
        for partition in rows:
            for item in parts[partition]:
                c = cases[item['id']]
                c['features'] = feature_fn(c['observation'])
                rows[partition].append(c)
    predictions = {s: frozen_predict(snapshot['tree'], enc.transform(rs)) for s, rs in rows.items()}
    saved_preds = {r['id']: r['prediction'] for r in result['test_predictions']}
    np.testing.assert_allclose(predictions['test'], [saved_preds[c['id']] for c in rows['test']], atol=1e-12, rtol=0)
    metrics = {s: evaluate(rs, predictions[s]) for s, rs in rows.items()}
    for p, row in metrics['test']['per_participant'].items():
        for key in ('declared_pairs', 'wins', 'ties', 'losses', 'all_pair_excess'):
            assert row[key] == result['test']['per_participant'][p][key]
    categories = ('positive', 'negative', 'zero', 'no_comparison')
    cross = {v: {t: 0 for t in categories} for v in categories}
    for p, v in metrics['validation']['per_participant'].items():
        cross[category(v)][category(metrics['test']['per_participant'][p])] += 1
    out = {'target': target, 'frozen_sha256': saved_hash,
           'definition': 'Support means positive net pair excess, not statistical significance or known true applicability.',
           'no_comparison': 'All predicted test/validation scores equal for that person; the model still predicts scores.',
           'validation_counts': counts(metrics['validation']['per_participant']),
           'test_counts': counts(metrics['test']['per_participant']),
           'validation_to_test_counts': cross, 'validation': metrics['validation'],
           'note': 'Descriptive replay of the already selected tree. Validation selected CART complexity. No personal filtering was added to the official baseline.'}
    assert sha(a.target_dir/'frozen-model.json') == saved_hash
    write(a.target_dir/'person-support.json', out)
    print(json.dumps({k: out[k] for k in ('target', 'validation_counts', 'test_counts', 'validation_to_test_counts')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
