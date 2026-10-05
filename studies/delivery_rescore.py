"""Re-score frozen Agent claims at a new delivery threshold using cached values only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(per, reading):
    vals = [x[reading] for x in per.values()]
    active = [x for x in vals if x['declared_pairs']]
    for v in vals:
        assert v['wins'] + v['ties'] + v['losses'] == v['declared_pairs']
    w, t, l = [sum(v[k] for v in vals) for k in ('wins', 'ties', 'losses')]
    return dict(participants_total=len(vals), participants_answered=len(active),
                positive=sum(v['wins'] > v['losses'] for v in active),
                negative=sum(v['wins'] < v['losses'] for v in active),
                zero_answered=sum(v['wins'] == v['losses'] for v in active),
                no_comparison=len(vals) - len(active),
                pooled_wins_ties_losses=[w, t, l],
                macro_in_claim_accuracy=sum((v['wins'] + .5 * v['ties']) / v['declared_pairs'] for v in active) / len(active) if active else None,
                pooled_in_claim_accuracy=(w + .5 * t) / (w + t + l) if w + t + l else None,
                mean_excess_over_all=sum(v['all_pair_excess'] for v in vals) / len(vals),
                mean_excess_over_answered=sum(v['all_pair_excess'] for v in active) / len(active) if active else None)


def without_population_gate(judged, everyone=False):
    """Keep data sufficiency and frozen fits; never consult a posterior probability."""
    out = {**judged, 'enter_threshold': None, 'nodes': {}, '_delivered': {}}
    for nid, row in judged['nodes'].items():
        eligible = row.get('unit') != 'person' and row.get('label') != 'undecidable'
        if not eligible:
            out['nodes'][nid] = {**row, 'entered': False}
            out['_delivered'][nid] = {}
            continue
        per = row['_per_participant']
        dl = {p: everyone or v['excess'] > 0 for p, v in per.items()}
        out['_delivered'][nid] = dl
        out['nodes'][nid] = {**row, 'entered': True, 'label': 'entered',
                            'delivered_to': int(sum(dl.values())),
                            '_per_participant': {p: {**v, 'delivered': dl[p]} for p, v in per.items()}}
    return out


def require_training_positive(judged):
    """Restrict existing deliveries using each person's saved cross-fitted training evidence."""
    out = {**judged, 'nodes': dict(judged['nodes']), '_delivered': {}}
    evidence = {}
    for nid, deliveries in judged['_delivered'].items():
        dl = dict(deliveries)
        for person, delivered in deliveries.items():
            if not delivered:
                continue
            training = judged['_fits'].get(nid, {}).get(person, {}).get('cross_fitted', {}).get('excess')
            validation = judged['nodes'][nid]['_per_participant'][person]['excess']
            assert validation > 0, 'Training+validation mode requires the individual validation gate.'
            keep = training is not None and training > 0
            dl[person] = keep
            evidence.setdefault(nid, {})[person] = {
                'training_cross_fitted_excess': training,
                'validation_excess': validation, 'delivered': keep,
                'reason': ('both_positive' if keep else 'missing_training_evidence' if training is None
                           else 'training_zero' if training == 0 else 'training_negative')}
        out['_delivered'][nid] = dl
        row = judged['nodes'][nid]
        out['nodes'][nid] = {**row, 'delivered_to': int(sum(dl.values()))}
        if '_per_participant' in row:
            out['nodes'][nid]['_per_participant'] = {
                p: {**v, 'delivered': dl.get(p, False)} for p, v in row['_per_participant'].items()}
    return out, evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study', type=Path, required=True)
    ap.add_argument('--run', required=True)
    gate = ap.add_mutually_exclusive_group(required=True)
    gate.add_argument('--threshold', type=float)
    gate.add_argument('--no-population-gate', action='store_true')
    ap.add_argument('--everyone', action='store_true')
    ap.add_argument('--exclude-phenomenon', action='store_true')
    ap.add_argument('--require-training-positive', action='store_true')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.everyone and a.require_training_positive:
        ap.error('--require-training-positive requires individual validation-positive delivery, not --everyone')
    study = a.study.resolve()
    run = study / 'runs' / a.run
    meta = load(run / 'run.json')
    os.environ['PSY_TARGET'] = meta.get('target', 'stress')
    for key in ('PSY_WORKERS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    for key, default in [('PSY_MIN_LABEL_DAYS', '40'), ('PSY_MIN_GROUP_DAYS', '4')]:
        os.environ[key] = str(meta.get('psy_env', {}).get(key, default))
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    sys.path.insert(0, str(study / 'harness'))
    from cohort_env import Cohort, digest
    from freeze_validate import reassign

    class CachedOnly(Cohort):
        def values_for(self, record, theta, cases):
            store = self.values.get(record['id'] + '|' + digest(theta), {})
            missing = [c['id'] for c in cases if c['id'] not in store]
            if missing:
                raise RuntimeError(f'Cache incomplete: {record["id"]}, {len(missing)} cases; refusing to recompute')
            return {c['id']: store[c['id']] for c in cases}

    files = [run / 'evaluation.json', run / 'judged-validation-fitted.json',
             run / 'env' / 'tree.json', run / 'env' / 'measurements.json', run / 'env' / 'fits.json']
    hashes = {str(p): sha(p) for p in files}
    official = load(run / 'evaluation.json')
    frozen = load(run / 'judged-validation-fitted.json')
    reference_threshold = 0.0 if a.no_population_gate else a.threshold
    judged = reassign(frozen, reference_threshold, everyone=a.everyone)
    delivery = 'everyone' if a.everyone else 'own_direction'
    reference_key = next(k for k in official['sweep']
                         if k.split('|')[1] == delivery and float(k.split('|')[0]) == reference_threshold)
    reference = official['sweep'][reference_key]
    with tempfile.TemporaryDirectory(prefix='delivery-rescore-') as tmp:
        scratch = Path(tmp)
        for name in ('tree.json', 'measurements.json', 'fits.json', 'profiles.json'):
            p = run / 'env' / name
            if p.exists():
                shutil.copy2(p, scratch / name)
        for p in (run / 'env').glob('values-cache*.jsonl'):
            if os.name == 'nt':
                shutil.copy2(p, scratch / p.name)
            else:
                (scratch / p.name).symlink_to(p)
        env = CachedOnly(scratch, study / 'data', include_test=True)
        per = {p: env.claims(p, 'test', judged) for p in env.participants}
        summaries = {r: summarize(per, r) for r in ('nested', 'flat')}
        entered = [nid for nid, row in judged['nodes'].items() if row.get('entered')]
        assert len(entered) == reference['cards_entered']
        s = summaries['nested']
        for k in ('participants_answered', 'positive', 'negative', 'pooled_wins_ties_losses'):
            assert s[k] == reference[k], (k, s[k], reference[k])
        if s['mean_excess_over_answered'] is not None:
            assert abs(s['mean_excess_over_answered'] - reference['mean_excess_over_answered']) <= .000051
        else:
            assert reference['mean_excess_over_answered'] is None
        reference_summaries = summaries
        zero_probability_nodes_added = []
        if a.no_population_gate:
            unfiltered = without_population_gate(frozen, everyone=a.everyone)
            unfiltered_entered = [nid for nid, row in unfiltered['nodes'].items() if row.get('entered')]
            zero_probability_nodes_added = [nid for nid in unfiltered_entered if nid not in entered]
            if unfiltered['_delivered'] != judged['_delivered']:
                per = {p: env.claims(p, 'test', unfiltered) for p in env.participants}
                summaries = {r: summarize(per, r) for r in ('nested', 'flat')}
                s = summaries['nested']
            judged, entered = unfiltered, unfiltered_entered
        baseline_summaries = summaries
        excluded = [nid for nid in entered if env.tree['nodes'][nid]['card'].get('kind') == 'phenomenon'] if a.exclude_phenomenon else []
        removed_deliveries = {nid: sum(judged['_delivered'][nid].values()) for nid in excluded}
        if excluded:
            judged = {**judged, '_delivered': {
                nid: (dict.fromkeys(dl, False) if nid in excluded else dl)
                for nid, dl in judged['_delivered'].items()}}
            # A suppressed declaration still supplies the frozen context of its children.
            per = {p: env.claims(p, 'test', judged) for p in env.participants}
            summaries = {r: summarize(per, r) for r in ('nested', 'flat')}
            s = summaries['nested']
        entered = [nid for nid in entered if nid not in excluded]
        before_training_summaries = summaries
        before_training_per = per
        training_evidence = {}
        if a.require_training_positive:
            judged, training_evidence = require_training_positive(judged)
            per = {p: env.claims(p, 'test', judged) for p in env.participants}
            summaries = {r: summarize(per, r) for r in ('nested', 'flat')}
            s = summaries['nested']
        training_counts = {reason: sum(v['reason'] == reason for ev in training_evidence.values() for v in ev.values())
                           for reason in ('both_positive', 'training_negative', 'training_zero', 'missing_training_evidence')}
        cards_with_deliveries = sum(any(judged['_delivered'].get(nid, {}).values()) for nid in entered)
        assert all(sha(Path(p)) == h for p, h in hashes.items())
        out = dict(dataset=study.name, target=meta.get('target', 'stress'), run=a.run,
                   cohort_settings={key: os.environ[key] for key in ('PSY_MIN_LABEL_DAYS', 'PSY_MIN_GROUP_DAYS')},
                   threshold=a.threshold, population_gate=not a.no_population_gate,
                   strict_greater_than=not a.no_population_gate, delivery=delivery,
                   reference_sweep_key=reference_key, reference_sweep_summary=reference_summaries,
                   zero_probability_nodes_added=zero_probability_nodes_added,
                   exclude_phenomenon=a.exclude_phenomenon, excluded_entered_phenomenon_nodes=excluded,
                   removed_phenomenon_deliveries=removed_deliveries, before_exclusion_summary=baseline_summaries,
                   require_training_positive=a.require_training_positive,
                   training_evidence_definition='Frozen fit cross_fitted.excess for this person and this card in its ancestor context.',
                   training_gate_counts=training_counts, training_gate_evidence=training_evidence,
                   before_training_gate_summary=before_training_summaries,
                   before_training_gate_per_participant=before_training_per,
                   eligibility=('Retain the existing person/day evidence requirements; ' +
                                ('do not filter on individual direction.' if a.everyone else
                                 'deliver only if both individual cross-fitted training and validation excess are positive.' if a.require_training_positive else
                                 'deliver only if the individual validation excess is positive.')),
                   cards_entered=len(entered), cards_with_deliveries=cards_with_deliveries, entered_node_ids=entered, summary=summaries,
                   per_participant=per, source_hashes=hashes,
                   checks=dict(matches_saved_threshold_sweep=True, original_artifacts_unchanged=True,
                               cached_measurements_only=True, new_fits=0, new_model_calls=0))
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'target': out['target'], 'cards': out['cards_entered'],
                          'cards_with_deliveries': cards_with_deliveries, 'training_gate_counts': training_counts,
                          'excluded_phenomena': len(excluded),
                          'zero_probability_nodes_added': zero_probability_nodes_added, **s}), flush=True)


if __name__ == '__main__':
    main()
