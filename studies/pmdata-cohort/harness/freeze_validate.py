"""Freeze a run's tree and apply validation once: per day node, every person's frozen cut on their validation days
inside the full condition (people selected by person nodes, days by day nodes), the random-effects fit over
participants (layer 1: P(mu > 0); layer 2: P(new person > 0)); a node enters the delivered set when layer 1
exceeds the threshold; an entered node is delivered to a person when their own validation excess is positive.
Then the sealed test days are evaluated once (this is the only place test data is loaded). No model is called.

    <python> -X utf8 harness/freeze_validate.py <run_id> [--t 0.5] [--sweep 0.5 0.6 0.7 0.8 0.9]

Writes <run>/judged-validation-{fitted,fixed}.json, <run>/evaluation.json and prints the report. The sweep is
reported for the fitted arm: the same validation numbers under other entry thresholds, and "everyone" delivery
(every person with the condition receives every entered card) as a reference.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(HERE))

def _target_from_run(argv, flag=None):
    """Before anything reads PSY_TARGET: an existing run's target, recorded in its run.json, decides it."""
    run_id = None
    if flag and flag in argv and argv.index(flag) + 1 < len(argv):
        run_id = argv[argv.index(flag) + 1]
    elif flag is None:
        run_id = next((a for a in argv[1:] if not a.startswith('-')), None)
    if run_id:
        meta = Path(__file__).resolve().parents[1] / 'runs' / run_id / 'run.json'
        if meta.exists():
            target = json.loads(meta.read_text(encoding='utf-8')).get('target', 'stress')
            if os.environ.get('PSY_TARGET', target) != target:
                raise SystemExit(f'run {run_id} studies {target}; PSY_TARGET says {os.environ["PSY_TARGET"]}')
            os.environ['PSY_TARGET'] = target
            for key, value in (json.loads(meta.read_text(encoding='utf-8')).get('psy_env') or {}).items():
                os.environ.setdefault(key, value)     # the switches the run was started with


_target_from_run(sys.argv)
from cohort_env import Cohort, ENTER_T, REPORT_T  # noqa: E402


def strip(judged):
    return {'partition': judged['partition'], 'variant': judged['variant'], 'enter_threshold': judged['enter_threshold'],
            'nodes': {nid: {k: v for k, v in row.items() if not k.startswith('_')} for nid, row in judged['nodes'].items()}}


def evaluate(env, judged, test_judged):
    """Test outcome of one delivery assignment: per person pooled claims, per entered node delivered against not."""
    per_user = {p: env.claims(p, 'test', judged) for p in env.participants}
    per_node = {}
    for nid, row in judged['nodes'].items():
        if row.get('unit') == 'person':
            per_node[nid] = {'title': row.get('title'), 'unit': 'person', 'sides': row.get('sides')}
            continue
        per_v, dl = row.get('_per_participant', {}), judged['_delivered'].get(nid, {})
        per_t = test_judged['nodes'].get(nid, {}).get('_per_participant', {})
        both = [p for p in per_v if p in per_t]
        deliv = [per_t[p]['excess'] for p in both if dl.get(p)]
        rest = [per_t[p]['excess'] for p in both if not dl.get(p)]
        per_node[nid] = {'title': row.get('title'), 'label': row.get('label'), 'delivered_to': int(sum(bool(v) for v in dl.values())),
                         'test_excess_delivered_mean': round(sum(deliv) / len(deliv), 3) if deliv else None, 'n_delivered_tested': len(deliv),
                         'test_excess_not_delivered_mean': round(sum(rest) / len(rest), 3) if rest else None, 'n_not_delivered_tested': len(rest),
                         'test_excess_all_with_condition': round(sum(per_t[p]['excess'] for p in per_t) / len(per_t), 3) if per_t else None,
                         'n_with_condition_tested': len(per_t),
                         'validation_vs_test': sorted(((round(per_v[p]['excess'], 3), round(per_t[p]['excess'], 3)) for p in both), reverse=True)}
    answered = {p: v for p, v in per_user.items() if v['nested']['declared_pairs']}
    summary = {}
    for reading in ('nested', 'flat'):
        ex = [v[reading]['all_pair_excess'] for v in answered.values()]
        wtl = [sum(v[reading][k] for v in answered.values()) for k in ('wins', 'ties', 'losses')]
        summary[reading] = {'participants_answered': len(answered), 'participants_total': len(env.participants),
                            'positive': sum(x > 0 for x in ex), 'negative': sum(x < 0 for x in ex),
                            'mean_excess_over_answered': round(sum(ex) / len(ex), 4) if ex else None,
                            'mean_excess_over_all': round(sum(ex) / len(env.participants), 4),
                            'pooled_wins_ties_losses': wtl,
                            'in_claim_accuracy': round((wtl[0] + 0.5 * wtl[1]) / sum(wtl), 3) if sum(wtl) else None}
    return {'summary': summary, 'per_node': per_node, 'per_participant': per_user}


def reassign(judged, t, everyone=False):
    """The same validation numbers under another entry threshold (and optionally delivery to everyone with the condition)."""
    out = {**judged, 'enter_threshold': t, 'nodes': {}, '_delivered': {}}
    for nid, row in judged['nodes'].items():
        if row.get('unit') == 'person' or row.get('label') == 'undecidable':
            out['nodes'][nid] = row
            out['_delivered'][nid] = {}
            continue
        entered = (row.get('p_positive') or 0) > t
        per = row['_per_participant']
        dl = {p: entered and (everyone or v['excess'] > 0) for p, v in per.items()}
        out['_delivered'][nid] = dl
        out['nodes'][nid] = {**row, 'entered': entered, 'label': 'entered' if entered else 'not entered', 'delivered_to': int(sum(dl.values())),
                             '_per_participant': {p: {**v, 'delivered': dl[p]} for p, v in per.items()}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_id')
    ap.add_argument('--t', type=float, default=ENTER_T)
    ap.add_argument('--sweep', type=float, nargs='*', default=list(REPORT_T))
    a = ap.parse_args()
    run = STUDY / 'runs' / a.run_id
    env = Cohort(run / 'env', STUDY / 'data', include_test=True)
    if not env.tree['nodes']:
        print('empty tree'); return
    out = {'enter_threshold': a.t, 'judged': {}, 'test': {}, 'sweep': {}}
    for variant in ('fitted', 'fixed'):
        judged = env.judge('validation', variant, a.t)
        out['judged'][variant] = strip(judged)
        (run / f'judged-validation-{variant}.json').write_text(json.dumps(judged, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        test_judged = env.judge('test', variant, a.t)
        out['test'][variant] = evaluate(env, judged, test_judged)
        if variant == 'fitted':
            for t in a.sweep:
                for mode, everyone in (('own_direction', False), ('everyone', True)):
                    ev = evaluate(env, reassign(judged, t, everyone), test_judged)
                    out['sweep'][f'{t}|{mode}'] = {'threshold': t, 'delivery': mode,
                                                   'cards_entered': sum(1 for r in ev['per_node'].values() if r.get('label') == 'entered'),
                                                   **{k: ev['summary']['nested'][k] for k in ('participants_answered', 'positive', 'negative',
                                                                                              'mean_excess_over_answered', 'pooled_wins_ties_losses', 'in_claim_accuracy')},
                                                   'per_node': {nid: (r['test_excess_delivered_mean'], r['n_delivered_tested'], r['test_excess_not_delivered_mean'], r['n_not_delivered_tested'])
                                                                for nid, r in ev['per_node'].items() if r.get('label') == 'entered'}}
    (run / 'evaluation.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    for variant in ('fitted', 'fixed'):
        print(f'== {variant} cuts, entry threshold {a.t}')
        for nid, row in out['judged'][variant]['nodes'].items():
            t = out['test'][variant]['per_node'].get(nid, {})
            if row.get('unit') == 'person':
                print(f"  {nid[-6:]} depth {row.get('depth')} | PERSON split {row.get('sides')} | {str(row.get('title'))[:70]}")
                continue
            print(f"  {nid[-6:]} depth {row.get('depth')} | {row.get('label'):11} | delivered {row.get('delivered_to')}/{row.get('participants_with_evidence')}"
                  f" | validation mean {row.get('mean_effect')} P(mu>0) {row.get('p_positive')} sigma {row.get('heterogeneity_sd')} P(new>0) {row.get('p_new_participant_positive')}"
                  f" | {str(row.get('title'))[:60]}")
            print(f"         test: delivered {t.get('test_excess_delivered_mean')} (n {t.get('n_delivered_tested')}) | not delivered {t.get('test_excess_not_delivered_mean')} "
                  f"(n {t.get('n_not_delivered_tested')}) | everyone with condition {t.get('test_excess_all_with_condition')} (n {t.get('n_with_condition_tested')})")
        for reading in ('nested', 'flat'):
            print(f"  test {reading}: {out['test'][variant]['summary'][reading]}")
    print('== sweep (fitted cuts, nested reading on test)')
    print(f"{'T':>4} | {'delivery':>13} | {'cards':>5} | {'answered':>8} | {'mean excess':>11} | {'pos/neg':>7} | {'W/T/L':>16} | {'acc':>5} | per entered card: delivered mean (n) vs not (n)")
    for row in out['sweep'].values():
        cards = '; '.join(f"{nid[-6:]}: {d if d is None else f'{d:+.3f}'} ({nd}) vs {r if r is None else f'{r:+.3f}'} ({nr})" for nid, (d, nd, r, nr) in row['per_node'].items())
        acc = row['in_claim_accuracy']
        print(f"{row['threshold']:>4} | {row['delivery']:>13} | {row['cards_entered']:>5} | {row['participants_answered']:>8} | "
              f"{row['mean_excess_over_answered'] if row['mean_excess_over_answered'] is not None else 0:>+11.4f} | {row['positive']:>3}/{row['negative']:<3} | "
              f"{str(row['pooled_wins_ties_losses']):>16} | {acc if acc is not None else float('nan'):>5.3f} | {cards}")


if __name__ == '__main__':
    main()
