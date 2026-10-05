"""Diagnostic: the frozen tree under different population thresholds, with personal delivery by the person's own
validation direction (no API calls; nothing is changed).

    <python> -X utf8 harness/thresholds.py <run_id> [0.6 0.7 0.8 0.9]

A card enters the delivered set when P(mu > 0) on validation exceeds the threshold (layer 1; layer 2 is reported,
not gated). A person receives an entered card when their own validation excess for it is positive; a parent's
split stays as the situation whether or not the parent card is delivered. Test: each person's pooled claims
(nested reading) and, per card, the test excess of the people who received it against those who did not.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(HERE))
from cohort_env import Cohort  # noqa: E402

run = STUDY / 'runs' / sys.argv[1]
thresholds = [float(t) for t in sys.argv[2:]] or [0.6, 0.7, 0.8, 0.9]
env = Cohort(run / 'env', STUDY / 'data', include_test=True)
val = env.judge('validation', 'fitted')
test = env.judge('test', 'fitted')
order = sorted(env.tree['nodes'].values(), key=lambda n: env.depth(n['id']))
print('validation per card:')
for n in order:
    row = val['nodes'][n['id']]
    print(f"   {n['id'][-6:]} depth {env.depth(n['id'])} | P(mu>0) {row.get('p_positive')} | mean {row.get('mean_effect')} | P(new>0) {row.get('p_new_participant_positive')}"
          f" | own-direction positive {row.get('share_positive_sign')} | {n['card']['title'][:55]}")
for mode in ('own validation direction positive', 'everyone with the condition'):
    print(f'\n== personal delivery: {mode}')
    print(f"{'T':>4} | {'cards in':>8} | {'answered':>8} | {'mean excess':>11} | {'pos/neg':>7} | {'W/T/L':>14} | {'in-claim acc':>12} | per card: delivered mean (n) vs not (n) on test")
    for T in thresholds:
        judged = {**val, '_delivered': {}}
        entered = []
        for n in order:
            row = val['nodes'][n['id']]
            ok = (row.get('p_positive') or 0) > T
            per = row.get('_per_participant', {})
            if ok:
                entered.append(n['id'])
            if mode.startswith('own'):
                judged['_delivered'][n['id']] = {p: ok and v['excess'] > 0 for p, v in per.items()}
            else:
                judged['_delivered'][n['id']] = {p: ok for p in per}
        ex, wtl = [], [0, 0, 0]
        for p in env.participants:
            c = env.claims(p, 'test', judged)['nested']
            if c['declared_pairs']:
                ex.append(c['all_pair_excess'])
                wtl = [a + b for a, b in zip(wtl, (c['wins'], c['ties'], c['losses']))]
        cards = []
        for nid in entered:
            per_t = test['nodes'].get(nid, {}).get('_per_participant', {})
            got = [per_t[p]['excess'] for p, d in judged['_delivered'][nid].items() if d and p in per_t]
            rest = [per_t[p]['excess'] for p, d in judged['_delivered'][nid].items() if not d and p in per_t]
            cards.append(f"{nid[-6:]}: {sum(got) / len(got):+.3f} ({len(got)}) vs {sum(rest) / len(rest) if rest else float('nan'):+.3f} ({len(rest)})")
        acc = (wtl[0] + 0.5 * wtl[1]) / sum(wtl) if sum(wtl) else float('nan')
        print(f"{T:>4} | {len(entered):>8} | {len(ex):>8} | {sum(ex) / len(ex) if ex else 0:>+11.4f} | {sum(x > 0 for x in ex):>3}/{sum(x < 0 for x in ex):<3} | {str(wtl):>14} | {acc:>12.3f} | " + '; '.join(cards))
