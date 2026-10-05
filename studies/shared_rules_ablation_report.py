"""The shared-rules ablation table: the full method (learned personal parameters) against the same agent, interface
and delivery rule with PSY_PERSONALIZATION=off (no fit, one fixed cut shared by everyone). Both columns are scored by
delivery_rescore.py with the paper's rule (no population gate, explanation cards only, a card reaches a person when
their cross-fitted training excess and their validation excess are both positive); accuracy is the equal-weight
in-claim accuracy over answered people. Rebuild after each ablation run lands in analysis/shared-rules-ablation-20261004/.

    <python> -X utf8 studies/shared_rules_ablation_report.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'analysis' / 'shared-rules-ablation-20261004'
FULL = HERE / 'analysis' / 'agent-train-validation-positive-no-phenomenon-20261004' / 'results.json'
TARGETS = [('PMData', 'stress', 'pmdata-cohort'), ('PMData', 'mood', 'pmdata-cohort'), ('PMData', 'readiness', 'pmdata-cohort'),
           ('LifeSnaps', 'valence', 'lifesnaps-cohort'), ('LifeSnaps', 'tiredness', 'lifesnaps-cohort')]

full = {f"{r['dataset']}|{r['target']}": r for r in json.loads(FULL.read_text(encoding='utf-8'))['rows'] if 'agent' in str(r.get('method', '')).lower()}
lines = ['# Ablation: learned personal parameters off (shared rules only)', '',
         'Same agent (deepseek-flash via Claude Code), same aggregate-only interface, same multi-researcher protocol (depth 2),',
         'same reviewer and budget, same delivery rule (no population gate; explanation cards only; a card is delivered to a',
         'person when their cross-fitted training excess and their validation excess are both positive). The ablation sets',
         'PSY_PERSONALIZATION=off: no fit(rows) (theta is always {}), and every card\'s cut is one fixed value shared by everyone.',
         'The 7-day history stays in the observation, so history-relative quantities without learned parameters remain possible.',
         'With the switch on, the rendered documents and tool texts are byte-identical to the harness used for the main runs.',
         'Accuracy = equal-weight in-claim accuracy over answered people; positive / negative = people whose delivered claims are',
         'net right / net wrong on their test days; coverage = answered people.', '',
         '| dataset | target | method | accuracy | positive / negative | coverage | run |',
         '|---|---|---|---|---|---|---|']
rows = []
for ds, target, study in TARGETS:
    f = full[f'{ds}|{target}']
    lines.append(f"| {ds} | {target} | full (learned personal parameters) | {f['macro_in_claim_accuracy']*100:.2f}% | {f['positive']} / {f['negative']} | {f['participants_answered']}/{f['participants_total']} | main run |")
    p = OUT / f'{study.split("-")[0]}-{target}.json'
    if not p.exists():
        lines.append(f'| {ds} | {target} | shared rules only | pending | | | |')
        continue
    s = json.loads(p.read_text(encoding='utf-8'))
    n = s['summary']['nested']
    lines.append(f"| {ds} | {target} | shared rules only | {n['macro_in_claim_accuracy']*100:.2f}% | {n['positive']} / {n['negative']} | {n['participants_answered']}/{n['participants_total']} | {s['run']} |")
    rows.append((ds, target, f['macro_in_claim_accuracy'], n['macro_in_claim_accuracy'], s['cards_entered'], s['cards_with_deliveries']))
lines += ['', '## Difference (full minus shared), percentage points', '', '| dataset | target | difference | shared run: explanation cards / cards with deliveries |', '|---|---|---|---|']
for ds, target, a, b, cards, dcards in rows:
    lines.append(f'| {ds} | {target} | {(a - b)*100:+.2f} | {cards} / {dcards} |')
lines += ['', '## Shared-rules runs', '', '| dataset | target | run | researchers | nodes | explanation cards | researcher CNY | review CNY |', '|---|---|---|---|---|---|---|---|']
for ds, target, study in TARGETS:
    p = OUT / f'{study.split("-")[0]}-{target}.json'
    if not p.exists():
        continue
    run = json.loads(p.read_text(encoding='utf-8'))['run']
    rd = HERE / study / 'runs' / run
    st = json.loads((rd / 'status.json').read_text(encoding='utf-8'))
    tree = json.loads((rd / 'env' / 'tree.json').read_text(encoding='utf-8'))['nodes']
    roles = [json.loads(l) for l in (rd / 'roles.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    lines.append(f"| {ds} | {target} | {run} | {sum(1 for r in roles if r.get('role'))} | {len(tree)} | {sum(1 for n in tree.values() if n['card'].get('kind') == 'natural')} | {st['researcher_cny']:.2f} | {st['review_cny']:.2f} |")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
