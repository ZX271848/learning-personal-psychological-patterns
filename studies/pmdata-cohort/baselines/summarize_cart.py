"""Summarize an already-frozen CART run without refitting or changing selection."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    rows, evaluations = [], {}
    lines = ['# Pooled CART regression versus the mechanism agent', '',
             'This run evaluates one conventional regressor per target over the full PMData cohort. '
             'Each tree predicts original questionnaire scores; predictions are then compared within each person. '
             'The agent references are the existing official multi-researcher results at T = 0.5, nested reading, own-direction delivery.', '',
             'All-person excess averages over all 16 participants, including zero for abstention. '
             'Answered-person excess conditions on making at least one comparison. Accuracy gives true label ties half credit. '
             'Coverage is declared pairs divided by all test pairs, pooled over the 16 people.', '',
             '| Target | Method | All-person excess | Answered-person excess | Answered | Positive / zero / negative among answered | In-claim accuracy | Pair coverage |',
             '|---|---|---:|---:|---:|---|---:|---:|']
    for target in ('stress', 'mood', 'readiness'):
        d = json.loads((args.run/target/'evaluation.json').read_text(encoding='utf-8'))
        evaluations[target] = d
        denominator = sum(p['possible_pairs'] for p in d['test']['per_participant'].values())
        for method, source in [('Pooled CART', d['test']['summary']), ('Agent, T=0.5', d['agent_reference']['summary'])]:
            s = dict(source)
            s['pair_coverage'] = sum(s['pooled_wins_ties_losses'])/denominator
            s['zero_answered'] = s['participants_answered'] - s['positive'] - s['negative']
            rows.append({'target': target, 'method': method, **s})
            lines.append(f"| {target} | {method} | {s['mean_excess_over_all']:+.4f} | {s['mean_excess_over_answered']:+.4f} | {s['participants_answered']}/16 | {s['positive']} / {s['zero_answered']} / {s['negative']} | {s['in_claim_accuracy']:.3f} | {s['pair_coverage']:.1%} |")
    lines += ['', 'Agent all-person means are reconstructed from the existing rounded T-sweep. '
              'The stress evaluation default is still T=0.8; this comparison explicitly uses its T=0.5 sweep, not that default.', '',
              '## Frozen protocol', '',
              '- Identical per-target day loading and chronological 60/20/20 splits to the cohort harness; 16 participants. Test day counts match the official runs.',
              '- 344 fixed features: daily measurements, source-attributed sleep, six-hour sensor summaries, previous 3/7 calendar-day summaries and deviations, weekday indicators, personal z-scores learned on training days. No agent-selected measurements, participant-ID features, exact dates, or questionnaire-history features.',
              '- Training-only imputation and personal normalization. Original questionnaire labels, squared-error regression; each person has equal total training weight.',
              '- Candidate depths 1/2/3/4/6, minimum leaf samples 8/16/32, plus the zero-split constant predictor. Select by equal-person validation MSE; ties prefer fewer leaves, shallower depth, then larger minimum leaf. No train+validation refit.',
              '- Equal predicted scores abstain. No direction flip, personal delivery filter, or threshold selected using test outcomes.',
              '- Each target saves protocol, exact split, frozen encoder/tree, candidate validation errors, tree text, test predictions and evaluation. Script/source/data hashes are saved. Each process was pinned to one CPU with one numerical-library thread; zero model/API calls.',
              '- Same-date retrospective association, including activity after a morning report. These are not report-time forecasts.', '',
              '## Selected trees and absolute-score errors', '',
              '| Target | Depth | Leaves | CART test MAE | Constant test MAE | CART test MSE | Constant test MSE |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for target, d in evaluations.items():
        s, b, sel = d['test']['summary'], d['mean_predictor_test']['summary'], d['selection']
        lines.append(f"| {target} | {sel['actual_depth']} | {sel['leaves']} | {s['macro_mae']:.4f} | {b['macro_mae']:.4f} | {s['macro_mse']:.4f} | {b['macro_mse']:.4f} |")
    for target in evaluations:
        lines += ['', f'### {target}', '', '```text', (args.run/target/'tree.txt').read_text(encoding='utf-8').strip(), '```']
    lines += ['', '## Interpretation and limits', '',
              '- Stress: the agent has higher test pairwise utility and broader coverage than this regression baseline. The regressor improves MSE relative to a constant yet gives negative within-person pair excess. Absolute-score improvement does not automatically imply useful within-person ranking.',
              '- Mood: all-person excess is similar; CART is more accurate on its much narrower set of comparisons. Do not claim unqualified agent superiority.',
              '- Readiness: CART has slightly higher all-person excess and higher conditional accuracy; the agent covers more people and comparisons. Conventional learning is competitive here.',
              '- All selected CARTs are small, readable trees. Poor interpretability was not established. The agent\'s explanatory construct and evidence links need qualitative demonstration rather than assuming tree thresholds are unintelligible.',
              '- This compares full methods with different feature search, personalization, aggregation and objectives. It does not isolate the causal benefit of pairwise training, and three targets on one cohort are not independent population replications.',
              '- No post-test change was made to features, hyperparameters, or selection. The first attempt failed when serializing a NumPy integer before test evaluation; only integer conversion was corrected for this completed run.', '',
              '## Checks', '',
              '- Six unit checks passed (pair ties and abstention, within-person-only comparisons, all-person denominator, train-only normalization, source sleep dates/history windows, exclusion of outcome/ID inputs).',
              '- An independent existing pair scorer agrees on wins/ties/losses and coverage for all 48 participant-target test sets.',
              '- Every baseline test-day count matches its target\'s official agent evaluation; frozen-model hashes remain unchanged during testing.', '',
              'Implementation uses [scikit-learn DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html); installed version and full configuration are in each protocol.json.']
    (args.run/'comparison.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.run/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(args.run/'REPORT.md')


if __name__ == '__main__':
    main()
