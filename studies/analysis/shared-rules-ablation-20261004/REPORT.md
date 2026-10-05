# Ablation: learned personal parameters off (shared rules only)

Same agent (deepseek-flash via Claude Code), same aggregate-only interface, same multi-researcher protocol (depth 2),
same reviewer and budget, same delivery rule (no population gate; explanation cards only; a card is delivered to a
person when their cross-fitted training excess and their validation excess are both positive). The ablation sets
PSY_PERSONALIZATION=off: no fit(rows) (theta is always {}), and every card's cut is one fixed value shared by everyone.
The 7-day history stays in the observation, so history-relative quantities without learned parameters remain possible.
With the switch on, the rendered documents and tool texts are byte-identical to the harness used for the main runs.
Accuracy = equal-weight in-claim accuracy over answered people; positive / negative = people whose delivered claims are
net right / net wrong on their test days; coverage = answered people.

| dataset | target | method | accuracy | positive / negative | coverage | run |
|---|---|---|---|---|---|---|
| PMData | stress | full (learned personal parameters) | 55.34% | 9 / 3 | 13/16 | main run |
| PMData | stress | shared rules only | 51.45% | 6 / 5 | 12/16 | multi-shared-20261004-205704 |
| PMData | mood | full (learned personal parameters) | 53.95% | 8 / 4 | 13/16 | main run |
| PMData | mood | shared rules only | 49.99% | 5 / 6 | 12/16 | multi-shared-mood-20261004-205707 |
| PMData | readiness | full (learned personal parameters) | 56.66% | 10 / 5 | 15/16 | main run |
| PMData | readiness | shared rules only | 53.22% | 8 / 6 | 14/16 | multi-shared-readiness-20261004-205710 |
| LifeSnaps | valence | full (learned personal parameters) | 60.71% | 13 / 3 | 17/33 | main run |
| LifeSnaps | valence | shared rules only | 51.21% | 11 / 6 | 18/33 | multi-shared-valence-20261004-212045 |
| LifeSnaps | tiredness | full (learned personal parameters) | 51.97% | 9 / 7 | 19/33 | main run |
| LifeSnaps | tiredness | shared rules only | 53.39% | 12 / 7 | 21/33 | multi-shared-tiredness-20261004-212048 |

## Difference (full minus shared), percentage points

| dataset | target | difference | shared run: explanation cards / cards with deliveries |
|---|---|---|---|
| PMData | stress | +3.89 | 25 / 23 |
| PMData | mood | +3.96 | 17 / 16 |
| PMData | readiness | +3.44 | 65 / 64 |
| LifeSnaps | valence | +9.50 | 14 / 14 |
| LifeSnaps | tiredness | -1.42 | 12 / 12 |

## Shared-rules runs

| dataset | target | run | researchers | nodes | explanation cards | researcher CNY | review CNY |
|---|---|---|---|---|---|---|---|
| PMData | stress | multi-shared-20261004-205704 | 11 | 46 | 42 | 2.79 | 0.75 |
| PMData | mood | multi-shared-mood-20261004-205707 | 12 | 53 | 48 | 3.02 | 0.72 |
| PMData | readiness | multi-shared-readiness-20261004-205710 | 21 | 107 | 98 | 5.32 | 1.65 |
| LifeSnaps | valence | multi-shared-valence-20261004-212045 | 12 | 55 | 47 | 3.15 | 0.68 |
| LifeSnaps | tiredness | multi-shared-tiredness-20261004-212048 | 19 | 94 | 90 | 4.21 | 1.54 |
