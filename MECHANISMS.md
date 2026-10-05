# Mechanisms found by the researcher agents

The five main runs registered 434 rules ("cards"). This page groups them into eight families so that a reader does
not have to go through every card. The grouping follows the explanation each card gives, read from the card text;
no statistic was recomputed for it. Each family lists the targets it appears in and one representative card,
quoted by its node id in the run's `env/tree.json`.

A registered card passed its researcher's training evidence and an independent code review. Whether it reached a
given person was decided afterwards, on that person's validation days (`evaluation.json` of each run). This page
describes what the agents proposed, not what was delivered.

| Dataset | Target | Run | Cards | Explained | Phenomena |
|---|---|---|---:|---:|---:|
| PMData | stress | `studies/pmdata-cohort/runs/multi-20261003-232604` | 67 | 62 | 5 |
| PMData | mood | `studies/pmdata-cohort/runs/multi-mood-20261004-031417` | 88 | 81 | 7 |
| PMData | readiness | `studies/pmdata-cohort/runs/multi-readiness-20261004-031419` | 105 | 104 | 1 |
| LifeSnaps | valence | `studies/lifesnaps-cohort/runs/multi-valence-20261004-041807` | 57 | 54 | 3 |
| LifeSnaps | tiredness | `studies/lifesnaps-cohort/runs/multi-tiredness-20261004-041809` | 117 | 110 | 7 |

Almost every card is stated relative to the person: "than the person's usual", a personal quantile, or a deviation
from the person's own recent week. That reference is the learned personal parameter. It is fitted on each
client and never shown to the agent.

## 1. Weekly routine

Weekdays carry obligations that the sensors do not see, such as work, school and commuting. Weekends relax them.
This family appears for stress, valence and tiredness, and inside sub-contexts for mood and readiness.

*Representative* (stress, `node_17c479ee1bbd`): **"Weekend days carry lower stress than Monday-Friday days."**
"Saturday and Sunday are the days on which the cohort's unobserved employment and weekday routine is suspended. If
daily stress is driven by the weekly obligation structure rather than by anything the wearable measures, the
weekend side should be the relaxed side whatever the sensors show that day."

The tiredness researcher registered the same contrast as a phenomenon (`node_c3f0643f6599`): occupation is not
measured, so it did not accept the calendar alone as an explanation.

## 2. Circadian timing of sleep and of the day

This family is about when the night and the active day sit against the person's usual clock. The direction
depends on the target. A later phase means fewer early obligations, so stress is lower. The same later phase
displaces rest out of step with the day, so readiness is lower. For mood, a night far from the usual time in
either direction marks a disrupted schedule.

*Representative* (stress, `node_72c59fadf954`): **"Waking later than usual goes with lower stress."** "A person who
sleeps past their usual wake hour on a given day is on that day less exposed to an early start, commute or schedule
pressure, so they report less stress."
*Counterpart* (readiness, `node_cdda962867ef`): **"Later-sleeping days carry lower readiness."** "The recovery window
was displaced towards the day itself and the person's rest was out of phase with the day that the readiness
question asks about."

## 3. Sleep amount and accumulated sleep debt

Sleep restores. The worse state follows a shortfall relative to the person's own usual night or recent week, and
the shortfall accumulates over consecutive nights. Several researchers preferred windows of three to five nights,
because a single night is noisy. This family appears for all five targets.

*Representative* (tiredness, `node_2d49f8ad4722`): **"A three-night run of shorter sleep than usual goes with
tiredness."** "Three consecutive short nights leave a deficit that a single night's measurement cannot see."

## 4. Sleep continuity and architecture

A night broken by wakefulness, or with less deep or REM sleep than the person's own average, restores less even when
its length is unchanged. This family appears for all targets and is strongest for readiness, mood and tiredness.

*Representative* (readiness, `node_3e1f0657cfb8`): **"Nights of fragmented sleep carry lower readiness."** "A night at
the low end of a person's own efficiency distribution is a fragmented, frequently interrupted night, which yields
less restorative sleep." The researcher also recorded that sleep amount showed no within-person association with
readiness, so continuity rather than length is the informative aspect there.
*Second example* (tiredness, `node_509a13fc6e09`): **"Nights with less deep sleep than the person's own average go with
tiredness."**

## 5. Behavioural activation: being up and about

Days, or recent stretches, spent sitting or lying still with little light or moderate movement are withdrawn,
low-activation days. They go with worse mood, more negative valence and lower readiness. A still previous day
carries over into the next. For readiness, the researchers read same-day movement and readiness as two expressions
of one day-level state.

*Representative* (mood, `node_3370b18c46c1`): **"Recent sedentary time (trailing 3-day mean sedentary minutes)."**
"Prolonged sitting and low movement over several days reflect days spent passive and still, which accompanies the
worse mood."
*Second example* (valence, `node_e007fe02f991`): **"Afternoon physical activity (steps 12:00-18:00) is protective:
low-afternoon days carry more negative mood."**

## 6. Physical load and recovery debt

This is the other side of movement. Exertion above the person's usual level leaves load that has not been recovered.
The exertion can fall on the day itself, on the day before, or accumulate over two or three days. Tiredness is
built around this family. It also appears as a busier-than-usual morning raising stress, and as unusually heavy
walking days going with worse mood. Second-layer cards combine it with sleep debt.

*Representative* (tiredness, `node_8147021efb7b`): **"Days after a more active previous day go with tiredness."**
"Recovery from exertion is not instantaneous, so the body's load on the previous day should leave a residue into
the next one."
*Combined with family 3* (tiredness, `node_c124e930745e`): **"A short night that follows a more active day than this
person's usual goes with tiredness."**

Families 5 and 6 read the same sensors in opposite directions: little movement as withdrawal, much movement as load.
The researchers kept them apart by target, by context, and by which side of the person's own reference the card
claims.

## 7. Physiological strain and incomplete recovery

On these days the body did not settle. The signals are:
- resting heart rate, or the heart rate of the day's quietest hour, above the person's usual;
- a higher heart rate during sleep, or lower heart-rate variability;
- faster breathing, warmer skin or lower blood oxygen at night (LifeSnaps).

This family appears for readiness, tiredness, valence and mood, and inside sub-contexts for stress.

*Representative* (readiness, `node_859c581621fd`): **"A raised quietest hour of the day carries lower readiness."**
"When that trough sits high, the body was not able to come down into a deep low-heart-rate state at any point in
the day, which is the signature of an overloaded or incompletely recovered system."
*Night-time examples* (tiredness): **"Nights with a higher heart rate during non-REM sleep go with tiredness"**
(`node_372dc4619db4`), **"Warmer nights than the person's usual go with tiredness"** (`node_d6c517f25d29`).

## 8. Timing of activity within the day

This family is about when the person moved, not how much:
- **readiness**: a morning without movement marks a slow, low-drive start;
- **stress**: movement packed into the earliest hours marks a demanding start;
- **valence**: steps pushed into the late evening mark an over-extended day;
- **mood**: walking concentrated into a few hours marks a burst day.

*Representative* (readiness, `node_bf2a5aa198b2`): **"Mornings without movement carry lower readiness."** "It says
whether the person had already started moving by the middle of the day."
*Second example* (valence, `node_7d829d0cdb93`): **"Late-day activity (steps 18:00-21:00) goes with more negative
mood."**

## Associations the agents did not explain

Each run also registered a few phenomena. These are associations with a stable direction for which the researcher
had no account. They are kept apart from explained rules, and the paper's delivered set contains explained rules
only. The recurring phenomenon is a heart rate below the person's usual going with the worse state (stress, mood).
That is the opposite of the arousal reading in family 7.

*Example* (stress, `node_96de09d38011`): **"A lower resting heart rate than usual goes with higher stress on an
early-start day."** "Phenomenon, mechanism left open."

Some opposite-direction sleep findings were registered as explained cards but stated as conjectures. For example
(valence, `node_bafb7954190f`): **"A night with more deep sleep than the person's usual goes with more negative
mood."** The researcher read the deep night as recovery from strain and noted that "the same direction would be
produced if feeling unwell both deepened sleep and darkened mood".

## How the second layer refines the families

A card's `parent_id` and `side` in `tree.json` give the context it was learned in. Inside its context, a
condition researcher did one of three things:
1. found another facet of the parent's family, e.g. within weekdays, short nights; within short nights, waking early;
2. combined two families, e.g. a short night after an active day, or a weekend after a night of raised heart rate;
3. found a family that the root did not register. For stress, the root has no physiological card, but sub-contexts
   found a raised early-morning heart rate and a weekend resting heart rate above the person's usual level.

## The shared-rules ablation

The five ablation runs (`multi-shared-*`) used the same agent with learned personal parameters switched off
(`PSY_PERSONALIZATION=off`): no `fit(rows)`, and one fixed cut for everyone. Their cards draw on the same families.
They express "usual" only through parameter-free references, such as a deviation from the previous seven days, or
through absolute thresholds chosen from pooled summaries.
