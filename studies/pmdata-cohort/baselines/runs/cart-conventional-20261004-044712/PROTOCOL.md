# Compact conventional features + pooled CART

Agreed after the original engineered and raw-numeric experiments: use a compact,
literature-informed daily feature bank rather than copying an agent's discovered
measurements. This is a new end-to-end comparator, not a preregistered study or an
exact reproduction of a published baseline. The feature definition is fixed for
stress, mood and readiness before this run's fitting and test scoring.

## Feature definition (87 columns)

25 measurement columns:

- Nine existing daily fields: steps, calories, distance, mean heart rate,
  sedentary, light/moderate/very-active minutes, and resting heart rate.
- Three additional heart-rate summaries: SD across observed hourly mean heart
  rates (at least two hours; population SD), minimum of hourly minima, maximum of
  hourly maxima. Hourly variation is **not HRV**; beat-to-beat intervals are absent.
- Thirteen main-sleep fields: minutes asleep, minutes awake, time in bed,
  efficiency, seven stage-minute fields (wake/light/deep/REM/asleep/restless/awake),
  onset time and wake time. Main sleep is the event attributed by dateOfSleep to D
  with longest positive timeInBed; ties use latest startTime. Absent stages/events
  remain missing. Onset uses minutes relative to midnight on a noon-to-noon axis;
  wake uses minutes since midnight. Source clock interpretation is retained.

Other columns:

- 25 missingness indicators for the measurement columns.
- Eight calendar columns: weekday one-hot and weekend.
- Four recording-coverage columns: number of finite hourly observations for
  steps, calories, distance and mean heart rate. Observed zero counts as observed.
- 25 personal z-scores of the measurement columns, fitted from each person's own
  training period. Calendar, coverage and missingness fields are not normalized.

No prior-day/window summaries, interactions, subcondition baselines, learned
measurement definitions, raw hourly bins, sleep midpoint or sleep episode count.
No identifiers, exact dates as predictors or questionnaire history.

Preprocessing is fitted on training days only. Raw missing values use pooled
training medians (entirely missing columns use zero). Relative missing values use
zero, with the corresponding missingness flag retained. A personal zero SD uses
scale one; no personal training observations uses pooled median and scale one.

## Learning and evaluation

Unchanged from the preceding CART experiments: each person's chronologically
ordered labelled days split 60/20/20; one pooled regressor per target predicts
original scores. Every participant has equal total training weight. Candidate
depths 1/2/3/4/6 and min leaf 8/16/32, plus a constant predictor; select by equal-person
validation MSE, with ties preferring fewer leaves, shallower depth, larger leaf.
No refit after selection. No test-based direction reversal or delivery filtering.

Evaluate test predictions in pairs within each person. Equal predictions abstain;
equal true labels get half credit. Report net pair excess over all 16 people,
conditional accuracy, pair coverage and positive/negative/zero/no-comparison people.
Agent comparison uses official T=0.5, nested reading, own-direction delivery.
Also retain conventional regression MAE/MSE and readable trees.

Source data use same-date retrospective association, not report-time forecasting.
This compact baseline uses D (including source-attributed prior-night sleep),
while the agent may also use D-7..D-1. Thus this is not a loss-only ablation.
All three targets run sequentially on one local CPU without paid API calls.

## Literature basis

- [Magal et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9329827/):
  wearable sleep/activity/heart-rate summary features and longest-night selection.
  Their task and exact aggregation differ; this is a methodological precedent.
- [Smets et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550211/):
  per-subject normalization in wearable stress modelling. We use strictly
  training-period references under the current chronological evaluation.

These precedents justify giving a conventional model meaningful inputs and
personal references. They do not establish that this hand-chosen feature set is
optimal or independent of all prior knowledge of this project's results.
