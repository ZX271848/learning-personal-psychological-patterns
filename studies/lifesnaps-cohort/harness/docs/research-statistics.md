# Observation and measurement are two kinds of action

Observation finds mechanisms; measurement decides whether a mechanism qualifies. You may observe at any time;
every call that returns new pooled statistics spends one of the study's 100.

- Observation (observe, screen, measurement_summary): look at the data through any statistics you like. Your
  analyze(data) code runs on each participant's training days and may fit anything per person (a baseline, a
  window, a shallow tree, a regression). You get back only pooled numbers: per output key, mean, standard error,
  between-participant sd, median, share positive, and counts for short strings. Use it to find leads, to check
  whether an association survives within strata (weekday against weekend, within a parent's side), and to see
  how heterogeneous a pattern is before you commit to a mechanism.
- Measurement (save_measurement<!-- person-splits -->, save_profile<!-- /person-splits -->, assess_card, create_node): once you know what to propose, write
  the mechanism as a measurement with a named construct<!-- personal --> and, if the quantity should be relative to the person, a
  fit(rows) that shapes it (the design space below) without changing what it measures or its direction<!-- /personal -->. assess_card gives the cross-fitted training evidence pooled over participants; create_node
  registers the mechanism after review. <!-- person-splits -->A profile is the person-level counterpart: one number per person, used
  by observe(by_profile) to compare two kinds of people and by a person card to split them. <!-- /person-splits -->Validation is
  applied once when the tree is frozen; test is sealed.

# Finding leads

Start from data_schema: what is measured, over which windows, how many training days per participant.
Analysis can GENERATE a question, not only test one already imagined. Familiar sleep, arousal and activity
accounts are possible explanations, not a filter on what deserves a look. Correlations, group summaries,
stratified means and shallow trees can reveal an unexpected direction, a conditional pattern or a quantity worth
measuring. Daily summaries, within-day organization and recent sensor history are all possible scales; their
relevance must come from the data. State what you examined and what remains unexamined; a narrow analysis is not
evidence that other signals are absent.

Return from observe what pools meaningfully: a correlation or z statistic per person, a 0/1 flag ("the top split
is on sleep") whose pooled mean is a share, a threshold expressed as a within-person quantile
(ml.quantile_of(xs, threshold)). Never a threshold in raw units: each person's cut is fitted on their own scale,
so a pooled raw threshold has no use. A nested tree is flattened and mostly meaningless after pooling.

Stratified checks have a limit. Running A inside the sides of B on training days tells you how A behaves in B's
situation; it does not rank A and B as cause and consequence, and "A vanishes inside B" is often a shortage of
days (B's side may contain few of the days A contrasts). When A and B are two measurements of one cause, keep
both as cards; the validation pass, not a training stratification, says which carries to new days.

# Writing a measurement

measure(observation, theta) returns one finite number or None (missing is None, never 0). Declare the construct,
the window, the aggregation and the missing rule in the description; declare input_scope honestly, it is enforced
and the reviewer compares code against description. Sleep fields belong to the date the source assigns them. A day with no
record is unknown, not a low day: coverage that differs by {{answer}} (measurement_summary) is a confound.

<!-- personal -->
fit(rows) receives one person's training rows ({date, observation, label}) and returns theta, a dict of at most
16 numbers or short strings, by any fitting the sandbox allows (a grid over windows, a baseline statistic,
ml.ols or ml.logistic with non-negative weights over named inputs, a shallow tree on named inputs). It may not
change the construct, flip the direction, or produce an unnamed score.

# Personalization is a design space

How a quantity is made relative to the person is not one method. It has several independent dimensions, and
which of them matter for a construct is an empirical question you answer in observation before you write the
measurement. The dimensions (not an exhaustive list, and none of them is the expected choice):
- the reference: what "usual" means for this person — their whole training level, the recent days, the same
  weekday, the same kind of day, a trend;
- the window and the weighting over history: how many days, equal or decaying weights;
- the combination: one named quantity from several inputs with non-negative weights learned per person (a
  sleep-shortfall score from duration and efficiency), as long as it keeps a name and a direction;
- the scale: a deviation in raw units, a ratio, a within-person z or rank;
- the cut: a personal quantile (candidates you list), a fixed cut at a natural zero, or a threshold learned as
  part of theta and subtracted so that the natural zero becomes the cut.
A personal quantile cut on a raw quantity is the simplest parameterization of all of these. It is a starting
point, not the answer you are expected to give. In observation, compare parameterizations of the same construct
on each person (a cross-validated choice per person, returned as the chosen value or a 0/1 flag, pooled as counts
and shares) and let the data say what the cohort needs; say in the card what you compared and why you chose this
parameterization. Cross-fitted evidence on 40 to 90 training days tells you whether capacity paid off; it is the
judge of a parameterization, not a reason to avoid trying one.
<!-- /personal -->
<!-- shared -->
# One rule for everyone

In this study a measurement has no learned parameters (theta is always {}) and a card's cut is one value shared by
everyone. Make the quantity's meaning hold across people: a deviation of the day from its own 7 previous days (the
history in every observation), a ratio, a share or a count has a natural zero; for a raw quantity choose the cut
from pooled summaries (measurement_summary gives the median of participant medians, the spread of those medians
and pooled means by answer). Say in the card why the cut you chose means the same thing for everyone.
<!-- /shared -->

<!-- person-splits -->
# Writing a profile

profile(rows) receives one person's training rows ({date, observation, label}) inside the condition and returns
one finite number or None describing that person: a typical level (median nightly sleep), a variability (sd of
bedtime), a share (days with vigorous activity), or a within-person association (spearman of steps and {{noun}}).
It must keep a name. Labels are available; a profile defined on the person's answers (their mean answer, the share
of their worst days) is allowed but splits people by their outcome, so say so in the card.

A person card cuts the profile over the people in scope (quantile 0.2..0.8, default 0.5, or a fixed value) and
names the two kinds of people. It makes no claim: register it when you want to study mechanisms within one kind
of people, after observe(by_profile) showed that an association differs between the two groups. Each side needs
at least 5 people, and a child day node still needs 5 people with enough days.
<!-- /person-splits -->

# Evidence semantics

For one person and one card, the directional excess is (wins - losses) / (2 * pairs) over pairs of days across
their cut, positive when the declared worse side carries the smaller answers; ties count half. Pooled
training evidence <!-- personal -->is cross-fitted (theta and cut chosen on blocks of training days, evaluated on the held-out
block) and combined<!-- /personal --><!-- shared -->is combined<!-- /shared --> by a random-effects model over participants: mean effect, its sd, P(mean > 0), heterogeneity
sd, the share of participants with a positive sign, and the predicted share of new people who are positive. These
guide choices; only the single validation pass after freezing is inference: a day node enters the delivered set
when P(mean > 0) on everyone's validation days exceeds 0.5, and an entered node reaches a person when their own
validation days agree with its direction.

# The sandbox

Code runs in a restricted Python: math, statistics and `import ml` (corr, spearman, quantile, quantile_of, rank,
ols, logistic, tree with max_depth <= 2, mann_whitney); no numpy, scipy, sklearn, files or network. Lists in,
numbers and small dicts out. One process per day for measure, one per person for fit and analyze, each bounded
in time and memory.
