---
name: research-data
description: PMData adults, the daily {{answer}}, the time protocol and the observation format in this cohort study.
---

# People and target

PMData contains 16 adult volunteers with varied exercise backgrounds, collected with Fitbit Versa 2 and PMSys
wellness reports during November 2019 to March 2020. Released ages are 23 to 60 at collection. Individual
occupation, employment, motives, family responsibilities, residence and athletic background are unknown. Movement
or a weekday does not establish employment, work pressure or a particular motive.

The target is the ORIGINAL ordinal PMSys answer to "{{question}}": {{scale}}. Intermediate categories
stay as recorded, without invented clinical names or an assumption of equal intervals. We compare which situations
tend to have {{worse}} than which other situations, within each person.

# Time protocol

The task is retrospective association on the same source-export calendar date D (the UTC effective date in the
questionnaire export). The item gives no bounded recall interval, so it is neither an all-day average, a
verified momentary state nor a next-day forecast. Observations contain the sensor archive of day D plus the seven
preceding calendar days D-7..D-1 (history). Sleep uses source dateOfSleep, including overnight events; do not
reassign by start or end time. Export-clock hour bins are not verified local hours. A full day may include activity
after the report: this protocol is not a claim about information available at report time. No questionnaire
history appears in any observation.

Split, per participant, by calendar order of labelled days: the first 60% are training, the next 20% validation,
the last 20% test. You work on training days only. Validation is applied once after the tree is frozen; test
days are sealed until the end. Identical same-date reports collapse; dates with conflicting answers are excluded.

data_schema gives the cohort's participants, days per participant, split sizes, the field catalog and the output
policy. Inside a node, tools restrict each participant's days to the node's full ancestor condition.

# Actual observation format

`measure(observation, theta)` and the rows of observe/fit receive no questionnaire history; labels appear only in observe and fit rows:

| Path | Shape and meaning |
|---|---|
| `date` | source calendar date, YYYY-MM-DD |
| `weekday` | 0 Monday through 6 Sunday |
| `wearable.measurements` | named daily finite numbers or null |
| `wearable.hourly` | named arrays of 24 export-clock hour values, null allowed |
| `wearable.sleep_events` | zero or more source-date events, each with available device measures |
| `history` | seven preceding calendar observations in chronological order, no nested history |
| `quality` | coverage, conflicts, provenance and interpretation limits |

data_schema gives the exact exposed field names, units and shapes. There is no row preview in this study:
nothing about one participant is returned. Look at the data through observe, screen and measurement_summary.

Steps are counts; distance_cm fields are centimeters; heart rate is bpm. Means
over recorded samples are not necessarily time weighted. Activity durations are
minutes. Sleep duration is milliseconds; minutesAsleep, minutesAwake and timeInBed
are minutes; source efficiency is percent. Source record counts are measurement
coverage, not duration of behaviour. Null is not zero. No sleep event does not
prove no sleep, and multiple events require an explicit aggregation choice.

Potentially informative measurements are research questions, not a fixed endorsed
feature list. Sleep amount/continuity, activity volume/organization, physiological
state and calendar rhythm can suggest mechanisms, but each has alternatives and
measurement noise. Month is a calendar proxy, not measured weather. Weekday does
not certify working days. Device/export IDs and exact-row lookup are incidental
metadata, not mechanisms; exact dates must not memorize questionnaire answers.

No phone app/screen use, AI conversations, GPS, measured weather, walking purpose,
verified employment, minute-step archive or full high-frequency heart-rate data
are exposed by this harness. Do not fabricate them or ask for raw filesystem
access. An unavailable observation is a limit, not evidence against a mechanism.

# Provenance

Executable local sources: `psych_agent/tree_data.py` (`load_cases`, `split_name`,
`field_catalog`, `inventory`), `psych_agent/pmdata.py` (source adapter), and
`psych_agent/data.py` (authorized cleaned observation). The active study's protocol
replaces the base classification wording with conditional ordinal comparisons.

External source basis, already audited for this adapter (agents have no browser):
[PMData release](https://datasets.simula.no/pmdata/),
[original paper](https://doi.org/10.1145/3339825.3394926),
[author date-join code](https://github.com/comp-well-org/clip-stress-detection/blob/47ab889b5f804c82aaa3adff338008e38ecc75b0/pmdata.py#L458-L474).
Same-date joining is a published convention, not proof of personal timezone or
causal temporal order. No external source overrides the active executable input.
