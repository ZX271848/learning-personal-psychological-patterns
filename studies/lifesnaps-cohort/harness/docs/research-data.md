---
name: research-data
description: LifeSnaps adults, the daily {{answer}} from mood check-ins, the time protocol and the observation format in this cohort study.
---

# People and target

LifeSnaps followed adult volunteers in several European countries with a Fitbit Sense during 2021, with short
mood check-ins on the phone. This study uses the 33 participants with at least 40 calendar days that carry both an
answered check-in and the device's daily record. Individual occupation, employment, motives, family situation and
residence are unknown. Movement or a weekday does not establish employment or a particular motive.

A check-in asks how the person feels right now and offers one category: rested/relaxed, tired, neutral, happy,
tense/anxious, alert, sad (anger, fear and surprise were almost never chosen). People answered about three times a
day at varying hours. The target is a daily summary of the day's answered check-ins, {{question}}: {{scale}}.
A SMALLER label is the WORSE state. We compare which situations tend to have {{worse}} than which other situations,
within each person.

# Time protocol

The task is retrospective association on the same local calendar date D. Check-ins happen at different hours
(median around 15:00), so the day's sensor data include hours after some check-ins; this protocol is not a claim
about information available at check-in time. Observations contain the device's record of day D plus the seven
preceding calendar days D-7..D-1 (history). Sleep fields are the source's daily summary of the sleep assigned to
that date (the night ending on it). No check-in history appears in any observation.

Split, per participant, by calendar order of labelled days: the first 60% are training, the next 20% validation,
the last 20% test. You work on training days only. With about 40 to 120 labelled days per person, a person has
roughly 24 to 70 training days. Validation is applied once after the tree is frozen; test days are sealed.

data_schema gives the cohort's participants, days per participant, split sizes, the field catalog and the output
policy. Inside a node, tools restrict each participant's days to the node's full ancestor condition.

# Actual observation format

`measure(observation, theta)` and the rows of observe/fit receive no check-in history; labels appear only in observe and fit rows:

| Path | Shape and meaning |
|---|---|
| `date` | local calendar date, YYYY-MM-DD |
| `weekday` | 0 Monday through 6 Sunday |
| `wearable.measurements` | named daily finite numbers or null: activity, heart rate, sleep summary, heart-rate variability, temperature, SpO2, skin conductance |
| `wearable.hourly` | named arrays of 24 hourly values (steps, calories, distance, bpm, temperature, scl_avg), null allowed |
| `wearable.sleep_events` | always empty in this dataset; sleep is given as daily summary fields |
| `history` | seven preceding calendar observations in chronological order, no nested history |
| `quality` | coverage and provenance |

data_schema gives the exact field names, units and shapes. There is no row preview in this study: nothing about one
participant is returned. Look at the data through observe, screen and measurement_summary.

Steps are counts; distance is metres; heart rate is bpm; activity durations and sleep minutes are minutes;
sleep_duration is milliseconds; sleep_efficiency is percent; the sleep stage ratios are the source's ratios to the
person's 30-day stage averages; rmssd is heart-rate variability during sleep (ms); daily_temperature_variation and
hourly temperature are deviations and may be negative. Null is not zero. Several fields (SpO2, skin conductance,
breathing rate) are often missing.

Potentially informative measurements are research questions, not a fixed endorsed feature list. Sleep, activity,
physiological state and calendar rhythm can suggest mechanisms, but each has alternatives and measurement noise.
Month is a calendar proxy, not measured weather; weekday does not certify working days; exact dates must not
memorize answers.

No phone use, GPS, measured weather, location of the check-in, other survey answers or employment are exposed by
this harness. An unavailable observation is a limit, not evidence against a mechanism.

# Provenance

Executable local sources: `psych_agent/tree_data.py` (LifeSnaps adapter: `load_cases`, `field_catalog`), `targets.py`
(the daily label), `psych_agent/data.py` (authorized cleaned observation), `build_data.py` (participant filter).
External source: LifeSnaps (Yfantidou et al., Scientific Data 2023), Zenodo record listed in data/manifest.json.
