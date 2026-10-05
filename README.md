# Learning Personal Psychological Patterns with Privacy-Preserving LLM Agents

Code and experiment records for the paper of the same title (Zimu Xu, Eric Samikwa, Torsten Braun; University of
Bern).

LLM researcher agents learn which everyday situations go with a better or worse psychological state for each person.
Each rule they produce compares two kinds of the person's days and carries an explanation of the difference. The
agents work through a privacy-preserving interface, *Private Adaptation through Shared Programs* (PASP):
- **Agents write shared programs.** A program is a measurement with an optional fitting procedure and a cut.
- **Clients adapt the programs locally.** The programs run on each person's data, which fits that person's
  parameters there.
- **A trusted server releases only population summaries.** It checks the code against an AST policy and aggregates
  the clients' statistics.

The agents never see personal records or fitted parameters. A controller assigns researchers to situations
(contexts). Rules are validated once on held-out days. A rule reaches a person only when that person's training and
validation evidence both support its direction.

- **What the agents found:** [MECHANISMS.md](MECHANISMS.md) groups the 434 registered rules into eight families,
  with one representative rule each.
- **Results:** the tables below come from [`studies/analysis/paper-tables.json`](studies/analysis/paper-tables.json).
- **Run records:** every researcher's transcript, tool calls with the pooled results they returned, the rule trees,
  reviews and evaluations are under `studies/*/runs/`. The layout is described [below](#run-records).

## Setup

- **Agents:** Claude Code (2.1.x) as the agent harness. The model is DeepSeek V4.1 (`deepseek-flash` through
  DeepSeek's Anthropic-compatible endpoint) with low reasoning effort.
- **Tools:** the researchers are confined to the study's MCP tools (`harness/mcp_server.py`). File, shell and web
  tools are denied.
- **Data:** PMData has 16 participants, with stress, mood and readiness as targets. LifeSnaps has 33 participants
  with at least 40 labelled days, with valence and tiredness as targets.
- **Splits:** each person's days are split in calendar order: 60% training, 20% validation, 20% test.
- **Study protocol:** two layers. One root researcher works over all days. Then one condition researcher works per
  side of each root rule that has enough people. The query allowances are 50 pooled results for the root researcher
  and 25 for each condition researcher. Budget: 10 CNY per study, including an independent code reviewer.

## Results

Person-averaged accuracy on issued comparisons, in %. The number of people who received at least one comparison is
in parentheses. † marks a constant model, which issues no comparison and is counted as 50%.

| Dataset | Target | CART reg. | CART pair. | Ridge reg. | Ridge pair. | Multilevel reg. | Multilevel pair. | APFL reg. | APFL pair. | Ours |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PMData | stress | 50.00† (0) | 50.33 (16) | 52.97 (16) | 51.05 (16) | 53.74 (16) | 52.13 (16) | 50.00† (0) | 52.56 (15) | **55.34 (13)** |
| PMData | mood | 50.00† (0) | 51.20 (16) | 50.80 (16) | 49.36 (16) | 51.11 (16) | 49.95 (16) | 50.00† (0) | 49.87 (15) | **53.95 (13)** |
| PMData | readiness | 50.00† (0) | 55.07 (16) | 55.29 (16) | 55.34 (16) | 53.47 (16) | 55.79 (16) | 53.46 (16) | 55.75 (15) | **56.66 (15)** |
| LifeSnaps | valence | 58.63 (16) | **61.06 (33)** | 53.22 (33) | 52.99 (33) | 52.29 (33) | 53.16 (33) | 50.31 (33) | 48.84 (33) | 60.71 (17) |
| LifeSnaps | tiredness | 40.22 (17) | 51.68 (30) | 52.61 (33) | **53.37 (33)** | 49.95 (33) | 50.83 (33) | 50.00† (0) | 50.33 (33) | 51.97 (19) |

The ablations change one thing each:
- **Without learned personal parameters** reruns the whole study with `PSY_PERSONALIZATION=off`: no fitting, and one
  fixed cut for everyone.
- **Including phenomena** delivers the same frozen rules plus those labelled as phenomena.

| Dataset | Target | Ours | Without learned personal parameters | Including phenomena |
|---|---|---:|---:|---:|
| PMData | stress | 55.34 (13) | 51.45 (12) | 54.30 (13) |
| PMData | mood | 53.95 (13) | 49.99 (12) | 53.49 (13) |
| PMData | readiness | 56.66 (15) | 53.22 (14) | 56.66 (15) |
| LifeSnaps | valence | 60.71 (17) | 51.21 (18) | 60.71 (17) |
| LifeSnaps | tiredness | 51.97 (19) | 53.39 (21) | 51.97 (20) |

## Repository layout

```
MECHANISMS.md                      what the researcher agents found, grouped into families
data-prep/                         download and preparation of PMData and LifeSnaps (no data included)
studies/
  pmdata-cohort/                   PMData study
    harness/                       the environment: MCP tools, sandbox, multi-researcher controller, evaluation
      docs/                        the documents the researchers read (task, standards, statistics, data)
      tests/                       scripted researcher on real data, no API calls
    settings.json                  study settings
    baselines/                     CART baselines (regression and pairwise) and their frozen evaluations
    runs/                          the paper's runs (3 main, 3 shared-rules ablation)
  lifesnaps-cohort/                LifeSnaps study, same structure; harness/build_data.py builds its data/
  extended_baselines/              ridge, multilevel ridge and APFL baselines (regression and pairwise)
  delivery_rescore.py              scores frozen runs under the paper's delivery rule
  shared_rules_ablation_report.py  the personalization ablation table
  analysis/                        scored outputs behind the paper's tables
```

## Run records

Each directory in `studies/*/runs/` holds one study:

| File | Content |
|---|---|
| `run.json`, `status.json` | settings, target, environment switches, cost |
| `roles.jsonl` | the researchers launched by the controller: role, context, allowance |
| `roles.tar.xz` | per researcher: Claude Code transcript (`stream.jsonl`), system note, MCP and permission settings, cost |
| `env/tree.json` | the registered rules (cards): measurement, cut, direction, kind (natural or phenomenon), explanation, context |
| `env/measurements.json` | the code of every saved measurement (`measure`, optional `fit`) and its description |
| `env/tool-calls.jsonl` | every tool call with the pooled result it returned |
| `env/reviews.jsonl` | the independent reviewer's verdicts on code against description |
| `env/fits.json` | per-person fitted parameters and cuts, kept on the data side during the study |
| `judged-validation-fitted.json`, `evaluation.json` | the single validation pass and the test evaluation |

Main runs: stress `multi-20261003-232604`, mood `multi-mood-20261004-031417`, readiness
`multi-readiness-20261004-031419`, valence `multi-valence-20261004-041807`, tiredness `multi-tiredness-20261004-041809`.
Shared-rules ablation: the five `multi-shared-*` runs.

The datasets' participant identifiers appear in per-person files. No raw data and no value caches are included.

## Reproducing

Python 3.12. The harness and data preparation need `requirements.txt` (numpy, and pymongo for BSON decoding only).
The baselines need `requirements-baselines.txt` (numpy, scipy, scikit-learn, and CPU PyTorch for APFL).

1. **Data.** From the repository root:
   - run `data-prep/Get-PublicData.ps1` (or download the two archives listed in it by hand);
   - then `python data-prep/prepare-public-data.py`;
   - copy `public-data/prepared/pmdata` to `studies/pmdata-cohort/data`;
   - run `python studies/lifesnaps-cohort/harness/build_data.py`.
2. **Tests (no API calls).** From a study directory: `python -m unittest harness.tests.test_cohort` (PMData), or
   `PSY_TARGET=valence python -m unittest harness.tests.test_lifesnaps` (LifeSnaps).
3. **A study.** Requires the Claude Code CLI and a DeepSeek API key in `DEEPSEEK_API_KEY`. The target is chosen
   with `PSY_TARGET` (PMData: `stress`, `mood`, `readiness`; LifeSnaps: `valence`, `tiredness`). Run
   `PSY_TARGET=mood python harness/multi.py --budget-cny 10`. Add `PSY_PERSONALIZATION=off` for the shared-rules
   ablation; with the switch on, the documents and tool descriptions are exactly those of the main runs.
4. **Validation and test.** `python harness/freeze_validate.py <run_id> --sweep 0 0.5 0.6 0.7 0.8 0.9`.
5. **The paper's delivery rule.** No population gate; explained rules only; delivery when the person's training and
   validation evidence are both positive. Run
   `python studies/delivery_rescore.py --study studies/<study> --run <run_id> --no-population-gate --exclude-phenomenon --require-training-positive --output <file>`.
   It reads the value caches written by step 4.

## Data

- PMData: Thambawita et al., 2020, https://datasets.simula.no/pmdata/ (CC BY 4.0 on the current official page).
- LifeSnaps: Yfantidou et al., 2022, https://zenodo.org/records/7229547 (CC BY 4.0).
