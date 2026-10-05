# CART baselines (PMData)

The paper compares against two CART configurations. Both use the same fixed conventional features and the same
day splits as the agent:
- **Regression CART** ([`runs/cart-conventional-20261004-044712`](runs/cart-conventional-20261004-044712/REPORT.md))
  fits one pooled tree on the numeric labels. Its predicted scores are compared within each person.
- **Pairwise CART** ([`runs/cart-pairwise-20261004-051055`](runs/cart-pairwise-20261004-051055/REPORT.md)) trains
  classification trees on same-person day pairs with different labels.

**Features.** The [feature protocol](CONVENTIONAL-PROTOCOL.md) fixes 87 columns:
- 25 daily activity, heart-rate and main-sleep measurements;
- each measurement's personal z-score and missing flag;
- calendar and recording coverage.

No historical window summaries or interactions are used. Personal references are fitted on training days only.

**Regression CART.** Hyperparameters are chosen by validation MSE. On PMData, validation selected a constant model
for all three targets, so no comparison is issued.

**Pairwise CART.** Inputs are day A, day B and A minus B, with both orders weighted equally. Predictions are
antisymmetrized. Depth, leaf support and abstention are chosen by the validation all-pair excess.

Every experiment is pinned to one CPU. The encoder and tree are frozen before test features are built. Test
predictions, metrics, source fingerprints, split ids and readable trees are kept in each run.

From `studies/pmdata-cohort`, with `requirements-baselines.txt` installed:

```
python -X utf8 -m unittest discover -s baselines -p 'test_cart_*.py' -v
python -X utf8 baselines/cart_regression.py --feature-mode conventional --target stress --output baselines/runs/NEW_RUN/stress
python -X utf8 baselines/cart_pairwise.py --target stress --source-run baselines/runs/cart-conventional-20261004-044712 --output baselines/runs/NEW_PAIRWISE_RUN/stress
python -X utf8 baselines/summarize_pairwise_cart.py baselines/runs/NEW_PAIRWISE_RUN
```

Repeat for `mood` and `readiness`, each in a fresh interpreter. The scripts also support earlier feature modes
(`--feature-mode raw`, and the default engineered mode); those runs are not part of the paper.
