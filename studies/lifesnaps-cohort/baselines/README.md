# LifeSnaps CART baselines

Completed run: [cart-comparison-20261004-054700](runs/cart-comparison-20261004-054700/REPORT.md).

Targets: `valence`, `tiredness`, matching the two official Agent studies. Both methods use the same frozen 113-column conventional feature bank, chronological day split, source labels and train-only personal preprocessing. The feature bank is adapted to LifeSnaps daily summaries, not copied from Agent cards.

- `cart_features.py`: fixed sensor summaries, missingness, calendar, coverage and personal z-scores.
- `cart_baselines.py`: one CPU, one target/method per process. Reuses PMData's scoring, pair representation and frozen-tree replay helpers; PMData scripts and results were not changed.
- `summarize_cart.py`: independently recounts saved test predictions; produces REPORT.md, comparison.json and checks.json. Reports person-equally-weighted accuracy alongside the previous pooled-pair accuracy, coverage and sign counts.
- `test_cart_features.py`: missing/zero/signed values, no outcome/history leakage, training-only personal reference.

From this study directory, use a Python environment with numpy, scikit-learn and threadpoolctl:

```powershell
python -X utf8 baselines/cart_baselines.py --target valence --method regression --output baselines/runs/NEW/regression/valence
python -X utf8 baselines/cart_baselines.py --target valence --method pairwise --regression baselines/runs/NEW/regression/valence --output baselines/runs/NEW/pairwise/valence
python -X utf8 baselines/cart_baselines.py --target tiredness --method regression --output baselines/runs/NEW/regression/tiredness
python -X utf8 baselines/cart_baselines.py --target tiredness --method pairwise --regression baselines/runs/NEW/regression/tiredness --output baselines/runs/NEW/pairwise/tiredness
python -X utf8 baselines/summarize_cart.py baselines/runs/NEW
```

Existing output directories cannot be overwritten. All selection uses validation only; no refitting or tuning on test. Regression uses equal-person validation MSE, pairwise uses equal-person validation all-pair excess. This compares complete learning procedures, not a loss-only ablation. Neither CART has the Agent's person-level delivery filter.

Checks: 3 adapter tests plus 17 existing shared baseline tests passed. Saved predictions were independently checked for 132 participant-target-method combinations and 8,728 test pairs. All four exported trees replayed identically to sklearn; pairwise preprocessing/splits match regression exactly. Agent artifacts were read only, with hashes checked.

The reported outcomes are same-day retrospective associations; full-day inputs may follow some mood check-ins. Source-derived sleep ratios are retained as supplied. No paid API calls were made.
