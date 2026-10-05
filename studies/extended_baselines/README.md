# Ridge, multilevel ridge and APFL baselines

Six model/objective combinations on the same frozen conventional CART features and splits. See [PROTOCOL.md](PROTOCOL.md) for the choices made before the run and [the complete results](../analysis/extended-baselines-20261004/REPORT.md).

From the repository root, with `requirements-baselines.txt` installed:

```
python -X utf8 -m unittest discover -s studies/extended_baselines -p 'test_*.py' -v
python -X utf8 studies/extended_baselines/run_suite.py --output studies/analysis/extended-baselines-NEW
python -X utf8 studies/extended_baselines/report.py studies/analysis/extended-baselines-NEW
```

Each target runs in a fresh process to isolate the dataset and target adapters. No paid model calls. The suite requires a new output directory and never overwrites old CART/Agent runs. Model selection and serialization for all six models precede test feature construction. The report recomputes counts from saved predictions.

References:

- [Adaptive Personalized Federated Learning, Deng, Kamani and Mahdavi (2020)](https://arxiv.org/abs/2003.13461): APFL shared/private models and locally learned mixing. Here we implement the paper's parameter interpolation, as specified in the protocol.
- [Authors' FedTorch implementation](https://github.com/MLOPTPSU/FedTorch): inspected for implementation context. Its output-mixture routine is not used by this parameter-mixture implementation.
- [RidgeClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeClassifier.html): least-squares classification by converting binary labels to -1/+1. Our solver additionally handles equal-person weights and personal coefficient deviations.

Multilevel ridge is a penalized linear mixed model with independent Gaussian priors on personal intercepts/slopes and validation-chosen shrinkage; it is not REML inference. APFL is a single-machine simulation of federated optimization, not a distributed privacy/security benchmark. These details define the implemented comparators.
