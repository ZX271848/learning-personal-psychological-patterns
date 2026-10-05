# Additional baselines: frozen protocol

This suite adds pooled ridge, multilevel ridge, and Adaptive Personalized Federated Learning (APFL) on PMData (stress, mood, readiness) and LifeSnaps (valence, tiredness). Each method has a score-regression and a pairwise version. Existing CART and Agent runs are read-only.

## Data and comparison

- Reuse each conventional CART run's exact day IDs, chronological train/validation/test partitions, feature definitions, imputation, and personal training z-scores: 87 columns for PMData and 113 for LifeSnaps. No Agent-generated measurement is used.
- Add global, equal-person training mean/SD scaling for numerical conditioning. Pair inputs remain `[x_A, x_B, x_A-x_B]`; their scaler is fitted on ordered training pairs. These are the same variables as CART, with different numerical scaling.
- Pair training uses only different-label days within the same person's training partition, in both orders. Each informative person has equal total training weight. No cross-partition or cross-person pairs.
- Regression uses the original labels and squared loss. Pairwise ridge is least-squares classification with labels -1/+1; APFL uses binary cross entropy with labels 0/1.
- Regression hyperparameters minimize equal-person validation MSE. Pairwise hyperparameters and margins maximize equal-person validation all-pair excess, with abstention contributing zero. Margins are 0, 0.1, 0.2, 0.4, as for pairwise CART. Include a constant train-mean regression model and an all-abstain pairwise model for every family.
- Freeze preprocessing, parameters, checkpoint, and margin before test scoring. No refitting on validation, individual delivery filter, test-selected direction, or test-selected hyperparameters.

## Pooled and multilevel ridge

Pooled ridge minimizes mean person loss plus lambda times the squared shared slope norm; its intercept is unpenalized. Lambda grid: 0.0001, 0.001, 0.01, 0.1, 1, 10, 100.

Multilevel ridge fits `y = b0 + x b + u0_person + x u_person`. The shared slope penalty is lambda_global, and the mean squared norm of personal intercept/slope deviations has penalty lambda_personal. Both use the same seven-value grid. This is a Gaussian random-intercept/random-slope MAP model with validation-selected shrinkage, not sequential block-entry regression or REML estimation. A block normal-equation solver computes the exact penalized least-squares optimum. Participants without informative pair training receive the shared coefficients.

For pairwise ridge, the signed score is `(f(A,B)-f(B,A))/2`, on the -1/+1 training scale. It is not a probability. A comparison is made only when its absolute score exceeds the selected margin. The regression versions compare predicted day scores directly and abstain only on equal predictions.

## APFL neural network

We implement the parameter-mixture objective and local-descent updates in Equations 5–8 of [Deng, Kamani and Mahdavi, Adaptive Personalized Federated Learning (2020)](https://arxiv.org/abs/2003.13461). Each participant is a client. Clients have a shared-network copy and a persistent private network. Their personalized network parameters are `alpha_i * private_i + (1-alpha_i) * shared`. Only shared-network updates are averaged, with equal client weights. Alpha starts at 0.5 and is learned from the client's training loss by projected gradient descent onto [0,1]. Private weights and alpha are not aggregated.

This is our implementation of the paper's parameter-interpolation formulation, not a claim to reproduce its published benchmark scores. The authors' FedTorch implementation also offers an output-mixture implementation; neural parameter and output mixtures are different.

- Architecture: one hidden layer, 16 ReLU units, one scalar output. Full participation of all training-informative clients, two local minibatch steps per round, batch size 32 sampled with replacement. For pairs, each batch contains 16 forward examples and their reverses.
- SGD, learning rates 0.01 or 0.05; weight decay 0.001 or 0.01 (weights, not biases); learning rate divided by `1 + round/100`. Per-client gradient norm clipped at 10 as a numerical safeguard. Alpha updated once per round with the same learning rate.
- 200 communication rounds; validation chooses among checkpoints 25, 50, 100, 200. Seed 1729 for all configurations. Regression labels are standardized with equal-person training mean/SD, then predictions are transformed back.
- Pairwise output is a logit. Score is `sigmoid(f(A,B))-sigmoid(f(B,A))`, with the same margin grid as CART. Clients with no informative training pairs use the global model.
- Ties in validation performance prefer the null model, then stronger regularization, then earlier checkpoints/lower learning rates, then larger margins. Each objective is trained separately.
- This is a single-machine simulation of the federated optimization; it evaluates personalized learning performance, not network overhead or a cryptographic privacy guarantee.

## Evaluation and verification

Primary: equal-person in-claim accuracy and coverage. Each person's accuracy is `(wins + 0.5*ties) / declared_pairs`; average only over people with at least one declaration. Report answered/total people, equal-person pair coverage, pooled pair coverage, positive/negative/zero people, and all-pair excess. Test includes all within-person day pairs, including true ties. Regression additionally reports macro MSE/MAE.

Tests cover the multilevel solver against a dense augmented-design solution, shrinkage to pooled ridge, equal-client weighting, APFL mixture endpoints and adaptive-alpha gradients, reversed-pair antisymmetry, and day/pair score equivalence. Every selected model is serialized and replayed for matching test predictions. Source splits, encoder and data hashes are recorded; source CART results are never changed. CPU use is limited to one numerical thread per process.
