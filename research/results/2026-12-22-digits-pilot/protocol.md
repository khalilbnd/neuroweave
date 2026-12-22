# Pilot study: dense vs static sparse vs SET vs RigL on Digits

**Status:** exploratory pilot. The protocol was written before any run and is committed
together with the results. It is *not* a confirmatory test of H1–H4. It exercises the
Phase 4 pipeline at small scale and gives first estimates of effect sizes and variance.

## Fixed design
- Data: scikit-learn Digits (1,797 samples, 64 features, 10 classes). Stratified
  70/15/15 split per seed, standardized with training statistics.
- Model: 64–64–10 MLP, ReLU, softmax cross-entropy on logits, He-normal init.
- Optimizer: SGD, lr 0.05, momentum 0.9, weight decay 1e-4, batch 32, 30 epochs.
  **The same hyperparameters for every method. No per-method tuning.**
- Seeds 0–9. A seed fixes the split, the initialization (so every method starts from the
  same dense weights, masked), the data order and the topology RNG. Comparisons are
  paired by seed.
- Densities (both layers, uniform allocation): 0.1, 0.2, 0.4.
- Methods:
  - `dense`: reference
  - `static`: fixed random mask
  - `set`: SET as published (ζ = 0.3, final removal without regrowth, so it ends with
    fewer connections)
  - `set-eq`: SET without the final update (equal connection budget)
  - `rigl`: RigL (α = 0.3, ΔT = 100 steps, T_end = 0.75 of training)
- Test accuracy is taken once, after the final epoch. No early stopping.

## Primary comparisons (6 tests, Holm–Bonferroni at family-wise α = 0.05)
At each density: `rigl − static` and `set-eq − static` in test accuracy, paired by seed.
Test: two-sided paired t-test. A Wilcoxon signed-rank test is reported as a robustness
check. Effect: mean paired difference with a 95% t confidence interval.

## Secondary (descriptive only, no hypothesis tests)
Each sparse method vs `dense`; `set` vs `set-eq`; active parameters; theoretical forward
MACs per sample (= active weights); measured training time and test-set inference
latency (median of 20 runs). Hardware: AMD Ryzen 5 5600G, Windows 11, single process.

## Known limitations, fixed in advance
- Tiny dataset and model. The test split has ~270 samples, so one sample is ~0.37
  percentage points.
- No per-method hyperparameter tuning, which may disadvantage some methods.
- RigL's ΔT = 100 gives only 8 topology updates per layer on this short schedule
  (1,200 steps, T_end = 900 exclusive).
- Dense NumPy kernels: sparsity cannot reduce measured time here.

## Corrections after running
- 2026-12-22: the limitation above originally said "9 topology updates". That was an
  arithmetic error in the description, not a design change. The runs record 8 per layer.
