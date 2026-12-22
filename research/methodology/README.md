# Experimental methodology (draft)

This protocol will be finalised and frozen before Phase 4 experiments start. Any change
after that point is recorded here with its date and reason.

## Principles
1. **Pre-registration.** Hypotheses, metrics, seeds, budgets and statistical tests are
   fixed in writing before the runs.
2. **Equal tuning budget.** Every method, baselines included, gets the same
   hyperparameter search budget on the validation split. (Gale et al., 2019 show that
   under-tuned baselines distort conclusions.)
3. **Test split used once.** Model selection uses the validation split only.
4. **Real numbers only.** Every reported value traces to a JSON record produced by a
   script in `experiments/`, with its configuration, seed and environment.
5. **Negative results are reported** with the same prominence as positive ones.

## Controls
* Same architecture, initialization scheme, optimizer, learning-rate schedule, number of
  steps and batch size across methods.
* Sparse methods are compared at an **equal global active-connection budget**.
* Each seed controls initialization, mask initialization, data order and splits through
  independent `SeedSequence` streams. Paired comparisons use the same seed across methods.

## Metrics (planned)
| Metric | Kind |
|---|---|
| Train / validation loss per epoch | measured |
| Test accuracy (final, once) | measured |
| Active parameters, global and per-layer density | exact count |
| Topology changes per update (pruned / regrown / reallocated) | exact count |
| Training FLOPs / MACs | **theoretical**, computed from densities |
| Training wall-clock time, inference latency | **measured**, with hardware recorded |
| Peak memory | **measured** (`tracemalloc` for Python allocations, documented limitation) |
| Parameter exploration rate (ITOP) | exact count |

Theoretical operation counts and measured runtimes are always reported in separate
columns and never conflated. Dense NumPy kernels on masked weights do *not* realise
theoretical sparse speed-ups.

## Statistics (planned)
* At least 5 seeds for exploratory comparisons and 10 for confirmatory hypothesis tests.
* Report mean ± standard deviation and 95% confidence intervals (bootstrap or t-based,
  as stated).
* Paired comparisons: paired t-test or Wilcoxon signed-rank (chosen before running), with
  Holm–Bonferroni correction across the comparisons of one hypothesis.
* Effect sizes are reported alongside p-values.

## Hardware envelope
CPU-first: AMD Ryzen 5 5600G, 16 GB RAM. GPU is optional and never required. Experiments
use small MLPs on Digits, MNIST and Fashion-MNIST, sized so a full multi-seed sweep fits in
hours, not days.
