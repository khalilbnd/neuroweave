# Reproducibility

## What is guaranteed

On a fixed platform (same OS, CPU architecture, Python, NumPy and BLAS build), the same
seed and configuration give **bit-identical** training: identical per-epoch losses and
identical final weights. The test suite asserts this
(`test_training_is_bitwise_reproducible`, `test_digits_example_learns_and_is_reproducible`).

Across platforms or BLAS builds, results can differ in the last bits, because
floating-point summation order inside matrix multiplication is not fixed. Those
differences can grow over training. Cross-platform comparisons should therefore rely on
statistics over several seeds, never on exact equality.

## How it is achieved

1. **No global random state.** Every stochastic operation takes an explicit
   `numpy.random.Generator`.
2. **Independent streams.** Examples derive separate generators for initialization, data
   splitting and shuffling with `numpy.random.SeedSequence`, so changing one does not
   perturb the others.
3. **Locked dependencies.** `engine/uv.lock` pins every package version. `uv sync --locked`
   reproduces the environment.
4. **Recorded runs.** Example and experiment outputs record the full configuration, seed,
   per-epoch history and environment (Python, NumPy, platform) in JSON.

## Reporting rules

* A number appears in documentation only if it was produced by a recorded run. The
  command and seed must be stated next to it.
* Theoretical operation counts (MACs) and measured wall-clock times are always labelled as
  such and reported separately.
* Comparative claims require several seeds and a stated statistical procedure (see
  `research/methodology/`).
