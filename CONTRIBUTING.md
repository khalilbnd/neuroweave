# Contributing to NeuroWeave

Thank you for your interest. NeuroWeave is a research codebase, so correctness and
honesty of claims matter more than feature count.

## Development setup

```bash
cd engine
uv sync                         # locked environment (Python >= 3.11)
uv run pytest                   # tests
uv run ruff format . ../examples
uv run ruff check . ../examples
uv run mypy                     # strict
```

For the studio toolchain: `cd studio && npm ci && npm run typecheck`.

## Rules for engine code

1. **NumPy only** in `engine/neuroweave`. Do not import PyTorch, TensorFlow, JAX or Keras,
   and do not add runtime dependencies without discussion. SciPy may be added for sparse
   operations in Phase 2.
2. **Every new differentiable operation needs:**
   * a docstring with the forward formula and the derived backward formula,
   * a page or section in `docs/math/`,
   * a hand-computed unit test on a small fixed input,
   * a finite-difference gradient check (`neuroweave.autograd.check_layer_gradients`).
3. **One implementation per formula.** Reuse `activations.functional` and similar helpers
   rather than re-deriving them.
4. **Explicit randomness.** Accept a `SeedLike` (int or `numpy.random.Generator`). Never
   use `np.random.seed` or module-level random functions.
5. **Validate inputs** at public boundaries with clear error messages, and test the error
   paths.
6. **Strict typing.** The codebase passes `mypy --strict`, and new code must too.

## Rules for research contributions

* Every reported number must come from a committed script and a recorded run (command,
  seed, configuration, environment). Illustrative or placeholder numbers must never look
  like measurements.
* State hypotheses before running experiments (`research/hypotheses/`).
* Report negative results and limitations.
* Cite related work with links, and verify citations against the source.

## Pull requests

* Keep pull requests focused. One milestone or feature per PR.
* Fill in the PR template checklist.
* CI must pass: lint, types, tests on Python 3.11–3.14, docs build, studio typecheck.
* Update `CHANGELOG.md` under *Unreleased*.

## Commit messages

Use the imperative mood ("Add RigL regrowth"). Reference issues where relevant.
