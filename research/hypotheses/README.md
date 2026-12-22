# Hypotheses

Each hypothesis is falsifiable, names its measurable outcome and control, and carries a
status. Status values: `proposed`, `protocol fixed`, `running`, `supported`, `refuted`,
`inconclusive`. **None has been tested.**

The thresholds below are *proposals to be fixed before running*. They must not be tuned
after seeing results.

## H0: engine correctness (prerequisite)
* Statement: analytical gradients of every layer, loss and composite model agree with
  central finite differences to a relative error of $10^{-6}$ or better, in float64.
* Status: **supported.** Enforced by the test suite (`engine/tests/`). This is a software
  verification property, not a research finding.

## H1: dynamic sparse training retains accuracy at moderate sparsity
* Statement: at 80% and 90% weight sparsity, SET and RigL MLPs on MNIST reach test accuracy
  within 1 percentage point of a dense MLP with the same architecture and training budget.
* Control: dense MLP; static sparse MLP with the same initial mask.
* Outcome: mean test accuracy over ≥5 seeds, with 95% confidence intervals.
* Purpose: reproduces published qualitative findings and validates the sparse
  implementation before ALCB is studied.
* Status: proposed

## H2: adaptive layer-wise allocation beats fixed allocation at equal budget
* Statement: at equal global active-connection budget and equal training steps, ALCB
  achieves higher mean test accuracy than RigL with (a) uniform and (b) ERK layer-wise
  allocation.
* Controls: RigL-uniform, RigL-ERK, and **SNFS-style momentum redistribution** (the closest
  prior work).
* Outcome: paired difference in test accuracy over ≥10 seeds. Significance by a paired test
  with correction for multiple comparisons (see methodology).
* Refuted if: no ALCB configuration beats RigL-ERK and SNFS-style redistribution at the
  pre-registered significance level.
* Status: proposed

## H3: the choice of utility signal matters
* Statement: ALCB's performance depends on the layer utility signal. Candidates include
  mean dense-gradient magnitude of inactive connections, mean momentum magnitude, the
  fraction of surviving weights (DSR-like), and a random-utility control.
* Outcome: ablation over utility signals with all other settings fixed.
* Refuted if: the random-utility control performs as well as the informed signals. That
  would indicate that any benefit comes from reallocation per se, or from noise.
* Status: proposed

## H4: reallocation stability
* Statement: without smoothing (EMA coefficient 0) or density bounds, layer budgets
  oscillate, and accuracy is lower than with smoothing and bounds.
* Outcome: variance of per-layer density over time, and test accuracy.
* Status: proposed

## Open questions (not yet hypotheses)
* Is the softmax temperature a meaningful knob, or does it collapse to "uniform" vs "argmax"
  in practice?
* Does reallocation help mostly by rescuing a bottleneck layer (for example the input layer
  of an MNIST MLP)? A simple layer-wise density sweep may answer this without any adaptive
  algorithm.
* How do theoretical FLOP savings at these sizes compare with measured CPU time, given
  NumPy dense kernels?
