# NeuroWeave research

This directory holds the scientific side of the project. It is kept separate from the
engine so that claims, evidence and code can be reviewed independently.

| Directory | Contents |
|---|---|
| [`literature/`](literature/) | Related-work review with sources, publication details and summaries |
| [`hypotheses/`](hypotheses/) | Falsifiable hypotheses with measurable outcomes and status |
| [`methodology/`](methodology/) | Experimental protocols, controls and statistical procedures |
| [`results/`](results/) | Recorded results of real runs only, including negative results |
| [`papers/`](papers/) | Drafts of write-ups (none yet) |

## Research question

> Can a neural network dynamically reorganize its connectivity during training to maintain
> competitive predictive performance while reducing active parameters and computational
> requirements?

The proposed direction is **Adaptive Layer-Wise Connectivity Budgeting (ALCB)**: a
dynamic sparse training method that reallocates a fixed global budget of active
connections across layers according to a per-layer utility signal.

## Current status (2026-12-22)

* One pilot study has been run: dense, static sparse, SET and RigL on Digits
  (`results/2026-12-22-digits-pilot/`), written up as a technical report
  (`papers/neuroweave-tech-report/`). **ALCB has not been implemented or evaluated.**
* The literature review is a first pass, and closely related prior work already exists
  (see `literature/related-work.md`, especially DSR and SNFS). **No novelty is claimed.**
  Whether ALCB contributes anything beyond prior work is itself an open research question.
