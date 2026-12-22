# Graph Report - neuroweave  (2026-12-22)

## Corpus Check
- 113 files · ~36,547 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 21 file(s) not represented in the graph (top: (none) 13, .tex 4, .typed 1)

## Summary
- 1025 nodes · 2632 edges · 62 communities (51 shown, 11 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 276 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6db0ff0d`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- FloatArray
- numpy
- Sequential
- Dense
- neuroweave/__init__.py
- mkdocs.yml
- digits_pilot.py
- test_digits_example.py
- digits_mlp.py
- Parameter
- Dynamic sparse training (fixed or adaptive topology during training)
- compilerOptions
- body
- package.json
- Gradient checking
- body
- body
- test
- jobs
- steps
- make_assets.py
- run
- NeuroWeave
- Hypotheses
- Contributing to NeuroWeave
- README.md
- Optimization
- Quick start
- Roadmap
- updates
- with
- Experimental methodology (draft)
- Activation functions
- Loss functions
- contact_links
- docs
- Installation
- PULL_REQUEST_TEMPLATE.md
- on
- Code of Conduct
- lint
- NeuroWeave research
- index.ts
- benchmarks/README.md
- Pilot study: dense vs static sparse vs SET vs RigL on Digits
- test_topology.py
- experiments/README.md
- papers/README.md
- results/README.md
- check.sh
- studio/README.md
- neuroweave
- SparseDense
- test_losses.py
- Layer
- Security Policy
- RigL: Rigged Lottery
- CrossEntropyLoss
- Reproducibility
- Architecture

## God Nodes (most connected - your core abstractions)
1. `FloatArray` - 96 edges
2. `SparseDense` - 57 edges
3. `Sequential` - 51 edges
4. `Dense` - 48 edges
5. `Layer` - 41 edges
6. `CrossEntropyLoss` - 40 edges
7. `Parameter` - 40 edges
8. `TrainState` - 39 edges
9. `fit()` - 39 edges
10. `SGD` - 32 edges

## Surprising Connections (you probably didn't know these)
- `Rules for engine code` --references--> `check_layer_gradients()`  [INFERRED]
  CONTRIBUTING.md → engine/neuroweave/autograd/gradcheck.py
- `Changed` --references--> `Dense`  [INFERRED]
  CHANGELOG.md → engine/neuroweave/layers/dense.py
- `Numerical conventions` --references--> `Dense`  [INFERRED]
  docs/architecture.md → engine/neuroweave/layers/dense.py
- `Train a classifier` --references--> `Dense`  [INFERRED]
  docs/quickstart.md → engine/neuroweave/layers/dense.py
- `Phase 2: sparse neural networks (Done)` --references--> `SparseDense`  [INFERRED]
  docs/roadmap.md → engine/neuroweave/layers/sparse_dense.py

## Import Cycles
- None detected.

## Communities (62 total, 11 thin omitted)

### Community 0 - "FloatArray"
Cohesion: 0.05
Nodes (32): Categorical cross-entropy, From logits (recommended), From probabilities, log_softmax(), relu(), sigmoid(), softmax(), ReLU (+24 more)

### Community 1 - "numpy"
Cohesion: 0.07
Nodes (34): Determinism, Implementation, Initialization, References, Why scale matters, _check_fans(), get_initializer(), glorot_normal() (+26 more)

### Community 2 - "Sequential"
Cohesion: 0.06
Nodes (37): Added (Phases 0-1), Added (pilot study and technical report), Changed, Changelog, [Unreleased], Backpropagation and the chain rule, Dense layer, Element-wise layers (+29 more)

### Community 3 - "Dense"
Cohesion: 0.05
Nodes (43): API, Tanh, _check(), check_layer_gradients(), objective(), check_model_gradients(), compare_gradients(), GradCheckResult (+35 more)

### Community 4 - "neuroweave/__init__.py"
Cohesion: 0.20
Nodes (5): load_state(), save_state(), test_rejects_bad_inputs(), test_rejects_foreign_npz_and_pickles(), test_round_trip_with_metadata()

### Community 5 - "mkdocs.yml"
Cohesion: 0.05
Nodes (37): RigL, SET, docs_dir, extra_javascript, Installation, Quick start, markdown_extensions, pymdownx.arithmatex (+29 more)

### Community 6 - "digits_pilot.py"
Cohesion: 0.20
Nodes (6): analyse(), holm(), load_example(), main(), run_all(), t_interval()

### Community 7 - "test_digits_example.py"
Cohesion: 0.19
Nodes (5): What is guaranteed, _load_example(), test_digits_example_learns_and_is_reproducible(), test_sparse_variants_train(), test_unknown_algorithm_is_rejected()

### Community 8 - "digits_mlp.py"
Cohesion: 0.27
Nodes (7): build_algorithm(), build_model(), DigitsConfig, load_digits(), main(), parse_args(), run()

### Community 9 - "Parameter"
Cohesion: 0.08
Nodes (16): Optimizer, SGD, Parameter, test_rigl_resets_momentum_of_changed_connections(), test_sgd_reset_state_clears_momentum_only_where_requested(), _param(), test_invalid_hyperparameters(), test_invalid_parameter_lists() (+8 more)

### Community 10 - "Dynamic sparse training (fixed or adaptive topology during training)"
Cohesion: 0.17
Nodes (11): Foundations of pruning, Frankle & Carbin, 2019: The Lottery Ticket Hypothesis, Gale et al., 2019: The State of Sparsity in Deep Neural Networks, Han et al., 2015: Learning both Weights and Connections for Efficient Neural Networks, Hoefler et al., 2021: Sparsity in Deep Learning, Lee et al., 2019: SNIP, Related work: sparse and dynamic sparse training, Surveys and evaluation methodology (+3 more)

### Community 11 - "compilerOptions"
Cohesion: 0.12
Nodes (15): compilerOptions, exactOptionalPropertyTypes, isolatedModules, lib, module, moduleResolution, noEmit, noFallthroughCasesInSwitch (+7 more)

### Community 12 - "body"
Cohesion: 0.14
Nodes (13): description, label, placeholder, render, body, attributes, id, type (+5 more)

### Community 13 - "package.json"
Cohesion: 0.15
Nodes (13): typescript, description, devDependencies, typescript@7.1.2, engines, node, license, name (+5 more)

### Community 14 - "Gradient checking"
Cohesion: 0.33
Nodes (6): Central differences, Checking a layer in isolation, Comparison metric and tolerance, Gradient checking, Implementation, Non-differentiable points

### Community 15 - "body"
Cohesion: 0.17
Nodes (11): description, label, body, attributes, id, type, validations, description (+3 more)

### Community 16 - "body"
Cohesion: 0.17
Nodes (11): description, label, body, attributes, id, type, validations, description (+3 more)

### Community 17 - "test"
Cohesion: 0.17
Nodes (12): os, python, test, include, os, python, fail-fast, matrix (+4 more)

### Community 18 - "jobs"
Cohesion: 0.18
Nodes (10): name, runs-on, concurrency, cancel-in-progress, group, jobs, audit, name (+2 more)

### Community 19 - "steps"
Cohesion: 0.24
Nodes (11): steps, name, runs-on, steps, example, name, run, uses (+3 more)

### Community 20 - "make_assets.py"
Cohesion: 0.27
Nodes (5): figure_accuracy(), figure_forest(), pct(), table_gradcheck(), table_pilot()

### Community 21 - "run"
Cohesion: 0.25
Nodes (8): run, defaults, studio, defaults, working-directory, defaults, name, runs-on

### Community 22 - "NeuroWeave"
Cohesion: 0.22
Nodes (9): Contributing, Documentation, License, NeuroWeave, Principles, Publication, Quick start, Repository layout (+1 more)

### Community 23 - "Hypotheses"
Cohesion: 0.25
Nodes (7): H0: engine correctness (prerequisite), H1: dynamic sparse training retains accuracy at moderate sparsity, H2: adaptive layer-wise allocation beats fixed allocation at equal budget, H3: the choice of utility signal matters, H4: reallocation stability, Hypotheses, Open questions (not yet hypotheses)

### Community 24 - "Contributing to NeuroWeave"
Cohesion: 0.29
Nodes (6): Commit messages, Contributing to NeuroWeave, Development setup, Pull requests, Rules for engine code, Rules for research contributions

### Community 26 - "Optimization"
Cohesion: 0.29
Nodes (6): L2 weight decay, Momentum, Optimization, References, Stochastic gradient descent, Verification

### Community 27 - "Quick start"
Cohesion: 0.29
Nodes (6): One step by hand, Quick start, Save and load, The Digits example, Train a classifier, Verify gradients

### Community 28 - "Roadmap"
Cohesion: 0.15
Nodes (10): Design principles, NeuroWeave, What is implemented, Phase 0: repository foundation (Done), Phase 1: dense engine (Done), Phase 2: sparse neural networks (Done), Phase 3: ALCB research algorithm (Planned), Phase 4: experimental research (Planned) (+2 more)

### Community 29 - "updates"
Cohesion: 0.29
Nodes (6): interval, updates, directory, package-ecosystem, schedule, version

### Community 30 - "with"
Cohesion: 0.29
Nodes (7): with, cache, cache-dependency-path, enable-cache, name, node-version, path

### Community 31 - "Experimental methodology (draft)"
Cohesion: 0.29
Nodes (6): Controls, Experimental methodology (draft), Hardware envelope, Metrics (planned), Principles, Statistics (planned)

### Community 32 - "Activation functions"
Cohesion: 0.33
Nodes (6): Activation functions, Implementation, ReLU, Sigmoid, Softmax, Tanh

### Community 33 - "Loss functions"
Cohesion: 0.67
Nodes (3): Implementation, Loss functions, Mean squared error

### Community 34 - "contact_links"
Cohesion: 0.33
Nodes (5): blank_issues_enabled, contact_links, about, name, url

### Community 35 - "docs"
Cohesion: 0.33
Nodes (6): env, name, runs-on, steps, NO_MKDOCS_2_WARNING, docs

### Community 36 - "Installation"
Cohesion: 0.40
Nodes (4): Installation, Studio (TypeScript), With pip, With uv (recommended, reproducible)

### Community 37 - "PULL_REQUEST_TEMPLATE.md"
Cohesion: 0.40
Nodes (4): Checklist, Reproduction (for experiments or performance claims), Summary, Type of change

### Community 38 - "on"
Cohesion: 0.40
Nodes (5): on, pull_request, push, workflow_dispatch, branches

### Community 39 - "Code of Conduct"
Cohesion: 0.50
Nodes (3): Code of Conduct, Enforcement, Summary

### Community 40 - "lint"
Cohesion: 0.50
Nodes (4): lint, name, runs-on, steps

### Community 41 - "NeuroWeave research"
Cohesion: 0.50
Nodes (3): Current status (2026-12-22), NeuroWeave research, Research question

### Community 44 - "Pilot study: dense vs static sparse vs SET vs RigL on Digits"
Cohesion: 0.29
Nodes (6): Corrections after running, Fixed design, Known limitations, fixed in advance, Pilot study: dense vs static sparse vs SET vs RigL on Digits, Primary comparisons (6 tests, Holm–Bonferroni at family-wise α = 0.05), Secondary (descriptive only, no hypothesis tests)

### Community 45 - "test_topology.py"
Cohesion: 0.06
Nodes (48): NeuroWeave implementation, NeuroWeave implementation, Published method, SET: Sparse Evolutionary Training, Verification, Integer allocation, Layer-wise budget allocation, Pruning and regrowth criteria (+40 more)

### Community 54 - "SparseDense"
Cohesion: 0.07
Nodes (24): `Callback`, Core contracts, `Layer`, `Loss`, `Optimizer`, `Parameter`, `SparseDense`, Forward and backward with a mask (+16 more)

### Community 55 - "test_losses.py"
Cohesion: 0.11
Nodes (12): MSELoss, one_hot(), Standardizer, _check_loss_gradient(), test_ce_from_probs_matches_from_logits(), test_ce_gradient_check(), test_ce_labels_equal_one_hot(), test_mse_gradient_check() (+4 more)

### Community 56 - "Layer"
Cohesion: 0.05
Nodes (16): Added (Phase 2: sparse neural networks), _named_parameters(), Layer, count_active_parameters(), LayerDensity, _named_layers(), sparsity_report(), SparsityReport (+8 more)

### Community 57 - "Security Policy"
Cohesion: 0.40
Nodes (4): Reporting a vulnerability, Security Policy, Security-relevant design decisions, Supported versions

### Community 58 - "RigL: Rigged Lottery"
Cohesion: 0.50
Nodes (3): Published method, RigL: Rigged Lottery, Verification

### Community 59 - "CrossEntropyLoss"
Cohesion: 0.12
Nodes (28): RigL, SET, CrossEntropyLoss, _data(), _model(), _opt(), test_algorithm_validation(), test_rigl_drop_count_follows_cosine_schedule() (+20 more)

### Community 60 - "Reproducibility"
Cohesion: 0.50
Nodes (3): How it is achieved, Reporting rules, Reproducibility

### Community 69 - "Architecture"
Cohesion: 0.40
Nodes (4): Architecture, Numerical conventions, Repository layout, Why manual backpropagation rather than a tape-based autograd?

## Knowledge Gaps
- **1 isolated node(s):** `neuroweave`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 414 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FloatArray` connect `FloatArray` to `numpy`, `Sequential`, `Dense`, `neuroweave/__init__.py`, `Parameter`, `test_topology.py`, `SparseDense`, `test_losses.py`, `Layer`, `CrossEntropyLoss`?**
  _High betweenness centrality (0.109) - this node is a cross-community bridge._
- **Are the 40 inferred relationships involving `FloatArray` (e.g. with `log_softmax()` and `relu()`) actually correct?**
  _`FloatArray` has 40 INFERRED edges - model-reasoned connections that need verification._
- **What connects `neuroweave` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `FloatArray` be split into smaller, more focused modules?**
  _Cohesion score 0.051597051597051594 - nodes in this community are weakly interconnected._
- **Why does `SparseDense` connect `SparseDense` to `FloatArray`, `numpy`, `Sequential`, `Dense`, `neuroweave/__init__.py`, `Parameter`, `test_topology.py`, `NeuroWeave`, `Layer`, `CrossEntropyLoss`, `Roadmap`?**
  _High betweenness centrality (0.085) - this node is a cross-community bridge._
- **Are the 16 inferred relationships involving `SparseDense` (e.g. with `Added (Phase 2: sparse neural networks)` and `NeuroWeave implementation`) actually correct?**
  _`SparseDense` has 16 INFERRED edges - model-reasoned connections that need verification._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.07474600870827286 - nodes in this community are weakly interconnected._