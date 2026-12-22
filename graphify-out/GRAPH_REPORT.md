# Graph Report - neuroweave  (2026-12-22)

## Corpus Check
- 109 files · ~29,026 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 13, .typed 1, .lock 1)

## Summary
- 991 nodes · 2573 edges · 70 communities (56 shown, 14 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 275 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f74bc123`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- FloatArray
- numpy
- Sequential
- check_layer_gradients
- digits_mlp.py
- mkdocs.yml
- fit
- Initialization
- Layer
- SGD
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
- Backpropagation and the chain rule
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
- Optimizer
- test_topology.py
- experiments/README.md
- papers/README.md
- results/README.md
- check.sh
- studio/README.md
- neuroweave
- SparseDense
- CrossEntropyLoss
- test_callbacks.py
- TrainState
- test_activations.py
- test_algorithms.py
- test_training.py
- test_sequential.py
- Dense
- .predict
- neuroweave/__init__.py
- train_epoch
- Callback
- Added (Phase 2: sparse neural networks)
- ReLU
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
- `From logits (recommended)` --references--> `Softmax`  [INFERRED]
  docs/math/losses.md → engine/neuroweave/activations/layers.py
- `From probabilities` --references--> `Softmax`  [INFERRED]
  docs/math/losses.md → engine/neuroweave/activations/layers.py
- `Evci et al., 2020: Rigging the Lottery (RigL)` --references--> `RigL`  [INFERRED]
  research/literature/related-work.md → engine/neuroweave/algorithms/rigl.py
- `Mocanu et al., 2018: Sparse Evolutionary Training (SET)` --references--> `SET`  [INFERRED]
  research/literature/related-work.md → engine/neuroweave/algorithms/set_.py
- `Rules for engine code` --references--> `check_layer_gradients()`  [INFERRED]
  CONTRIBUTING.md → engine/neuroweave/autograd/gradcheck.py

## Import Cycles
- None detected.

## Communities (70 total, 14 thin omitted)

### Community 0 - "FloatArray"
Cohesion: 0.07
Nodes (11): targets_to_distribution(), Parameter, make_rng(), SeedLike, FloatArray, as_float_array(), check_finite(), Split (+3 more)

### Community 1 - "numpy"
Cohesion: 0.06
Nodes (47): _check_fans(), get_initializer(), glorot_normal(), glorot_uniform(), he_normal(), he_uniform(), Initializer, lecun_normal() (+39 more)

### Community 2 - "Sequential"
Cohesion: 0.23
Nodes (6): Sequential, test_callback_order_and_counters(), test_density_monitor_records_each_epoch(), test_nested_sequential_names(), test_round_trip_with_metadata(), test_regression_loss_decreases()

### Community 3 - "check_layer_gradients"
Cohesion: 0.12
Nodes (13): API, _check(), check_layer_gradients(), objective(), check_model_gradients(), compare_gradients(), GradCheckResult, numerical_gradient() (+5 more)

### Community 4 - "digits_mlp.py"
Cohesion: 0.06
Nodes (23): How it is achieved, Reporting rules, Reproducibility, What is guaranteed, load_state(), save_state(), _load_example(), test_digits_example_learns_and_is_reproducible() (+15 more)

### Community 5 - "mkdocs.yml"
Cohesion: 0.05
Nodes (37): RigL, SET, docs_dir, extra_javascript, Installation, Quick start, markdown_extensions, pymdownx.arithmatex (+29 more)

### Community 6 - "fit"
Cohesion: 0.24
Nodes (5): EpochRecord, EvalResult, evaluate(), fit(), History

### Community 7 - "Initialization"
Cohesion: 0.25
Nodes (6): Determinism, Implementation, Initialization, References, Why scale matters, rng()

### Community 8 - "Layer"
Cohesion: 0.12
Nodes (6): Softmax, _named_parameters(), check_grad_shape(), Layer, test_softmax_axis_zero(), test_end_to_end_gradients_softmax_layer_probability_ce()

### Community 9 - "SGD"
Cohesion: 0.18
Nodes (12): SGD, test_rigl_resets_momentum_of_changed_connections(), test_sgd_reset_state_clears_momentum_only_where_requested(), _param(), test_invalid_hyperparameters(), test_invalid_parameter_lists(), test_momentum_two_steps_by_hand(), test_plain_sgd_step() (+4 more)

### Community 10 - "Dynamic sparse training (fixed or adaptive topology during training)"
Cohesion: 0.10
Nodes (19): Bellec et al., 2018: Deep Rewiring (DEEP R), Dettmers & Zettlemoyer, 2019: Sparse Momentum (SNFS), Dynamic sparse training (fixed or adaptive topology during training), Evci et al., 2020: Rigging the Lottery (RigL), Foundations of pruning, Frankle & Carbin, 2019: The Lottery Ticket Hypothesis, Gale et al., 2019: The State of Sparsity in Deep Neural Networks, Han et al., 2015: Learning both Weights and Connections for Efficient Neural Networks (+11 more)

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

### Community 20 - "Backpropagation and the chain rule"
Cohesion: 0.25
Nodes (7): Backpropagation and the chain rule, Dense layer, Element-wise layers, Gradient semantics: overwrite, do not accumulate, Implementation, The chain rule for vector functions, The layer contract

### Community 21 - "run"
Cohesion: 0.25
Nodes (8): run, defaults, studio, defaults, working-directory, defaults, name, runs-on

### Community 22 - "NeuroWeave"
Cohesion: 0.25
Nodes (8): Contributing, Documentation, License, NeuroWeave, Principles, Quick start, Repository layout, Status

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
Cohesion: 0.14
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
Cohesion: 0.33
Nodes (6): Categorical cross-entropy, From logits (recommended), From probabilities, Implementation, Loss functions, Mean squared error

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

### Community 44 - "Optimizer"
Cohesion: 0.19
Nodes (3): DynamicSparseAlgorithm, RigL, Optimizer

### Community 45 - "test_topology.py"
Cohesion: 0.05
Nodes (58): NeuroWeave implementation, Published method, RigL: Rigged Lottery, Verification, NeuroWeave implementation, Published method, SET: Sparse Evolutionary Training, Verification (+50 more)

### Community 54 - "SparseDense"
Cohesion: 0.11
Nodes (16): `Callback`, Core contracts, `Layer`, `Loss`, `Optimizer`, `Parameter`, `SparseDense`, SparseDense (+8 more)

### Community 55 - "CrossEntropyLoss"
Cohesion: 0.16
Nodes (11): Loss, CrossEntropyLoss, _check_loss_gradient(), test_ce_extreme_logits_stay_finite(), test_ce_from_probs_matches_from_logits(), test_ce_gradient_check(), test_ce_hand_computed_value_and_gradient(), test_ce_labels_equal_one_hot() (+3 more)

### Community 56 - "test_callbacks.py"
Cohesion: 0.17
Nodes (7): count_active_parameters(), LayerDensity, _named_layers(), sparsity_report(), SparsityReport, DensityMonitor, test_sparsity_report_and_active_count()

### Community 57 - "TrainState"
Cohesion: 0.14
Nodes (4): TrainState, test_rigl_grows_highest_gradient_connections_at_zero(), Recorder, test_train_state_properties()

### Community 58 - "test_activations.py"
Cohesion: 0.22
Nodes (9): log_softmax(), relu(), sigmoid(), softmax(), away_from_zero(), test_activation_gradients(), test_backward_before_forward(), test_sigmoid_known_values_and_stability() (+1 more)

### Community 59 - "test_algorithms.py"
Cohesion: 0.36
Nodes (13): SET, _data(), _model(), _opt(), test_algorithm_validation(), test_rigl_drop_count_follows_cosine_schedule(), test_rigl_update_schedule_and_counts(), test_set_is_deterministic() (+5 more)

### Community 60 - "test_training.py"
Cohesion: 0.24
Nodes (12): iterate_minibatches(), one_hot(), _blobs(), test_divergence_is_reported(), test_fit_validation(), test_history_records_validation(), test_loss_decreases_on_xor(), test_minibatches_partition_indices() (+4 more)

### Community 61 - "test_sequential.py"
Cohesion: 0.25
Nodes (11): Tanh, test_grad_shape_mismatch(), test_tanh_matches_definition(), _mlp(), test_construction_validation(), test_load_state_dict_validation(), test_parameter_names_and_count(), test_predict_batched_equals_unbatched_and_restores_mode() (+3 more)

### Community 62 - "Dense"
Cohesion: 0.19
Nodes (6): Changed, Changelog, [Unreleased], Dense, test_float32_parameters(), test_forward_equals_dense_with_masked_weights()

### Community 63 - ".predict"
Cohesion: 0.20
Nodes (5): A multilayer perceptron, Cost, Implementation, Notation, Notation and forward propagation

### Community 64 - "neuroweave/__init__.py"
Cohesion: 0.24
Nodes (6): Added (Phases 0-1), Sigmoid, MSELoss, test_mse_validation(), test_mse_value_and_gradient_by_hand(), test_end_to_end_gradients_tanh_sigmoid_mse()

### Community 68 - "ReLU"
Cohesion: 0.38
Nodes (3): ReLU, test_relu_values_and_subgradient_at_zero(), test_end_to_end_gradients_relu_cross_entropy()

### Community 69 - "Architecture"
Cohesion: 0.40
Nodes (4): Architecture, Numerical conventions, Repository layout, Why manual backpropagation rather than a tape-based autograd?

## Knowledge Gaps
- **1 isolated node(s):** `neuroweave`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 400 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FloatArray` connect `FloatArray` to `numpy`, `Sequential`, `check_layer_gradients`, `digits_mlp.py`, `Layer`, `SGD`, `Backpropagation and the chain rule`, `test_topology.py`, `SparseDense`, `CrossEntropyLoss`, `test_activations.py`, `test_algorithms.py`, `test_training.py`, `test_sequential.py`, `Dense`, `.predict`, `neuroweave/__init__.py`, `train_epoch`, `ReLU`?**
  _High betweenness centrality (0.097) - this node is a cross-community bridge._
- **Are the 40 inferred relationships involving `FloatArray` (e.g. with `log_softmax()` and `relu()`) actually correct?**
  _`FloatArray` has 40 INFERRED edges - model-reasoned connections that need verification._
- **What connects `neuroweave` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `FloatArray` be split into smaller, more focused modules?**
  _Cohesion score 0.06564287865100873 - nodes in this community are weakly interconnected._
- **Why does `SparseDense` connect `SparseDense` to `FloatArray`, `neuroweave/__init__.py`, `numpy`, `Added (Phase 2: sparse neural networks)`, `Sequential`, `check_layer_gradients`, `SGD`, `Optimizer`, `test_topology.py`, `NeuroWeave`, `test_callbacks.py`, `TrainState`, `test_algorithms.py`, `Roadmap`, `Dense`?**
  _High betweenness centrality (0.086) - this node is a cross-community bridge._
- **Are the 16 inferred relationships involving `SparseDense` (e.g. with `Added (Phase 2: sparse neural networks)` and `NeuroWeave implementation`) actually correct?**
  _`SparseDense` has 16 INFERRED edges - model-reasoned connections that need verification._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.055379746835443035 - nodes in this community are weakly interconnected._