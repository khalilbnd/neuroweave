# Graph Report - neuroweave  (2026-12-22)

## Corpus Check
- 90 files · ~19,526 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 13, .typed 1, .lock 1)

## Summary
- 766 nodes · 1748 edges · 54 communities (41 shown, 13 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 163 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- FloatArray
- numpy
- Sequential
- test_sequential.py
- digits_mlp.py
- mkdocs.yml
- neuroweave/__init__.py
- initializers.py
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
- experiments/README.md
- papers/README.md
- results/README.md
- check.sh
- studio/README.md
- neuroweave

## God Nodes (most connected - your core abstractions)
1. `FloatArray` - 82 edges
2. `Sequential` - 41 edges
3. `Dense` - 38 edges
4. `Parameter` - 36 edges
5. `Layer` - 34 edges
6. `as_float_array()` - 31 edges
7. `check_layer_gradients()` - 27 edges
8. `CrossEntropyLoss` - 27 edges
9. `fit()` - 26 edges
10. `SGD` - 23 edges

## Surprising Connections (you probably didn't know these)
- `From logits (recommended)` --references--> `Softmax`  [INFERRED]
  docs/math/losses.md → engine/neuroweave/activations/layers.py
- `From probabilities` --references--> `Softmax`  [INFERRED]
  docs/math/losses.md → engine/neuroweave/activations/layers.py
- `Rules for engine code` --references--> `check_layer_gradients()`  [INFERRED]
  CONTRIBUTING.md → engine/neuroweave/autograd/gradcheck.py
- `Numerical conventions` --references--> `Dense`  [INFERRED]
  docs/architecture.md → engine/neuroweave/layers/dense.py
- `Train a classifier` --references--> `Dense`  [INFERRED]
  docs/quickstart.md → engine/neuroweave/layers/dense.py

## Import Cycles
- None detected.

## Communities (54 total, 13 thin omitted)

### Community 0 - "FloatArray"
Cohesion: 0.06
Nodes (23): log_softmax(), relu(), sigmoid(), softmax(), ReLU, Sigmoid, Softmax, check_grad_shape() (+15 more)

### Community 1 - "numpy"
Cohesion: 0.07
Nodes (43): numerical_gradient(), CrossEntropyLoss, targets_to_distribution(), accuracy(), confusion_matrix(), _labels(), predicted_labels(), IntArray (+35 more)

### Community 2 - "Sequential"
Cohesion: 0.07
Nodes (31): Added, Changelog, [Unreleased], A multilayer perceptron, Cost, Implementation, Notation, Notation and forward propagation (+23 more)

### Community 3 - "test_sequential.py"
Cohesion: 0.08
Nodes (30): API, _check(), check_layer_gradients(), objective(), check_model_gradients(), compare_gradients(), GradCheckResult, _named_parameters() (+22 more)

### Community 4 - "digits_mlp.py"
Cohesion: 0.06
Nodes (18): How it is achieved, Reporting rules, Reproducibility, What is guaranteed, Standardizer, _load_example(), test_digits_example_learns_and_is_reproducible(), test_standardizer() (+10 more)

### Community 5 - "mkdocs.yml"
Cohesion: 0.06
Nodes (33): docs_dir, extra_javascript, Installation, Quick start, markdown_extensions, pymdownx.arithmatex, toc, Activation functions (+25 more)

### Community 6 - "neuroweave/__init__.py"
Cohesion: 0.11
Nodes (8): Loss, EpochRecord, EvalResult, evaluate(), fit(), History, _is_label_vector(), train_epoch()

### Community 7 - "initializers.py"
Cohesion: 0.12
Nodes (20): Determinism, Implementation, Initialization, References, Why scale matters, _check_fans(), get_initializer(), glorot_normal() (+12 more)

### Community 8 - "Layer"
Cohesion: 0.08
Nodes (10): Architecture, Core contracts, `Layer`, `Loss`, Numerical conventions, `Optimizer`, `Parameter`, Repository layout (+2 more)

### Community 9 - "SGD"
Cohesion: 0.15
Nodes (11): Optimizer, SGD, _param(), test_invalid_hyperparameters(), test_invalid_parameter_lists(), test_momentum_two_steps_by_hand(), test_plain_sgd_step(), test_sgd_minimizes_quadratic() (+3 more)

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
Cohesion: 0.17
Nodes (9): Design principles, NeuroWeave, What is implemented, Central differences, Checking a layer in isolation, Comparison metric and tolerance, Gradient checking, Implementation (+1 more)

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
Cohesion: 0.29
Nodes (7): Phase 0: repository foundation (Done), Phase 1: dense engine (Done), Phase 2: sparse neural networks (Planned), Phase 3: ALCB research algorithm (Planned), Phase 4: experimental research (Planned), Phase 5: Research Studio (Planned), Roadmap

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

## Knowledge Gaps
- **1 isolated node(s):** `neuroweave`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 340 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **13 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FloatArray` connect `FloatArray` to `numpy`, `Sequential`, `test_sequential.py`, `digits_mlp.py`, `neuroweave/__init__.py`, `initializers.py`, `Layer`, `SGD`, `Backpropagation and the chain rule`?**
  _High betweenness centrality (0.084) - this node is a cross-community bridge._
- **Are the 34 inferred relationships involving `FloatArray` (e.g. with `log_softmax()` and `relu()`) actually correct?**
  _`FloatArray` has 34 INFERRED edges - model-reasoned connections that need verification._
- **What connects `neuroweave` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `FloatArray` be split into smaller, more focused modules?**
  _Cohesion score 0.05890257558790594 - nodes in this community are weakly interconnected._
- **Why does `Dense` connect `Sequential` to `FloatArray`, `test_sequential.py`, `initializers.py`, `Layer`, `Quick start`, `Roadmap`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `Sequential` (e.g. with `Added` and ``Layer``) actually correct?**
  _`Sequential` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.06506849315068493 - nodes in this community are weakly interconnected._