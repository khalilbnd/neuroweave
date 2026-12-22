# Related work: sparse and dynamic sparse training

**Status: first pass, 2026-12-22.** Entries were compiled from the maintainers' knowledge
of the field. Each entry has a *Verified* field. Before any entry is cited in a write-up,
its bibliographic details and summary must be checked against the paper itself, and the
field set to the date of verification. Summaries describe each paper's own claims, not
results reproduced here.

## Why this matters for ALCB

ALCB proposes *reallocating a global connection budget across layers during training*.
At least two published methods already do this (DSR and SNFS, below), and several others
choose non-uniform layer-wise sparsity statically (ERK) or learn it (STR). Any ALCB claim
must therefore be positioned against them. The candidate gap, which is **unverified**, is
the specific combination of (a) an explicit, smoothed utility signal, (b) softmax
allocation with temperature, (c) hard min/max density constraints with exact
integer-budget preservation, and (d) systematic ablation of the utility signal. It is
quite possible that this combination yields no measurable benefit over SNFS or RigL+ERK.
That would be a legitimate negative result.

## Foundations of pruning

### Han et al., 2015: Learning both Weights and Connections for Efficient Neural Networks
* S. Han, J. Pool, J. Tran, W. J. Dally. NeurIPS 2015. [arXiv:1506.02626](https://arxiv.org/abs/1506.02626)
* Train dense, prune small-magnitude weights, retrain. This is the basic magnitude-pruning
  pipeline that later dense-to-sparse methods build on.
* Relevance: magnitude as a connection-importance signal. Pruning *after* dense training is
  the baseline that sparse-from-scratch methods aim to avoid.
* Verified: no

### Zhu & Gupta, 2017: To prune, or not to prune
* M. Zhu, S. Gupta. arXiv 2017 (ICLR 2018 workshop). [arXiv:1710.01878](https://arxiv.org/abs/1710.01878)
* Gradual magnitude pruning with a cubic sparsity schedule. Reports that large-sparse
  models beat small-dense models of equal parameter count.
* Relevance: a strong dense-to-sparse baseline and a source for scheduling.
* Verified: no

### Frankle & Carbin, 2019: The Lottery Ticket Hypothesis
* J. Frankle, M. Carbin. ICLR 2019. [arXiv:1803.03635](https://arxiv.org/abs/1803.03635)
* Dense networks contain sparse subnetworks that, trained from the original
  initialization, match the dense accuracy.
* Relevance: motivates the question of whether good sparse topologies can be *found during*
  training rather than after.
* Verified: no

### Lee et al., 2019: SNIP
* N. Lee, T. Ajanthan, P. H. S. Torr. *SNIP: Single-shot Network Pruning based on
  Connection Sensitivity.* ICLR 2019. [arXiv:1810.02340](https://arxiv.org/abs/1810.02340)
* Prunes at initialization using the sensitivity $|g \odot w|$.
* Relevance: a gradient-based importance signal at initialization, and a static-sparse
  baseline candidate.
* Verified: no

## Dynamic sparse training (fixed or adaptive topology during training)

### Bellec et al., 2018: Deep Rewiring (DEEP R)
* G. Bellec, D. Kappel, W. Maass, R. Legenstein. *Deep Rewiring: Training very sparse deep
  networks.* ICLR 2018. [arXiv:1711.05136](https://arxiv.org/abs/1711.05136)
* Stochastic rewiring under a fixed connection budget. Connections whose parameter changes
  sign are removed, and random connections are added.
* Verified: no

### Mocanu et al., 2018: Sparse Evolutionary Training (SET)
* D. C. Mocanu, E. Mocanu, P. Stone, P. H. Nguyen, M. Gibescu, A. Liotta. *Scalable
  training of artificial neural networks with adaptive sparse connectivity inspired by
  network science.* Nature Communications 9, 2383 (2018).
  [arXiv:1707.04780](https://arxiv.org/abs/1707.04780)
* Erdős–Rényi sparse initialization. After each epoch, remove a fraction $\zeta$ of the
  smallest-magnitude weights in each layer, and regrow the same number at random positions.
  Per-layer counts are fixed.
* Relevance: **implemented in Phase 2** (`neuroweave.algorithms.SET`). Layer densities
  are static. Details checked: ε = 20 for MLPs, ζ = 0.3, removal per sign class, no
  regrowth after the last epoch (the final network is smaller). The paper does not state
  how new weights are initialized.
* Verified: 2026-12-22, against arXiv v2 (the accepted preprint). Volume 9 / article 2383
  are not yet confirmed against the Nature page (login wall).

### Mostafa & Wang, 2019: Dynamic Sparse Reparameterization (DSR)
* H. Mostafa, X. Wang. *Parameter Efficient Training of Deep Convolutional Neural Networks
  by Dynamic Sparse Reparameterization.* ICML 2019. [arXiv:1902.05967](https://arxiv.org/abs/1902.05967)
* Magnitude pruning with an adaptive global threshold, and **reallocation of free
  parameters across layers** in proportion to the number of surviving weights per layer.
* Relevance: **directly overlaps with ALCB's core idea** (cross-layer budget reallocation).
  It is a required comparison point or at least a required discussion.
* Verified: no

### Dettmers & Zettlemoyer, 2019: Sparse Momentum (SNFS)
* T. Dettmers, L. Zettlemoyer. *Sparse Networks from Scratch: Faster Training without
  Losing Performance.* arXiv 2019. [arXiv:1907.04840](https://arxiv.org/abs/1907.04840)
* Uses the exponentially smoothed gradient (momentum) to **redistribute parameters across
  layers** in proportion to each layer's mean momentum magnitude, and to choose where to
  regrow within a layer.
* Relevance: **the closest known prior work to ALCB.** It already combines a smoothed,
  gradient-based layer utility with cross-layer redistribution. ALCB must be compared
  against it directly.
* Verified: no

### Evci et al., 2020: Rigging the Lottery (RigL)
* U. Evci, T. Gale, J. Menick, P. S. Castro, E. Elsen. *Rigging the Lottery: Making All
  Tickets Winners.* ICML 2020. [arXiv:1911.11134](https://arxiv.org/abs/1911.11134)
* Periodically drops the smallest-magnitude weights and regrows the connections with the
  largest *dense* gradient magnitude. The update fraction follows cosine decay, and the
  update interval is $\Delta T$. It introduces the Erdős–Rényi-Kernel (ERK) **static,
  non-uniform layer-wise allocation**. Per-layer counts stay fixed during training.
* Proceedings of the 37th ICML, pp. 471–481.
* Relevance: **implemented in Phase 2** (`neuroweave.algorithms.RigL`). RigL+ERK is the main
  static-allocation control for ALCB. Details checked: k = f_decay(t)·(active count);
  grow candidates include just-dropped connections; grown weights start at 0; α = 0.3,
  ΔT = 100, T_end ≈ 3/4 of training. Not stated: momentum handling, rounding of k, ERK
  normalisation constant.
* Verified: 2026-12-22, against arXiv v3 HTML (Section 3, Algorithm 1). Appendix details
  not checked.

### Kusupati et al., 2020: Soft Threshold Reparameterization (STR)
* A. Kusupati, V. Ramanujan, R. Somani, M. Wortsman, P. Jain, S. Kakade, A. Farhadi.
  *Soft Threshold Weight Reparameterization for Learnable Sparsity.* ICML 2020.
  [arXiv:2002.03231](https://arxiv.org/abs/2002.03231)
* Learns per-layer thresholds, and therefore **non-uniform layer-wise sparsity**, by
  gradient descent.
* Relevance: an alternative way to arrive at a layer-wise budget. The total budget is not
  directly controlled.
* Verified: no

### Liu et al., 2021: In-Time Over-Parameterization (ITOP)
* S. Liu, L. Yin, D. C. Mocanu, M. Pechenizkiy. *Do We Actually Need Dense
  Over-parameterization? In-Time Over-parameterization in Sparse Training.* ICML 2021.
  [arXiv:2102.02887](https://arxiv.org/abs/2102.02887)
* Argues that DST performance correlates with how many distinct parameters are explored
  over training (the "in-time over-parameterization rate").
* Relevance: suggests tracking **parameter exploration** as a metric in Phase 4, and a
  possible confound when comparing reallocation schemes.
* Verified: no

## Surveys and evaluation methodology

### Gale et al., 2019: The State of Sparsity in Deep Neural Networks
* T. Gale, E. Elsen, S. Hooker. arXiv 2019. [arXiv:1902.09574](https://arxiv.org/abs/1902.09574)
* Large-scale comparison. Reports that well-tuned magnitude pruning is a strong baseline
  and that some sophisticated methods do not outperform it consistently.
* Relevance: a methodological warning. Baselines must be tuned with the same budget as the
  proposed method.
* Verified: no

### Hoefler et al., 2021: Sparsity in Deep Learning
* T. Hoefler, D. Alistarh, T. Ben-Nun, N. Dryden, A. Peste. *Sparsity in Deep Learning:
  Pruning and growth for efficient inference and training in neural networks.* JMLR 22
  (2021). [arXiv:2102.00554](https://arxiv.org/abs/2102.00554)
* Comprehensive survey of pruning and growth criteria, schedules and layer-wise allocation.
* Relevance: the reference for terminology, and a search starting point for further related
  work.
* Verified: no

## To do

- [ ] Verify every entry above against the paper (authors, venue, year, method summary).
- [ ] Systematic search for layer-wise budget or reallocation methods published since 2021
      (search terms: "layer-wise sparsity allocation", "parameter redistribution",
      "dynamic sparse training budget"). Do this before writing any ALCB claim.
- [ ] Record for each method whether its official code is available, for baseline fidelity.
