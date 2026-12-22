# Loss functions

Every loss averages over the batch. Its gradient therefore carries a factor of $1/N$, and
the effective step size does not change with batch size.

## Mean squared error

For $\hat Y, Y \in \mathbb{R}^{N \times K}$, averaged over all $NK$ elements:

$$
L = \frac{1}{NK} \sum_{n,k} (\hat y_{nk} - y_{nk})^2, \qquad
\frac{\partial L}{\partial \hat y_{nk}} = \frac{2}{NK}(\hat y_{nk} - y_{nk}).
$$

Note the convention: some libraries divide by $N$ only, or include a factor $\tfrac12$.
NeuroWeave matches `torch.nn.MSELoss(reduction="mean")`.

## Categorical cross-entropy

Targets $T \in \mathbb{R}^{N \times K}$ are rows of a probability distribution: one-hot, or
soft labels whose rows sum to 1. Integer labels are converted to one-hot rows.

### From logits (recommended)

With $P = \mathrm{softmax}(Z)$ row-wise:

$$
L = -\frac{1}{N} \sum_{n,k} t_{nk} \log p_{nk}.
$$

**Gradient.** Using $\log p_{nk} = z_{nk} - \log\sum_j e^{z_{nj}}$:

$$
\frac{\partial L}{\partial z_{nj}}
= -\frac{1}{N}\sum_k t_{nk}\left(\delta_{kj} - p_{nj}\right)
= \frac{1}{N}\left(p_{nj}\sum_k t_{nk} - t_{nj}\right)
= \frac{1}{N}\left(p_{nj} - t_{nj}\right),
$$

where the last step uses $\sum_k t_{nk} = 1$. NeuroWeave validates that condition, because
the simplified gradient is wrong without it.

The fused form is preferred over `Softmax` followed by cross-entropy on probabilities. It is
stable (log-softmax never takes $\log 0$), cheaper, and its gradient does not suffer from
the cancellation in $s \odot (g - \langle g, s\rangle)$ when $p$ is nearly one-hot.

### From probabilities

For use after an explicit `Softmax` layer (`CrossEntropyLoss(from_logits=False)`):

$$
L = -\frac{1}{N}\sum_{n,k} t_{nk}\log \tilde p_{nk}, \qquad
\frac{\partial L}{\partial p_{nk}} = -\frac{t_{nk}}{N\,\tilde p_{nk}}, \qquad
\tilde p = \max(p, \varepsilon),\ \varepsilon = 10^{-12}.
$$

Clipping avoids $\log 0$. The reported gradient is exact wherever $p_{nk} > \varepsilon$. At
clipped entries the true derivative of the clipped loss is $0$, and the reported value is a
large surrogate. This only matters for a model that is already confidently wrong.

## Implementation

* `neuroweave/losses/mse.py`, `neuroweave/losses/cross_entropy.py`
* Tests: `engine/tests/test_losses.py`, covering hand-computed values, logits vs
  probabilities equivalence, label vs one-hot equivalence, extreme-logit stability and
  gradient checks with hard and soft targets
