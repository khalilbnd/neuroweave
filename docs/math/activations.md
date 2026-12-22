# Activation functions

All activations except softmax act element-wise. Their backward pass is
$\partial L/\partial x = g \odot \phi'(x)$, where $g = \partial L / \partial y$.

## ReLU

$$
\mathrm{ReLU}(x) = \max(x, 0), \qquad
\mathrm{ReLU}'(x) = \begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}
$$

ReLU is not differentiable at $0$. NeuroWeave uses the subgradient $0$ there (as do
PyTorch and JAX). Gradient checks place inputs away from $0$, because a finite difference
that straddles the kink measures neither one-sided derivative.

## Sigmoid

$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\,(1 - \sigma(x))
$$

**Stability.** For very negative $x$, $e^{-x}$ overflows. NeuroWeave evaluates the
algebraically equivalent $e^{x} / (1 + e^{x})$ when $x < 0$, so every exponent is $\le 0$.
The backward pass reuses the cached output $y = \sigma(x)$.

## Tanh

$$
\tanh(x) = \frac{e^{x} - e^{-x}}{e^{x} + e^{-x}}, \qquad \tanh'(x) = 1 - \tanh^2(x)
$$

NumPy's `np.tanh` is already stable. The backward pass reuses the cached output.

## Softmax

For a row $z \in \mathbb{R}^K$:

$$
s_k = \mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}}
$$

**Stability.** $\mathrm{softmax}(z) = \mathrm{softmax}(z - c)$ for any constant $c$.
NeuroWeave uses $c = \max_j z_j$, so the largest exponent is $e^0 = 1$ and nothing overflows.

**Jacobian.** $\dfrac{\partial s_k}{\partial z_j} = s_k(\delta_{kj} - s_j)$, i.e.
$J = \mathrm{diag}(s) - s s^\top$. The VJP never forms $J$:

$$
\left(J^\top g\right)_j = \sum_k g_k\, s_k(\delta_{kj} - s_j) = s_j\left(g_j - \sum_k g_k s_k\right)
\quad\Longrightarrow\quad
\frac{\partial L}{\partial z} = s \odot \big(g - \langle g, s \rangle\big)
$$

This costs $O(K)$ per row rather than the $O(K^2)$ of forming $J$.

**Log-softmax** (used by the cross-entropy loss) is computed as
$\log s_k = (z_k - m) - \log\sum_j e^{z_j - m}$ with $m = \max_j z_j$. It is finite for any
finite logits, whereas $\log(\mathrm{softmax}(z))$ can produce $\log 0 = -\infty$.

## Implementation

* `neuroweave/activations/functional.py`: the single implementation of each formula
* `neuroweave/activations/layers.py`: layers and their VJPs
* Tests: `engine/tests/test_activations.py`
