# Backpropagation and the chain rule

## The chain rule for vector functions

Let $y = f(x)$ with $x \in \mathbb{R}^n$, $y \in \mathbb{R}^m$, and let $L$ be a scalar that
depends on $x$ only through $y$. The multivariate chain rule gives

$$
\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i}\,\frac{\partial y_i}{\partial x_j}
\quad\Longleftrightarrow\quad
\nabla_x L = J_f^{\top}\, \nabla_y L,
\qquad (J_f)_{ij} = \frac{\partial y_i}{\partial x_j}.
$$

The product $J_f^\top g$ is a **vector-Jacobian product** (VJP). For a composition
$f = f_D \circ \dots \circ f_1$ the chain rule is applied repeatedly:

$$
\nabla_x L = J_{f_1}^\top J_{f_2}^\top \cdots J_{f_D}^\top \nabla_y L .
$$

Evaluating this product **right to left** means each step is a VJP with a vector, and the
Jacobian matrix is never formed. That is reverse-mode differentiation, i.e.
backpropagation. Its cost is a small constant multiple of the forward pass.

## The layer contract

Every NeuroWeave layer implements exactly one VJP:

```text
backward(g = ∂L/∂y)  →  returns  J_fᵀ g = ∂L/∂x,   and writes ∂L/∂θ into θ.grad
```

`Sequential.backward` calls the layers' `backward` methods in reverse order. Correctness
of the whole network therefore reduces to the correctness of each layer's VJP. Each VJP is
verified separately by [gradient checking](gradient-checking.md), and so is the composition.

## Dense layer

Forward: $Y = XW + \mathbf{1} b^\top$, i.e. $y_{nj} = \sum_i x_{ni} w_{ij} + b_j$.
Write $G = \partial L / \partial Y$.

**Weights.** $\partial y_{nj} / \partial w_{ik} = x_{ni}\,\delta_{jk}$, so

$$
\frac{\partial L}{\partial w_{ik}} = \sum_{n,j} g_{nj}\, x_{ni}\, \delta_{jk} = \sum_n x_{ni}\, g_{nk}
\quad\Longrightarrow\quad \frac{\partial L}{\partial W} = X^\top G .
$$

**Bias.** $\partial y_{nj}/\partial b_k = \delta_{jk}$, so
$\partial L / \partial b = \sum_n g_{n,:} = G^\top \mathbf{1}$.

**Input.** $\partial y_{nj} / \partial x_{mi} = w_{ij}\,\delta_{nm}$, so

$$
\frac{\partial L}{\partial x_{mi}} = \sum_j g_{mj}\, w_{ij}
\quad\Longrightarrow\quad \frac{\partial L}{\partial X} = G W^\top .
$$

The sum over the batch inside $X^\top G$ is correct because $L$ already averages over the
batch (every loss carries the $1/N$ factor), so $X^\top G$ is the gradient of the mean loss.

## Element-wise layers

For $y = \phi(x)$ applied element-wise, the Jacobian is diagonal, and the VJP is
$\partial L / \partial x = g \odot \phi'(x)$. See [activation functions](activations.md).

## Gradient semantics: overwrite, do not accumulate

`backward` *assigns* `θ.grad`; it does not add to it. Each call therefore leaves exactly
the gradient of the current mini-batch, and no `zero_grad` call is required between steps.
The price is that a parameter must not be used twice in one forward pass, which is why
`Sequential` rejects duplicate layer instances.

## Implementation

* `neuroweave/layers/base.py`: the contract
* `neuroweave/layers/dense.py`: dense VJP
* `neuroweave/layers/sequential.py`: reverse-order composition
* Tests: `engine/tests/test_dense.py` (hand-computed values) and
  `engine/tests/test_sequential.py` (end-to-end gradient checks)
