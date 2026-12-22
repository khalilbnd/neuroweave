# Gradient checking

Every hand-written derivative in NeuroWeave is compared against a finite-difference
estimate.

## Central differences

For a scalar $f$ and coordinate $j$:

$$
\frac{\partial f}{\partial x_j} \approx \frac{f(x + h e_j) - f(x - h e_j)}{2h}.
$$

A Taylor expansion shows the **truncation error** is $\frac{h^2}{6} f'''(\xi)$, i.e.
$O(h^2)$. The forward difference $(f(x+h) - f(x))/h$ has error $O(h)$ and is not used.

Floating-point evaluation of $f$ adds a **round-off error** of roughly
$\epsilon_\text{mach}|f|/h$. The total error is smallest near
$h \approx (\epsilon_\text{mach})^{1/3}$, which is $\approx 6\times10^{-6}$ in float64.
NeuroWeave uses $h = 10^{-6}$, which keeps both errors around $10^{-10}$ relative to typical
gradient magnitudes.

In float32 ($\epsilon_\text{mach} \approx 1.2\times10^{-7}$) the best attainable accuracy is
only about $10^{-5}$, which is too coarse to catch subtle bugs. Gradient checks therefore
**require float64** and raise an error otherwise.

## Comparison metric and tolerance

For the analytical gradient $a$ and numerical estimate $n$ of one tensor:

$$
r = \frac{\lVert a - n\rVert_2}{\lVert a\rVert_2 + \lVert n\rVert_2} \quad (r = 0 \text{ if both are } 0).
$$

A check **passes** if $r \le 10^{-6}$, *or* if $\max_j |a_j - n_j| \le 10^{-10}$. The
absolute clause handles gradients that are zero or nearly zero, where $r$ is dominated by
round-off noise.

Observed in practice: a correct implementation gives $r \approx 10^{-10}$–$10^{-9}$, while a
gradient that is wrong by a factor of 2 gives $r \approx 0.33$. The test suite includes a
deliberately broken layer to confirm the checker rejects it
(`engine/tests/test_gradcheck.py`).

## Checking a layer in isolation

A layer maps $x \mapsto y$ with $y$ non-scalar. The checker uses the scalar objective

$$
f(x, \theta) = \sum_{ij} R_{ij}\, y_{ij}(x, \theta), \qquad R \sim \mathcal{N}(0, 1) \text{ fixed},
$$

whose upstream gradient $\partial f/\partial y$ is exactly $R$. Calling `backward(R)`
therefore yields $\partial f/\partial x$ and $\partial f/\partial\theta$, and a random $R$
weights every output. A constant such as $R = \mathbf{1}$ could hide errors that cancel.

## Non-differentiable points

Finite differences are meaningless across a kink. Tests keep ReLU inputs at least $0.05$
away from $0$, and $0.05 \gg h = 10^{-6}$. End-to-end ReLU checks use fixed seeds whose
pre-activations stay clear of $0$, and they would fail loudly if that ever changed.

## API

```python
from neuroweave.autograd import check_layer_gradients, check_model_gradients

check_layer_gradients(layer, x, rng=0)              # input + every parameter
check_model_gradients(model, loss, x, targets)      # end-to-end through the loss
```

Each returns a list of `GradCheckResult` objects with `relative_error`, `max_abs_error`
and `passed`.

## Implementation

* `neuroweave/autograd/gradcheck.py`
* Every layer, loss and composite model is checked in `engine/tests/`.
