# Initialization

## Why scale matters

For $y_j = \sum_{i=1}^{n_\text{in}} x_i w_{ij}$ with independent, zero-mean $x_i$ and $w_{ij}$:

$$
\mathrm{Var}(y_j) = n_\text{in}\,\mathrm{Var}(w)\,\mathbb{E}[x^2].
$$

If $n_\text{in}\mathrm{Var}(w) \ne 1$ (corrected for the activation), signal variance grows
or shrinks geometrically with depth. The same argument applied to the backward pass
involves $n_\text{out}$.

| Scheme | $\mathrm{Var}(w)$ | Motivation |
|---|---|---|
| LeCun (LeCun et al., 1998) | $1/n_\text{in}$ | preserve forward variance for linear/tanh-like units |
| Glorot/Xavier (Glorot & Bengio, 2010) | $2/(n_\text{in}+n_\text{out})$ | compromise between forward and backward variance |
| He/Kaiming (He et al., 2015) | $2/n_\text{in}$ | ReLU zeroes half of its inputs, halving $\mathbb{E}[x^2]$ |

Uniform variants draw from $U(-a, a)$, which has variance $a^2/3$, so for example
Glorot-uniform uses $a = \sqrt{6/(n_\text{in}+n_\text{out})}$.

NeuroWeave's normal initializers are **untruncated**. Biases start at zero. The default for
`Dense` is `he_normal`, matching the ReLU networks used in the experiments.

## Determinism

Every `Dense` layer requires an explicit `rng` (seed or `Generator`), and NumPy's global
random state is never used. The Digits example derives an independent stream per layer with
`numpy.random.SeedSequence(seed).spawn(...)`, so changing the shuffle seed never changes the
initial weights and vice versa.

## Implementation

* `neuroweave/layers/initializers.py`
* Tests: `engine/tests/test_initializers.py` checks determinism, shapes, bounds and
  empirical variance against the formula (120,000 samples, 2% tolerance)

## References

* Y. LeCun, L. Bottou, G. Orr, K.-R. Müller. *Efficient BackProp.* Neural Networks:
  Tricks of the Trade, 1998.
* X. Glorot, Y. Bengio. *Understanding the difficulty of training deep feedforward neural
  networks.* AISTATS 2010.
* K. He, X. Zhang, S. Ren, J. Sun. *Delving Deep into Rectifiers.* ICCV 2015.
  [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
