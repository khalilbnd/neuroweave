# Optimization

## Stochastic gradient descent

Training minimizes the empirical risk $\mathcal{L}(\theta) = \frac{1}{M}\sum_{m=1}^{M} \ell(f_\theta(x_m), t_m)$.
Each step uses a random mini-batch $B$. Its gradient

$$
g_t = \nabla_\theta \frac{1}{|B|}\sum_{m \in B} \ell(f_\theta(x_m), t_m)
$$

is an unbiased estimate of $\nabla \mathcal{L}(\theta_t)$ when $B$ is sampled uniformly.
Plain SGD updates $\theta_{t+1} = \theta_t - \eta\, g_t$.

NeuroWeave samples mini-batches **without replacement within an epoch**: each epoch uses a
fresh random permutation of the training set, drawn from the seeded generator passed to
`fit`.

## Momentum

$$
v_t = \mu\, v_{t-1} + \tilde g_t, \qquad \theta_{t+1} = \theta_t - \eta\, v_t, \qquad v_0 = 0.
$$

This is the "heavy-ball" form used by PyTorch. The textbook form
$u_t = \mu u_{t-1} - \eta \tilde g_t,\ \theta_{t+1} = \theta_t + u_t$ produces the same
iterates when $\eta$ is constant (substitute $u_t = -\eta v_t$). The two differ once $\eta$
changes during training, which matters for future learning-rate schedules.

## L2 weight decay

$\tilde g_t = g_t + \lambda\theta_t$, the gradient of the penalised objective
$\mathcal{L}(\theta) + \frac{\lambda}{2}\lVert\theta\rVert^2$. For SGD this is equivalent to
decoupled weight decay. (For adaptive optimizers such as Adam it is not; see Loshchilov &
Hutter, 2019.) Decay applies to every parameter given to the optimizer, biases included.

## Verification

`engine/tests/test_optimizers.py` checks single steps against hand computation (plain,
momentum over two steps, weight decay). It also checks convergence to the minimiser of a
quadratic, and that updates are in place.

## References

* B. T. Polyak. *Some methods of speeding up the convergence of iteration methods.* USSR
  Computational Mathematics and Mathematical Physics, 1964.
* I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
  [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
