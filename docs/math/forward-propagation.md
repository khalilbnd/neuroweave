# Notation and forward propagation

## Notation

| Symbol | Meaning |
|---|---|
| $N$ | batch size |
| $X \in \mathbb{R}^{N \times n_0}$ | input batch, one sample per **row** |
| $W^{(\ell)} \in \mathbb{R}^{n_{\ell-1} \times n_\ell}$ | weights of layer $\ell$ |
| $b^{(\ell)} \in \mathbb{R}^{n_\ell}$ | bias of layer $\ell$ |
| $Z^{(\ell)}$ | pre-activation of layer $\ell$ |
| $A^{(\ell)}$ | activation (output) of layer $\ell$, with $A^{(0)} = X$ |
| $\phi$ | element-wise activation function |
| $L$ | scalar loss averaged over the batch |
| $\odot$ | element-wise (Hadamard) product |
| $\mathbf{1}$ | column vector of ones of length $N$ |

## A multilayer perceptron

An MLP with $D$ dense layers computes, for $\ell = 1, \dots, D$:

$$
Z^{(\ell)} = A^{(\ell-1)} W^{(\ell)} + \mathbf{1}\, {b^{(\ell)}}^{\top}, \qquad
A^{(\ell)} = \phi_\ell\!\left(Z^{(\ell)}\right)
$$

For classification the last layer normally has no activation. Its output
$Z^{(D)} \in \mathbb{R}^{N \times K}$ is the matrix of **logits**, and the softmax is
folded into the loss (see [loss functions](losses.md)).

In NeuroWeave the activation is a separate layer, so the MLP above is written

```python
Sequential([Dense(n0, n1, rng=...), ReLU(), Dense(n1, n2, rng=...)])
```

and `Sequential.forward` simply applies each layer in turn.

## Cost

A dense layer's forward pass costs $N\, n_{\ell-1}\, n_\ell$ multiply-accumulate operations
(MACs). Its backward pass costs about twice that: one product for $\partial L/\partial W$
and one for $\partial L/\partial X$. These are **theoretical operation counts**. Measured
wall-clock time also depends on BLAS, memory bandwidth and Python overhead, and experiments
will always report the two separately.

## Implementation

* `neuroweave/layers/dense.py`: `Dense.forward`
* `neuroweave/layers/sequential.py`: `Sequential.forward`
