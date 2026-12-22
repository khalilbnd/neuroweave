# Quick start

## Train a classifier

```python
import numpy as np
import neuroweave as nw

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 2))
y = (x[:, 0] * x[:, 1] > 0).astype(np.int64)     # XOR-like quadrants

model = nw.Sequential([
    nw.Dense(2, 16, rng=1),
    nw.Tanh(),
    nw.Dense(16, 2, rng=2),                      # raw logits
])
loss = nw.CrossEntropyLoss()                     # fused log-softmax + NLL
opt = nw.SGD(model.parameters(), lr=0.1, momentum=0.9)

history = nw.fit(model, loss, opt, x, y, epochs=50, batch_size=32, rng=3)
print(history.train_loss[0], history.train_loss[-1])
print(nw.evaluate(model, loss, x, y))
```

Everything random takes an explicit seed: weight initialization (`rng=` on each `Dense`)
and mini-batch shuffling (`rng=` on `fit`). Running the script twice gives identical
output.

## One step by hand

`fit` is a thin loop over the following four calls:

```python
logits = model.forward(x_batch)               # cache activations
value = loss.forward(logits, y_batch)         # scalar loss
model.backward(loss.backward())               # writes every Parameter.grad
opt.step()                                    # in-place update
```

## Verify gradients

```python
for result in nw.check_model_gradients(model, loss, x[:8], y[:8]):
    print(result)          # e.g. "[ok] 0.weight: rel=3.1e-10 ..."
```

## Save and load

```python
nw.save_state("model.npz", model.state_dict(), {"seed": 0})
state, meta = nw.load_state("model.npz")
model.load_state_dict(state)
```

## The Digits example

```bash
cd engine
uv run python ../examples/digits_mlp.py --seed 0 --output ../outputs/digits_seed0.json
```

This trains a 64-64-10 MLP on scikit-learn's Digits dataset. It writes the configuration,
the per-epoch history, the test metrics, the confusion matrix and the environment to a
JSON file.
