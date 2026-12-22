"""Train a two-layer MLP on the scikit-learn Digits dataset with the NeuroWeave engine.

scikit-learn is used **only** to load the dataset (1,797 8x8 grayscale digits, 10 classes).
All model computation (forward, backward, optimization) is NeuroWeave/NumPy.

Protocol (fully determined by the seed):
  1. Stratified split: 70% train, 15% validation, 15% test.
  2. Standardize features with statistics from the training split only.
  3. Model: Dense(64 -> H) -> ReLU -> Dense(H -> 10), logits + softmax cross-entropy.
  4. SGD with momentum, mini-batches reshuffled every epoch.
  5. The test split is evaluated once, after training. Validation is used for monitoring.

Usage:
    cd engine
    uv run python ../examples/digits_mlp.py --seed 0 --output ../outputs/digits_seed0.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

import neuroweave as nw
from neuroweave.metrics import predicted_labels
from neuroweave.training import Standardizer, train_val_test_split


@dataclass(frozen=True)
class DigitsConfig:
    seed: int = 0
    hidden: int = 64
    epochs: int = 30
    batch_size: int = 32
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 1e-4
    val_fraction: float = 0.15
    test_fraction: float = 0.15


def load_digits() -> tuple[np.ndarray, np.ndarray]:
    try:
        from sklearn.datasets import load_digits as sk_load_digits  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "scikit-learn is required to load the Digits dataset: "
            "pip install 'neuroweave[datasets]' (or `uv sync` in engine/)"
        ) from exc
    data = sk_load_digits()
    return data.data.astype(np.float64), data.target.astype(np.int64)


def build_model(config: DigitsConfig, n_features: int, n_classes: int) -> nw.Sequential:
    # Separate, seed-derived streams for each layer keep initialization independent of
    # the data-shuffling stream.
    seeds = np.random.SeedSequence(config.seed).spawn(2)
    return nw.Sequential(
        [
            nw.Dense(n_features, config.hidden, rng=np.random.default_rng(seeds[0])),
            nw.ReLU(),
            nw.Dense(config.hidden, n_classes, rng=np.random.default_rng(seeds[1])),
        ]
    )


def run(config: DigitsConfig, verbose: bool = True) -> dict[str, Any]:
    x, y = load_digits()
    n_classes = int(y.max()) + 1
    split_rng, shuffle_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence([config.seed, 1]).spawn(2)
    )
    split = train_val_test_split(
        x,
        y,
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        rng=split_rng,
    )
    scaler = Standardizer().fit(split.x_train)
    x_train, x_val, x_test = (
        scaler.transform(a) for a in (split.x_train, split.x_val, split.x_test)
    )

    model = build_model(config, x.shape[1], n_classes)
    loss_fn = nw.CrossEntropyLoss()
    optimizer = nw.SGD(
        model.parameters(), lr=config.lr, momentum=config.momentum, weight_decay=config.weight_decay
    )

    start = time.perf_counter()
    history = nw.fit(
        model,
        loss_fn,
        optimizer,
        x_train,
        split.y_train,
        epochs=config.epochs,
        batch_size=config.batch_size,
        rng=shuffle_rng,
        validation_data=(x_val, split.y_val),
    )
    train_seconds = time.perf_counter() - start

    if verbose:
        for r in history.records:
            print(
                f"epoch {r.epoch:3d}  train_loss {r.train_loss:.4f}  "
                f"val_loss {r.val_loss:.4f}  val_acc {r.val_accuracy:.4f}"
            )

    test = nw.evaluate(model, loss_fn, x_test, split.y_test)
    cm = nw.confusion_matrix(split.y_test, predicted_labels(model.predict(x_test)), n_classes)
    result: dict[str, Any] = {
        "experiment": "digits_mlp",
        "config": asdict(config),
        "dataset": {
            "name": "sklearn.datasets.load_digits",
            "n_train": len(x_train),
            "n_val": len(x_val),
            "n_test": len(x_test),
            "n_features": int(x.shape[1]),
            "n_classes": n_classes,
        },
        "model": {"architecture": repr(model), "num_parameters": model.num_parameters()},
        "history": history.to_dict()["records"],
        "test": {"loss": test.loss, "accuracy": test.accuracy},
        "confusion_matrix": cm.tolist(),
        "train_seconds_measured": train_seconds,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "neuroweave": nw.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
    }
    if verbose:
        print(f"test_loss {test.loss:.4f}  test_acc {test.accuracy:.4f}  ({train_seconds:.2f}s)")
    return result


def parse_args(argv: list[str] | None = None) -> tuple[DigitsConfig, Path | None]:
    defaults = DigitsConfig()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for field_name, value in asdict(defaults).items():
        parser.add_argument(f"--{field_name.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument("--output", type=Path, default=None, help="write results as JSON here")
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    return DigitsConfig(**args), output


def main(argv: list[str] | None = None) -> None:
    config, output = parse_args(argv)
    result = run(config)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
