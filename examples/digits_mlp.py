"""Train a two-layer MLP on the scikit-learn Digits dataset with the NeuroWeave engine.

Supports a dense model and three sparse variants with the same weight initialization:
``static`` (fixed random mask), ``set`` (Mocanu et al., 2018) and ``rigl`` (Evci et al.,
2020). Every sparse layer has the same density (uniform allocation).

scikit-learn is used **only** to load the dataset (1,797 8x8 grayscale digits, 10 classes).
All model computation (forward, backward, optimization) is NeuroWeave/NumPy.

Protocol (fully determined by the seed):
  1. Stratified split: 70% train, 15% validation, 15% test.
  2. Standardize features with statistics from the training split only.
  3. Model: Dense(64 -> H) -> ReLU -> Dense(H -> 10), logits + softmax cross-entropy.
     Sparse variants use SparseDense layers. Their masks are drawn after the weights from
     the same per-layer stream, so they start from the dense model's weights, masked.
  4. SGD with momentum, mini-batches reshuffled every epoch.
  5. The test split is evaluated once, after training. Validation is used for monitoring.

Usage:
    cd engine
    uv run python ../examples/digits_mlp.py --seed 0 --output ../outputs/digits_seed0.json
    uv run python ../examples/digits_mlp.py --algorithm rigl --density 0.2 --seed 0

This is a usage example and smoke test, not a benchmark. Controlled multi-seed comparisons
are Phase 4 (see research/methodology/).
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
from neuroweave.algorithms import SET, DynamicSparseAlgorithm, RigL
from neuroweave.metrics import predicted_labels, sparsity_report
from neuroweave.training import Standardizer, train_val_test_split

ALGORITHMS = ("dense", "static", "set", "rigl")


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
    algorithm: str = "dense"  # one of ALGORITHMS
    density: float = 0.2  # sparse variants only
    zeta: float = 0.3  # SET
    set_final_prune: bool = True  # SET as published; False keeps the budget fixed
    drop_fraction: float = 0.3  # RigL alpha
    update_interval: int = 100  # RigL Delta T (steps)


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
    rngs = [np.random.default_rng(s) for s in seeds]
    shapes = [(n_features, config.hidden), (config.hidden, n_classes)]
    if config.algorithm == "dense":
        layers: list[nw.Dense] = [
            nw.Dense(a, b, rng=g) for (a, b), g in zip(shapes, rngs, strict=True)
        ]
    else:
        layers = [
            nw.SparseDense(a, b, rng=g, density=config.density)
            for (a, b), g in zip(shapes, rngs, strict=True)
        ]
    return nw.Sequential([layers[0], nw.ReLU(), layers[1]])


def build_algorithm(
    config: DigitsConfig, model: nw.Sequential, optimizer: nw.SGD
) -> DynamicSparseAlgorithm | None:
    sparse = [layer for layer in model.layers if isinstance(layer, nw.SparseDense)]
    if config.algorithm == "set":
        topo_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 2]))
        return SET(
            sparse,
            optimizer,
            rng=topo_rng,
            zeta=config.zeta,
            prune_after_last_epoch=config.set_final_prune,
        )
    if config.algorithm == "rigl":
        return RigL(
            sparse,
            optimizer,
            drop_fraction=config.drop_fraction,
            update_interval=config.update_interval,
        )
    return None


def run(config: DigitsConfig, verbose: bool = True) -> dict[str, Any]:
    if config.algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {config.algorithm!r}")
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
    algorithm = build_algorithm(config, model, optimizer)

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
        callbacks=[] if algorithm is None else [algorithm],
    )
    train_seconds = time.perf_counter() - start

    if verbose:
        for r in history.records:
            print(
                f"epoch {r.epoch:3d}  train_loss {r.train_loss:.4f}  "
                f"val_loss {r.val_loss:.4f}  val_acc {r.val_accuracy:.4f}"
            )

    test = nw.evaluate(model, loss_fn, x_test, split.y_test)
    latencies = []
    for _ in range(20):  # measured wall-clock: full test-set forward pass, eval mode
        t0 = time.perf_counter()
        model.predict(x_test)
        latencies.append(time.perf_counter() - t0)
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
        "sparsity": sparsity_report(model).to_dict(),
        "topology_updates": [] if algorithm is None else algorithm.history_dicts(),
        "history": history.to_dict()["records"],
        "test": {"loss": test.loss, "accuracy": test.accuracy},
        "confusion_matrix": cm.tolist(),
        "train_seconds_measured": train_seconds,
        "inference_seconds_test_set_median_measured": float(np.median(latencies)),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "neuroweave": nw.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
    }
    if verbose:
        report = sparsity_report(model)
        print(
            f"test_loss {test.loss:.4f}  test_acc {test.accuracy:.4f}  "
            f"active_params {report.active_parameters}/{report.total_parameters}  "
            f"({train_seconds:.2f}s)"
        )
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
