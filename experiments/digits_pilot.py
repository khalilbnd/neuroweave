"""Pilot study: dense / static / SET / RigL on Digits across seeds and densities.

The protocol is fixed in research/results/2026-12-22-digits-pilot/protocol.md. This
script runs every configuration, writes the per-run table and the statistics, and prints
a summary. All numbers in the technical report come from its outputs.

Usage:
    cd engine
    uv run python ../experiments/digits_pilot.py --out ../research/results/2026-12-22-digits-pilot
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import platform
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(10)
DENSITIES = (0.1, 0.2, 0.4)
SPARSE_METHODS = {
    "static": {"algorithm": "static"},
    "set": {"algorithm": "set", "set_final_prune": True},
    "set-eq": {"algorithm": "set", "set_final_prune": False},
    "rigl": {"algorithm": "rigl"},
}
PRIMARY = ("rigl", "set-eq")  # each compared with "static" at every density


def load_example() -> Any:
    spec = importlib.util.spec_from_file_location("digits_mlp", ROOT / "examples" / "digits_mlp.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["digits_mlp"] = module
    spec.loader.exec_module(module)
    return module


def run_all(example: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = example.DigitsConfig()
    jobs: list[tuple[str, float | None, Any]] = [("dense", None, replace(base, algorithm="dense"))]
    for density in DENSITIES:
        for name, overrides in SPARSE_METHODS.items():
            jobs.append((name, density, replace(base, density=density, **overrides)))
    for method, density, cfg in jobs:
        for seed in SEEDS:
            r = example.run(replace(cfg, seed=seed), verbose=False)
            sparsity = r["sparsity"]
            weights_active = sum(layer["active"] for layer in sparsity["layers"])
            rows.append(
                {
                    "method": method,
                    "density": density if density is not None else 1.0,
                    "seed": seed,
                    "test_accuracy": r["test"]["accuracy"],
                    "test_loss": r["test"]["loss"],
                    "final_val_accuracy": r["history"][-1]["val_accuracy"],
                    "active_parameters": sparsity["active_parameters"],
                    "total_parameters": sparsity["total_parameters"],
                    "forward_macs_per_sample_theoretical": weights_active,
                    "topology_updates": len(r["topology_updates"]),
                    "train_seconds_measured": r["train_seconds_measured"],
                    "inference_seconds_measured": r["inference_seconds_test_set_median_measured"],
                }
            )
        print(f"done: {method:7s} density={density}", flush=True)
    return rows


def t_interval(diff: np.ndarray) -> tuple[float, float]:
    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return float(diff.mean() - half), float(diff.mean() + half)


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def analyse(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def acc(method: str, density: float) -> np.ndarray:
        sel = sorted(
            (r for r in rows if r["method"] == method and r["density"] == density),
            key=lambda r: r["seed"],
        )
        return np.array([r["test_accuracy"] for r in sel])

    summary = []
    for method in ["dense", *SPARSE_METHODS]:
        for density in [1.0] if method == "dense" else DENSITIES:
            sel = [r for r in rows if r["method"] == method and r["density"] == density]
            a = np.array([r["test_accuracy"] for r in sel])
            ci = t_interval(a)
            summary.append(
                {
                    "method": method,
                    "density": density,
                    "n": len(a),
                    "acc_mean": float(a.mean()),
                    "acc_sd": float(a.std(ddof=1)),
                    "acc_ci_low": ci[0],
                    "acc_ci_high": ci[1],
                    "active_parameters_mean": float(np.mean([r["active_parameters"] for r in sel])),
                    "forward_macs_mean": float(
                        np.mean([r["forward_macs_per_sample_theoretical"] for r in sel])
                    ),
                    "train_seconds_median": float(
                        np.median([r["train_seconds_measured"] for r in sel])
                    ),
                    "inference_ms_median": 1e3
                    * float(np.median([r["inference_seconds_measured"] for r in sel])),
                }
            )

    primary = []
    for density in DENSITIES:
        for method in PRIMARY:
            diff = acc(method, density) - acc("static", density)
            t_res = stats.ttest_rel(acc(method, density), acc("static", density))
            w_p = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            ci = t_interval(diff)
            primary.append(
                {
                    "comparison": f"{method} - static",
                    "density": density,
                    "mean_diff": float(diff.mean()),
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "t_p": float(t_res.pvalue),
                    "wilcoxon_p": w_p,
                    "wins": int(np.sum(diff > 0)),
                    "ties": int(np.sum(diff == 0)),
                    "losses": int(np.sum(diff < 0)),
                }
            )
    for row, p_adj in zip(primary, holm([r["t_p"] for r in primary]), strict=True):
        row["t_p_holm"] = p_adj
        row["significant_holm_0.05"] = p_adj < 0.05

    secondary = []
    dense = acc("dense", 1.0)
    for density in DENSITIES:
        for method in SPARSE_METHODS:
            diff = acc(method, density) - dense
            ci = t_interval(diff)
            secondary.append(
                {"comparison": f"{method} - dense", "density": density,
                 "mean_diff": float(diff.mean()), "ci_low": ci[0], "ci_high": ci[1]}
            )  # fmt: skip
    return {"summary": summary, "primary": primary, "secondary_descriptive": secondary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    example = load_example()
    rows = run_all(example)
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = analyse(rows)
    result["environment"] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "config": vars(example.DigitsConfig()),
    }
    (out / "stats.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for s in result["summary"]:
        print(
            f"{s['method']:7s} d={s['density']:.1f}  acc {100 * s['acc_mean']:.2f} +/- "
            f"{100 * s['acc_sd']:.2f}  active {s['active_parameters_mean']:.0f}"
        )
    for p in result["primary"]:
        print(
            f"{p['comparison']:16s} d={p['density']:.1f}  diff {100 * p['mean_diff']:+.2f} pp "
            f"[{100 * p['ci_low']:+.2f}, {100 * p['ci_high']:+.2f}]  p_holm={p['t_p_holm']:.4f} "
            f"W/T/L {p['wins']}/{p['ties']}/{p['losses']}"
        )


if __name__ == "__main__":
    main()
