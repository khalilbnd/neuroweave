"""Generate every figure and number-bearing table of the technical report.

Numbers are never typed into the LaTeX source by hand: the pilot tables come from
research/results/2026-12-22-digits-pilot/stats.json, and the gradient-check table is
recomputed here by running the checker.

Usage (matplotlib is only needed for this script):
    cd engine
    uv run --with matplotlib python ../research/papers/neuroweave-tech-report/make_assets.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import neuroweave as nw
from neuroweave.autograd import check_layer_gradients, check_model_gradients

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "research" / "results" / "2026-12-22-digits-pilot"
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

import json  # noqa: E402

STATS = json.loads((RESULTS / "stats.json").read_text(encoding="utf-8"))
SUMMARY = STATS["summary"]
PRIMARY = STATS["primary"]

# Validated categorical slots 1-4 (light surface), fixed order; markers as secondary encoding.
STYLE = {
    "static": ("#257de0", "o", "Static sparse"),
    "set": ("#f47230", "s", "SET (published)"),
    "set-eq": ("#00b894", "D", "SET (equal budget)"),
    "rigl": ("#f2a600", "^", "RigL"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})  # fmt: skip


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


# ---------------------------------------------------------------- figure 1
def figure_accuracy() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    dense = next(s for s in SUMMARY if s["method"] == "dense")
    ax.axhspan(100 * dense["acc_ci_low"], 100 * dense["acc_ci_high"], color="#ededed", zorder=0)
    ax.axhline(100 * dense["acc_mean"], color=INK2, lw=1, ls="--", zorder=1)
    ax.text(-0.40, 100 * dense["acc_mean"] + 0.15, "dense reference (mean, 95% CI)", color=INK2,
            ha="left", va="bottom", fontsize=8)  # fmt: skip
    densities = [0.1, 0.2, 0.4]
    offsets = np.linspace(-0.27, 0.27, len(STYLE))
    for (method, (color, marker, label)), off in zip(STYLE.items(), offsets, strict=True):
        rows = [
            next(s for s in SUMMARY if s["method"] == method and s["density"] == d)
            for d in densities
        ]
        x = np.arange(len(densities)) + off
        mean = np.array([100 * r["acc_mean"] for r in rows])
        lo = mean - np.array([100 * r["acc_ci_low"] for r in rows])
        hi = np.array([100 * r["acc_ci_high"] for r in rows]) - mean
        ax.errorbar(x, mean, yerr=[lo, hi], fmt=marker, color=color, ms=6, mec="white", mew=1,
                    elinewidth=1.4, capsize=0, label=label, zorder=3)  # fmt: skip
    ax.set_xticks(range(len(densities)), [f"density {d:.1f}" for d in densities])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(86.5, 99.4)
    ax.set_xlim(-0.5, 2.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_by_density.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def figure_forest() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    rows = sorted(PRIMARY, key=lambda r: (r["comparison"], r["density"]))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows, strict=True):
        sig = r["significant_holm_0.05"]
        ax.plot([100 * r["ci_low"], 100 * r["ci_high"]], [yi, yi], color=INK, lw=1.4)
        ax.plot(
            100 * r["mean_diff"], yi, "o", ms=6, color=INK if sig else "white", mec=INK, mew=1.3
        )
        ax.text(12.4, yi, f"p$_{{Holm}}$ = {r['t_p_holm']:.3f}", va="center", ha="right",
                fontsize=8, color=INK2)  # fmt: skip
    labels = [f"{r['comparison'].replace('set-eq', 'SET (eq.)').replace('rigl', 'RigL')}"
              f"  @ {r['density']:.1f}" for r in rows]  # fmt: skip
    ax.set_yticks(y, labels)
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    ax.set_xlim(-3, 12.5)
    ax.set_xlabel("Difference vs static sparse, percentage points (mean, 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "paired_differences.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- tables
NAMES = {"dense": "Dense", "static": "Static sparse", "set": "SET (published)",
         "set-eq": "SET (equal budget)", "rigl": "RigL"}  # fmt: skip


def table_pilot() -> None:
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Method & $d$ & Active params & Accuracy (\%) & 95\% CI & Train (s) & Infer.\ (ms) \\",
             r"\midrule"]  # fmt: skip
    for s in SUMMARY:
        d = "1.0" if s["method"] == "dense" else f"{s['density']:.1f}"
        lines.append(
            f"{NAMES[s['method']]} & {d} & {s['active_parameters_mean']:,.0f} & "
            f"{pct(s['acc_mean'])} $\\pm$ {pct(s['acc_sd'])} & "
            f"[{pct(s['acc_ci_low'])}, {pct(s['acc_ci_high'])}] & "
            f"{s['train_seconds_median']:.3f} & {s['inference_ms_median']:.3f} \\\\"
        )
        if s["method"] == "dense" or s["density"] == 0.4:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "pilot.tex").write_text("\n".join(lines).replace(",", "{,}"), encoding="utf-8")


def table_primary() -> None:
    lines = [r"\begin{tabular}{lrrrrrc}", r"\toprule",
             r"Comparison & $d$ & $\Delta$ (pp) & 95\% CI (pp) & $p_\text{Holm}$ & $p_\text{Wilcoxon}$ & W/T/L \\",
             r"\midrule"]  # fmt: skip
    for r in sorted(PRIMARY, key=lambda r: (r["density"], r["comparison"])):
        name = r["comparison"].replace("set-eq", "SET (eq.)").replace("rigl", "RigL")
        name = name.replace(" - ", r" $-$ ")
        star = r"$^{*}$" if r["significant_holm_0.05"] else ""
        lines.append(
            f"{name} & {r['density']:.1f} & {100 * r['mean_diff']:+.2f} & "
            f"[{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}] & {r['t_p_holm']:.4f}{star} & "
            f"{r['wilcoxon_p']:.4f} & {r['wins']}/{r['ties']}/{r['losses']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "primary.tex").write_text("\n".join(lines), encoding="utf-8")


def table_gradcheck() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 5))
    away = np.where(np.abs(x) < 0.05, 0.05 * np.sign(x + 1e-12), x)
    cases = [
        ("Dense", check_layer_gradients(nw.Dense(5, 4, rng=1), x, rng=2)),
        (
            "SparseDense ($d=0.3$)",
            check_layer_gradients(nw.SparseDense(5, 4, rng=1, density=0.3), x, rng=2),
        ),
        ("ReLU", check_layer_gradients(nw.ReLU(), away, rng=2)),
        ("Sigmoid", check_layer_gradients(nw.Sigmoid(), x, rng=2)),
        ("Tanh", check_layer_gradients(nw.Tanh(), x, rng=2)),
        ("Softmax", check_layer_gradients(nw.Softmax(), x, rng=2)),
    ]
    mlp = nw.Sequential([nw.Dense(5, 8, rng=2), nw.Tanh(), nw.Dense(8, 3, rng=3)])
    cases.append(
        (
            "MLP + cross-entropy",
            check_model_gradients(mlp, nw.CrossEntropyLoss(), x, np.array([0, 1, 2, 2, 1, 0])),
        )
    )
    smlp = nw.Sequential(
        [nw.SparseDense(5, 8, rng=2, density=0.4), nw.Sigmoid(), nw.Dense(8, 2, rng=3)]
    )
    cases.append(
        ("Sparse MLP + MSE", check_model_gradients(smlp, nw.MSELoss(), x, rng.uniform(size=(6, 2))))
    )
    lines = [r"\begin{tabular}{lrrc}", r"\toprule",
             r"Component & Tensors checked & Max.\ relative error $r$ & Passed \\", r"\midrule"]  # fmt: skip
    for name, results in cases:
        worst = max(r.relative_error for r in results)
        mant, exp = f"{worst:.1e}".split("e")
        ok = "yes" if all(r.passed for r in results) else "NO"
        lines.append(f"{name} & {len(results)} & ${mant}\\times10^{{{int(exp)}}}$ & {ok} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "gradcheck.tex").write_text("\n".join(lines), encoding="utf-8")


figure_accuracy()
figure_forest()
table_pilot()
table_primary()
table_gradcheck()
print("assets written to", HERE)
