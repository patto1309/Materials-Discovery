"""Static figures for the README.  Run:  python -m src.make_figures"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "lines.linewidth": 2,
})


def bo_curve():
    df = pd.read_csv(C.REPORTS_DIR / "bo_screening_curves.csv")
    agg = df.groupby(["strategy", "n_experiments"])["top100_found"].mean().reset_index()
    order = ["ei_gp", "ucb_gp", "ei_rf", "greedy_rf", "random"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for color, s in zip(SERIES, order):
        d = agg[agg.strategy == s]
        ax.plot(d.n_experiments, d.top100_found, color=color, label=s)
    ax.set_xlim(15, 175)
    ax.set_title("Top 100 materials found vs experiments (mean of 10 seeds)")
    ax.set_xlabel("Experiments run in the virtual lab")
    ax.set_ylabel("Top 100 materials found")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "bo_top100_curve.png", dpi=160)


def leakage_bars():
    m = json.loads((C.REPORTS_DIR / "model_metrics.json").read_text())
    rows = []
    for t in C.NUMERIC_TARGETS:
        rows.append((t.replace("_per_atom", ""), "Random split (leaky)", m["targets"][t]["random_cv"]["lightgbm"]["R2"]))
        rows.append((t.replace("_per_atom", ""), "Group split by chemical system", m["targets"][t]["group_cv"]["lightgbm"]["R2"]))
    df = pd.DataFrame(rows, columns=["target", "split", "R2"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    targets = df.target.unique()
    w = 0.36
    for i, (split, color) in enumerate(zip(df.split.unique(), SERIES[:2])):
        vals = df[df.split == split].R2.values
        xs = [j + (i - 0.5) * (w + 0.02) for j in range(len(targets))]
        ax.bar(xs, vals, width=w, color=color, label=split)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(targets)), targets)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² (LightGBM, 5 fold CV)")
    ax.set_title("Band gap R² drops from 0.74 to 0.56 on unseen chemical systems")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "validation_leakage.png", dpi=160)


def synthesis_curve():
    df = pd.read_csv(C.REPORTS_DIR / "synthesis_curves.csv")
    agg = df.groupby(["method", "experiment"])["best_true_purity"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for color, s in zip(SERIES, ["bayesian_opt", "random_search"]):
        d = agg[agg.method == s]
        ax.plot(d.experiment, d.best_true_purity, color=color, label=s)
    ax.set_title("Synthesis recipe optimization (synthetic response, 10 seeds)")
    ax.set_xlabel("Experiment number")
    ax.set_ylabel("Best phase purity so far (%)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "synthesis_bo_curve.png", dpi=160)


def parity():
    oof = pd.read_parquet(C.DATA_PROCESSED / "oof_predictions.parquet").sample(5000, random_state=0)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    t = "formation_energy_per_atom"
    ax.scatter(oof[f"{t}_true"], oof[f"{t}_pred"], s=8, alpha=0.25, color=SERIES[0], linewidths=0)
    lo, hi = oof[f"{t}_true"].min(), oof[f"{t}_true"].max()
    ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1)
    ax.set_title("Formation energy: out of fold")
    ax.set_xlabel("True (z score)")
    ax.set_ylabel("Predicted (z score)")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "parity_formation_energy.png", dpi=160)


if __name__ == "__main__":
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bo_curve(); leakage_bars(); synthesis_curve(); parity()
    print("figures written to", C.FIGURES_DIR)
