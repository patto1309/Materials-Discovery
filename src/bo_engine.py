"""Bayesian optimization engine for closed loop materials discovery.

Run:  python -m src.bo_engine

The loop (Design, Make, Test, Analyze, the same cycle Dunia automates):
  1. Analyze : fit a surrogate model on all measurements so far.
  2. Design  : score every untested candidate with an acquisition function
               that balances exploitation (high predicted value) and
               exploration (high uncertainty).
  3. Make/Test: send a batch to the virtual lab, receive noisy results
               (some experiments fail).
  4. Repeat until the budget is spent.

Surrogates : Gaussian process (Matern kernel) and random forest ensemble.
Acquisitions: Expected Improvement (EI), Upper Confidence Bound (UCB),
              greedy (mean only), random search baseline.
Metric     : how many of the true top 100 materials are found per
             experiment spent, averaged over several random seeds.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from . import config as C
from .virtual_lab import ScreeningLab, SynthesisLab, bounds_array

warnings.filterwarnings("ignore")


# ----------------------------- surrogates ---------------------------------
class GPSurrogate:
    def __init__(self, seed=0):
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(1) * 3.0, nu=2.5) + WhiteKernel(0.05)
        self.model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X, return_std=True)


class RFSurrogate:
    def __init__(self, seed=0):
        self.model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        per_tree = np.stack([t.predict(X) for t in self.model.estimators_])
        return per_tree.mean(0), per_tree.std(0) + 1e-9


# ---------------------------- acquisitions --------------------------------
def expected_improvement(mu, sd, best, xi=0.01):
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


def ucb(mu, sd, beta=2.0):
    return mu + beta * sd


def select_batch(scores, candidates, chemsys, k):
    """Top k by score, at most one pick per chemical system per batch (diversity)."""
    order = np.argsort(-scores)
    chosen, seen = [], set()
    for j in order:
        idx = candidates[j]
        if chemsys[idx] in seen:
            continue
        chosen.append(idx)
        seen.add(chemsys[idx])
        if len(chosen) == k:
            break
    return chosen


# ------------------------------ campaign ----------------------------------
STRATEGIES = {
    "random": (None, None),
    "greedy_rf": ("rf", "mean"),
    "ucb_gp": ("gp", "ucb"),
    "ei_gp": ("gp", "ei"),
    "ei_rf": ("rf", "ei"),
}


def run_campaign(X, truth, n_elements, chemsys, strategy, seed, n_init=20, batch=10, rounds=15, top_k=100):
    rng = np.random.default_rng(seed)
    n = len(X)
    lab = ScreeningLab(truth=truth, n_elements=n_elements, budget=1e9, seed=seed)
    top_set = set(np.argsort(-truth.values)[:top_k])
    tested = list(rng.choice(n, n_init, replace=False))
    measured = lab.run_batch(tested, round_no=0)
    history = [_snapshot(0, tested, truth, top_set)]
    surrogate_kind, acq = STRATEGIES[strategy]
    for r in range(1, rounds + 1):
        untested = np.setdiff1d(np.arange(n), tested)
        if surrogate_kind is None:
            pick = list(rng.choice(untested, batch, replace=False))
        else:
            ok = ~np.isnan(measured)
            Xt, yt = X[np.array(tested)[ok]], np.array(measured)[ok]
            model = (GPSurrogate(seed) if surrogate_kind == "gp" else RFSurrogate(seed)).fit(Xt, yt)
            mu, sd = model.predict(X[untested])
            if acq == "ei":
                scores = expected_improvement(mu, sd, yt.max())
            elif acq == "ucb":
                scores = ucb(mu, sd)
            else:
                scores = mu
            pick = select_batch(scores, untested, chemsys, batch)
        measured += lab.run_batch(pick, round_no=r)
        tested += pick
        history.append(_snapshot(r, tested, truth, top_set))
    return history, lab.log


def _snapshot(r, tested, truth, top_set):
    vals = truth.values[tested]
    return {
        "round": r,
        "n_experiments": len(tested),
        "best_true_found": float(vals.max()),
        "top100_found": int(len(top_set.intersection(tested))),
    }


def run_screening(seeds=tuple(range(10))):
    mats = pd.read_parquet(C.MATERIALS_PARQUET)
    feats = pd.read_parquet(C.FEATURES_PARQUET).drop(columns=["material_id"])
    # compress 77 descriptors to 20 components: GPs work best in modest dimensions
    Xs = StandardScaler().fit_transform(feats)
    X = PCA(n_components=20, random_state=C.SEED).fit_transform(Xs)
    X = X / X.std(0)
    truth = mats["objective"]
    chemsys = mats["chemsys"].values
    rows, logs = [], {}
    for strategy in STRATEGIES:
        for seed in seeds:
            t0 = time.time()
            hist, log = run_campaign(X, truth, mats["n_elements"], chemsys, strategy, seed)
            for h in hist:
                rows.append({"strategy": strategy, "seed": seed, **h})
            if seed == seeds[0]:
                logs[strategy] = log
            print(f"{strategy:10s} seed {seed}: top100 found {hist[-1]['top100_found']:3d}, "
                  f"best {hist[-1]['best_true_found']:.2f}  ({time.time() - t0:.1f}s)")
    curves = pd.DataFrame(rows)
    curves.to_csv(C.REPORTS_DIR / "bo_screening_curves.csv", index=False)
    # replay log for the dashboard, enriched with formula names
    replay = []
    for strategy, log in logs.items():
        for e in log:
            replay.append({"strategy": strategy, **e, "formula": mats["formula_pretty"].iloc[e["idx"]],
                           "true_objective": float(truth.iloc[e["idx"]])})
    pd.DataFrame(replay).to_csv(C.REPORTS_DIR / "bo_campaign_log_seed0.csv", index=False)
    final = curves[curves["round"] == curves["round"].max()].groupby("strategy")[["top100_found", "best_true_found"]].agg(["mean", "std"])
    summary = {
        "objective": C.OBJECTIVE_WEIGHTS,
        "pool_size": int(len(X)),
        "budget_experiments": int(curves["n_experiments"].max()),
        "top100_threshold_objective": float(np.sort(truth.values)[-100]),
        "true_best_objective": float(truth.max()),
        "final_by_strategy": {s: {"top100_found_mean": float(final.loc[s, ("top100_found", "mean")]),
                                  "top100_found_std": float(final.loc[s, ("top100_found", "std")]),
                                  "best_true_found_mean": float(final.loc[s, ("best_true_found", "mean")])}
                              for s in final.index},
    }
    # expected hits for random search, computed exactly (more stable than a few seeds)
    expected_random = summary["budget_experiments"] * 100 / len(X)
    summary["expected_top100_found_random"] = round(expected_random, 2)
    best = max(summary["final_by_strategy"].items(), key=lambda kv: kv[1]["top100_found_mean"])
    summary["headline"] = (f"{best[0]} found {best[1]['top100_found_mean']:.1f} of the top 100 materials "
                           f"(out of {len(X)}) in {summary['budget_experiments']} experiments; random search "
                           f"is expected to find {expected_random:.1f}.")
    return summary


# ----------------------- continuous synthesis BO --------------------------
def _scale(x, b):
    return (x - b[:, 0]) / (b[:, 1] - b[:, 0])


def run_synthesis(n_seeds=10, n_init=5, n_iter=20):
    b = bounds_array()
    d = len(b)
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(100 + seed)
        lab = SynthesisLab(material_melting_proxy=rng.normal(), seed=seed)
        true_best = lab.true_purity(_grid_search_points(b, 12)).max()
        # Bayesian optimisation
        Xb = b[:, 0] + rng.random((n_init, d)) * (b[:, 1] - b[:, 0])
        yb = lab.run(Xb)
        for it in range(n_iter):
            kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(d) * 0.3, nu=2.5) + WhiteKernel(0.01)
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
            gp.fit(_scale(Xb, b), yb)
            cand = b[:, 0] + rng.random((4000, d)) * (b[:, 1] - b[:, 0])
            mu, sd = gp.predict(_scale(cand, b), return_std=True)
            x_next = cand[np.argmax(expected_improvement(mu, sd, yb.max()))][None]
            Xb = np.vstack([Xb, x_next])
            yb = np.append(yb, lab.run(x_next))
        # random search baseline with the same number of experiments
        Xr = b[:, 0] + rng.random((n_init + n_iter, d)) * (b[:, 1] - b[:, 0])
        for name, Xs in (("bayesian_opt", Xb), ("random_search", Xr)):
            true_vals = lab.true_purity(Xs)
            best_so_far = np.maximum.accumulate(true_vals)
            for i, v in enumerate(best_so_far):
                rows.append({"method": name, "seed": seed, "experiment": i + 1,
                             "best_true_purity": float(v), "regret": float(true_best - v)})
        if seed == 0:
            pd.DataFrame(Xb, columns=list(_names())).assign(measured_purity=yb).to_csv(
                C.REPORTS_DIR / "synthesis_bo_trace_seed0.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(C.REPORTS_DIR / "synthesis_curves.csv", index=False)
    last = df[df["experiment"] == df["experiment"].max()].groupby("method")["best_true_purity"].mean()
    return {"experiments": n_init + n_iter, "seeds": n_seeds, "final_best_purity_mean": last.round(2).to_dict()}


def _names():
    from .virtual_lab import SYNTH_BOUNDS
    return SYNTH_BOUNDS.keys()


def _grid_search_points(b, n):
    axes = [np.linspace(lo, hi, n) for lo, hi in b]
    return np.array(np.meshgrid(*axes)).reshape(len(b), -1).T


if __name__ == "__main__":
    t0 = time.time()
    out = {"screening": run_screening(), "synthesis": run_synthesis()}
    out["runtime_seconds"] = round(time.time() - t0, 1)
    (C.REPORTS_DIR / "bo_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
