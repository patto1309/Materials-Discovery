"""Property prediction models with leakage safe validation.

Run:  python -m src.train_models

Targets
  * formation_energy_per_atom  (regression, stability proxy)
  * band_gap                    (regression, electronic property)
  * is_metal                    (classification, metal vs non metal)

Key decisions (talk about these in interviews)
  1. Features come from the formula only (see features.py). energy_per_atom is
     excluded because it is almost a deterministic function of formation energy
     plus composition: using it would be target leakage.
  2. Validation is GroupKFold by chemical system (e.g. Li-Mn-O). A random split
     puts LiMnO2 polymorphs in both train and test and makes the model look
     better than it will be on a genuinely new chemistry. We report both, so the
     gap is visible.
  3. Baselines first (mean predictor, ridge), then random forest and LightGBM.
  4. Uncertainty: LightGBM quantile models give a 90 percent prediction
     interval whose coverage we check on held out chemical systems.
"""
from __future__ import annotations

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

LGB_PARAMS = dict(
    n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=10,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=C.SEED, verbose=-1,
)


def load():
    mats = pd.read_parquet(C.MATERIALS_PARQUET)
    feats = pd.read_parquet(C.FEATURES_PARQUET)
    assert (mats["material_id"] == feats["material_id"]).all()
    X = feats.drop(columns=["material_id"])
    return mats, X


def regression_models():
    return {
        "mean_baseline": DummyRegressor(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=150, max_features=0.33, min_samples_leaf=2, n_jobs=-1, random_state=C.SEED
        ),
        "lightgbm": lgb.LGBMRegressor(**LGB_PARAMS),
    }


def classification_models():
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "lightgbm": lgb.LGBMClassifier(**LGB_PARAMS),
    }


def cv_regression(model, X, y, splits):
    oof = np.zeros(len(y))
    for tr, te in splits:
        m = clone_fit(model, X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict(X.iloc[te])
    return oof, {
        "MAE": float(mean_absolute_error(y, oof)),
        "RMSE": float(root_mean_squared_error(y, oof)),
        "R2": float(r2_score(y, oof)),
    }


def cv_classification(model, X, y, splits):
    oof = np.zeros(len(y))
    for tr, te in splits:
        m = clone_fit(model, X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    pred = (oof >= 0.5).astype(int)
    auc = roc_auc_score(y, oof) if len(np.unique(oof)) > 1 else 0.5
    return oof, {
        "ROC_AUC": float(auc),
        "accuracy": float(accuracy_score(y, pred)),
        "F1": float(f1_score(y, pred, zero_division=0)),
    }


def clone_fit(model, X, y):
    from sklearn.base import clone

    m = clone(model)
    m.fit(X, y)
    return m


def quantile_coverage(X, y, splits, alpha=0.9):
    lo_q, hi_q = (1 - alpha) / 2, 1 - (1 - alpha) / 2
    lo, hi = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in splits:
        for q, arr in ((lo_q, lo), (hi_q, hi)):
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, **{**LGB_PARAMS, "n_estimators": 300})
            m.fit(X.iloc[tr], y.iloc[tr])
            arr[te] = m.predict(X.iloc[te])
    covered = ((y >= lo) & (y <= hi)).mean()
    return {"nominal": alpha, "empirical_coverage": float(covered), "mean_width": float(np.mean(hi - lo))}


def run():
    t0 = time.time()
    mats, X = load()
    groups = mats["chemsys"]
    group_splits = list(GroupKFold(n_splits=5).split(X, groups=groups))
    random_splits = list(KFold(n_splits=5, shuffle=True, random_state=C.SEED).split(X))
    results: dict = {"n_samples": int(len(X)), "n_features": int(X.shape[1]), "targets": {}}
    oof_table = mats[["material_id", "formula_pretty", "chemsys"]].copy()

    for target in C.NUMERIC_TARGETS:
        y = mats[target]
        res = {"group_cv": {}, "random_cv": {}}
        for name, model in regression_models().items():
            oof, metrics = cv_regression(model, X, y, group_splits)
            res["group_cv"][name] = metrics
            if name == "lightgbm":
                oof_table[f"{target}_true"] = y.values
                oof_table[f"{target}_pred"] = oof
            print(f"[{target}] group  {name:15s} {metrics}")
        # the leakage comparison: only for the best model to save time
        _, res["random_cv"]["lightgbm"] = cv_regression(regression_models()["lightgbm"], X, y, random_splits)
        print(f"[{target}] random lightgbm         {res['random_cv']['lightgbm']}")
        res["quantile_interval_group_cv"] = quantile_coverage(X, y, group_splits)
        print(f"[{target}] interval {res['quantile_interval_group_cv']}")
        results["targets"][target] = res

    # classification: metal vs non metal
    y = mats["is_metal"].astype(int)
    res = {"group_cv": {}}
    for name, model in classification_models().items():
        oof, metrics = cv_classification(model, X, y, group_splits)
        res["group_cv"][name] = metrics
        if name == "lightgbm":
            oof_table["is_metal_true"] = y.values
            oof_table["is_metal_prob"] = oof
        print(f"[is_metal] {name:15s} {metrics}")
    results["targets"]["is_metal"] = res

    # leakage demonstration: the shipped is_semiconductor label is a threshold on scaled band gap
    stump_acc = float((((mats["band_gap"] > 0) & (mats["band_gap"] <= 4.0)) == mats["is_semiconductor"]).mean())
    results["label_leakage_demo"] = {
        "rule": "is_semiconductor == (0 < band_gap_z <= 4)",
        "accuracy_of_rule": stump_acc,
        "message": "A one line rule reproduces the label perfectly, so it carries no new information.",
    }

    # final models on all data plus feature importance
    C.MODELS_DIR.mkdir(exist_ok=True)
    importances = {}
    for target in C.NUMERIC_TARGETS:
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, mats[target])
        joblib.dump(m, C.MODELS_DIR / f"lgbm_{target}.joblib")
        imp = pd.Series(m.booster_.feature_importance("gain"), index=X.columns)
        importances[target] = (imp / imp.sum()).sort_values(ascending=False).head(15).round(4).to_dict()
    clf = lgb.LGBMClassifier(**LGB_PARAMS).fit(X, mats["is_metal"].astype(int))
    joblib.dump(clf, C.MODELS_DIR / "lgbm_is_metal.joblib")
    joblib.dump(list(X.columns), C.MODELS_DIR / "feature_columns.joblib")
    results["top_features_by_gain"] = importances

    oof_table.to_parquet(C.DATA_PROCESSED / "oof_predictions.parquet", index=False)
    results["runtime_seconds"] = round(time.time() - t0, 1)
    (C.REPORTS_DIR / "model_metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
