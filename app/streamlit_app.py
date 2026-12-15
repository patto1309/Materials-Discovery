"""Interactive dashboard: Li materials discovery engine.

Run:  streamlit run app/streamlit_app.py

Pages
  1. Data explorer        filter and plot the cleaned materials database
  2. Model performance    cross validation results and parity plots
  3. Property predictor   type any formula, get predicted properties
  4. Discovery campaigns  replay the Bayesian optimization benchmark
  5. Virtual lab (live)   run your own closed loop campaign step by step
  6. Synthesis optimizer  Bayesian optimization of a synthesis recipe
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.bo_engine import GPSurrogate, RFSurrogate, expected_improvement, select_batch, ucb  # noqa: E402
from src.features import featurize_formula  # noqa: E402
from src.virtual_lab import ScreeningLab  # noqa: E402

st.set_page_config(page_title="Li Materials Discovery Engine", layout="wide")


@st.cache_data
def load_data():
    mats = pd.read_parquet(C.MATERIALS_PARQUET)
    feats = pd.read_parquet(C.FEATURES_PARQUET)
    oof = pd.read_parquet(C.DATA_PROCESSED / "oof_predictions.parquet")
    return mats, feats, oof


@st.cache_data
def load_reports():
    r = C.REPORTS_DIR
    return (json.loads((r / "model_metrics.json").read_text()),
            json.loads((r / "bo_summary.json").read_text()),
            pd.read_csv(r / "bo_screening_curves.csv"),
            pd.read_csv(r / "synthesis_curves.csv"),
            json.loads((r / "data_quality_report.json").read_text()))


@st.cache_resource
def load_models():
    cols = joblib.load(C.MODELS_DIR / "feature_columns.joblib")
    return cols, {t: joblib.load(C.MODELS_DIR / f"lgbm_{t}.joblib") for t in C.NUMERIC_TARGETS}, \
        joblib.load(C.MODELS_DIR / "lgbm_is_metal.joblib")


@st.cache_data
def pca_space(_feats):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = PCA(n_components=20, random_state=C.SEED).fit_transform(StandardScaler().fit_transform(_feats))
    return X / X.std(0)


mats, feats, oof = load_data()
metrics, bo, curves, synth, quality = load_reports()

page = st.sidebar.radio("Page", ["Data explorer", "Model performance", "Property predictor",
                                 "Discovery campaigns", "Virtual lab (live)", "Synthesis optimizer"])
st.sidebar.caption("All property values are z scores (dataset was shipped standardized).")

if page == "Data explorer":
    st.title("Lithium materials database")
    c = st.columns(4)
    c[0].metric("Raw rows", f"{quality['rows_raw']:,}")
    c[1].metric("Unique materials", f"{quality['rows_after_dedupe']:,}")
    c[2].metric("Chemical systems", f"{quality['unique_chemical_systems']:,}")
    c[3].metric("Metals", f"{quality['metal_fraction']:.0%}")
    all_el = sorted({e for s in mats["chemsys"] for e in s.split("-")})
    pick = st.multiselect("Must contain elements", all_el, default=["O"])
    n_el = st.slider("Number of elements", 2, 8, (2, 5))
    sub = mats[mats["n_elements"].between(*n_el)]
    for e in pick:
        sub = sub[sub["chemsys"].str.split("-").apply(lambda s, e=e: e in s)]
    st.write(f"{len(sub):,} materials match")
    x = st.selectbox("x axis", ["formation_energy_per_atom", "band_gap", "density", "volume", "frac_li"], 0)
    y = st.selectbox("y axis", ["band_gap", "formation_energy_per_atom", "density", "objective"], 0)
    st.plotly_chart(px.scatter(sub.sample(min(len(sub), 5000), random_state=0), x=x, y=y,
                               color="contains_transition_metal", hover_data=["formula_pretty", "material_id"],
                               opacity=0.5), width="stretch")
    st.subheader("Data quality findings")
    st.json({k: quality[k] for k in ["exact_duplicate_rows", "semiconductor_label_audit", "polymorph_note"]})

elif page == "Model performance":
    st.title("Model performance (5 fold GroupKFold by chemical system)")
    for target in C.NUMERIC_TARGETS:
        res = metrics["targets"][target]
        st.subheader(target)
        table = pd.DataFrame(res["group_cv"]).T
        table.loc["lightgbm (random split, leaky)"] = pd.Series(res["random_cv"]["lightgbm"])
        st.dataframe(table.style.format("{:.3f}"))
        fig = px.scatter(oof.sample(4000, random_state=0), x=f"{target}_true", y=f"{target}_pred",
                         opacity=0.3, hover_data=["formula_pretty"], title="Out of fold predictions")
        lo, hi = oof[f"{target}_true"].min(), oof[f"{target}_true"].max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"90% quantile interval coverage on unseen chemical systems: "
                   f"{res['quantile_interval_group_cv']['empirical_coverage']:.0%}")
    st.subheader("Metal classifier")
    st.dataframe(pd.DataFrame(metrics["targets"]["is_metal"]["group_cv"]).T.style.format("{:.3f}"))

elif page == "Property predictor":
    st.title("Predict properties from a formula")
    formula = st.text_input("Chemical formula", "LiFePO4")
    cols, regs, clf = load_models()
    try:
        x = pd.DataFrame([featurize_formula(formula)])[cols].fillna(feats[cols].median())
        c = st.columns(3)
        c[0].metric("Formation energy (z)", f"{regs['formation_energy_per_atom'].predict(x)[0]:.2f}")
        c[1].metric("Band gap (z)", f"{regs['band_gap'].predict(x)[0]:.2f}")
        c[2].metric("P(metal)", f"{clf.predict_proba(x)[0, 1]:.0%}")
        known = mats[mats["formula_pretty"] == formula]
        if len(known):
            st.write("Known entries in the database for comparison:")
            st.dataframe(known[["material_id", "formation_energy_per_atom", "band_gap", "density", "is_metal"]])
    except Exception as exc:  # invalid formula
        st.error(f"Could not parse formula: {exc}")

elif page == "Discovery campaigns":
    st.title("Bayesian optimization versus random search")
    st.write(bo["screening"]["headline"])
    agg = curves.groupby(["strategy", "n_experiments"])["top100_found"].mean().reset_index()
    st.plotly_chart(px.line(agg, x="n_experiments", y="top100_found", color="strategy",
                            title="Top 100 materials found (mean of 10 seeds)"), width="stretch")
    agg2 = curves.groupby(["strategy", "n_experiments"])["best_true_found"].mean().reset_index()
    st.plotly_chart(px.line(agg2, x="n_experiments", y="best_true_found", color="strategy",
                            title="Best objective found so far"), width="stretch")
    log = pd.read_csv(C.REPORTS_DIR / "bo_campaign_log_seed0.csv")
    strat = st.selectbox("Replay strategy (seed 0)", log["strategy"].unique(), index=3)
    st.dataframe(log[log["strategy"] == strat].sort_values("true_objective", ascending=False).head(20))

elif page == "Virtual lab (live)":
    st.title("Run your own closed loop campaign")
    X = pca_space(feats.drop(columns=["material_id"]))
    strategy = st.selectbox("Strategy", ["ei_gp", "ucb_gp", "ei_rf", "greedy_rf", "random"])
    batch = st.slider("Batch size (robots in parallel)", 4, 20, 10)
    noise = st.slider("Measurement noise (sd)", 0.0, 0.5, 0.1)
    reset = st.button("Reset campaign")
    if "lab" not in st.session_state or reset:
        rng = np.random.default_rng(0)
        st.session_state.lab = ScreeningLab(mats["objective"], mats["n_elements"], noise_sd=noise, budget=1e9, seed=0)
        st.session_state.tested = list(rng.choice(len(mats), 20, replace=False))
        st.session_state.measured = st.session_state.lab.run_batch(st.session_state.tested)
        st.session_state.round = 0
    if st.button("Run next round"):
        tested, measured = st.session_state.tested, st.session_state.measured
        untested = np.setdiff1d(np.arange(len(mats)), tested)
        if strategy == "random":
            pick = list(np.random.default_rng(st.session_state.round).choice(untested, batch, replace=False))
        else:
            ok = ~np.isnan(measured)
            model = (GPSurrogate() if "gp" in strategy else RFSurrogate()).fit(X[np.array(tested)[ok]], np.array(measured)[ok])
            mu, sd = model.predict(X[untested])
            best = np.nanmax(measured)
            if strategy.startswith("ei"):
                scores = expected_improvement(mu, sd, best)
            elif strategy == "ucb_gp":
                scores = ucb(mu, sd)
            else:
                scores = mu
            pick = select_batch(scores, untested, mats["chemsys"].values, batch)
        st.session_state.round += 1
        st.session_state.measured += st.session_state.lab.run_batch(pick, st.session_state.round)
        st.session_state.tested += pick
    top = set(np.argsort(-mats["objective"].values)[:100])
    log = pd.DataFrame(st.session_state.lab.log)
    c = st.columns(3)
    c[0].metric("Experiments", len(st.session_state.tested))
    c[1].metric("Top 100 found", len(top.intersection(st.session_state.tested)))
    c[2].metric("Failed experiments", int(log["failed"].sum()))
    log["formula"] = mats["formula_pretty"].values[log["idx"]]
    st.plotly_chart(px.strip(log, x="round", y="measured", hover_data=["formula"],
                             title="Measured objective per round"), width="stretch")

else:
    st.title("Synthesis recipe optimization (virtual lab)")
    st.write("Optimizing temperature, time, Li excess and cooling rate to maximize phase purity. "
             "The response surface is synthetic.")
    agg = synth.groupby(["method", "experiment"])["best_true_purity"].mean().reset_index()
    st.plotly_chart(px.line(agg, x="experiment", y="best_true_purity", color="method",
                            title="Best phase purity found (mean of 10 seeds)"), width="stretch")
    st.dataframe(pd.read_csv(C.REPORTS_DIR / "synthesis_bo_trace_seed0.csv").round(1))
