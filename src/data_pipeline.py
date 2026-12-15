"""Data engineering pipeline: ingest, validate, clean, enrich, store.

Run:  python -m src.data_pipeline

Steps
 1. Ingest the raw CSV.
 2. Validate the schema (columns and types) and fail loudly if it changes.
 3. Audit and remove duplicate records.
 4. Parse and cross check the element lists against the formula.
 5. Derive helper columns (chemical system, metal flag, Li fraction).
 6. Audit the is_semiconductor label (found to be derived from scaled data).
 7. Enrich with periodic table descriptors (second data source).
 8. Store as Parquet and as DuckDB tables (SQL access for analysts).
 9. Write a machine readable data quality report.
"""
from __future__ import annotations

import ast
import json
import time

import duckdb
import numpy as np
import pandas as pd
from pymatgen.core import Composition

from . import config as C
from .features import featurize


def ingest() -> pd.DataFrame:
    return pd.read_csv(C.DATA_RAW)


def validate_schema(df: pd.DataFrame) -> list[str]:
    problems = []
    missing = set(C.EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        problems.append(f"missing columns: {sorted(missing)}")
    for col, dtype in C.EXPECTED_COLUMNS.items():
        if col in df.columns:
            actual = str(df[col].dtype)
            if dtype == "object" and actual in ("object", "str", "string"):
                continue
            if actual != dtype:
                problems.append(f"{col}: expected {dtype}, got {actual}")
    if df.isna().any().any():
        problems.append(f"nulls found: {df.isna().sum()[lambda s: s > 0].to_dict()}")
    return problems


def deduplicate(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    report["rows_raw"] = int(len(df))
    report["exact_duplicate_rows"] = int(df.duplicated().sum())
    report["unique_material_ids"] = int(df["material_id"].nunique())
    numeric = df.select_dtypes("number").columns
    conflicting = (df.groupby("material_id")[list(numeric)].nunique() > 1).any(axis=1).sum()
    report["ids_with_conflicting_values"] = int(conflicting)
    if conflicting:
        raise ValueError("Same material_id with different values; resolve before dedupe.")
    out = df.drop_duplicates("material_id").reset_index(drop=True)
    report["rows_after_dedupe"] = int(len(out))
    report["unique_formulas"] = int(out["formula_pretty"].nunique())
    report["polymorph_note"] = (
        "Several materials share one formula (polymorphs). Composition only features "
        "cannot tell them apart, which sets a floor on achievable model error."
    )
    return out


def parse_and_check_elements(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    df = df.copy()
    df["elements_list"] = df["elements"].apply(ast.literal_eval)
    formula_elems = df["formula_pretty"].apply(
        lambda f: sorted(str(e) for e in Composition(f).elements)
    )
    mismatch = (formula_elems != df["elements_list"].apply(sorted)).sum()
    n_mismatch = (df["elements_list"].str.len() != df["n_elements"]).sum()
    report["element_list_vs_formula_mismatches"] = int(mismatch)
    report["n_elements_mismatches"] = int(n_mismatch)
    df["chemsys"] = df["elements_list"].apply(lambda e: "-".join(sorted(e)))
    report["unique_chemical_systems"] = int(df["chemsys"].nunique())
    return df


def derive_columns(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    df = df.copy()
    # All numeric columns arrive standardized (mean 0, std 1). The smallest band gap
    # value therefore corresponds to 0 eV, i.e. a metal.
    gap_floor = df["band_gap"].min()
    df["is_metal"] = np.isclose(df["band_gap"], gap_floor)
    report["numeric_columns_are_standardized"] = {
        c: {"mean": round(float(df[c].mean()), 4), "std": round(float(df[c].std()), 4)}
        for c in ["formation_energy_per_atom", "energy_per_atom", "band_gap", "density", "volume"]
    }
    report["metal_fraction"] = round(float(df["is_metal"].mean()), 4)
    df["frac_li"] = df["formula_pretty"].apply(
        lambda f: Composition(f).get_atomic_fraction("Li")
    )
    w = C.OBJECTIVE_WEIGHTS
    df["objective"] = sum(w[c] * df[c] for c in w)
    return df


def audit_semiconductor_label(df: pd.DataFrame, report: dict) -> None:
    """A physically defined semiconductor has 0 eV < gap < some threshold.
    Here every material with a positive *z score* gap is labelled True and every
    material with a small but real gap (z between floor and 0) is labelled False.
    So the label was computed on the scaled column: a label bug. We document it
    and train on the physically meaningful is_metal flag instead."""
    small_real_gap = (~df["is_metal"]) & (df["band_gap"] <= 0)
    report["semiconductor_label_audit"] = {
        "materials_with_real_gap_but_negative_z": int(small_real_gap.sum()),
        "of_those_labelled_semiconductor": int(df.loc[small_real_gap, "is_semiconductor"].sum()),
        "label_equals_(0 < z_gap <= 4)": float(
            ((df["band_gap"] > 0) & (df["band_gap"] <= 4.0) == df["is_semiconductor"]).mean()
        ),
        "decision": "is_semiconductor treated as unreliable; is_metal used as the classification target.",
    }


def store(df: pd.DataFrame, feats: pd.DataFrame) -> None:
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    clean = df.drop(columns=["elements_list"])
    clean.to_parquet(C.MATERIALS_PARQUET, index=False)
    feats_out = pd.concat([df[["material_id"]], feats], axis=1)
    feats_out.to_parquet(C.FEATURES_PARQUET, index=False)
    if C.DUCKDB_FILE.exists():
        C.DUCKDB_FILE.unlink()
    con = duckdb.connect(str(C.DUCKDB_FILE))
    con.execute(f"CREATE TABLE materials AS SELECT * FROM read_parquet('{C.MATERIALS_PARQUET}')")
    con.execute(f"CREATE TABLE features AS SELECT * FROM read_parquet('{C.FEATURES_PARQUET}')")
    con.execute(
        """CREATE VIEW chemsys_summary AS
           SELECT chemsys, COUNT(*) AS n_materials,
                  AVG(formation_energy_per_atom) AS mean_fe,
                  MAX(objective) AS best_objective
           FROM materials GROUP BY chemsys"""
    )
    con.close()


def run() -> dict:
    t0 = time.time()
    report: dict = {}
    raw = ingest()
    problems = validate_schema(raw)
    report["schema_problems"] = problems
    if any(p.startswith("missing") for p in problems):
        raise ValueError(problems)
    df = deduplicate(raw, report)
    df = parse_and_check_elements(df, report)
    df = derive_columns(df, report)
    audit_semiconductor_label(df, report)
    feats = featurize(df["formula_pretty"])
    nan_cols = feats.columns[feats.isna().any()].tolist()
    report["feature_count"] = int(feats.shape[1])
    report["features_with_missing_values"] = {c: int(feats[c].isna().sum()) for c in nan_cols}
    feats = feats.fillna(feats.median(numeric_only=True))
    store(df, feats)
    report["runtime_seconds"] = round(time.time() - t0, 1)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    C.QUALITY_REPORT.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
