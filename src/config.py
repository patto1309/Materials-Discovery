"""Central configuration: paths, column names, random seeds.

Keeping every path and constant in one place is a small habit that hiring
managers notice: it makes the project reproducible and easy to change.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "lithium_battery_materials.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MATERIALS_PARQUET = DATA_PROCESSED / "materials_clean.parquet"
FEATURES_PARQUET = DATA_PROCESSED / "features.parquet"
DUCKDB_FILE = DATA_PROCESSED / "materials.duckdb"
QUALITY_REPORT = REPORTS_DIR / "data_quality_report.json"

SEED = 42

EXPECTED_COLUMNS = {
    "material_id": "object",
    "formula_pretty": "object",
    "n_elements": "int64",
    "contains_transition_metal": "bool",
    "formation_energy_per_atom": "float64",
    "energy_per_atom": "float64",
    "band_gap": "float64",
    "is_semiconductor": "bool",
    "density": "float64",
    "volume": "float64",
    "elements": "object",
}

NUMERIC_TARGETS = ["formation_energy_per_atom", "band_gap"]

# Discovery objective for the Bayesian optimization engine.
# Use case: screening Li containing compounds as solid electrolyte or
# protective coating candidates. A good candidate is
#   * thermodynamically stable   (low formation energy per atom)
#   * an electronic insulator    (wide band gap)
#   * lightweight                (low density, better gravimetric energy)
# All three inputs are z scores in this dataset, so the weighted sum is unit free.
OBJECTIVE_WEIGHTS = {
    "formation_energy_per_atom": -1.0,
    "band_gap": 0.5,
    "density": -0.25,
}
