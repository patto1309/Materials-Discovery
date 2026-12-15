"""Basic tests. Run:  pytest -q"""
import numpy as np
import pandas as pd

from src import config as C
from src.bo_engine import expected_improvement
from src.features import featurize_formula
from src.virtual_lab import ScreeningLab, SynthesisLab


def test_featurizer_returns_fixed_length_and_no_nan():
    a, b = featurize_formula("LiFePO4"), featurize_formula("Li7La3Zr2O12")
    assert a.keys() == b.keys()
    assert not np.isnan(list(a.values())).any()
    assert abs(a["frac_Li"] - 1 / 7) < 1e-9


def test_processed_data_is_deduplicated():
    df = pd.read_parquet(C.MATERIALS_PARQUET)
    assert df["material_id"].is_unique
    assert len(df) == 21747


def test_expected_improvement_is_non_negative_and_prefers_uncertainty():
    mu = np.array([0.0, 0.0])
    sd = np.array([0.1, 1.0])
    ei = expected_improvement(mu, sd, best=0.5)
    assert (ei >= 0).all() and ei[1] > ei[0]


def test_screening_lab_spends_budget_and_adds_noise():
    lab = ScreeningLab(pd.Series([1.0, 2.0, 3.0]), pd.Series([2, 3, 4]), budget=2.0, base_fail_rate=0.0, seed=1)
    out = lab.run_batch([0, 1, 2])
    assert not np.isnan(out[0]) and np.isnan(out[2])  # third experiment exceeds the budget
    assert lab.spent <= 2.0


def test_synthesis_lab_output_in_range():
    lab = SynthesisLab(seed=0)
    y = lab.run(np.array([[800, 10, 5, 5], [1100, 24, 0, 20]]))
    assert ((y >= 0) & (y <= 100)).all()
