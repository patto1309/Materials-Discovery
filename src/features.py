"""Composition featurization ("materials descriptors").

The raw dataset only has a chemical formula plus a few properties. Models need
numbers, so we merge it with a second data source: the periodic table property
tables that ship with pymatgen (electronegativity, atomic radius, melting
point, ionization energy and so on). For every compound we compute composition
weighted statistics of these element properties. This is the same idea as the
well known Magpie descriptors (Ward et al., 2016) and is the standard baseline
in materials informatics.

Only the formula is used, so the features are available BEFORE a material is
ever made. That matters for discovery: you cannot use measured density to
decide which unknown material to synthesize next.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

ELEMENT_PROPS = [
    "Z",
    "X",  # Pauling electronegativity
    "atomic_mass",
    "atomic_radius",
    "row",
    "group",
    "mendeleev_no",
    "melting_point",
    "molar_volume",
    "ionization_energy",
    "electron_affinity",
]

BLOCKS = ["s", "p", "d", "f"]
ANIONS = ["O", "S", "Se", "F", "Cl", "Br", "I", "N", "P", "C", "H", "B"]


def _to_float(value) -> float:
    """pymatgen returns floats with units (FloatWithUnit) or None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


@lru_cache(maxsize=None)
def element_table(symbol: str) -> dict:
    el = Element(symbol)
    row = {}
    for prop in ELEMENT_PROPS:
        try:
            row[prop] = _to_float(getattr(el, prop))
        except Exception:  # some properties are missing for exotic elements
            row[prop] = np.nan
    row["block"] = el.block
    row["is_tm"] = float(el.is_transition_metal)
    return row


@lru_cache(maxsize=None)
def featurize_formula(formula: str) -> dict:
    comp = Composition(formula).fractional_composition
    symbols = [str(e) for e in comp.elements]
    fracs = np.array([comp[e] for e in comp.elements], dtype=float)
    feats: dict[str, float] = {}

    # 1. stoichiometric features (do not depend on which elements)
    feats["n_elem"] = len(symbols)
    for p in (2, 3, 5):
        feats[f"stoich_L{p}"] = float(np.sum(fracs**p) ** (1 / p))

    # 2. weighted statistics of element properties
    for prop in ELEMENT_PROPS:
        vals = np.array([element_table(s)[prop] for s in symbols], dtype=float)
        mask = ~np.isnan(vals)
        if not mask.any():
            for stat in ("mean", "dev", "min", "max", "range"):
                feats[f"{prop}_{stat}"] = np.nan
            continue
        v, w = vals[mask], fracs[mask] / fracs[mask].sum()
        mean = float(np.sum(w * v))
        feats[f"{prop}_mean"] = mean
        feats[f"{prop}_dev"] = float(np.sum(w * np.abs(v - mean)))
        feats[f"{prop}_min"] = float(v.min())
        feats[f"{prop}_max"] = float(v.max())
        feats[f"{prop}_range"] = float(v.max() - v.min())

    # 3. electronic structure proxies: fraction of atoms in each block
    for b in BLOCKS:
        feats[f"frac_{b}_block"] = float(
            sum(f for s, f in zip(symbols, fracs) if element_table(s)["block"] == b)
        )
    feats["frac_tm"] = float(sum(f for s, f in zip(symbols, fracs) if element_table(s)["is_tm"]))

    # 4. chemistry specific fractions (lithium content and anion family)
    feats["frac_Li"] = float(comp["Li"]) if "Li" in symbols else 0.0
    for a in ANIONS:
        feats[f"frac_{a}"] = float(comp[a]) if a in symbols else 0.0
    return feats


def featurize(formulas: pd.Series) -> pd.DataFrame:
    """Featurize a column of formulas, computing each unique formula once."""
    unique = formulas.drop_duplicates()
    table = pd.DataFrame([featurize_formula(f) for f in unique], index=unique.values)
    out = table.loc[formulas.values].reset_index(drop=True)
    out.index = formulas.index
    return out
