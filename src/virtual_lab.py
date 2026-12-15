"""Virtual experimental lab: a simulator that behaves like a real (robotic) lab.

Why: we cannot run real experiments, but a self driving lab needs something
to talk to. The virtual lab hides the true property values and only returns
what a real lab would return:
  * measurements with noise (instrument error, batch to batch variation)
  * a chance that an experiment fails and returns nothing
  * a cost per experiment that grows with chemical complexity
  * a limited budget and a fixed batch size (robots run in parallel)

Two labs are provided:
  1. ScreeningLab   picks materials from a finite candidate pool (discrete).
  2. SynthesisLab   optimizes continuous recipe settings for one material.

IMPORTANT honesty note for the README and interviews: the screening lab uses
the real (DFT computed) values from the dataset as ground truth. The synthesis
lab response surface is synthetic, designed to look like typical solid state
synthesis behaviour. It is a test bed for algorithms, not a chemistry model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ScreeningLab:
    truth: pd.Series  # true objective values indexed 0..n-1
    n_elements: pd.Series
    noise_sd: float = 0.10
    base_fail_rate: float = 0.03
    budget: float = 400.0
    seed: int = 0
    spent: float = 0.0
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def cost(self, idx: int) -> float:
        return 1.0 + 0.5 * (int(self.n_elements.iloc[idx]) - 2)

    def fail_prob(self, idx: int) -> float:
        return min(0.5, self.base_fail_rate + 0.02 * (int(self.n_elements.iloc[idx]) - 2))

    def run_batch(self, indices: list[int], round_no: int = 0) -> list[float]:
        results = []
        for idx in indices:
            c = self.cost(idx)
            if self.spent + c > self.budget:
                results.append(np.nan)
                continue
            self.spent += c
            failed = self.rng.random() < self.fail_prob(idx)
            y = np.nan if failed else float(self.truth.iloc[idx] + self.rng.normal(0, self.noise_sd))
            self.log.append({"round": round_no, "idx": int(idx), "measured": y, "failed": failed, "cost": c})
            results.append(y)
        return results


# ---------------------------------------------------------------------------
# Continuous synthesis optimisation
# ---------------------------------------------------------------------------
SYNTH_BOUNDS = {
    "temperature_C": (500.0, 1100.0),
    "time_h": (1.0, 24.0),
    "li_excess_pct": (0.0, 20.0),
    "cooling_rate_C_min": (1.0, 20.0),
}


@dataclass
class SynthesisLab:
    """Hidden response: phase purity (percent) after solid state synthesis.

    Behaviour baked in (typical of real Li compound synthesis):
      * an optimal calcination temperature that depends on the material
      * longer time helps, with diminishing returns
      * lithium evaporates at high temperature for long times, so some Li
        excess helps, but too much leaves impurity phases
      * fast cooling slightly hurts crystallinity
    """

    material_melting_proxy: float = 0.0  # z like scalar from the material features
    noise_sd: float = 1.5
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.t_opt = 800 + 120 * np.tanh(self.material_melting_proxy)

    def true_purity(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        T, t, li, cool = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        temp_term = np.exp(-(((T - self.t_opt) / 140.0) ** 2))
        time_term = 1 - np.exp(-t / 5.0)
        li_loss = 4.0 * np.clip((T - 850) / 250, 0, None) * (t / 24)  # percent Li lost
        li_term = np.exp(-(((li - li_loss - 3.0) / 6.0) ** 2))
        cool_term = 1 - 0.01 * cool
        return 100 * temp_term * (0.35 + 0.65 * time_term) * (0.4 + 0.6 * li_term) * cool_term

    def run(self, x: np.ndarray) -> np.ndarray:
        y = self.true_purity(x)
        return np.clip(y + self.rng.normal(0, self.noise_sd, size=len(y)), 0, 100)


def bounds_array() -> np.ndarray:
    return np.array(list(SYNTH_BOUNDS.values()))
