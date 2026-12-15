# Closed Loop Discovery of Lithium Materials

**Data engineering, property prediction, Bayesian optimization and a virtual self driving lab, on 21,747 lithium compounds.**

This project copies, at small scale, the loop that AI materials companies run: **Design, Make, Test, Analyze**. A model proposes which material to test next, a (virtual) lab measures it with noise and occasional failures and the model learns from the result. The question it answers:

> How many experiments does an AI guided lab need to find the best candidates, compared with testing materials at random?

**Headline result:** out of 21,747 candidates, Bayesian optimization finds on average **31 to 36 of the true top 100 materials within 170 experiments**. Random search is expected to find **0.8**. That is roughly a **40x** gain in discovery rate.

![Discovery curve](reports/figures/bo_top100_curve.png)

---

## 1. What is inside

| Stage | What it does | File |
|---|---|---|
| Data engineering | Schema validation, duplicate audit, element parsing, label audit, enrichment with periodic table data, Parquet and DuckDB storage, quality report | `src/data_pipeline.py`, `src/features.py` |
| Machine learning | Formation energy and band gap regression, metal classifier, baselines, leakage safe group validation, prediction intervals | `src/train_models.py` |
| Virtual lab | Simulated robotic lab with noise, failures, cost and budget; plus a synthesis recipe simulator | `src/virtual_lab.py` |
| Bayesian optimization engine | Gaussian process and random forest surrogates, Expected Improvement, UCB, greedy, batch selection with diversity, 10 seed benchmark | `src/bo_engine.py` |
| Dashboard | Six page Streamlit app, including a live campaign to run round by round | `app/streamlit_app.py` |
| Quality | Unit tests, figures, JSON reports | `tests/`, `reports/` |

## 2. Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data_pipeline      # about 5 s
python -m src.train_models       # about 3 min
python -m src.bo_engine          # about 2 min
python -m src.make_figures
pytest -q

streamlit run app/streamlit_app.py
```

Or simply `make all` then `make app`.

## 3. The data and what was wrong with it

Source: a Materials Project extract of lithium containing compounds (DFT calculated properties), 86,988 rows, 11 columns.

Findings from the data audit (`reports/data_quality_report.json`):

1. **75% of rows were duplicates.** The file holds the same 21,747 materials stacked four times. Training on it unchanged would leak identical rows into the test folds.
2. **All numeric columns arrive standardized** (mean 0, std 1), so physical units are lost. The smallest band gap value (z = minus 0.868) is exactly 0 eV, which lets us recover a clean **metal flag** (30% of materials).
3. **The `is_semiconductor` label is broken.** It equals the rule `0 < band_gap_z <= 4` with 100% accuracy. So it was computed after scaling: 6,809 materials with a real but small band gap are labelled "not semiconductor". The project documents this and trains on the physically meaningful metal flag instead.
4. **Polymorphs:** 21,747 materials share only 9,523 formulas. A model that sees only the formula cannot tell polymorphs apart, which sets a floor on achievable error.
5. **`energy_per_atom` is a leakage trap** for formation energy and is excluded from the features.

**Second data source:** every formula is enriched with 77 descriptors built from the periodic table property tables in `pymatgen` (electronegativity, radius, melting point, ionization energy, block, and so on), weighted by composition. These are Magpie style features, the standard baseline in materials informatics. They only need the formula, so they exist *before* a material is made, which is what a discovery engine needs.

## 4. Machine learning results

Validation is **5 fold GroupKFold by chemical system** (for example all Li, Mn, O compounds stay in the same fold). This mimics the real task: predicting a chemistry the model has never seen.

| Target | Mean baseline | Ridge | Random forest | LightGBM |
|---|---|---|---|---|
| Formation energy, R² | 0.00 | 0.74 | 0.78 | **0.79** |
| Band gap, R² | 0.00 | 0.29 | 0.52 | **0.56** |
| Metal classifier, ROC AUC | 0.50 | 0.77 | | **0.81** |

![Leakage](reports/figures/validation_leakage.png)

* With a random split the band gap model looks much better (R² 0.74) than it really is on new chemistry (0.56).
* 90% prediction intervals only cover 76% of unseen chemistries, so uncertainty is overconfident out of distribution. Next step: conformal prediction.
* The most important features make chemical sense: the electronegativity spread drives formation energy (ionic bonding is stabilizing), and the fraction of transition metals drives band gap (partly filled d states close the gap).

## 5. Bayesian optimization engine and virtual lab

**Objective** (solid electrolyte or coating screening): stable, electronically insulating and light.

`score = minus 1.0 × formation_energy + 0.5 × band_gap minus 0.25 × density` (all z scores)

**Virtual lab rules:** measurement noise sd 0.10, failure probability 3% rising with number of elements, cost rising with chemical complexity, batches of 10 run in parallel. At most one material per chemical system per batch, so the robots do not waste a batch on near duplicates.

**Benchmark:** 20 random starting experiments, then 15 rounds of 10, repeated with 10 random seeds.

| Strategy | Top 100 found (mean ± sd) | Best score found (true best 4.49) |
|---|---|---|
| Random search | 0.5 ± 0.8 | 3.07 |
| Greedy, random forest | **35.8** ± 20.7 | 4.08 |
| Expected Improvement, random forest | 30.7 ± 12.1 | 4.25 |
| Expected Improvement, Gaussian process | 30.4 ± 11.1 | 4.24 |
| UCB, Gaussian process | 30.9 ± 9.1 | **4.29** |

**The interesting part:** pure exploitation (greedy) finds the most good materials on average, but with almost twice the variance and a worse single best. Strategies that also explore are more reliable and find better champions. That is the exploration versus exploitation trade off in one table, and it matters for a company that pays for each robot hour.

**Synthesis optimizer:** a second, continuous problem. Four recipe settings (temperature, time, Li excess, cooling rate) are tuned to maximize phase purity. In 25 experiments, Bayesian optimization reaches 96.8% purity on average versus 82.2% for random search. *This response surface is synthetic* (it encodes typical solid state behaviour such as lithium loss at high temperature) and exists to test the algorithm, not to model chemistry.

![Synthesis](reports/figures/synthesis_bo_curve.png)

## 6. Honest limitations

* Ground truth is DFT calculated, not measured. Real labs see systematic gaps between simulation and experiment (the "sim2real" gap).
* Units were lost upstream. With a free Materials Project API key the raw values can be pulled again with `mp-api`.
* The virtual lab is a simulator. Its noise and failure settings are assumptions.
* Composition only features ignore crystal structure. Graph neural networks (CGCNN, MEGNet, M3GNet, MACE) on structures would be the next model upgrade.

## 7. Roadmap for this repository

1. Conformal prediction for calibrated intervals on new chemistries.
2. Multi objective BO (Pareto front, qNEHVI) with BoTorch or Ax.
3. Structure based models with `matminer` and a pretrained graph network.
4. Deploy the dashboard on Streamlit Community Cloud and add CI with GitHub Actions.
5. Package the lab as a small FastAPI service so the optimizer talks to it over HTTP, like a real robot scheduler.

## 8. Project layout

```
data/raw/            original CSV (never modified)
data/processed/      Parquet files and DuckDB database
src/                 pipeline, features, models, lab, BO engine, figures
app/                 Streamlit dashboard
reports/             JSON metrics, CSV campaign logs, figures
models/              trained LightGBM models
tests/               pytest unit tests
LEARNING_ROADMAP.md  skills, tools and milestones behind this project
```
