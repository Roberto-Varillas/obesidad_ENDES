# Desempeño de modelos de Ensemble Learning en la clasificación de niveles de obesidad: BRFSS 2024 y ENDES Perú

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-189AB4?logo=xgboost)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00?logo=yandex)](https://catboost.ai/)
[![SHAP](https://img.shields.io/badge/SHAP-0.45%2B-8A2BE2)](https://shap.readthedocs.io/)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY%204.0%20%2F%20Public%20Use-lightgrey)](#license)
[![Status](https://img.shields.io/badge/Thesis-In%20Progress-orange)](#status)

Official repository of the code, experimental configurations, and supplementary material for the master's thesis:

> R. A. Varillas Cosquillo, **"Desempeño de modelos de Ensemble Learning en la clasificación de niveles de obesidad: BRFSS 2024 y ENDES Perú,"** Tesis para optar el Grado Académico de Magíster en Ingeniería de Sistemas e Informática con mención en Inteligencia Artificial, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú, 2026.
>
> Advisor: Mg. Luis Bravo Roldan.
>
> Faculty of Systems and Computer Engineering, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Peru.

> ⚠️ **Scope.** This work evaluates the relative performance of ensemble models for obesity-level classification. The results do **not** establish clinical validity, diagnostic accuracy, or population-level generalizability. The deterministic BMI baseline is a reference external to the factorial design and is not a machine learning model.

---

## Table of Contents

- [Overview](#overview)
- [Framework Architecture](#framework-architecture)
- [Datasets](#datasets)
- [Evaluation Protocol](#evaluation-protocol)
- [Main Results](#main-results)
- [Experimental Setup](#experimental-setup)
- [Installation](#installation)
- [Usage](#usage)
- [Repository Structure](#repository-structure)
- [Ethics and Data Governance](#ethics-and-data-governance)
- [Status](#status)
- [License](#license)
- [Citation](#citation)

---

## Overview

This thesis integrates ensemble learning models into a reproducible **comparative experimental pipeline** that evaluates obesity-level classification across two independent data sources: **BRFSS 2024** (United States) and **INEI – ENDES** microdata (Peru). The study systematically compares five ensemble strategies under three predictor configurations, and benchmarks all of them against a deterministic BMI-based baseline.

| Stage | Task | Candidates | Notes |
|---|---|---|---|
| **E1** | Full predictor set | All available variables | Baseline configuration |
| **E2** | Anthropometric exclusion | All variables except weight/height (or equivalents) | Tests reliance on BMI-like features |
| **E3** | Anthropometric only | Weight/height (or equivalents) only | Tests predictive power of BMI-like features alone |

- **Ensemble models:** Random Forest · XGBoost · CatBoost · Stacking · Soft Voting.
- **External reference:** deterministic BMI baseline (weight / height²), no training or hyperparameter tuning.
- **Factorial space:** 5 models × 3 configurations = **15 experimental conditions per data source**, plus the BMI baseline.
- **Target variable:** obesity/IMC levels adapted to the categories available in each dataset (BRFSS 2024 and ENDES).

### Contributions

1. A reproducible comparative experimental protocol evaluating five ensemble learning models under three predictor configurations (E1, E2, E3) on two independent obesity datasets (BRFSS 2024 and ENDES Perú).
2. A statistical evaluation framework combining repeated cross-validation, Friedman test, Nadeau–Bengio–Holm and Wilcoxon–Holm post-hoc comparisons, and an external deterministic BMI baseline.
3. An interpretability analysis using SHAP to examine the predictive contribution of the variables used by the selected model.
4. An open repository documenting the experimental pipeline for reproducibility (this repository).

---

## Framework Architecture

```
                 ┌─────────────────────────── DATA PREPARATION STAGE ───────────────────────────┐
   BRFSS 2024 ──► │ Cleaning · Missing-value handling · Encoding · Stratified split             │
   ENDES Perú ──► │ Predictor configuration assignment: E1 / E2 / E3                            │
                 └──────────────────────────────────┬──────────────────────────────────────────┘
                                                    ▼
                 ┌─────────────────────────── MODELING STAGE ──────────────────────────────────┐
                 │ Random Forest · XGBoost · CatBoost · Stacking · Soft Voting                 │
                 │ Repeated cross-validation (shared folds across models)                      │
                 │ External deterministic BMI baseline (weight / height²)                      │
                 └──────────────────────────────────┬──────────────────────────────────────────┘
                                                    ▼
                 ┌───────────────────────── EVALUATION STAGE ─────────────────────────────────┐
                 │ Primary metric: F1-Score Macro · Accuracy · Precision · Recall              │
                 │ Friedman test → Nadeau–Bengio–Holm and Wilcoxon–Holm post-hoc              │
                 │ Comparison against BMI baseline                                             │
                 └──────────────────────────────────┬──────────────────────────────────────────┘
                                                    ▼
                 ┌───────────────────────── INTERPRETABILITY STAGE ───────────────────────────┐
                 │ SHAP analysis on the selected model                                         │
                 └────────────────────────────────────────────────────────────────────────────┘
```

All stages use the same data partitions, the same evaluation metrics, and the same statistical tests across models, so that results are directly comparable.

---

## Datasets

| Source | Description | Scope | Access |
|---|---|---|---|
| **BRFSS 2024** | Behavioral Risk Factor Surveillance System | United States | Public (CDC) |
| **INEI – ENDES** | Encuesta Demográfica y de Salud Familiar (microdata) | Peru | Public (INEI) |

### Target variable

The obesity/IMC target categories are **adapted to the categories available in each source**. BRFSS 2024 and ENDES do not necessarily share the same category definitions, so cross-source comparisons are performed respecting each dataset's own categories.

### Predictor configurations

| Configuration | Description |
|---|---|
| **E1** | Totalidad de variables predictoras disponibles |
| **E2** | Excluye peso/talla (o equivalentes antropométricos) |
| **E3** | Utiliza únicamente peso/talla (o equivalentes antropométricos) |

### Preprocessing

- Handling of missing values.
- Categorical encoding.
- Stratified train / validation / test split.
- Class distribution reporting per source and per configuration.

> Detailed dataset preparation scripts and preprocessing decisions will be documented in `src/data/` as the project advances.

---

## Evaluation Protocol

| Layer | Content |
|---|---|
| **L1 — Experimental design** | 5 ensemble models × 3 predictor configurations = 15 conditions per source, plus the deterministic BMI baseline |
| **L2 — Validation** | Repeated cross-validation with shared folds across models |
| **L3 — Metrics** | Primary: F1-Score Macro · Complementary: Accuracy, Precision, Recall, confusion matrix |
| **L4 — Statistical testing** | Friedman test → Nadeau–Bengio–Holm and Wilcoxon–Holm post-hoc comparisons |
| **L5 — Interpretability** | SHAP analysis on the model selected for final evaluation |

### Model selection rule

The model selected for the final test-set evaluation and SHAP analysis is chosen by a rule based on **statistical comparisons and stability**, not solely on the best isolated result.

### Baseline

The deterministic BMI baseline classifies obesity levels directly from `weight / height²`. It is an external reference to the factorial design: it is not a machine learning model and does not require training, hyperparameter search, or parameter tuning.

---

## Main Results

> 🚧 **Results pending.** BRFSS 2024 and ENDES Perú experiments have not yet been executed.

### Selected configurations

| | **BRFSS 2024** | **ENDES Perú** |
|---|---|---|
| E1 — Full predictor set | Pending | Pending |
| E2 — Anthropometric exclusion | Pending | Pending |
| E3 — Anthropometric only | Pending | Pending |

### Best ensemble per configuration

| Configuration | Best model | F1-Score Macro | Observations |
|---|---|---|---|
| BRFSS 2024 — E1 | Pending | Pending | — |
| BRFSS 2024 — E2 | Pending | Pending | — |
| BRFSS 2024 — E3 | Pending | Pending | — |
| ENDES Perú — E1 | Pending | Pending | — |
| ENDES Perú — E2 | Pending | Pending | — |
| ENDES Perú — E3 | Pending | Pending | — |

### Comparison against the BMI baseline

| Source | Best ML condition | F1-Score Macro (ML) | F1-Score Macro (BMI baseline) | Δ |
|---|---|---:|---:|---:|
| BRFSS 2024 | Pending | Pending | Pending | Pending |
| ENDES Perú | Pending | Pending | Pending | Pending |

### Statistical testing

| Test | Purpose | Status |
|---|---|---|
| Friedman | Global differences across conditions | Pending |
| Nadeau–Bengio–Holm | Pairwise post-hoc (ML conditions) | Pending |
| Wilcoxon–Holm | Pairwise post-hoc (robustness check) | Pending |

### Interpretability (SHAP)

> SHAP results for the selected model will be reported per data source once the final model is determined.

The full result tables and figures will be provided in `results/` once the experiments are executed.

---

## Experimental Setup

| Component | Planned configuration |
|---|---|
| Language | Python 3.10+ |
| Core libraries | scikit-learn, XGBoost, CatBoost, SHAP, SciPy, statsmodels |
| Visualization | matplotlib, seaborn |
| Reproducibility | Fixed random seeds, shared folds, documented preprocessing |
| Hardware | To be documented per experiment (CPU and/or GPU) |

Minimum requirement to reproduce the evaluation and statistical protocol: CPU with Python 3.10+. Reproducing full training of all ensemble models may require a GPU, depending on dataset size.

---

## Installation

```bash
git clone https://github.com/<usuario>/tesis-ensemble-obesidad-brfss2024-endes.git
cd tesis-ensemble-obesidad-brfss2024-endes

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

Main packages: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `catboost`, `shap`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `jupyter`.

> Data files from BRFSS 2024 and INEI – ENDES are **not redistributed** in this repository. They must be downloaded from their official sources and placed under `data/raw/` following the instructions in `data/README.md` (to be provided).

---

## Usage

### 1. Data preparation

```bash
python -m src.data.prepare --source brfss2024 --config E1
python -m src.data.prepare --source endes    --config E1
```

> Command-line interface will be finalized as the pipeline is implemented.

### 2. Model training and evaluation

```bash
python -m src.models.train_evaluate --source brfss2024 --config E1 --models rf,xgb,cat,stack,soft
python -m src.models.train_evaluate --source endes    --config E1 --models rf,xgb,cat,stack,soft
```

### 3. Statistical testing

```bash
python -m src.evaluation.statistical_tests --input results/tables/<results>.csv
```

Applies the Friedman test and Nadeau–Bengio–Holm / Wilcoxon–Holm post-hoc comparisons.

### 4. Interpretability

```bash
python -m src.interpretability.shap_analysis --model <selected_model> --config <E1|E2|E3>
```

### 5. Inspecting results

```bash
python -m src.evaluation.report --input results/tables/<results>.csv
```

---

## Repository Structure

```
.
├── data/
│   ├── raw/              # Original BRFSS 2024 and ENDES files (not redistributed)
│   └── processed/        # Cleaned and split data
├── notebooks/            # Exploratory analysis and experiments
├── src/
│   ├── data/             # Loading, cleaning, preprocessing, configuration assignment
│   ├── models/           # Ensemble definitions (RF, XGB, CatBoost, Stacking, Soft Voting)
│   ├── evaluation/       # Metrics, Friedman, Nadeau–Bengio–Holm, Wilcoxon–Holm
│   └── interpretability/ # SHAP analysis
├── configs/              # Experimental configurations (E1, E2, E3) and model params
├── results/
│   ├── tables/           # Result tables (CSV)
│   └── figures/          # Figures
├── docs/                 # Thesis-related documentation
├── requirements.txt
├── LICENSE
└── README.md
```

> The structure reflects the planned organization and will be updated as the project advances.

---

## Ethics and Data Governance

- This study uses **secondary analysis of public, anonymized datasets** (BRFSS 2024 and INEI – ENDES). No participants were recruited and no personal data were collected.
- Data access and use follow the terms established by the **CDC** (for BRFSS) and **INEI** (for ENDES).
- This repository does **not redistribute** the original datasets. Only code, configurations, and derived (non-identifiable) results are published.
- The thesis does **not** establish clinical validity or generalizability to other populations; results are limited to the datasets and categories evaluated.

---

## Status

🚧 **In progress.**  
The BRFSS 2024 and ENDES Perú experiments are **pending**. This repository currently contains the experimental design, configuration definitions, and documentation of the protocol.

---

## License

- **Code:** MIT License (see [LICENSE](LICENSE)).
- **Data:** BRFSS 2024 and INEI – ENDES are subject to their own terms of use. This repository does not redistribute the original datasets. Derived tables and figures, if any, will be released under terms compatible with those of the source data.

---

## Citation

If you use this repository, its code, or its experimental protocol, please cite:

```bibtex
@mastersthesis{varillas2026ensemble,
  author  = {Varillas Cosquillo, Roberto Alonso},
  title   = {Desempeño de modelos de Ensemble Learning en la clasificación de niveles de obesidad: BRFSS 2024 y ENDES Perú},
  school  = {Universidad Nacional Mayor de San Marcos},
  year    = {2026},
  type    = {Tesis de maestría},
  address = {Lima, Perú}
}
```

**Author:** Roberto Alonso Varillas Cosquillo  
**Advisor:** Mg. Luis Bravo Roldan  
**Faculty:** Facultad de Sistemas e Informática — Unidad de Posgrado, UNMSM
