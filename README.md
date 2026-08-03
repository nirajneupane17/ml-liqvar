# ML-LiqVaR

### A Liquidity- and Regime-Aware, Extreme-Value-Calibrated Machine Learning Framework for Value-at-Risk

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Reproducible Research](https://img.shields.io/badge/Reproducible-Yes-brightgreen.svg)](#reproducing-the-results)
[![Model Risk: SR 26-2](https://img.shields.io/badge/Model%20Risk-SR%2026--2-lightgrey.svg)](#regulatory-relevance)

---

## Overview

**ML-LiqVaR** is a fully reproducible hybrid **99% one-day-ahead Value-at-Risk (VaR)** framework developed for US equity markets. The model combines:

- **GARCH(1,1)-t** volatility forecasting
- **Peaks-over-Threshold Extreme Value Theory** (POT-GPD) tail calibration
- **Gradient Boosting Quantile Regression**
- **Liquidity information** (Corwin–Schultz high–low bid–ask spread proxy)
- **Market-regime information** (VIX)

Unlike conventional VaR models, ML-LiqVaR conditions its tail forecasts on both **market liquidity** and **market regime**, while retaining a transparent econometric foundation. At blend weight `w = 0` it nests the conditional **GARCH-EVT** estimator of McNeil & Frey (2000) exactly, so the gradient-boosted term is the only incremental, feature-driven component.

---

## Methodology

ML-LiqVaR is a fixed **50/50 blend** of a machine-learning quantile and a conditional-EVT VaR:

```
              Returns + Liquidity (spread) + VIX (regime)
                               │
              ┌────────────────┴────────────────┐
              ▼                                  ▼
     GARCH(1,1)-t Volatility            Feature Engineering
              │                          (lags, RV, momentum,
              ▼                           spread, VIX, interactions)
     EVT (POT-GPD) Tail                          │
              │                                  ▼
              │                     Gradient Boosting Quantile
              │                                  │
              └────────────────┬─────────────────┘
                               ▼
                     Fixed 50/50 Blend  (w = 0.5)
                               │
                               ▼
                     99% One-Day-Ahead VaR
```

**Estimation protocol**

| Setting | Value |
|---|---|
| Rolling estimation window | **750 trading days** |
| Re-estimation frequency | **every 63 trading days** |
| Forecast horizon | **1 day ahead** |
| Confidence level | **99% VaR** (τ = 0.01) |
| Blend weight | **w = 0.5**, fixed a priori (not tuned in-sample) |

All features are strictly lagged or contemporaneously observable at forecast time — no test-period information enters estimation.

---

## Empirical Results

Out-of-sample evaluation on **8 liquidity-stratified S&P 500 constituents (2018–2024)**,
**8,072 out-of-sample daily observations**.

| Model | Exceptions | Kupiec p | Pinball Loss (bp) | Rank |
|---|---:|---:|---:|---:|
| Historical Simulation | 105 | 0.0094 | 7.538 | 5 |
| EWMA (RiskMetrics) | 154 | 0.0000 | 7.454 | 4 |
| Filtered Historical Simulation | 68 | 0.1436 | 7.158 | 3 |
| GARCH-EVT | 64 | 0.0523 | 7.127 | 2 |
| **ML-LiqVaR** | **84** | **0.7155** | **7.000** | **1** |

*Expected exceptions = 0.01 × 8,072 = 80.7. Kupiec p is the unconditional-coverage (POF) p-value. Pinball loss is the mean check loss at τ = 0.01, in basis points.*

### Key findings

- **Closest calibration** to the nominal 99% coverage level (84 vs 80.7 expected) — the only model not rejected with a comfortable margin.
- **Lowest average pinball loss** among all five models.
- **Competitive with GARCH-EVT**, but the improvement is **not statistically significant** (Diebold–Mariano stat = −1.81, p = 0.070).
- The **pre-registered turbulent × illiquid hypothesis (H2) is not supported** (Δ = −0.015 bp, p = 0.932).
- A nominally significant calm × illiquid effect does **not** support H2 and is reported **only as exploratory** (it occurs in the opposite volatility regime from the one hypothesized).
- All results are **fully reproducible** from the archived panel and the fixed random seed.

> This repository reports pre-registered, exploratory, and null results transparently, without post-hoc reframing. A well-calibrated, honestly-bounded, replicable result is the intended contribution.

---

## Repository Structure

```
ml-liqvar/
│
├── paper/
│   ├── ML-LiqVaR.pdf
│   └── ML-LiqVaR.docx
│
├── src/
│   └── mllivar_replication.py       # end-to-end replication script
│
├── notebooks/
│   └── mllivar_code.ipynb           # same code as a notebook
│
├── data/
│   ├── mllivar_panel.csv            # archived, frozen data panel
│   └── README.md                    # data dictionary & provenance
│
├── figures/                         # generated figures (output)
├── results/                         # generated tables/logs (output)
│
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Reproducing the Results

**1. Clone the repository**

```bash
git clone https://github.com/nirajneupane17/ml-liqvar.git
cd ml-liqvar
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run**

```bash
python src/mllivar_replication.py
```

By default the script loads the **archived data panel** (`data/mllivar_panel.csv`) and runs entirely offline with a fixed random seed, reproducing Table 1 (pooled backtest) and Table 2 (regime decomposition) of the paper. To re-download the basket live from Yahoo Finance instead, set `LOAD_FROM_PANEL = False` at the top of the script.

*Runtime: the rolling GARCH re-estimation across 8 names takes several minutes on a typical laptop.*

---

## Data

The archived panel covers 8 constituents (AAPL, MSFT, JPM, XOM, KO, F, MOS, NWL) at daily frequency, 2018-01-03 to 2024-12-30, sourced from Yahoo Finance. Returns are log returns of split/dividend-adjusted closes; the daily relative bid–ask spread is estimated with the Corwin–Schultz (2012) high–low estimator; VIX is the market volatility index. See [`data/README.md`](data/README.md) for the full data dictionary and a note on the known limitations of the high–low spread proxy.

---

## Regulatory Relevance

ML-LiqVaR is a quantitative risk-measurement model and therefore falls within the scope of the US interagency model-risk guidance **SR 26-2** (issued 17 April 2026 by the Federal Reserve, OCC, and FDIC, superseding SR 11-7). The design supports its expectations: conditional GARCH-EVT serves as a native challenger benchmark (the `w = 0` restriction), the walk-forward backtests provide ongoing outcomes analysis, and the planned SHAP layer supplies the interpretability record a validator requires.

---

## Working Paper

**ML-LiqVaR: A Liquidity- and Regime-Aware, Extreme-Value-Calibrated Gradient-Boosting Value-at-Risk Model for US Equity Markets**

Author: **Niraj Neupane, CA (ICAI)**
MS in Financial Economics, University of Wisconsin–Madison
Working Paper (2026). See [`paper/ML-LiqVaR.pdf`](paper/ML-LiqVaR.pdf).

---

## Citation

If you use this repository or the working paper, please cite:

> Neupane, N. (2026). *ML-LiqVaR: A Liquidity- and Regime-Aware, Extreme-Value-Calibrated Gradient-Boosting Value-at-Risk Model for US Equity Markets.* Working Paper.

A machine-readable [`CITATION.cff`](CITATION.cff) is included.

---

## License

Released under the **MIT License**. See [`LICENSE`](LICENSE).

---

## Contact

**Niraj Neupane**
Email: nirajneupane17@gmail.com
ORCID: [0009-0003-7026-7026](https://orcid.org/0009-0003-7026-7026)
