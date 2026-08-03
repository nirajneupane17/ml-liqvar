# Data — `mllivar_panel.csv`

Archived, frozen data panel used to reproduce every table and figure in the paper. Running `src/mllivar_replication.py` against this file (the default) reproduces the reported results exactly.

## Format

A long (tidy) panel: one row per `(ticker, Date)`.

| Column | Type | Description |
|---|---|---|
| `ticker` | string | S&P 500 constituent symbol (one of the 8 basket names) |
| `Date` | date (YYYY-MM-DD) | Trading date |
| `return` | float | Daily **log return** of the split/dividend-adjusted close |
| `spread` | float | Daily **relative bid–ask spread**, Corwin–Schultz (2012) high–low estimator (fraction; ×10⁴ for basis points) |
| `vix` | float | CBOE Volatility Index (VIX) close for that date |

## Coverage

- **Basket (8 names, liquidity-stratified):** AAPL, MSFT, JPM, XOM, KO, F, MOS, NWL
- **Period:** 2018-01-03 to 2024-12-30
- **Observations:** 1,759 rows per name
- **Source:** Yahoo Finance (via the `yfinance` interface); VIX is `^VIX`

## Regeneration

The panel can be regenerated from source by setting `LOAD_FROM_PANEL = False`
and `SAVE_PANEL = True` in `src/mllivar_replication.py`, which re-downloads the
basket live and rewrites this file. The archived copy is provided so that
results are reproducible offline and independent of future data revisions.

## ⚠️ Liquidity proxy — known limitation

The Corwin–Schultz high–low estimator conflates volatility with spread and
**materially overstates** the spread of hyper-liquid names (it assigns ≈42 bp
to AAPL, whose true quoted spread is on the order of 1 bp). The liquidity
dimension of the tests is therefore a **noisy proxy**. TAQ effective spreads
are required before any liquidity conclusion is submission-grade for a
peer-reviewed venue. This limitation is stated in the paper (Remark 1).
