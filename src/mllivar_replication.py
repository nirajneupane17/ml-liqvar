"""
============================================================================
ML-LiqVaR — replication script (readable version)
============================================================================
Downloads a basket of US equities, builds features, and compares five
one-day-ahead 99% Value-at-Risk models out-of-sample. Reproduces Table 1
(pooled backtest) and Table 2 (regime decomposition) of the paper.

Run:
    pip install yfinance arch scikit-learn scipy pandas numpy
    python mllivar_replication_readable.py

Note on data: this script IS the data source. It pulls prices live from
Yahoo Finance; there is no separate dataset file. If you want the exact
numbers frozen, set SAVE_PANEL = True to write the downloaded data to CSV.
============================================================================
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import genpareto, norm
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ALPHA = 0.99            # VaR confidence level
TAU = 1 - ALPHA         # tail probability (quantile level), = 0.01
TRAIN_WINDOW = 750      # rolling estimation window (trading days)
REFIT_EVERY = 63        # re-estimate GARCH / ML roughly quarterly
START, END = "2018-01-01", "2024-12-31"
RANDOM_SEED = 42        # fixed seed for the gradient booster => exact replication

# --- data handling ---
# By default the script loads the ARCHIVED panel shipped with the repo
# (data/mllivar_panel.csv). This reproduces every number and figure in the
# paper exactly, offline, with no dependency on live Yahoo Finance data.
# Set LOAD_FROM_PANEL = False to re-download the basket live instead.
LOAD_FROM_PANEL = True                    # load data/mllivar_panel.csv (exact replication)

# Repo-relative paths (resolve relative to this file, so the script runs from
# anywhere after `git clone`). No machine-specific absolute paths.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "data")
PANEL_FILENAME = "mllivar_panel.csv"
PANEL_PATH = os.path.join(OUTPUT_DIR, PANEL_FILENAME)

SAVE_PANEL = False                        # when downloading live, also save the panel to CSV
DOWNLOAD_ONLY = False                     # True = just download+save, skip the model run

# Liquidity-stratified basket: liquid mega-caps -> progressively thinner names.
BASKET = ["AAPL", "MSFT", "JPM", "XOM", "KO", "F", "MOS", "NWL"]


# ----------------------------------------------------------------------------
# 1. Liquidity proxy — Corwin & Schultz (2012) high-low spread estimator
# ----------------------------------------------------------------------------
# We have no intraday quotes, so we estimate a daily relative bid-ask spread
# from consecutive-day highs and lows. NOTE: this overstates the spread of
# very liquid names (it conflates volatility with spread); use TAQ effective
# spreads for a submission-grade liquidity analysis.
CS_CONSTANT = 3 - 2 * np.sqrt(2)   # the (3 - 2*sqrt(2)) term in the estimator


def corwin_schultz_spread(high, low, smoothing_window=21):
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    n = high.size
    spread = np.full(n, np.nan)

    single_day_range = np.log(high / low) ** 2

    for t in range(n - 1):
        # beta: sum of the two single-day squared log-ranges
        beta = single_day_range[t] + single_day_range[t + 1]
        # gamma: squared log-range over the combined two-day window
        two_day_high = max(high[t], high[t + 1])
        two_day_low = min(low[t], low[t + 1])
        gamma = np.log(two_day_high / two_day_low) ** 2

        alpha = ((np.sqrt(2 * beta) - np.sqrt(beta)) / CS_CONSTANT
                 - np.sqrt(gamma / CS_CONSTANT))
        estimate = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))

        # negative estimates are set to zero (standard practice)
        spread[t + 1] = max(estimate, 0.0)

    spread = pd.Series(spread)
    spread.iloc[0] = spread.iloc[1]                     # backfill the first day
    # smooth to damp estimator noise, return as a plain array
    return spread.rolling(smoothing_window, min_periods=1).mean().to_numpy()


# ----------------------------------------------------------------------------
# 2. Data download
# ----------------------------------------------------------------------------
def download_ticker(ticker):
    import yfinance as yf
    prices = yf.download(ticker, start=START, end=END,
                         auto_adjust=False, progress=False)
    # newer yfinance returns multi-index columns; flatten them
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)
    return prices


def load_panel_from_csv(path=PANEL_PATH):
    """Rebuild {ticker: DataFrame[return, spread, vix]} from the archived panel.

    The archived CSV is a long panel with columns [ticker, Date, return,
    spread, vix]. Using it reproduces the paper's numbers exactly, offline.
    """
    long_panel = pd.read_csv(path, parse_dates=["Date"])
    panel = {}
    for ticker, group in long_panel.groupby("ticker"):
        frame = group.set_index("Date")[["return", "spread", "vix"]].copy()
        frame = frame.dropna(subset=["return"])
        panel[ticker] = frame
        print(f"  {ticker:5s} {len(frame):>5} rows   "
              f"mean spread ~ {frame['spread'].mean() * 1e4:5.1f} bps")
    return panel


def load_basket():
    """Return {ticker: DataFrame[return, spread, vix]} for the whole basket."""
    vix = download_ticker("^VIX")["Close"]
    panel = {}

    for ticker in BASKET:
        prices = download_ticker(ticker)
        if prices.empty:
            print(f"  {ticker}: no data, skipping")
            continue

        frame = pd.DataFrame(index=prices.index)
        frame["return"] = np.log(prices["Adj Close"]).diff()          # daily log return
        frame["spread"] = corwin_schultz_spread(prices["High"], prices["Low"])
        frame["vix"] = vix.reindex(prices.index).values
        frame = frame.dropna(subset=["return"])

        panel[ticker] = frame
        print(f"  {ticker:5s} {len(frame):>5} rows   "
              f"mean spread ~ {frame['spread'].mean() * 1e4:5.1f} bps")

    return panel


# ----------------------------------------------------------------------------
# 3. Feature engineering  (everything strictly lagged -> no look-ahead)
# ----------------------------------------------------------------------------
def build_features(frame):
    r = frame["return"]
    features = pd.DataFrame({
        "return_lag1":     r.shift(1),
        "abs_return_lag1": r.shift(1).abs(),
        "realized_vol_5":  r.rolling(5).std().shift(1),
        "realized_vol_21": r.rolling(21).std().shift(1),
        "realized_vol_63": r.rolling(63).std().shift(1),
        "momentum_21":     r.rolling(21).sum().shift(1),
        "vix_lag1":        frame["vix"].shift(1),
        "spread_lag1":     frame["spread"].shift(1),
    })
    return features.bfill()


# ----------------------------------------------------------------------------
# 4. Model components — GARCH(1,1)-t filter and conditional EVT tail
# ----------------------------------------------------------------------------
def fit_garch(returns_window):
    """Estimate GARCH(1,1)-t on a window; return (mu, omega, alpha1, beta1)."""
    from arch import arch_model
    model = arch_model(returns_window * 100, mean="Constant",
                       vol="GARCH", p=1, q=1, dist="t")
    params = model.fit(disp="off").params
    return params["mu"], params["omega"], params["alpha[1]"], params["beta[1]"]


def garch_one_step(returns_window, params):
    """Propagate the GARCH recursion; return next-day vol and standardized resids."""
    mu, omega, alpha1, beta1 = params
    residuals = returns_window * 100 - mu           # arch works in percent
    n = residuals.size
    variance = np.empty(n)

    persistent = alpha1 + beta1 < 1
    variance[0] = omega / (1 - alpha1 - beta1) if persistent else np.var(returns_window * 100)
    for i in range(1, n):
        variance[i] = omega + alpha1 * residuals[i - 1] ** 2 + beta1 * variance[i - 1]

    standardized_residuals = residuals / np.sqrt(variance)
    next_variance = omega + alpha1 * residuals[-1] ** 2 + beta1 * variance[-1]
    next_volatility = np.sqrt(next_variance) / 100   # back to decimal returns
    return next_volatility, standardized_residuals


def evt_tail_quantile(standardized_losses, alpha=ALPHA, threshold_pct=0.95):
    """Conditional EVT (McNeil-Frey): GPD peaks-over-threshold tail quantile."""
    threshold = np.quantile(standardized_losses, threshold_pct)
    exceedances = standardized_losses[standardized_losses > threshold] - threshold
    if exceedances.size < 10:
        return np.nan

    xi, _, beta = genpareto.fit(exceedances, floc=0)   # shape, (loc=0), scale
    ratio = (standardized_losses.size / exceedances.size) * (1 - alpha)

    if abs(xi) < 1e-8:                                  # xi -> 0 exponential limit
        return threshold - beta * np.log(ratio)
    return threshold + (beta / xi) * (ratio ** (-xi) - 1)


# ----------------------------------------------------------------------------
# 5. The five VaR models, walk-forward for one name
# ----------------------------------------------------------------------------
def compute_var_forecasts(frame):
    """One-day-ahead VaR for every model, per day, out-of-sample."""
    returns = frame["return"].to_numpy()
    features = build_features(frame).to_numpy()
    spread_lag = frame["spread"].shift(1).bfill().to_numpy()
    vix_lag = frame["vix"].shift(1).bfill().to_numpy()
    n = returns.size

    model_names = ["HS", "EWMA", "GARCH-EVT", "FHS", "ML-LiqVaR"]
    var = {name: np.full(n, np.nan) for name in model_names}

    garch_params = None
    evt_quantile = np.nan
    fhs_quantile = np.nan
    boosted_model = None
    ewma_var = np.var(returns[:TRAIN_WINDOW])

    for t in range(TRAIN_WINDOW, n):
        window = returns[t - TRAIN_WINDOW:t]

        # --- periodic re-estimation (GARCH, EVT tail, FHS quantile, ML model) ---
        if (t - TRAIN_WINDOW) % REFIT_EVERY == 0:
            try:
                garch_params = fit_garch(window)
            except Exception:                            # fallback if MLE fails
                garch_params = (0.0, np.var(window * 100) * 0.05, 0.08, 0.90)

            _, resid = garch_one_step(window, garch_params)
            evt_quantile = evt_tail_quantile(-resid)     # loss tail = upper tail of -resid
            fhs_quantile = np.quantile(resid, TAU)

            boosted_model = GradientBoostingRegressor(
                loss="quantile", alpha=TAU, n_estimators=150,
                max_depth=3, learning_rate=0.05, subsample=0.8,
                random_state=RANDOM_SEED,   # fixed seed => exact, deterministic replication
            ).fit(features[t - TRAIN_WINDOW:t], returns[t - TRAIN_WINDOW:t])

        conditional_vol, _ = garch_one_step(window, garch_params)

        # 1) Historical simulation: empirical 250-day quantile
        var["HS"][t] = -np.quantile(returns[t - 250:t], TAU)

        # 2) EWMA (RiskMetrics, lambda = 0.94), normal quantile
        ewma_var = 0.94 * ewma_var + 0.06 * returns[t - 1] ** 2
        var["EWMA"][t] = -norm.ppf(TAU) * np.sqrt(ewma_var)

        # 3) GARCH-EVT (McNeil-Frey)
        var["GARCH-EVT"][t] = conditional_vol * evt_quantile if np.isfinite(evt_quantile) else np.nan

        # 4) Filtered historical simulation
        var["FHS"][t] = -conditional_vol * fhs_quantile

        # 5) ML-LiqVaR: 50/50 blend of the ML quantile and the EVT tail (Eq. 6)
        ml_quantile = -boosted_model.predict(features[t:t + 1])[0]
        evt_var = conditional_vol * evt_quantile if np.isfinite(evt_quantile) else ml_quantile
        var["ML-LiqVaR"][t] = 0.5 * ml_quantile + 0.5 * evt_var

    return {"returns": returns, "spread_lag": spread_lag, "vix_lag": vix_lag, "var": var}


# ----------------------------------------------------------------------------
# 6. Backtests
# ----------------------------------------------------------------------------
def exceptions(returns, var):
    """A VaR 'exception' occurs when the realized loss exceeds the VaR."""
    return (returns < -var).astype(int)


def kupiec_test(returns, var, alpha=ALPHA):
    """Kupiec proportion-of-failures (unconditional coverage) test."""
    hits = exceptions(returns, var)
    n = hits.size
    observed = int(hits.sum())
    expected_prob = 1 - alpha

    if observed in (0, n):
        return observed, n * expected_prob, 1.0

    observed_prob = observed / n
    lr = -2 * (
        (n - observed) * np.log(1 - expected_prob) + observed * np.log(expected_prob)
        - (n - observed) * np.log(1 - observed_prob) - observed * np.log(observed_prob)
    )
    p_value = 1 - stats.chi2.cdf(lr, df=1)
    return observed, n * expected_prob, p_value


def pinball_loss(returns, var, alpha=ALPHA):
    """Per-day quantile (check) loss; lower is a better quantile forecast."""
    forecast_quantile = -var
    error = returns - forecast_quantile
    tau = 1 - alpha
    return np.where(error >= 0, tau * error, (tau - 1) * error)


def diebold_mariano(returns, var_a, var_b, alpha=ALPHA):
    """Test of equal predictive accuracy (pinball loss). Negative stat => A better."""
    loss_diff = pinball_loss(returns, var_a, alpha) - pinball_loss(returns, var_b, alpha)
    n = loss_diff.size
    if n < 10:
        return np.nan, np.nan

    mean_diff = loss_diff.mean()
    lag = max(1, int(n ** (1 / 3)))
    long_run_var = np.var(loss_diff)
    for k in range(1, lag + 1):                          # Newey-West correction
        weight = 1 - k / (lag + 1)
        long_run_var += 2 * weight * np.mean(
            (loss_diff[k:] - mean_diff) * (loss_diff[:-k] - mean_diff))

    statistic = mean_diff / np.sqrt(long_run_var / n) if long_run_var > 0 else np.nan
    p_value = 2 * (1 - stats.norm.cdf(abs(statistic)))
    return statistic, p_value


# ----------------------------------------------------------------------------
# 7. Run everything: pool across names, print Table 1 and Table 2
# ----------------------------------------------------------------------------
def main():
    if LOAD_FROM_PANEL:
        print(f"Loading archived panel: {PANEL_PATH}")
        panel = load_panel_from_csv()
    else:
        print("Downloading basket live from Yahoo Finance...")
        panel = load_basket()

        if SAVE_PANEL:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            # long panel: (ticker, date) rows with return, spread, vix
            pd.concat(panel, names=["ticker"]).to_csv(PANEL_PATH)
            print(f"Saved downloaded data to: {PANEL_PATH}")

        if DOWNLOAD_ONLY:
            print("DOWNLOAD_ONLY is True — data saved, skipping the model run.")
            return

    model_names = ["HS", "EWMA", "GARCH-EVT", "FHS", "ML-LiqVaR"]
    pooled_returns, pooled_spread, pooled_vix = [], [], []
    pooled_var = {name: [] for name in model_names}

    for ticker, frame in panel.items():
        print(f"  running {ticker} ...")
        result = compute_var_forecasts(frame)

        # keep only days where the two conditional models produced a forecast
        valid = (~np.isnan(result["var"]["GARCH-EVT"])
                 & ~np.isnan(result["var"]["ML-LiqVaR"]))
        pooled_returns.append(result["returns"][valid])
        pooled_spread.append(result["spread_lag"][valid])
        pooled_vix.append(result["vix_lag"][valid])
        for name in model_names:
            pooled_var[name].append(result["var"][name][valid])

    returns = np.concatenate(pooled_returns)
    spread = np.concatenate(pooled_spread)
    vix = np.concatenate(pooled_vix)
    var = {name: np.concatenate(v) for name, v in pooled_var.items()}

    # ---- Table 1: pooled backtest ----
    print(f"\n== Table 1. Pooled 99% VaR backtest — {returns.size} obs, {len(panel)} names ==")
    print(f"{'Model':<12}{'Exceptions':>11}{'Expected':>10}{'Kupiec p':>10}{'Loss (bp)':>11}")
    average_loss = {}
    for name in model_names:
        observed, expected, p_value = kupiec_test(returns, var[name])
        loss = pinball_loss(returns, var[name]).mean() * 1e4
        average_loss[name] = loss
        print(f"{name:<12}{observed:>11}{expected:>10.1f}{p_value:>10.4f}{loss:>11.3f}")

    ranking = sorted(average_loss, key=average_loss.get)
    print("Ranking (best to worst loss):", " < ".join(ranking))

    best_competitor = next(name for name in ranking if name != "ML-LiqVaR")
    stat, p_value = diebold_mariano(returns, var["ML-LiqVaR"], var[best_competitor])
    print(f"Diebold-Mariano  ML-LiqVaR vs {best_competitor}:  "
          f"stat={stat:+.2f}, p={p_value:.3f}")

    # ---- Table 2: H2 regime decomposition ----
    print("\n== Table 2. H2 — (GARCH-EVT loss - ML-LiqVaR loss) by regime, bp ==")
    print("   (positive => ML-LiqVaR better; pre-registered threshold p<0.0125)")
    illiquid = spread > np.median(spread)
    turbulent = vix > np.median(vix)
    loss_gap = pinball_loss(returns, var["GARCH-EVT"]) - pinball_loss(returns, var["ML-LiqVaR"])

    for is_turbulent, vol_label in [(False, "calm"), (True, "turbulent")]:
        for is_illiquid, liq_label in [(False, "liquid"), (True, "illiquid")]:
            cell = (turbulent == is_turbulent) & (illiquid == is_illiquid)
            if cell.sum() < 20:
                continue
            _, p_value = diebold_mariano(returns[cell], var["GARCH-EVT"][cell], var["ML-LiqVaR"][cell])
            print(f"  {vol_label:<9} x {liq_label:<9}: n={cell.sum():>4}  "
                  f"gap={loss_gap[cell].mean() * 1e4:+.3f} bp   DM p={p_value:.3f}")


if __name__ == "__main__":
    main()