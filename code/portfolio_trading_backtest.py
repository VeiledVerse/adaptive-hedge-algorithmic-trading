"""
================================================================================
  Adaptive Hedge
  Machine Learning (Nicolò Cesa-Bianchi)
  University of Milan, A.Y. 2025/26

  Lets AdaHedge trade: it spreads money over 36 simple trading rules on nine US
  sector funds, and is compared with six other strategies.

  Design philosophy:
    • Experts are traders: they take positions, they don't forecast prices.
    • Each expert e = (strategy × asset) outputs a continuous position
      signal s_t^e in [-1, 1] representing long/short exposure.
    • Daily trading return: tradingReturn_t^e = s_t^e · r_t^{asset(e)}.
    • The loss is l = (R_max - ret)/(2R_max), so the expert with the lowest
      total loss is the one with the highest total return.
    • The Hedge/AdaHedge functions come from adahedge.py, unchanged.

  Key design notes:
    • The nine funds' prices from December 1998 on. 1999-2018 is only used to
      set scales; trading runs from January 2019 to June 2026.
    • tanh signal transform, rescaled every 252 days from past data only.
    • R_max, the size of a "big day" in the loss mapping, is the 99.5th
      percentile of |return| before 2019, and never changes after that.
      The percentile keeps a single crash day from squeezing the losses of
      all other days toward 0.5.
    • Transaction costs are charged on NET position changes, and the learner
      never sees them (see the design note in SECTION 6).
    • Sharpe ratios use a risk-free rate of 0. A higher one would lower them
      all, but not equally: by rate / volatility, so the calmest strategies
      lose most.

  Reference:
    • "Adaptive Hedge" — van Erven et al., NeurIPS 2011.
    • "Prediction, Learning, and Games" — Nicolò Cesa-Bianchi & Gábor Lugosi, 2006.
================================================================================
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
# ── Import Phase 1 algorithm runners ─────────────────────────────────────────
from adahedge import (
    run_hedge_fixed_learning_rate,
    run_adahedge_algorithm,
    compute_adahedge_regret_limit,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 0 — CONFIGURATION CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

PHASE2_RANDOM_SEED = 777
numpy_rng_phase2   = np.random.default_rng(PHASE2_RANDOM_SEED)

# ── Directory paths ────────────────────────────────────────────────────────────
_SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.dirname(_SCRIPT_DIR)
PLOTS_DIR     = os.path.join(PROJECT_ROOT, "figures")
DATASETS_DIR  = os.path.join(PROJECT_ROOT, "data")
REPORTS_DIR   = os.path.join(PROJECT_ROOT, "reports")
for _directory in (PLOTS_DIR, DATASETS_DIR, REPORTS_DIR):
    os.makedirs(_directory, exist_ok=True)

# ── Asset universe: 9 US Sector SPDR ETFs ─────────────────────────────────────
SECTOR_ETF_TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLI", "XLP", "XLU", "XLB"]
SECTOR_ETF_DISPLAY_NAMES = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLV": "Healthcare",
    "XLY": "Cons. Discretionary",
    "XLI": "Industrials",
    "XLP": "Cons. Staples",
    "XLU": "Utilities",
    "XLB": "Materials",
}
NUMBER_OF_ASSETS_IN_BASKET = len(SECTOR_ETF_TICKERS)   # 9

# ── Trading strategy types ─────────────────────────────────────────────────────
STRATEGY_MOMENTUM   = "Momentum_20d"
STRATEGY_MEANREV    = "MeanRev_20d"
STRATEGY_CROSSOVER  = "Trend_SMA10_50"
STRATEGY_BREAKOUT   = "Breakout_20d"
ALL_STRATEGY_TYPES  = [STRATEGY_MOMENTUM, STRATEGY_MEANREV, STRATEGY_CROSSOVER, STRATEGY_BREAKOUT]
NUMBER_OF_STRATEGY_TYPES = len(ALL_STRATEGY_TYPES)    # 4

# Total experts = strategies × assets = 4 × 9 = 36
TOTAL_NUMBER_OF_EXPERTS = NUMBER_OF_STRATEGY_TYPES * NUMBER_OF_ASSETS_IN_BASKET

# For each expert: its name, its fund and its strategy.
expert_label_list             = []
expert_asset_index_list       = []
expert_strategy_index_list    = []
for _strategy_idx, _strategy_name in enumerate(ALL_STRATEGY_TYPES):
    for _asset_idx, _ticker in enumerate(SECTOR_ETF_TICKERS):
        expert_label_list.append(f"{_strategy_name}|{_ticker}")
        expert_asset_index_list.append(_asset_idx)
        expert_strategy_index_list.append(_strategy_idx)

EXPERT_LABEL_ARRAY            = np.array(expert_label_list)
EXPERT_ASSET_INDEX_ARRAY      = np.array(expert_asset_index_list,    dtype=int)
EXPERT_STRATEGY_INDEX_ARRAY   = np.array(expert_strategy_index_list, dtype=int)

# ── Data date range ────────────────────────────────────────────────────────────
# The nine funds started trading on 22 December 1998. Everything before 2019 is
# only used to set scales. The backtest trades from TRADING_START_DATE on.
DATA_DOWNLOAD_START_DATE = "1998-12-01"
TRADING_START_DATE       = "2019-01-01"
DATA_DOWNLOAD_END_DATE   = "2026-06-30"

# ── Signal calibration ─────────────────────────────────────────────────────────
# The first 252 trading days (1999) are a warm-up to learn how large each
# indicator usually is. After that the scales are recomputed every 252 days from
# all past data, so they follow volatile years like 2008 or 2020 without ever
# using a future price.
BURN_IN_NUMBER_OF_TRADING_DAYS      = 252
CALIBRATION_UPDATE_INTERVAL_IN_DAYS = 252

# ── Transaction cost configuration ────────────────────────────────────────────
# 10 basis points (0.1%) of the amount traded. The sweep repeats the backtest at
# 0, 5, 10 and 25, to show how much of the result is costs.
TRANSACTION_COST_BASE_COEFFICIENT = 0.001
TRANSACTION_COST_SWEEP_LEVELS     = [0.0, 0.0005, 0.001, 0.0025]   # {0, 5, 10, 25 bp}

# ── Loss mapping R_max ─────────────────────────────────────────────────────────
# R_max says how large a "big day" is. A learner in January 2019 could only know
# that from earlier years, so it comes from 1999-2018 and stays fixed.
# The 99.5th percentile instead of the maximum: one crash day would push all
# other losses close to 0.5, and AdaHedge could hardly tell experts apart.
RETURN_BOUND_CLIPPING_PERCENTILE = 99.5

# ── Portfolio initialisation ───────────────────────────────────────────────────
# Dollars.
INITIAL_PORTFOLIO_WEALTH_DOLLARS = 1000.0

# ── Rolling Sharpe window ──────────────────────────────────────────────────────
# About 3 months.
ROLLING_SHARPE_WINDOW_SIZE_IN_DAYS = 60

# ── Risk-free rate for Sharpe ──────────────────────────────────────────────────
# Assumed to be 0, to keep it simple. A higher rate lowers each Sharpe ratio by
# rate / volatility, so by more for calm strategies.
ANNUAL_RISK_FREE_RATE = 0.0
DAILY_RISK_FREE_RATE  = ANNUAL_RISK_FREE_RATE / 252.0

TRADING_DAYS_PER_YEAR = 252


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — DARK-THEME STYLE
# ══════════════════════════════════════════════════════════════════════════════

_BG    = "#0A0A14"
_PANEL = "#0F0F1F"
_SPINE = "#252540"
_GRID  = "#1A1A30"
_LABEL = "#D0D0EE"
_TITLE = "#EEEEFF"

plt.rcParams.update({
    "figure.facecolor":  _BG,    "axes.facecolor":    _PANEL,
    "axes.edgecolor":    _SPINE, "axes.labelcolor":   _LABEL,
    "axes.titlecolor":   _TITLE, "text.color":        _LABEL,
    "xtick.color":       _LABEL, "ytick.color":       _LABEL,
    "xtick.direction":   "out",  "ytick.direction":   "out",
    "grid.color":        _GRID,  "grid.linestyle":    "-",
    "grid.alpha":        1.0,    "grid.linewidth":    0.6,
    "legend.facecolor":  _BG,    "legend.edgecolor":  _SPINE,
    "legend.labelcolor": _LABEL, "legend.framealpha": 0.90,
    "font.family":       "sans-serif", "font.size":   10,
    "axes.titlesize":    12,     "axes.labelsize":    10,
    "axes.titlepad":     10,     "lines.linewidth":   1.8,
    "lines.antialiased": True,   "figure.dpi":        150,
    "savefig.dpi":       150,    "savefig.facecolor": _BG,
})

# ── Benchmark colour palette ───────────────────────────────────────────────────
COLOR_ADAHEDGE        = "#F72585"    # Hot magenta   — the one to follow
COLOR_BUYHOLD_EW      = "#06D6A0"    # Emerald teal  — passive baseline
COLOR_BEST_EXPERT     = "#FFD166"    # Golden yellow — known only afterwards
COLOR_UNIFORM_CRP     = "#4CC9F0"    # Icy cyan      — equal-weight reference
COLOR_HEDGE_CONSERV   = "#B5E48C"    # Sage green    — eta=0.05 (very conservative)
COLOR_HEDGE_MODERATE  = "#FF9F1C"    # Warm amber    — eta=0.5
COLOR_HEDGE_WORST     = "#4361EE"    # Indigo        — worst-case optimal eta
COLOR_THEORETICAL     = "#666680"    # Muted grey    — theory bound reference

BENCHMARK_COLOR_MAP = {
    "AdaHedge (phi=2)":        COLOR_ADAHEDGE,
    "Buy-and-Hold EW":         COLOR_BUYHOLD_EW,
    "Best Expert (Hindsight)": COLOR_BEST_EXPERT,
    "Equal Weight (all 36)":   COLOR_UNIFORM_CRP,
    "Hedge eta=0.05":          COLOR_HEDGE_CONSERV,
    "Hedge eta=0.5":           COLOR_HEDGE_MODERATE,
    "Hedge eta=eta*(T)":       COLOR_HEDGE_WORST,
}


def _apply_dark_axis_styling(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent dark-theme styling to a matplotlib axis."""
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(0.8)
    ax.grid(True, which="major", linewidth=0.6)
    ax.tick_params(axis="both", which="major", length=4, width=0.8, pad=4)


def _save_plot_to_directory(figure_handle, filename_without_extension: str) -> None:
    """Save figure to figures/ and close the handle."""
    full_output_path = os.path.join(PLOTS_DIR, filename_without_extension + ".png")
    figure_handle.savefig(full_output_path, bbox_inches="tight")
    plt.close(figure_handle)
    print(f"  [SAVED] {full_output_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — DATA ACQUISITION
# ══════════════════════════════════════════════════════════════════════════════

def _covers_calibration_years(price_dataframe: pd.DataFrame) -> bool:
    """True if the prices start in the first month asked for, not years later."""
    latest_accepted_start = pd.Timestamp(DATA_DOWNLOAD_START_DATE) + pd.Timedelta(days=31)
    return len(price_dataframe) > 0 and price_dataframe.index[0] <= latest_accepted_start


def download_or_load_etf_adjusted_close_prices() -> tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Download daily adjusted-close prices for all 9 sector ETFs via yfinance.
    Caches the result to data/etf-daily-prices.csv to avoid re-downloading
    on subsequent runs.  The cache is used if it has all 9 tickers and starts in
    1998. An older cache that starts in 2019 is downloaded again.

    Args:
        None (uses global constants DATA_DOWNLOAD_START_DATE, DATA_DOWNLOAD_END_DATE,
              SECTOR_ETF_TICKERS).

    Returns:
        (price_matrix, full_date_index):
            price_matrix    : shape (T+1, N_assets) float64 — adjusted close prices.
                              Row 0 = first available price; row T = final price.
            full_date_index : DatetimeIndex of length T+1 — one per price row.
    """
    cache_file_path = os.path.join(DATASETS_DIR, "etf-daily-prices.csv")

    if os.path.exists(cache_file_path):
        print(f"\n  [DATA] Loading cached prices -> {cache_file_path}")
        cached_price_dataframe = pd.read_csv(
            cache_file_path, index_col=0, parse_dates=True
        )
        all_tickers_present = all(
            ticker in cached_price_dataframe.columns for ticker in SECTOR_ETF_TICKERS
        )
        if all_tickers_present and _covers_calibration_years(cached_price_dataframe):
            ordered_price_dataframe = cached_price_dataframe[SECTOR_ETF_TICKERS]
            print(
                f"  [DATA] {len(ordered_price_dataframe)} rows | "
                f"{ordered_price_dataframe.index[0].date()} -> "
                f"{ordered_price_dataframe.index[-1].date()}"
            )
            return np.array(ordered_price_dataframe.values), pd.DatetimeIndex(ordered_price_dataframe.index)
        print("  [DATA] Cache misses a fund or the years before 2019, downloading again ...")

    print(
        f"\n  [DATA] Downloading from yfinance: {', '.join(SECTOR_ETF_TICKERS)}"
        f"\n         {DATA_DOWNLOAD_START_DATE} -> {DATA_DOWNLOAD_END_DATE}"
    )

    raw_downloaded_data = yf.download(
        tickers=SECTOR_ETF_TICKERS,
        start=DATA_DOWNLOAD_START_DATE,
        end=DATA_DOWNLOAD_END_DATE,
        auto_adjust=True,               # prices corrected for splits and dividends
        progress=False,
        threads=False,
    )

    if raw_downloaded_data is None or raw_downloaded_data.empty:
        raise ValueError(
            f"Failed to download data from yfinance for tickers: {SECTOR_ETF_TICKERS}"
        )

    # yfinance returns two header rows (field, ticker) for several tickers.
    if isinstance(raw_downloaded_data.columns, pd.MultiIndex):
        level_zero_labels = raw_downloaded_data.columns.get_level_values(0).unique().tolist()
        if "Close" in level_zero_labels:
            price_dataframe = raw_downloaded_data["Close"][SECTOR_ETF_TICKERS]
        elif "Adj Close" in level_zero_labels:
            price_dataframe = raw_downloaded_data["Adj Close"][SECTOR_ETF_TICKERS]
        else:
            raise ValueError(
                f"Cannot locate Close prices in downloaded data. "
                f"Top-level column labels: {level_zero_labels}"
            )
    else:
        # Single-ticker download (should not happen here, but handled for safety)
        price_dataframe = raw_downloaded_data[SECTOR_ETF_TICKERS]

    # If a fund has no price on a day, keep its last one.
    price_dataframe = price_dataframe.ffill()

    # Days before the last fund started have no price to keep.
    rows_before_drop = len(price_dataframe)
    price_dataframe  = price_dataframe.dropna()
    rows_dropped     = rows_before_drop - len(price_dataframe)
    if rows_dropped > 0:
        print(f"  [DATA] Dropped {rows_dropped} leading NaN row(s) after forward-fill")

    if not _covers_calibration_years(price_dataframe):
        raise ValueError(
            f"Prices start on {price_dataframe.index[0].date()}, but the scales need "
            f"them from {DATA_DOWNLOAD_START_DATE} on. Run it again: Yahoo may have "
            f"sent an incomplete answer."
        )

    price_dataframe.to_csv(cache_file_path)
    print(
        f"  [DATA] Cached -> {cache_file_path}\n"
        f"  [DATA] {len(price_dataframe)} trading days | "
        f"{price_dataframe.index[0].date()} -> {price_dataframe.index[-1].date()}"
    )

    return np.array(price_dataframe.values), pd.DatetimeIndex(price_dataframe.index)


def compute_daily_simple_returns_from_prices(
    price_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute daily simple returns from a price matrix.

    r_t^a = (P_t^a - P_{t-1}^a) / P_{t-1}^a

    Args:
        price_matrix : shape (T+1, N_assets).

    Returns:
        daily_return_matrix : shape (T, N_assets).
    """
    return (price_matrix[1:] - price_matrix[:-1]) / price_matrix[:-1]


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — SIGNAL COMPUTATION (LOOK-AHEAD SAFE)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_tanh_scale_parameter_from_indicator_history(
    indicator_values_seen_so_far: np.ndarray,
    fallback_scale: float = 1.0,
) -> float:
    """
    Compute the tanh scaling parameter: scale = 1 / std(indicator_values).

    An indicator one standard deviation from zero becomes tanh(1) ~= 0.76. So
    usual values use most of [-1, 1], and only extreme ones get close to its ends.

    Returns fallback_scale if the indicator never moved (std near 0).
    """
    indicator_standard_deviation = float(np.std(indicator_values_seen_so_far))
    if indicator_standard_deviation < 1e-10:
        return fallback_scale
    return 1.0 / indicator_standard_deviation


def compute_signals_for_single_asset_with_expanding_window_calibration(
    adjusted_close_prices: np.ndarray,
    total_number_of_return_days: int,
) -> dict:
    """
    Compute continuous trading signals in [-1, 1] for all 4 strategy types
    on a single asset, using expanding-window tanh scale calibration.

    LOOK-AHEAD GUARANTEE
    Price indexing convention:
        prices[t] = adjusted close price at the END of trading day t.
        return[t] = (prices[t+1] - prices[t]) / prices[t]  for t = 0 … T-1.

    The SIGNAL for return day t uses prices[0 … t] only, so it never sees the
    price that decides its return. It does assume you can still trade at the
    close the signal is computed from.

    EXPANDING-WINDOW CALIBRATION
    The tanh scale parameter (= 1/std(indicator)) is computed at day
    BURN_IN_NUMBER_OF_TRADING_DAYS using all indicator values 0 … t-1,
    then re-computed every CALIBRATION_UPDATE_INTERVAL_IN_DAYS days, each
    time from all days so far.

    Recomputing matters: 2008 and 2020 made the indicators far larger than usual,
    and a scale frozen in a calm year would leave the signals stuck near +-1.

    Args:
        adjusted_close_prices           : shape (T+1,) — prices[0] through prices[T].
        total_number_of_return_days     : T.

    Returns:
        dict: strategy_name -> signal_array of shape (T,).
              Values are NaN where indicator history is insufficient.
    """
    total_days_of_returns = total_number_of_return_days
    prices                = adjusted_close_prices

    # Output arrays: NaN = "no signal yet" (will be replaced by 0 in backtest)
    signals_by_strategy = {strategy: np.full(total_days_of_returns, np.nan)
                           for strategy in ALL_STRATEGY_TYPES}

    # Raw (unscaled, pre-tanh) indicator values — needed for calibration
    raw_momentum_indicator_values        = np.full(total_days_of_returns, np.nan)
    raw_mean_reversion_indicator_values  = np.full(total_days_of_returns, np.nan)
    raw_crossover_indicator_values       = np.full(total_days_of_returns, np.nan)

    # Strategy lookback constants
    MOMENTUM_LOOKBACK_IN_DAYS     = 20   # 20-day price return indicator
    MEAN_REVERSION_LOOKBACK_DAYS  = 20   # 20-day rolling mean/std for Z-score
    SHORT_SMA_PERIOD_IN_DAYS      = 10   # fast moving average
    LONG_SMA_PERIOD_IN_DAYS       = 50   # slow moving average
    BREAKOUT_CHANNEL_LOOKBACK_DAYS= 20   # Donchian channel width

    # ── Pre-compute raw indicator values (no calibration yet) ──────────────────
    for return_day_index in range(total_days_of_returns):
        # The last closing price before this day's return.
        price_index = return_day_index

        # ── Strategy 1: Momentum ──────────────────────────────────────────────
        # Raw indicator: 20-day price return.
        # Signal direction: positive momentum -> long (tanh positive)
        if price_index >= MOMENTUM_LOOKBACK_IN_DAYS:
            lookback_price  = prices[price_index - MOMENTUM_LOOKBACK_IN_DAYS]
            current_price   = prices[price_index]
            raw_momentum_indicator_values[return_day_index] = (
                (current_price - lookback_price) / lookback_price
            )

        # ── Strategy 2: Mean Reversion (Z-score) ─────────────────────────────
        # Raw indicator: (P_t - μ_20) / σ_20
        # Signal direction: NEGATIVE sign — buy when price is below mean.
        if price_index >= MEAN_REVERSION_LOOKBACK_DAYS - 1:
            rolling_price_window = prices[
                price_index - MEAN_REVERSION_LOOKBACK_DAYS + 1 : price_index + 1
            ]
            window_mean = float(np.mean(rolling_price_window))
            window_std  = float(np.std(rolling_price_window))
            if window_std > 1e-10:
                raw_mean_reversion_indicator_values[return_day_index] = (
                    (prices[price_index] - window_mean) / window_std
                )

        # ── Strategy 3: Trend Crossover (SMA10 vs SMA50) ─────────────────────
        # Raw indicator: (SMA10 - SMA50) / SMA50  (relative spread)
        # Signal direction: positive spread -> long (short MA above long MA)
        if price_index >= LONG_SMA_PERIOD_IN_DAYS - 1:
            sma_short = float(np.mean(
                prices[price_index - SHORT_SMA_PERIOD_IN_DAYS + 1 : price_index + 1]
            ))
            sma_long  = float(np.mean(
                prices[price_index - LONG_SMA_PERIOD_IN_DAYS + 1 : price_index + 1]
            ))
            if sma_long > 1e-10:
                raw_crossover_indicator_values[return_day_index] = (
                    (sma_short - sma_long) / sma_long
                )

        # ── Strategy 4: Breakout (Donchian Channel) ───────────────────────────
        # Signal in [-1, +1] by construction — no tanh needed.
        # Formula: 2 * (P - L_20) / (H_20 - L_20) - 1
        # Interpretation: +1 = at channel high (breakout long), -1 = at channel low
        if price_index >= BREAKOUT_CHANNEL_LOOKBACK_DAYS - 1:
            channel_prices = prices[
                price_index - BREAKOUT_CHANNEL_LOOKBACK_DAYS + 1 : price_index + 1
            ]
            channel_high  = float(np.max(channel_prices))
            channel_low   = float(np.min(channel_prices))
            channel_range = channel_high - channel_low
            if channel_range > 1e-10:
                signals_by_strategy[STRATEGY_BREAKOUT][return_day_index] = (
                    2.0 * (prices[price_index] - channel_low) / channel_range - 1.0
                )
            else:
                # Flat channel (price constant) -> no directional signal
                signals_by_strategy[STRATEGY_BREAKOUT][return_day_index] = 0.0

    # ── Apply expanding-window tanh calibration ────────────────────────────────
    # The scales are set on day 252 and again every 252 days, each time from all
    # days before. Until day 252 the scale is 1.0, which makes the momentum and
    # trend signals tiny, so main() never trades or calibrates on those days.
    current_momentum_tanh_scale   = 1.0
    current_mean_rev_tanh_scale   = 1.0
    current_crossover_tanh_scale  = 1.0

    next_calibration_checkpoint_day = BURN_IN_NUMBER_OF_TRADING_DAYS

    for return_day_index in range(total_days_of_returns):

        if return_day_index == next_calibration_checkpoint_day:
            # All values BEFORE today, without the empty first days.
            valid_momentum_history = raw_momentum_indicator_values[:return_day_index]
            valid_momentum_history = valid_momentum_history[~np.isnan(valid_momentum_history)]

            valid_mean_rev_history = raw_mean_reversion_indicator_values[:return_day_index]
            valid_mean_rev_history = valid_mean_rev_history[~np.isnan(valid_mean_rev_history)]

            valid_crossover_history = raw_crossover_indicator_values[:return_day_index]
            valid_crossover_history = valid_crossover_history[~np.isnan(valid_crossover_history)]

            # A standard deviation of fewer than 10 values says little.
            if len(valid_momentum_history) >= 10:
                current_momentum_tanh_scale = (
                    _compute_tanh_scale_parameter_from_indicator_history(valid_momentum_history)
                )
            if len(valid_mean_rev_history) >= 10:
                current_mean_rev_tanh_scale = (
                    _compute_tanh_scale_parameter_from_indicator_history(valid_mean_rev_history)
                )
            if len(valid_crossover_history) >= 10:
                current_crossover_tanh_scale = (
                    _compute_tanh_scale_parameter_from_indicator_history(valid_crossover_history)
                )

            next_calibration_checkpoint_day += CALIBRATION_UPDATE_INTERVAL_IN_DAYS

        # Breakout is already in [-1, 1], so only the other three need tanh.
        if not np.isnan(raw_momentum_indicator_values[return_day_index]):
            signals_by_strategy[STRATEGY_MOMENTUM][return_day_index] = np.tanh(
                current_momentum_tanh_scale * raw_momentum_indicator_values[return_day_index]
            )

        if not np.isnan(raw_mean_reversion_indicator_values[return_day_index]):
            # Negative sign: buy when the price is BELOW its mean.
            signals_by_strategy[STRATEGY_MEANREV][return_day_index] = np.tanh(
                -current_mean_rev_tanh_scale * raw_mean_reversion_indicator_values[return_day_index]
            )

        if not np.isnan(raw_crossover_indicator_values[return_day_index]):
            signals_by_strategy[STRATEGY_CROSSOVER][return_day_index] = np.tanh(
                current_crossover_tanh_scale * raw_crossover_indicator_values[return_day_index]
            )

    return signals_by_strategy


def build_full_expert_signal_matrix(price_matrix: np.ndarray) -> np.ndarray:
    """
    Build the complete (T, K) expert signal matrix for all 36 experts.

    While an expert has too little history for a signal, it gets 0: no position.

    Args:
        price_matrix : shape (T+1, N_assets) — adjusted close prices.

    Returns:
        expert_signal_matrix : shape (T, K) — signals in [-1, 1], NaN replaced by 0.
    """
    total_price_rows = price_matrix.shape[0]
    total_number_of_return_days = total_price_rows - 1

    expert_signal_matrix = np.zeros(
        (total_number_of_return_days, TOTAL_NUMBER_OF_EXPERTS), dtype=np.float64
    )

    print("\n  [SIGNALS] Computing signals for all 36 experts ...")
    for asset_index, ticker_symbol in enumerate(SECTOR_ETF_TICKERS):
        asset_price_series = price_matrix[:, asset_index]
        signals_for_this_asset = (
            compute_signals_for_single_asset_with_expanding_window_calibration(
                adjusted_close_prices=asset_price_series,
                total_number_of_return_days=total_number_of_return_days,
            )
        )
        for strategy_index, strategy_name in enumerate(ALL_STRATEGY_TYPES):
            expert_index = strategy_index * NUMBER_OF_ASSETS_IN_BASKET + asset_index
            raw_signal_array = signals_for_this_asset[strategy_name]
            expert_signal_matrix[:, expert_index] = np.where(
                np.isnan(raw_signal_array), 0.0, raw_signal_array
            )

    number_of_zero_signal_days = int(np.sum(np.all(expert_signal_matrix == 0, axis=1)))
    print(
        f"  [SIGNALS] Matrix shape : {expert_signal_matrix.shape}\n"
        f"  [SIGNALS] Signal range : [{expert_signal_matrix.min():.4f}, "
        f"{expert_signal_matrix.max():.4f}]\n"
        f"  [SIGNALS] Zero-signal days (warm-up): {number_of_zero_signal_days}"
    )
    return expert_signal_matrix


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — RETURNS-TO-LOSS MAPPING
# ══════════════════════════════════════════════════════════════════════════════

def compute_expert_trading_return_matrix(
    expert_signal_matrix: np.ndarray,
    asset_daily_return_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute the daily trading return for each expert.

    tradingReturn_t^e = signal_t^e × return_t^{asset(e)}

    The expert holds position signal_t^e (set BEFORE day t's return is
    revealed) and earns that position times the realised asset return.

    Args:
        expert_signal_matrix      : (T, K) signals in [-1, 1].
        asset_daily_return_matrix : (T, N_assets) daily simple returns.

    Returns:
        expert_trading_return_matrix : (T, K) — daily P&L fraction per expert.
    """
    expert_trading_return_matrix = np.zeros_like(expert_signal_matrix)
    for expert_index in range(TOTAL_NUMBER_OF_EXPERTS):
        asset_index = EXPERT_ASSET_INDEX_ARRAY[expert_index]
        expert_trading_return_matrix[:, expert_index] = (
            expert_signal_matrix[:, expert_index]
            * asset_daily_return_matrix[:, asset_index]
        )
    return expert_trading_return_matrix


def compute_loss_mapping_return_bound(
    expert_trading_return_matrix: np.ndarray,
    clipping_percentile: float = RETURN_BOUND_CLIPPING_PERCENTILE,
) -> tuple:
    """
    Compute R_max for the affine loss mapping, with percentile clipping.

    Pass only returns from BEFORE the first traded day. R_max from the traded
    days would tell the learner how large their moves are going to be.
    compute_r_max_from_past_returns() picks the right days.

    Returns:
        (global_r_max, clipped_r_max) — both positive floats.
    """
    all_absolute_trading_returns = np.abs(expert_trading_return_matrix).ravel()
    global_r_max   = float(np.max(all_absolute_trading_returns))
    clipped_r_max  = float(np.percentile(all_absolute_trading_returns, clipping_percentile))
    saturation_rate = float(np.mean(all_absolute_trading_returns > clipped_r_max))

    print(
        f"\n  [R_MAX]  Global max |return|    = {global_r_max*100:.4f}%\n"
        f"  [R_MAX]  {clipping_percentile}th pctile clip    = {clipped_r_max*100:.4f}%\n"
        f"  [R_MAX]  Tail-compression ratio    = {global_r_max / clipped_r_max:.2f}x  "
        f"(global / clipped)\n"
        f"  [R_MAX]  Saturating pairs    = {saturation_rate*100:.3f}% of "
        f"(day × expert) pairs\n"
        f"  [R_MAX]  -> Using {clipping_percentile}th-pctile R_max    = {clipped_r_max*100:.4f}%"
    )
    return global_r_max, clipped_r_max


def compute_r_max_from_past_returns(
    expert_trading_return_matrix: np.ndarray,
    first_trading_day_index: int,
) -> float:
    """
    R_max from the days between the warm-up year and the first traded day.

    Args:
        expert_trading_return_matrix : (T_all, K), all days since 1998.
        first_trading_day_index      : row of the first day the backtest trades.
    """
    calibration_returns = expert_trading_return_matrix[
        BURN_IN_NUMBER_OF_TRADING_DAYS:first_trading_day_index
    ]
    _, clipped_r_max = compute_loss_mapping_return_bound(calibration_returns)
    return clipped_r_max


def map_trading_returns_to_unit_interval_loss_matrix(
    expert_trading_return_matrix: np.ndarray,
    maximum_return_bound: float,
) -> np.ndarray:
    """
    Map trading returns in [-R_max, R_max] to losses in [0, 1].

    Affine rescaling:
        l_t^e = (R_max - tradingReturn_t^e) / (2 · R_max)

    Key properties:
        tradingReturn = +R_max  ->  l = 0   (best possible: zero loss)
        tradingReturn = -R_max  ->  l = 1   (worst possible: maximum loss)
        tradingReturn =  0      ->  l = 0.5 (neutral position)

    PROOF (loss-minimisation == return-maximisation):
        Sum_t l_t^e = T/2 - (1/(2·R_max)) · Sum_t tradingReturn_t^e

        Since T/2 is a constant shared by ALL experts, and 1/(2·R_max) > 0:
            argmin_e Sum_t l_t^e  ==  argmax_e Sum_t tradingReturn_t^e   ∎

        This needs ONE R_max for all assets and days. With a separate R_max per
        asset, the sums would be scaled differently, and the expert with the
        lowest loss might no longer have the highest return.

    Note on tail clipping: returns beyond ±R_max become a loss of exactly 0 or 1,
        so the proof is exact only for days without such a return. main()
        checks that the best expert by loss is also the best by return.

    Args:
        expert_trading_return_matrix : (T, K).
        maximum_return_bound         : R_max > 0.

    Returns:
        loss_matrix : (T, K) in [0, 1].
    """
    if maximum_return_bound < 1e-12:
        raise ValueError(
            f"maximum_return_bound must be strictly positive; got {maximum_return_bound}"
        )
    raw_mapped_losses = (
        (maximum_return_bound - expert_trading_return_matrix) / (2.0 * maximum_return_bound)
    )
    # Only changes days with |return| > R_max.
    return np.clip(raw_mapped_losses, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — AUTOMATED VERIFICATION TESTS
# ══════════════════════════════════════════════════════════════════════════════

def run_all_automated_verification_tests() -> None:
    """
    Run all 5 automated verification tests before the main backtest.

    Tests:
        1. Return-to-loss mapping: argmin(loss) = argmax(return), full rank preserved.
        2. No leverage: net positions never add up to more than the portfolio.
        3. No look-ahead: later prices change neither a signal nor R_max.
        4. Transaction costs: four days worked out by hand.
        5. Loss mapping boundary conditions: ±R_max -> {0, 1}; 0 -> 0.5.

    The first test that fails stops the script.
    """
    print("\n" + "=" * 72)
    print("  AUTOMATED VERIFICATION TESTS")
    print("=" * 72)

    _test1_return_to_loss_mapping_unit_test()
    _test2_no_leverage()
    _test3_no_look_ahead()
    _test4_transaction_costs_by_hand()
    _test5_loss_mapping_boundary_conditions()

    print("\n  All 5 verification tests PASSED")
    print("=" * 72)


def _test1_return_to_loss_mapping_unit_test() -> None:
    """
    Test 1: Return-to-loss mapping unit test.

    Hardcoded 5-day, 3-expert example:
        Expert A: large positive returns  -> best performer (lowest loss)
        Expert B: mixed returns           -> middle
        Expert C: large negative returns  -> worst performer (highest loss)

    Verifies both:
        (a) argmin(cumulative loss) == argmax(cumulative return)
        (b) Full ordering is preserved: rank by loss == rank by return (descending)
    """
    # Rows = days, columns = experts
    hardcoded_daily_trading_returns = np.array([
        [ 0.020,  0.005, -0.015],   # Day 0
        [ 0.015, -0.008, -0.020],   # Day 1
        [ 0.018,  0.012, -0.012],   # Day 2
        [-0.003, -0.010, -0.018],   # Day 3
        [ 0.022,  0.003, -0.025],   # Day 4
    ])   # shape (5, 3)

    test_r_max = float(np.max(np.abs(hardcoded_daily_trading_returns)))

    mapped_loss_matrix = map_trading_returns_to_unit_interval_loss_matrix(
        expert_trading_return_matrix=hardcoded_daily_trading_returns,
        maximum_return_bound=test_r_max,
    )

    # Losses must be in [0, 1]
    assert np.all(mapped_loss_matrix >= 0.0), "Mapped loss below 0 detected"
    assert np.all(mapped_loss_matrix <= 1.0), "Mapped loss above 1 detected"

    cumulative_trading_returns = hardcoded_daily_trading_returns.sum(axis=0)
    cumulative_mapped_losses   = mapped_loss_matrix.sum(axis=0)

    # Test (a): argmin(loss) == argmax(return)
    expert_with_minimum_loss    = int(np.argmin(cumulative_mapped_losses))
    expert_with_maximum_return  = int(np.argmax(cumulative_trading_returns))

    assert expert_with_minimum_loss == expert_with_maximum_return, (
        f"TEST 1 FAILED: argmin(loss)={expert_with_minimum_loss} "
        f"!= argmax(return)={expert_with_maximum_return}\n"
        f"  cum_returns={cumulative_trading_returns}\n"
        f"  cum_losses ={cumulative_mapped_losses}"
    )

    # Test (b): full ranking preservation
    ranking_by_loss_ascending   = np.argsort(cumulative_mapped_losses)
    ranking_by_return_descending = np.argsort(-cumulative_trading_returns)

    assert np.array_equal(ranking_by_loss_ascending, ranking_by_return_descending), (
        f"TEST 1 FAILED: Full ranking not preserved.\n"
        f"  Loss rank (asc):    {ranking_by_loss_ascending}\n"
        f"  Return rank (desc): {ranking_by_return_descending}"
    )

    print(
        f"  [PASS] Test 1: Return-to-loss mapping\n"
        f"         argmin(loss) = argmax(return) = Expert {expert_with_maximum_return} (A)\n"
        f"         Full ordering preserved: {ranking_by_return_descending.tolist()}"
    )


def _test2_no_leverage() -> None:
    """
    Test 2: The positions never add up to more than the portfolio.

    Weights sum to 1 and signals stay in [-1, 1], so the absolute net positions
    of the 9 funds can sum to 1 at most. Checked with 10,000 random days.
    """
    number_of_random_days = 10_000

    random_unnormalised_weights = numpy_rng_phase2.exponential(
        scale=1.0, size=(number_of_random_days, TOTAL_NUMBER_OF_EXPERTS)
    )
    random_weights = (
        random_unnormalised_weights / random_unnormalised_weights.sum(axis=1, keepdims=True)
    )
    # Signals of exactly -1 or +1 are the extreme case
    random_signals = numpy_rng_phase2.choice(
        [-1.0, 1.0], size=(number_of_random_days, TOTAL_NUMBER_OF_EXPERTS)
    )
    all_long_signals = np.ones_like(random_signals)

    for signals in (random_signals, all_long_signals):
        net_positions = compute_net_positions_per_asset(random_weights, signals)
        largest_exposure = float(np.abs(net_positions).sum(axis=1).max())
        assert largest_exposure <= 1.0 + 1e-10, (
            f"TEST 2 FAILED: positions add up to {largest_exposure:.6f} of the portfolio"
        )
    assert abs(largest_exposure - 1.0) < 1e-10, (
        f"TEST 2 FAILED: everything long should use the whole portfolio, not {largest_exposure:.6f}"
    )

    print(
        f"  [PASS] Test 2: No leverage\n"
        f"         {number_of_random_days} random days, positions never above 100% of the portfolio"
    )


def _test3_no_look_ahead() -> None:
    """
    Test 3: Nothing used on day t depends on a later price.

    Signals: cut a random price series at several days, replace every price
    after the cut with nonsense, and compute the signals again. All signals up
    to the cut must stay the same. The cuts lie before, on and after the days
    where the tanh scales are recomputed, so a scale that sees later prices is
    caught too.

    R_max: change every return from the first traded day on. R_max must stay
    the same.
    """
    number_of_return_days = 600
    prices = 100.0 + numpy_rng_phase2.normal(0, 0.5, number_of_return_days + 1).cumsum()
    original_signals = compute_signals_for_single_asset_with_expanding_window_calibration(
        adjusted_close_prices=prices, total_number_of_return_days=number_of_return_days,
    )

    cut_days = [100, 251, 252, 400, 504, 599]
    for cut_day in cut_days:
        prices_with_other_future = prices.copy()
        prices_with_other_future[cut_day + 1:] = numpy_rng_phase2.uniform(
            1.0, 1_000.0, number_of_return_days - cut_day
        )
        new_signals = compute_signals_for_single_asset_with_expanding_window_calibration(
            adjusted_close_prices=prices_with_other_future,
            total_number_of_return_days=number_of_return_days,
        )
        for strategy_name in ALL_STRATEGY_TYPES:
            assert np.array_equal(
                original_signals[strategy_name][:cut_day + 1],
                new_signals[strategy_name][:cut_day + 1],
                equal_nan=True,
            ), (
                f"TEST 3 FAILED: '{strategy_name}' up to day {cut_day} changed "
                f"when only later prices did"
            )

    first_trading_day = 400
    returns = numpy_rng_phase2.normal(0, 0.01, (number_of_return_days, 5))
    returns_with_other_future = returns.copy()
    returns_with_other_future[first_trading_day:] *= 50.0
    r_max = compute_r_max_from_past_returns(returns, first_trading_day)
    r_max_with_other_future = compute_r_max_from_past_returns(
        returns_with_other_future, first_trading_day
    )
    assert r_max == r_max_with_other_future, (
        f"TEST 3 FAILED: R_max went from {r_max:.6f} to {r_max_with_other_future:.6f} "
        f"when only returns of traded days changed"
    )

    print(
        f"  [PASS] Test 3: No look-ahead\n"
        f"         Other prices after days {cut_days}: no signal up to that day changed\n"
        f"         Other returns on traded days: R_max didn't change"
    )


def _test4_transaction_costs_by_hand() -> None:
    """
    Test 4: Transaction costs, compared with four days worked out by hand.

    Two experts trade the same fund (XLK), c = 0.001:

        day  weights    signals     net position         traded  why
        0    0.5  0.5    0.5  0.5   0.25 + 0.25 =  0.50   0.50   first purchase
        1    0.5  0.5    0.8  0.2   0.40 + 0.10 =  0.50   0.00   the moves cancel
        2    0.9  0.1    0.8  0.2   0.72 + 0.02 =  0.74   0.24   only weights moved
        3    0.9  0.1   -0.8  0.2  -0.72 + 0.02 = -0.70   1.44   from long to short

    Day 1: opposite trades in the same fund cost nothing. Day 2: moving weight
    between experts is a trade too, even when no expert changes its position.
    """
    cost_coefficient = 0.001
    number_of_days = 4
    first_expert, second_expert = 0, NUMBER_OF_ASSETS_IN_BASKET   # both trade XLK
    assert EXPERT_ASSET_INDEX_ARRAY[first_expert] == EXPERT_ASSET_INDEX_ARRAY[second_expert]

    weights = np.zeros((number_of_days + 1, TOTAL_NUMBER_OF_EXPERTS))
    weights[:, first_expert]  = [0.5, 0.5, 0.9, 0.9, 0.9]
    weights[:, second_expert] = [0.5, 0.5, 0.1, 0.1, 0.1]
    signals = np.zeros((number_of_days, TOTAL_NUMBER_OF_EXPERTS))
    signals[:, first_expert]  = [0.5, 0.8, 0.8, -0.8]
    signals[:, second_expert] = [0.5, 0.2, 0.2,  0.2]

    costs = compute_daily_transaction_costs_on_net_positions(
        expert_weight_history=weights,
        expert_signal_matrix=signals,
        transaction_cost_coefficient=cost_coefficient,
    )
    costs_by_hand = cost_coefficient * np.array([0.50, 0.00, 0.24, 1.44])
    assert np.allclose(costs, costs_by_hand, atol=1e-15), (
        f"TEST 4 FAILED: costs {costs}, by hand {costs_by_hand}"
    )

    print(
        "  [PASS] Test 4: Transaction costs\n"
        "         Four days match the costs worked out by hand"
    )


def _test5_loss_mapping_boundary_conditions() -> None:
    """
    Test 5: Loss mapping boundary conditions.

    Verifies the three key anchors of the affine rescaling:
        return = +R_max -> loss = 0.0
        return = -R_max -> loss = 1.0
        return =  0     -> loss = 0.5
    """
    test_r_max = 0.05   # any positive number works

    boundary_test_returns = np.array([[test_r_max, -test_r_max, 0.0]])   # (1, 3)
    boundary_test_losses  = map_trading_returns_to_unit_interval_loss_matrix(
        expert_trading_return_matrix=boundary_test_returns,
        maximum_return_bound=test_r_max,
    )

    assert abs(boundary_test_losses[0, 0] - 0.0) < 1e-10, (
        f"TEST 5 FAILED: +R_max -> loss = {boundary_test_losses[0,0]:.8f} (expected 0.0)"
    )
    assert abs(boundary_test_losses[0, 1] - 1.0) < 1e-10, (
        f"TEST 5 FAILED: -R_max -> loss = {boundary_test_losses[0,1]:.8f} (expected 1.0)"
    )
    assert abs(boundary_test_losses[0, 2] - 0.5) < 1e-10, (
        f"TEST 5 FAILED: 0 return -> loss = {boundary_test_losses[0,2]:.8f} (expected 0.5)"
    )

    print(
        f"  [PASS] Test 5: Loss mapping boundary conditions\n"
        f"         +R_max -> {boundary_test_losses[0,0]:.1f}, "
        f"         -R_max -> {boundary_test_losses[0,1]:.1f}, "
        f"         0 -> {boundary_test_losses[0,2]:.1f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — TRANSACTION COST ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def compute_net_positions_per_asset(
    expert_weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
) -> np.ndarray:
    """
    Net position in each fund: net_position_t^a = Sum_{e : asset(e)=a} weight_t^e × signal_t^e

    Args:
        expert_weight_history : (T, K) or (T+1, K) — row t is used for day t.
        expert_signal_matrix  : (T, K).

    Returns:
        (T, N_assets) — fraction of the portfolio, negative when short.
    """
    total_number_of_return_days = expert_signal_matrix.shape[0]
    weighted_signals = (
        expert_weight_history[:total_number_of_return_days] * expert_signal_matrix
    )
    return np.stack([
        weighted_signals[:, EXPERT_ASSET_INDEX_ARRAY == asset_index].sum(axis=1)
        for asset_index in range(NUMBER_OF_ASSETS_IN_BASKET)
    ], axis=1)


def compute_daily_transaction_costs_on_net_positions(
    expert_weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
    transaction_cost_coefficient: float,
) -> np.ndarray:
    """
    Compute daily transaction costs from NET portfolio position changes.

    DESIGN NOTE:
    Costs are taken off AFTERWARDS. Hedge and AdaHedge learn from returns before
    costs, so they have NO reason to trade less, however expensive it gets.

    A learner that also counts its own switching costs is a different problem,
    and the Hedge regret bounds used here (Theorem 5 and Lemma 4 of van Erven
    et al. 2011) don't cover it. So the costs show what the strategy would have
    earned, and the learner is judged on the problem its theory is about.

    Cost model:
        net_position_t^a = Sum_{e : asset(e)=a} weight_t^e × signal_t^e
        daily_cost_t     = c × Sum_a |net_position_t^a - net_position_{t-1}^a|

    Args:
        expert_weight_history         : (T+1, K) — weight_history[t] used for day t.
        expert_signal_matrix          : (T, K)   — signal[t] for day t.
        transaction_cost_coefficient  : c >= 0.

    Returns:
        daily_transaction_cost_fractions : (T,) — cost as fraction of portfolio value.
    """
    total_number_of_return_days = expert_signal_matrix.shape[0]

    net_position_matrix_by_day_and_asset = compute_net_positions_per_asset(
        expert_weight_history, expert_signal_matrix
    )

    # The first day starts from an empty portfolio.
    #
    # MODEL ASSUMPTION: the amount traded is |target today - target yesterday|, as
    # if the portfolio were still exactly at yesterday's target. In reality prices
    # move the positions a little during the day, and getting back to the target
    # costs a bit more. That part is left out.
    previous_day_net_positions  = np.zeros(NUMBER_OF_ASSETS_IN_BASKET, dtype=np.float64)
    daily_transaction_costs     = np.zeros(total_number_of_return_days, dtype=np.float64)

    for day_index in range(total_number_of_return_days):
        current_day_net_positions   = net_position_matrix_by_day_and_asset[day_index]
        absolute_position_changes   = np.abs(current_day_net_positions - previous_day_net_positions)
        daily_transaction_costs[day_index] = (
            transaction_cost_coefficient * float(np.sum(absolute_position_changes))
        )
        previous_day_net_positions = current_day_net_positions.copy()

    return daily_transaction_costs


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — BACKTEST ENGINE (ALL STRATEGIES)
# ══════════════════════════════════════════════════════════════════════════════

def _compound_daily_returns_to_wealth_path(
    daily_gross_portfolio_return_rates: np.ndarray,
    daily_transaction_cost_fractions: np.ndarray,
) -> np.ndarray:
    """
    Compound daily net returns into a cumulative wealth path.

    W_t = W_0 × Π_{s=0}^{t-1} max(1 + gross_return_s - cost_s, 0.01)

    The floor of 0.01 keeps wealth above 0 even if a day lost more than 99%.

    Returns:
        cumulative_wealth_path : (T,) — portfolio value in dollars at end of each day.
    """
    net_daily_return_rates = daily_gross_portfolio_return_rates - daily_transaction_cost_fractions
    gross_daily_factors    = np.maximum(1.0 + net_daily_return_rates, 0.01)
    cumulative_wealth_path = (
        INITIAL_PORTFOLIO_WEALTH_DOLLARS * np.cumprod(gross_daily_factors)
    )
    return cumulative_wealth_path


def run_adahedge_trading_strategy(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    loss_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
    segment_learning_rate_decay_factor: float = 2.0,
) -> dict:
    """
    Run the full AdaHedge trading strategy (weights -> portfolio returns -> wealth).

    Step 1: Run AdaHedge on the losses to get the weights of each day.
    Step 2: Compute portfolio returns before costs with those weights.
    Step 3: Compute transaction costs on net position changes.
    Step 4: Compound the returns after costs into a wealth path.
    """
    total_number_of_return_days = loss_matrix.shape[0]

    adahedge_results = run_adahedge_algorithm(
        loss_matrix=loss_matrix,
        segment_learning_rate_decay_factor=segment_learning_rate_decay_factor,
    )
    weight_history = adahedge_results["expert_probability_allocation_weights"]   # (T+1, K)

    # Gross portfolio return = Sum_e weight_t^e × tradingReturn_t^e
    daily_gross_portfolio_return_rates = np.array([
        float(np.dot(weight_history[day_idx], expert_trading_return_matrix[day_idx]))
        for day_idx in range(total_number_of_return_days)
    ])

    daily_transaction_cost_fractions = compute_daily_transaction_costs_on_net_positions(
        expert_weight_history=weight_history,
        expert_signal_matrix=expert_signal_matrix,
        transaction_cost_coefficient=transaction_cost_coefficient,
    )

    cumulative_wealth_path = _compound_daily_returns_to_wealth_path(
        daily_gross_portfolio_return_rates=daily_gross_portfolio_return_rates,
        daily_transaction_cost_fractions=daily_transaction_cost_fractions,
    )

    return {
        "strategy_display_name":                    "AdaHedge (phi=2)",
        "cumulative_wealth_path":                   cumulative_wealth_path,
        "daily_gross_portfolio_return_rates":       daily_gross_portfolio_return_rates,
        "daily_transaction_cost_fractions":         daily_transaction_cost_fractions,
        "cumulative_regret_of_learner":             adahedge_results["cumulative_regret_of_learner"],
        "cumulative_loss_of_learner":               adahedge_results["cumulative_loss_of_learner"],
        "expert_probability_allocation_weights":    weight_history,
        "learning_rate_at_each_round":              adahedge_results["learning_rate_at_each_round"],
        "segment_boundary_round_indices":           adahedge_results["segment_boundary_round_indices"],
        "total_number_of_segments_used":            adahedge_results["total_number_of_segments_used"],
    }


def run_hedge_fixed_rate_trading_strategy(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    loss_matrix: np.ndarray,
    learning_rate_eta: float,
    strategy_display_name: str,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """Run fixed-eta Hedge and compute the portfolio wealth path."""
    total_number_of_return_days = loss_matrix.shape[0]

    hedge_results  = run_hedge_fixed_learning_rate(
        loss_matrix=loss_matrix, learning_rate=learning_rate_eta
    )
    weight_history = hedge_results["expert_probability_allocation_weights"]   # (T+1, K)

    daily_gross_portfolio_return_rates = np.array([
        float(np.dot(weight_history[day_idx], expert_trading_return_matrix[day_idx]))
        for day_idx in range(total_number_of_return_days)
    ])

    daily_transaction_cost_fractions = compute_daily_transaction_costs_on_net_positions(
        expert_weight_history=weight_history,
        expert_signal_matrix=expert_signal_matrix,
        transaction_cost_coefficient=transaction_cost_coefficient,
    )

    cumulative_wealth_path = _compound_daily_returns_to_wealth_path(
        daily_gross_portfolio_return_rates=daily_gross_portfolio_return_rates,
        daily_transaction_cost_fractions=daily_transaction_cost_fractions,
    )

    return {
        "strategy_display_name":                strategy_display_name,
        "cumulative_wealth_path":               cumulative_wealth_path,
        "daily_gross_portfolio_return_rates":   daily_gross_portfolio_return_rates,
        "daily_transaction_cost_fractions":     daily_transaction_cost_fractions,
        "cumulative_regret_of_learner":         hedge_results["cumulative_regret_of_learner"],
        "cumulative_loss_of_learner":           hedge_results["cumulative_loss_of_learner"],
        "expert_probability_allocation_weights": weight_history,
    }


def run_buy_and_hold_equal_weight_benchmark(
    asset_daily_return_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """
    True Buy-and-Hold Equal-Weight benchmark.

    The capital is split equally across the 9 funds on day 0 and never touched
    again. So the weights don't stay at 1/9: funds that rise take a larger share.
    The dollar value of each fund is tracked to get this right.

    Transaction cost: paid once, on day 0. Everything is bought then, so the
    amount traded is 1.0 and the cost is c.
    """
    total_number_of_return_days = asset_daily_return_matrix.shape[0]
    initial_value_per_etf = INITIAL_PORTFOLIO_WEALTH_DOLLARS / NUMBER_OF_ASSETS_IN_BASKET

    asset_values_over_time = np.zeros(
        (total_number_of_return_days + 1, NUMBER_OF_ASSETS_IN_BASKET), dtype=np.float64
    )
    asset_values_over_time[0] = initial_value_per_etf

    for day_index in range(total_number_of_return_days):
        asset_values_over_time[day_index + 1] = (
            asset_values_over_time[day_index] * (1.0 + asset_daily_return_matrix[day_index])
        )

    total_portfolio_value_over_time = asset_values_over_time.sum(axis=1)   # (T+1,)
    cumulative_wealth_path = total_portfolio_value_over_time[1:]            # (T,)

    daily_gross_portfolio_return_rates = (
        (total_portfolio_value_over_time[1:] - total_portfolio_value_over_time[:-1])
        / total_portfolio_value_over_time[:-1]
    )

    daily_transaction_cost_fractions        = np.zeros(total_number_of_return_days, dtype=np.float64)
    initial_entry_turnover                  = 1.0   # from nothing to fully invested
    daily_transaction_cost_fractions[0]     = transaction_cost_coefficient * initial_entry_turnover

    # The same wealth path again, now with the cost of day 0.
    cumulative_wealth_path = _compound_daily_returns_to_wealth_path(
        daily_gross_portfolio_return_rates=daily_gross_portfolio_return_rates,
        daily_transaction_cost_fractions=daily_transaction_cost_fractions,
    )

    return {
        "strategy_display_name":              "Buy-and-Hold EW",
        "cumulative_wealth_path":             cumulative_wealth_path,
        "daily_gross_portfolio_return_rates": daily_gross_portfolio_return_rates,
        "daily_transaction_cost_fractions":   daily_transaction_cost_fractions,
    }


def run_uniform_constant_rebalanced_portfolio_benchmark(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """
    Equal weight on all 36 experts.

    Holds 1/K on every expert and goes back to 1/K each day, so it's Hedge with
    eta -> 0: nothing is learned. It's a constant rebalanced portfolio over the
    trading rules, not over the nine funds as in Cover's universal portfolios.

    It still pays costs. The weights never change, but the signals do.
    """
    total_number_of_return_days = expert_trading_return_matrix.shape[0]

    uniform_weight_fraction = 1.0 / TOTAL_NUMBER_OF_EXPERTS
    uniform_weight_history  = np.full(
        (total_number_of_return_days + 1, TOTAL_NUMBER_OF_EXPERTS),
        uniform_weight_fraction, dtype=np.float64
    )

    daily_gross_portfolio_return_rates = expert_trading_return_matrix.mean(axis=1)

    daily_transaction_cost_fractions = compute_daily_transaction_costs_on_net_positions(
        expert_weight_history=uniform_weight_history,
        expert_signal_matrix=expert_signal_matrix,
        transaction_cost_coefficient=transaction_cost_coefficient,
    )

    cumulative_wealth_path = _compound_daily_returns_to_wealth_path(
        daily_gross_portfolio_return_rates=daily_gross_portfolio_return_rates,
        daily_transaction_cost_fractions=daily_transaction_cost_fractions,
    )

    return {
        "strategy_display_name":                  "Equal Weight (all 36)",
        "cumulative_wealth_path":                 cumulative_wealth_path,
        "daily_gross_portfolio_return_rates":     daily_gross_portfolio_return_rates,
        "daily_transaction_cost_fractions":       daily_transaction_cost_fractions,
        "expert_probability_allocation_weights":  uniform_weight_history,
    }


def run_best_expert_in_hindsight_benchmark(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """
    Best Expert in Hindsight benchmark.

    Finds the one expert with the highest total return over the whole period, and
    follows only that one. Nobody could have known it in advance: it's what
    regret compares the learner with.

    Transaction costs for a single expert: c × |signal_t - signal_{t-1}|
    """
    cumulative_return_per_expert    = expert_trading_return_matrix.sum(axis=0)
    best_expert_index               = int(np.argmax(cumulative_return_per_expert))
    best_expert_label               = EXPERT_LABEL_ARRAY[best_expert_index]

    print(
        f"\n  [HINDSIGHT] Best expert: {best_expert_label}\n"
        f"                Sum of its daily returns: {cumulative_return_per_expert[best_expert_index]*100:.2f}%"
    )

    best_expert_daily_returns = expert_trading_return_matrix[:, best_expert_index]
    best_expert_daily_signals = expert_signal_matrix[:, best_expert_index]

    signal_absolute_changes             = np.abs(np.diff(best_expert_daily_signals, prepend=0.0))
    daily_transaction_cost_fractions    = transaction_cost_coefficient * signal_absolute_changes

    cumulative_wealth_path = _compound_daily_returns_to_wealth_path(
        daily_gross_portfolio_return_rates=best_expert_daily_returns,
        daily_transaction_cost_fractions=daily_transaction_cost_fractions,
    )

    return {
        "strategy_display_name":              "Best Expert (Hindsight)",
        "cumulative_wealth_path":             cumulative_wealth_path,
        "daily_gross_portfolio_return_rates": best_expert_daily_returns,
        "daily_transaction_cost_fractions":   daily_transaction_cost_fractions,
        "best_expert_index":                  best_expert_index,
        "best_expert_label":                  best_expert_label,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — PERFORMANCE METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_performance_metrics_for_strategy(
    cumulative_wealth_path: np.ndarray,
    daily_gross_return_rates: np.ndarray,
    daily_cost_fractions: np.ndarray,
) -> dict:
    """
    Compute every number of the performance table, for one strategy.

    The Sharpe ratio uses the ARITHMETIC mean of daily returns x 252, not CAGR.
    CAGR is already lower for volatile strategies (~= mean - sigma^2/2), so
    dividing it by sigma would punish volatility twice. The risk-free rate is 0.
    """
    total_trading_days      = len(cumulative_wealth_path)
    net_daily_return_rates  = daily_gross_return_rates - daily_cost_fractions
    number_of_years         = total_trading_days / TRADING_DAYS_PER_YEAR

    # CAGR says how the money grew. The arithmetic mean goes into the Sharpe ratio.
    total_return_fraction                  = cumulative_wealth_path[-1] / INITIAL_PORTFOLIO_WEALTH_DOLLARS - 1.0
    annualised_cagr_fraction               = (1.0 + total_return_fraction) ** (1.0 / number_of_years) - 1.0
    annualised_arithmetic_return_fraction  = float(np.mean(net_daily_return_rates)) * TRADING_DAYS_PER_YEAR

    annualised_volatility_fraction = float(np.std(net_daily_return_rates)) * np.sqrt(TRADING_DAYS_PER_YEAR)

    if annualised_volatility_fraction > 1e-10:
        sharpe_ratio = (
            (annualised_arithmetic_return_fraction - ANNUAL_RISK_FREE_RATE)
            / annualised_volatility_fraction
        )
    else:
        sharpe_ratio = 0.0

    # Maximum drawdown. The starting capital counts as the first peak.
    rolling_peak_values         = np.maximum.accumulate(
        np.maximum(cumulative_wealth_path, INITIAL_PORTFOLIO_WEALTH_DOLLARS)
    )
    drawdown_series             = (cumulative_wealth_path - rolling_peak_values) / rolling_peak_values
    maximum_drawdown_fraction   = float(drawdown_series.min())

    # Calmar ratio: yearly growth divided by the worst drop.
    calmar_ratio = (
        annualised_cagr_fraction / abs(maximum_drawdown_fraction)
        if abs(maximum_drawdown_fraction) > 1e-10
        else np.nan
    )

    average_daily_cost_fraction         = float(np.mean(daily_cost_fractions))
    annualised_cost_drag_fraction       = average_daily_cost_fraction * TRADING_DAYS_PER_YEAR

    return {
        "total_return_fraction":                   total_return_fraction,
        "annualised_cagr_fraction":                annualised_cagr_fraction,
        "annualised_arithmetic_return_fraction":   annualised_arithmetic_return_fraction,
        "annualised_volatility_fraction":          annualised_volatility_fraction,
        "sharpe_ratio_risk_free_zero":             sharpe_ratio,
        "maximum_drawdown_fraction":               maximum_drawdown_fraction,
        "calmar_ratio":                            calmar_ratio,
        "average_daily_cost_fraction":             average_daily_cost_fraction,
        "annualised_cost_drag_fraction":           annualised_cost_drag_fraction,
        "total_trading_days":                      total_trading_days,
        "number_of_years":                         number_of_years,
    }


def compute_rolling_annualised_sharpe_ratio(
    daily_gross_return_rates: np.ndarray,
    daily_cost_fractions: np.ndarray,
    rolling_window_size: int = ROLLING_SHARPE_WINDOW_SIZE_IN_DAYS,
) -> np.ndarray:
    """
    Compute the rolling annualised Sharpe ratio over a sliding window.

    Returns NaN for the first (rolling_window_size - 1) days.
    """
    net_daily_returns          = daily_gross_return_rates - daily_cost_fractions
    total_days                 = len(net_daily_returns)
    rolling_sharpe_series      = np.full(total_days, np.nan)

    for day_index in range(rolling_window_size - 1, total_days):
        window_net_returns     = net_daily_returns[day_index - rolling_window_size + 1 : day_index + 1]
        window_excess_returns  = window_net_returns - DAILY_RISK_FREE_RATE
        window_mean            = float(np.mean(window_excess_returns))
        window_std             = float(np.std(window_excess_returns))
        if window_std > 1e-10:
            rolling_sharpe_series[day_index] = (
                (window_mean / window_std) * np.sqrt(TRADING_DAYS_PER_YEAR)
            )

    return rolling_sharpe_series


def compute_drawdown_series_from_wealth_path(
    cumulative_wealth_path: np.ndarray,
) -> np.ndarray:
    """Compute the drawdown at each day as fraction below rolling peak."""
    rolling_peak = np.maximum.accumulate(
        np.maximum(cumulative_wealth_path, INITIAL_PORTFOLIO_WEALTH_DOLLARS)
    )
    return (cumulative_wealth_path - rolling_peak) / rolling_peak


def compute_herfindahl_weight_concentration_index(
    expert_weight_history: np.ndarray,
) -> np.ndarray:
    """
    Compute the Herfindahl–Hirschman Index (HHI) per day.

    HHI = Sum_k w_k^2 in [1/K, 1].
        HHI = 1/K -> perfectly uniform (maximally diversified).
        HHI = 1.0 -> all weight on one expert (fully concentrated).

    Returns:
        hhi_series : (T,) — one scalar per trading day.
    """
    # weight_history has shape (T+1, K); use rows 0..T-1 (trading-day weights)
    trading_day_weights = expert_weight_history[:-1]   # (T, K)
    herfindahl_index_per_day = np.sum(trading_day_weights ** 2, axis=1)
    return herfindahl_index_per_day


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_cumulative_wealth_comparison(
    all_strategy_results: dict,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 1: Cumulative wealth comparison for all 7 strategies and benchmarks.
    """
    fig, ax = plt.subplots(figsize=(13, 6))

    for strategy_name, result in all_strategy_results.items():
        wealth  = result["cumulative_wealth_path"]
        color   = BENCHMARK_COLOR_MAP.get(strategy_name, "#FFFFFF")
        is_hero = "AdaHedge" in strategy_name

        ax.plot(
            return_day_date_index, wealth,
            color=color,
            linewidth=2.6 if is_hero else 1.4,
            alpha=1.0 if is_hero else 0.72,
            zorder=10 if is_hero else 3,
            label=strategy_name,
        )

    ax.axhline(
        y=INITIAL_PORTFOLIO_WEALTH_DOLLARS, color=_SPINE,
        linewidth=0.9, linestyle="--", alpha=0.5, label="Initial capital"
    )
    ax.legend(loc="upper left", fontsize=8, borderpad=0.6, labelspacing=0.4)
    _apply_dark_axis_styling(
        ax,
        title="Cumulative Portfolio Wealth — US Sector ETFs (2019–2026)",
        xlabel="Date",
        ylabel=f"Wealth (USD, starting from ${INITIAL_PORTFOLIO_WEALTH_DOLLARS:,.0f})",
    )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.tight_layout()
    _save_plot_to_directory(fig, "trading-01-cumulative-wealth")


def plot_weight_evolution_heatmaps(
    adahedge_weight_history: np.ndarray,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 2: AdaHedge weight evolution — three-panel heatmap.

    Panels:
        Top (full):          36-expert weight matrix  (T × 36)
        Bottom-left:         Strategy marginal        (T × 4)  [sum by strategy]
        Bottom-right:        Asset marginal           (T × 9)  [sum by ETF]

    36 rows are hard to read, so the two lower panels add them up: which
    strategies, and which sectors, AdaHedge puts its money in.
    """
    total_return_days = adahedge_weight_history.shape[0] - 1
    weights           = adahedge_weight_history[:total_return_days]   # (T, 36)

    # Compute strategy marginal: sum weights over all assets for each strategy
    strategy_marginal_weights = np.zeros((total_return_days, NUMBER_OF_STRATEGY_TYPES))
    for strategy_index in range(NUMBER_OF_STRATEGY_TYPES):
        strategy_mask = (EXPERT_STRATEGY_INDEX_ARRAY == strategy_index)
        strategy_marginal_weights[:, strategy_index] = weights[:, strategy_mask].sum(axis=1)

    # Compute asset marginal: sum weights over all strategies for each asset
    asset_marginal_weights = np.zeros((total_return_days, NUMBER_OF_ASSETS_IN_BASKET))
    for asset_index in range(NUMBER_OF_ASSETS_IN_BASKET):
        asset_mask = (EXPERT_ASSET_INDEX_ARRAY == asset_index)
        asset_marginal_weights[:, asset_index] = weights[:, asset_mask].sum(axis=1)

    # Custom colormap: dark navy -> vivid magenta (matching hero colour)
    adahedge_heatmap_colormap = LinearSegmentedColormap.from_list(
        "adahedge_heatmap", [_PANEL, "#7B2D8B", COLOR_ADAHEDGE], N=256
    )

    # Select x-axis tick positions (about 12 evenly spaced date labels)
    date_tick_indices = np.linspace(0, total_return_days - 1, 12, dtype=int)
    date_tick_labels  = [
        return_day_date_index[i].strftime("%Y-%m") for i in date_tick_indices
    ]

    # Short expert labels for the y-axis of the full heatmap
    expert_short_labels = [
        f"{ALL_STRATEGY_TYPES[si].split('_')[0][:3]}|{SECTOR_ETF_TICKERS[ai]}"
        for si in range(NUMBER_OF_STRATEGY_TYPES)
        for ai in range(NUMBER_OF_ASSETS_IN_BASKET)
    ]

    fig = plt.figure(figsize=(18, 13))
    grid_spec = gridspec.GridSpec(
        2, 2, height_ratios=[2.2, 1.0], hspace=0.38, wspace=0.30,
        figure=fig
    )

    # ── Panel A: full 36-expert heatmap ───────────────────────────────────────
    ax_full = fig.add_subplot(grid_spec[0, :])   # spans both columns
    max_weight_for_scale = max(weights.max(), 1.0 / TOTAL_NUMBER_OF_EXPERTS * 3)

    image_full = ax_full.imshow(
        weights.T, aspect="auto",
        cmap=adahedge_heatmap_colormap,
        vmin=0, vmax=max_weight_for_scale,
        interpolation="nearest",
    )
    ax_full.set_yticks(range(TOTAL_NUMBER_OF_EXPERTS))
    ax_full.set_yticklabels(expert_short_labels, fontsize=5.5)
    ax_full.set_xticks(date_tick_indices)
    ax_full.set_xticklabels(date_tick_labels, rotation=40, ha="right", fontsize=7)
    ax_full.set_title("AdaHedge Expert Weights — All 36 Experts", fontweight="bold", pad=8)
    ax_full.set_xlabel("Date", labelpad=5)
    ax_full.set_ylabel("Expert (Strategy | ETF)", labelpad=5)
    fig.colorbar(image_full, ax=ax_full, fraction=0.008, pad=0.01, label="Weight w_t^e")

    # ── Panel B: strategy marginal ─────────────────────────────────────────────
    ax_strategy = fig.add_subplot(grid_spec[1, 0])
    strategy_short_labels = [s.replace("_", " ") for s in ALL_STRATEGY_TYPES]

    image_strategy = ax_strategy.imshow(
        strategy_marginal_weights.T, aspect="auto",
        cmap=adahedge_heatmap_colormap, vmin=0, vmax=1,
        interpolation="nearest",
    )
    ax_strategy.set_yticks(range(NUMBER_OF_STRATEGY_TYPES))
    ax_strategy.set_yticklabels(strategy_short_labels, fontsize=8)
    ax_strategy.set_xticks(date_tick_indices)
    ax_strategy.set_xticklabels(date_tick_labels, rotation=40, ha="right", fontsize=7)
    ax_strategy.set_title("Strategy Marginal  (Sum weight by strategy)", fontweight="bold", pad=6)
    ax_strategy.set_xlabel("Date", labelpad=5)
    ax_strategy.set_ylabel("Strategy", labelpad=5)
    fig.colorbar(image_strategy, ax=ax_strategy, fraction=0.035, pad=0.02, label="Sum weight")

    # ── Panel C: asset (ETF) marginal ─────────────────────────────────────────
    ax_asset = fig.add_subplot(grid_spec[1, 1])

    image_asset = ax_asset.imshow(
        asset_marginal_weights.T, aspect="auto",
        cmap=adahedge_heatmap_colormap, vmin=0, vmax=1,
        interpolation="nearest",
    )
    ax_asset.set_yticks(range(NUMBER_OF_ASSETS_IN_BASKET))
    ax_asset.set_yticklabels(SECTOR_ETF_TICKERS, fontsize=8)
    ax_asset.set_xticks(date_tick_indices)
    ax_asset.set_xticklabels(date_tick_labels, rotation=40, ha="right", fontsize=7)
    ax_asset.set_title("Asset Marginal  (Sum weight by ETF)", fontweight="bold", pad=6)
    ax_asset.set_xlabel("Date", labelpad=5)
    ax_asset.set_ylabel("ETF", labelpad=5)
    fig.colorbar(image_asset, ax=ax_asset, fraction=0.035, pad=0.02, label="Sum weight")

    fig.suptitle(
        "AdaHedge Weight Evolution Heatmaps — Full + Strategy + Asset Marginals",
        fontsize=13, fontweight="bold", color=_TITLE, y=1.005,
    )
    _save_plot_to_directory(fig, "trading-02-weight-heatmaps")


def plot_net_asset_positions_overlaid_on_prices(
    adahedge_weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
    price_matrix: np.ndarray,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 3: AdaHedge net asset positions overlaid on normalised ETF prices.

    For each of the 9 ETFs, shows:
        Left y-axis:  normalised price (price / price on first return day = 1.0)
        Right y-axis: net portfolio position (magenta fill = long, blue fill = short)
    """
    net_position_per_asset_over_time = compute_net_positions_per_asset(
        adahedge_weight_history, expert_signal_matrix
    )

    # Normalise prices to 1.0 on the first return day (row 1 of price_matrix)
    first_day_prices    = price_matrix[1, :]           # shape (N_assets,)
    normalised_prices   = price_matrix[1:] / first_day_prices[np.newaxis, :]  # (T, N_assets)

    number_of_subplot_columns = 3
    number_of_subplot_rows    = (NUMBER_OF_ASSETS_IN_BASKET + number_of_subplot_columns - 1) \
                                 // number_of_subplot_columns

    fig, subplot_axes = plt.subplots(
        number_of_subplot_rows, number_of_subplot_columns,
        figsize=(16, 4.5 * number_of_subplot_rows),
    )
    subplot_axes_flat = subplot_axes.ravel()

    for asset_index, ticker_symbol in enumerate(SECTOR_ETF_TICKERS):
        ax_price    = subplot_axes_flat[asset_index]
        ax_position = ax_price.twinx()

        # ETF normalised price
        ax_price.plot(
            return_day_date_index,
            normalised_prices[:, asset_index],
            color=COLOR_BUYHOLD_EW, linewidth=1.3, alpha=0.85, label="Norm. Price",
        )

        # Net position: positive (long) and negative (short) as filled areas
        asset_net_positions = net_position_per_asset_over_time[:, asset_index]

        ax_position.fill_between(
            return_day_date_index, 0, asset_net_positions,
            where=(asset_net_positions >= 0),
            color=COLOR_ADAHEDGE, alpha=0.38, label="Long (net > 0)",
        )
        ax_position.fill_between(
            return_day_date_index, 0, asset_net_positions,
            where=(asset_net_positions < 0),
            color=COLOR_HEDGE_WORST, alpha=0.38, label="Short (net < 0)",
        )
        ax_position.axhline(y=0, color=_SPINE, linewidth=0.7, linestyle="--")
        ax_position.set_ylim(-1.05, 1.05)
        ax_position.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax_position.tick_params(axis="y", labelsize=7, colors=COLOR_ADAHEDGE)
        ax_position.set_ylabel("Net Position", color=COLOR_ADAHEDGE, fontsize=7, labelpad=4)

        ax_price.set_title(
            f"{ticker_symbol} — {SECTOR_ETF_DISPLAY_NAMES[ticker_symbol]}",
            fontweight="bold", fontsize=9,
        )
        ax_price.set_xlabel("Date", fontsize=7, labelpad=4)
        ax_price.set_ylabel("Norm. Price", color=COLOR_BUYHOLD_EW, fontsize=7, labelpad=4)
        ax_price.tick_params(axis="x", rotation=30, labelsize=7)
        ax_price.tick_params(axis="y", labelsize=7, colors=COLOR_BUYHOLD_EW)
        ax_price.spines["top"].set_visible(False)
        ax_price.grid(True, linewidth=0.4, alpha=0.7)

    # Hide unused subplot cells
    for unused_idx in range(NUMBER_OF_ASSETS_IN_BASKET, len(subplot_axes_flat)):
        subplot_axes_flat[unused_idx].set_visible(False)

    fig.suptitle(
        "AdaHedge Net Asset Positions Overlaid on Normalised ETF Prices",
        fontsize=12, fontweight="bold", color=_TITLE, y=1.01,
    )
    fig.tight_layout()
    _save_plot_to_directory(fig, "trading-03-net-positions")


def plot_rolling_sharpe_ratio_comparison(
    all_strategy_results: dict,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 4: Rolling 60-day Sharpe ratio comparison for all strategies.
    """
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axhline(y=0, color=_SPINE, linewidth=0.8, linestyle="--", alpha=0.5)

    for strategy_name, result in all_strategy_results.items():
        rolling_sharpe  = compute_rolling_annualised_sharpe_ratio(
            daily_gross_return_rates=result["daily_gross_portfolio_return_rates"],
            daily_cost_fractions=result["daily_transaction_cost_fractions"],
        )
        color   = BENCHMARK_COLOR_MAP.get(strategy_name, "#FFFFFF")
        is_hero = "AdaHedge" in strategy_name

        ax.plot(
            return_day_date_index, rolling_sharpe,
            color=color,
            linewidth=2.4 if is_hero else 1.2,
            alpha=1.0 if is_hero else 0.65,
            zorder=10 if is_hero else 3,
            label=strategy_name,
        )

    ax.legend(loc="lower right", fontsize=8, borderpad=0.6, labelspacing=0.4)
    _apply_dark_axis_styling(
        ax,
        title=(
            f"Rolling {ROLLING_SHARPE_WINDOW_SIZE_IN_DAYS}-Day Sharpe Ratio "
            "(Risk-Free Rate = 0)"
        ),
        xlabel="Date",
        ylabel=f"Annualised Sharpe (rolling {ROLLING_SHARPE_WINDOW_SIZE_IN_DAYS}d)",
    )
    fig.tight_layout()
    _save_plot_to_directory(fig, "trading-04-rolling-sharpe")


def plot_drawdown_comparison(
    all_strategy_results: dict,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 5: Portfolio drawdown over time for all strategies.
    """
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axhline(y=0, color=_SPINE, linewidth=0.7, alpha=0.4)

    for strategy_name, result in all_strategy_results.items():
        drawdown_series = compute_drawdown_series_from_wealth_path(
            result["cumulative_wealth_path"]
        ) * 100.0   # convert to percent

        color   = BENCHMARK_COLOR_MAP.get(strategy_name, "#FFFFFF")
        is_hero = "AdaHedge" in strategy_name

        ax.plot(
            return_day_date_index, drawdown_series,
            color=color,
            linewidth=2.4 if is_hero else 1.2,
            alpha=1.0 if is_hero else 0.65,
            zorder=10 if is_hero else 3,
            label=strategy_name,
        )

    ax.legend(loc="lower left", fontsize=8, borderpad=0.6, labelspacing=0.4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    _apply_dark_axis_styling(
        ax, title="Portfolio Drawdown Over Time",
        xlabel="Date", ylabel="Drawdown (%)",
    )
    fig.tight_layout()
    _save_plot_to_directory(fig, "trading-05-drawdowns")


def plot_regret_vs_number_of_experts_sensitivity(
    loss_matrix: np.ndarray,
) -> None:
    """
    Plot 6: Sensitivity — AdaHedge realised regret vs. number of experts N.

    For each N in {1, 2, 4, 8, 16, 36}, randomly samples N experts from
    the full set of 36 and runs AdaHedge on their loss submatrix.  Repeats
    for 15 random subsets (to average over sampling noise) and plots mean ± std.

    The dashed line is the highest regret Lemma 4 allows for the number of
    segments each run used. The script stops if a run ever crosses it.
    """
    expert_subset_sizes_to_evaluate  = [1, 2, 4, 8, 16, 36]
    number_of_random_trials_per_size = 15

    print("\n  [SENSITIVITY] Regret vs. N experts ...")

    mean_final_regrets_per_n    = []
    std_final_regrets_per_n     = []
    theoretical_bounds_per_n    = []

    for number_of_experts_in_subset in expert_subset_sizes_to_evaluate:
        regrets_across_trials = []
        theory_bounds_across_trials = []

        for _ in range(number_of_random_trials_per_size):
            sampled_expert_indices = numpy_rng_phase2.choice(
                TOTAL_NUMBER_OF_EXPERTS,
                size=number_of_experts_in_subset,
                replace=False,
            )
            sampled_loss_submatrix = loss_matrix[:, sampled_expert_indices]

            if number_of_experts_in_subset == 1:
                # The only expert is also the best one, so regret is 0. AdaHedge
                # can't run here: ln(1) = 0 makes the budget 0, and eta would be
                # halved every round until it is 0.
                regrets_across_trials.append(0.0)
                theory_bounds_across_trials.append(0.0)
            else:
                trial_adahedge_result = run_adahedge_algorithm(
                    loss_matrix=sampled_loss_submatrix,
                    segment_learning_rate_decay_factor=2.0,
                )
                regrets_across_trials.append(
                    float(trial_adahedge_result["cumulative_regret_of_learner"][-1])
                )

                trial_theory_bound = compute_adahedge_regret_limit(
                    number_of_segments_used=trial_adahedge_result["total_number_of_segments_used"],
                    total_number_of_experts=number_of_experts_in_subset,
                )
                assert regrets_across_trials[-1] < trial_theory_bound, (
                    f"Regret {regrets_across_trials[-1]:.4f} is above "
                    f"{trial_theory_bound:.4f}, the most Lemma 4 allows"
                )
                theory_bounds_across_trials.append(trial_theory_bound)

        mean_regret       = float(np.mean(regrets_across_trials))
        std_regret        = float(np.std(regrets_across_trials))
        mean_theory_bound = float(np.mean(theory_bounds_across_trials))

        mean_final_regrets_per_n.append(mean_regret)
        std_final_regrets_per_n.append(std_regret)
        theoretical_bounds_per_n.append(mean_theory_bound)

        print(
            f"    N={number_of_experts_in_subset:2d}: "
            f"mean_regret={mean_regret:.2f} ± {std_regret:.2f}  "
            f"(highest possible: {mean_theory_bound:.2f})"
        )

    expert_count_array    = np.array(expert_subset_sizes_to_evaluate, dtype=float)
    mean_regrets_array    = np.array(mean_final_regrets_per_n)
    std_regrets_array     = np.array(std_final_regrets_per_n)
    theory_bounds_array   = np.array(theoretical_bounds_per_n)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        expert_count_array, theory_bounds_array,
        color=COLOR_THEORETICAL, linestyle="--", linewidth=1.8,
        label="Highest regret possible (Lemma 4)",
        zorder=2,
    )
    ax.errorbar(
        expert_count_array, mean_regrets_array,
        yerr=std_regrets_array,
        color=COLOR_ADAHEDGE, linewidth=2.2,
        marker="o", markersize=7,
        capsize=4, capthick=1.5, elinewidth=1.2,
        label=(
            f"AdaHedge realised regret "
            f"(mean ± std, {number_of_random_trials_per_size} random subsets)"
        ),
        zorder=5,
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(expert_subset_sizes_to_evaluate)
    ax.set_xticklabels([str(n) for n in expert_subset_sizes_to_evaluate])
    ax.legend(loc="upper left", fontsize=9, borderpad=0.6)
    _apply_dark_axis_styling(
        ax,
        title="Sensitivity: AdaHedge Regret vs. Number of Experts N",
        xlabel="Number of Experts N  (log₂ scale)",
        ylabel=r"Final Cumulative Regret $R_T$",
    )
    fig.tight_layout()
    _save_plot_to_directory(fig, "trading-06-regret-vs-n-experts")


def plot_transaction_cost_sweep_analysis(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    adahedge_weight_history: np.ndarray,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 7: Cost sweep — AdaHedge wealth and Sharpe for c in {0, 5, 10, 25 bps}.

    How much of the result is costs? The weights are the same at every level,
    because the learner never sees costs. Only what's taken off changes. The
    thicker line is the 10 bp the rest of the project uses.
    """
    total_number_of_return_days = expert_trading_return_matrix.shape[0]

    daily_gross_portfolio_return_rates = np.array([
        float(np.dot(adahedge_weight_history[day_idx], expert_trading_return_matrix[day_idx]))
        for day_idx in range(total_number_of_return_days)
    ])

    cost_level_display_labels = ["c=0  (no cost)", "c=5bp", "c=10bp  (base)", "c=25bp"]
    cost_level_line_colors    = ["#06D6A0", "#FFD166", "#F72585", "#FF4D00"]

    print("\n  [COST SWEEP] c in {0, 5, 10, 25 bp} ...")

    fig, (ax_wealth, ax_sharpe) = plt.subplots(1, 2, figsize=(16, 5))

    for cost_coefficient, line_color, display_label in zip(
        TRANSACTION_COST_SWEEP_LEVELS, cost_level_line_colors, cost_level_display_labels
    ):
        daily_cost_fractions = compute_daily_transaction_costs_on_net_positions(
            expert_weight_history=adahedge_weight_history,
            expert_signal_matrix=expert_signal_matrix,
            transaction_cost_coefficient=cost_coefficient,
        )
        wealth_path    = _compound_daily_returns_to_wealth_path(
            daily_gross_portfolio_return_rates, daily_cost_fractions
        )
        rolling_sharpe = compute_rolling_annualised_sharpe_ratio(
            daily_gross_return_rates=daily_gross_portfolio_return_rates,
            daily_cost_fractions=daily_cost_fractions,
        )
        performance_metrics = compute_all_performance_metrics_for_strategy(
            cumulative_wealth_path=wealth_path,
            daily_gross_return_rates=daily_gross_portfolio_return_rates,
            daily_cost_fractions=daily_cost_fractions,
        )

        is_base_case = abs(cost_coefficient - TRANSACTION_COST_BASE_COEFFICIENT) < 1e-6
        line_width   = 2.5 if is_base_case else 1.4

        ann_ret_pct  = performance_metrics["annualised_cagr_fraction"] * 100
        sharpe_value = performance_metrics["sharpe_ratio_risk_free_zero"]

        ax_wealth.plot(
            return_day_date_index, wealth_path,
            color=line_color, linewidth=line_width,
            label=f"{display_label}  (ann.ret={ann_ret_pct:.1f}%)",
        )
        ax_sharpe.plot(
            return_day_date_index, rolling_sharpe,
            color=line_color, linewidth=line_width,
            label=f"{display_label}  (Sharpe={sharpe_value:.2f})",
        )

        print(
            f"    {display_label:<20} -> ann.ret={ann_ret_pct:.2f}%, "
            f"Sharpe={sharpe_value:.3f}, "
            f"max_DD={performance_metrics['maximum_drawdown_fraction']*100:.1f}%"
        )

    ax_wealth.axhline(
        y=INITIAL_PORTFOLIO_WEALTH_DOLLARS, color=_SPINE,
        linewidth=0.8, linestyle="--", alpha=0.5,
    )
    ax_wealth.legend(fontsize=8, loc="upper left")
    ax_wealth.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    _apply_dark_axis_styling(
        ax_wealth,
        title="Cost Sweep — AdaHedge Cumulative Wealth",
        xlabel="Date",
        ylabel=f"Wealth (USD, start=${INITIAL_PORTFOLIO_WEALTH_DOLLARS:,.0f})",
    )

    ax_sharpe.axhline(y=0, color=_SPINE, linewidth=0.8, linestyle="--", alpha=0.5)
    ax_sharpe.legend(fontsize=8, loc="upper left")
    _apply_dark_axis_styling(
        ax_sharpe,
        title=f"Cost Sweep — Rolling {ROLLING_SHARPE_WINDOW_SIZE_IN_DAYS}d Sharpe",
        xlabel="Date",
        ylabel="Annualised Sharpe (Risk-Free=0)",
    )

    fig.suptitle(
        "AdaHedge Sensitivity to Transaction Costs  "
        "[c in {0, 5bp, 10bp, 25bp} per unit net turnover]",
        fontsize=12, fontweight="bold", color=_TITLE, y=1.015,
    )
    fig.tight_layout()
    _save_plot_to_directory(fig, "trading-07-cost-sweep")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 10 — METRICS TABLE + REPORT
# ══════════════════════════════════════════════════════════════════════════════

def split_adahedge_return_into_parts(
    adahedge_result: dict,
    equal_weight_result: dict,
) -> list[tuple[str, float, float]]:
    """
    Split AdaHedge's return a year into three parts that add up to it.

        1. What the 36 experts make on average, before costs.
        2. What AdaHedge adds or loses by weighting them differently.
        3. Its trading costs.

    These are daily returns summed up, not compounded, so that the parts add up.

    Returns:
        (name, percent a year, two standard errors) for each part and the total.
        The standard error treats days as independent. If a part is smaller
        than two of them, it could be chance.
    """
    average_expert = equal_weight_result["daily_gross_portfolio_return_rates"]
    adahedge_gross = adahedge_result["daily_gross_portfolio_return_rates"]
    costs          = adahedge_result["daily_transaction_cost_fractions"]

    parts = [
        ("Average of the 36 experts, before costs", average_expert),
        ("AdaHedge's weights instead of equal ones", adahedge_gross - average_expert),
        ("Trading costs", -costs),
        ("Total", adahedge_gross - costs),
    ]
    percent_a_year = 100.0 * TRADING_DAYS_PER_YEAR
    return [
        (
            name,
            float(np.mean(daily)) * percent_a_year,
            2.0 * float(np.std(daily)) / np.sqrt(len(daily)) * percent_a_year,
        )
        for name, daily in parts
    ]


def print_and_save_performance_metrics_table(
    all_strategy_results: dict,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Print the performance table and the split of AdaHedge's return, and save
    both to reports/.

    Columns: CAGR%, Ann.Vol%, Sharpe (arith.mean), MaxDD%, Calmar, Ann.Cost%
    """
    separator_line = "=" * 98
    divider_line   = "-" * 98

    lines = [
        "AdaHedge on 9 US sector ETFs, compared with 6 other strategies",
        f"{return_day_date_index[0].date()} to {return_day_date_index[-1].date()}, "
        f"{len(return_day_date_index)} trading days, "
        f"{TRANSACTION_COST_BASE_COEFFICIENT * 10_000:.0f} basis points per trade",
        separator_line,
        f"{'Strategy':<38} {'CAGR%':>9} {'Ann.Vol%':>9} {'Sharpe':>8} "
        f"{'MaxDD%':>8} {'Calmar':>8} {'Ann.Cost%':>10}",
        divider_line,
    ]

    for strategy_name, result in all_strategy_results.items():
        metrics = compute_all_performance_metrics_for_strategy(
            cumulative_wealth_path=result["cumulative_wealth_path"],
            daily_gross_return_rates=result["daily_gross_portfolio_return_rates"],
            daily_cost_fractions=result["daily_transaction_cost_fractions"],
        )
        calmar_display = (
            f"{metrics['calmar_ratio']:.2f}" if not np.isnan(metrics["calmar_ratio"]) else "N/A"
        )
        lines.append(
            f"{strategy_name:<38} "
            f"{metrics['annualised_cagr_fraction']*100:>9.2f} "
            f"{metrics['annualised_volatility_fraction']*100:>9.2f} "
            f"{metrics['sharpe_ratio_risk_free_zero']:>8.3f} "
            f"{metrics['maximum_drawdown_fraction']*100:>8.2f} "
            f"{calmar_display:>8} "
            f"{metrics['annualised_cost_drag_fraction']*100:>10.3f}"
        )

    lines += [
        separator_line,
        "CAGR: the steady yearly growth that gives the same end result.",
        "Sharpe: average daily return x 252, divided by the volatility, with a risk-free rate",
        "of 0. Any higher rate would lower them all, the calm strategies most.",
        "",
        "Where AdaHedge's return comes from, in % a year (summed, not compounded)",
        divider_line,
    ]
    for name, percent_a_year, two_standard_errors in split_adahedge_return_into_parts(
        adahedge_result=all_strategy_results["AdaHedge (phi=2)"],
        equal_weight_result=all_strategy_results["Equal Weight (all 36)"],
    ):
        lines.append(f"{name:<45} {percent_a_year:>7.1f}   +- {two_standard_errors:.1f}")
    lines += [
        divider_line,
        "+-: two standard errors. A part smaller than that could be chance.",
    ]

    report_text = "\n".join(lines) + "\n"
    print("\n" + report_text)

    report_output_path = os.path.join(REPORTS_DIR, "trading-performance-metrics.txt")
    with open(report_output_path, "w", encoding="utf-8", newline="\n") as report_file:
        report_file.write(report_text)

    print(f"  [SAVED] {report_output_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 11 — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    The whole backtest, in this order:
        1.  Run all 5 automated verification tests.
        2.  Download / load ETF price data from 1998 on.
        3.  Compute daily returns.
        4.  Build the 36-expert signal matrix.
        5.  Take R_max from 1999-2018, then keep only the days from 2019 on.
        6.  Run AdaHedge and the 6 strategies it is compared with.
        7.  Print and save the performance metrics table.
        8.  Generate the plots and run the two sensitivity analyses.
    """
    print("\n" + "=" * 72)
    print("  Phase 2 — Algorithmic Trading Extension")
    print(f"  Asset basket : {', '.join(SECTOR_ETF_TICKERS)}  ({NUMBER_OF_ASSETS_IN_BASKET} ETFs)")
    print(f"  Strategies   : {', '.join(ALL_STRATEGY_TYPES)}")
    print(f"  Experts      : {TOTAL_NUMBER_OF_EXPERTS}  (= {NUMBER_OF_STRATEGY_TYPES} × {NUMBER_OF_ASSETS_IN_BASKET})")
    print(f"  Initial wealth: ${INITIAL_PORTFOLIO_WEALTH_DOLLARS:,.0f}")
    print(f"  Cost base    : {TRANSACTION_COST_BASE_COEFFICIENT*10000:.0f} bp  "
          f"| sweep: {[int(c*10000) for c in TRANSACTION_COST_SWEEP_LEVELS]} bp")
    print("=" * 72)

    # ── Step 1: Automated tests ────────────────────────────────────────────────
    run_all_automated_verification_tests()

    # ── Step 2: Data acquisition ───────────────────────────────────────────────
    price_matrix, full_price_date_index = download_or_load_etf_adjusted_close_prices()
    total_number_of_price_rows   = price_matrix.shape[0]
    total_number_of_return_days  = total_number_of_price_rows - 1

    # Return day t runs from price t to price t+1. The first traded day starts at
    # the first closing price of 2019.
    first_trading_day_index = int(
        full_price_date_index.searchsorted(pd.Timestamp(TRADING_START_DATE))
    )
    return_day_date_index = full_price_date_index[first_trading_day_index + 1:]

    print(
        f"\n  [INFO] Return days: {total_number_of_return_days} in total, "
        f"{first_trading_day_index} to set scales, "
        f"{total_number_of_return_days - first_trading_day_index} to trade"
    )

    # ── Step 3: Daily asset returns ────────────────────────────────────────────
    asset_daily_return_matrix = compute_daily_simple_returns_from_prices(price_matrix)

    # ── Step 4: Signal matrix ──────────────────────────────────────────────────
    expert_signal_matrix = build_full_expert_signal_matrix(price_matrix)

    # ── Step 5: Trading returns and loss matrix ────────────────────────────────
    expert_trading_return_matrix = compute_expert_trading_return_matrix(
        expert_signal_matrix=expert_signal_matrix,
        asset_daily_return_matrix=asset_daily_return_matrix,
    )

    clipped_r_max = compute_r_max_from_past_returns(
        expert_trading_return_matrix, first_trading_day_index
    )

    # The scales are set. From here on only the traded days exist.
    price_matrix                 = price_matrix[first_trading_day_index:]
    asset_daily_return_matrix    = asset_daily_return_matrix[first_trading_day_index:]
    expert_signal_matrix         = expert_signal_matrix[first_trading_day_index:]
    expert_trading_return_matrix = expert_trading_return_matrix[first_trading_day_index:]
    total_number_of_return_days  = expert_signal_matrix.shape[0]

    loss_matrix = map_trading_returns_to_unit_interval_loss_matrix(
        expert_trading_return_matrix=expert_trading_return_matrix,
        maximum_return_bound=clipped_r_max,
    )
    print(
        f"\n  [LOSS] Matrix shape={loss_matrix.shape}, "
        f"range=[{loss_matrix.min():.4f}, {loss_matrix.max():.4f}], "
        f"mean={loss_matrix.mean():.4f}, "
        f"clipped={np.mean(np.abs(expert_trading_return_matrix) > clipped_r_max)*100:.2f}%"
    )
    best_expert_by_loss   = int(np.argmin(loss_matrix.sum(axis=0)))
    best_expert_by_return = int(np.argmax(expert_trading_return_matrix.sum(axis=0)))
    assert best_expert_by_loss == best_expert_by_return, (
        "Clipping changed which expert is best, so regret would be measured "
        "against the wrong one"
    )

    # ── Step 6: Run all strategies ─────────────────────────────────────────────
    # The rate with the best guarantee for a horizon of T days.
    worst_case_optimal_learning_rate = np.sqrt(
        8.0 * np.log(TOTAL_NUMBER_OF_EXPERTS) / total_number_of_return_days
    )

    print("\n" + "-" * 60)
    print("  RUNNING BACKTEST STRATEGIES")
    print("-" * 60)

    all_strategy_results = {}

    print("  Running AdaHedge (phi=2) ...")
    adahedge_trading_result = run_adahedge_trading_strategy(
        expert_signal_matrix=expert_signal_matrix,
        expert_trading_return_matrix=expert_trading_return_matrix,
        loss_matrix=loss_matrix,
        transaction_cost_coefficient=TRANSACTION_COST_BASE_COEFFICIENT,
    )
    all_strategy_results["AdaHedge (phi=2)"] = adahedge_trading_result

    regret_limit = compute_adahedge_regret_limit(
        number_of_segments_used=adahedge_trading_result["total_number_of_segments_used"],
        total_number_of_experts=TOTAL_NUMBER_OF_EXPERTS,
    )
    adahedge_hhi = compute_herfindahl_weight_concentration_index(
        adahedge_trading_result["expert_probability_allocation_weights"]
    )
    print(
        f"    -> Final regret   : {adahedge_trading_result['cumulative_regret_of_learner'][-1]:.4f}\n"
        f"    -> Segments used  : {adahedge_trading_result['total_number_of_segments_used']}\n"
        f"    -> Highest regret possible (Lemma 4): {regret_limit:.4f}\n"
        f"    -> Mean HHI concentration: {np.mean(adahedge_hhi):.4f} "
        f"(equal weights = {1.0/TOTAL_NUMBER_OF_EXPERTS:.4f})"
    )

    # Fixed-eta Hedge variants
    for eta_label, eta_value in [
        ("Hedge eta=0.05",  0.05),
        ("Hedge eta=0.5",   0.50),
        ("Hedge eta=eta*(T)", worst_case_optimal_learning_rate),
    ]:
        print(f"  Running {eta_label}  (eta={eta_value:.5f}) ...")
        hedge_result = run_hedge_fixed_rate_trading_strategy(
            expert_signal_matrix=expert_signal_matrix,
            expert_trading_return_matrix=expert_trading_return_matrix,
            loss_matrix=loss_matrix,
            learning_rate_eta=eta_value,
            strategy_display_name=eta_label,
            transaction_cost_coefficient=TRANSACTION_COST_BASE_COEFFICIENT,
        )
        all_strategy_results[eta_label] = hedge_result

        hedge_hhi = compute_herfindahl_weight_concentration_index(
            hedge_result["expert_probability_allocation_weights"]
        )
        print(
            f"    -> Final regret   : {hedge_result['cumulative_regret_of_learner'][-1]:.4f}\n"
            f"    -> Mean HHI concentration: {np.mean(hedge_hhi):.4f}"
        )

    # Passive benchmarks
    print("  Running Buy-and-Hold EW ...")
    all_strategy_results["Buy-and-Hold EW"] = run_buy_and_hold_equal_weight_benchmark(
        asset_daily_return_matrix=asset_daily_return_matrix,
        transaction_cost_coefficient=TRANSACTION_COST_BASE_COEFFICIENT,
    )

    print("  Running Equal Weight ...")
    all_strategy_results["Equal Weight (all 36)"] = run_uniform_constant_rebalanced_portfolio_benchmark(
        expert_signal_matrix=expert_signal_matrix,
        expert_trading_return_matrix=expert_trading_return_matrix,
        transaction_cost_coefficient=TRANSACTION_COST_BASE_COEFFICIENT,
    )

    print("  Running Best Expert in Hindsight ...")
    all_strategy_results["Best Expert (Hindsight)"] = run_best_expert_in_hindsight_benchmark(
        expert_signal_matrix=expert_signal_matrix,
        expert_trading_return_matrix=expert_trading_return_matrix,
        transaction_cost_coefficient=TRANSACTION_COST_BASE_COEFFICIENT,
    )

    # ── Step 7: Performance metrics table ─────────────────────────────────────
    print_and_save_performance_metrics_table(all_strategy_results, return_day_date_index)

    # ── Step 8: Plots and sensitivity analyses ─────────────────────────────────
    print("\n" + "-" * 60)
    print("  GENERATING PLOTS")
    print("-" * 60)

    plot_cumulative_wealth_comparison(
        all_strategy_results=all_strategy_results,
        return_day_date_index=return_day_date_index,
    )

    plot_weight_evolution_heatmaps(
        adahedge_weight_history=adahedge_trading_result["expert_probability_allocation_weights"],
        return_day_date_index=return_day_date_index,
    )

    plot_net_asset_positions_overlaid_on_prices(
        adahedge_weight_history=adahedge_trading_result["expert_probability_allocation_weights"],
        expert_signal_matrix=expert_signal_matrix,
        price_matrix=price_matrix,
        return_day_date_index=return_day_date_index,
    )

    plot_rolling_sharpe_ratio_comparison(
        all_strategy_results=all_strategy_results,
        return_day_date_index=return_day_date_index,
    )

    plot_drawdown_comparison(
        all_strategy_results=all_strategy_results,
        return_day_date_index=return_day_date_index,
    )

    plot_regret_vs_number_of_experts_sensitivity(loss_matrix=loss_matrix)

    plot_transaction_cost_sweep_analysis(
        expert_signal_matrix=expert_signal_matrix,
        expert_trading_return_matrix=expert_trading_return_matrix,
        adahedge_weight_history=adahedge_trading_result["expert_probability_allocation_weights"],
        return_day_date_index=return_day_date_index,
    )

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  Phase 2 Backtest COMPLETE.")
    print(f"  Plots saved   -> {PLOTS_DIR}")
    print(f"  Metrics saved -> {REPORTS_DIR}")
    print("=" * 72)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
