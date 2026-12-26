"""
================================================================================
  Adaptive Hedge
  Machine Learning (Nicolò Cesa-Bianchi)
  University of Milan, A.Y. 2025/26

  Lets AdaHedge trade: it spreads money over 36 simple trading rules on nine US
  sector funds, and is compared with six other strategies.

  How it works:
    • Experts are traders: they take positions, they don't forecast prices.
    • Each expert is one rule on one fund. Its signal in [-1, 1] is the share of
      its money it holds in the fund, negative when it bets on a fall.
    • Its loss is (R_max - return) / (2 R_max), so the expert with the lowest
      total loss is the one with the highest total return.
    • Hedge and AdaHedge come from adahedge.py.

  What keeps the future out:
    • Prices start in December 1998. 1999-2018 only sets scales; trading runs from
      January 2019 to June 2026.
    • The signals are rescaled every 252 days, from past days only.
    • R_max, the size of a "big day", comes from the days before 2019.
    • tests/test_backtest.py changes later prices and checks that nothing moves.

  Reference:
    • "Adaptive Hedge" — van Erven et al., NeurIPS 2011.
================================================================================
"""

import os

import numpy as np
import pandas as pd
import yfinance as yf

from adahedge import (
    run_hedge_fixed_learning_rate,
    run_adahedge_algorithm,
    compute_adahedge_regret_limit,
)
import plot_style as style
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 0 — CONFIGURATION CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR     = os.path.join(PROJECT_ROOT, "figures")
DATASETS_DIR  = os.path.join(PROJECT_ROOT, "data")
REPORTS_DIR   = os.path.join(PROJECT_ROOT, "reports")
for _directory in (PLOTS_DIR, DATASETS_DIR, REPORTS_DIR):
    os.makedirs(_directory, exist_ok=True)

# ── Funds: nine US sector SPDR ETFs ───────────────────────────────────────────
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
SECTOR_ETF_TICKERS = list(SECTOR_ETF_DISPLAY_NAMES)
NUMBER_OF_ASSETS_IN_BASKET = len(SECTOR_ETF_TICKERS)   # 9

# ── Rules ─────────────────────────────────────────────────────────────────────
STRATEGY_MOMENTUM   = "Momentum_20d"
STRATEGY_MEANREV    = "MeanRev_20d"
STRATEGY_CROSSOVER  = "Trend_SMA10_50"
STRATEGY_BREAKOUT   = "Breakout_20d"
ALL_STRATEGY_TYPES  = [STRATEGY_MOMENTUM, STRATEGY_MEANREV, STRATEGY_CROSSOVER, STRATEGY_BREAKOUT]
NUMBER_OF_STRATEGY_TYPES = len(ALL_STRATEGY_TYPES)    # 4

# ── Experts: each rule on each fund ───────────────────────────────────────────
# Columns 0-8 are momentum on the nine funds, 9-17 mean reversion, and so on.
TOTAL_NUMBER_OF_EXPERTS = NUMBER_OF_STRATEGY_TYPES * NUMBER_OF_ASSETS_IN_BASKET   # 36
EXPERT_LABELS = [
    f"{strategy}|{ticker}" for strategy in ALL_STRATEGY_TYPES for ticker in SECTOR_ETF_TICKERS
]

# ── Dates ─────────────────────────────────────────────────────────────────────
# The nine funds started trading on 22 December 1998.
DATA_DOWNLOAD_START_DATE = "1998-12-01"
TRADING_START_DATE       = "2019-01-01"
DATA_DOWNLOAD_END_DATE   = "2026-06-30"
TRADING_DAYS_PER_YEAR    = 252

# ── Signal scales ─────────────────────────────────────────────────────────────
# The first 252 trading days are a warm-up to learn how large each indicator
# usually is. After that the scales are recomputed every 252 days.
BURN_IN_NUMBER_OF_TRADING_DAYS      = 252
CALIBRATION_UPDATE_INTERVAL_IN_DAYS = 252

# ── Transaction costs ─────────────────────────────────────────────────────────
# 10 basis points (0.1%) of the amount traded. The sweep repeats the backtest at
# other levels, to show how much of the result is costs.
TRANSACTION_COST_BASE_COEFFICIENT = 0.001
TRANSACTION_COST_SWEEP_LEVELS     = [0.0, 0.0005, 0.001, 0.0025]   # 0, 5, 10, 25 bp

# ── Size of a big day ─────────────────────────────────────────────────────────
# The 99.5th percentile instead of the maximum: one crash day would push all
# other losses close to 0.5, and AdaHedge could hardly tell experts apart.
RETURN_BOUND_CLIPPING_PERCENTILE = 99.5

INITIAL_PORTFOLIO_WEALTH_DOLLARS = 1000.0

# ── Names and colours in the plots ────────────────────────────────────────────
ADAHEDGE_NAME = "AdaHedge (phi=2)"
BENCHMARK_STYLES = {
    "Buy-and-Hold EW":         ("Buy-and-hold", style.INK),
    "Best Expert (Hindsight)": ("Best expert",  style.VIOLET),
    "Equal Weight (all 36)":   ("Equal weight", style.GREY),
    "Hedge eta=0.05":          ("η = 0.05",     style.TEAL),
    "Hedge eta=eta*(T)":       ("η*(T)",        style.BLUE),
    "Hedge eta=0.5":           ("η = 0.5",      style.OCHRE),
}

STRATEGY_DISPLAY_NAMES = {
    STRATEGY_MOMENTUM:  "Momentum",
    STRATEGY_MEANREV:   "Mean reversion",
    STRATEGY_CROSSOVER: "Trend",
    STRATEGY_BREAKOUT:  "Breakout",
}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — PRICES
# ══════════════════════════════════════════════════════════════════════════════

def _is_complete(prices: pd.DataFrame) -> bool:
    """True if all nine funds are there and the prices start in 1998, not years later."""
    latest_accepted_start = pd.Timestamp(DATA_DOWNLOAD_START_DATE) + pd.Timedelta(days=31)
    return (
        set(SECTOR_ETF_TICKERS) <= set(prices.columns)
        and len(prices) > 0
        and prices.index[0] <= latest_accepted_start
    )


def download_or_load_etf_adjusted_close_prices() -> tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Daily closing prices of the nine funds, corrected for splits and dividends.

    They come from data/etf-daily-prices.csv if it's complete, and from Yahoo Finance
    if not.

    Returns:
        price_matrix : shape (T+1, 9).
        dates        : the T+1 days they belong to.
    """
    cache_file_path = os.path.join(DATASETS_DIR, "etf-daily-prices.csv")
    if os.path.exists(cache_file_path):
        prices = pd.read_csv(cache_file_path, index_col=0, parse_dates=True)
        if _is_complete(prices):
            print(f"  [DATA] {len(prices)} days from {cache_file_path}")
            return prices[SECTOR_ETF_TICKERS].to_numpy(), pd.DatetimeIndex(prices.index)
        print("  [DATA] The saved prices miss a fund or the years before 2019")

    print(f"  [DATA] Downloading {DATA_DOWNLOAD_START_DATE} to {DATA_DOWNLOAD_END_DATE} from Yahoo Finance")
    downloaded = yf.download(
        tickers=SECTOR_ETF_TICKERS,
        start=DATA_DOWNLOAD_START_DATE,
        end=DATA_DOWNLOAD_END_DATE,
        auto_adjust=True,               # prices corrected for splits and dividends
        progress=False,
        threads=False,
    )
    if downloaded is None or downloaded.empty:
        raise ValueError("Yahoo Finance sent no prices. Check the connection and run it again.")

    # A fund without a price on some day keeps its last one. The days before the last
    # fund started have no price to keep.
    prices = downloaded["Close"][SECTOR_ETF_TICKERS].ffill().dropna()
    if not _is_complete(prices):
        raise ValueError(
            f"The scales need prices from {DATA_DOWNLOAD_START_DATE} on, and these start later. "
            f"Run it again: Yahoo may have sent an incomplete answer."
        )
    prices.to_csv(cache_file_path)
    print(f"  [DATA] {len(prices)} days saved to {cache_file_path}")
    return prices.to_numpy(), pd.DatetimeIndex(prices.index)


def compute_daily_simple_returns_from_prices(price_matrix: np.ndarray) -> np.ndarray:
    """The return of day t runs from price t to price t+1. Shape (T, funds)."""
    return (price_matrix[1:] - price_matrix[:-1]) / price_matrix[:-1]


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — SIGNALS
# ══════════════════════════════════════════════════════════════════════════════

def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """NaN where the denominator is 0, as in a month where the price never moved."""
    return numerator / np.where(denominator > 1e-10, denominator, np.nan)


def _compute_tanh_scales(indicator: np.ndarray) -> np.ndarray:
    """
    1 / (standard deviation of the indicator so far), so that a usual value becomes
    tanh(1) ~= 0.76 and only extreme ones get close to -1 or 1.

    Set on day 252 and again every 252 days, each time from all days BEFORE. Years
    like 2008 and 2020 made the indicators far larger, and a scale frozen in a calm
    year would leave the signals stuck near -1 and 1. Until day 252 the scale is 1.0,
    which makes the signals useless, so main() neither trades nor calibrates there.
    """
    scales = np.ones_like(indicator)
    for day in range(BURN_IN_NUMBER_OF_TRADING_DAYS, len(indicator), CALIBRATION_UPDATE_INTERVAL_IN_DAYS):
        spread = np.nanstd(indicator[:day], axis=0)
        scales[day:] = np.where(spread > 1e-10, 1.0 / np.maximum(spread, 1e-10), 1.0)
    return scales


def build_full_expert_signal_matrix(price_matrix: np.ndarray) -> np.ndarray:
    """
    The signals of all 36 experts, in [-1, 1].

    The signal of day t uses prices 0 to t, and earns the return from price t to
    price t+1. So it never sees the price that decides its return. It does assume
    you can still trade at the close it is computed from.

    Args:
        price_matrix : shape (T+1, 9).

    Returns:
        Shape (T, 36). 0, no position, while a rule has too little history.
    """
    prices = price_matrix[:-1]   # row t: the last price known on day t

    def last_prices(number_of_days: int) -> np.ndarray:
        """The latest prices on each day, oldest first. Shape (T, 9, number_of_days)."""
        no_price_yet = np.full((number_of_days - 1, prices.shape[1]), np.nan)
        return np.lib.stride_tricks.sliding_window_view(
            np.vstack([no_price_yet, prices]), number_of_days, axis=0
        )

    month = last_prices(20)
    price_20_days_ago = last_prices(21)[:, :, 0]
    average_10, average_50 = last_prices(10).mean(axis=2), last_prices(50).mean(axis=2)
    lowest, highest = month.min(axis=2), month.max(axis=2)

    # Momentum: what rose keeps rising.
    momentum = _divide(prices - price_20_days_ago, price_20_days_ago)
    # Mean reversion: what is far above its average comes back. Hence the minus.
    mean_reversion = -_divide(prices - month.mean(axis=2), month.std(axis=2))
    # Trend: the short average is above the long one.
    trend = _divide(average_10 - average_50, average_50)
    # Breakout: 1 at the highest price of the month, -1 at the lowest. No tanh needed.
    breakout = 2.0 * _divide(prices - lowest, highest - lowest) - 1.0

    # The same order as ALL_STRATEGY_TYPES.
    signals = np.hstack([
        *(np.tanh(_compute_tanh_scales(x) * x) for x in (momentum, mean_reversion, trend)),
        breakout,
    ])
    return np.nan_to_num(signals, nan=0.0)


def compute_expert_trading_return_matrix(
    expert_signal_matrix: np.ndarray,
    asset_daily_return_matrix: np.ndarray,
) -> np.ndarray:
    """What each expert earns: its signal times the return of its fund. Shape (T, 36)."""
    return expert_signal_matrix * np.tile(asset_daily_return_matrix, NUMBER_OF_STRATEGY_TYPES)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — RETURNS TO LOSSES
# ══════════════════════════════════════════════════════════════════════════════

def compute_r_max_from_past_returns(
    expert_trading_return_matrix: np.ndarray,
    first_trading_day_index: int,
) -> float:
    """
    R_max, the size of a big day: the 99.5th percentile of |return| between the
    warm-up year and the first traded day.

    Taken from the traded days, it would tell the learner how large their moves are
    going to be.
    """
    past_returns = expert_trading_return_matrix[
        BURN_IN_NUMBER_OF_TRADING_DAYS:first_trading_day_index
    ]
    return float(np.percentile(np.abs(past_returns), RETURN_BOUND_CLIPPING_PERCENTILE))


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
#  SECTION 4 — TRANSACTION COSTS
# ══════════════════════════════════════════════════════════════════════════════

def compute_net_positions_per_asset(
    expert_weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
) -> np.ndarray:
    """
    Net position in each fund: the sum of weight × signal over the experts on it.

    Args:
        expert_weight_history : (T, K) or (T+1, K) — row t is used for day t.
        expert_signal_matrix  : (T, K). Each block of nine columns is one rule on
                                the nine funds, in the order of SECTOR_ETF_TICKERS.

    Returns:
        (T, 9) — fraction of the portfolio, negative when short.
    """
    number_of_days = len(expert_signal_matrix)
    weighted_signals = expert_weight_history[:number_of_days] * expert_signal_matrix
    return weighted_signals.reshape(number_of_days, -1, NUMBER_OF_ASSETS_IN_BASKET).sum(axis=1)


def compute_daily_transaction_costs_on_net_positions(
    expert_weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
    transaction_cost_coefficient: float,
) -> np.ndarray:
    """
    Daily costs as a fraction of the portfolio: c × Sum_funds |position today - yesterday|.

    Costs are taken off AFTERWARDS. Hedge and AdaHedge learn from returns before
    costs, so they have NO reason to trade less, however expensive it gets. A learner
    that also counts its own switching costs is a different problem, and the regret
    limit of Lemma 4 doesn't cover it.

    MODEL ASSUMPTION: the amount traded is |target today - target yesterday|, as if
    the portfolio were still exactly at yesterday's target. In reality prices move the
    positions a little during the day, and getting back to the target costs a bit more.
    """
    net_positions = compute_net_positions_per_asset(expert_weight_history, expert_signal_matrix)
    # The first day starts from an empty portfolio.
    position_changes = np.diff(net_positions, axis=0, prepend=0.0)
    return transaction_cost_coefficient * np.abs(position_changes).sum(axis=1)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — THE STRATEGIES
# ══════════════════════════════════════════════════════════════════════════════

def _build_result(daily_gross_returns: np.ndarray, daily_costs: np.ndarray) -> dict:
    """The daily returns before costs, the costs, and the wealth they lead to."""
    return {
        "cumulative_wealth_path": (
            INITIAL_PORTFOLIO_WEALTH_DOLLARS * np.cumprod(1.0 + daily_gross_returns - daily_costs)
        ),
        "daily_gross_portfolio_return_rates": daily_gross_returns,
        "daily_transaction_cost_fractions":   daily_costs,
    }


def _trade_with_weights(
    weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    transaction_cost_coefficient: float,
) -> dict:
    """Follow the experts with these weights. Row t of the weights is used on day t."""
    number_of_days = len(expert_trading_return_matrix)
    return _build_result(
        (weight_history[:number_of_days] * expert_trading_return_matrix).sum(axis=1),
        compute_daily_transaction_costs_on_net_positions(
            weight_history, expert_signal_matrix, transaction_cost_coefficient
        ),
    )


def run_adahedge_trading_strategy(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    loss_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """AdaHedge learns from the losses, and its weights trade."""
    adahedge_results = run_adahedge_algorithm(loss_matrix)
    return adahedge_results | _trade_with_weights(
        adahedge_results["expert_probability_allocation_weights"],
        expert_signal_matrix, expert_trading_return_matrix, transaction_cost_coefficient,
    )


def run_hedge_fixed_rate_trading_strategy(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    loss_matrix: np.ndarray,
    learning_rate_eta: float,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """The same with Hedge at a fixed rate."""
    hedge_results = run_hedge_fixed_learning_rate(loss_matrix, learning_rate_eta)
    return hedge_results | _trade_with_weights(
        hedge_results["expert_probability_allocation_weights"],
        expert_signal_matrix, expert_trading_return_matrix, transaction_cost_coefficient,
    )


def run_buy_and_hold_equal_weight_benchmark(
    asset_daily_return_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """
    Split the money equally across the nine funds on day 0 and never touch it again.

    The shares don't stay at 1/9: funds that rise take a larger one. Costs are paid
    once, on day 0, when everything is bought.
    """
    value_of_each_fund = np.cumprod(1.0 + asset_daily_return_matrix, axis=0) / NUMBER_OF_ASSETS_IN_BASKET
    portfolio_value = np.concatenate([[1.0], value_of_each_fund.sum(axis=1)])
    costs = np.zeros(len(asset_daily_return_matrix))
    costs[0] = transaction_cost_coefficient
    return _build_result(portfolio_value[1:] / portfolio_value[:-1] - 1.0, costs)


def run_uniform_constant_rebalanced_portfolio_benchmark(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """
    Equal weight on all 36 experts, every day. It's Hedge with eta -> 0: nothing is
    learned. It still pays costs, because the weights never change but the signals do.
    """
    equal_weights = np.full_like(expert_signal_matrix, 1.0 / TOTAL_NUMBER_OF_EXPERTS)
    return _trade_with_weights(
        equal_weights, expert_signal_matrix, expert_trading_return_matrix, transaction_cost_coefficient
    )


def run_best_expert_in_hindsight_benchmark(
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    transaction_cost_coefficient: float = TRANSACTION_COST_BASE_COEFFICIENT,
) -> dict:
    """
    Follow only the expert with the highest total return. Nobody could have known it
    in advance: it's what regret compares the learner with.
    """
    total_returns = expert_trading_return_matrix.sum(axis=0)
    best_expert = int(total_returns.argmax())
    print(f"  Best expert: {EXPERT_LABELS[best_expert]}, "
          f"its daily returns add up to {total_returns[best_expert]:.2%}")

    all_on_the_best = np.zeros_like(expert_signal_matrix)
    all_on_the_best[:, best_expert] = 1.0
    return _trade_with_weights(
        all_on_the_best, expert_signal_matrix, expert_trading_return_matrix, transaction_cost_coefficient
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_performance_metrics_for_strategy(result: dict) -> dict:
    """
    Every number of the results table, for one strategy.

    The Sharpe ratio uses the ARITHMETIC mean of daily returns × 252, not the yearly
    growth. Growth is already lower for volatile strategies (~= mean - sigma²/2), so
    dividing it by sigma would punish volatility twice.

    The risk-free rate is 0. A higher one would lower every Sharpe ratio by
    rate / volatility, so by most for the calmest strategies.
    """
    wealth            = result["cumulative_wealth_path"]
    daily_costs       = result["daily_transaction_cost_fractions"]
    daily_net_returns = result["daily_gross_portfolio_return_rates"] - daily_costs

    number_of_years = len(wealth) / TRADING_DAYS_PER_YEAR
    yearly_growth   = (wealth[-1] / INITIAL_PORTFOLIO_WEALTH_DOLLARS) ** (1.0 / number_of_years) - 1.0
    volatility      = daily_net_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    # The starting capital counts as the first peak.
    highest_so_far  = np.maximum.accumulate(np.maximum(wealth, INITIAL_PORTFOLIO_WEALTH_DOLLARS))
    worst_drop      = float((wealth / highest_so_far - 1.0).min())

    return {
        "annualised_cagr_fraction":       yearly_growth,
        "annualised_volatility_fraction": volatility,
        "sharpe_ratio_risk_free_zero":    daily_net_returns.mean() * TRADING_DAYS_PER_YEAR / volatility,
        "maximum_drawdown_fraction":      worst_drop,
        "calmar_ratio":                   yearly_growth / abs(worst_drop) if worst_drop else np.nan,
        "annualised_cost_drag_fraction":  daily_costs.mean() * TRADING_DAYS_PER_YEAR,
    }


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
        metrics = compute_all_performance_metrics_for_strategy(result)
        lines.append(
            f"{strategy_name:<38} "
            f"{metrics['annualised_cagr_fraction']*100:>9.2f} "
            f"{metrics['annualised_volatility_fraction']*100:>9.2f} "
            f"{metrics['sharpe_ratio_risk_free_zero']:>8.3f} "
            f"{metrics['maximum_drawdown_fraction']*100:>8.2f} "
            f"{metrics['calmar_ratio']:>8.2f} "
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
        adahedge_result=all_strategy_results[ADAHEDGE_NAME],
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
#  SECTION 7 — PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def _set_trading_dates(ax, dates: pd.DatetimeIndex) -> None:
    ax.set_xlim(pd.Timestamp(TRADING_START_DATE), dates[-1])
    style.set_dates(ax)


def plot_cumulative_wealth_comparison(
    all_strategy_results: dict,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 1: Cumulative wealth of all 7 strategies, AdaHedge on top.
    """
    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 3.6))
    ax.axhline(INITIAL_PORTFOLIO_WEALTH_DOLLARS, color=style.SOFT_INK, linewidth=0.8)
    final_wealth, labels = {}, []
    adahedge_style = {ADAHEDGE_NAME: ("AdaHedge", style.RED)}   # last, so it's drawn on top
    for strategy_name, (name, colour) in (BENCHMARK_STYLES | adahedge_style).items():
        wealth = all_strategy_results[strategy_name]["cumulative_wealth_path"]
        final_wealth[strategy_name] = wealth[-1]
        is_adahedge = strategy_name == ADAHEDGE_NAME
        ax.plot(return_day_date_index, wealth, color=colour, linewidth=1.8 if is_adahedge else 1.2)
        labels.append((wealth[-1], f"{name}  ${wealth[-1]:,.0f}", colour, is_adahedge))
    _set_trading_dates(ax, return_day_date_index)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(lambda y, _: f"${y:,.0f}")
    style.set_title(
        ax,
        f"${INITIAL_PORTFOLIO_WEALTH_DOLLARS:,.0f} becomes "
        f"${final_wealth[ADAHEDGE_NAME]:,.0f} with AdaHedge, "
        f"${final_wealth['Buy-and-Hold EW']:,.0f} with buy-and-hold",
        "Wealth after costs, on nine US sector funds.",
    )
    style.label_line_ends(ax, return_day_date_index[-1], labels)
    style.save(fig, os.path.join(PLOTS_DIR, "trading-01-cumulative-wealth.png"))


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

    # Sum over all assets for each strategy, and over all strategies for each asset
    weights_by_strategy_and_asset = weights.reshape(
        total_return_days, NUMBER_OF_STRATEGY_TYPES, NUMBER_OF_ASSETS_IN_BASKET
    )
    strategy_marginal_weights = weights_by_strategy_and_asset.sum(axis=2)
    asset_marginal_weights    = weights_by_strategy_and_asset.sum(axis=1)

    strategy_names = [STRATEGY_DISPLAY_NAMES[s] for s in ALL_STRATEGY_TYPES]
    years          = np.unique(return_day_date_index.year)
    year_starts    = np.searchsorted(return_day_date_index.year, years)

    fig  = plt.figure(figsize=(style.FULL_WIDTH, 7.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[3.1, 1.0])
    ax_full     = fig.add_subplot(grid[0, :])
    ax_strategy = fig.add_subplot(grid[1, 0])
    ax_asset    = fig.add_subplot(grid[1, 1])

    for ax, panel_weights, row_labels, title, years_between_ticks in (
        (ax_full, weights, SECTOR_ETF_TICKERS * NUMBER_OF_STRATEGY_TYPES,
         "All 36 experts", 1),
        (ax_strategy, strategy_marginal_weights, strategy_names, "Added up by rule", 2),
        (ax_asset, asset_marginal_weights, SECTOR_ETF_TICKERS, "Added up by fund", 2),
    ):
        # One scale for all three panels, so one colour means one share.
        image = ax.imshow(
            panel_weights.T, aspect="auto", cmap=style.RED_SCALE, vmin=0, vmax=1,
            interpolation="nearest",   # or neighbouring experts would blend
        )
        ax.grid(False)
        ax.set_yticks(range(len(row_labels)), row_labels)
        ax.set_xticks(year_starts[::years_between_ticks], years[::years_between_ticks])
        style.set_panel_title(ax, title)
    ax_full.tick_params(axis="y", labelsize=6.5)

    for strategy_index, name in enumerate(strategy_names):
        first_row = strategy_index * NUMBER_OF_ASSETS_IN_BASKET
        if strategy_index > 0:
            ax_full.axhline(first_row - 0.5, color=style.GREY, linewidth=0.7)
        ax_full.text(
            -0.055, first_row + (NUMBER_OF_ASSETS_IN_BASKET - 1) / 2, name,
            transform=ax_full.get_yaxis_transform(),
            rotation=90, va="center", ha="right",
        )

    fig.colorbar(
        image, ax=[ax_full, ax_strategy, ax_asset], location="bottom",
        shrink=0.4, aspect=30, pad=0.02, format=lambda share, _: f"{share:.0%}",
    ).outline.set_visible(False)

    mean_weights = weights.mean(axis=0)
    top_expert   = int(mean_weights.argmax())
    top_strategy_index, top_fund_index = divmod(top_expert, NUMBER_OF_ASSETS_IN_BASKET)
    top_fund     = SECTOR_ETF_DISPLAY_NAMES[SECTOR_ETF_TICKERS[top_fund_index]]
    style.set_figure_title(
        fig,
        f"One expert holds {mean_weights[top_expert]:.0%} of the weight on average: "
        f"{strategy_names[top_strategy_index]} on {top_fund}",
        "AdaHedge's weights, day by day.",
    )
    style.save(fig, os.path.join(PLOTS_DIR, "trading-02-weight-heatmaps.png"))


def plot_transaction_cost_sweep_analysis(
    adahedge_weight_history: np.ndarray,
    expert_signal_matrix: np.ndarray,
    expert_trading_return_matrix: np.ndarray,
    return_day_date_index: pd.DatetimeIndex,
) -> None:
    """
    Plot 3: AdaHedge's wealth when trading costs 0, 5, 10 or 25 basis points.

    The weights are the same at every level, because the learner never sees costs.
    Only what's taken off changes.
    """
    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 3.2))
    yearly_returns, labels = {}, []
    for cost, colour in zip(TRANSACTION_COST_SWEEP_LEVELS, style.RED_STEPS):
        result = _trade_with_weights(
            adahedge_weight_history, expert_signal_matrix, expert_trading_return_matrix, cost
        )
        wealth = result["cumulative_wealth_path"]
        growth = compute_all_performance_metrics_for_strategy(result)["annualised_cagr_fraction"]
        yearly_returns[cost] = f"{growth:+.1%}".replace("-", "−")
        is_base_case = cost == TRANSACTION_COST_BASE_COEFFICIENT
        name = f"{cost * 10_000:.0f} bp" if cost else "no costs"

        ax.plot(return_day_date_index, wealth, color=colour,
                linewidth=1.8 if is_base_case else 1.1, zorder=3 if is_base_case else 2)
        labels.append((wealth[-1], f"{name}  {yearly_returns[cost]} a year", colour, is_base_case))
        print(f"  AdaHedge with costs of {cost * 10_000:>2.0f} bp: {growth:.2%} a year")

    ax.axhline(INITIAL_PORTFOLIO_WEALTH_DOLLARS, color=style.SOFT_INK, linewidth=0.8)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(lambda y, _: f"${y:,.0f}")
    _set_trading_dates(ax, return_day_date_index)
    style.set_title(
        ax,
        f"AdaHedge makes {yearly_returns[0.0]} a year without costs, "
        f"{yearly_returns[TRANSACTION_COST_BASE_COEFFICIENT]} with 10 bp",
        "Its wealth for four levels of costs. 10 bp is 0.1% of what it buys or sells.",
    )
    style.label_line_ends(ax, return_day_date_index[-1], labels)
    style.save(fig, os.path.join(PLOTS_DIR, "trading-03-cost-sweep.png"))


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Prices, signals, losses, seven strategies, a table and three plots."""
    print(f"AdaHedge on {TOTAL_NUMBER_OF_EXPERTS} experts: {NUMBER_OF_STRATEGY_TYPES} rules "
          f"on {NUMBER_OF_ASSETS_IN_BASKET} funds")

    # ── 1. Prices, signals and returns of all days since 1998 ─────────────────
    price_matrix, price_dates = download_or_load_etf_adjusted_close_prices()
    asset_daily_return_matrix = compute_daily_simple_returns_from_prices(price_matrix)
    expert_signal_matrix = build_full_expert_signal_matrix(price_matrix)
    expert_trading_return_matrix = compute_expert_trading_return_matrix(
        expert_signal_matrix, asset_daily_return_matrix
    )

    # ── 2. Set R_max, then keep only the traded days ──────────────────────────
    # The first traded day starts at the first closing price of 2019.
    first_trading_day_index = int(price_dates.searchsorted(pd.Timestamp(TRADING_START_DATE)))
    r_max = compute_r_max_from_past_returns(expert_trading_return_matrix, first_trading_day_index)

    asset_daily_return_matrix    = asset_daily_return_matrix[first_trading_day_index:]
    expert_signal_matrix         = expert_signal_matrix[first_trading_day_index:]
    expert_trading_return_matrix = expert_trading_return_matrix[first_trading_day_index:]
    dates                        = price_dates[first_trading_day_index + 1:]

    loss_matrix = map_trading_returns_to_unit_interval_loss_matrix(expert_trading_return_matrix, r_max)
    share_beyond_r_max = np.mean(np.abs(expert_trading_return_matrix) > r_max)
    print(f"  {first_trading_day_index} days set the scales, {len(dates)} are traded")
    print(f"  A big day is {r_max:.2%}. {share_beyond_r_max:.2%} of the traded returns are larger.")
    assert loss_matrix.sum(axis=0).argmin() == expert_trading_return_matrix.sum(axis=0).argmax(), (
        "Clipping changed which expert is best, so regret would be measured "
        "against the wrong one"
    )

    # ── 3. The strategies ─────────────────────────────────────────────────────
    experts = (expert_signal_matrix, expert_trading_return_matrix)
    adahedge = run_adahedge_trading_strategy(*experts, loss_matrix)
    # The rate with the best guarantee for this number of days.
    best_rate_for_known_length = np.sqrt(8.0 * np.log(TOTAL_NUMBER_OF_EXPERTS) / len(dates))
    all_strategy_results = {
        ADAHEDGE_NAME:             adahedge,
        "Hedge eta=0.05":          run_hedge_fixed_rate_trading_strategy(*experts, loss_matrix, 0.05),
        "Hedge eta=0.5":           run_hedge_fixed_rate_trading_strategy(*experts, loss_matrix, 0.5),
        "Hedge eta=eta*(T)":       run_hedge_fixed_rate_trading_strategy(
                                       *experts, loss_matrix, best_rate_for_known_length),
        "Buy-and-Hold EW":         run_buy_and_hold_equal_weight_benchmark(asset_daily_return_matrix),
        "Equal Weight (all 36)":   run_uniform_constant_rebalanced_portfolio_benchmark(*experts),
        "Best Expert (Hindsight)": run_best_expert_in_hindsight_benchmark(*experts),
    }

    segments = adahedge["total_number_of_segments_used"]
    regret_limit = compute_adahedge_regret_limit(segments, TOTAL_NUMBER_OF_EXPERTS)
    print(f"  AdaHedge's regret: {adahedge['cumulative_regret_of_learner'][-1]:.4f}. "
          f"Lemma 4 allows {regret_limit:.4f} with {segments} segment(s).")

    # ── 4. Table and plots ────────────────────────────────────────────────────
    print_and_save_performance_metrics_table(all_strategy_results, dates)
    weights = adahedge["expert_probability_allocation_weights"]
    plot_cumulative_wealth_comparison(all_strategy_results, dates)
    plot_weight_evolution_heatmaps(weights, dates)
    plot_transaction_cost_sweep_analysis(weights, *experts, dates)


if __name__ == "__main__":
    main()
