"""
Was it bad luck? A fixed list of runs that question the backtest.

    1. The years before 2019, which the backtest never traded.
    2. What the promise of low regret is worth in money.
    3. Other experts: nine that hold cash, nine that each hold one fund.
    4. Rules that pay for their own trades, so the learner sees the costs.
    5. The 2014 AdaHedge, which needs no R_max.
    6. Buy-and-hold is Hedge too. Only the experts differ.

More than 20 setups were tried on these prices before this list was fixed, so a
single good number in it proves little. All runs on the list are reported.

Results go to reports/market-checks.txt, plots to figures/.
"""

import os

import numpy as np
import pandas as pd

import learners
import plot_style as style
import portfolio_trading_backtest as backtest
from adahedge import compute_adahedge_regret_limit
import matplotlib.pyplot as plt

DAYS_PER_YEAR = backtest.TRADING_DAYS_PER_YEAR
COST = backtest.TRANSACTION_COST_BASE_COEFFICIENT

report_lines = []


def report(line: str = "") -> None:
    """Print a line and keep it for the text file."""
    print(line)
    report_lines.append(line)


class Market:
    """
    Prices, and what each expert held and earned on each day from 1999 on.

    Experts come in blocks of nine, one for each fund. Day t runs from closing
    price t to closing price t + 1.
    """

    def __init__(self):
        prices, self.dates = backtest.download_or_load_etf_adjusted_close_prices()
        self.fund_returns = backtest.compute_daily_simple_returns_from_prices(prices)
        self.rule_positions = backtest.build_full_expert_signal_matrix(prices)
        self.rule_returns = backtest.compute_expert_trading_return_matrix(
            self.rule_positions, self.fund_returns)

    def first_day(self, date: str) -> int:
        """The day that starts at the first closing price on or after a date."""
        return int(self.dates.searchsorted(pd.Timestamp(date)))

    def experts(self, extra: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The 36 rules, and nine more that hold "cash" or "funds" all the time."""
        if extra is None:
            return self.rule_positions, self.rule_returns
        held = 1.0 if extra == "funds" else 0.0
        return (
            np.hstack([self.rule_positions, np.full_like(self.fund_returns, held)]),
            np.hstack([self.rule_returns, held * self.fund_returns]),
        )

    def buy_and_hold(self, start: int, end: int | None = None) -> np.ndarray:
        """Daily returns after the cost of buying once."""
        result = backtest.run_buy_and_hold_equal_weight_benchmark(self.fund_returns[start:end])
        return net_returns(result)


def net_returns(result: dict) -> np.ndarray:
    return result["daily_gross_portfolio_return_rates"] - result["daily_transaction_cost_fractions"]


def yearly_growth(daily_returns: np.ndarray) -> float:
    return np.prod(1 + daily_returns) ** (DAYS_PER_YEAR / len(daily_returns)) - 1


def final_wealth(daily_returns: np.ndarray) -> float:
    return backtest.INITIAL_PORTFOLIO_WEALTH_DOLLARS * np.prod(1 + daily_returns)


def mean_and_error(daily_returns: np.ndarray) -> str:
    """Mean return a year, summed and not compounded, ± two standard errors."""
    mean = daily_returns.mean() * DAYS_PER_YEAR
    two_errors = 2 * daily_returns.std(ddof=1) / np.sqrt(len(daily_returns)) * DAYS_PER_YEAR
    return f"{mean:+.1%} ± {two_errors:.1%}"


def compute_r_max(expert_returns: np.ndarray, start: int) -> float:
    """The size of a big day, from the days before the start only."""
    past = expert_returns[backtest.BURN_IN_NUMBER_OF_TRADING_DAYS:start]
    return float(np.percentile(np.abs(past), backtest.RETURN_BOUND_CLIPPING_PERCENTILE))


def run_adahedge(
    positions: np.ndarray, returns: np.ndarray, start: int, end: int | None = None,
    returns_for_losses: np.ndarray | None = None,
) -> dict:
    """
    The backtest's AdaHedge, on any experts and any period.

    returns_for_losses: what the learner sees, if that's not the plain returns.
    """
    seen = returns if returns_for_losses is None else returns_for_losses
    r_max = compute_r_max(seen, start)
    losses = backtest.map_trading_returns_to_unit_interval_loss_matrix(seen[start:end], r_max)
    result = backtest.run_adahedge_trading_strategy(positions[start:end], returns[start:end], losses)
    return result | {"r_max": r_max}


def run_adahedge_2014(positions: np.ndarray, returns: np.ndarray, start: int) -> np.ndarray:
    """
    Daily returns of the 2014 AdaHedge. A loss is a negative return, as it comes: no
    R_max, no clipping.
    """
    traded = returns[start:]
    _, weights = learners.play(
        learners.AdaHedge2014(1, traded.shape[1]), -traded[:, :, None], keep_weights=True)
    weights = weights[:, :, 0]
    costs = backtest.compute_daily_transaction_costs_on_net_positions(
        weights, positions[start:], COST)
    return (weights * traded).sum(axis=1) - costs


# ── The runs ──────────────────────────────────────────────────────────────────

def check_earlier_years(market: Market) -> None:
    trading_starts = market.first_day(backtest.TRADING_START_DATE)
    report("1. AdaHedge on the 36 rules, in years the backtest never traded")
    report(f"   {'':<22}{'a year':>9}{'mean, after costs':>21}{'mean, before costs':>21}")
    for name, start, end in (
        # The last day of 2018 ends at the first price of 2019, so it's left out.
        ("2001 to 2018", market.first_day("2001-01-01"), trading_starts - 1),
        ("2019 to June 2026", trading_starts, None),
    ):
        result = run_adahedge(*market.experts(), start, end)
        report(f"   {name:<22}{yearly_growth(net_returns(result)):>9.1%}"
               f"{mean_and_error(net_returns(result)):>21}"
               f"{mean_and_error(result['daily_gross_portfolio_return_rates']):>21}")
    report("   The means are summed, not compounded, ± two standard errors.")


def check_promise_in_money(market: Market) -> None:
    start = market.first_day(backtest.TRADING_START_DATE)
    result = run_adahedge(*market.experts(), start)
    # A loss is (R_max - return) / (2 R_max), so one unit of loss is 2 R_max of return.
    points_per_loss = 2 * result["r_max"] * 100
    limit = compute_adahedge_regret_limit(
        result["total_number_of_segments_used"], backtest.TOTAL_NUMBER_OF_EXPERTS)
    regret = result["cumulative_regret_of_learner"][-1]
    # Losses are cut off at R_max, so the promise says nothing about returns beyond it.
    rule_returns = market.rule_returns[start:]
    best = rule_returns[:, rule_returns.sum(axis=0).argmax()]
    real_gap = best.sum() - result["daily_gross_portfolio_return_rates"].sum()
    beyond_cut = best - np.clip(best, -result["r_max"], result["r_max"])
    report("\n2. The promise in money, 2019 to June 2026, before costs, summed returns")
    report(f"   One unit of loss is {points_per_loss:.1f} points of return.")
    report(f"   Lemma 4 lets AdaHedge end {limit * points_per_loss:.0f} points behind the best rule "
           f"({limit:.2f} units).")
    report(f"   As the losses count it, AdaHedge ended {regret * points_per_loss:.0f} points behind "
           f"({regret:.2f} units).")
    report(f"   In real returns it ended {real_gap * 100:.0f} points behind. Losses are cut off at "
           f"±{result['r_max']:.1%} a day,")
    report(f"   and the best rule went beyond that on {np.count_nonzero(beyond_cut)} days, "
           f"for {beyond_cut.sum() * 100:.0f} points.")


def check_other_experts(market: Market) -> None:
    years = range(2001, 2025)
    setups = {"the 36 rules": None, "and nine that hold cash": "cash",
              "and nine that hold a fund": "funds"}
    growth = {name: [] for name in setups}
    holding = []
    for year in years:
        start = market.first_day(f"{year}-01-01")
        holding.append(yearly_growth(market.buy_and_hold(start)))
        for name, extra in setups.items():
            result = run_adahedge(*market.experts(extra), start)
            growth[name].append(yearly_growth(net_returns(result)))
            if year == 2019 and extra:
                share = result["expert_probability_allocation_weights"][:-1, 36:].sum(axis=1).mean()
                report(f"   From 2019 {name}: {growth[name][-1]:+.1%} a year, "
                       f"{share:.0%} of the weight on the nine")
    report(f"\n   {'started in':<14}" + "".join(f"{name:>28}" for name in setups) + f"{'buy-and-hold':>16}")
    for i, year in enumerate(years):
        report(f"   {year:<14}" + "".join(f"{growth[name][i]:>28.1%}" for name in setups)
               + f"{holding[i]:>16.1%}")
    holders = growth["and nine that hold a fund"]
    better = [year for year, a, b in zip(years, holders, holding) if a > b]
    report(f"   With the fund holders, AdaHedge beats buy-and-hold from {len(better)} of "
           f"{len(years)} start years: {', '.join(map(str, better))}")

    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 2.9))
    lines = [
        (holding, "Buy-and-hold", style.INK, "-"),
        (holders, "AdaHedge, rules\nand fund holders", style.RED, (0, (4, 2))),
        (growth["the 36 rules"], "AdaHedge, rules only", style.RED, "-"),
    ]
    for values, _, colour, line in lines:
        ax.plot(list(years), values, color=colour, linestyle=line, linewidth=1.6,
                marker="o", markersize=3.5, clip_on=False)
    ax.axhline(0, color=style.SOFT_INK, linewidth=0.8)
    ax.set_xlim(years[0], years[-1])
    ax.set_xticks([2001, 2005, 2010, 2015, 2020, 2024])
    ax.set_xlabel("Year it starts trading. All of them end in June 2026.")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}".replace("-", "−"))
    style.set_title(ax, "Whenever it starts, AdaHedge loses money with the 36 rules",
                    "Return a year after costs, from each start year to June 2026.")
    style.label_line_ends(ax, years[-1], [
        (values[-1], name, colour, name == "AdaHedge, rules only") for values, name, colour, _ in lines
    ], gap=14)
    style.save(fig, os.path.join(backtest.PLOTS_DIR, "market-start-years.png"))


def check_visible_costs(market: Market) -> None:
    """Each rule's return minus the cost of its own trades, as if it traded alone."""
    positions, returns = market.experts()
    own_costs = COST * np.abs(np.diff(positions, axis=0, prepend=0))
    start = market.first_day(backtest.TRADING_START_DATE)
    report("\n4. When each rule's loss includes the cost of its own trades, from 2019")
    for name, seen in (("without", None), ("with", returns - own_costs)):
        result = run_adahedge(positions, returns, start, returns_for_losses=seen)
        costs = result["daily_transaction_cost_fractions"].mean() * DAYS_PER_YEAR
        report(f"   {name:<8}{yearly_growth(net_returns(result)):+.1%} a year, {costs:.1%} of it costs")


def check_2014_version(market: Market) -> None:
    positions, returns = market.experts()
    first = market.first_day("2018-01-01")
    starts = [first + 21 * month for month in range(24)]
    new = np.array([yearly_growth(run_adahedge_2014(positions, returns, start)) for start in starts])
    old = np.array([yearly_growth(net_returns(run_adahedge(positions, returns, start)))
                    for start in starts])
    report("\n5. The 2014 AdaHedge, without R_max, from 24 start dates in 2018 and 2019")
    for name, growth in (("2014", new), ("2011", old)):
        report(f"   {name}: median {np.median(growth):+.1%} a year, from {growth.min():+.1%} "
               f"to {growth.max():+.1%}")
    report("   The periods overlap almost completely, so this is close to one observation, not 24.")


def check_buy_and_hold_is_hedge(market: Market) -> None:
    """
    Hedge with a rate of 1 and the loss -ln(1 + return) gives each expert a weight
    proportional to exp(sum of ln(1 + return)): the money it would have by now. That's
    what buying once and never trading again does.
    """
    start = market.first_day(backtest.TRADING_START_DATE)
    funds = market.fund_returns[start:]
    ones = np.ones_like(funds)
    hedge_on_funds = backtest.run_hedge_fixed_rate_trading_strategy(
        ones, funds, -np.log1p(funds), 1.0, "Hedge on the nine funds")
    holding = backtest.run_buy_and_hold_equal_weight_benchmark(funds)
    largest_difference = np.abs(
        hedge_on_funds["daily_gross_portfolio_return_rates"]
        - holding["daily_gross_portfolio_return_rates"]).max()
    assert largest_difference < 1e-12, "buy-and-hold isn't Hedge after all"

    positions, returns = (x[start:] for x in market.experts())
    hedge_on_rules = backtest.run_hedge_fixed_rate_trading_strategy(
        positions, returns, -np.log1p(returns), 1.0, "Hedge on the 36 rules")
    adahedge = run_adahedge(*market.experts(), start)
    best_fund = np.prod(1 + funds, axis=0)

    report("\n6. The same Hedge on other experts, 2019 to June 2026: rate 1, loss -ln(1 + return)")
    report(f"   On the nine funds it is buy-and-hold: the daily returns differ by at most "
           f"{largest_difference:.0e}.")
    # Hedge's weights follow the prices, so nothing is traded after the first day.
    report(f"   $1,000 on the nine funds, bought once: ${final_wealth(net_returns(holding)):,.0f}")
    report(f"   $1,000 on the 36 rules, after costs:   ${final_wealth(net_returns(hedge_on_rules)):,.0f}")
    report(f"   The best fund, {backtest.SECTOR_ETF_TICKERS[best_fund.argmax()]}, made "
           f"${1000 * best_fund.max():,.0f}. On the funds, this Hedge never ends with less than a "
           f"ninth of that, ${1000 * best_fund.max() / 9:,.0f}.")

    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 2.9))
    dates = market.dates[start + 1:]
    lines = [
        (net_returns(holding), "Hedge on the nine funds\n= buy-and-hold", style.INK, "-", 1.4),
        (net_returns(hedge_on_rules), "Hedge on the 36 rules", style.INK, (0, (4, 2)), 1.4),
        (net_returns(adahedge), "AdaHedge on the 36 rules", style.RED, "-", 2.0),
    ]
    ends = []
    for daily, name, colour, line, line_width in lines:
        wealth = 1000 * np.cumprod(1 + daily)
        ax.plot(dates, wealth, color=colour, linestyle=line, linewidth=line_width)
        ends.append((wealth[-1], f"{name}  ${wealth[-1]:,.0f}", colour, name.startswith("Ada")))
    ax.axhline(1000, color=style.SOFT_INK, linewidth=0.8)
    ax.set_xlim(pd.Timestamp(backtest.TRADING_START_DATE), dates[-1])
    ax.set_ylim(0, 3_100)
    ax.yaxis.set_major_formatter(lambda y, _: f"${y:,.0f}")
    style.set_dates(ax)
    # Matplotlib reads the text between two dollar signs as a formula.
    style.set_title(ax, rf"The same Hedge ends with \${ends[0][0]:,.0f} or \${ends[1][0]:,.0f}, depending on its experts",
                    "$1,000 from 2019 to June 2026, after costs.")
    style.label_line_ends(ax, dates[-1], ends, gap=13)
    style.save(fig, os.path.join(backtest.PLOTS_DIR, "market-same-hedge.png"))


def main() -> None:
    market = Market()
    check_earlier_years(market)
    check_promise_in_money(market)
    report("\n3. More experts for AdaHedge to choose from. Return a year after costs, until June 2026")
    check_other_experts(market)
    check_visible_costs(market)
    check_2014_version(market)
    check_buy_and_hold_is_hedge(market)
    path = os.path.join(backtest.REPORTS_DIR, "market-checks.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(report_lines) + "\n")
    print(f"  [SAVED] {path}")


if __name__ == "__main__":
    main()
