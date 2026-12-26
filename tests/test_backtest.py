"""
Does the backtest keep the future out, charge the right costs, and lose nothing
between returns and losses?

Run all tests with: python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import portfolio_trading_backtest as backtest

FUNDS   = backtest.NUMBER_OF_ASSETS_IN_BASKET
EXPERTS = backtest.TOTAL_NUMBER_OF_EXPERTS


class NoLookAhead(unittest.TestCase):

    def test_later_prices_change_no_signal(self):
        """
        Replace every price after some day with nonsense. No signal up to that day
        may change.

        The days lie before, on and after those where the scales are recomputed
        (252 and 504), so a scale that sees later prices is caught too.
        """
        rng = np.random.default_rng(1)
        prices = 100.0 + rng.normal(0, 0.5, (601, FUNDS)).cumsum(axis=0)
        signals = backtest.build_full_expert_signal_matrix(prices)

        for cut_day in (100, 251, 252, 400, 504, 599):
            other_future = prices.copy()
            other_future[cut_day + 1:] = rng.uniform(1.0, 1_000.0, (600 - cut_day, FUNDS))
            new_signals = backtest.build_full_expert_signal_matrix(other_future)
            with self.subTest(cut_day=cut_day):
                np.testing.assert_array_equal(signals[:cut_day + 1], new_signals[:cut_day + 1])

    def test_traded_days_do_not_change_r_max(self):
        rng = np.random.default_rng(2)
        returns = rng.normal(0, 0.01, (600, 5))
        other_future = returns.copy()
        other_future[400:] *= 50.0
        self.assertEqual(
            backtest.compute_r_max_from_past_returns(returns, 400),
            backtest.compute_r_max_from_past_returns(other_future, 400),
        )


class Signals(unittest.TestCase):

    def test_direction_of_each_rule(self):
        """While prices only rise, mean reversion bets on a fall and the others on a rise."""
        rising = np.tile(np.linspace(100.0, 200.0, 401)[:, None], FUNDS)
        for prices, direction in ((rising, 1), (rising[::-1], -1)):
            last_day = backtest.build_full_expert_signal_matrix(prices)[-1].reshape(-1, FUNDS)
            for rule, signals in zip(backtest.ALL_STRATEGY_TYPES, last_day):
                expected = -direction if rule == backtest.STRATEGY_MEANREV else direction
                with self.subTest(rule=rule, direction=direction):
                    np.testing.assert_array_equal(np.sign(signals), expected)

    def test_prices_that_never_move_give_no_position(self):
        signals = backtest.build_full_expert_signal_matrix(np.full((401, FUNDS), 100.0))
        np.testing.assert_array_equal(signals, 0.0)


class Losses(unittest.TestCase):

    def test_ends_and_middle(self):
        """+R_max is a loss of 0, -R_max is 1, no return is 0.5. Beyond R_max is cut off."""
        returns = np.array([[0.05, -0.05, 0.0, 0.20, -0.20]])
        losses = backtest.map_trading_returns_to_unit_interval_loss_matrix(returns, 0.05)
        np.testing.assert_allclose(losses, [[0.0, 1.0, 0.5, 0.0, 1.0]], atol=1e-15)

    def test_lowest_loss_is_highest_return(self):
        """Ranked by total loss, experts are in the same order as by total return."""
        returns = np.random.default_rng(3).normal(0, 0.01, (250, EXPERTS))
        losses = backtest.map_trading_returns_to_unit_interval_loss_matrix(
            returns, np.abs(returns).max()
        )
        np.testing.assert_array_equal(
            np.argsort(losses.sum(axis=0)), np.argsort(-returns.sum(axis=0))
        )


class PositionsAndCosts(unittest.TestCase):

    def test_no_leverage(self):
        """Positions never add up to more than the portfolio, and all long uses all of it."""
        rng = np.random.default_rng(4)
        weights = rng.exponential(size=(10_000, EXPERTS))
        weights /= weights.sum(axis=1, keepdims=True)

        def exposure(signals):
            return np.abs(backtest.compute_net_positions_per_asset(weights, signals)).sum(axis=1)

        self.assertLessEqual(exposure(rng.choice([-1.0, 1.0], weights.shape)).max(), 1.0 + 1e-12)
        np.testing.assert_allclose(exposure(np.ones_like(weights)), 1.0)

    def test_four_days_by_hand(self):
        """
        Two experts trade the same fund, and trading costs 0.001 of the amount:

            day  weights    signals     net position         traded  why
            0    0.5  0.5    0.5  0.5   0.25 + 0.25 =  0.50   0.50   first purchase
            1    0.5  0.5    0.8  0.2   0.40 + 0.10 =  0.50   0.00   the moves cancel
            2    0.9  0.1    0.8  0.2   0.72 + 0.02 =  0.74   0.24   only weights moved
            3    0.9  0.1   -0.8  0.2  -0.72 + 0.02 = -0.70   1.44   from long to short

        Day 1: opposite trades in the same fund cost nothing. Day 2: moving weight
        between experts is a trade too, even when no expert changes its position.
        """
        first, second = 0, FUNDS   # momentum and mean reversion, both on the first fund
        weights = np.zeros((5, EXPERTS))
        weights[:, first]  = [0.5, 0.5, 0.9, 0.9, 0.9]
        weights[:, second] = [0.5, 0.5, 0.1, 0.1, 0.1]
        signals = np.zeros((4, EXPERTS))
        signals[:, first]  = [0.5, 0.8, 0.8, -0.8]
        signals[:, second] = [0.5, 0.2, 0.2,  0.2]

        costs = backtest.compute_daily_transaction_costs_on_net_positions(weights, signals, 0.001)
        np.testing.assert_allclose(costs, [0.00050, 0.0, 0.00024, 0.00144], atol=1e-15)


if __name__ == "__main__":
    unittest.main()
