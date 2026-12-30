"""
Do the learners in learners.py do what adahedge.py and the papers say?

Run all tests with: python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import adahedge
import learners


def play_one(learner, losses):
    """Play one game, given as (rounds, experts). Returns regret and weights by round."""
    regret, weights = learners.play(learner, losses[:, :, None], keep_weights=True)
    return regret[:, 0], weights[:, :, 0]


def make_games():
    """Games that take different paths: easy, close, a swap, and turn-taking."""
    rng = np.random.default_rng(1)
    rounds = 3_000
    turns = np.zeros((rounds, 2))
    turns[::2, 0] = turns[1::2, 1] = 1.0
    swap = np.where(np.arange(rounds) < rounds // 2, 0.3, 0.7)[:, None]
    return {
        "easy":         (rng.random((rounds, 4)) < [0.3, 0.5, 0.5, 0.5]) * 1.0,
        "close":        (rng.random((rounds, 4)) < [0.49, 0.5, 0.5, 0.5]) * 1.0,
        "swap":         (rng.random((rounds, 2)) < np.hstack([swap, 1 - swap])) * 1.0,
        "taking turns": turns,
        "any size":     rng.random((rounds, 7)),
    }


class SameAsTheExplainedVersion(unittest.TestCase):
    def test_hedge(self):
        for name, losses in make_games().items():
            for rate in (0.1, 1.0):
                with self.subTest(game=name, rate=rate):
                    explained = adahedge.run_hedge_fixed_learning_rate(losses, rate)
                    regret, weights = play_one(learners.Hedge(1, losses.shape[1], rate), losses)
                    np.testing.assert_allclose(
                        regret, explained["cumulative_regret_of_learner"], atol=1e-8)
                    np.testing.assert_allclose(
                        weights, explained["expert_probability_allocation_weights"][:-1], atol=1e-10)

    def test_adahedge(self):
        most_segments = 0
        for name, losses in make_games().items():
            with self.subTest(game=name):
                explained = adahedge.run_adahedge_algorithm(losses)
                learner = learners.AdaHedge2011(1, losses.shape[1])
                regret, weights = play_one(learner, losses)
                np.testing.assert_allclose(
                    regret, explained["cumulative_regret_of_learner"], atol=1e-8)
                np.testing.assert_allclose(
                    weights, explained["expert_probability_allocation_weights"][:-1], atol=1e-10)
                self.assertEqual(learner.segments_used[0], explained["total_number_of_segments_used"])
                most_segments = max(most_segments, learner.segments_used[0])
        # Without a reset, half of the algorithm wouldn't be tested.
        self.assertGreater(most_segments, 3)

    def test_many_games_at_once_equal_each_game_alone(self):
        games = np.random.default_rng(2).random((500, 3, 5))  # rounds, experts, games
        for kind in (learners.SlowingHedge, learners.RescaledSlowingHedge,
                     learners.AdaHedge2011, learners.AdaHedge2014):
            together = learners.play(kind(5, 3), games)
            for game in range(5):
                with self.subTest(learner=kind.__name__, game=game):
                    alone, _ = play_one(kind(1, 3), games[:, :, game])
                    np.testing.assert_allclose(together[:, game], alone, atol=1e-10)


class SameAsThePapers(unittest.TestCase):
    def test_2014_rate_by_hand(self):
        """
        Losses (1, 0), then (0, 1).
        Round 1: both weigh 1/2 and the gap is 1/2, so the rate is 2 ln 2.
        Round 2: they weigh 1/5 and 4/5. Hedge loses 4/5, the mix loss is
        -ln(1/5 + 4/5 * 1/4) / (2 ln 2), and their difference joins the first gap.
        """
        learner = learners.AdaHedge2014(1, 2)
        first, second = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
        weights = learner.weights()
        np.testing.assert_allclose(weights[:, 0], [0.5, 0.5])
        learner.learn(weights, first)
        self.assertAlmostEqual(learner.learning_rate[0], 2 * np.log(2))

        weights = learner.weights()
        np.testing.assert_allclose(weights[:, 0], [0.2, 0.8])
        learner.learn(weights, second)
        both_gaps = 0.5 + (0.8 + np.log(0.4) / (2 * np.log(2)))
        self.assertAlmostEqual(learner.learning_rate[0], np.log(2) / both_gaps)

    def test_simple_rate_by_hand(self):
        """The rate in round t is sqrt(8 ln K / t), also right after round 1."""
        learner = learners.SlowingHedge(1, 3)
        for t in range(1, 6):
            self.assertAlmostEqual(learner.learning_rate[0], np.sqrt(8 * np.log(3) / t))
            learner.learn(learner.weights(), np.array([[1.0], [0.0], [0.5]]))

    def test_2014_weights_ignore_scale_and_offset(self):
        """Theorem 16 of de Rooij et al. (2014)."""
        for name, losses in make_games().items():
            _, weights = play_one(learners.AdaHedge2014(1, losses.shape[1]), losses)
            for scale, offset in ((0.01, 0.0), (250.0, 0.0), (1.0, -3.0)):
                with self.subTest(game=name, scale=scale, offset=offset):
                    _, moved = play_one(
                        learners.AdaHedge2014(1, losses.shape[1]), losses * scale + offset)
                    np.testing.assert_allclose(moved, weights, atol=1e-6)

    def test_proven_limits_by_hand(self):
        """
        Lemma 4 of the 2011 paper, with 1 segment and 2 experts:
            2 ln 2 * 1 + (ln 2 / (e - 1) + 1/8) = 1.386 + 0.403 + 0.125 = 1.915
        and with 5 segments and 4 experts:
            2 ln 4 * 31 + 5 * (ln 4 / (e - 1) + 1/8) = 85.950 + 4.034 + 0.625 = 90.609

        Theorem 8 of the 2014 paper, when the best of 2 experts loses 50 of 100 rounds:
            2 sqrt(50 * 50 / 100 * ln 2) + 16/3 ln 2 + 2 = 8.326 + 3.697 + 2 = 14.022
        """
        limit = adahedge.compute_adahedge_regret_limit
        self.assertAlmostEqual(limit(1, 2), 1.915, places=3)
        self.assertAlmostEqual(limit(5, 4), 90.609, places=3)
        self.assertAlmostEqual(learners.compute_2014_regret_limit(50, 100, 2), 14.022, places=3)

    def test_regret_stays_below_the_proven_limits(self):
        rng = np.random.default_rng(3)
        for experts in (2, 5, 30):
            # Each game gets its own chances, so some are easy and some are close.
            chances = rng.random((experts, 300))
            games = [(rng.random((experts, 300)) < chances) * 1.0 for _ in range(400)]
            with self.subTest(experts=experts):
                old = learners.AdaHedge2011(300, experts)
                regret = learners.play(old, games)[-1]
                limit = [adahedge.compute_adahedge_regret_limit(m, experts) for m in old.segments_used]
                self.assertTrue((regret < limit).all())

                regret = learners.play(learners.AdaHedge2014(300, experts), games)[-1]
                best = np.sum(games, axis=0).min(axis=0)
                limit = learners.compute_2014_regret_limit(best, len(games), experts)
                self.assertTrue((regret < limit).all())

    def test_mixability_gap_is_never_negative_and_matches_its_definition(self):
        rng = np.random.default_rng(4)
        weights, losses = rng.dirichlet(np.ones(6), 200).T, rng.random((6, 200))
        rate = rng.uniform(0.01, 5, 200)
        gap = learners.compute_mixability_gap(weights, losses, rate)
        by_definition = (weights * losses).sum(axis=0) + np.log(
            (weights * np.exp(-rate * losses)).sum(axis=0)) / rate
        np.testing.assert_allclose(gap, by_definition, atol=1e-12)
        self.assertTrue((gap >= 0).all())


if __name__ == "__main__":
    unittest.main()
