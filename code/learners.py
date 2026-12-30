"""
Hedge and its relatives, written to play many games at once.

A game is one sequence of losses. Every array has one row per expert and one
column per game, so 1,000 games take about as long as a few. adahedge.py plays
one game and explains each step; tests/test_learners.py checks that both agree.
"""

import numpy as np


def weights_from_losses(total_losses: np.ndarray, learning_rate: np.ndarray) -> np.ndarray:
    """
    Hedge's weights, exp(-rate * loss), scaled to add up to 1.

    An infinite rate follows the leader: the experts with the lowest loss share
    all the weight.
    """
    behind_leader = total_losses - total_losses.min(axis=0)
    follows_leader = np.isinf(learning_rate)
    exponent = -np.where(follows_leader, 1.0, learning_rate) * behind_leader
    weights = np.where(follows_leader, behind_leader == 0, np.exp(exponent))
    return weights / weights.sum(axis=0)


def compute_mixability_gap(
    weights: np.ndarray, losses: np.ndarray, learning_rate: np.ndarray
) -> np.ndarray:
    """
    How much more Hedge loses in a round than the mix loss,
    -ln(sum of weight * exp(-rate * loss)) / rate. Never below 0.
    """
    follows_leader = np.isinf(learning_rate)
    rate = np.where(follows_leader, 1.0, learning_rate)
    # Taking out the lowest loss first keeps exp() away from 0 at high rates.
    lowest = losses.min(axis=0)
    mixed = (weights * np.exp(-rate * (losses - lowest))).sum(axis=0)
    # At an infinite rate the mix loss is the lowest loss of an expert with weight.
    lowest_with_weight = np.where(weights > 0, losses, np.inf).min(axis=0)
    with np.errstate(divide="ignore"):
        mix_loss = np.where(follows_leader, lowest_with_weight, lowest - np.log(mixed) / rate)
    return np.maximum((weights * losses).sum(axis=0) - mix_loss, 0.0)


class Hedge:
    """Hedge with a fixed learning rate."""

    def __init__(self, number_of_games: int, number_of_experts: int, learning_rate: float = 1.0):
        self.log_k = np.log(number_of_experts)
        self.total_losses = np.zeros((number_of_experts, number_of_games))
        self.learning_rate = np.full(number_of_games, float(learning_rate))

    def weights(self) -> np.ndarray:
        return weights_from_losses(self.total_losses, self.learning_rate)

    def learn(self, weights: np.ndarray, losses: np.ndarray) -> None:
        self.total_losses += losses


class SlowingHedge(Hedge):
    """
    Hedge with the rate sqrt(8 ln K / t) in round t, from Theorem 2.3 of
    Cesa-Bianchi & Lugosi (2006). It needs no T, but it needs losses in [0, 1].
    """

    def __init__(self, number_of_games: int, number_of_experts: int):
        super().__init__(number_of_games, number_of_experts, np.sqrt(8 * np.log(number_of_experts)))
        self.rounds_played = 0

    def learn(self, weights, losses):
        super().learn(weights, losses)
        self.rounds_played += 1
        self.learning_rate[:] = np.sqrt(8 * self.log_k / (self.rounds_played + 1))


class RescaledSlowingHedge(SlowingHedge):
    """
    The same rate, divided by the largest distance between two losses of one round
    so far. That repairs it for losses of any size, but Theorem 2.3 no longer
    covers it.
    """

    def __init__(self, number_of_games: int, number_of_experts: int):
        super().__init__(number_of_games, number_of_experts)
        self.largest_range = np.zeros(number_of_games)

    def learn(self, weights, losses):
        super().learn(weights, losses)
        self.largest_range = np.maximum(self.largest_range, np.ptp(losses, axis=0))
        # Until two losses differ, all experts are tied and any rate is the same.
        self.learning_rate /= np.where(self.largest_range > 0, self.largest_range, 1.0)


class AdaHedge2011(Hedge):
    """The AdaHedge of adahedge.py: halve the rate and forget all losses at every reset."""

    def __init__(self, number_of_games: int, number_of_experts: int):
        super().__init__(number_of_games, number_of_experts, 1.0)
        self.gap_in_segment = np.zeros(number_of_games)
        self.segments_used = np.ones(number_of_games)

    def weights(self):
        budget = (1 / (np.e - 1) + 1 / self.learning_rate) * self.log_k
        resets = self.gap_in_segment >= budget
        self.learning_rate[resets] /= 2
        self.gap_in_segment[resets] = 0
        self.segments_used[resets] += 1
        self.total_losses[:, resets] = 0
        return super().weights()

    def learn(self, weights, losses):
        self.gap_in_segment += compute_mixability_gap(weights, losses, self.learning_rate)
        super().learn(weights, losses)


class AdaHedge2014(Hedge):
    """
    The later AdaHedge, by de Rooij, van Erven, Grünwald and Koolen (2014).

    The rate is ln K / (all mixability gaps so far), so it falls a little in every
    round that costs something, and nothing is ever forgotten. It starts at
    infinity, because nothing has gone wrong yet.

    Losses 10 times larger make the gaps 10 times larger and the rate 10 times
    smaller, so the weights stay the same (their Theorem 16). This version never
    has to know how large a loss can be.
    """

    def __init__(self, number_of_games: int, number_of_experts: int):
        super().__init__(number_of_games, number_of_experts, np.inf)
        self.total_gap = np.zeros(number_of_games)

    def learn(self, weights, losses):
        self.total_gap += compute_mixability_gap(weights, losses, self.learning_rate)
        super().learn(weights, losses)
        with np.errstate(divide="ignore"):
            self.learning_rate = self.log_k / self.total_gap


def compute_2014_regret_limit(
    best_experts_loss: np.ndarray, number_of_rounds: int, number_of_experts: int
) -> np.ndarray:
    """
    The highest regret AdaHedge2014 can have when losses lie between 0 and 1.

    Theorem 8 of the 2014 paper. It needs the loss of the best expert, so it is
    known only after the game.
    """
    best, rounds, log_k = best_experts_loss, number_of_rounds, np.log(number_of_experts)
    return 2 * np.sqrt(best * (rounds - best) / rounds * log_k) + 16 / 3 * log_k + 2


def play(learner: Hedge, losses_by_round, keep_weights: bool = False):
    """
    Play all games to the end.

    Args:
        losses_by_round : for each round, an array of shape (experts, games).
        keep_weights    : also return the weights of every round. 1,000 long games
                          take hundreds of megabytes.

    Returns:
        regret  : shape (rounds, games), against the best expert so far.
        weights : shape (rounds, experts, games), as played. Only with keep_weights.
    """
    learner_loss, expert_losses = 0.0, 0.0
    regret, weights_played = [], []
    for losses in losses_by_round:
        weights = learner.weights()
        learner.learn(weights, losses)
        learner_loss = learner_loss + (weights * losses).sum(axis=0)
        expert_losses = expert_losses + losses
        regret.append(learner_loss - expert_losses.min(axis=0))
        if keep_weights:
            weights_played.append(weights)
    return (np.array(regret), np.array(weights_played)) if keep_weights else np.array(regret)
