"""
When does an adaptive rate pay off, and what does it cost?

The three tests in adahedge.py never punish a high rate, so a fixed rate of 1 does
best in all of them. Four experiments look further:

    1. Two experts take turns losing, the sequence that punishes a high rate most.
    2. The three tests again, 1,000 games each.
    3. Losses of a size nobody told the learner.
    4. Every possible game of 18 rounds against the limits of both AdaHedges.

Results go to reports/when-adapting-pays.txt, plots to figures/.
"""

import os

import numpy as np

import learners
import plot_style as style
from adahedge import (
    PLOTS_OUTPUT_DIRECTORY, REPORTS_OUTPUT_DIRECTORY, compute_adahedge_regret_limit,
)
import matplotlib.pyplot as plt

SEED = 2014
NUMBER_OF_ROUNDS = 10_000
NUMBER_OF_GAMES  = 1_000

SIMPLE_RATE, REPAIRED_RATE = "√(8 ln K / t)", "√(8 ln K / t), rescaled"
ADAHEDGE, ADAHEDGE_2014 = "AdaHedge", "AdaHedge 2014"

LINE_STYLES = {
    "η = 1":       dict(color=style.INK, linewidth=1.3),
    "η = 0.1":     dict(color=style.TEAL, linewidth=1.3),
    "η*(T)":       dict(color=style.BLUE, linewidth=1.3),
    SIMPLE_RATE:   dict(color=style.PLUM, linewidth=1.3),
    REPAIRED_RATE: dict(color=style.PLUM, linewidth=1.3, linestyle=(0, (4, 2))),
    ADAHEDGE:      dict(color=style.RED, linewidth=2.0),
    ADAHEDGE_2014: dict(color=style.RED, linewidth=1.6, linestyle=(0, (4, 2))),
}

report_lines = []


def report(line: str = "") -> None:
    """Print a line and keep it for the text file."""
    print(line)
    report_lines.append(line)


def make_learners(number_of_games: int, number_of_experts: int) -> dict:
    """One fresh learner of each kind, for losses in [0, 1]."""
    size = number_of_games, number_of_experts
    best_rate_for_known_length = np.sqrt(8 * np.log(number_of_experts) / NUMBER_OF_ROUNDS)
    return {
        "η = 1":       learners.Hedge(*size, 1.0),
        "η = 0.1":     learners.Hedge(*size, 0.1),
        "η*(T)":       learners.Hedge(*size, best_rate_for_known_length),
        SIMPLE_RATE:   learners.SlowingHedge(*size),
        ADAHEDGE:      learners.AdaHedge2011(*size),
        ADAHEDGE_2014: learners.AdaHedge2014(*size),
    }


# ── 1. Two experts take turns losing ──────────────────────────────────────────

def make_turn_taking_losses(first_loss: float = 0.5) -> np.ndarray:
    """
    Experiment 1 of de Rooij et al. (2014), with 10,000 rounds where they have 1,000.

    The half in round 1 breaks the tie. From then on the expert that's ahead loses
    next, so whoever trusts the leader is wrong in every single round.
    """
    losses = np.zeros((NUMBER_OF_ROUNDS, 2, 1))
    losses[0, 0] = first_loss
    losses[1::2, 1] = 1.0
    losses[2::2, 0] = 1.0
    return losses


def run_turn_taking() -> None:
    losses = make_turn_taking_losses()
    regrets = {
        name: learners.play(learner, losses)[:, 0]
        for name, learner in make_learners(1, 2).items()
    }
    report(f"1. Two experts take turns losing, {NUMBER_OF_ROUNDS:,} rounds")
    report(f"   {'':<16}{'regret':>10}")
    for name, regret in regrets.items():
        report(f"   {name:<16}{regret[-1]:>10,.1f}")
    adahedge = learners.AdaHedge2011(1, 2)
    learners.play(adahedge, losses)
    segments = int(adahedge.segments_used[0])
    report(f"   AdaHedge used {segments} segments. The highest regret possible is then "
           f"{compute_adahedge_regret_limit(segments, 2):,.1f}.")
    follow_the_leader = learners.play(learners.Hedge(1, 2, np.inf), losses)[-1, 0]
    report(f"   Following the leader: {follow_the_leader:,.1f}")
    without_half = make_turn_taking_losses(first_loss=1.0)
    report("   When the first loss is 1 and not a half: " + ", ".join(
        f"{name} {learners.play(learner, without_half)[-1, 0]:,.1f}"
        for name, learner in make_learners(1, 2).items() if name in ("η = 1", ADAHEDGE)
    ))

    fig, (whole, zoomed) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 2.9),
                                        gridspec_kw={"width_ratios": [1, 1.25]})
    rounds = np.arange(1, NUMBER_OF_ROUNDS + 1)
    for ax, names in ((whole, ["η = 1", ADAHEDGE]), (zoomed, list(regrets)[1:])):
        for name in names:
            ax.plot(rounds, regrets[name], **LINE_STYLES[name])
        ax.set_xlim(0, NUMBER_OF_ROUNDS)
        ax.set_xticks([0, 5_000, 10_000])
        ax.set_ylim(0)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
        ax.set_xlabel("Round")
    style.set_panel_title(whole, "Next to a fixed rate of 1")
    style.set_panel_title(zoomed, "Next to lower rates")
    style.set_figure_title(
        fig, "When experts take turns losing, a high fixed rate falls apart",
        "Regret so far. The expert that is ahead always loses next.",
    )
    for ax, names in ((whole, ["η = 1", ADAHEDGE]), (zoomed, list(regrets)[1:])):
        style.label_line_ends(ax, NUMBER_OF_ROUNDS, [
            (regrets[name][-1], f"{name}  {regrets[name][-1]:,.0f}",
             LINE_STYLES[name]["color"], name == ADAHEDGE)
            for name in names
        ])
    style.save(fig, os.path.join(PLOTS_OUTPUT_DIRECTORY, "taking-turns.png"))


# ── 2. The three tests, 1,000 games each ──────────────────────────────────────

def draw_losses(test: str, number_of_games: int) -> list[np.ndarray]:
    """
    The losses of each round, 0 or 1, drawn as in adahedge.py. One byte each, or
    1,000 games would take 320 MB.
    """
    rng = np.random.default_rng(SEED)
    losses_by_round = []
    for t in range(NUMBER_OF_ROUNDS):
        if test == "Stochastic":
            chance_of_losing = [0.3, 0.5, 0.5, 0.5]
        elif test == "Adversarial":
            chance_of_losing = [0.3, 0.7] if t < NUMBER_OF_ROUNDS // 2 else [0.7, 0.3]
        else:
            chance_of_losing = [0.49, 0.5, 0.5, 0.5]
        draws = rng.random((len(chance_of_losing), number_of_games))
        losses_by_round.append((draws.T < chance_of_losing).T.astype(np.int8))
    return losses_by_round


def run_many_games() -> None:
    tests = {"Stochastic": 4, "Adversarial": 2, "Low-gap": 4}  # number of experts
    names = list(make_learners(1, 2))
    report(f"\n2. Regret over {NUMBER_OF_GAMES:,} games of each test. "
           "The ± is two standard errors.")
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_WIDTH, 2.6), sharey=True)
    for ax, (test, number_of_experts) in zip(axes, tests.items()):
        report(f"   {test:<16}{'average':>16}{'1 game in 20 is above':>24}")
        games = draw_losses(test, NUMBER_OF_GAMES)
        final_regrets = {}
        for row, name in enumerate(names):
            learner = make_learners(NUMBER_OF_GAMES, number_of_experts)[name]
            regret = learners.play(learner, games)[-1]
            final_regrets[name] = regret
            average = regret.mean()
            two_errors = 2 * regret.std(ddof=1) / np.sqrt(len(regret))
            low, high = np.percentile(regret, [5, 95])
            report(f"   {name:<16}{average:>9.1f} ±{two_errors:>4.1f}{high:>24.1f}")
            colour = LINE_STYLES[name]["color"]
            ax.plot([low, high], [row, row], color=colour, linewidth=1.6)
            ax.plot(average, row, "o", markersize=6, color=colour)
        price = final_regrets[ADAHEDGE] - final_regrets["η = 1"]
        report(f"   AdaHedge minus a rate of 1, game by game: {price.mean():.1f} "
               f"± {2 * price.std(ddof=1) / np.sqrt(len(price)):.1f}")
        style.set_panel_title(ax, test)
        ax.grid(axis="x")
        ax.grid(visible=False, axis="y")
        ax.set_xlabel("Regret")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    style.set_figure_title(
        fig, "When the losses are random, adapting costs a little",
        f"Final regret in {NUMBER_OF_GAMES:,} games of each test: "
        "the average, and the middle 90% of the games.",
    )
    style.save(fig, os.path.join(PLOTS_OUTPUT_DIRECTORY, "many-games.png"))


# ── 3. Losses of a size nobody told the learner ───────────────────────────────

def run_unknown_loss_size() -> None:
    sizes = [1.0, 0.1, 0.01]
    number_of_games = 200
    size = number_of_games, 4
    names = {
        SIMPLE_RATE:   lambda: learners.SlowingHedge(*size),
        "η = 1":       lambda: learners.Hedge(*size, 1.0),
        ADAHEDGE:      lambda: learners.AdaHedge2011(*size),
        REPAIRED_RATE: lambda: learners.RescaledSlowingHedge(*size),
        ADAHEDGE_2014: lambda: learners.AdaHedge2014(*size),
    }
    report(f"\n3. The stochastic test with smaller losses, {number_of_games} games. "
           "Regret in units of the largest loss.")
    report(f"   {'largest loss':<26}" + "".join(f"{s:>10g}" for s in sizes))
    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 2.9))
    games = draw_losses("Stochastic", number_of_games)
    ends = []
    for name, make in names.items():
        regrets = [
            learners.play(make(), (losses * size_of_loss for losses in games))[-1].mean() / size_of_loss
            for size_of_loss in sizes
        ]
        report(f"   {name:<26}" + "".join(f"{r:>10,.1f}" for r in regrets))
        ax.plot(range(len(sizes)), regrets, marker="o", markersize=5, clip_on=False, **LINE_STYLES[name])
        ends.append((regrets[-1], f"{name}  {regrets[-1]:,.1f}", LINE_STYLES[name]["color"],
                     name == ADAHEDGE))
    ax.set_yscale("log")
    ax.set_ylim(2, 2_500)
    ax.set_yticks([10, 100, 1_000], ["10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlim(-0.08, len(sizes) - 1)
    ax.set_xticks(range(len(sizes)), ["1", "a tenth", "a hundredth"])
    ax.set_xlabel("Largest loss there is. The learners aren't told.")
    style.set_title(ax, "The 2014 AdaHedge needs no idea of how large a loss can be",
                    "Average regret in the stochastic test, in units of the largest loss.")
    style.label_line_ends(ax, len(sizes) - 1, ends)
    style.save(fig, os.path.join(PLOTS_OUTPUT_DIRECTORY, "unknown-loss-size.png"))


# ── 4. Every possible game ────────────────────────────────────────────────────

def run_every_game(rounds: int = 18) -> None:
    """In each round one of two experts loses, so there are 2 ** rounds games."""
    games = np.arange(2 ** rounds)
    loser_is_second = (games[:, None] >> np.arange(rounds)) & 1
    losses_by_round = np.stack([1 - loser_is_second.T, loser_is_second.T], axis=1)
    adahedge = learners.AdaHedge2011(len(games), 2)
    regret = learners.play(adahedge, losses_by_round)[-1]
    limit_by_segments = {
        m: compute_adahedge_regret_limit(int(m), 2) for m in np.unique(adahedge.segments_used)
    }
    limit = np.vectorize(limit_by_segments.get)(adahedge.segments_used)
    share_of_limit = regret / limit
    assert share_of_limit.max() < 1, "a game broke Lemma 4"

    regret_2014 = learners.play(learners.AdaHedge2014(len(games), 2), losses_by_round)[-1]
    best_experts_loss = losses_by_round.sum(axis=0).min(axis=0)
    share_of_limit_2014 = regret_2014 / learners.compute_2014_regret_limit(best_experts_loss, rounds, 2)
    assert share_of_limit_2014.max() < 1, "a game broke Theorem 8 of the 2014 paper"

    report(f"\n4. All {len(games):,} games of {rounds} rounds in which one of two experts loses")
    report(f"   Highest regret: {regret.max():.2f}")
    report(f"   Closest to its limit: {share_of_limit.max():.1%}")
    report(f"   Share of games that end below half of their limit: {(share_of_limit < 0.5).mean():.1%}")
    report(f"   AdaHedge 2014: highest regret {regret_2014.max():.2f}, "
           f"closest to its limit {share_of_limit_2014.max():.1%}")

    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 2.4))
    ax.hist(share_of_limit, bins=np.arange(-0.2, 1.001, 0.02), color=style.RED,
            edgecolor=style.GROUND, linewidth=0.5)
    ax.axvline(1, color=style.SOFT_INK, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.annotate("the limit", xy=(1, 1), xycoords=("data", "axes fraction"), xytext=(-5, -4),
                textcoords="offset points", ha="right", va="top")
    ax.set_xlim(min(0.0, share_of_limit.min()), 1.02)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.set_xlabel("Final regret as a share of the highest one Lemma 4 allows")
    style.set_title(ax, f"No game breaks the limit. The worst gets to {share_of_limit.max():.0%}",
                    f"AdaHedge in all {len(games):,} games of {rounds} rounds with two experts.")
    style.save(fig, os.path.join(PLOTS_OUTPUT_DIRECTORY, "every-game.png"))


def main() -> None:
    run_turn_taking()
    run_many_games()
    run_unknown_loss_size()
    run_every_game()
    path = os.path.join(REPORTS_OUTPUT_DIRECTORY, "when-adapting-pays.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(report_lines) + "\n")
    print(f"  [SAVED] {path}")


if __name__ == "__main__":
    main()
