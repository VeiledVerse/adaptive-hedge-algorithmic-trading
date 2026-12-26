"""
================================================================================
  Adaptive Hedge
  Machine Learning (Nicolò Cesa-Bianchi)
  University of Milan, A.Y. 2025/26

  Reference paper:
    "Adaptive Hedge" -- Tim van Erven, Peter D. Grünwald, Wouter M. Koolen,
    Steven de Rooij. NeurIPS 2011.
    https://arxiv.org/abs/1110.6416
================================================================================
"""

import os
import numpy as np

# Draw to files only, without opening a window.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Reproducibility ────────────────────────────────────────────────────────────
# With the seed fixed, every run draws the same losses and makes the same plots.
GLOBAL_RANDOM_SEED = 777
numpy_random_generator = np.random.default_rng(GLOBAL_RANDOM_SEED)

# ── Output paths ───────────────────────────────────────────────────────────────
SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIRECTORY)
PLOTS_OUTPUT_DIRECTORY = os.path.join(PROJECT_ROOT, "figures")
REPORTS_OUTPUT_DIRECTORY = os.path.join(PROJECT_ROOT, "reports")

os.makedirs(PLOTS_OUTPUT_DIRECTORY, exist_ok=True)
os.makedirs(REPORTS_OUTPUT_DIRECTORY, exist_ok=True)

print("="*72)
print("  Adaptive Hedge Project")
print(f"  Random seed : {GLOBAL_RANDOM_SEED}")
print(f"  Plots saved : {PLOTS_OUTPUT_DIRECTORY}")
print("="*72)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 -- SYNTHETIC LOSS GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def generate_stochastic_regime_losses(
    total_number_of_rounds: int,
    total_number_of_experts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a loss matrix for the STOCHASTIC regime.

    Setup:
        - Expert 0  : Bernoulli(0.3) -- best expert
        - Experts 1 to (K-1) : Bernoulli(0.5) -- sub-optimal experts
    The gap of 0.2 is large, so the best expert stands out within a few dozen
    rounds.

    Args:
        total_number_of_rounds  : T, the number of online learning rounds.
        total_number_of_experts : K, the number of available experts.
        rng                     : A seeded numpy Generator for reproducibility.

    Returns:
        loss_matrix : shape (T, K), dtype float64.  Each entry is in {0, 1}.
    """
    loss_matrix = np.zeros(
        (total_number_of_rounds, total_number_of_experts), dtype=np.float64
    )

    # Expert 0: Bernoulli(0.3) -- the best expert, a loss of 1 with probability 0.3
    loss_matrix[:, 0] = rng.binomial(
        n=1, p=0.3, size=total_number_of_rounds
    ).astype(np.float64)

    # Experts 1 ... K-1: Bernoulli(0.5) -- all sub-optimal
    for expert_index in range(1, total_number_of_experts):
        loss_matrix[:, expert_index] = rng.binomial(
            n=1, p=0.5, size=total_number_of_rounds
        ).astype(np.float64)

    return loss_matrix


def generate_adversarial_regime_losses(
    total_number_of_rounds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a loss matrix for the ADVERSARIAL regime (2 experts, best swaps).

    Setup:
        - t ≤ T/2 : Expert 0 ~ Bernoulli(0.3), Expert 1 ~ Bernoulli(0.7)
        - t > T/2 : Expert 0 ~ Bernoulli(0.7), Expert 1 ~ Bernoulli(0.3)

    Over all T rounds both experts end with almost the same total loss, about
    T/2. Regret compares the learner with the best SINGLE expert, so a learner
    that never notices the swap still ends with low regret. What it loses
    shows only against a player who switches at T/2.

    Hedge does notice, but late. At the swap the old expert leads by about
    0.4 * T/2 losses, and the weight moves only once that lead is gone, which
    takes about as long as it took to build.

    Args:
        total_number_of_rounds  : T, the number of rounds.
        rng                     : A seeded numpy Generator.

    Returns:
        loss_matrix : shape (T, 2), dtype float64.
    """
    total_number_of_experts = 2
    loss_matrix = np.zeros(
        (total_number_of_rounds, total_number_of_experts), dtype=np.float64
    )

    # With an odd T, the second half gets the extra round.
    halfway_round_boundary = total_number_of_rounds // 2

    # ── FIRST HALF: Expert 0 is good (p=0.3), Expert 1 is bad (p=0.7) ──────
    loss_matrix[:halfway_round_boundary, 0] = rng.binomial(
        n=1, p=0.3, size=halfway_round_boundary
    ).astype(np.float64)
    loss_matrix[:halfway_round_boundary, 1] = rng.binomial(
        n=1, p=0.7, size=halfway_round_boundary
    ).astype(np.float64)

    # ── SECOND HALF: Roles reversed -- Expert 1 is now good (p=0.3) ──────────
    remaining_rounds = total_number_of_rounds - halfway_round_boundary
    loss_matrix[halfway_round_boundary:, 0] = rng.binomial(
        n=1, p=0.7, size=remaining_rounds
    ).astype(np.float64)
    loss_matrix[halfway_round_boundary:, 1] = rng.binomial(
        n=1, p=0.3, size=remaining_rounds
    ).astype(np.float64)

    return loss_matrix


def generate_low_gap_stochastic_losses(
    total_number_of_rounds: int,
    total_number_of_experts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a loss matrix for the LOW-GAP STOCHASTIC regime.

    Setup:
        - Expert 0  : Bernoulli(0.49)  -- best expert, barely better
        - Experts 1...(K-1) : Bernoulli(0.50) -- worse by 0.01 a round

    The gap adds up to only about 100 losses in 10,000 rounds, while chance
    moves the difference between two experts by about 70. So T is too short to
    tell them apart with certainty. Theorem 9 still says that, with high
    probability, AdaHedge's regret stops growing, but only after far more
    rounds than these.

    Args:
        total_number_of_rounds  : T.
        total_number_of_experts : K.
        rng                     : A seeded numpy Generator.

    Returns:
        loss_matrix : shape (T, K), dtype float64.
    """
    loss_matrix = np.zeros(
        (total_number_of_rounds, total_number_of_experts), dtype=np.float64
    )

    # Expert 0: Bernoulli(0.49) -- narrowly best
    loss_matrix[:, 0] = rng.binomial(
        n=1, p=0.49, size=total_number_of_rounds
    ).astype(np.float64)

    # Experts 1 ... K-1: Bernoulli(0.50)
    for expert_index in range(1, total_number_of_experts):
        loss_matrix[:, expert_index] = rng.binomial(
            n=1, p=0.50, size=total_number_of_rounds
        ).astype(np.float64)

    return loss_matrix


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 -- HEDGE WITH FIXED LEARNING RATE
# ══════════════════════════════════════════════════════════════════════════════

def run_hedge_fixed_learning_rate(
    loss_matrix: np.ndarray,
    learning_rate: float,
) -> dict:
    """
    Run the standard Hedge algorithm with a fixed learning rate η.

    Algorithm:
        Initialise: w_1^k = 1/K for all k  (uniform prior)
        For t = 1, 2, ..., T:
            1. Output the probability vector w_t.
            2. Observe the loss vector ℓ_t ∈ [0,1]^K.
            3. Update cumulative losses: L_t^k = L_{t-1}^k + ℓ_t^k
            4. Recompute weights: w_{t+1}^k ∝ exp(−η · L_t^k)

    The weights come from the cumulative losses each round. Multiplying the last
    weights by exp(−η ℓ_t^k) is the same on paper, but on a computer a weight
    that falls far enough becomes exactly 0 and can never come back.

    Args:
        loss_matrix   : shape (T, K) array of per-round per-expert losses in [0,1].
        learning_rate : η > 0, the fixed learning rate.

    Returns:
        A dict with keys:
            'cumulative_loss_of_learner'      : shape (T,) -- learner's cum. loss per round
            'cumulative_loss_of_best_expert'  : shape (T,) -- best expert's cum. loss
            'cumulative_regret_of_learner'    : shape (T,) -- regret at each round
            'expert_probability_allocation_weights' : shape (T+1, K) -- weight history
    """
    total_number_of_rounds, total_number_of_experts = loss_matrix.shape

    # ── Allocate output arrays ────────────────────────────────────────────────
    # Round t of the paper is row t-1 here.
    accumulated_loss_of_individual_experts = np.zeros(
        total_number_of_experts, dtype=np.float64
    )
    cumulative_loss_of_learner_over_time = np.zeros(
        total_number_of_rounds, dtype=np.float64
    )
    cumulative_loss_of_best_expert_over_time = np.zeros(
        total_number_of_rounds, dtype=np.float64
    )
    # Row i holds the weights played in round i, counted from 0. The last row is
    # what Hedge would play next.
    expert_probability_allocation_weight_history = np.zeros(
        (total_number_of_rounds + 1, total_number_of_experts), dtype=np.float64
    )

    # ── Initialise weights: uniform prior  ────────────────────────────────────
    initial_uniform_probability = 1.0 / total_number_of_experts
    current_expert_probability_weights = np.full(
        total_number_of_experts, initial_uniform_probability, dtype=np.float64
    )
    expert_probability_allocation_weight_history[0] = current_expert_probability_weights

    running_cumulative_learner_loss = 0.0

    # ── Main learning loop ────────────────────────────────────────────────────
    for round_index in range(total_number_of_rounds):

        # Step 1: The learner outputs w_t and incurs expected loss w_t · ℓ_t
        per_round_learner_loss = np.dot(
            current_expert_probability_weights, loss_matrix[round_index]
        )
        running_cumulative_learner_loss += per_round_learner_loss
        cumulative_loss_of_learner_over_time[round_index] = running_cumulative_learner_loss

        # Step 2: Update cumulative expert losses  L_t^k = L_{t-1}^k + ℓ_t^k
        accumulated_loss_of_individual_experts += loss_matrix[round_index]

        # Step 3: Compute new weights using the log-sum-exp trick for stability.
        #
        #   Exponent of each expert: x_k = −η · L_t^k
        #   w ∝ exp(x)           once losses are large, all are 0, and 0/0 follows
        #   w ∝ exp(x − max(x))  the leading expert always gets exp(0) = 1
        #
        #   The shift cancels in the division, so this is exact, not an
        #   approximation.
        raw_log_weight_unnormalised = (
            -learning_rate * accumulated_loss_of_individual_experts
        )
        log_weight_stabilisation_shift = np.max(raw_log_weight_unnormalised)
        stabilised_unnormalised_weights = np.exp(
            raw_log_weight_unnormalised - log_weight_stabilisation_shift
        )
        # Divide by the sum, so that the weights add up to 1.
        normalisation_constant = np.sum(stabilised_unnormalised_weights)
        current_expert_probability_weights = (
            stabilised_unnormalised_weights / normalisation_constant
        )
        expert_probability_allocation_weight_history[round_index + 1] = (
            current_expert_probability_weights
        )

    # ── Compute regret ────────────────────────────────────────────────────────
    # Regret_T = Σ_t w_t · ℓ_t − min_k L_T^k
    #
    # At each round t the best expert is the one with the lowest total loss so
    # far, so it can change on the way.
    cumulative_expert_losses_over_time = np.cumsum(loss_matrix, axis=0)
    cumulative_loss_of_best_expert_over_time = np.min(
        cumulative_expert_losses_over_time, axis=1
    )
    cumulative_regret_of_learner_over_time = (
        cumulative_loss_of_learner_over_time
        - cumulative_loss_of_best_expert_over_time
    )

    return {
        "cumulative_loss_of_learner": cumulative_loss_of_learner_over_time,
        "cumulative_loss_of_best_expert": cumulative_loss_of_best_expert_over_time,
        "cumulative_regret_of_learner": cumulative_regret_of_learner_over_time,
        "expert_probability_allocation_weights": (
            expert_probability_allocation_weight_history
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 -- ADAHEDGE (ADAPTIVE LEARNING RATE WITH DOUBLING TRICK)
# ══════════════════════════════════════════════════════════════════════════════

def run_adahedge_algorithm(
    loss_matrix: np.ndarray,
    segment_learning_rate_decay_factor: float = 2.0,
) -> dict:
    """
    Run the AdaHedge algorithm.

    The algorithm divides the T rounds into segments. Within a segment it runs
    Hedge with a fixed learning rate. When the mixability gap added up over the
    segment reaches the budget, a new segment starts: the rate is divided by phi
    and all weights go back to 1/K.

    HOW THE MIXABILITY GAP IS COMPUTED:
        delta_t = w_t . ell_t + (1/eta) * log(w_t . exp(-eta ell_t))
                = w_t . ell_t + (1/eta) * [log(Z_t) - log(Z_{t-1})]

        where  Z_{t-1} = sum_k exp(-eta * S^k)              (before round t)
               Z_t     = sum_k exp(-eta * (S^k + ell_t^k))  (after round t)

        S^k is the total loss of expert k within the current segment. Both logs
        come from a stable log-sum-exp over S, so the log of a single weight is
        never needed. log(Z_t) is kept and used as log(Z_{t-1}) in the next round.

    WHY NOT UPDATE THE WEIGHTS ROUND BY ROUND:
        The log of each weight must stay finite, so that needs a floor, such as
        1e-300. But 1e-300 is exp(-690). In the adversarial regime the losing
        expert falls about 2,000 losses behind, and the floor remembers only 690
        of them. Its weight comes back about 3,300 rounds too early, and the
        regret drops to about -1,300.

        That number gives the mistake away. A learner that switches in time can
        beat every single expert, but Hedge at one fixed rate can't. Its loss is
        the mix loss, which is never below the best expert's, plus the
        mixability gap, which is never below 0 (Lemma 1).

    Args:
        loss_matrix                        : shape (T, K), losses in [0,1].
        segment_learning_rate_decay_factor : phi > 1.  Default = 2 (paper).

    Returns dict with keys:
        'cumulative_loss_of_learner'            : shape (T,)
        'cumulative_loss_of_best_expert'        : shape (T,)
        'cumulative_regret_of_learner'          : shape (T,)
        'expert_probability_allocation_weights' : shape (T+1, K)
        'learning_rate_at_each_round'           : shape (T,)
        'segment_boundary_round_indices'        : list of int
        'total_number_of_segments_used'         : int
    """
    total_number_of_rounds, total_number_of_experts = loss_matrix.shape

    # -- Output arrays ---------------------------------------------------------
    cumulative_loss_of_learner_over_time = np.zeros(
        total_number_of_rounds, dtype=np.float64
    )
    expert_probability_allocation_weight_history = np.zeros(
        (total_number_of_rounds + 1, total_number_of_experts), dtype=np.float64
    )
    learning_rate_at_each_round = np.zeros(
        total_number_of_rounds, dtype=np.float64
    )
    segment_boundary_round_indices = []

    # -- AdaHedge state --------------------------------------------------------
    # The paper starts with eta = phi, and the first segment divides it by phi
    # right away. So eta_1 = 1.
    current_learning_rate_eta = segment_learning_rate_decay_factor
    accumulated_mixability_gap_within_segment = 0.0
    mixability_gap_budget_limit_for_segment   = 0.0   # set when a segment starts
    running_cumulative_learner_loss           = 0.0
    eulers_number = np.exp(1.0)

    # -- Total losses within the current segment --------------------------------
    #
    # S^k = sum of ell_s^k for all s in the current segment before round t.
    # Weights at round t:  w_t^k = exp(-eta * S^k) / Z_{t-1}
    # Setting S to 0 at a new segment sets all weights back to 1/K.
    segment_cumulative_losses_per_expert = np.zeros(
        total_number_of_experts, dtype=np.float64
    )

    # Cached log(Z_{t-1}):  at a fresh segment start, S^k=0 for all k,
    # so Z_0 = sum_k exp(0) = K, hence log(Z_0) = log(K).
    log_normalisation_constant_at_previous_round = np.log(
        float(total_number_of_experts)
    )

    # -- Main loop -------------------------------------------------------------
    for round_index in range(total_number_of_rounds):

        # ---- Segment reset check ---------------------------------------------
        # The paper's condition: t = 1 or Delta >= b(eta).
        should_start_new_segment = (
            round_index == 0
            or accumulated_mixability_gap_within_segment
               >= mixability_gap_budget_limit_for_segment
        )

        if should_start_new_segment:
            # eta <- eta / phi
            current_learning_rate_eta /= segment_learning_rate_decay_factor

            # Budget b(eta) = (1/(e-1) + 1/eta) * ln(K)
            mixability_gap_budget_limit_for_segment = (
                (1.0 / (eulers_number - 1.0) + 1.0 / current_learning_rate_eta)
                * np.log(total_number_of_experts)
            )

            accumulated_mixability_gap_within_segment = 0.0

            # All weights go back to 1/K.
            segment_cumulative_losses_per_expert = np.zeros(
                total_number_of_experts, dtype=np.float64
            )

            # Z_0 = K again.
            log_normalisation_constant_at_previous_round = np.log(
                float(total_number_of_experts)
            )

            segment_boundary_round_indices.append(round_index)

        learning_rate_at_each_round[round_index] = current_learning_rate_eta

        # ---- Compute weights from scratch via log-sum-exp -------------------
        #
        # w_t^k = exp(-eta * S^k) / Z_{t-1}
        # Subtracting max(-eta * S^k) gives the leading expert exp(0) = 1, so the
        # sum is never 0 and no weight needs a floor.
        raw_log_weight_per_expert = (
            -current_learning_rate_eta * segment_cumulative_losses_per_expert
        )
        log_shift_weights = np.max(raw_log_weight_per_expert)
        unnormalised_weights = np.exp(
            raw_log_weight_per_expert - log_shift_weights
        )
        current_expert_probability_weights = (
            unnormalised_weights / np.sum(unnormalised_weights)
        )
        expert_probability_allocation_weight_history[round_index] = (
            current_expert_probability_weights
        )

        # ---- Learner loss:  w_t . ell_t -------------------------------------
        per_round_learner_loss = np.dot(
            current_expert_probability_weights, loss_matrix[round_index]
        )
        running_cumulative_learner_loss += per_round_learner_loss
        cumulative_loss_of_learner_over_time[round_index] = (
            running_cumulative_learner_loss
        )

        # ---- Update segment cumulative losses --------------------------------
        # S^k <- S^k + ell_t^k  for all k.
        # Done BEFORE computing log(Z_t) so that Z_t uses the updated losses.
        segment_cumulative_losses_per_expert += loss_matrix[round_index]

        # ---- Mixability gap via log-partition ratio --------------------------
        #
        # delta_t = w_t . ell_t + (1/eta) * log(w_t . exp(-eta ell_t))
        #
        # Put in w_t^k = exp(-eta S^k) / Z_{t-1}:
        #   log(w_t . exp(-eta ell_t))
        #     = log[ sum_k exp(-eta S^k) * exp(-eta ell_t^k) ] - log(Z_{t-1})
        #     = log[ sum_k exp(-eta * (S^k + ell_t^k)) ] - log(Z_{t-1})
        #     = log(Z_t) - log(Z_{t-1})
        #
        # delta_t is never below 0 (Lemma 1). Log is concave, so by Jensen's
        # inequality log(w_t . exp(-eta ell_t)) >= -eta * (w_t . ell_t).
        raw_log_weight_per_expert_updated = (
            -current_learning_rate_eta * segment_cumulative_losses_per_expert
        )
        log_shift_updated = np.max(raw_log_weight_per_expert_updated)
        log_normalisation_constant_at_current_round = (
            log_shift_updated
            + np.log(np.sum(np.exp(
                raw_log_weight_per_expert_updated - log_shift_updated
            )))
        )

        # log(w_t . exp(-eta ell_t)) = log(Z_t) - log(Z_{t-1})
        stable_log_mixture_likelihood = (
            log_normalisation_constant_at_current_round
            - log_normalisation_constant_at_previous_round
        )

        mixability_gap_at_current_round = (
            per_round_learner_loss
            + (1.0 / current_learning_rate_eta) * stable_log_mixture_likelihood
        )
        accumulated_mixability_gap_within_segment += mixability_gap_at_current_round

        # log(Z_t) is log(Z_{t-1}) of the next round.
        log_normalisation_constant_at_previous_round = (
            log_normalisation_constant_at_current_round
        )

    # -- Store final weight vector ---------------------------------------------
    raw_final  = -current_learning_rate_eta * segment_cumulative_losses_per_expert
    unnorm_fin = np.exp(raw_final - np.max(raw_final))
    expert_probability_allocation_weight_history[total_number_of_rounds] = (
        unnorm_fin / np.sum(unnorm_fin)
    )

    # -- Compute cumulative regret --------------------------------------------
    cumulative_expert_losses_over_time = np.cumsum(loss_matrix, axis=0)
    cumulative_loss_of_best_expert_over_time = np.min(
        cumulative_expert_losses_over_time, axis=1
    )
    cumulative_regret_of_learner_over_time = (
        cumulative_loss_of_learner_over_time
        - cumulative_loss_of_best_expert_over_time
    )

    total_number_of_segments_used = len(segment_boundary_round_indices)

    return {
        "cumulative_loss_of_learner":            cumulative_loss_of_learner_over_time,
        "cumulative_loss_of_best_expert":        cumulative_loss_of_best_expert_over_time,
        "cumulative_regret_of_learner":          cumulative_regret_of_learner_over_time,
        "expert_probability_allocation_weights": expert_probability_allocation_weight_history,
        "learning_rate_at_each_round":           learning_rate_at_each_round,
        "segment_boundary_round_indices":        segment_boundary_round_indices,
        "total_number_of_segments_used":         total_number_of_segments_used,
    }



# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 -- WHAT THE THEORY ALLOWS
# ══════════════════════════════════════════════════════════════════════════════

def compute_adahedge_regret_limit(
    number_of_segments_used: int,
    total_number_of_experts: int,
    segment_learning_rate_decay_factor: float = 2.0,
) -> float:
    """
    The highest regret AdaHedge can have after m segments, for any losses in
    [0, 1]. This is Lemma 4 of van Erven et al. (2011):

        R  <  2 ln K * (phi^m - 1)/(phi - 1)  +  m * (ln K/(e-1) + 1/8)

    Theorem 5 bounds m by the best expert's loss. It gives the growth rate,
    sqrt(L* ln K), but leaves its second term as O(ln(L*+2) ln K). Lemma 4 has
    no open constants, and it's much tighter when few segments were needed.

    Args:
        number_of_segments_used            : m, the first segment included.
        total_number_of_experts            : K.
        segment_learning_rate_decay_factor : phi.
    """
    phi = segment_learning_rate_decay_factor
    m = number_of_segments_used
    log_k = np.log(total_number_of_experts)
    return float(
        2.0 * log_k * (phi**m - 1.0) / (phi - 1.0)
        + m * (log_k / (np.e - 1.0) + 1.0 / 8.0)
    )


def compute_fixed_hedge_worst_case_bound(
    total_number_of_rounds: int,
    total_number_of_experts: int,
) -> np.ndarray:
    """
    Compute the worst-case regret bound for Hedge with η = √(8 ln K / T).

    Evaluated as √(t · ln K / 2) at every round t: what Hedge guarantees when its
    rate is tuned to exactly t rounds. No single rate is tuned to all of them.
    So a run with one fixed rate, η*(T) included, may cross this curve before
    round T without breaking any theorem.

    Args:
        total_number_of_rounds  : T.
        total_number_of_experts : K.

    Returns:
        worst_case_bound : shape (T,).
    """
    round_indices = np.arange(1, total_number_of_rounds + 1, dtype=np.float64)
    worst_case_bound = np.sqrt(
        round_indices * np.log(total_number_of_experts) / 2.0
    )
    return worst_case_bound


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 -- PLOT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

# ── Colour palette ────────────────────────────────────────────────────────────
COLOR_ADAHEDGE           = "#F72585"   # Hot magenta    — the one to follow
COLOR_BEST_EXPERT        = "#06D6A0"   # Emerald teal   — lowest total loss so far
COLOR_HEDGE_CONSERVATIVE = "#4CC9F0"   # Icy cyan       — η = 0.1
COLOR_HEDGE_MODERATE     = "#FF9F1C"   # Warm amber     — η = 0.5
COLOR_HEDGE_AGGRESSIVE   = "#F77F00"   # Vivid orange   — η = 1.0
COLOR_HEDGE_WORST_CASE   = "#4361EE"   # Indigo         — η = η*(T) optimal
COLOR_HEDGE_POSTHOC      = "#9B5DE5"   # Soft violet    — η = η*(L*) post-hoc
COLOR_THEORETICAL_BOUND  = "#666680"   # Muted grey     — dashed bound reference
_ACCENT_AMBER            = "#FFBE0B"   # Amber          — segment boundaries

# ── Per-algorithm style maps (shared by all three plot functions) ─────────────
_ALGO_COLOUR = {
    "AdaHedge (φ=2)":            COLOR_ADAHEDGE,
    "Hedge η=0.1":               COLOR_HEDGE_CONSERVATIVE,
    "Hedge η=0.5":               COLOR_HEDGE_MODERATE,
    "Hedge η=1.0":               COLOR_HEDGE_AGGRESSIVE,
    "Hedge η=η*(T) worst-case":  COLOR_HEDGE_WORST_CASE,
    "Hedge η=η*(L*) post-hoc":   COLOR_HEDGE_POSTHOC,
}
_ALGO_LINESTYLE = {
    "AdaHedge (φ=2)":            "-",
    "Hedge η=0.1":               "-.",
    "Hedge η=0.5":               "-.",
    "Hedge η=1.0":               "-.",
    "Hedge η=η*(T) worst-case":  ":",
    "Hedge η=η*(L*) post-hoc":   ":",
}
_ALGO_LINEWIDTH = {
    "AdaHedge (φ=2)":            2.6,   # thicker than the rest
    "Hedge η=0.1":               1.3,
    "Hedge η=0.5":               1.3,
    "Hedge η=1.0":               1.3,
    "Hedge η=η*(T) worst-case":  1.6,
    "Hedge η=η*(L*) post-hoc":   1.6,
}

# ── Dark-theme colour tokens ──────────────────────────────────────────────────
_BG    = "#0A0A14"   # figure background (very dark navy)
_PANEL = "#0F0F1F"   # axes panel (slightly lighter — adds depth)
_SPINE = "#252540"   # spine / border lines
_GRID  = "#1A1A30"   # grid lines
_LABEL = "#D0D0EE"   # axis / tick labels
_TITLE = "#EEEEFF"   # title text

# ── Global matplotlib style ───────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  _BG,
    "axes.facecolor":    _PANEL,
    "axes.edgecolor":    _SPINE,
    "axes.labelcolor":   _LABEL,
    "axes.titlecolor":   _TITLE,
    "text.color":        _LABEL,
    "xtick.color":       _LABEL,
    "ytick.color":       _LABEL,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "grid.color":        _GRID,
    "grid.linestyle":    "-",
    "grid.alpha":        1.0,
    "grid.linewidth":    0.6,
    "legend.facecolor":  _BG,
    "legend.edgecolor":  _SPINE,
    "legend.labelcolor": _LABEL,
    "legend.framealpha": 0.90,
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "axes.titlepad":     10,
    "lines.linewidth":   1.8,
    "lines.antialiased": True,
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "savefig.facecolor": _BG,
})


def _style_axis(ax, title: str, xlabel: str, ylabel: str, round_indices):
    """Apply consistent dark-theme finishing touches to an axis."""
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.set_xlim(round_indices[0], round_indices[-1])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.8)
    ax.minorticks_on()
    ax.grid(True, which="major", linewidth=0.6)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.6)
    ax.tick_params(axis="both", which="major", length=4, width=0.8, pad=4)
    ax.tick_params(axis="both", which="minor", length=2, width=0.5)


def save_figure_to_plots_directory(figure_handle, filename_without_extension: str):
    full_output_path = os.path.join(
        PLOTS_OUTPUT_DIRECTORY, filename_without_extension + ".png"
    )
    figure_handle.savefig(full_output_path, bbox_inches="tight")
    plt.close(figure_handle)
    print(f"  [SAVED] {full_output_path}")


def plot_cumulative_losses(
    round_indices: np.ndarray,
    results_by_algorithm_name: dict,
    cumulative_best_expert_losses: np.ndarray,
    regime_display_name: str,
    filename_prefix: str,
) -> None:
    """Plot cumulative loss over time for all algorithms + best expert."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        round_indices, cumulative_best_expert_losses,
        color=COLOR_BEST_EXPERT, linewidth=2.0, linestyle="--",
        label="Best Expert in Hindsight (L*_T)", zorder=5,
    )
    for label, result in results_by_algorithm_name.items():
        is_hero = "AdaHedge" in label
        ax.plot(
            round_indices, result["cumulative_loss_of_learner"],
            color=_ALGO_COLOUR.get(label, "#FFFFFF"),
            linestyle=_ALGO_LINESTYLE.get(label, "-"),
            linewidth=_ALGO_LINEWIDTH.get(label, 1.8),
            alpha=1.0 if is_hero else 0.80,
            zorder=10 if is_hero else 3,
            label=label,
        )

    ax.legend(loc="upper left", fontsize=8, borderpad=0.6,
              labelspacing=0.4, handlelength=2.0)
    _style_axis(ax,
                title=f"Cumulative Losses — {regime_display_name}",
                xlabel="Round  t",
                ylabel=r"Cumulative Loss  $\sum_{s=1}^{t}\,\ell_s$",
                round_indices=round_indices)
    fig.tight_layout()
    save_figure_to_plots_directory(fig, f"{filename_prefix}-cumulative-loss")


def plot_cumulative_regrets(
    round_indices: np.ndarray,
    results_by_algorithm_name: dict,
    total_number_of_experts: int,
    regime_display_name: str,
    filename_prefix: str,
) -> None:
    """Plot cumulative regret, with the limit of a Hedge tuned to each t."""
    fig, ax = plt.subplots(figsize=(8, 5))

    T     = len(round_indices)
    bound = compute_fixed_hedge_worst_case_bound(T, total_number_of_experts)
    ax.plot(
        round_indices, bound,
        color=COLOR_THEORETICAL_BOUND, linestyle="--", linewidth=1.4,
        label=r"Limit for Hedge tuned to $t$ rounds: $\sqrt{t\,\ln K\,/\,2}$", zorder=2,
    )
    for label, result in results_by_algorithm_name.items():
        is_hero = "AdaHedge" in label
        ax.plot(
            round_indices, result["cumulative_regret_of_learner"],
            color=_ALGO_COLOUR.get(label, "#FFFFFF"),
            linestyle=_ALGO_LINESTYLE.get(label, "-"),
            linewidth=_ALGO_LINEWIDTH.get(label, 1.8),
            alpha=1.0 if is_hero else 0.80,
            zorder=10 if is_hero else 3,
            label=label,
        )

    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    ax.legend(loc="upper left", fontsize=8, borderpad=0.6,
              labelspacing=0.4, handlelength=2.0)
    _style_axis(ax,
                title=f"Cumulative Regret — {regime_display_name}",
                xlabel="Round  t",
                ylabel=r"Cumulative Regret  $R_t$",
                round_indices=round_indices)
    fig.tight_layout()
    save_figure_to_plots_directory(fig, f"{filename_prefix}-cumulative-regret")


def plot_adahedge_learning_rate_decay(
    round_indices: np.ndarray,
    adahedge_result: dict,
    regime_display_name: str,
    filename_prefix: str,
) -> None:
    """Plot the AdaHedge learning rate η_t, with a line at every reset."""
    eta_traj   = adahedge_result["learning_rate_at_each_round"]
    boundaries = adahedge_result["segment_boundary_round_indices"]
    n_segments = adahedge_result["total_number_of_segments_used"]

    fig, ax = plt.subplots(figsize=(8, 4))

    # The first segment starts the run, so it isn't a reset.
    for i, bnd in enumerate(boundaries[1:]):
        ax.axvline(
            x=bnd + 1, color=_ACCENT_AMBER, linestyle="--",
            alpha=0.50, linewidth=0.9,
            label="Reset (Δ ≥ b(η))" if i == 0 else None,
        )

    ax.plot(
        round_indices, eta_traj,
        color=COLOR_ADAHEDGE, linewidth=2.2,
        label=f"η_t  (AdaHedge, φ=2), segments: {n_segments}",
    )

    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=8, borderpad=0.6, labelspacing=0.4)
    _style_axis(ax,
                title=f"AdaHedge Learning Rate Decay — {regime_display_name}",
                xlabel="Round  t",
                ylabel=r"Learning Rate  $\eta_t$  (log scale)",
                round_indices=round_indices)
    fig.tight_layout()
    save_figure_to_plots_directory(fig, f"{filename_prefix}-learning-rate-decay")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 -- SIMULATION RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def compute_follow_the_leader_regret(loss_matrix: np.ndarray) -> float:
    """
    Final regret of always playing the expert with the lowest total loss so far,
    shared equally when several are tied. The simplest learner there is: where
    even this one has a low regret, the losses are easy.
    """
    total_losses = np.cumsum(loss_matrix, axis=0)
    losses_before_round = np.vstack([np.zeros(loss_matrix.shape[1]), total_losses[:-1]])
    is_leader = losses_before_round == losses_before_round.min(axis=1, keepdims=True)
    weights = is_leader / is_leader.sum(axis=1, keepdims=True)
    return float((weights * loss_matrix).sum() - total_losses[-1].min())


def print_adahedge_details(
    adahedge_result: dict,
    loss_matrix: np.ndarray,
    segment_learning_rate_decay_factor: float,
) -> None:
    """Print what the report says about one AdaHedge run."""
    starts = adahedge_result["segment_boundary_round_indices"]
    regret = adahedge_result["cumulative_regret_of_learner"]
    number_of_segments = len(starts)
    limit = compute_adahedge_regret_limit(
        number_of_segments_used=number_of_segments,
        total_number_of_experts=loss_matrix.shape[1],
        segment_learning_rate_decay_factor=segment_learning_rate_decay_factor,
    )
    regret_at_segment_ends = regret[[*(start - 1 for start in starts[1:]), -1]]
    regret_in_each_segment = np.diff(regret_at_segment_ends, prepend=0.0)

    print(f"    -> Segments used: {number_of_segments}, so {number_of_segments - 1} resets")
    print(f"    -> Segments start at rounds: {[start + 1 for start in starts]}")
    print(f"    -> Final regret : {regret[-1]:.4f}")
    print(f"    -> Highest regret possible (Lemma 4): {limit:.4f}")
    print(f"    -> Regret after 200 rounds: {regret[199]:.4f}")
    print(f"    -> Regret gained in each segment: {np.round(regret_in_each_segment, 2).tolist()}")

    total_losses = loss_matrix.sum(axis=0)
    leader_at_each_round = np.cumsum(loss_matrix, axis=0).argmin(axis=1)
    rounds_behind = np.flatnonzero(leader_at_each_round != total_losses.argmin())
    print(f"    -> Total loss of each expert: {total_losses.astype(int).tolist()}")
    print(f"    -> The best expert was last behind in round: "
          f"{rounds_behind[-1] + 1 if len(rounds_behind) else 'never'}")
    print(f"    -> Regret of equal weights, never learning: {total_losses.mean() - total_losses.min():.4f}")
    print(f"    -> Regret of following the leader: {compute_follow_the_leader_regret(loss_matrix):.4f}")


def run_full_simulation_for_regime(
    loss_matrix: np.ndarray,
    regime_display_name: str,
    filename_prefix: str,
    segment_learning_rate_decay_factor: float = 2.0,
) -> dict:
    """
    Run a complete simulation experiment for a single loss regime.

    Runs AdaHedge and five fixed-η Hedge variants, then draws three plots: the
    cumulative loss, the regret, and AdaHedge's learning rate.

    Args:
        loss_matrix                        : (T, K) loss matrix for this regime.
        regime_display_name                : Name for titles.
        filename_prefix                    : Filename prefix for saved plots.
        segment_learning_rate_decay_factor : φ for AdaHedge (default 2).

    Returns:
        The AdaHedge result, so main() can look closer at one regime.
    """
    total_number_of_rounds, total_number_of_experts = loss_matrix.shape
    round_indices = np.arange(1, total_number_of_rounds + 1, dtype=np.float64)

    print("\n" + "-"*60)
    print(f"  Regime : {regime_display_name}")
    print(f"  T = {total_number_of_rounds} rounds,  K = {total_number_of_experts} experts")
    print("-"*60)

    # ── 1. Run AdaHedge ───────────────────────────────────────────────────────
    print("  Running AdaHedge ...")
    adahedge_result = run_adahedge_algorithm(
        loss_matrix=loss_matrix,
        segment_learning_rate_decay_factor=segment_learning_rate_decay_factor,
    )
    print_adahedge_details(
        adahedge_result, loss_matrix, segment_learning_rate_decay_factor
    )

    # ── 2. Run fixed-eta Hedge variants ──────────────────────────────────────
    #
    # L*_T, the total loss of the best expert, sets the post-hoc eta.
    cumulative_expert_losses_final = np.sum(loss_matrix, axis=0)
    best_expert_total_cumulative_loss = np.min(cumulative_expert_losses_final)

    # Worst-case optimal eta (requires knowing T):
    #   eta* = sqrt(8 * ln(K) / T)
    #
    # Derivation: the Hedge regret bound (via Hoeffding on the cumulant
    # generating function) is:
    #   R_Hedge(T) <= ln(K)/eta + eta*T/8
    # Minimising over eta: d/d_eta [ln(K)/eta + eta*T/8] = 0
    #   => -ln(K)/eta^2 + T/8 = 0  => eta* = sqrt(8*ln(K)/T)
    # At this eta*, the bound equals:
    #   2 * sqrt(T*ln(K)/8) = sqrt(T*ln(K)/2)  <- the reference bound in plots
    worst_case_optimal_learning_rate = np.sqrt(
        8.0 * np.log(total_number_of_experts) / total_number_of_rounds
    )

    # Post-hoc optimal eta. It needs L*_T in advance, so it's cheating:
    #   eta* = ln(1 + sqrt(2*ln(K) / L*_T))
    #
    # This is the formula of Cesa-Bianchi & Lugosi (2006). Its regret is at most
    # sqrt(2*L*_T*ln(K)) + ln(K). The AdaHedge paper uses the simpler
    # sqrt(2*ln(K)/L*_T), which has the same bound (its footnote 1).
    #
    # If the best expert never loses, L*_T is 0 and the formula divides by it.
    # Then eta = 1.0.
    if best_expert_total_cumulative_loss > 1e-10:
        posthoc_optimal_learning_rate = np.log(
            1.0 + np.sqrt(
                2.0 * np.log(total_number_of_experts)
                / best_expert_total_cumulative_loss
            )
        )
    else:
        posthoc_optimal_learning_rate = 1.0

    # The paper's bounds hold for eta in (0, 1].
    posthoc_optimal_learning_rate = min(posthoc_optimal_learning_rate, 1.0)

    fixed_learning_rate_values = {
        "Hedge η=0.1":              0.1,
        "Hedge η=0.5":              0.5,
        "Hedge η=1.0":              1.0,
        "Hedge η=η*(T) worst-case": worst_case_optimal_learning_rate,
        "Hedge η=η*(L*) post-hoc":  posthoc_optimal_learning_rate,
    }

    all_results = {"AdaHedge (φ=2)": adahedge_result}

    for algorithm_label, fixed_eta in fixed_learning_rate_values.items():
        print(f"  Running {algorithm_label.replace('η', 'eta')} (eta = {fixed_eta:.5f}) ...")
        hedge_result = run_hedge_fixed_learning_rate(
            loss_matrix=loss_matrix,
            learning_rate=fixed_eta,
        )
        all_results[algorithm_label] = hedge_result
        fixed_rate_regret = hedge_result["cumulative_regret_of_learner"]
        print(
            f"    -> Final regret : {fixed_rate_regret[-1]:.4f}  "
            f"(highest on the way: {fixed_rate_regret.max():.4f})"
        )

    limit_when_tuned_to_all_rounds = compute_fixed_hedge_worst_case_bound(
        total_number_of_rounds, total_number_of_experts
    )[-1]
    print(f"  Highest regret possible for eta*(T): {limit_when_tuned_to_all_rounds:.4f}")

    # ── 3. Extract best-expert cumulative losses (from AdaHedge result) ───────
    cumulative_best_expert_losses = adahedge_result["cumulative_loss_of_best_expert"]

    # ── 4. Generate plots ──────────────────────────────────────────────────────
    print("  Generating plots ...")

    plot_cumulative_losses(
        round_indices=round_indices,
        results_by_algorithm_name=all_results,
        cumulative_best_expert_losses=cumulative_best_expert_losses,
        regime_display_name=regime_display_name,
        filename_prefix=filename_prefix,
    )

    plot_cumulative_regrets(
        round_indices=round_indices,
        results_by_algorithm_name=all_results,
        total_number_of_experts=total_number_of_experts,
        regime_display_name=regime_display_name,
        filename_prefix=filename_prefix,
    )

    plot_adahedge_learning_rate_decay(
        round_indices=round_indices,
        adahedge_result=adahedge_result,
        regime_display_name=regime_display_name,
        filename_prefix=filename_prefix,
    )

    print(f"  All good, Done with '{regime_display_name}'")
    return adahedge_result


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 -- MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Draw the losses of all three regimes, run every algorithm on each, and make
    the plots.

    Configuration:
        T = 10 000 rounds   (as in the paper's experiments)
        K = 4 experts       (stochastic and low-gap regimes)
        K = 2 experts       (adversarial regime: two experts swap roles)
        φ = 2               (as in the paper's experiments)
    """
    total_number_of_rounds       = 10_000
    number_of_experts_standard   = 4      # For stochastic and low-gap regimes
    phi                          = 2.0   # Segment decay factor

    # ── 1. STOCHASTIC REGIME ─────────────────────────────────────────────────
    print("\n[REGIME 1] Stochastic -- Bernoulli(0.3) vs Bernoulli(0.5)")
    stochastic_loss_matrix = generate_stochastic_regime_losses(
        total_number_of_rounds=total_number_of_rounds,
        total_number_of_experts=number_of_experts_standard,
        rng=numpy_random_generator,
    )
    stochastic_result = run_full_simulation_for_regime(
        loss_matrix=stochastic_loss_matrix,
        regime_display_name=(
            "Stochastic  "
            "[Expert 0: Bernoulli(0.3),  Others: Bernoulli(0.5)]"
        ),
        filename_prefix="stochastic",
        segment_learning_rate_decay_factor=phi,
    )
    # Row i holds the weights of round i+1. The last row is never played.
    weights = stochastic_result["expert_probability_allocation_weights"][:-1]
    last_round_below = int(np.flatnonzero(weights[:, 0] < 0.99)[-1]) + 1
    print(f"  Expert 0 has over 99% of the weight from round {last_round_below + 1} on")

    # ── 2. ADVERSARIAL REGIME ─────────────────────────────────────────────────
    print("\n[REGIME 2] Adversarial -- best expert swaps at t = T/2")
    adversarial_loss_matrix = generate_adversarial_regime_losses(
        total_number_of_rounds=total_number_of_rounds,
        rng=numpy_random_generator,
    )
    adversarial_result = run_full_simulation_for_regime(
        loss_matrix=adversarial_loss_matrix,
        regime_display_name=(
            "Adversarial  "
            "[Best expert swaps halfway:  Expert 0->1 at t=T/2]"
        ),
        filename_prefix="adversarial",
        segment_learning_rate_decay_factor=phi,
    )
    halfway = total_number_of_rounds // 2
    weights = adversarial_result["expert_probability_allocation_weights"][:-1]
    learner_loss = adversarial_result["cumulative_loss_of_learner"]
    rounds_new_expert_leads = np.flatnonzero(weights[halfway:, 1] > 0.5)
    loss_if_switched_at_swap = (
        adversarial_loss_matrix[:halfway, 0].sum()
        + adversarial_loss_matrix[halfway:, 1].sum()
    )
    if len(rounds_new_expert_leads):
        print(f"  Rounds after the swap until the new best expert leads: {rounds_new_expert_leads[0]}")
    else:
        print("  The new best expert never takes the lead")
    print(f"  Lead of the old best expert at the swap: "
          f"{adversarial_loss_matrix[:halfway, 1].sum() - adversarial_loss_matrix[:halfway, 0].sum():.0f}")
    print(f"  AdaHedge's loss before the swap: {learner_loss[halfway - 1]:.0f}, "
          f"after it: {learner_loss[-1] - learner_loss[halfway - 1]:.0f}")
    print(f"  Loss of a player who switches at the swap: {loss_if_switched_at_swap:.0f}")

    # ── 3. LOW-GAP STOCHASTIC REGIME ──────────────────────────────────────────
    print("\n[REGIME 3] Low-Gap Stochastic -- Bernoulli(0.49) vs Bernoulli(0.50)")
    low_gap_loss_matrix = generate_low_gap_stochastic_losses(
        total_number_of_rounds=total_number_of_rounds,
        total_number_of_experts=number_of_experts_standard,
        rng=numpy_random_generator,
    )
    run_full_simulation_for_regime(
        loss_matrix=low_gap_loss_matrix,
        regime_display_name=(
            "Low-Gap Stochastic  "
            "[Expert 0: Bernoulli(0.49),  Others: Bernoulli(0.50)]"
        ),
        filename_prefix="low-gap",
        segment_learning_rate_decay_factor=phi,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*72)
    print("  Phase 1 simulation COMPLETE.")
    print(f"  All plots saved to: {PLOTS_OUTPUT_DIRECTORY}")
    print("="*72)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
