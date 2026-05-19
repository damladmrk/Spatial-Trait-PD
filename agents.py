"""
agents.py — Trait-based decision rule for heterogeneous agents.

Each agent has three traits that sum to 1:
    alpha (α) : learning rate     — weight on personal memory L
    beta  (β) : collective openness — weight on neighbor observation C
    gamma (γ) : self-interest     — weight on own payoff P

Decision rule for agent (i,j) choosing between C and D:
    Score(s) = γ * P(s) + β * C(s) + α * L(s)

    P(s) : payoff agent earned last round playing strategy s
    C(s) : average score of neighbors who played strategy s
    L(s) : agent's historical average payoff when playing strategy s

The agent picks whichever strategy (C or D) has the higher Score.
Tie → keep current strategy.
"""

import numpy as np
from grid import MOORE_OFFSETS


# ---------------------------------------------------------------------------
# Memory initialization
# ---------------------------------------------------------------------------

def init_memory(N: int) -> tuple[np.ndarray, np.ndarray,
                                  np.ndarray, np.ndarray]:
    """
    Initialize the personal memory arrays for all agents.

    Each agent tracks, for each strategy (C and D):
        - cumulative payoff received while playing that strategy
        - how many times they have played that strategy

    Historical average: L(s) = cumulative_payoff(s) / max(1, count(s))

    Parameters
    ----------
    N : Grid side length

    Returns
    -------
    payoff_sum_C : (N, N) float — cumulative payoff earned while playing C
    payoff_sum_D : (N, N) float — cumulative payoff earned while playing D
    count_C      : (N, N) int  — how many rounds played as C
    count_D      : (N, N) int  — how many rounds played as D
    """
    payoff_sum_C = np.zeros((N, N), dtype=float)
    payoff_sum_D = np.zeros((N, N), dtype=float)
    count_C      = np.zeros((N, N), dtype=int)
    count_D      = np.zeros((N, N), dtype=int)
    return payoff_sum_C, payoff_sum_D, count_C, count_D


# ---------------------------------------------------------------------------
# Memory update
# ---------------------------------------------------------------------------

def update_memory(strategy_grid: np.ndarray,
                  score_grid:    np.ndarray,
                  payoff_sum_C:  np.ndarray,
                  payoff_sum_D:  np.ndarray,
                  count_C:       np.ndarray,
                  count_D:       np.ndarray) -> None:
    """
    After each generation, record what each agent earned and which
    strategy they played. Updates arrays in place.

    Parameters
    ----------
    strategy_grid : (N, N) int   — strategies used this round
    score_grid    : (N, N) float — payoffs earned this round
    payoff_sum_C/D, count_C/D   — memory arrays to update
    """
    played_C = (strategy_grid == 0)
    played_D = (strategy_grid == 1)

    # Add this round's payoff to the running total for the strategy played
    payoff_sum_C[played_C] += score_grid[played_C]
    payoff_sum_D[played_D] += score_grid[played_D]

    # Increment the play count for the strategy used
    count_C[played_C] += 1
    count_D[played_D] += 1


# ---------------------------------------------------------------------------
# The three score components: P, C, L
# ---------------------------------------------------------------------------

def compute_P_counterfactual(strategy_grid: np.ndarray,
                              b: float) -> tuple[np.ndarray, np.ndarray]:
    """
    P(s) — counterfactual payoff: what would this agent earn this round
    if it played strategy s, given the current neighbor configuration

    This is computed for both strategies regardless of what the agent
    actually played. - it asks "how much would I have earned as D?"

    Counterfactual payoff rules (same Prisoner's Dilemma matrix):
        P_C[i,j] = number of C neighbors  * 1.0
                   (C vs C = 1, C vs D = 0)
        P_D[i,j] = number of C neighbors  * b
                   (D vs C = b, D vs D = 0)

    Both are computed from neighbor strategies.

    Parameters
    ----------
    strategy_grid : (N, N) int array — current strategies
    b             : defection advantage

    Returns
    -------
    P_C, P_D : (N, N) float arrays — counterfactual payoffs
    """
    # Count C neighbors for each cell 
    c_neighbor_count = np.zeros_like(strategy_grid, dtype=float)
    for di, dj in MOORE_OFFSETS:
        neighbor = np.roll(np.roll(strategy_grid, -di, axis=0), -dj, axis=1)
        c_neighbor_count += (neighbor == 0).astype(float)

    # Counterfactual payoffs — same formula for every agent regardless of
    # what they actually played this round
    P_C = c_neighbor_count * 1.0   # C earns 1 per C neighbor
    P_D = c_neighbor_count * b     # D earns b per C neighbor

    return P_C, P_D


def compute_C(strategy_grid: np.ndarray,
              score_grid:    np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    C(s) — average score of neighbors who played strategy s.

    For each agent (i,j):
        C_C[i,j] = mean score of neighbors playing C  (0 if none)
        C_D[i,j] = mean score of neighbors playing D  (0 if none)

    Parameters
    ----------
    strategy_grid : (N, N) int
    score_grid    : (N, N) float

    Returns
    -------
    C_C, C_D : (N, N) float arrays
    """
    N = strategy_grid.shape[0]

    sum_C   = np.zeros((N, N), dtype=float)  # total score from C neighbors
    sum_D   = np.zeros((N, N), dtype=float)  # total score from D neighbors
    count_C = np.zeros((N, N), dtype=int)    # number of C neighbors
    count_D = np.zeros((N, N), dtype=int)    # number of D neighbors

    for di, dj in MOORE_OFFSETS:
        # Shift to get neighbor values at each cell with np.roll without loops
        nb_strategy = np.roll(np.roll(strategy_grid, -di, axis=0), -dj, axis=1)
        nb_score    = np.roll(np.roll(score_grid,    -di, axis=0), -dj, axis=1)

        is_C = (nb_strategy == 0)
        is_D = (nb_strategy == 1)

        sum_C   += np.where(is_C, nb_score, 0.0)
        sum_D   += np.where(is_D, nb_score, 0.0)
        count_C += is_C.astype(int)
        count_D += is_D.astype(int)

    # Average: divide by count, avoid division by zero
    C_C = np.where(count_C > 0, sum_C / np.maximum(count_C, 1), 0.0)
    C_D = np.where(count_D > 0, sum_D / np.maximum(count_D, 1), 0.0)

    return C_C, C_D


def compute_L(payoff_sum_C: np.ndarray,
              payoff_sum_D: np.ndarray,
              count_C:      np.ndarray,
              count_D:      np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    L(s) — historical average payoff for each strategy.

    L_C[i,j] = total payoff earned as C / times played as C
    L_D[i,j] = total payoff earned as D / times played as D

    Agents who have never played a strategy get L = 0 for it.

    Returns
    -------
    L_C, L_D : (N, N) float arrays
    """
    L_C = np.where(count_C > 0, payoff_sum_C / np.maximum(count_C, 1), 0.0)
    L_D = np.where(count_D > 0, payoff_sum_D / np.maximum(count_D, 1), 0.0)

    return L_C, L_D


# ---------------------------------------------------------------------------
# Decision rule
# ---------------------------------------------------------------------------

def decide(strategy_grid, score_grid, alpha_grid, beta_grid, gamma_grid,
           payoff_sum_C, payoff_sum_D, count_C, count_D, b=1.5):
    """
    Difference-based decision rule:

        switch_score = γ*(P_D - P_C) + β*(C_D - C_C) + α*(L_C - L_D)

        switch_score > 0  →  switch to D  (or stay D)
        switch_score < 0  →  switch to C  (or stay C)
        switch_score = 0  →  keep current strategy

    Each term pulls in a direction:
        γ*(P_D - P_C) : self-interest — always positive (D earns more when b>1)
                         higher γ → stronger pull toward D
        β*(C_D - C_C) : social pressure — positive when D neighbors score higher
                         higher β → follows the successful crowd
        α*(L_C - L_D) : memory — positive when C has been better historically
                         higher α → trusts own past experience, can resist D pressure

    This formulation lets traits genuinely compete:
        - γ and β push toward D (usually)
        - α can push back toward C (if C has worked well historically)
    """
    P_C, P_D = compute_P_counterfactual(strategy_grid, b)
    C_C, C_D = compute_C(strategy_grid, score_grid)
    L_C, L_D = compute_L(payoff_sum_C, payoff_sum_D, count_C, count_D)

    switch_score = (gamma_grid * np.tanh(P_D - P_C) +
                    beta_grid  * (C_D - C_C) +
                    alpha_grid * (L_C - L_D))

    new_strategy = np.where(
        switch_score > 0, 1,           # switch_score positive → D
        np.where(
            switch_score < 0, 0,       # switch_score negative → C
            strategy_grid              # tie → keep current
        )
    )
    return new_strategy.astype(np.int8)