"""
simulation.py — Main simulation loop for the Trait-Augmented Spatial PD.

Architecture:
    There is a decision mechanism: decide() from agents.py.
    The three update modes only control when and in what order
    that decision is applied.

    SYNC  : scores frozen → decide() called once for full grid → all applied at once
    ASYNC : scores recomputed row by row in random order → decide() applied row by row
    FIXED : same as async but row order is always top-to-bottom (deterministic)
"""

import numpy as np
from dataclasses import dataclass, field

from grid   import init_strategy_grid, init_trait_grids, compute_scores
from agents import init_memory, update_memory, decide


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """
    All parameters for one simulation run.

    Fields
    ------
    N           : Grid side length (NxN agents)
    b           : Defection advantage  (b > 1)
    generations : How many generations to run
    update_mode : 'sync' | 'async' | 'fixed'
    coop_ratio  : Starting fraction of C agents (default 0.5)
    seed        : Random seed — set this for reproducible runs
    save_grids  : Save full grid snapshots for animation?
    save_every  : How often to save a snapshot (every N generations)
    """
    N           : int   = 50
    b           : float = 1.5
    generations : int   = 50
    update_mode : str   = 'sync'
    coop_ratio  : float = 0.5
    seed        : int   = None
    save_grids  : bool  = False
    save_every  : int   = 5
    trait_bias  : tuple = (1, 1, 1)
    # trait_bias controls Dirichlet concentration for (alpha, beta, gamma).


# ---------------------------------------------------------------------------
# Results 
# ---------------------------------------------------------------------------

@dataclass
class SimResults:
    """
    Everything recorded during a run.

    Fields
    ------
    coop_history   : cooperation rate at every generation (length = generations+1)
    grid_snapshots : list of (generation, grid) tuples — only when save_grids=True
    config         : the SimConfig used for this run
    """
    coop_history   : list = field(default_factory=list)
    grid_snapshots : list = field(default_factory=list)
    config         : SimConfig = None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(config: SimConfig) -> SimResults:
    """
    Run the simulation and return results.
    One generation:

        SYNC
        ----
        1. Compute scores for everyone.
        2. Update memory for everyone.
        3. Call decide() once → new strategies for all agents.
        4. Apply all new strategies simultaneously.

        ASYNC / FIXED
        -------------
        1. Determine row processing order (random for async, top→bottom for fixed).
        2. For each row in that order:
               a. Recompute scores from the current partially updated grid.
               b. Update memory.
               c. Call decide() → new strategies.
               d. Apply only this row's new strategies.
           → Later rows see the updated strategies of earlier rows.
    """
    if config.update_mode not in ('sync', 'async', 'fixed'):
        raise ValueError(
            f"Unknown update_mode '{config.update_mode}'. Choose: sync | async | fixed"
        )

    rng = np.random.default_rng(config.seed)

    # Initialize all state
    strategy_grid              = init_strategy_grid(config.N, config.coop_ratio, seed=config.seed)
    alpha_grid, beta_grid, gamma_grid = init_trait_grids(config.N, seed=config.seed, trait_bias=config.trait_bias)
    payoff_sum_C, payoff_sum_D, count_C, count_D = init_memory(config.N)

    results = SimResults(config=config)

    # Record generation 0
    results.coop_history.append(_coop_rate(strategy_grid))
    if config.save_grids:
        results.grid_snapshots.append((0, strategy_grid.copy()))

    # Run generations
    for gen in range(1, config.generations + 1):

        if config.update_mode == 'sync':
            strategy_grid = _step_sync(
                strategy_grid, alpha_grid, beta_grid, gamma_grid,
                payoff_sum_C, payoff_sum_D, count_C, count_D,
                config.b
            )

        else:  # async or fixed
            strategy_grid = _step_rowwise(
                strategy_grid, alpha_grid, beta_grid, gamma_grid,
                payoff_sum_C, payoff_sum_D, count_C, count_D,
                config.b, config.N, config.update_mode, rng
            )

        results.coop_history.append(_coop_rate(strategy_grid))

        if config.save_grids and (gen % config.save_every == 0):
            results.grid_snapshots.append((gen, strategy_grid.copy()))

    return results


# ---------------------------------------------------------------------------
# Step functions (one generation each)
# ---------------------------------------------------------------------------

def _step_sync(strategy_grid, alpha_grid, beta_grid, gamma_grid,
               payoff_sum_C, payoff_sum_D, count_C, count_D, b):
    """
    Synchronous step: everyone reads the same frozen snapshot,
    then all decisions are applied at once.
    """
    score_grid = compute_scores(strategy_grid, b)
    update_memory(strategy_grid, score_grid,
                  payoff_sum_C, payoff_sum_D, count_C, count_D)
    new_grid = decide(
        strategy_grid, score_grid,
        alpha_grid, beta_grid, gamma_grid,
        payoff_sum_C, payoff_sum_D, count_C, count_D, b
    )
    return new_grid


def _step_rowwise(strategy_grid, alpha_grid, beta_grid, gamma_grid,
                  payoff_sum_C, payoff_sum_D, count_C, count_D,
                  b, N, mode, rng):
    """
    Row-by-row step: each row sees the already-updated rows before it.

    Row order:
        async → randomly each generation
        fixed → 0, 1, 2, ..., N-1 (deterministic)
    """
    row_order = np.arange(N)
    if mode == 'async':
        rng.shuffle(row_order)
    # fixed: row_order 0..N-1

    for row in row_order:
        # Recompute scores from current grid — sees updated rows so far
        score_grid = compute_scores(strategy_grid, b)
        update_memory(strategy_grid, score_grid,
                      payoff_sum_C, payoff_sum_D, count_C, count_D)
        new_grid = decide(
            strategy_grid, score_grid,
            alpha_grid, beta_grid, gamma_grid,
            payoff_sum_C, payoff_sum_D, count_C, count_D, b
        )
        # Apply only this row
        strategy_grid[row, :] = new_grid[row, :]

    return strategy_grid


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _coop_rate(grid: np.ndarray) -> float:
    return float((grid == 0).mean())