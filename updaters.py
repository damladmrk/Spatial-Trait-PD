"""
updaters.py — Strategy update rules for spatial evolutionary games.
 
Three update modes:
    synchronous  : All agents read scores from the current grid,
                   then all update simultaneously.
    asynchronous : Agents update one at a time in a random order.
                   Each agent sees the already-updated neighbors.
    fixed_order  : Agents update one at a time in row-major order
                   (top-left to bottom-right), deterministic.
 
Update rule (same for all modes):
    Each agent looks at itself and its 8 Moore neighbors.
    It copies the strategy of whoever has the highest score.
    Ties are broken by keeping the current strategy.
"""
 
import numpy as np
from grid import compute_scores, MOORE_OFFSETS
 
 
# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------
 
def _best_neighbor_strategy(i: int, j: int,
                             strategy_grid: np.ndarray,
                             score_grid: np.ndarray) -> int:
    """
    Return the strategy of the highest-scoring agent among
    agent (i,j) and its 8 Moore neighbors.
    Ties: keep the agent's own strategy (no switching).
 
    Parameters
    ----------
    i, j          : Agent position
    strategy_grid : Current strategy grid (may be partially updated)
    score_grid    : Score grid used for this decision
 
    Returns
    -------
    int : Winning strategy (0=C or 1=D)
    """
    N = strategy_grid.shape[0]
 
    best_score    = score_grid[i, j]
    best_strategy = strategy_grid[i, j]  # default: keep strategy
 
    for di, dj in MOORE_OFFSETS:
        ni, nj = (i + di) % N, (j + dj) % N
        if score_grid[ni, nj] > best_score:
            best_score    = score_grid[ni, nj]
            best_strategy = strategy_grid[ni, nj]
 
    return best_strategy
 
 
# ---------------------------------------------------------------------------
# 1. Synchronous update
# ---------------------------------------------------------------------------
 
def update_synchronous(strategy_grid: np.ndarray, b: float) -> np.ndarray:
    """
    Synchronous update: all agents read from the same score snapshot,
    then all switch simultaneously.
 
    Steps:
        1. Compute scores from current grid.
        2. For every agent: find the best strategy in its neighborhood.
        3. Apply all changes at once → return new grid.
 
    Parameters
    ----------
    strategy_grid : (N, N) int array — current strategies
    b             : Defection advantage parameter
 
    Returns
    -------
    new_grid : (N, N) int array — strategies after one full generation
    """
    N = strategy_grid.shape[0]
 
    score_grid = compute_scores(strategy_grid, b)
 
    new_grid = np.empty_like(strategy_grid)
    for i in range(N):
        for j in range(N):
            new_grid[i, j] = _best_neighbor_strategy(i, j, strategy_grid, score_grid)
 
    return new_grid
 
 
# ---------------------------------------------------------------------------
# 2. Asynchronous update
# ---------------------------------------------------------------------------
 
def update_asynchronous(strategy_grid: np.ndarray, b: float,
                         rng: np.random.Generator = None) -> np.ndarray:
    """
    Asynchronous update: agents update one at a time in a random order.
    After each single update the grid changes, so the next agent already
    sees the updated neighbors.
 
    Steps:
        1. Shuffle positions randomly.
        2. For each position in that order:
               a. Recompute scores from the current grid.
               b. Update this agent's strategy in place.
 
    Parameters
    ----------
    strategy_grid : (N, N) int array 
    b             : Defection advantage parameter
    rng           : numpy Generator for reproducibility (created if None)
 
    Returns
    -------
    strategy_grid : same array, updated in place (also returned for clarity)
    """
    N = strategy_grid.shape[0]
    if rng is None:
        rng = np.random.default_rng()
 
    positions = np.array([(i, j) for i in range(N) for j in range(N)])
    rng.shuffle(positions)
 
    for i, j in positions:
        # Recompute scores from the current grid
        score_grid = compute_scores(strategy_grid, b)
        strategy_grid[i, j] = _best_neighbor_strategy(i, j, strategy_grid, score_grid)
 
    return strategy_grid
 
 
# ---------------------------------------------------------------------------
# 3. Fixed-order update
# ---------------------------------------------------------------------------
 
def update_fixed_order(strategy_grid: np.ndarray, b: float) -> np.ndarray:
    """
    Fixed-order update: agents update one at a time in row-major order.
    Deterministic — same order every generation.
 
    Parameters
    ----------
    strategy_grid : (N, N) int array
    b             : Defection advantage parameter
 
    Returns
    -------
    strategy_grid : same array, updated in place
    """
    N = strategy_grid.shape[0]
 
    for i in range(N):
        for j in range(N):
            score_grid = compute_scores(strategy_grid, b)
            strategy_grid[i, j] = _best_neighbor_strategy(i, j, strategy_grid, score_grid)
 
    return strategy_grid
 