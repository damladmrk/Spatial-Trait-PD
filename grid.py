"""
grid.py — Grid initialization, neighborhood, and payoff computation.

Data structures:
    strategy_grid : (N, N) int array   — 0 = C (cooperate), 1 = D (defect)
    alpha_grid    : (N, N) float array — learning rate per agent
    beta_grid     : (N, N) float array — collective openness per agent
    gamma_grid    : (N, N) float array — self-interest per agent
    (for every agent: alpha + beta + gamma = 1)
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Grid initialization
# ---------------------------------------------------------------------------

def init_strategy_grid(N: int, coop_ratio: float = 0.5, seed: int = None) -> np.ndarray:
    """
    Create an N×N strategy grid.

    Parameters
    ----------
    N          : Grid side length
    coop_ratio : Fraction of agents starting as C (0.0 – 1.0)
    seed       : Random seed for reproducibility

    Returns
    -------
    strategy_grid : (N, N) int array, 0 = C, 1 = D
    """
    rng = np.random.default_rng(seed)
    strategy_grid = (rng.random((N, N)) > coop_ratio).astype(np.int8)
    return strategy_grid


def init_trait_grids(N: int, seed: int = None, trait_bias: tuple = (1, 1, 1)):
    """
    Create alpha, beta, gamma trait arrays.
    Uses Dirichlet distribution to guarantee alpha + beta + gamma = 1 per agent.

    Parameters
    ----------
    N    : Grid side length
    seed : Random seed

    Returns
    -------
    alpha_grid, beta_grid, gamma_grid : each (N, N) float array
    """
    rng = np.random.default_rng(seed)

    # Dirichlet parameters [alpha_conc, beta_conc, gamma_conc]
    # Default [1,1,1] = uniform (~0.33 each).
    traits = rng.dirichlet(alpha=list(trait_bias), size=N * N)
    traits = traits.reshape(N, N, 3)

    alpha_grid = traits[:, :, 0]  # learning rate
    beta_grid  = traits[:, :, 1]  # collective openness
    gamma_grid = traits[:, :, 2]  # self-interest

    return alpha_grid, beta_grid, gamma_grid


# ---------------------------------------------------------------------------
# 2. Neighborhood (Moore)
# ---------------------------------------------------------------------------

# Moore neighborhood: 8 directions (di, dj) — excluding the agent itself
MOORE_OFFSETS = [(-1,-1),(-1,0),(-1,1),
                 ( 0,-1),        ( 0,1),
                 ( 1,-1),( 1,0),( 1,1)]


def get_neighbors(i: int, j: int, N: int) -> list[tuple[int,int]]:
    """
    Return Moore neighbors of cell (i, j).
    Periodic boundary: edge cells wrap around to the opposite side.
    """
    return [((i + di) % N, (j + dj) % N) for di, dj in MOORE_OFFSETS]


# ---------------------------------------------------------------------------
# 3. Payoff matrix
# ---------------------------------------------------------------------------

def payoff(s_i: int, s_j: int, b: float) -> float:
    """
    Return the payoff earned by agent I given the strategy pair.

    Prisoner's Dilemma (weak):
        E(C, C) = 1
        E(C, D) = 0
        E(D, C) = b   (b > 1, defection advantage)
        E(D, D) = 0

    Parameters
    ----------
    s_i : Agent I's strategy (0=C, 1=D)
    s_j : Agent J's strategy (0=C, 1=D)
    b   : Defection advantage parameter

    Returns
    -------
    float : Payoff earned by agent I
    """
    if s_i == 0 and s_j == 0:  # C vs C
        return 1.0
    if s_i == 1 and s_j == 0:  # D vs C
        return b
    return 0.0                  # C vs D or D vs D


# ---------------------------------------------------------------------------
# 4. Vectorized score computation for the full grid
# ---------------------------------------------------------------------------

def compute_scores(strategy_grid: np.ndarray, b: float) -> np.ndarray:
    """
    Compute total payoff score for every agent simultaneously.

    Use np.roll to shift the grid in each of the 8 neighbor directions.

    Parameters
    ----------
    strategy_grid : (N, N) int array
    b             : Defection advantage parameter

    Returns
    -------
    score_grid : (N, N) float array
    """
    score_grid = np.zeros_like(strategy_grid, dtype=float)

    for di, dj in MOORE_OFFSETS:
        # Shift the grid so that neighbor[i,j] = strategy of (i+di, j+dj)
        neighbor = np.roll(np.roll(strategy_grid, -di, axis=0), -dj, axis=1)

        # Apply payoff rules across the entire grid:
        #   D vs C  →  b
        #   C vs C  →  1
        #   anything vs D  →  0
        score_grid += np.where(
            (strategy_grid == 1) & (neighbor == 0),  # D vs C
            b,
            np.where(
                (strategy_grid == 0) & (neighbor == 0),  # C vs C
                1.0,
                0.0
            )
        )

    return score_grid

# ---------------------------------------------------------------------------
# 5. Zoned trait grid initialization
# ---------------------------------------------------------------------------
 
# Zone definitions.
# Layout:
#   +----------+----------+
#   |  TL      |  TR      |
#   |  High α  |  High β  |
#   |  learner |  social  |
#   +----------+----------+
#   |  BL      |  BR      |
#   |  High γ  |  Balanced|
#   |  selfish |          |
#   +----------+----------+
#
# Each zone gets its own Dirichlet bias for (alpha, beta, gamma).
 
ZONE_DEFS = {
    "TL": {"label": "High α (learners)",  "bias": (5, 1, 1),    "color": "#3A86FF"},
    "TR": {"label": "High β (social)",     "bias": (1, 5, 1),    "color": "#2ecc71"},
    "BL": {"label": "High γ (selfish)",    "bias": (1, 1, 5),    "color": "#e74c3c"},
    "BR": {"label": "Balanced",            "bias": (1, 1, 1),    "color": "#f39c12"},
}
 
 
def get_zone_slices(N: int) -> dict:
    """
    Return the numpy slice pairs that define each quadrant.
 
    For an N=40 grid (half=20):
        TL → rows  0:20, cols  0:20
        TR → rows  0:20, cols 20:40
        BL → rows 20:40, cols  0:20
        BR → rows 20:40, cols 20:40
 
    Parameters
    ----------
    N : Grid side length
 
    Returns
    -------
    dict mapping zone key → (row_slice, col_slice)
    """
    half = N // 2
    return {
        "TL": (slice(0,    half), slice(0,    half)),
        "TR": (slice(0,    half), slice(half, N   )),
        "BL": (slice(half, N   ), slice(0,    half)),
        "BR": (slice(half, N   ), slice(half, N   )),
    }
 
 
def init_zoned_trait_grids(N: int, seed: int = None,
                            zone_defs: dict = None) -> tuple:
    """
    Create alpha, beta, gamma grids where each quadrant has a different
    Dirichlet bias — giving four zones distinct personality profiles.
 
    How it works:
        1. Grid is split into 4 equal quadrants using get_zone_slices().
        2. For each quadrant, Dirichlet samples are drawn with that zone's bias.
        3. Results are written into the full (N,N) arrays at the right slice.
        4. alpha+beta+gamma=1 is guaranteed per agent by Dirichlet.
 
    Parameters
    ----------
    N         : Grid side length
    seed      : Random seed
    zone_defs : Optional custom zone definitions (defaults to ZONE_DEFS)
 
    Returns
    -------
    alpha_grid, beta_grid, gamma_grid : each (N, N) float array
    """
    if zone_defs is None:
        zone_defs = ZONE_DEFS
 
    rng    = np.random.default_rng(seed)
    slices = get_zone_slices(N)
 
    alpha_grid = np.zeros((N, N), dtype=float)
    beta_grid  = np.zeros((N, N), dtype=float)
    gamma_grid = np.zeros((N, N), dtype=float)
 
    for zone_key, (row_sl, col_sl) in slices.items():
        bias    = zone_defs[zone_key]["bias"]
        n_rows  = row_sl.stop - row_sl.start
        n_cols  = col_sl.stop - col_sl.start
        n_cells = n_rows * n_cols
 
        traits = rng.dirichlet(alpha=list(bias), size=n_cells)
        traits = traits.reshape(n_rows, n_cols, 3)
 
        alpha_grid[row_sl, col_sl] = traits[:, :, 0]
        beta_grid[row_sl,  col_sl] = traits[:, :, 1]
        gamma_grid[row_sl, col_sl] = traits[:, :, 2]
 
    return alpha_grid, beta_grid, gamma_grid
