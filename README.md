# Trait-Augmented Spatial Prisoner's Dilemma

A spatial evolutionary game simulation that extends classical prisoner's dilemma models with heterogeneous agent traits and multiple update schemes.

---

## What This Project Does

Agents are placed on an N×N grid and play the prisoner's dilemma with their neighbors. Unlike classical models where all agents follow the same rule, each agent here has three traits that shape how it makes decisions:

| Trait | Symbol | Meaning |
|-------|--------|---------|
| Learning rate | α | Weight on personal memory — trusts own past experience |
| Collective openness | β | Weight on neighbor observation — follows socially successful strategies |
| Self-interest | γ | Weight on immediate payoff — acts on current payoff differences |

The decision rule at each step:

```
switch_score = γ·tanh(P_D - P_C) + β·(C_D - C_C) + α·(L_C - L_D)
```

If `switch_score > 0` → defect. If `< 0` → cooperate. Ties keep current strategy.

Three update modes are compared:
- **Sync** — all agents update simultaneously
- **Async** — agents update one row at a time in random order
- **Fixed** — same as async but always top-to-bottom

---

## Project Structure

```
spatial_epd/
│
├── grid.py            # Grid initialization, payoff, score computation,
│                      # zoned trait grids
├── agents.py          # Trait system, memory, decision rule
├── updaters.py        # Sync / async / fixed update schemes (standalone)
├── simulation.py      # Main simulation loop (SimConfig + run())
├── analysis.py        # Systematic analysis — uniform sweep + zoned grids
├── viz.py             # Quick visualization utilities
│
├── test_grid.py       # Tests for grid.py
├── test_agents.py     # Tests for agents.py
├── test_updaters.py   # Tests for updaters.py
├── test_simulation.py # Tests for simulation.py
│
└── outputs/           # Generated figures and report (created on run)
```

---

## Requirements

```
python >= 3.10
numpy
matplotlib
```

Install dependencies:

```bash
pip install numpy matplotlib
```

---

## How to Run

### Run the full analysis

This runs all simulations and generates all figures + a text report:

```bash
python analysis.py
```

---

### Run a single simulation

```python
from simulation import SimConfig, run

cfg = SimConfig(
    N=40,               # grid size (40x40)
    b=1.5,              # defection advantage
    generations=50,     # number of generations
    update_mode='sync', # 'sync' | 'async' | 'fixed'
    seed=42,            # random seed
    trait_bias=(1,1,1), # dirichlet bias for (alpha, beta, gamma)
                        # (5,1,1) = high alpha, (1,5,1) = high beta, etc.
    save_grids=True,    # save grid snapshots for visualization
    save_every=10       # snapshot every 10 generations
)

res = run(cfg)

print(res.coop_history)        # cooperation rate at each generation
print(res.grid_snapshots)      # list of (generation, grid) tuples
```

---

### Quick visualization

```python
from simulation import SimConfig, run
from viz import plot_coop_history, plot_grid

cfg = SimConfig(N=40, b=1.5, generations=50, update_mode='sync', seed=42)
res = run(cfg)

# Cooperation over time
plot_coop_history({'sync b=1.5': res})

# Final grid state
gen, grid = res.grid_snapshots[-1]
plot_grid(grid)
```

---

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N` | 40 | Grid side length |
| `b` | 1.5 | Defection advantage (b > 1) |
| `generations` | 50 | Number of generations |
| `update_mode` | `'sync'` | Update scheme |
| `trait_bias` | `(1,1,1)` | Dirichlet concentration for (α, β, γ) |
| `seed` | 42 | Random seed |

**Trait bias examples:**

| Bias | Effect |
|------|--------|
| `(1, 1, 1)` | Uniform — all traits equal on average |
| `(5, 1, 1)` | High α — memory-driven learners |
| `(1, 5, 1)` | High β — social followers |
| `(1, 1, 5)` | High γ — selfish agents |
| `(3, 3, 1)` | Low γ — reduced self-interest |
| `(3, 3, 0.3)` | High α+β, very low γ |

---

## Main Findings

- **High α populations** sustain cooperation above 0.95 even at b=2.0 — memory-driven agents learn that defection yields diminishing returns over time
- **High β populations** collapse as rapidly as selfish ones — social imitation amplifies defection because defectors consistently score higher locally
- **Sync vs async difference** is smaller than in homogeneous models — trait heterogeneity partially absorbs the destabilizing effect of sequential updating
- **Zoned grids** show that internal trait composition dominates over cross-boundary influence — learner zones resist defection spillover from adjacent selfish zones

---

## References

- Newth, D. and Cornforth, D. (2007). Asynchronous spatial evolutionary games: Spatial patterns, diversity and chaos. *IEEE Congress on Evolutionary Computation*.
- Anderson, E. G. and Lewis, K. (2014). A dynamic model of individual and collective learning amid disruption. *Organization Science*.
- Nowak, M. A. and May, R. M. (1992). Evolutionary games and spatial chaos. *Nature*, 359, 826–829.
- Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books.
