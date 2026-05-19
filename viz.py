"""
viz.py — Visualization for the Trait-Augmented Spatial PD.

Four main plots:

    1. plot_coop_history()  — cooperation rate over time (one or more runs)
    2. plot_b_sweep()       — cooperation rate vs b, sync vs async vs fixed
    3. plot_grid()          — single grid snapshot (C=blue, D=red)
    4. plot_trait_map()     — heatmap of alpha / beta / gamma across the grid
    5. animate_grid()       — saves an animated GIF of grid snapshots

Usage example:
    from simulation import SimConfig, run
    from viz import plot_coop_history, plot_b_sweep, plot_grid, plot_trait_map

    cfg = SimConfig(N=50, b=1.5, generations=50, update_mode='sync',
                    seed=42, save_grids=True, save_every=5)
    res = run(cfg)

    plot_coop_history({'sync b=1.5': res})
    plot_grid(res.grid_snapshots[-1][1])
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap

from simulation import SimConfig, run
from grid import init_trait_grids


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

# C = blue, D = red
STRATEGY_CMAP = ListedColormap(['#3A86FF', '#FF4757'])

MODE_COLORS = {
    'sync' : '#2ecc71',   # green
    'async': '#e74c3c',   # red
    'fixed': '#9b59b6',   # purple
}


# ---------------------------------------------------------------------------
# 1. Cooperation rate over time
# ---------------------------------------------------------------------------

def plot_coop_history(runs: dict, title: str = "Cooperation Rate Over Time",
                      save_path: str = None) -> None:
    """
    Plot cooperation rate over generations for one or more runs.

    Parameters
    ----------
    runs      : dict of {label: SimResults}  — one line per run
    title     : Plot title
    save_path : If given, save figure to this path instead of showing

    Example
    -------
    plot_coop_history({
        'sync  b=1.5': res_sync,
        'async b=1.5': res_async,
    })
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    for label, res in runs.items():
        mode = res.config.update_mode
        color = MODE_COLORS.get(mode, '#333333')
        ax.plot(res.coop_history, label=label, color=color, linewidth=2)

    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel("Cooperation Rate", fontsize=12)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 2. b sweep — cooperation rate vs b
# ---------------------------------------------------------------------------

def plot_b_sweep(b_values: np.ndarray = None,
                 modes: list = None,
                 N: int = 30,
                 generations: int = 50,
                 seed: int = 42,
                 save_path: str = None) -> None:
    """
    Run simulations across a range of b values and plot final cooperation rates.
    This reproduces the key figure from Paper 1, now with trait-augmented agents.

    Parameters
    ----------
    b_values    : Array of b values to sweep (default: 1.0 to 2.0, 20 steps)
    modes       : List of update modes to compare (default: all three)
    N           : Grid size
    generations : Generations per run
    seed        : Random seed
    save_path   : Save path (optional)
    """
    if b_values is None:
        b_values = np.linspace(1.0, 2.0, 20)
    if modes is None:
        modes = ['sync', 'async', 'fixed']

    fig, ax = plt.subplots(figsize=(9, 5))

    for mode in modes:
        final_coops = []
        for b in b_values:
            cfg = SimConfig(N=N, b=b, generations=generations,
                            update_mode=mode, seed=seed)
            res = run(cfg)
            final_coops.append(res.coop_history[-1])

        ax.plot(b_values, final_coops,
                label=mode, color=MODE_COLORS[mode],
                linewidth=2, marker='o', markersize=4)

    ax.set_xlabel("Defection advantage b", fontsize=12)
    ax.set_ylabel("Final cooperation rate", fontsize=12)
    ax.set_title("Cooperation vs b  (trait-augmented agents)", fontsize=14)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 3. Single grid snapshot
# ---------------------------------------------------------------------------

def plot_grid(strategy_grid: np.ndarray,
              title: str = "Strategy Grid  (blue=C, red=D)",
              save_path: str = None) -> None:
    """
    Display a single grid snapshot.
    Blue cells = Cooperators (C), Red cells = Defectors (D).

    Parameters
    ----------
    strategy_grid : (N, N) int array
    title         : Plot title
    save_path     : Save path (optional)
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(strategy_grid, cmap=STRATEGY_CMAP, vmin=0, vmax=1,
              interpolation='nearest')
    ax.set_title(title, fontsize=13)
    ax.axis('off')

    # Add legend patches
    from matplotlib.patches import Patch
    legend = [Patch(facecolor='#3A86FF', label='C (cooperate)'),
              Patch(facecolor='#FF4757', label='D (defect)')]
    ax.legend(handles=legend, loc='lower right', fontsize=9)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 4. Trait heatmaps
# ---------------------------------------------------------------------------

def plot_trait_map(alpha_grid: np.ndarray,
                   beta_grid:  np.ndarray,
                   gamma_grid: np.ndarray,
                   save_path: str = None) -> None:
    """
    Show heatmaps of all three traits side by side.
    Useful for understanding the spatial distribution of agent personalities.

    Parameters
    ----------
    alpha_grid, beta_grid, gamma_grid : (N, N) float arrays
    save_path : Save path (optional)
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    data = [
        (alpha_grid, 'α  (learning rate)',      'Blues'),
        (beta_grid,  'β  (collective openness)', 'Greens'),
        (gamma_grid, 'γ  (self-interest)',       'Reds'),
    ]

    for ax, (arr, label, cmap) in zip(axes, data):
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(label, fontsize=12)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Agent Trait Distribution", fontsize=14, y=1.02)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------------------
# 5. Animated GIF of grid evolution
# ---------------------------------------------------------------------------

def animate_grid(grid_snapshots: list,
                 interval_ms: int = 200,
                 save_path: str = "evolution.gif") -> None:
    """
    Save an animated GIF showing the grid evolving over time.
    Requires save_grids=True in SimConfig when running the simulation.

    Parameters
    ----------
    grid_snapshots : list of (generation, strategy_grid) tuples
    interval_ms    : Milliseconds between frames
    save_path      : Output file path (should end in .gif)
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axis('off')

    gen0, grid0 = grid_snapshots[0]
    im = ax.imshow(grid0, cmap=STRATEGY_CMAP, vmin=0, vmax=1,
                   interpolation='nearest', animated=True)
    title = ax.set_title(f"Generation {gen0}", fontsize=13)

    def update_frame(frame_idx):
        gen, grid = grid_snapshots[frame_idx]
        im.set_data(grid)
        title.set_text(f"Generation {gen}")
        return [im, title]

    anim = animation.FuncAnimation(
        fig, update_frame,
        frames=len(grid_snapshots),
        interval=interval_ms,
        blit=True
    )

    anim.save(save_path, writer='pillow', dpi=80)
    plt.close(fig)
    print(f"Animation saved to: {save_path}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _save_or_show(fig, save_path):
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Quick demo — generates all four plots and saves them
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating demo plots...\n")

    N, seed = 40, 42

    # Run sync and async for comparison
    runs = {}
    for mode in ['sync', 'async', 'fixed']:
        cfg = SimConfig(N=N, b=1.5, generations=50, update_mode=mode,
                        seed=seed, save_grids=True, save_every=5)
        runs[mode] = run(cfg)
        print(f"  {mode} done — final coop: {runs[mode].coop_history[-1]:.3f}")

    # 1. Cooperation history
    plot_coop_history(
        {m: runs[m] for m in runs},
        title="Cooperation Rate — sync vs async vs fixed  (b=1.5)",
        save_path="plot_coop_history.png"
    )

    # 2. b sweep (smaller grid for speed)
    plot_b_sweep(
        b_values=np.linspace(1.0, 2.0, 15),
        N=25, generations=40, seed=seed,
        save_path="plot_b_sweep.png"
    )

    # 3. Final grid snapshot (sync run)
    gen, grid = runs['sync'].grid_snapshots[-1]
    plot_grid(grid, title=f"Grid at generation {gen} (sync, b=1.5)",
              save_path="plot_grid.png")

    # 4. Trait heatmaps
    alpha, beta, gamma = init_trait_grids(N, seed=seed)
    plot_trait_map(alpha, beta, gamma, save_path="plot_traits.png")

    # 5. Animated GIF
    animate_grid(runs['sync'].grid_snapshots, save_path="evolution.gif")

    print("\nAll plots saved.")