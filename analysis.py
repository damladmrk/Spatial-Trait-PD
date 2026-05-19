"""
analysis.py — Comprehensive analysis of the Trait-Augmented Spatial PD.

The analysis tracks:

  TRACK 1 — Uniform populations
  ---------------------------------
  All the grid has same trait bias. We have 5 different population 
  type with 6 different b value and 3 update mode.

  Figure 1 — Trait means bar chart
      All the means of that configuration. Since to see
      what is talked when called "Low γ".

  Figure 2 — Cooperation over time
      in b = 1.6 how does thi simulation is observed with
      sync/async/fixed update schemes.

  Figure 3 — b-sweep heatmap
      X axis: b value. Y axis: trait configuration.
      Color: final cooperation rates. For different update timings

  Figure 4 — Sync minus async
      For all b values (sync_coop - async_coop).
      "+" = sync is kept better. "-" = async is better.

  TRACK 2 — Zoned grids
    ---------------------------------
    The grid is divided into 4 quadrants, each with a distinct personality
    profile. Agents continue to interact freely across quadrant boundaries.
    Question: How much does a selfish zone affect its neighboring zones?

    Quadrant layout:
        +-------------------+-------------------+
        |  TL: High α       |  TR: High β       |
        |  learners         |  social followers |
        +-------------------+-------------------+
        |  BL: High γ       |  BR: Balanced     |
        |  selfish          |                   |
        +-------------------+-------------------+

    Figure 5 — Zone map
        Which trait dominates in each cell? + Distribution of each trait
        across the grid.

    Figure 6 — Payoff heatmap over time
        Each cell's payoff at different generations (red = high).
        Cooperating agents overlaid as dots.
        Does the selfish zone generate high payoffs? Does the learner
        zone hold its ground?

    Figure 7 — Per-zone cooperation over time
        A separate cooperation curve for each zone.
        Which zone collapses first? Does the learner zone make
        a visible difference?

    Figure 8 — Zone cooperation vs b
        Final cooperation rate per zone at each b value.
        Which zone resists as defection pressure increases?

    REPORT — analysis_report.txt
        Numerical summary: best configurations, sync/async differences,
        zone ranking.
"""

import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from simulation import SimConfig, run
from grid import (init_strategy_grid, compute_scores,
                  init_zoned_trait_grids, get_zone_slices, ZONE_DEFS)
from agents import init_memory, update_memory, decide

# ---------------------------------------------------------------------------
# Parameters 
# ---------------------------------------------------------------------------

N           = 40
GENERATIONS = 50
SEED        = 42
B_VALUES    = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
MODES       = ['sync', 'async', 'fixed']

# Trait configurations 
# Each entry: (label, dirichlet_bias_for_(alpha, beta, gamma))
# Dirichlet bias: higher number → that trait dominates on average.
TRAIT_CONFIGS = [
    ("Uniform",          (1,   1,   1  )),  # ᾱ ≈ β̄ ≈ γ̄ ≈ 0.33
    ("Low γ",            (3,   3,   1  )),  # γ̄ ≈ 0.14, ᾱ ≈ β̄ ≈ 0.43
    ("High β",           (1,   5,   1  )),  # β̄ ≈ 0.71
    ("High α",           (5,   1,   1  )),  # ᾱ ≈ 0.71
    ("High α+β, Low γ",  (3,   3,   0.3)), # γ̄ ≈ 0.05
]

MODE_COLORS  = {'sync': '#2ecc71', 'async': '#e74c3c', 'fixed': '#9b59b6'}
TRAIT_COLORS = plt.cm.Set1(np.linspace(0, 0.8, len(TRAIT_CONFIGS)))
OUT          = "/Users/damlademirok/Desktop/cmpe49g/final_projects/outputs/"


# ---------------------------------------------------------------------------
# TRACK 1 — Data collection
# ---------------------------------------------------------------------------

def run_sweep(verbose=True) -> dict:
    """
    Run all combinations and store results.

    Returns
    -------
    results[trait_label][mode][b] = SimResults
    """
    results = {}
    total   = len(TRAIT_CONFIGS) * len(MODES) * len(B_VALUES)
    done    = 0
    t0      = time.time()

    for label, bias in TRAIT_CONFIGS:
        results[label] = {}
        for mode in MODES:
            results[label][mode] = {}
            for b in B_VALUES:
                cfg = SimConfig(
                    N=N, b=b, generations=GENERATIONS,
                    update_mode=mode, seed=SEED,
                    trait_bias=bias
                )
                results[label][mode][b] = run(cfg)
                done += 1
                if verbose and done % 6 == 0:
                    eta = (time.time() - t0) / done * (total - done)
                    print(f"  {done}/{total}  ETA {eta:.0f}s")

    if verbose:
        print(f"  Done — {total} runs in {time.time()-t0:.1f}s\n")
    return results


# ---------------------------------------------------------------------------
# Figure 1 — Trait mean bar chart
# ---------------------------------------------------------------------------

def fig1_trait_means():
    """
    Bar chart: for each trait config, show the expected mean of α, β, γ.

    Useful to understand what each config actually means in numbers.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    x, w = np.arange(len(TRAIT_CONFIGS)), 0.25

    for k, (tlabel, tcolor) in enumerate(zip(
            ['α (learning)', 'β (social)', 'γ (self-interest)'],
            ['#3A86FF', '#2ecc71', '#e74c3c'])):
        means = [bias[k] / sum(bias) for _, bias in TRAIT_CONFIGS]
        ax.bar(x + (k - 1) * w, means, w,
               label=tlabel, color=tcolor, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in TRAIT_CONFIGS], fontsize=10)
    ax.axhline(1/3, color='gray', linestyle='--', alpha=0.5, label='baseline 1/3')
    ax.set_ylabel("Expected trait mean", fontsize=11)
    ax.set_ylim(0, 0.85)
    ax.set_title("Trait configuration — expected α, β, γ per population", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    _save(fig, "fig1_trait_means.png")


# ---------------------------------------------------------------------------
# Figure 2 — Cooperation over time
# ---------------------------------------------------------------------------

def fig2_coop_over_time(results, b=1.6):
    """
    One panel per trait config, one line per update mode.
    Shows how cooperation evolves across 50 generations at b=1.6.
    """
    n   = len(TRAIT_CONFIGS)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=True)

    for ax, (label, _) in zip(axes, TRAIT_CONFIGS):
        for mode in MODES:
            h = results[label][mode][b].coop_history
            ax.plot(h, label=mode, color=MODE_COLORS[mode], linewidth=2)
        ax.set_title(label, fontsize=9, fontweight='bold')
        ax.set_xlabel("Generation", fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Cooperation rate", fontsize=11)
    fig.suptitle(f"Cooperation over time — b={b}", fontsize=13, y=1.02)
    plt.tight_layout()
    _save(fig, "fig2_coop_over_time.png")


# ---------------------------------------------------------------------------
# Figure 3 — b heatmap
# ---------------------------------------------------------------------------

def fig3_b_sweep_heatmap(results):
    """
    Three panels, one per update mode.
    Y axis = trait config, X axis = b value, color = final cooperation rate.

    Red = low cooperation (defection dominates).
    Green = high cooperation.

    What to look for:
    - Which trait config is most robust as b increases?
    - Does the pattern differ between sync and async?
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, mode in zip(axes, MODES):
        data = np.array([
            [results[label][mode][b].coop_history[-1] for b in B_VALUES]
            for label, _ in TRAIT_CONFIGS
        ])
        im = ax.imshow(data, cmap='RdYlGn', vmin=0, vmax=1,
                       aspect='auto', interpolation='nearest')
        ax.set_title(f"mode = {mode}", fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(B_VALUES)))
        ax.set_xticklabels([f"{b:.1f}" for b in B_VALUES],
                            rotation=45, fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Final coop')

        for i in range(len(TRAIT_CONFIGS)):
            for j in range(len(B_VALUES)):
                v = data[i, j]
                ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                        fontsize=7,
                        color='black' if v > 0.3 else 'white')

    axes[0].set_yticks(range(len(TRAIT_CONFIGS)))
    axes[0].set_yticklabels([l for l, _ in TRAIT_CONFIGS], fontsize=9)
    axes[0].set_ylabel("Trait configuration", fontsize=11)
    fig.suptitle("Final cooperation rate — b × trait × mode", fontsize=13)
    plt.tight_layout()
    _save(fig, "fig3_b_sweep_heatmap.png")


# ---------------------------------------------------------------------------
# Figure 4 — Sync minus async
# ---------------------------------------------------------------------------

def fig4_sync_vs_async(results):
    """
    For each trait config, plots (sync_coop - async_coop) across b values.

    Above zero line → sync cooperates more (Paper 1 expectation).
    Below zero line → async cooperates more (trait system changes dynamics).

    Key question: does trait heterogeneity change the sync/async relationship?
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    for idx, (label, _) in enumerate(TRAIT_CONFIGS):
        diffs = [
            results[label]['sync'][b].coop_history[-1] -
            results[label]['async'][b].coop_history[-1]
            for b in B_VALUES
        ]
        ax.plot(B_VALUES, diffs, label=label,
                color=TRAIT_COLORS[idx], linewidth=2,
                marker='o', markersize=5)

    ax.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
    ax.fill_between(B_VALUES,  0,  0.6, alpha=0.04, color='green')
    ax.fill_between(B_VALUES, -0.6, 0,  alpha=0.04, color='red')
    ax.text(min(B_VALUES) + 0.02,  0.05, 'sync better', color='green', fontsize=9)
    ax.text(min(B_VALUES) + 0.02, -0.08, 'async better', color='red',   fontsize=9)
    ax.set_xlabel("Defection advantage b", fontsize=12)
    ax.set_ylabel("sync coop − async coop", fontsize=12)
    ax.set_title("Where does timing matter? (sync − async)", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save(fig, "fig4_sync_vs_async.png")


# ---------------------------------------------------------------------------
# TRACK 2 — Zoned grid simulation
# ---------------------------------------------------------------------------

def run_zoned(b=1.6, mode='sync') -> dict:
    """
    Run one simulation with a zoned trait grid.

    Steps:
        1. init_strategy_grid   → random C/D starting state
        2. init_zoned_trait_grids → α/β/γ grids with quadrant personalities
        3. Standard simulation loop (same as simulation.py)
           also record:
               - strategy snapshots every 10 generations (for payoff heatmap)
               - per-zone cooperation rate at every generation

    Returns dict with:
        strategy_snapshots : list of (gen, grid) — for fig6
        score_snapshots    : list of (gen, scores) — for fig6
        coop_history       : overall cooperation per generation
        zone_coop_history  : {zone_key: [coop_per_gen]} — for fig7
        alpha/beta/gamma   : trait grids — for fig5
    """
    rng           = np.random.default_rng(SEED)
    strategy_grid = init_strategy_grid(N, 0.5, seed=SEED)

    # Build zoned trait grids — each quadrant has its own personality
    alpha_grid, beta_grid, gamma_grid = init_zoned_trait_grids(N, seed=SEED)

    ps_C, ps_D, cnt_C, cnt_D = init_memory(N)
    slices = get_zone_slices(N)

    # Storage
    strategy_snapshots = [(0, strategy_grid.copy())]
    score_snapshots    = []
    coop_history       = [float((strategy_grid == 0).mean())]
    zone_coop_history  = {
        z: [float((strategy_grid[sl] == 0).mean())]
        for z, sl in slices.items()
    }

    for gen in range(1, GENERATIONS + 1):

        if mode == 'sync':
            score_grid    = compute_scores(strategy_grid, b)
            update_memory(strategy_grid, score_grid,
                          ps_C, ps_D, cnt_C, cnt_D)
            strategy_grid = decide(strategy_grid, score_grid,
                                   alpha_grid, beta_grid, gamma_grid,
                                   ps_C, ps_D, cnt_C, cnt_D, b)
        else:
            row_order = np.arange(N)
            if mode == 'async':
                rng.shuffle(row_order)
            for row in row_order:
                score_grid = compute_scores(strategy_grid, b)
                update_memory(strategy_grid, score_grid,
                              ps_C, ps_D, cnt_C, cnt_D)
                new_grid = decide(strategy_grid, score_grid,
                                  alpha_grid, beta_grid, gamma_grid,
                                  ps_C, ps_D, cnt_C, cnt_D, b)
                strategy_grid[row, :] = new_grid[row, :]

        score_grid = compute_scores(strategy_grid, b)

        # Record overall cooperation
        coop_history.append(float((strategy_grid == 0).mean()))

        # Record per-zone cooperation
        for z, sl in slices.items():
            zone_coop_history[z].append(
                float((strategy_grid[sl] == 0).mean())
            )

        # Save snapshots every 10 generations
        if gen % 10 == 0:
            strategy_snapshots.append((gen, strategy_grid.copy()))
            score_snapshots.append((gen, score_grid.copy()))

    return {
        'strategy_snapshots': strategy_snapshots,
        'score_snapshots':    score_snapshots,
        'coop_history':       coop_history,
        'zone_coop_history':  zone_coop_history,
        'alpha_grid':         alpha_grid,
        'beta_grid':          beta_grid,
        'gamma_grid':         gamma_grid,
    }


# ---------------------------------------------------------------------------
# Figure 5 — Zone map
# ---------------------------------------------------------------------------

def fig5_zone_map(zr):
    """
    Four panels:
        Left: dominant trait per cell (blue=α, green=β, red=γ)
              with zone borders and labels.
        Right three: heatmaps of α, β, γ values across the grid.

    Zone boundaries are visible but not hard walls —
    Dirichlet sampling creates some variance within each zone.
    """
    alpha_grid = zr['alpha_grid']
    beta_grid  = zr['beta_grid']
    gamma_grid = zr['gamma_grid']

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    half = N // 2

    # Dominant trait: argmax over [alpha, beta, gamma] at each cell
    dominant = np.argmax(
        np.stack([alpha_grid, beta_grid, gamma_grid], axis=2), axis=2
    )
    cmap_dom = matplotlib.colors.ListedColormap(['#3A86FF', '#2ecc71', '#e74c3c'])
    axes[0].imshow(dominant, cmap=cmap_dom, vmin=0, vmax=2,
                   interpolation='nearest')
    axes[0].set_title("Dominant trait per cell", fontsize=11)

    # Zone borders
    for ax in axes:
        ax.axhline(half - 0.5, color='white', linewidth=2)
        ax.axvline(half - 0.5, color='white', linewidth=2)
        ax.axis('off')

    # Zone labels on dominant map
    for key, (row_sl, col_sl) in get_zone_slices(N).items():
        cr = (row_sl.start + row_sl.stop) // 2
        cc = (col_sl.start + col_sl.stop) // 2
        axes[0].text(cc, cr, ZONE_DEFS[key]['label'].replace(' (', '\n('),
                     ha='center', va='center',
                     fontsize=8, color='white', fontweight='bold')

    patches = [mpatches.Patch(color='#3A86FF', label='α (learner)'),
               mpatches.Patch(color='#2ecc71', label='β (social)'),
               mpatches.Patch(color='#e74c3c', label='γ (selfish)')]
    axes[0].legend(handles=patches, loc='lower right', fontsize=7)

    # Individual trait heatmaps
    for ax, (arr, label, cmap) in zip(axes[1:], [
        (alpha_grid, 'α (learning rate)',       'Blues'),
        (beta_grid,  'β (collective openness)',  'Greens'),
        (gamma_grid, 'γ (self-interest)',        'Reds'),
    ]):
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(label, fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Zoned trait grid — quadrant personalities", fontsize=12)
    plt.tight_layout()
    _save(fig, "fig5_zone_map.png")


# ---------------------------------------------------------------------------
# Figure 6 — Payoff heatmap over time
# ---------------------------------------------------------------------------

def fig6_payoff_heatmap(zr):
    """
    Payoff (score) grid at generations 10, 20, 30, 40, 50.
    Color = total payoff earned that generation (warm = high).
    Blue dots = cooperators.
    """
    snapshots  = zr['score_snapshots']
    strat_snps = zr['strategy_snapshots'][1:]  # skip gen 0

    n   = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    half = N // 2
    for ax, (gen, scores), (_, strats) in zip(axes, snapshots, strat_snps):
        im = ax.imshow(scores, cmap='YlOrRd', interpolation='nearest')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Payoff')

        # Cooperators as blue dots
        ci, cj = np.where(strats == 0)
        ax.scatter(cj, ci, c='#3A86FF', s=1.5, alpha=0.5)

        ax.set_title(f"Gen {gen}", fontsize=11)
        ax.axis('off')
        ax.axhline(half - 0.5, color='white', linewidth=1.5)
        ax.axvline(half - 0.5, color='white', linewidth=1.5)

    fig.suptitle("Payoff heatmap over time  (blue = cooperators)", fontsize=12)
    plt.tight_layout()
    _save(fig, "fig6_payoff_heatmap.png")


# ---------------------------------------------------------------------------
# Figure 7 — Per-zone cooperation over time
# ---------------------------------------------------------------------------

def fig7_zone_coop(zr):
    """
    One line per zone + overall average.
    Shows which zone's cooperation collapses first and which is most resilient.

    Key question: does the selfish BL zone drag down adjacent zones,
    or do learners in TL resist despite the pressure?
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    for zone_key, history in zr['zone_coop_history'].items():
        label = ZONE_DEFS[zone_key]['label']
        ax.plot(history, label=f"{zone_key}: {label}",
                color=ZONE_DEFS[zone_key]['color'], linewidth=2.5)

    ax.plot(zr['coop_history'], label='Overall',
            color='black', linewidth=2, linestyle='--')

    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel("Cooperation rate", fontsize=12)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Per-zone cooperation over time", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save(fig, "fig7_zone_coop.png")


# ---------------------------------------------------------------------------
# Figure 8 — Zone cooperation vs b
# ---------------------------------------------------------------------------

def fig8_zone_vs_b():
    """
    For each b value, run a full zoned simulation and record final coop per zone.
    """
    zone_finals = {k: [] for k in ZONE_DEFS}
    overall     = []

    for b in B_VALUES:
        zr = run_zoned(b=b, mode='sync')
        overall.append(zr['coop_history'][-1])
        for zone_key in ZONE_DEFS:
            zone_finals[zone_key].append(
                zr['zone_coop_history'][zone_key][-1]
            )

    fig, ax = plt.subplots(figsize=(9, 5))

    for zone_key, vals in zone_finals.items():
        label = ZONE_DEFS[zone_key]['label']
        ax.plot(B_VALUES, vals, label=f"{zone_key}: {label}",
                color=ZONE_DEFS[zone_key]['color'],
                linewidth=2.5, marker='o', markersize=5)

    ax.plot(B_VALUES, overall, label='Overall',
            color='black', linewidth=2,
            linestyle='--', marker='s', markersize=4)

    ax.set_xlabel("Defection advantage b", fontsize=12)
    ax.set_ylabel("Final cooperation rate", fontsize=12)
    ax.set_title("Per-zone cooperation vs b  (sync)", fontsize=13)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save(fig, "fig8_zone_vs_b.png")


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def write_report(results, zr, b_fixed=1.6):
    """
    Produces a plain text summary of key numerical findings.
    Saved to analysis_report.txt.
    """
    lines = []
    sep   = "=" * 60

    lines += [sep,
              "TRAIT-AUGMENTED SPATIAL PD — ANALYSIS REPORT",
              f"Grid: {N}x{N}  |  Generations: {GENERATIONS}  |  Seed: {SEED}",
              sep]

    # Track 1
    lines += ["", "--- TRACK 1: UNIFORM POPULATION SWEEP ---", ""]

    lines.append(f"  Best trait config per mode (b={b_fixed}):")
    for mode in MODES:
        best  = max(TRAIT_CONFIGS,
                    key=lambda x: results[x[0]][mode][b_fixed].coop_history[-1])
        val   = results[best[0]][mode][b_fixed].coop_history[-1]
        lines.append(f"    {mode:<6} → '{best[0]}'  (coop={val:.3f})")

    lines += ["", f"  Sync vs async difference (b={b_fixed}):"]
    for label, _ in TRAIT_CONFIGS:
        s    = results[label]['sync'][b_fixed].coop_history[-1]
        a    = results[label]['async'][b_fixed].coop_history[-1]
        diff = s - a
        flag = "sync better" if diff > 0 else "async better"
        lines.append(f"    {label:<25} sync={s:.3f}  async={a:.3f}  "
                     f"diff={diff:+.3f}  ({flag})")

    lines += ["", "  Final cooperation by b (sync, Uniform config):"]
    for b in B_VALUES:
        v = results['Uniform']['sync'][b].coop_history[-1]
        bar = '█' * int(v * 20)
        lines.append(f"    b={b:.1f}  {bar:<20}  {v:.3f}")

    # Track 2
    lines += ["", "--- TRACK 2: ZONED GRID (sync, b=1.6) ---", ""]

    lines.append("  Final cooperation per zone:")
    zone_finals = {z: zr['zone_coop_history'][z][-1] for z in ZONE_DEFS}
    for zone_key in ZONE_DEFS:
        label = ZONE_DEFS[zone_key]['label']
        bar   = '█' * int(zone_finals[zone_key] * 20)
        lines.append(f"    {zone_key} {label:<22} {bar:<20}  "
                     f"{zone_finals[zone_key]:.3f}")

    lines += ["", "  Zone ranking (most cooperative → least):"]
    for zone_key in sorted(zone_finals, key=zone_finals.get, reverse=True):
        label = ZONE_DEFS[zone_key]['label']
        lines.append(f"    {zone_key} {label:<22}  {zone_finals[zone_key]:.3f}")

    lines += ["", "  Overall final cooperation:", f"    {zr['coop_history'][-1]:.3f}"]
    lines += ["", sep]

    report = "\n".join(lines)
    print(report)

    path = OUT + "analysis_report.txt"
    with open(path, 'w') as f:
        f.write(report)
    print(f"\nSaved: {path}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _save(fig, filename):
    path = OUT + filename
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 50)
    print("TRACK 1 — Uniform population sweep")
    print(f"  {len(TRAIT_CONFIGS)} configs × {len(MODES)} modes × {len(B_VALUES)} b values")
    print("=" * 50 + "\n")

    fig1_trait_means()

    print("Running simulations...")
    results = run_sweep(verbose=True)

    fig2_coop_over_time(results, b=1.6)
    fig3_b_sweep_heatmap(results)
    fig4_sync_vs_async(results)

    print("\n" + "=" * 50)
    print("TRACK 2 — Zoned grid simulation")
    print("=" * 50 + "\n")

    print("Running zoned simulation (b=1.6, sync)...")
    zr = run_zoned(b=1.6, mode='sync')
    fig5_zone_map(zr)
    fig6_payoff_heatmap(zr)
    fig7_zone_coop(zr)

    print("Running zone vs b sweep...")
    fig8_zone_vs_b()

    print("\n" + "=" * 50)
    print("REPORT")
    print("=" * 50 + "\n")
    write_report(results, zr, b_fixed=1.6)

    print("\nAll done.")