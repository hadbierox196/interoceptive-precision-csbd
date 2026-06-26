"""
interoceptive_precision.visualization
======================================

Publication-quality figure generation.

All functions return (fig, axes) tuples so callers can save or further
customise the output. Default style targets PLOS Computational Biology
figure guidelines: 300 DPI, Arial/sans-serif, axis linewidth 1.2.

Usage
-----
>>> from interoceptive_precision.visualization import (
...     plot_parameter_recovery,
...     plot_omega_distributions,
...     plot_intervention_heatmap,
...     plot_bms_results,
...     plot_precision_collapse_trace,
... )
>>> fig, ax = plot_parameter_recovery(true_omega, recovered_omega)
>>> fig.savefig("fig2_parameter_recovery.pdf", bbox_inches="tight")
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False


def _require_matplotlib() -> None:
    if not _MPL_AVAILABLE:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install it with: pip install matplotlib"
        )


def _apply_journal_style() -> None:
    """Apply PLOS Computational Biology figure style globally."""
    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.size":         11,
        "axes.linewidth":    1.2,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
    })


# ── Figure 1: Model architecture (matplotlib schematic) ───────────────────────

def plot_model_architecture() -> Tuple[Figure, NDArray]:
    """Draw the two-level hierarchical model architecture schematic.

    Returns
    -------
    Tuple[Figure, NDArray]
        (fig, axes) — single-panel schematic.
    """
    _require_matplotlib()
    _apply_journal_style()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # ── Level 2 box ───────────────────────────────────────────────────────────
    l2_box = mpatches.FancyBboxPatch(
        (0.5, 3.8), 3.5, 1.6,
        boxstyle="round,pad=0.1",
        linewidth=1.5, edgecolor="#2C5F8A", facecolor="#D6E8F5",
    )
    ax.add_patch(l2_box)
    ax.text(2.25, 4.9, "Level 2", fontsize=10, fontweight="bold",
            ha="center", color="#2C5F8A")
    ax.text(2.25, 4.5, "Interoceptive calibration", fontsize=9,
            ha="center", color="#2C5F8A")
    ax.text(2.25, 4.1, "Q(calibrated / miscalibrated)", fontsize=8,
            ha="center", style="italic", color="#2C5F8A")

    # ── Omega node ────────────────────────────────────────────────────────────
    omega_circle = plt.Circle((5.0, 3.5), 0.55, color="#E07B39",
                               fill=True, linewidth=1.5, zorder=5)
    ax.add_patch(omega_circle)
    ax.text(5.0, 3.5, r"$\omega_t$", fontsize=12, ha="center",
            va="center", color="white", fontweight="bold")

    # ── Level 1 box ───────────────────────────────────────────────────────────
    l1_box = mpatches.FancyBboxPatch(
        (6.0, 3.0), 3.5, 1.6,
        boxstyle="round,pad=0.1",
        linewidth=1.5, edgecolor="#2A7A3B", facecolor="#D5EDD9",
    )
    ax.add_patch(l1_box)
    ax.text(7.75, 4.1, "Level 1", fontsize=10, fontweight="bold",
            ha="center", color="#2A7A3B")
    ax.text(7.75, 3.7, "Arousal × Cue context", fontsize=9,
            ha="center", color="#2A7A3B")
    ax.text(7.75, 3.3, "Q(low / mod / compulsive)", fontsize=8,
            ha="center", style="italic", color="#2A7A3B")

    # ── Observation boxes ─────────────────────────────────────────────────────
    obs_labels = ["HRV", "EDA", "Pupil"]
    obs_x      = [5.8, 7.2, 8.6]
    for lbl, ox in zip(obs_labels, obs_x):
        obs_box = mpatches.FancyBboxPatch(
            (ox - 0.5, 1.5), 1.0, 0.8,
            boxstyle="round,pad=0.05",
            linewidth=1.2, edgecolor="#7B5EA7", facecolor="#EDE7F6",
        )
        ax.add_patch(obs_box)
        ax.text(ox, 1.9, lbl, fontsize=9, ha="center",
                va="center", color="#7B5EA7", fontweight="bold")

    # ── Arrows ────────────────────────────────────────────────────────────────
    arrow_kw = dict(arrowstyle="-|>", color="#555555",
                    lw=1.4, mutation_scale=14)

    # L2 → omega
    ax.annotate("", xy=(4.45, 3.5), xytext=(4.05, 4.3),
                arrowprops=arrow_kw)
    ax.text(3.8, 3.9, "top-down\ngain", fontsize=7.5,
            ha="center", color="#555555", style="italic")

    # omega → L1
    ax.annotate("", xy=(6.0, 3.75), xytext=(5.55, 3.65),
                arrowprops=arrow_kw)

    # L1 → observations
    for ox in obs_x:
        ax.annotate("", xy=(ox, 2.3), xytext=(7.75, 3.0),
                    arrowprops=dict(arrowstyle="-|>", color="#7B5EA7",
                                   lw=1.0, mutation_scale=10,
                                   connectionstyle="arc3,rad=0.1"))

    # L1 free energy → L2 (feedback)
    ax.annotate("", xy=(2.25, 3.8), xytext=(7.0, 3.0),
                arrowprops=dict(arrowstyle="-|>", color="#999999",
                               lw=1.0, mutation_scale=10, linestyle="dashed",
                               connectionstyle="arc3,rad=-0.3"))
    ax.text(4.5, 2.8, "FE feedback\n(slow)", fontsize=7.5,
            ha="center", color="#999999", style="italic")

    ax.set_title("Hierarchical Active Inference Model Architecture",
                 fontsize=12, fontweight="bold", pad=12)

    return fig, np.array([ax])


# ── Figure 2: Parameter recovery ──────────────────────────────────────────────

def plot_parameter_recovery(
    true_omega: NDArray,
    recovered_omega: NDArray,
    r2: Optional[float] = None,
    rmse: Optional[float] = None,
) -> Tuple[Figure, Axes]:
    """Scatter plot of true vs. recovered omega.

    Parameters
    ----------
    true_omega:
        Ground-truth precision values, shape (n_agents,).
    recovered_omega:
        Model-inverted estimates, shape (n_agents,).
    r2:
        Coefficient of determination. Computed from data if None.
    rmse:
        Root mean squared error. Computed from data if None.

    Returns
    -------
    Tuple[Figure, Axes]
    """
    _require_matplotlib()
    _apply_journal_style()

    from scipy import stats

    if r2 is None:
        ss_res = np.sum((true_omega - recovered_omega) ** 2)
        ss_tot = np.sum((true_omega - true_omega.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot
    if rmse is None:
        rmse = float(np.sqrt(np.mean((true_omega - recovered_omega) ** 2)))

    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    # Color points by true omega level
    unique_levels = np.unique(true_omega)
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.15, 0.85, len(unique_levels)))
    color_map = dict(zip(unique_levels, colors))

    point_colors = [color_map.get(float(round(o, 2)),
                    cmap(0.5)) for o in true_omega]
    ax.scatter(true_omega, recovered_omega, c=point_colors,
               s=28, alpha=0.7, edgecolors="none", zorder=3)

    # Identity line
    lims = [0, 1.05]
    ax.plot(lims, lims, "k--", lw=1.2, alpha=0.5, label="Identity", zorder=2)

    # Regression line
    slope, intercept, *_ = stats.linregress(true_omega, recovered_omega)
    x_fit = np.linspace(0, 1, 100)
    ax.plot(x_fit, slope * x_fit + intercept,
            color="#E07B39", lw=1.8, label="Regression", zorder=4)

    # Legend items for omega levels
    handles = [
        mpatches.Patch(color=color_map[lvl], label=f"ω = {lvl:.1f}")
        for lvl in unique_levels
    ]
    ax.legend(handles=handles, fontsize=8, frameon=False,
              loc="upper left", title="True ω", title_fontsize=8)

    # Annotations
    ax.text(0.97, 0.08,
            f"$r^2$ = {r2:.3f}\nRMSE = {rmse:.3f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3",
                                  fc="white", ec="#cccccc", lw=0.8))

    ax.set_xlabel("True ω", fontsize=11)
    ax.set_ylabel("Recovered ω", fontsize=11)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Parameter Recovery", fontsize=12, fontweight="bold")

    return fig, ax


# ── Figure 3: Omega group distributions ───────────────────────────────────────

def plot_omega_distributions(
    df: pd.DataFrame,
    omega_col: str = "omega_hat",
    group_col: str = "group",
    compulsivity_col: Optional[str] = "compulsivity_score",
) -> Tuple[Figure, NDArray]:
    """Two-panel figure: violin plot + dose-response scatter.

    Parameters
    ----------
    df:
        DataFrame with omega estimates and group labels.
    omega_col:
        Column name for omega values.
    group_col:
        Column name for group labels (low / medium / high).
    compulsivity_col:
        Column name for continuous compulsivity scores.
        If None, only the violin panel is drawn.

    Returns
    -------
    Tuple[Figure, NDArray of Axes]
    """
    _require_matplotlib()
    _apply_journal_style()

    try:
        from scipy import stats
    except ImportError:
        stats = None

    n_panels = 2 if compulsivity_col and compulsivity_col in df.columns else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.5))
    if n_panels == 1:
        axes = np.array([axes])

    group_order  = ["low", "medium", "high"]
    group_colors = ["#4C9BE8", "#E8A64C", "#E84C4C"]
    group_labels = ["Low", "Medium", "High"]

    # ── Panel A: violin + strip ────────────────────────────────────────────────
    ax = axes[0]
    try:
        import matplotlib.cbook as cbook
        positions = range(len(group_order))
        for pos, (grp, color) in enumerate(zip(group_order, group_colors)):
            data = df[df[group_col] == grp][omega_col].dropna().values
            if len(data) == 0:
                continue
            parts = ax.violinplot(
                data, positions=[pos], widths=0.6,
                showmedians=True, showextrema=False,
            )
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.6)
                pc.set_edgecolor(color)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(2.0)

            # Jittered strip
            jitter = np.random.default_rng(pos).uniform(-0.12, 0.12, len(data))
            ax.scatter(
                np.full(len(data), pos) + jitter, data,
                color=color, s=14, alpha=0.55, edgecolors="none", zorder=3,
            )

            # Mean ± SEM
            mean_ = data.mean()
            sem_  = data.std() / np.sqrt(len(data))
            ax.errorbar(pos, mean_, yerr=sem_, fmt="o",
                        color="black", ms=5, lw=2, zorder=5,
                        capsize=4, capthick=1.5)

    except Exception:
        # Fallback to box plot if violin fails
        data_list = [
            df[df[group_col] == grp][omega_col].dropna().values
            for grp in group_order
        ]
        ax.boxplot(data_list, labels=group_labels, patch_artist=True)

    ax.set_xticks(range(len(group_order)))
    ax.set_xticklabels(group_labels)
    ax.set_xlabel("Compulsivity Group", fontsize=11)
    ax.set_ylabel("Fitted ω", fontsize=11)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title("A", loc="left", fontweight="bold", fontsize=13)

    # ── Panel B: dose-response scatter ────────────────────────────────────────
    if n_panels == 2:
        ax2 = axes[1]
        x  = df[compulsivity_col].values
        y  = df[omega_col].values
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]

        ax2.scatter(x, y, color="#555577", s=18, alpha=0.5,
                    edgecolors="none", zorder=3)

        if stats is not None and len(x) > 2:
            slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
            x_fit = np.linspace(x.min(), x.max(), 100)
            ax2.plot(x_fit, slope * x_fit + intercept,
                     color="#E07B39", lw=2.0, zorder=4)
            ax2.text(
                0.97, 0.95,
                f"r = {r_val:.3f}\np = {p_val:.3e}",
                transform=ax2.transAxes, ha="right", va="top",
                fontsize=9, bbox=dict(boxstyle="round,pad=0.3",
                                      fc="white", ec="#cccccc", lw=0.8),
            )

        ax2.set_xlabel("Compulsivity Score", fontsize=11)
        ax2.set_ylabel("Fitted ω", fontsize=11)
        ax2.set_ylim(-0.05, 1.1)
        ax2.set_title("B", loc="left", fontweight="bold", fontsize=13)

    fig.suptitle("Interoceptive Precision by Compulsivity Group",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig, axes


# ── Figure 4: Intervention heatmap ────────────────────────────────────────────

def plot_intervention_heatmap(
    avoidance_rates: NDArray,
    intervention_types: List[str],
    timing_points: List[int],
    threshold: float = 0.80,
) -> Tuple[Figure, Axes]:
    """Plot the 3×N intervention efficacy heatmap.

    Parameters
    ----------
    avoidance_rates:
        Shape (n_interventions, n_timing_points). Values in [0, 1].
    intervention_types:
        Row labels.
    timing_points:
        Column labels (trial indices).
    threshold:
        Avoidance rate threshold line. Default 0.80.

    Returns
    -------
    Tuple[Figure, Axes]
    """
    _require_matplotlib()
    _apply_journal_style()

    pct = avoidance_rates * 100.0
    fig, ax = plt.subplots(figsize=(7, 3.5))

    im = ax.imshow(
        pct, aspect="auto", cmap="RdYlGn",
        vmin=0, vmax=100, interpolation="nearest",
    )

    # Cell annotations
    for i in range(len(intervention_types)):
        for j in range(len(timing_points)):
            val = pct[i, j]
            text_color = "black" if 20 < val < 80 else "white"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                    fontsize=9, color=text_color, fontweight="bold")

    ax.set_xticks(range(len(timing_points)))
    ax.set_xticklabels([f"t={t}" for t in timing_points], fontsize=9)
    ax.set_yticks(range(len(intervention_types)))

    # Clean up intervention type labels
    clean_labels = [
        lbl.replace("_", " ").title()
        for lbl in intervention_types
    ]
    ax.set_yticklabels(clean_labels, fontsize=9)
    ax.set_xlabel("Intervention Timing (trial)", fontsize=11)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Avoidance Rate (%)", fontsize=9)

    ax.set_title("In-Silico Intervention Efficacy",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig, ax


# ── Figure 5: BMS bar chart ───────────────────────────────────────────────────

def plot_bms_results(
    model_names: List[str],
    protected_exceedance_probs: NDArray,
    threshold: float = 0.95,
) -> Tuple[Figure, Axes]:
    """Bar chart of protected exceedance probabilities.

    Parameters
    ----------
    model_names:
        Model labels, length n_models.
    protected_exceedance_probs:
        PXP values, shape (n_models,). Should sum to ~1.
    threshold:
        Horizontal reference line. Default 0.95 (strong evidence).

    Returns
    -------
    Tuple[Figure, Axes]
    """
    _require_matplotlib()
    _apply_journal_style()

    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    colors = ["#AAAAAA", "#6699CC", "#2A7A3B"]
    if len(model_names) != len(colors):
        colors = ["#6699CC"] * len(model_names)

    bars = ax.bar(
        range(len(model_names)),
        protected_exceedance_probs,
        color=colors, edgecolor="black", linewidth=0.8, zorder=3,
    )

    # Annotate values
    for bar, val in zip(bars, protected_exceedance_probs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=9,
        )

    # Threshold line
    ax.axhline(threshold, color="#E84C4C", lw=1.5,
               linestyle="--", zorder=4, label=f"PXP = {threshold}")
    ax.text(len(model_names) - 0.05, threshold + 0.01,
            "Strong evidence threshold",
            ha="right", va="bottom", fontsize=7.5, color="#E84C4C")

    clean_names = [n.replace("_", "\n").title() for n in model_names]
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(clean_names, fontsize=9)
    ax.set_ylabel("Protected Exceedance Probability", fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_title("Bayesian Model Selection", fontsize=12, fontweight="bold")

    fig.tight_layout()
    return fig, ax


# ── Figure 6: Precision collapse trace ────────────────────────────────────────

def plot_precision_collapse_trace(
    omega_high: NDArray,
    omega_low: NDArray,
    l2_beliefs_high: Optional[NDArray] = None,
    l2_beliefs_low: Optional[NDArray] = None,
) -> Tuple[Figure, NDArray]:
    """Plot omega trajectories for high- vs. low-compulsivity agents.

    Parameters
    ----------
    omega_high:
        Omega trajectory for high-compulsivity agent, shape (n_trials,).
    omega_low:
        Omega trajectory for low-compulsivity agent, shape (n_trials,).
    l2_beliefs_high / l2_beliefs_low:
        Optional L2 calibration belief trajectories, shape (n_trials, 2).
        If provided, a second panel shows the L2 belief dynamics.

    Returns
    -------
    Tuple[Figure, NDArray of Axes]
    """
    _require_matplotlib()
    _apply_journal_style()

    n_panels = 2 if (l2_beliefs_high is not None) else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(6, 3.0 * n_panels),
                             sharex=True)
    if n_panels == 1:
        axes = np.array([axes])

    trials = np.arange(len(omega_high))

    ax = axes[0]
    ax.plot(trials, omega_high, color="#E84C4C", lw=2.0,
            label="High compulsivity")
    ax.plot(trials, omega_low,  color="#4C9BE8", lw=2.0,
            label="Low compulsivity")
    ax.axhline(0.30, color="#999999", lw=1.0, linestyle=":",
               label="Collapse threshold (ω = 0.30)")
    ax.set_ylabel("Interoceptive Precision ω", fontsize=10)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("A", loc="left", fontweight="bold", fontsize=13)

    if n_panels == 2 and l2_beliefs_high is not None:
        ax2 = axes[1]
        ax2.plot(trials, l2_beliefs_high[:, 0], color="#E84C4C",
                 lw=2.0, label="High compulsivity — P(calibrated)")
        ax2.plot(trials, l2_beliefs_low[:, 0],  color="#4C9BE8",
                 lw=2.0, label="Low compulsivity — P(calibrated)")
        ax2.set_ylabel("L2: P(calibrated)", fontsize=10)
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_xlabel("Trial", fontsize=10)
        ax2.legend(fontsize=8, frameon=False)
        ax2.set_title("B", loc="left", fontweight="bold", fontsize=13)

    if n_panels == 1:
        axes[0].set_xlabel("Trial", fontsize=10)

    fig.suptitle("Precision Collapse Dynamics",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig, axes
