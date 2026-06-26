"""
examples/full_pipeline.py
=========================

Complete end-to-end example: generate synthetic data, fit the model,
run Bayesian Model Selection, simulate interventions, and save all figures.

Run from the repo root:
    python examples/full_pipeline.py

Outputs written to examples/output/:
    fig1_architecture.png
    fig2_parameter_recovery.png
    fig3_omega_distributions.png
    fig4_precision_traces.png
    fig5_intervention_heatmap.png
    fig6_bms_results.png
    results_summary.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(fig, name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {path}")


def main() -> None:
    print("=" * 60)
    print("Interoceptive Precision Model — Full Pipeline Example")
    print("=" * 60)

    # ── 1. Generate synthetic dataset ─────────────────────────────────────────
    print("\n[1/6] Generating synthetic dataset...")
    from interoceptive_precision.simulation.generator import SyntheticDataGenerator

    gen = SyntheticDataGenerator(seed=42)
    df = gen.generate(
        n_agents=100,
        omega_levels=[0.1, 0.3, 0.5, 0.7, 0.9],
        n_trials=60,
    )
    print(f"      {len(df)} agents generated.")
    print(f"      Compulsive drive rate by omega level:")
    print(df.groupby("omega_true")["entered_compulsive_drive"].mean().to_string())

    # ── 2. Parameter recovery ──────────────────────────────────────────────────
    print("\n[2/6] Running parameter recovery validation...")
    from interoceptive_precision.inference.inverter import ModelInverter

    true_omega, obs_sequences = gen.generate_parameter_recovery_dataset(
        n_agents=50,
        omega_levels=[0.1, 0.3, 0.5, 0.7, 0.9],
        n_trials=60,
    )

    inverter = ModelInverter(n_restarts=3, seed=0)
    recovery_results = inverter.fit_dataset(
        obs_sequences,
        compulsivity_scores=1.0 - true_omega,
        show_progress=True,
    )

    recovered_omega = recovery_results.df["omega_hat"].values
    r2 = float(np.corrcoef(true_omega, recovered_omega)[0, 1] ** 2)
    rmse = float(np.sqrt(np.mean((true_omega - recovered_omega) ** 2)))
    print(f"      Parameter recovery: r² = {r2:.3f}, RMSE = {rmse:.4f}")
    print(f"      Identifiable: {r2 > 0.80 and rmse < 0.10}")

    # ── 3. Fit full dataset ────────────────────────────────────────────────────
    print("\n[3/6] Fitting model to full synthetic dataset...")
    _, all_obs = gen.generate_parameter_recovery_dataset(
        n_agents=100,
        omega_levels=[0.1, 0.3, 0.5, 0.7, 0.9],
        n_trials=60,
    )
    compulsivity = df["compulsivity_score"].values
    fit_results = inverter.fit_dataset(
        all_obs,
        compulsivity_scores=compulsivity,
        show_progress=True,
    )
    df["omega_hat"] = fit_results.df["omega_hat"].values

    print(f"\n      Omega by group:")
    print(df.groupby("group")["omega_hat"].agg(["mean", "std"]).to_string())

    # ── 4. Bayesian Model Selection ────────────────────────────────────────────
    print("\n[4/6] Running Bayesian Model Selection...")
    from interoceptive_precision.analysis.model_comparison import BayesianModelSelector

    # Simulate log evidences for three models
    # (in practice: fit each model separately and use real log evidences)
    rng = np.random.default_rng(99)
    n_agents = len(df)
    log_ev = {
        "flat":          rng.normal(-25.0, 3.0, n_agents),
        "single_level":  rng.normal(-20.0, 3.0, n_agents),
        "hierarchical":  rng.normal(-15.0, 3.0, n_agents),
    }

    bms = BayesianModelSelector()
    bms_results = bms.run(log_ev)
    print(bms_results.summary())

    # ── 5. Intervention sweep ──────────────────────────────────────────────────
    print("\n[5/6] Running in-silico intervention sweep...")
    from interoceptive_precision.simulation.interventions import InterventionSimulator

    sim = InterventionSimulator(n_agents=50, n_trials=60, omega_0=0.6, seed=42)
    sweep = sim.run_sweep(
        timing_points=[1, 5, 10, 20, 40],
        compulsivity_score=0.8,
        show_progress=True,
    )
    print("\n      Optimal windows:")
    for name, info in sweep.optimal.items():
        print(f"        {name}: peak {info['peak_avoidance']:.0%} "
              f"at t={info['best_timing']}")

    # ── 6. Generate figures ────────────────────────────────────────────────────
    print("\n[6/6] Generating figures...")
    from interoceptive_precision.visualization import (
        plot_model_architecture,
        plot_parameter_recovery,
        plot_omega_distributions,
        plot_precision_collapse_trace,
        plot_intervention_heatmap,
        plot_bms_results,
    )

    fig, _ = plot_model_architecture()
    save(fig, "fig1_architecture.png")

    fig, _ = plot_parameter_recovery(true_omega, recovered_omega, r2=r2, rmse=rmse)
    save(fig, "fig2_parameter_recovery.png")

    fig, _ = plot_omega_distributions(df, omega_col="omega_hat",
                                      compulsivity_col="compulsivity_score")
    save(fig, "fig3_omega_distributions.png")

    # Precision collapse traces: one high, one low compulsivity agent
    obs_eg = np.zeros((60, 27))
    rng_eg = np.random.default_rng(7)
    obs_eg[np.arange(60), rng_eg.integers(0, 27, 60)] = 1.0

    from interoceptive_precision import HierarchicalPrecisionAgent
    r_high = HierarchicalPrecisionAgent(omega_0=0.8, compulsivity_score=0.9, seed=7).run(obs_eg)
    r_low  = HierarchicalPrecisionAgent(omega_0=0.8, compulsivity_score=0.1, seed=7).run(obs_eg)

    fig, _ = plot_precision_collapse_trace(
        r_high.omega_trajectory, r_low.omega_trajectory,
        r_high.l2_beliefs, r_low.l2_beliefs,
    )
    save(fig, "fig4_precision_traces.png")

    fig, _ = plot_intervention_heatmap(
        sweep.avoidance_rates,
        sweep.intervention_types,
        sweep.timing_points,
    )
    save(fig, "fig5_intervention_heatmap.png")

    fig, _ = plot_bms_results(
        bms_results.model_names,
        bms_results.protected_exceedance_probs,
    )
    save(fig, "fig6_bms_results.png")

    # ── Save results CSV ───────────────────────────────────────────────────────
    summary_cols = [
        "omega_true", "omega_hat", "compulsivity_score", "group",
        "entered_compulsive_drive", "mean_free_energy",
    ]
    df[summary_cols].to_csv(
        os.path.join(OUTPUT_DIR, "results_summary.csv"), index=False
    )
    print(f"\n  Results saved to: {OUTPUT_DIR}/results_summary.csv")

    print("\n" + "=" * 60)
    print("Pipeline complete. All outputs in examples/output/")
    print("=" * 60)


if __name__ == "__main__":
    main()
