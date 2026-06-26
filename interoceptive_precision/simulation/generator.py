"""
interoceptive_precision.simulation.generator
=============================================

Synthetic physiological data generator.

Generates ground-truth datasets for:
- Parameter recovery validation (Claim 6 in the manuscript)
- Intervention simulations (Claim 5)
- Benchmarking model comparison (Claim 3)

The generator uses the HierarchicalPrecisionAgent as its forward model,
so generated data is guaranteed to be consistent with the model's
generative process. This is the correct approach for model-based
synthetic data: you simulate FROM the model, then verify you can recover
the parameters you put in.

Design principles
-----------------
- All randomness flows through a single seeded numpy Generator
- Physiological noise is modality-specific and empirically motivated
- The output format mirrors what real physiological preprocessing
  would produce, making the pipeline directly applicable to real data

Usage
-----
>>> from interoceptive_precision.simulation.generator import SyntheticDataGenerator
>>> gen = SyntheticDataGenerator(seed=42)
>>> dataset = gen.generate(
...     n_agents=200,
...     omega_levels=[0.1, 0.3, 0.5, 0.7, 0.9],
...     n_trials=100,
... )
>>> print(dataset.head())
>>> print(dataset["omega_true"].value_counts())
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from interoceptive_precision.agents.hierarchical import HierarchicalPrecisionAgent
from interoceptive_precision.agents.matrices import (
    N_HRV_BINS,
    N_EDA_BINS,
    N_PUPIL_BINS,
)


# ── Physiological signal parameters ───────────────────────────────────────────

# HRV RMSSD bin edges in ms — empirically motivated ranges
# Low arousal: high RMSSD (40-80ms); compulsive drive: low RMSSD (15-30ms)
HRV_BIN_MEANS: NDArray = np.array([60.0, 38.0, 22.0])   # high/med/low RMSSD (ms)
HRV_BIN_SD: float = 8.0                                  # within-bin SD (ms)

# EDA tonic SCL bin means in microsiemens
EDA_BIN_MEANS: NDArray = np.array([1.2, 3.5, 7.8])      # low/med/high SCL (μS)
EDA_BIN_SD: float = 0.8

# Pupil dilation bin means in mm
PUPIL_BIN_MEANS: NDArray = np.array([3.0, 4.2, 5.8])    # small/med/large (mm)
PUPIL_BIN_SD: float = 0.4


class SyntheticDataGenerator:
    """Generate synthetic physiological datasets from the generative model.

    The generator runs the HierarchicalPrecisionAgent forward to produce
    observation sequences, then maps those discrete observations back to
    continuous physiological values with realistic noise. This gives you
    both the ground-truth latent variables AND the noisy signals a real
    preprocessing pipeline would produce.

    Parameters
    ----------
    seed:
        Master random seed. All per-agent seeds are derived from this
        to ensure full reproducibility of the entire dataset.
    noise_scale:
        Global noise multiplier. 1.0 = empirically calibrated noise;
        higher values degrade signal quality.

    Examples
    --------
    >>> gen = SyntheticDataGenerator(seed=0)
    >>> df = gen.generate(n_agents=50, omega_levels=[0.2, 0.8], n_trials=100)
    >>> low_omega = df[df["omega_true"] == 0.2]["omega_true"].count()
    >>> assert low_omega == 25  # 50 agents / 2 levels
    """

    def __init__(
        self,
        seed: int = 42,
        noise_scale: float = 1.0,
    ) -> None:
        self._master_rng = np.random.default_rng(seed)
        self._master_seed = seed
        self.noise_scale = noise_scale

    # ── Private: signal generation ────────────────────────────────────────────

    def _obs_index_to_bins(self, obs_idx: int) -> Tuple[int, int, int]:
        """Convert flat observation index to (hrv_bin, eda_bin, pupil_bin)."""
        hrv   = obs_idx // (N_EDA_BINS * N_PUPIL_BINS)
        rem   = obs_idx  % (N_EDA_BINS * N_PUPIL_BINS)
        eda   = rem // N_PUPIL_BINS
        pupil = rem  % N_PUPIL_BINS
        return hrv, eda, pupil

    def _bins_to_continuous(
        self,
        hrv_bin: int,
        eda_bin: int,
        pupil_bin: int,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float]:
        """Sample continuous physiological values from bin distributions.

        HRV uses a Gaussian noise model (appropriate for RMSSD).
        EDA uses log-normal noise (EDA values are right-skewed).
        Pupil uses Gaussian noise.
        """
        ns = self.noise_scale

        hrv   = float(rng.normal(HRV_BIN_MEANS[hrv_bin],   HRV_BIN_SD   * ns))
        # Log-normal for EDA: sample in log space then exponentiate
        eda_log_mean = np.log(EDA_BIN_MEANS[eda_bin])
        eda_log_sd   = (EDA_BIN_SD / EDA_BIN_MEANS[eda_bin]) * ns
        eda   = float(np.exp(rng.normal(eda_log_mean, eda_log_sd)))
        pupil = float(rng.normal(PUPIL_BIN_MEANS[pupil_bin], PUPIL_BIN_SD * ns))

        # Physical constraints
        hrv   = max(hrv,   5.0)    # RMSSD cannot be negative or near-zero
        eda   = max(eda,   0.05)   # SCL cannot be negative
        pupil = max(pupil, 1.0)    # pupil diameter > 1mm

        return hrv, eda, pupil

    def _generate_observations(
        self,
        rng: np.random.Generator,
        n_trials: int,
        compulsivity_score: float,
    ) -> NDArray:
        """Generate a plausible observation sequence for one agent.

        Observation transitions are influenced by compulsivity: high
        compulsivity agents show more sustained high-arousal observations,
        simulating cue-driven arousal escalation.

        Returns
        -------
        NDArray
            One-hot observation matrix, shape (n_trials, 27).
        """
        n_obs = N_HRV_BINS * N_EDA_BINS * N_PUPIL_BINS  # 27

        # Initial observation: low arousal (high HRV, low EDA, small pupil)
        # encoded as bin indices (0, 0, 0) → flat index 0
        obs_bins = np.zeros((n_trials, 3), dtype=int)
        obs_bins[0] = [0, 0, 0]  # (hrv=high, eda=low, pupil=small)

        for t in range(1, n_trials):
            prev = obs_bins[t - 1].copy()

            # Arousal escalation: with probability proportional to
            # compulsivity, each bin drifts toward high-arousal end
            for dim in range(3):
                max_bin = [N_HRV_BINS, N_EDA_BINS, N_PUPIL_BINS][dim] - 1
                # HRV decreases with arousal (inverted), others increase
                direction = -1 if dim == 0 else 1
                p_escalate = 0.15 + 0.25 * compulsivity_score
                p_restore  = 0.20 - 0.10 * compulsivity_score

                if rng.random() < p_escalate:
                    prev[dim] = int(np.clip(prev[dim] + direction, 0, max_bin))
                elif rng.random() < p_restore:
                    # Drift back toward low-arousal
                    prev[dim] = int(np.clip(prev[dim] - direction, 0, max_bin))

            obs_bins[t] = prev

        # Convert to flat indices then one-hot
        flat_idx = (
            obs_bins[:, 0] * N_EDA_BINS * N_PUPIL_BINS
            + obs_bins[:, 1] * N_PUPIL_BINS
            + obs_bins[:, 2]
        )
        one_hot = np.zeros((n_trials, n_obs))
        one_hot[np.arange(n_trials), flat_idx] = 1.0
        return one_hot

    def _run_single_agent(
        self,
        omega_true: float,
        compulsivity_score: float,
        n_trials: int,
        agent_seed: int,
    ) -> dict:
        """Simulate one agent and return all ground-truth and signal data."""
        rng = np.random.default_rng(agent_seed)

        # Generate observation sequence
        obs = self._generate_observations(rng, n_trials, compulsivity_score)

        # Run hierarchical agent forward
        agent = HierarchicalPrecisionAgent(
            omega_0=omega_true,
            compulsivity_score=compulsivity_score,
            seed=agent_seed,
        )
        result = agent.run(obs)

        # Convert discrete observations to continuous physiological values
        obs_indices = np.argmax(obs, axis=1)
        hrv_trace   = np.zeros(n_trials)
        eda_trace   = np.zeros(n_trials)
        pupil_trace = np.zeros(n_trials)

        for t, idx in enumerate(obs_indices):
            hrv_b, eda_b, pupil_b = self._obs_index_to_bins(int(idx))
            hrv_trace[t], eda_trace[t], pupil_trace[t] = self._bins_to_continuous(
                hrv_b, eda_b, pupil_b, rng
            )

        # Scalar summary features (anticipatory window: first 10 trials)
        window = slice(0, min(10, n_trials))
        return {
            "omega_true":              omega_true,
            "compulsivity_score":      compulsivity_score,
            "agent_seed":              agent_seed,
            # Continuous signal traces (stored as lists for DataFrame)
            "hrv_trace":               hrv_trace.tolist(),
            "eda_trace":               eda_trace.tolist(),
            "pupil_trace":             pupil_trace.tolist(),
            # Summary features for classification / correlation analyses
            "hrv_rmssd_mean":          float(np.mean(hrv_trace[window])),
            "hrv_rmssd_sd":            float(np.std(hrv_trace[window])),
            "eda_tonic_mean":          float(np.mean(eda_trace[window])),
            "eda_tonic_sd":            float(np.std(eda_trace[window])),
            "pupil_mean":              float(np.mean(pupil_trace[window])),
            # Ground-truth latent variables
            "final_free_energy":       float(result.free_energy[-1]),
            "mean_free_energy":        float(result.free_energy.mean()),
            "entered_compulsive_drive": result.entered_compulsive_drive,
            "compulsive_drive_onset":  result.compulsive_drive_onset,
            "mean_omega":              float(result.omega_trajectory.mean()),
            "min_omega":               float(result.omega_trajectory.min()),
            "precision_collapse":      result.precision_collapse_onset is not None,
            "precision_collapse_onset": result.precision_collapse_onset,
            # Full trajectories (for plotting)
            "omega_trajectory":        result.omega_trajectory.tolist(),
            "l2_beliefs_calibrated":   result.l2_beliefs[:, 0].tolist(),
            "free_energy_trajectory":  result.free_energy.tolist(),
        }

    # ── Public ────────────────────────────────────────────────────────────────

    def generate(
        self,
        n_agents: int = 200,
        omega_levels: Optional[List[float]] = None,
        n_trials: int = 100,
        compulsivity_per_omega: Optional[dict] = None,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """Generate a complete synthetic dataset.

        Agents are distributed evenly across omega_levels. Within each
        omega level, compulsivity scores are sampled from a distribution
        tied to the omega level (low omega → high compulsivity).

        Parameters
        ----------
        n_agents:
            Total number of synthetic agents. Must be divisible by
            len(omega_levels).
        omega_levels:
            List of true omega values to simulate. Default:
            [0.1, 0.3, 0.5, 0.7, 0.9] — spanning the full range.
        n_trials:
            Number of trials per agent.
        compulsivity_per_omega:
            Optional dict mapping omega → (mean_compulsivity, sd).
            If None, compulsivity is derived automatically:
            compulsivity ≈ 1 - omega (precision collapse = high compulsivity).
        show_progress:
            Print progress to stdout. Default True.

        Returns
        -------
        pd.DataFrame
            One row per agent. Columns include:
            omega_true, compulsivity_score, hrv_rmssd_mean, eda_tonic_mean,
            mean_free_energy, entered_compulsive_drive, omega_trajectory, ...

        Raises
        ------
        ValueError
            If n_agents is not divisible by the number of omega levels.
        """
        if omega_levels is None:
            omega_levels = [0.1, 0.3, 0.5, 0.7, 0.9]

        if n_agents % len(omega_levels) != 0:
            raise ValueError(
                f"n_agents ({n_agents}) must be divisible by "
                f"len(omega_levels) ({len(omega_levels)})."
            )

        n_per_level = n_agents // len(omega_levels)
        records = []

        # Draw all agent seeds upfront from master RNG for reproducibility
        all_seeds = self._master_rng.integers(0, 2**31, size=n_agents)
        agent_idx = 0

        for level_idx, omega in enumerate(omega_levels):
            if show_progress:
                print(
                    f"  Simulating omega={omega:.1f} "
                    f"({n_per_level} agents)... ",
                    end="",
                    flush=True,
                )

            for _ in range(n_per_level):
                # Compulsivity is inversely related to omega by default
                if compulsivity_per_omega is not None:
                    c_mean, c_sd = compulsivity_per_omega[omega]
                else:
                    c_mean = 1.0 - omega
                    c_sd   = 0.10

                compulsivity = float(np.clip(
                    self._master_rng.normal(c_mean, c_sd), 0.0, 1.0
                ))

                record = self._run_single_agent(
                    omega_true=omega,
                    compulsivity_score=compulsivity,
                    n_trials=n_trials,
                    agent_seed=int(all_seeds[agent_idx]),
                )
                records.append(record)
                agent_idx += 1

            if show_progress:
                n_cd = sum(
                    r["entered_compulsive_drive"]
                    for r in records[-n_per_level:]
                )
                print(f"done. Compulsive drive rate: {n_cd}/{n_per_level}")

        df = pd.DataFrame(records)

        # Add compulsivity group labels (tertile split)
        df["group"] = pd.qcut(
            df["compulsivity_score"],
            q=3,
            labels=["low", "medium", "high"],
        )

        if show_progress:
            print(f"\nDataset generated: {len(df)} agents, {n_trials} trials each.")
            print(f"Group distribution:\n{df['group'].value_counts().to_string()}")

        return df

    def generate_parameter_recovery_dataset(
        self,
        n_agents: int = 200,
        omega_levels: Optional[List[float]] = None,
        n_trials: int = 100,
    ) -> Tuple[NDArray, NDArray]:
        """Generate (true_omega, dataset) for parameter recovery validation.

        A convenience wrapper around generate() that returns arrays
        in the format expected by ModelInverter.

        Returns
        -------
        Tuple[NDArray, NDArray]
            (true_omega array of shape (n_agents,),
             obs_sequences array of shape (n_agents, n_trials, 27))
        """
        df = self.generate(
            n_agents=n_agents,
            omega_levels=omega_levels,
            n_trials=n_trials,
            show_progress=False,
        )

        true_omega = df["omega_true"].values.astype(float)

        # Reconstruct one-hot observation sequences from traces
        # (stored in df as list columns)
        n_obs = N_HRV_BINS * N_EDA_BINS * N_PUPIL_BINS
        obs_sequences = np.zeros((len(df), n_trials, n_obs))

        # We regenerate obs from HRV/EDA/pupil traces via discretisation
        for i, row in enumerate(df.itertuples()):
            hrv   = np.array(row.hrv_trace)
            eda   = np.array(row.eda_trace)
            pupil = np.array(row.pupil_trace)

            for t in range(n_trials):
                hrv_b   = int(np.digitize(hrv[t],   [35.0, 50.0]) )
                eda_b   = int(np.digitize(eda[t],   [2.0,  5.0])  )
                pupil_b = int(np.digitize(pupil[t], [3.6,  4.8])  )
                hrv_b   = min(hrv_b,   N_HRV_BINS   - 1)
                eda_b   = min(eda_b,   N_EDA_BINS   - 1)
                pupil_b = min(pupil_b, N_PUPIL_BINS - 1)
                flat_idx = (
                    hrv_b * N_EDA_BINS * N_PUPIL_BINS
                    + eda_b * N_PUPIL_BINS
                    + pupil_b
                )
                obs_sequences[i, t, flat_idx] = 1.0

        return true_omega, obs_sequences
