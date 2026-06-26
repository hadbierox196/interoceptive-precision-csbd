"""
interoceptive_precision.simulation.interventions
=================================================

In-silico intervention simulator.

Models three mechanistically distinct classes of precision-restoring
intervention as perturbations to the hierarchical generative model,
and sweeps their efficacy across timing points and compulsivity levels.

Intervention types
------------------
PERIPHERAL_DAMPENING
    Reduces observation noise, increasing the signal-to-noise ratio of
    interoceptive inputs without directly targeting the precision parameter.
    Maps onto: beta-blockers, HRV biofeedback.

TOPDOWN_RECALIBRATION
    Resets Level 2 beliefs toward the calibrated state at a specified
    timepoint. This directly restores the top-down precision gain signal.
    Maps onto: tDCS over right anterior insula, mindfulness-based
    interoceptive training.

PRIOR_FLATTENING
    Reduces preference weights in the C matrix, weakening the prior
    pull toward high-arousal states.
    Maps onto: SSRIs, CBT targeting maladaptive preference structures.

Output
------
A 3-D array (n_intervention_types × n_timing_points × n_agents) of
avoidance rates, summarised as the proportion of agents that did NOT
enter the compulsive drive state by the end of the trial sequence.

Usage
-----
>>> from interoceptive_precision.simulation.interventions import InterventionSimulator
>>> sim = InterventionSimulator(n_agents=200, seed=42)
>>> results = sim.run_sweep(
...     timing_points=[1, 5, 10, 20, 40],
...     compulsivity_score=0.8,
... )
>>> print(results.avoidance_rates)   # shape (3, 5)
>>> results.plot_heatmap()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from interoceptive_precision.agents.hierarchical import HierarchicalPrecisionAgent
from interoceptive_precision.agents.matrices import (
    build_likelihood_matrix,
    build_preference_matrix,
)


class InterventionType(str, Enum):
    """Supported intervention types."""
    PERIPHERAL_DAMPENING    = "peripheral_dampening"
    TOPDOWN_RECALIBRATION   = "topdown_recalibration"
    PRIOR_FLATTENING        = "prior_flattening"


@dataclass
class SweepResults:
    """Results from a full intervention timing sweep.

    Attributes
    ----------
    avoidance_rates:
        Proportion of agents avoiding compulsive drive entry per cell.
        Shape (n_intervention_types, n_timing_points).
    intervention_types:
        Ordered list of intervention type labels (str).
    timing_points:
        Ordered list of timing points (int, trial indices).
    compulsivity_score:
        Compulsivity score used for the sweep.
    n_agents:
        Number of agents per cell.
    raw_counts:
        Raw avoidance counts (numerator for rates).
        Shape (n_intervention_types, n_timing_points).
    optimal:
        Dict mapping each intervention type to its optimal timing point
        and peak avoidance rate.
    """
    avoidance_rates:    NDArray
    intervention_types: List[str]
    timing_points:      List[int]
    compulsivity_score: float
    n_agents:           int
    raw_counts:         NDArray
    optimal:            dict = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Return avoidance rates as a tidy DataFrame."""
        rows = []
        for i, itype in enumerate(self.intervention_types):
            for j, t in enumerate(self.timing_points):
                rows.append({
                    "intervention":   itype,
                    "timing":         t,
                    "avoidance_rate": self.avoidance_rates[i, j],
                    "n_avoided":      int(self.raw_counts[i, j]),
                    "n_agents":       self.n_agents,
                })
        return pd.DataFrame(rows)

    def to_heatmap_array(self) -> NDArray:
        """Return avoidance rates × 100 as percentage array for plotting."""
        return self.avoidance_rates * 100.0


class InterventionSimulator:
    """Simulate precision-restoring interventions at varying timing points.

    Each cell of the sweep corresponds to:
        - One intervention type
        - One timing point (trial index at which intervention is applied)
        - n_agents independent simulations

    For each agent, the simulation runs normally until the timing point,
    applies the intervention as a model perturbation, then continues to
    the end. The outcome is whether the agent avoided the compulsive
    drive state.

    Parameters
    ----------
    n_agents:
        Number of agents per cell. 200 is sufficient for stable
        percentage estimates (SE ≈ ±3.5% at 50% avoidance rate).
    n_trials:
        Number of trials per agent. Default 60.
    omega_0:
        Baseline precision for all agents. Use a value consistent with
        the high-compulsivity group mean from your fitted results.
    seed:
        Master random seed.
    """

    #: Avoidance threshold used to define "success" in optimal window detection
    SUCCESS_THRESHOLD: float = 0.80

    def __init__(
        self,
        n_agents: int = 200,
        n_trials: int = 60,
        omega_0: float = 0.6,
        seed: int = 42,
    ) -> None:
        self.n_agents = n_agents
        self.n_trials = n_trials
        self.omega_0  = omega_0
        self._rng     = np.random.default_rng(seed)
        self._master_seed = seed

    # ── Private: intervention implementations ─────────────────────────────────

    def _apply_peripheral_dampening(
        self,
        agent: HierarchicalPrecisionAgent,
        dampening_factor: float = 0.5,
    ) -> None:
        """Reduce observation noise by increasing effective omega.

        Peripheral dampening does not directly change omega_0 or the
        Level 2 beliefs — it improves the signal arriving at the system,
        which we model as a temporary boost to the precision at Level 1.
        """
        # Clamp so we do not exceed 1.0
        agent.omega_0 = float(np.clip(agent.omega_0 * (1.0 + dampening_factor), 0.01, 1.0))

    def _apply_topdown_recalibration(
        self,
        agent: HierarchicalPrecisionAgent,
        recalibration_strength: float = 0.85,
    ) -> NDArray:
        """Return a reset Level 2 belief biased toward calibrated state.

        This is applied mid-run: at the timing point, we replace the
        agent's current L2 beliefs with a strongly calibrated prior,
        simulating a top-down correction of the miscalibrated state.

        Returns
        -------
        NDArray
            New L2 beliefs, shape (2,): [p_calibrated, p_miscalibrated].
        """
        return np.array([recalibration_strength, 1.0 - recalibration_strength])

    def _apply_prior_flattening(
        self,
        agent: HierarchicalPrecisionAgent,
        flatten_factor: float = 0.4,
    ) -> None:
        """Reduce preference weight for high-arousal observations.

        Modifies the agent's Level 1 C matrix by scaling down
        compulsivity-driven preferences, weakening the attractor pull.
        """
        new_compulsivity = agent.compulsivity_score * (1.0 - flatten_factor)
        agent._l1.config.compulsivity_score = new_compulsivity
        agent._l1.C = build_preference_matrix(new_compulsivity)

    def _run_single_agent_with_intervention(
        self,
        intervention: InterventionType,
        timing: int,
        compulsivity_score: float,
        agent_seed: int,
    ) -> bool:
        """Run one agent, apply intervention at *timing*, return avoidance.

        Returns
        -------
        bool
            True if agent did NOT enter compulsive drive state.
        """
        rng = np.random.default_rng(agent_seed)
        n_obs = 27

        # Generate observation sequence
        obs = np.zeros((self.n_trials, n_obs))
        # Simple cue-escalation observation sequence
        for t in range(self.n_trials):
            arousal = min(int(t / self.n_trials * 2 * compulsivity_score), 2)
            hrv_b   = min(arousal, 2)
            eda_b   = min(arousal, 2)
            pupil_b = min(arousal, 2)
            flat    = hrv_b * 9 + eda_b * 3 + pupil_b
            # Add noise
            if rng.random() < 0.2:
                flat = int(rng.integers(0, n_obs))
            obs[t, flat] = 1.0

        # Split observations at timing point
        obs_pre  = obs[:timing]
        obs_post = obs[timing:]

        # Phase 1: run up to timing point with no intervention
        agent = HierarchicalPrecisionAgent(
            omega_0=self.omega_0,
            compulsivity_score=compulsivity_score,
            seed=agent_seed,
        )

        if timing > 0:
            pre_result = agent.run(obs_pre)
            if pre_result.entered_compulsive_drive:
                # Already in compulsive drive before intervention — count as failure
                return False
            # Carry forward state
            l1_beliefs = pre_result.beliefs[-1]
            l2_beliefs = pre_result.l2_beliefs[-1]
        else:
            l1_beliefs = None
            l2_beliefs = None

        # Phase 2: apply intervention
        if intervention == InterventionType.PERIPHERAL_DAMPENING:
            self._apply_peripheral_dampening(agent)
            reset_l2 = l2_beliefs

        elif intervention == InterventionType.TOPDOWN_RECALIBRATION:
            reset_l2 = self._apply_topdown_recalibration(agent)

        elif intervention == InterventionType.PRIOR_FLATTENING:
            self._apply_prior_flattening(agent)
            reset_l2 = l2_beliefs

        else:
            raise ValueError(f"Unknown intervention type: {intervention}")

        # Phase 3: continue run post-intervention
        if len(obs_post) == 0:
            return True  # no trials left; trivially avoided

        post_result = agent.run(
            obs_post,
            initial_l1_beliefs=l1_beliefs,
            initial_l2_beliefs=reset_l2,
        )

        return not post_result.entered_compulsive_drive

    # ── Public ────────────────────────────────────────────────────────────────

    def run_sweep(
        self,
        timing_points: Optional[List[int]] = None,
        compulsivity_score: float = 0.8,
        intervention_types: Optional[List[InterventionType]] = None,
        show_progress: bool = True,
    ) -> SweepResults:
        """Run the full intervention × timing sweep.

        Parameters
        ----------
        timing_points:
            Trial indices at which to apply intervention.
            Default: [1, 5, 10, 20, 40].
        compulsivity_score:
            Compulsivity score for all agents. Set to high-compulsivity
            group mean to model the clinical target population.
        intervention_types:
            List of InterventionType values to include. Default: all three.
        show_progress:
            Print progress. Default True.

        Returns
        -------
        SweepResults
            Full results with avoidance rates, optimal windows, and
            a to_dataframe() method for downstream analysis.
        """
        if timing_points is None:
            timing_points = [1, 5, 10, 20, 40]
        if intervention_types is None:
            intervention_types = list(InterventionType)

        n_types   = len(intervention_types)
        n_timings = len(timing_points)

        avoidance_counts = np.zeros((n_types, n_timings), dtype=int)

        # Draw all agent seeds upfront
        all_seeds = self._rng.integers(0, 2**31, size=self.n_agents)

        for i, itype in enumerate(intervention_types):
            for j, timing in enumerate(timing_points):
                if show_progress:
                    print(
                        f"  {itype.value} @ t={timing:2d} ...",
                        end=" ", flush=True,
                    )

                avoided = 0
                for k in range(self.n_agents):
                    if self._run_single_agent_with_intervention(
                        intervention=itype,
                        timing=timing,
                        compulsivity_score=compulsivity_score,
                        agent_seed=int(all_seeds[k]),
                    ):
                        avoided += 1

                avoidance_counts[i, j] = avoided
                if show_progress:
                    rate = avoided / self.n_agents
                    print(f"{rate:.0%} avoidance")

        avoidance_rates = avoidance_counts / self.n_agents

        # Compute optimal windows
        optimal = {}
        for i, itype in enumerate(intervention_types):
            rates = avoidance_rates[i]
            best_j   = int(np.argmax(rates))
            # Latest timing point still above threshold
            passing  = [timing_points[j] for j, r in enumerate(rates)
                        if r >= self.SUCCESS_THRESHOLD]
            optimal[itype.value] = {
                "peak_avoidance":          float(rates[best_j]),
                "best_timing":             timing_points[best_j],
                "latest_timing_above_80pct": max(passing) if passing else None,
            }

        return SweepResults(
            avoidance_rates=avoidance_rates,
            intervention_types=[t.value for t in intervention_types],
            timing_points=timing_points,
            compulsivity_score=compulsivity_score,
            n_agents=self.n_agents,
            raw_counts=avoidance_counts,
            optimal=optimal,
        )
