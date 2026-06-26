"""
interoceptive_precision.inference.inverter
==========================================

Variational Laplace model inversion for recovering the interoceptive
precision parameter omega from physiological observation sequences.

This module implements the fitting procedure that converts the generative
model into a measurement tool: given a sequence of physiological
observations from one participant, it recovers the single free parameter
omega that best explains those observations under the hierarchical model.

The fitting objective is the variational free energy — the agent's total
free energy summed across all trials. Minimising this with respect to
omega is equivalent to maximising the (approximate) log model evidence,
which is the standard approach in computational psychiatry [1].

Algorithm
---------
    For each participant i:
        omega_hat_i = argmin_{omega in [0.01, 1.0]} F(observations_i, omega)

where F is the sum of per-trial variational free energies from a full
HierarchicalPrecisionAgent forward pass.

Multiple random restarts (default 5) guard against local minima in the
free energy landscape.

Usage
-----
>>> from interoceptive_precision.inference.inverter import ModelInverter
>>> inverter = ModelInverter(n_restarts=5)
>>> result = inverter.fit_agent(observations=obs_sequence)
>>> print(f"Recovered omega: {result.omega_hat:.4f}")
>>> print(f"Converged: {result.converged}")

>>> # Fit all agents in a dataset
>>> results_df = inverter.fit_dataset(obs_sequences, compulsivity_scores)

References
----------
[1] Friston, K. J., et al. (2007). Variational free energy and the
    Laplace approximation. NeuroImage, 34(1), 220-234.

[2] Mathys, C., et al. (2011). A Bayesian foundation for individual
    learning under uncertainty. Frontiers in Human Neuroscience, 5, 39.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize, OptimizeResult

from interoceptive_precision.agents.hierarchical import HierarchicalPrecisionAgent


# ── Result containers ─────────────────────────────────────────────────────────

@dataclass
class SingleAgentFitResult:
    """Result of fitting the model to one agent's observation sequence.

    Attributes
    ----------
    omega_hat:
        Recovered precision parameter in [0.01, 1.0].
    log_evidence:
        Negative free energy at convergence (higher = better fit).
        Used as the log model evidence for Bayesian Model Selection.
    converged:
        True if at least (n_restarts // 2 + 1) restarts converged to
        within tolerance of the best solution.
    n_restarts_converged:
        Number of restarts that converged to near the best solution.
    best_restart_seed:
        Initial omega value that produced the best fit.
    free_energy_at_convergence:
        Raw free energy value (lower = better). Negated to get log_evidence.
    """
    omega_hat: float
    log_evidence: float
    converged: bool
    n_restarts_converged: int
    best_restart_seed: float
    free_energy_at_convergence: float


@dataclass
class DatasetFitResults:
    """Results from fitting the model to all agents in a dataset.

    Attributes
    ----------
    df:
        DataFrame with one row per agent. Columns: omega_hat,
        log_evidence, converged, compulsivity_score, group.
    n_excluded:
        Number of agents excluded due to non-convergence.
    convergence_rate:
        Fraction of agents with converged fits.
    """
    df: pd.DataFrame
    n_excluded: int
    convergence_rate: float


class ModelInverter:
    """Fit the hierarchical model to observation sequences via free energy
    minimisation.

    The inverter treats the HierarchicalPrecisionAgent as a black-box
    function from omega → free energy, and uses L-BFGS-B (a bounded
    quasi-Newton method) to find the omega that minimises free energy
    for each agent's observation sequence.

    Parameters
    ----------
    n_restarts:
        Number of random restarts for the optimisation. More restarts
        reduce the risk of local minima but increase compute time.
        Default 5 is sufficient for a unimodal free energy landscape;
        increase to 10 if recovery plots show bimodal recovered distributions.
    omega_bounds:
        (lower, upper) bounds on omega. Do not set lower to 0 — the
        free energy is ill-defined at exact zero.
    convergence_tolerance:
        Two restarts are considered to have converged to the same
        solution if |omega_1 - omega_2| < convergence_tolerance.
    l2_timescale:
        Passed to HierarchicalPrecisionAgent. Controls how slowly
        Level 2 updates. Keep consistent with what was used in generate().
    seed:
        Random seed for restart initialisation.

    Examples
    --------
    >>> import numpy as np
    >>> from interoceptive_precision.inference.inverter import ModelInverter
    >>> from interoceptive_precision.simulation.generator import SyntheticDataGenerator
    >>>
    >>> gen = SyntheticDataGenerator(seed=0)
    >>> true_omega, obs = gen.generate_parameter_recovery_dataset(
    ...     n_agents=20, omega_levels=[0.2, 0.5, 0.8], n_trials=50
    ... )
    >>> inverter = ModelInverter(n_restarts=3, seed=0)
    >>> results = inverter.fit_dataset(obs, compulsivity_scores=1.0 - true_omega)
    >>> print(results.convergence_rate)
    >>> import matplotlib.pyplot as plt
    >>> plt.scatter(true_omega, results.df["omega_hat"])
    >>> plt.plot([0, 1], [0, 1], "k--")
    >>> plt.xlabel("True omega"); plt.ylabel("Recovered omega")
    >>> plt.show()
    """

    OMEGA_LOWER: float = 0.01
    OMEGA_UPPER: float = 1.00

    def __init__(
        self,
        n_restarts: int = 5,
        omega_bounds: Tuple[float, float] = (0.01, 1.00),
        convergence_tolerance: float = 0.05,
        l2_timescale: int = 5,
        seed: int = 0,
    ) -> None:
        self.n_restarts = n_restarts
        self.omega_bounds = omega_bounds
        self.convergence_tolerance = convergence_tolerance
        self.l2_timescale = l2_timescale
        self._rng = np.random.default_rng(seed)

    # ── Private ───────────────────────────────────────────────────────────────

    def _objective(
        self,
        omega_arr: NDArray,
        observations: NDArray,
        compulsivity_score: float,
    ) -> float:
        """Objective function: total variational free energy.

        Runs the agent forward and sums free energy across all trials.
        This is the quantity minimised by L-BFGS-B.

        Parameters
        ----------
        omega_arr:
            1-D array containing a single float (scipy convention).
        observations:
            One-hot observation sequence, shape (n_trials, n_obs).
        compulsivity_score:
            Fixed for the inversion; only omega is free.

        Returns
        -------
        float
            Total free energy (scalar). Lower = better fit to data.
        """
        omega = float(np.clip(omega_arr[0], self.OMEGA_LOWER, self.OMEGA_UPPER))
        agent = HierarchicalPrecisionAgent(
            omega_0=omega,
            compulsivity_score=compulsivity_score,
            l2_timescale=self.l2_timescale,
        )
        result = agent.run(observations)
        total_fe = float(result.free_energy.sum())
        return total_fe

    def _run_single_restart(
        self,
        omega_init: float,
        observations: NDArray,
        compulsivity_score: float,
    ) -> OptimizeResult:
        """Run one L-BFGS-B optimisation from a given starting point."""
        return minimize(
            fun=self._objective,
            x0=np.array([omega_init]),
            args=(observations, compulsivity_score),
            method="L-BFGS-B",
            bounds=[self.omega_bounds],
            options={
                "ftol": 1e-9,
                "gtol": 1e-6,
                "maxiter": 200,
            },
        )

    # ── Public ────────────────────────────────────────────────────────────────

    def fit_agent(
        self,
        observations: NDArray,
        compulsivity_score: float = 0.5,
        omega_init: Optional[float] = None,
    ) -> SingleAgentFitResult:
        """Fit the model to one agent's observation sequence.

        Parameters
        ----------
        observations:
            One-hot observation sequence, shape (n_trials, n_obs=27).
        compulsivity_score:
            Held fixed during inversion. Should be the participant's
            normalised CSBI score if fitting real data.
        omega_init:
            Single starting point. If None, n_restarts random starting
            points are drawn uniformly from omega_bounds.

        Returns
        -------
        SingleAgentFitResult
            Contains omega_hat, log_evidence, convergence info.
        """
        if omega_init is not None:
            init_values = [omega_init] * self.n_restarts
        else:
            init_values = list(
                self._rng.uniform(
                    self.omega_bounds[0],
                    self.omega_bounds[1],
                    size=self.n_restarts,
                )
            )

        results: List[OptimizeResult] = []
        for init in init_values:
            opt = self._run_single_restart(init, observations, compulsivity_score)
            results.append(opt)

        # Best result = lowest free energy across restarts
        best = min(results, key=lambda r: r.fun)
        best_omega = float(np.clip(best.x[0], self.OMEGA_LOWER, self.OMEGA_UPPER))

        # Count restarts that converged to near the best solution
        n_converged = sum(
            abs(float(r.x[0]) - best_omega) < self.convergence_tolerance
            for r in results
        )

        # Convention: converged if majority of restarts agree
        converged = n_converged >= (self.n_restarts // 2 + 1)

        return SingleAgentFitResult(
            omega_hat=best_omega,
            log_evidence=-float(best.fun),   # negate FE → log evidence
            converged=converged,
            n_restarts_converged=n_converged,
            best_restart_seed=init_values[results.index(best)],
            free_energy_at_convergence=float(best.fun),
        )

    def fit_dataset(
        self,
        obs_sequences: NDArray,
        compulsivity_scores: NDArray,
        groups: Optional[NDArray] = None,
        exclude_non_converged: bool = False,
        show_progress: bool = True,
    ) -> DatasetFitResults:
        """Fit the model to all agents in a dataset.

        Parameters
        ----------
        obs_sequences:
            Array of shape (n_agents, n_trials, n_obs=27).
        compulsivity_scores:
            Array of shape (n_agents,). Normalised [0, 1] severity scores.
        groups:
            Optional array of shape (n_agents,) with group labels
            ("low", "medium", "high"). If None, derived from tertile split.
        exclude_non_converged:
            If True, rows with converged=False are dropped from the
            returned DataFrame. Default False (flag but keep).
        show_progress:
            Print progress. Default True.

        Returns
        -------
        DatasetFitResults
            DataFrame plus summary statistics.
        """
        n_agents = obs_sequences.shape[0]
        records = []

        for i in range(n_agents):
            if show_progress and (i % 10 == 0):
                print(f"  Fitting agent {i+1}/{n_agents}...", end="\r", flush=True)

            fit = self.fit_agent(
                observations=obs_sequences[i],
                compulsivity_score=float(compulsivity_scores[i]),
            )
            records.append({
                "agent_idx":           i,
                "omega_hat":           fit.omega_hat,
                "log_evidence":        fit.log_evidence,
                "converged":           fit.converged,
                "n_restarts_converged": fit.n_restarts_converged,
                "compulsivity_score":  float(compulsivity_scores[i]),
                "free_energy":         fit.free_energy_at_convergence,
            })

        if show_progress:
            print(f"\n  Done. Fitted {n_agents} agents.")

        df = pd.DataFrame(records)

        # Group labels
        if groups is not None:
            df["group"] = groups
        else:
            df["group"] = pd.qcut(
                df["compulsivity_score"],
                q=3,
                labels=["low", "medium", "high"],
            )

        n_excluded = int((~df["converged"]).sum())
        if exclude_non_converged:
            df = df[df["converged"]].reset_index(drop=True)

        convergence_rate = float(df["converged"].mean())

        if show_progress:
            print(f"  Convergence rate: {convergence_rate:.1%}")
            print(f"  Non-converged agents: {n_excluded}")

        return DatasetFitResults(
            df=df,
            n_excluded=n_excluded,
            convergence_rate=convergence_rate,
        )
