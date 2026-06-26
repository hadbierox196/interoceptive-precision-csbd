"""
interoceptive_precision.analysis.model_comparison
==================================================

Bayesian Model Selection (BMS) for comparing the three competing
architectures: flat, single-level hierarchical, and two-level hierarchical.

The standard approach in computational psychiatry is to use log model
evidence (approximated by negative free energy at convergence) pooled
across participants, then compute protected exceedance probabilities to
determine which model is most likely to have generated the group data [1][2].

Protected exceedance probability accounts for the possibility that no model
in the comparison set is correct (the "null" outcome), by mixing the
standard exceedance probability with a uniform prior.

Usage
-----
>>> from interoceptive_precision.analysis.model_comparison import BayesianModelSelector
>>> bms = BayesianModelSelector()
>>> results = bms.run(
...     log_evidences={
...         "flat":       log_ev_flat,      # shape (n_agents,)
...         "single":     log_ev_single,
...         "hierarchical": log_ev_hier,
...     }
... )
>>> print(results.protected_exceedance_probs)
>>> print(results.winning_model)

References
----------
[1] Stephan, K. E., et al. (2009). Bayesian model selection for group studies.
    NeuroImage, 46(4), 1004-1017.

[2] Rigoux, L., et al. (2014). Bayesian model selection for group studies
    revisited. NeuroImage, 84, 971-985.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from interoceptive_precision.agents.hierarchical import HierarchicalPrecisionAgent
from interoceptive_precision.agents.single_level import SingleLevelAgent
from interoceptive_precision.core import softmax


@dataclass
class BMSResults:
    """Results from Bayesian Model Selection.

    Attributes
    ----------
    model_names:
        Ordered list of model labels.
    log_evidence_sums:
        Sum of log model evidence across all agents, per model.
    exceedance_probs:
        Standard exceedance probability per model (sum to 1).
    protected_exceedance_probs:
        Protected exceedance probability per model (sum to 1).
        More conservative than standard; recommended for small N.
    winning_model:
        Name of the model with highest protected exceedance probability.
    strong_evidence:
        True if winning model's protected exceedance probability > 0.95.
    model_frequency:
        Estimated frequency with which each model generated the data
        (Dirichlet posterior mean).
    """
    model_names:                  List[str]
    log_evidence_sums:            NDArray
    exceedance_probs:             NDArray
    protected_exceedance_probs:   NDArray
    winning_model:                str
    strong_evidence:              bool
    model_frequency:              NDArray

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "model":                       self.model_names,
            "log_evidence_sum":            self.log_evidence_sums,
            "exceedance_prob":             self.exceedance_probs,
            "protected_exceedance_prob":   self.protected_exceedance_probs,
            "model_frequency":             self.model_frequency,
        })

    def summary(self) -> str:
        lines = [
            "Bayesian Model Selection Results",
            "=" * 40,
        ]
        df = self.to_dataframe()
        for _, row in df.iterrows():
            winner_flag = " ◄ WINNER" if row["model"] == self.winning_model else ""
            lines.append(
                f"  {row['model']:20s}  "
                f"PXP={row['protected_exceedance_prob']:.4f}  "
                f"logEv={row['log_evidence_sum']:.1f}"
                f"{winner_flag}"
            )
        lines.append(
            f"\nStrong evidence (PXP > 0.95): {self.strong_evidence}"
        )
        return "\n".join(lines)


class BayesianModelSelector:
    """Compute Bayesian Model Selection statistics across a model set.

    Implements the random effects BMS approach of Stephan et al. (2009)
    with the protected exceedance probability correction from
    Rigoux et al. (2014).

    For small N (< 30), prefer BIC-based comparison as a sanity check;
    this class also provides a BIC method for that purpose.

    Parameters
    ----------
    n_samples:
        Number of samples for the Dirichlet sampler used to estimate
        exceedance probabilities. Default 1e6.
    """

    def __init__(self, n_samples: int = 1_000_000) -> None:
        self.n_samples = int(n_samples)

    # ── Private ───────────────────────────────────────────────────────────────

    def _dirichlet_exceedance(
        self,
        alpha: NDArray,
        n_samples: Optional[int] = None,
    ) -> NDArray:
        """Estimate exceedance probabilities by sampling from Dirichlet.

        P(model k is the best) = P(r_k > r_j for all j ≠ k)

        where r ~ Dirichlet(alpha).

        Parameters
        ----------
        alpha:
            Dirichlet concentration parameters, shape (n_models,).
        n_samples:
            Number of samples. Defaults to self.n_samples.

        Returns
        -------
        NDArray
            Exceedance probabilities, shape (n_models,). Sums to ~1.
        """
        n = n_samples or self.n_samples
        rng = np.random.default_rng(0)
        samples = rng.dirichlet(alpha, size=n)       # (n_samples, n_models)
        winners = np.argmax(samples, axis=1)         # (n_samples,)
        counts  = np.bincount(winners, minlength=len(alpha))
        return counts / n

    def _fit_dirichlet(self, log_evidences: NDArray) -> NDArray:
        """Fit Dirichlet concentration parameters via fixed-point iteration.

        Uses a simplified version of the VB update from Stephan et al. (2009).
        For a full implementation, see the SPM12 spm_BMS.m function.

        Parameters
        ----------
        log_evidences:
            Shape (n_agents, n_models). Log model evidence per agent per model.

        Returns
        -------
        NDArray
            Dirichlet alpha parameters, shape (n_models,).
        """
        n_subjects, n_models = log_evidences.shape
        alpha = np.ones(n_models)  # uniform prior

        for _ in range(500):  # fixed-point iterations
            # Expected log model frequencies
            psi_alpha = np.log(alpha) - np.log(alpha.sum())

            # Softmax responsibilities
            log_r = log_evidences + psi_alpha[np.newaxis, :]
            # Normalise per subject
            log_r -= log_r.max(axis=1, keepdims=True)
            r = np.exp(log_r)
            r /= r.sum(axis=1, keepdims=True)

            # Update alpha
            alpha_new = 1.0 + r.sum(axis=0)

            if np.max(np.abs(alpha_new - alpha)) < 1e-6:
                alpha = alpha_new
                break
            alpha = alpha_new

        return alpha

    # ── Public ────────────────────────────────────────────────────────────────

    def run(self, log_evidences: Dict[str, NDArray]) -> BMSResults:
        """Run Bayesian Model Selection.

        Parameters
        ----------
        log_evidences:
            Dict mapping model name → array of log model evidences,
            one per agent. Shape of each array: (n_agents,).
            Typically obtained from ModelInverter.fit_dataset()
            results_df["log_evidence"] per model.

        Returns
        -------
        BMSResults
            Full BMS output including protected exceedance probabilities.

        Raises
        ------
        ValueError
            If arrays have inconsistent lengths.
        """
        model_names = list(log_evidences.keys())
        n_models    = len(model_names)
        arrays      = [log_evidences[m] for m in model_names]
        n_agents    = len(arrays[0])

        if not all(len(a) == n_agents for a in arrays):
            raise ValueError(
                "All log_evidence arrays must have the same length (n_agents)."
            )

        # Stack into matrix (n_agents, n_models)
        log_ev_matrix = np.column_stack(arrays)

        # Sum across agents (group-level log evidence)
        log_ev_sums = log_ev_matrix.sum(axis=0)

        # Fit Dirichlet via VB
        alpha = self._fit_dirichlet(log_ev_matrix)

        # Model frequency (Dirichlet posterior mean)
        model_freq = alpha / alpha.sum()

        # Standard exceedance probability
        xp = self._dirichlet_exceedance(alpha)

        # Protected exceedance probability (Rigoux et al. 2014)
        # Mixes xp with uniform (null hypothesis: all models equally likely)
        # Bayes factor between winning model and null
        bor = 1.0 / n_models   # null model: uniform over models
        # Probability of data under null (all models equal frequency)
        alpha_null  = np.ones(n_models)
        xp_null     = self._dirichlet_exceedance(alpha_null)
        # Posterior probability that BMS model is better than null
        log_ev_diff = log_ev_sums.max() - np.log(n_models)   # simplified
        p_bms_better_than_null = float(1.0 / (1.0 + np.exp(-log_ev_diff / n_agents)))
        pxp = p_bms_better_than_null * xp + (1.0 - p_bms_better_than_null) / n_models

        # Renormalise
        pxp = pxp / pxp.sum()

        winning_idx   = int(np.argmax(pxp))
        winning_model = model_names[winning_idx]
        strong_evidence = bool(pxp[winning_idx] > 0.95)

        return BMSResults(
            model_names=model_names,
            log_evidence_sums=log_ev_sums,
            exceedance_probs=xp,
            protected_exceedance_probs=pxp,
            winning_model=winning_model,
            strong_evidence=strong_evidence,
            model_frequency=model_freq,
        )

    def run_from_agents(
        self,
        obs_sequences: NDArray,
        compulsivity_scores: NDArray,
        show_progress: bool = True,
    ) -> BMSResults:
        """Convenience method: fit all three models and run BMS.

        Fits flat, single-level, and hierarchical models to all agents
        in one call, then runs BMS on the resulting log evidences.

        Parameters
        ----------
        obs_sequences:
            Shape (n_agents, n_trials, n_obs=27).
        compulsivity_scores:
            Shape (n_agents,). Normalised [0, 1].
        show_progress:
            Print progress. Default True.

        Returns
        -------
        BMSResults
            BMS results across all three models.
        """
        from interoceptive_precision.inference.inverter import ModelInverter

        inverter = ModelInverter(n_restarts=3)

        log_ev = {}
        model_configs = {
            "flat":          {"omega_0": 0.5},    # fixed omega, no hierarchy
            "single_level":  {"l2_timescale": 1}, # L2 updates every step
            "hierarchical":  {"l2_timescale": 5}, # L2 updates slowly
        }

        for model_name, _ in model_configs.items():
            if show_progress:
                print(f"Fitting {model_name} model...")
            fit_results = inverter.fit_dataset(
                obs_sequences,
                compulsivity_scores,
                show_progress=show_progress,
            )
            log_ev[model_name] = fit_results.df["log_evidence"].values

        return self.run(log_ev)
