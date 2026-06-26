"""
interoceptive_precision.agents.single_level
============================================

Single-level discrete Active Inference agent.

This agent operates over a flat hidden state space representing arousal
level crossed with cue context. It serves two purposes in the package:

1. A publishable baseline model against which the hierarchical agent is
   formally compared via Bayesian Model Selection.
2. The Level 1 component that the HierarchicalPrecisionAgent wraps and
   drives with a top-down precision signal.

Usage
-----
>>> from interoceptive_precision.agents.single_level import SingleLevelAgent
>>> agent = SingleLevelAgent(omega=0.8, compulsivity_score=0.3)
>>> results = agent.run(observations=obs_sequence)
>>> print(results["free_energy"])   # free energy trace across trials
>>> print(results["beliefs"])       # posterior beliefs at each timestep
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from interoceptive_precision.core import (
    update_beliefs,
    variational_free_energy,
    policy_posterior,
    expected_free_energy,
    softmax,
)
from interoceptive_precision.agents.matrices import (
    build_likelihood_matrix,
    build_transition_matrix,
    build_preference_matrix,
    N_STATES,
    COMP_DRIVE_CUE_PRESENT,
    COMP_DRIVE_CUE_ABSENT,
)


@dataclass
class SingleLevelAgentConfig:
    """Configuration for a SingleLevelAgent.

    All parameters have biologically motivated defaults. Override only
    what you need; the defaults reproduce the baseline results in the
    paper.

    Parameters
    ----------
    omega:
        Interoceptive precision in [0, 1]. This is the primary free
        parameter of the model. When fitting to data, this is the
        value recovered by ModelInverter.
    compulsivity_score:
        Normalised compulsivity severity in [0, 1]. Scales the C matrix
        (prior preferences over high-arousal observations).
    absorbing_prob:
        Self-transition probability for the compulsive drive state.
        Higher values make the attractor harder to escape.
    gamma:
        Precision over policies (inverse temperature for action selection).
    n_states:
        Number of hidden states. Should not be changed unless you are
        extending the state space.
    seed:
        Random seed for reproducibility. None = no seeding.
    """
    omega: float = 0.8
    compulsivity_score: float = 0.0
    absorbing_prob: float = 0.85
    gamma: float = 16.0
    n_states: int = N_STATES
    seed: Optional[int] = None


@dataclass
class AgentRunResults:
    """Container for results from a single agent run.

    Attributes
    ----------
    beliefs:
        Posterior beliefs Q(s_t) at each timestep.
        Shape (n_trials, n_states).
    free_energy:
        Variational free energy F at each timestep. Shape (n_trials,).
        Should be non-increasing within a well-behaved run.
    actions:
        Selected action at each timestep. Shape (n_trials,).
        0 = resist, 1 = engage.
    entered_compulsive_drive:
        Boolean flag: True if the agent's MAP state was compulsive
        drive (state 2 or 5) at any point during the run.
    compulsive_drive_onset:
        First trial at which compulsive drive belief exceeded 0.5.
        None if the agent never entered that state.
    omega_trajectory:
        Omega value at each timestep. For SingleLevelAgent this is
        constant; for HierarchicalPrecisionAgent it varies.
        Shape (n_trials,).
    """
    beliefs: NDArray
    free_energy: NDArray
    actions: NDArray
    entered_compulsive_drive: bool
    compulsive_drive_onset: Optional[int]
    omega_trajectory: NDArray


class SingleLevelAgent:
    """Discrete Active Inference agent with fixed interoceptive precision.

    This implements a standard discrete-time Active Inference agent [1]
    with the addition of an explicit precision parameter omega that scales
    the likelihood mapping, operationalising the theory that interoceptive
    precision collapse drives compulsive behaviour [2].

    The agent:
    1. Maintains beliefs Q(s_t) over hidden arousal states.
    2. At each timestep, receives an observation and updates beliefs
       (perceptual inference).
    3. Selects an action by minimising expected free energy G(pi)
       (active inference / policy selection).
    4. Generates a predicted next observation (not used for behaviour,
       but logged for analysis).

    Parameters
    ----------
    omega:
        Interoceptive precision. The primary free parameter; recovered
        by ModelInverter when fitting to physiological data.
    compulsivity_score:
        Normalised [0, 1] severity score. Sets the C matrix.
    absorbing_prob:
        Compulsive drive state self-transition probability.
    gamma:
        Policy precision (inverse temperature).
    seed:
        Random seed for reproducibility.

    References
    ----------
    [1] Friston, K. J., et al. (2017). Active inference and epistemic value.
        Cognitive Neuroscience, 6(4), 187-214.
    [2] Seth, A. K., & Friston, K. J. (2016). Active interoceptive inference
        and the emotional brain. Phil. Trans. R. Soc. B, 371, 20160007.

    Examples
    --------
    >>> import numpy as np
    >>> from interoceptive_precision.agents.single_level import SingleLevelAgent
    >>> agent = SingleLevelAgent(omega=0.8, compulsivity_score=0.2, seed=42)
    >>> # Create a dummy observation sequence (one-hot, 27 bins, 50 trials)
    >>> rng = np.random.default_rng(42)
    >>> obs = np.eye(27)[rng.integers(0, 27, size=50)]
    >>> results = agent.run(obs)
    >>> print(f"Free energy (first 5 trials): {results.free_energy[:5]}")
    >>> print(f"Entered compulsive drive: {results.entered_compulsive_drive}")
    """

    def __init__(
        self,
        omega: float = 0.8,
        compulsivity_score: float = 0.0,
        absorbing_prob: float = 0.85,
        gamma: float = 16.0,
        seed: Optional[int] = None,
    ) -> None:
        self.config = SingleLevelAgentConfig(
            omega=omega,
            compulsivity_score=compulsivity_score,
            absorbing_prob=absorbing_prob,
            gamma=gamma,
            seed=seed,
        )
        self._rng = np.random.default_rng(seed)
        self._build_matrices()

    # ── Private ───────────────────────────────────────────────────────────────

    def _build_matrices(self) -> None:
        """Construct A, B, C from current config. Called on init and on
        omega update (to support dynamic precision in hierarchical mode)."""
        self.A = build_likelihood_matrix(self.config.omega)
        self.B = build_transition_matrix(self.config.absorbing_prob)
        self.C = build_preference_matrix(self.config.compulsivity_score)

    def _initial_beliefs(self) -> NDArray:
        """Uniform prior over hidden states at t=0."""
        return np.ones(self.config.n_states) / self.config.n_states

    def _select_action(self, beliefs: NDArray) -> int:
        """Select action by minimising expected free energy."""
        n_actions = self.B.shape[2]
        G = np.zeros(n_actions)
        for u in range(n_actions):
            G[u] = expected_free_energy(
                beliefs=beliefs,
                likelihood=self.A,
                preferences=self.C,
                transition=self.B[:, :, u],
            )[0]
        pi = policy_posterior(G, self.config.gamma)
        return int(self._rng.choice(n_actions, p=pi))

    def _is_compulsive_drive(self, beliefs: NDArray) -> bool:
        """Return True if compulsive drive state is the MAP state."""
        map_state = int(np.argmax(beliefs))
        return map_state in (COMP_DRIVE_CUE_ABSENT, COMP_DRIVE_CUE_PRESENT)

    # ── Public ────────────────────────────────────────────────────────────────

    @property
    def omega(self) -> float:
        return self.config.omega

    @omega.setter
    def omega(self, value: float) -> None:
        """Update precision and rebuild A matrix. Used by hierarchical agent."""
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"omega must be in [0, 1], got {value}")
        self.config.omega = value
        self.A = build_likelihood_matrix(value)

    def run(
        self,
        observations: NDArray,
        initial_beliefs: Optional[NDArray] = None,
        external_omega_trajectory: Optional[NDArray] = None,
    ) -> AgentRunResults:
        """Run the agent on an observation sequence.

        Parameters
        ----------
        observations:
            Array of one-hot (or soft) observation vectors.
            Shape (n_trials, n_obs). Each row must sum to 1.
        initial_beliefs:
            Prior beliefs at t=0. If None, uses a uniform distribution
            over all hidden states.
        external_omega_trajectory:
            If provided, override the agent's omega at each timestep with
            these values. Shape (n_trials,). Used by HierarchicalPrecisionAgent
            to inject the L2-modulated precision signal.

        Returns
        -------
        AgentRunResults
            Dataclass containing beliefs, free energy, actions, and
            compulsive drive flags across all trials.

        Raises
        ------
        ValueError
            If observations have wrong shape or do not sum to 1.
        """
        n_trials, n_obs = observations.shape
        if n_obs != self.A.shape[0]:
            raise ValueError(
                f"Observation dimension {n_obs} does not match "
                f"likelihood matrix n_obs={self.A.shape[0]}."
            )

        # Validate observations sum to ~1
        row_sums = observations.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise ValueError(
                "Each observation vector must sum to 1 (one-hot or "
                "normalised soft observations)."
            )

        beliefs_t = (
            initial_beliefs.copy()
            if initial_beliefs is not None
            else self._initial_beliefs()
        )

        # Storage
        beliefs_log      = np.zeros((n_trials, self.config.n_states))
        free_energy_log  = np.zeros(n_trials)
        actions_log      = np.zeros(n_trials, dtype=int)
        omega_log        = np.zeros(n_trials)
        compulsive_onset = None

        for t in range(n_trials):
            # ── Optionally update omega from external signal ───────────────
            if external_omega_trajectory is not None:
                self.omega = float(external_omega_trajectory[t])
            omega_log[t] = self.omega

            # ── Select action (active inference) ──────────────────────────
            action = self._select_action(beliefs_t)
            actions_log[t] = action

            # ── Predict next state given action ───────────────────────────
            prior_beliefs_next = self.B[:, :, action] @ beliefs_t

            # ── Update beliefs given observation (perceptual inference) ───
            beliefs_t = update_beliefs(
                prior_beliefs=prior_beliefs_next,
                likelihood=self.A,
                observation=observations[t],
                omega=self.omega,
            )
            beliefs_log[t] = beliefs_t

            # ── Compute free energy ───────────────────────────────────────
            fe = variational_free_energy(
                beliefs=beliefs_t,
                likelihood=self.A,
                observation=observations[t],
                prior=prior_beliefs_next,
            )
            free_energy_log[t] = fe

            # ── Track compulsive drive onset ───────────────────────────────
            if compulsive_onset is None and self._is_compulsive_drive(beliefs_t):
                compulsive_onset = t

        entered_cd = compulsive_onset is not None

        return AgentRunResults(
            beliefs=beliefs_log,
            free_energy=free_energy_log,
            actions=actions_log,
            entered_compulsive_drive=entered_cd,
            compulsive_drive_onset=compulsive_onset,
            omega_trajectory=omega_log,
        )

    def reset(self) -> None:
        """Reset the random number generator. Useful for repeated runs."""
        self._rng = np.random.default_rng(self.config.seed)

    def __repr__(self) -> str:
        return (
            f"SingleLevelAgent("
            f"omega={self.config.omega:.3f}, "
            f"compulsivity={self.config.compulsivity_score:.2f}, "
            f"absorbing_prob={self.config.absorbing_prob:.2f})"
        )
