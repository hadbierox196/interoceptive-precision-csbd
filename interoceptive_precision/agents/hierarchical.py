"""
interoceptive_precision.agents.hierarchical
============================================

Two-level hierarchical Active Inference agent.

This is the central scientific contribution of the package. The hierarchy
adds a Level 2 meta-cognitive layer that maintains a belief about the
*reliability* of interoceptive channels (calibrated vs. miscalibrated)
and uses that belief to modulate the interoceptive precision omega at
Level 1 via a top-down gain signal.

Architecture
------------

    Level 2  (slow)   ──►  omega_t = f(Q_L2)  ──►  Level 1  (fast)
    Calibration                                       Arousal / Context
    belief state                                      belief state

The key equation linking the two levels:

    omega_t = omega_0 * (Q(calibrated) - Q(miscalibrated)) + epsilon

When Level 2 is dominated by the "calibrated" state, omega_t ≈ omega_0
(full precision). When Level 2 shifts to "miscalibrated", omega_t → 0
(precision collapse), and the Level 1 agent can no longer use interoceptive
signals to regulate motivated behaviour.

This formalises the theoretical claim in Seth & Friston (2016) that
compulsive behaviour emerges from top-down dysregulation of interoceptive
gain, not merely from noisy bottom-up sensing.

Usage
-----
>>> from interoceptive_precision import HierarchicalPrecisionAgent
>>> agent = HierarchicalPrecisionAgent(omega_0=0.8, compulsivity_score=0.7)
>>> results = agent.run(observations=obs_sequence)
>>> print(results.omega_trajectory)     # watch precision collapse in real time
>>> print(results.l2_beliefs)           # Level 2 calibration belief over time
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from interoceptive_precision.core import softmax, log_stable, update_beliefs
from interoceptive_precision.agents.single_level import (
    SingleLevelAgent,
    AgentRunResults,
)
from interoceptive_precision.agents.matrices import N_STATES


# ── Level 2 state indices ─────────────────────────────────────────────────────

L2_CALIBRATED: int = 0
L2_MISCALIBRATED: int = 1
N_L2_STATES: int = 2


@dataclass
class HierarchicalAgentRunResults(AgentRunResults):
    """Extends AgentRunResults with Level 2 specific outputs.

    Additional Attributes
    ---------------------
    l2_beliefs:
        Level 2 posterior beliefs Q(s^{(2)}_t) at each timestep.
        Shape (n_trials, 2). Column 0 = calibrated, column 1 = miscalibrated.
    omega_trajectory:
        Precision omega_t at each timestep as modulated by Level 2.
        Shape (n_trials,). Overrides the constant value in SingleLevelAgent.
    precision_collapse_onset:
        First trial at which omega_t < 0.3 (precision collapse threshold).
        None if precision never collapsed during the run.
    """
    l2_beliefs: NDArray = None
    precision_collapse_onset: Optional[int] = None


class HierarchicalPrecisionAgent:
    """Two-level hierarchical Active Inference agent.

    Level 1 is a SingleLevelAgent operating over arousal × cue-context
    hidden states at a fast timescale.

    Level 2 maintains a binary belief over interoceptive calibration
    (calibrated / miscalibrated) at a slower timescale, and uses that
    belief to compute the precision signal fed to Level 1.

    The update order within each timestep is top-down:
        1. Level 2 updates (slowly) → produces omega_t
        2. Level 1 updates using omega_t → produces beliefs and free energy

    This ordering is consistent with the theoretical claim that precision
    dysregulation is a top-down effect, not a bottom-up one.

    Parameters
    ----------
    omega_0:
        Baseline precision when Level 2 is fully in the calibrated state.
        This is the primary free parameter recovered by ModelInverter.
        Analogous to the maximum interoceptive gain of the system.
    compulsivity_score:
        Normalised [0, 1] compulsivity severity. Influences the C matrix
        (prior preferences) and the initial Level 2 prior.
    l2_timescale:
        Controls how slowly Level 2 updates relative to Level 1.
        Larger values = slower L2 update = more temporal separation.
        Must be >= 1. Default 5 (L2 updates at ~1/5 the rate of L1).
    absorbing_prob:
        Compulsive drive state self-transition probability in Level 1.
    gamma:
        Policy precision (inverse temperature) for Level 1 action selection.
    epsilon:
        Floor on omega_t to prevent exact zero (which causes log(0)).
    seed:
        Random seed for reproducibility.

    References
    ----------
    Friston, K. (2008). Hierarchical models in the brain.
        PLoS Computational Biology, 4(11), e1000211.

    Kiebel, S. J., Daunizeau, J., & Friston, K. J. (2008). A hierarchy of
        time-scales and the brain. PLoS Computational Biology, 4(11), e1000209.

    Seth, A. K., & Friston, K. J. (2016). Active interoceptive inference and
        the emotional brain. Phil. Trans. R. Soc. B, 371, 20160007.

    Examples
    --------
    >>> import numpy as np
    >>> from interoceptive_precision import HierarchicalPrecisionAgent
    >>> rng = np.random.default_rng(0)
    >>> obs = np.eye(27)[rng.integers(0, 27, size=100)]
    >>> # High-compulsivity agent: expect precision collapse
    >>> agent = HierarchicalPrecisionAgent(
    ...     omega_0=0.8,
    ...     compulsivity_score=0.9,
    ...     l2_timescale=5,
    ...     seed=0,
    ... )
    >>> results = agent.run(obs)
    >>> # Low-compulsivity agent: expect stable precision
    >>> agent_low = HierarchicalPrecisionAgent(
    ...     omega_0=0.8,
    ...     compulsivity_score=0.1,
    ...     seed=0,
    ... )
    >>> results_low = agent_low.run(obs)
    >>> assert results_low.omega_trajectory.mean() > results.omega_trajectory.mean()
    """

    #: Precision collapse threshold: omega below this is considered collapsed
    COLLAPSE_THRESHOLD: float = 0.3

    def __init__(
        self,
        omega_0: float = 0.8,
        compulsivity_score: float = 0.0,
        l2_timescale: int = 5,
        absorbing_prob: float = 0.85,
        gamma: float = 16.0,
        epsilon: float = 1e-6,
        seed: Optional[int] = None,
    ) -> None:
        if not 0.0 <= omega_0 <= 1.0:
            raise ValueError(f"omega_0 must be in [0, 1], got {omega_0}")
        if not 0.0 <= compulsivity_score <= 1.0:
            raise ValueError(
                f"compulsivity_score must be in [0, 1], got {compulsivity_score}"
            )
        if l2_timescale < 1:
            raise ValueError(f"l2_timescale must be >= 1, got {l2_timescale}")

        self.omega_0 = omega_0
        self.compulsivity_score = compulsivity_score
        self.l2_timescale = l2_timescale
        self.epsilon = epsilon
        self._rng = np.random.default_rng(seed)
        self._seed = seed

        # Level 1: single-level agent; omega will be overridden each timestep
        self._l1 = SingleLevelAgent(
            omega=omega_0,
            compulsivity_score=compulsivity_score,
            absorbing_prob=absorbing_prob,
            gamma=gamma,
            seed=seed,
        )

        # Level 2 transition matrix: slow dynamics
        # P(s'^(2) | s^(2)) — slight drift toward miscalibrated for
        # high-compulsivity agents, calibrated for low-compulsivity
        self._B_l2 = self._build_l2_transition()

    # ── Private ───────────────────────────────────────────────────────────────

    def _build_l2_transition(self) -> NDArray:
        """Build Level 2 transition matrix.

        High compulsivity → higher probability of drifting toward
        miscalibrated state. Low compulsivity → stable in calibrated.

        Returns
        -------
        NDArray
            Shape (2, 2). B_l2[:, s] = P(s' | s^(2) = s).
        """
        # Probability of staying in calibrated state
        p_stay_calibrated = 0.95 - 0.40 * self.compulsivity_score
        # Probability of staying in miscalibrated state
        p_stay_miscalibrated = 0.60 + 0.35 * self.compulsivity_score

        B = np.array([
            [p_stay_calibrated,         1.0 - p_stay_miscalibrated],
            [1.0 - p_stay_calibrated,   p_stay_miscalibrated      ],
        ])
        return B

    def _initial_l2_beliefs(self) -> NDArray:
        """Initial Level 2 prior.

        Low-compulsivity agents start confident in calibrated state.
        High-compulsivity agents start with a more uncertain prior,
        reflecting chronically degraded interoceptive reliability.
        """
        p_calibrated = 1.0 - 0.6 * self.compulsivity_score
        return np.array([p_calibrated, 1.0 - p_calibrated])

    def _compute_omega(self, l2_beliefs: NDArray) -> float:
        """Compute Level 1 precision from Level 2 posterior.

        omega_t = omega_0 * (Q(calibrated) - Q(miscalibrated)) + epsilon

        The subtraction means:
        - Q = [1, 0] → omega_t = omega_0 (full precision)
        - Q = [0.5, 0.5] → omega_t = epsilon (near-zero precision)
        - Q = [0, 1] → omega_t = -omega_0 + epsilon → clipped to epsilon

        Parameters
        ----------
        l2_beliefs:
            Level 2 posterior, shape (2,). Sums to 1.

        Returns
        -------
        float
            Precision value in (epsilon, omega_0].
        """
        raw = self.omega_0 * (l2_beliefs[L2_CALIBRATED] - l2_beliefs[L2_MISCALIBRATED])
        return float(np.clip(raw + self.epsilon, self.epsilon, self.omega_0))

    def _update_l2(
        self,
        l2_beliefs: NDArray,
        l1_free_energy: float,
        t: int,
    ) -> NDArray:
        """Update Level 2 beliefs.

        Level 2 integrates evidence from Level 1's free energy:
        high free energy (poor fit) provides evidence for miscalibration.
        Level 2 updates only every *l2_timescale* timesteps.

        The update uses a simple Bayesian rule:
            Q(s^(2)) ∝ P(FE | s^(2)) * P(s^(2))

        where P(FE | calibrated) is modelled as low free energy being
        expected under calibration, and high free energy expected under
        miscalibration.

        Parameters
        ----------
        l2_beliefs:
            Current L2 posterior, shape (2,).
        l1_free_energy:
            Free energy from Level 1 at the current timestep.
        t:
            Current timestep (0-indexed). L2 only updates at multiples
            of l2_timescale.

        Returns
        -------
        NDArray
            Updated L2 posterior, shape (2,). Sums to 1.
        """
        # L2 only updates every l2_timescale steps
        if t % self.l2_timescale != 0:
            return l2_beliefs

        # Predict L2 next state
        l2_prior = self._B_l2 @ l2_beliefs

        # Likelihood of observed free energy under each L2 state
        # High FE → likely miscalibrated; low FE → likely calibrated
        # Using a soft threshold: FE threshold tuned to typical range
        fe_threshold = 3.0
        p_fe_given_calibrated = np.exp(-np.abs(l1_free_energy) / fe_threshold)
        p_fe_given_miscalibrated = 1.0 - p_fe_given_calibrated

        likelihood = np.array([p_fe_given_calibrated, p_fe_given_miscalibrated])
        likelihood = np.clip(likelihood, 1e-10, None)

        # Bayesian update
        posterior = likelihood * l2_prior
        posterior /= posterior.sum()
        return posterior

    # ── Public ────────────────────────────────────────────────────────────────

    @property
    def omega_0(self) -> float:
        return self._omega_0

    @omega_0.setter
    def omega_0(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"omega_0 must be in [0, 1], got {value}")
        self._omega_0 = value

    def run(
        self,
        observations: NDArray,
        initial_l1_beliefs: Optional[NDArray] = None,
        initial_l2_beliefs: Optional[NDArray] = None,
    ) -> HierarchicalAgentRunResults:
        """Run the hierarchical agent on an observation sequence.

        The run loop executes the following steps at each timestep t:

        1. Level 2 updates (slowly, every l2_timescale steps)
           using evidence from the previous L1 free energy.
        2. omega_t is computed from updated L2 beliefs.
        3. Level 1 updates its A matrix with omega_t.
        4. Level 1 selects an action and updates its beliefs.
        5. Level 1 free energy is computed and logged.

        Parameters
        ----------
        observations:
            One-hot observation sequence, shape (n_trials, n_obs=27).
        initial_l1_beliefs:
            Prior beliefs for Level 1 at t=0. Uniform if None.
        initial_l2_beliefs:
            Prior beliefs for Level 2 at t=0. Derived from compulsivity
            score if None (see _initial_l2_beliefs).

        Returns
        -------
        HierarchicalAgentRunResults
            All Level 1 outputs plus Level 2 beliefs and omega trajectory.
        """
        n_trials = observations.shape[0]

        l2_beliefs = (
            initial_l2_beliefs.copy()
            if initial_l2_beliefs is not None
            else self._initial_l2_beliefs()
        )

        # Storage
        l2_log       = np.zeros((n_trials, N_L2_STATES))
        omega_log    = np.zeros(n_trials)
        fe_log       = np.zeros(n_trials)
        beliefs_log  = np.zeros((n_trials, N_STATES))
        actions_log  = np.zeros(n_trials, dtype=int)

        l1_beliefs = (
            initial_l1_beliefs.copy()
            if initial_l1_beliefs is not None
            else np.ones(N_STATES) / N_STATES
        )

        compulsive_onset = None
        collapse_onset = None
        prev_fe = 0.0

        for t in range(n_trials):
            # ── Step 1: Level 2 update (top-down, slow) ───────────────────
            l2_beliefs = self._update_l2(l2_beliefs, prev_fe, t)
            l2_log[t] = l2_beliefs

            # ── Step 2: Compute precision from L2 ─────────────────────────
            omega_t = self._compute_omega(l2_beliefs)
            omega_log[t] = omega_t

            # ── Step 3: Inject precision into Level 1 ─────────────────────
            self._l1.omega = omega_t

            # ── Step 4: Level 1 single-step update ────────────────────────
            single_obs = observations[t:t+1]
            step_result = self._l1.run(
                observations=single_obs,
                initial_beliefs=l1_beliefs,
            )
            l1_beliefs       = step_result.beliefs[0]
            beliefs_log[t]   = l1_beliefs
            actions_log[t]   = step_result.actions[0]
            prev_fe          = step_result.free_energy[0]
            fe_log[t]        = prev_fe

            # ── Track events ───────────────────────────────────────────────
            if compulsive_onset is None and step_result.entered_compulsive_drive:
                compulsive_onset = t
            if collapse_onset is None and omega_t < self.COLLAPSE_THRESHOLD:
                collapse_onset = t

        return HierarchicalAgentRunResults(
            beliefs=beliefs_log,
            free_energy=fe_log,
            actions=actions_log,
            entered_compulsive_drive=compulsive_onset is not None,
            compulsive_drive_onset=compulsive_onset,
            omega_trajectory=omega_log,
            l2_beliefs=l2_log,
            precision_collapse_onset=collapse_onset,
        )

    def reset(self) -> None:
        """Reset internal state and RNG. Does not change parameters."""
        self._rng = np.random.default_rng(self._seed)
        self._l1.reset()

    def __repr__(self) -> str:
        return (
            f"HierarchicalPrecisionAgent("
            f"omega_0={self.omega_0:.3f}, "
            f"compulsivity={self.compulsivity_score:.2f}, "
            f"l2_timescale={self.l2_timescale})"
        )
