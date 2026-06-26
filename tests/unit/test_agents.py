"""
tests/unit/test_agents.py — Unit tests for agent classes.
"""

import numpy as np
import pytest
from interoceptive_precision.agents.matrices import (
    build_likelihood_matrix,
    build_transition_matrix,
    build_preference_matrix,
    N_STATES,
)
from interoceptive_precision.agents.single_level import SingleLevelAgent
from interoceptive_precision.agents.hierarchical import HierarchicalPrecisionAgent


# ── Matrix builders ────────────────────────────────────────────────────────────

class TestMatrixBuilders:
    def test_likelihood_shape(self):
        A = build_likelihood_matrix(omega=0.5)
        assert A.shape == (27, N_STATES)

    def test_likelihood_cols_sum_to_one(self):
        """Each column A[:, s] = P(o | s) must be a valid distribution."""
        A = build_likelihood_matrix(omega=0.5)
        assert np.allclose(A.sum(axis=0), 1.0)

    def test_likelihood_omega_zero_is_uniform(self):
        A = build_likelihood_matrix(omega=0.0)
        # All columns should be identical (uniform)
        for col in range(N_STATES):
            assert np.allclose(A[:, 0], A[:, col])

    def test_likelihood_invalid_omega_raises(self):
        with pytest.raises(ValueError):
            build_likelihood_matrix(omega=1.5)
        with pytest.raises(ValueError):
            build_likelihood_matrix(omega=-0.1)

    def test_transition_shape(self):
        B = build_transition_matrix()
        assert B.shape == (N_STATES, N_STATES, 2)

    def test_transition_cols_sum_to_one(self):
        B = build_transition_matrix()
        for u in range(2):
            assert np.allclose(B[:, :, u].sum(axis=0), 1.0)

    def test_preference_shape(self):
        C = build_preference_matrix(compulsivity_score=0.5)
        assert C.shape == (27,)

    def test_preference_invalid_score_raises(self):
        with pytest.raises(ValueError):
            build_preference_matrix(compulsivity_score=1.5)


# ── SingleLevelAgent ──────────────────────────────────────────────────────────

class TestSingleLevelAgent:
    def _make_obs(self, n_trials: int = 50, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        obs = np.zeros((n_trials, 27))
        idx = rng.integers(0, 27, size=n_trials)
        obs[np.arange(n_trials), idx] = 1.0
        return obs

    def test_run_returns_correct_shape(self):
        agent = SingleLevelAgent(omega=0.5, seed=0)
        obs = self._make_obs(50)
        result = agent.run(obs)
        assert result.beliefs.shape == (50, N_STATES)
        assert result.free_energy.shape == (50,)
        assert result.actions.shape == (50,)

    def test_beliefs_sum_to_one(self):
        agent = SingleLevelAgent(omega=0.5, seed=0)
        obs = self._make_obs(30)
        result = agent.run(obs)
        assert np.allclose(result.beliefs.sum(axis=1), 1.0, atol=1e-6)

    def test_free_energy_is_finite(self):
        agent = SingleLevelAgent(omega=0.8, seed=1)
        obs = self._make_obs(40)
        result = agent.run(obs)
        assert np.all(np.isfinite(result.free_energy))

    def test_omega_zero_beliefs_stay_near_uniform(self):
        # With zero precision, observations carry no information
        agent = SingleLevelAgent(omega=0.0, seed=0)
        obs = self._make_obs(20)
        result = agent.run(obs)
        # All beliefs should be near 1/N_STATES
        assert np.allclose(result.beliefs, 1.0 / N_STATES, atol=0.15)

    def test_invalid_observation_shape_raises(self):
        agent = SingleLevelAgent(omega=0.5)
        bad_obs = np.ones((10, 5)) / 5  # wrong n_obs
        with pytest.raises(ValueError, match="dimension"):
            agent.run(bad_obs)

    def test_observations_not_summing_to_one_raises(self):
        agent = SingleLevelAgent(omega=0.5)
        bad_obs = np.ones((10, 27))  # rows sum to 27, not 1
        with pytest.raises(ValueError, match="sum to 1"):
            agent.run(bad_obs)

    def test_omega_setter_updates_a_matrix(self):
        agent = SingleLevelAgent(omega=0.5)
        A_before = agent.A.copy()
        agent.omega = 0.9
        assert not np.allclose(agent.A, A_before)

    def test_repr(self):
        agent = SingleLevelAgent(omega=0.7, compulsivity_score=0.3)
        assert "0.700" in repr(agent)
        assert "0.30" in repr(agent)


# ── HierarchicalPrecisionAgent ────────────────────────────────────────────────

class TestHierarchicalAgent:
    def _make_obs(self, n_trials: int = 60, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        obs = np.zeros((n_trials, 27))
        idx = rng.integers(0, 27, size=n_trials)
        obs[np.arange(n_trials), idx] = 1.0
        return obs

    def test_run_returns_l2_beliefs(self):
        agent = HierarchicalPrecisionAgent(omega_0=0.8, seed=0)
        obs = self._make_obs(60)
        result = agent.run(obs)
        assert result.l2_beliefs is not None
        assert result.l2_beliefs.shape == (60, 2)

    def test_l2_beliefs_sum_to_one(self):
        agent = HierarchicalPrecisionAgent(omega_0=0.8, seed=0)
        obs = self._make_obs(60)
        result = agent.run(obs)
        assert np.allclose(result.l2_beliefs.sum(axis=1), 1.0, atol=1e-6)

    def test_omega_trajectory_within_bounds(self):
        agent = HierarchicalPrecisionAgent(omega_0=0.8, seed=0)
        obs = self._make_obs(60)
        result = agent.run(obs)
        assert np.all(result.omega_trajectory > 0.0)
        assert np.all(result.omega_trajectory <= 0.8 + 1e-6)

    def test_high_compulsivity_lower_omega(self):
        obs = self._make_obs(80, seed=5)
        agent_high = HierarchicalPrecisionAgent(
            omega_0=0.8, compulsivity_score=0.9, seed=5
        )
        agent_low = HierarchicalPrecisionAgent(
            omega_0=0.8, compulsivity_score=0.1, seed=5
        )
        r_high = agent_high.run(obs)
        r_low  = agent_low.run(obs)
        assert r_high.omega_trajectory.mean() < r_low.omega_trajectory.mean()

    def test_invalid_omega_0_raises(self):
        with pytest.raises(ValueError):
            HierarchicalPrecisionAgent(omega_0=1.5)

    def test_invalid_compulsivity_raises(self):
        with pytest.raises(ValueError):
            HierarchicalPrecisionAgent(compulsivity_score=-0.1)

    def test_invalid_l2_timescale_raises(self):
        with pytest.raises(ValueError):
            HierarchicalPrecisionAgent(l2_timescale=0)

    def test_reproducibility_with_seed(self):
        obs = self._make_obs(40, seed=7)
        r1 = HierarchicalPrecisionAgent(seed=42).run(obs)
        r2 = HierarchicalPrecisionAgent(seed=42).run(obs)
        assert np.allclose(r1.omega_trajectory, r2.omega_trajectory)


# ── Integration: generator → inverter pipeline ────────────────────────────────

class TestIntegration:
    def test_generate_and_fit_smoke(self):
        """End-to-end smoke test: generate 10 agents, fit model, check types."""
        from interoceptive_precision.simulation.generator import SyntheticDataGenerator
        from interoceptive_precision.inference.inverter import ModelInverter

        gen = SyntheticDataGenerator(seed=0)
        true_omega, obs = gen.generate_parameter_recovery_dataset(
            n_agents=10,
            omega_levels=[0.3, 0.7],
            n_trials=20,
        )

        inverter = ModelInverter(n_restarts=2, seed=0)
        results = inverter.fit_dataset(
            obs,
            compulsivity_scores=1.0 - true_omega,
            show_progress=False,
        )

        assert len(results.df) == 10
        assert "omega_hat" in results.df.columns
        assert results.df["omega_hat"].between(0.01, 1.0).all()

    def test_intervention_sweep_smoke(self):
        """Smoke test: run a minimal intervention sweep."""
        from interoceptive_precision.simulation.interventions import (
            InterventionSimulator, InterventionType
        )

        sim = InterventionSimulator(n_agents=10, n_trials=20, seed=0)
        results = sim.run_sweep(
            timing_points=[1, 10],
            compulsivity_score=0.8,
            intervention_types=[InterventionType.TOPDOWN_RECALIBRATION],
            show_progress=False,
        )

        assert results.avoidance_rates.shape == (1, 2)
        assert np.all(results.avoidance_rates >= 0.0)
        assert np.all(results.avoidance_rates <= 1.0)
