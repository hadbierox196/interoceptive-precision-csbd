"""
tests/unit/test_core.py — Unit tests for core mathematical operations.
"""

import numpy as np
import pytest
from interoceptive_precision.core import (
    softmax,
    log_stable,
    normalise_rows,
    normalise_cols,
    variational_free_energy,
    kl_divergence,
    update_beliefs,
    policy_posterior,
)


class TestSoftmax:
    def test_output_sums_to_one(self):
        x = np.array([1.0, 2.0, 3.0])
        assert np.isclose(softmax(x).sum(), 1.0)

    def test_monotonically_ordered(self):
        x = np.array([1.0, 2.0, 3.0])
        s = softmax(x)
        assert s[0] < s[1] < s[2]

    def test_numerically_stable_large_values(self):
        x = np.array([1000.0, 1001.0, 1002.0])
        s = softmax(x)
        assert not np.any(np.isnan(s))
        assert np.isclose(s.sum(), 1.0)

    def test_uniform_for_equal_inputs(self):
        x = np.zeros(5)
        s = softmax(x)
        assert np.allclose(s, 0.2)

    def test_2d_along_axis(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        s = softmax(x, axis=1)
        assert np.allclose(s.sum(axis=1), 1.0)


class TestLogStable:
    def test_no_negative_inf(self):
        x = np.array([0.0, 1e-20, 1.0])
        result = log_stable(x)
        assert not np.any(np.isneginf(result))

    def test_matches_log_for_positive(self):
        x = np.array([0.5, 1.0, 2.0])
        assert np.allclose(log_stable(x), np.log(x))


class TestNormalise:
    def test_normalise_rows_sum_to_one(self):
        A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        N = normalise_rows(A)
        assert np.allclose(N.sum(axis=1), 1.0)

    def test_normalise_rows_zero_row_raises(self):
        A = np.array([[0.0, 0.0], [1.0, 1.0]])
        with pytest.raises(ValueError, match="Degenerate"):
            normalise_rows(A)

    def test_normalise_cols_sum_to_one(self):
        B = np.array([[1.0, 2.0], [3.0, 4.0]])
        N = normalise_cols(B)
        assert np.allclose(N.sum(axis=0), 1.0)


class TestFreeEnergy:
    def test_free_energy_is_scalar(self):
        beliefs = np.array([0.7, 0.2, 0.1])
        likelihood = np.random.dirichlet([1, 1, 1], size=3).T
        obs = np.array([1.0, 0.0, 0.0])
        prior = np.array([1/3, 1/3, 1/3])
        fe = variational_free_energy(beliefs, likelihood, obs, prior)
        assert isinstance(fe, float)
        assert np.isfinite(fe)

    def test_kl_divergence_zero_for_equal_dists(self):
        p = np.array([0.3, 0.3, 0.4])
        assert np.isclose(kl_divergence(p, p), 0.0)

    def test_kl_divergence_non_negative(self):
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.2, 0.5, 0.3])
        assert kl_divergence(p, q) >= 0.0


class TestUpdateBeliefs:
    def test_output_sums_to_one(self):
        prior = np.array([0.5, 0.3, 0.2])
        likelihood = normalise_rows(np.random.rand(3, 3))
        obs = np.array([1.0, 0.0, 0.0])
        posterior = update_beliefs(prior, likelihood, obs, omega=1.0)
        assert np.isclose(posterior.sum(), 1.0)

    def test_omega_zero_returns_prior(self):
        prior = np.array([0.6, 0.3, 0.1])
        likelihood = normalise_rows(np.random.rand(4, 3))
        obs = np.array([0.0, 1.0, 0.0, 0.0])
        posterior = update_beliefs(prior, likelihood, obs, omega=0.0)
        assert np.allclose(posterior, prior, atol=1e-6)

    def test_high_omega_driven_by_likelihood(self):
        # With omega=1 and a peaked likelihood, posterior should be peaked
        prior = np.ones(3) / 3
        likelihood = np.array([
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
        ])
        obs = np.array([1.0, 0.0, 0.0])
        posterior = update_beliefs(prior, likelihood, obs, omega=1.0)
        assert np.argmax(posterior) == 0


class TestPolicyPosterior:
    def test_output_sums_to_one(self):
        G = np.array([1.0, 2.0, 3.0])
        pi = policy_posterior(G)
        assert np.isclose(pi.sum(), 1.0)

    def test_lower_G_preferred(self):
        G = np.array([1.0, 5.0])
        pi = policy_posterior(G, gamma=1.0)
        assert pi[0] > pi[1]
