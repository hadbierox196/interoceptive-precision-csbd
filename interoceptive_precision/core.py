"""
interoceptive_precision.core
============================

Numerically stable implementations of the core Active Inference
mathematical operations. All functions are stateless and operate on
numpy arrays; they form the foundation every other module builds on.

Nothing in this module knows about agents, observations, or compulsivity —
it is pure linear algebra and information theory.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ── Numerical stability constants ─────────────────────────────────────────────

EPS: float = 1e-16          # added inside log() to prevent log(0)
LOG_EPS: float = np.log(EPS)  # floor for log values


# ── Basic numerics ────────────────────────────────────────────────────────────

def softmax(x: NDArray, axis: int = -1) -> NDArray:
    """Numerically stable softmax along *axis*.

    Parameters
    ----------
    x:
        Input array of any shape.
    axis:
        Axis along which to apply softmax. Default is the last axis.

    Returns
    -------
    NDArray
        Array of same shape as *x*; values sum to 1 along *axis*.

    Examples
    --------
    >>> softmax(np.array([1.0, 2.0, 3.0]))
    array([0.09003057, 0.24472847, 0.66524096])
    """
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def log_stable(x: NDArray) -> NDArray:
    """Natural log with a floor at EPS to prevent -inf.

    Parameters
    ----------
    x:
        Non-negative array.

    Returns
    -------
    NDArray
        log(max(x, EPS)) element-wise.
    """
    return np.log(np.maximum(x, EPS))


def normalise_rows(A: NDArray) -> NDArray:
    """Normalise each row of *A* to sum to 1 (L1 norm).

    Used to ensure likelihood matrices are valid probability distributions
    over observations given each hidden state.

    Parameters
    ----------
    A:
        2-D array of shape (n_obs, n_states).

    Returns
    -------
    NDArray
        Row-normalised array of same shape; each row sums to 1.

    Raises
    ------
    ValueError
        If any row sums to zero (degenerate matrix).
    """
    row_sums = A.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        raise ValueError(
            "Degenerate likelihood matrix: one or more rows sum to zero. "
            "Every observation must have non-zero probability under at least "
            "one hidden state."
        )
    return A / row_sums


def normalise_cols(B: NDArray) -> NDArray:
    """Normalise each column of *B* to sum to 1.

    Used to ensure transition matrices are valid conditional distributions
    P(s_{t+1} | s_t).

    Parameters
    ----------
    B:
        2-D array of shape (n_states, n_states).

    Returns
    -------
    NDArray
        Column-normalised array of same shape.
    """
    col_sums = B.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums == 0, 1.0, col_sums)  # avoid div-by-zero
    return B / col_sums


# ── Free energy ───────────────────────────────────────────────────────────────

def variational_free_energy(
    beliefs: NDArray,
    likelihood: NDArray,
    observation: NDArray,
    prior: NDArray,
) -> float:
    """Compute variational free energy F = complexity - accuracy.

    This is the quantity the agent minimises; it upper-bounds surprise
    (negative log model evidence).

    F = KL[ Q(s) || P(s) ] - E_{Q(s)}[ log P(o | s) ]
      = complexity - accuracy

    Parameters
    ----------
    beliefs:
        Posterior beliefs Q(s) over hidden states, shape (n_states,).
        Must sum to 1.
    likelihood:
        A matrix P(o | s), shape (n_obs, n_states).
    observation:
        One-hot observation vector, shape (n_obs,).
    prior:
        Prior P(s), shape (n_states,). Typically the transition prediction.

    Returns
    -------
    float
        Scalar free energy value. Lower is better.

    Notes
    -----
    The KL divergence term penalises beliefs that deviate from the prior
    (complexity cost). The accuracy term rewards beliefs that explain the
    current observation. At equilibrium these trade off optimally.
    """
    # Accuracy: E_{Q(s)}[ log P(o | s) ]
    log_likelihood = log_stable(likelihood)                    # (n_obs, n_states)
    accuracy = beliefs @ log_likelihood.T @ observation        # scalar

    # Complexity: KL[ Q(s) || P(s) ]
    kl = np.sum(beliefs * (log_stable(beliefs) - log_stable(prior)))

    return float(kl - accuracy)


def kl_divergence(q: NDArray, p: NDArray) -> float:
    """KL divergence KL[Q || P] for discrete distributions.

    Parameters
    ----------
    q:
        Approximate posterior, shape (n,). Must sum to 1.
    p:
        Prior or target distribution, shape (n,). Must sum to 1.

    Returns
    -------
    float
        Non-negative scalar; zero iff q == p.
    """
    return float(np.sum(q * (log_stable(q) - log_stable(p))))


# ── Belief updating ───────────────────────────────────────────────────────────

def update_beliefs(
    prior_beliefs: NDArray,
    likelihood: NDArray,
    observation: NDArray,
    omega: float = 1.0,
) -> NDArray:
    """Update hidden state beliefs given a new observation (Bayes rule).

    This implements the core perceptual inference step of Active Inference.
    The precision parameter *omega* scales the influence of the likelihood
    relative to the prior — the central mechanism of interoceptive precision
    weighting in this model.

    Q(s_t) ∝ softmax( omega * log A^T o_t + log B Q(s_{t-1}) )

    Parameters
    ----------
    prior_beliefs:
        Predicted beliefs from the previous timestep (B @ Q_{t-1}),
        shape (n_states,).
    likelihood:
        A matrix, shape (n_obs, n_states).
    observation:
        One-hot or soft observation vector, shape (n_obs,).
    omega:
        Interoceptive precision in [0, 1]. When omega → 0, the update
        is driven entirely by the prior (precision collapse); when
        omega = 1, the likelihood has full weight.

    Returns
    -------
    NDArray
        Updated posterior Q(s_t), shape (n_states,), sums to 1.
    """
    log_prior = log_stable(prior_beliefs)
    log_lik = omega * (log_stable(likelihood).T @ observation)
    return softmax(log_prior + log_lik)


# ── Policy selection ──────────────────────────────────────────────────────────

def expected_free_energy(
    beliefs: NDArray,
    likelihood: NDArray,
    preferences: NDArray,
    transition: NDArray,
    n_steps: int = 1,
) -> NDArray:
    """Compute expected free energy G for each action/policy.

    G(π) = -E_{Q(o,s|π)}[ log P(o) ] + KL[ Q(s|π) || P(s) ]
         ≈ epistemic_value + pragmatic_value

    Parameters
    ----------
    beliefs:
        Current posterior Q(s_t), shape (n_states,).
    likelihood:
        A matrix, shape (n_obs, n_states).
    preferences:
        C matrix (log prior preferences over observations),
        shape (n_obs,).
    transition:
        B matrix for a specific action, shape (n_states, n_states).
    n_steps:
        Planning horizon. Currently supports 1-step lookahead.

    Returns
    -------
    NDArray
        Expected free energy scalar for this policy.
    """
    # Predicted next state
    predicted_state = transition @ beliefs                     # (n_states,)

    # Predicted observation
    predicted_obs = likelihood @ predicted_state               # (n_obs,)

    # Pragmatic value: alignment with preferences
    pragmatic = predicted_obs @ preferences                    # scalar

    # Epistemic value: information gain (negative entropy of predicted obs)
    epistemic = -np.sum(predicted_obs * log_stable(predicted_obs))

    return np.array([-(pragmatic + epistemic)])


def policy_posterior(
    expected_free_energies: NDArray,
    gamma: float = 16.0,
) -> NDArray:
    """Softmax policy selection weighted by inverse temperature *gamma*.

    P(π) ∝ exp(-gamma * G(π))

    Parameters
    ----------
    expected_free_energies:
        G values per policy, shape (n_policies,).
    gamma:
        Precision over policies (inverse temperature). Higher values
        make policy selection more deterministic.

    Returns
    -------
    NDArray
        Policy posterior, shape (n_policies,), sums to 1.
    """
    return softmax(-gamma * expected_free_energies)
