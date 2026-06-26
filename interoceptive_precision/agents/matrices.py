"""
interoceptive_precision.agents.matrices
========================================

Builders for the three matrices that fully specify the discrete Active
Inference generative model:

    A  —  likelihood  P(o | s)           shape (n_obs, n_states)
    B  —  transitions P(s' | s, u)       shape (n_states, n_states, n_actions)
    C  —  preferences log P(o)           shape (n_obs,)

Each builder is a pure function: same inputs → same output, no side
effects. This makes the generative model fully reproducible and easy
to test in isolation.

Hidden state space
------------------
Level 1 encodes arousal × cue-context:

    State 0  —  low arousal,          cue absent
    State 1  —  moderate arousal,     cue absent
    State 2  —  compulsive drive,     cue absent
    State 3  —  low arousal,          cue present
    State 4  —  moderate arousal,     cue present
    State 5  —  compulsive drive,     cue present   ← absorbing attractor

Observation space
-----------------
Three physiological modalities, each discretised into bins:

    Modality 0  —  HRV RMSSD   (high / medium / low)
    Modality 1  —  EDA tonic   (low / medium / high)
    Modality 2  —  Pupil size  (small / medium / large)

The full observation vector is the Cartesian product: 3 × 3 × 3 = 27
possible joint observations. In practice a factorised likelihood is used
(see build_likelihood_matrix).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from interoceptive_precision.core import normalise_rows, normalise_cols

def _normalise_A(A: NDArray) -> NDArray:
    """Normalise A matrix so each column sums to 1.

    In Active Inference convention, A[:, s] = P(o | s=s) is a valid
    probability distribution over observations. Each column (not row)
    must therefore sum to 1.
    """
    col_sums = A.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums == 0, 1.0, col_sums)
    return A / col_sums


# ── Constants ─────────────────────────────────────────────────────────────────

N_AROUSAL_STATES: int = 3          # low / moderate / compulsive_drive
N_CUE_CONTEXTS: int = 2            # cue_absent / cue_present
N_STATES: int = N_AROUSAL_STATES * N_CUE_CONTEXTS   # = 6

N_HRV_BINS: int = 3               # high / medium / low  (RMSSD)
N_EDA_BINS: int = 3               # low  / medium / high (tonic SCL)
N_PUPIL_BINS: int = 3             # small / medium / large

# Indices into the state vector
LOW_AROUSAL_CUE_ABSENT: int = 0
MOD_AROUSAL_CUE_ABSENT: int = 1
COMP_DRIVE_CUE_ABSENT: int = 2
LOW_AROUSAL_CUE_PRESENT: int = 3
MOD_AROUSAL_CUE_PRESENT: int = 4
COMP_DRIVE_CUE_PRESENT: int = 5   # absorbing attractor


# ── Likelihood matrix A ───────────────────────────────────────────────────────

def build_likelihood_matrix(omega: float) -> NDArray:
    """Build the precision-weighted likelihood matrix A.

    A[o, s] = P(observation_bin=o | hidden_state=s, omega)

    The precision parameter *omega* controls the sharpness of the mapping:
    - omega → 1.0: each state produces a distinctive, informative observation
    - omega → 0.0: all states produce the same flat observation distribution
                   (precision collapse — observations carry no information)

    This is implemented as a convex mixture:

        A(omega) = omega * A_sharp + (1 - omega) * A_uniform

    where A_sharp is the ideally informative mapping and A_uniform is
    1/n_obs (maximum entropy).

    Parameters
    ----------
    omega:
        Interoceptive precision in [0, 1].

    Returns
    -------
    NDArray
        Likelihood matrix of shape (N_HRV_BINS * N_EDA_BINS * N_PUPIL_BINS,
        N_STATES) = (27, 6). Each column sums to 1 (valid probability
        distribution over observations given each state).

    Notes
    -----
    The biophysical rationale for each column entry:

    HRV is highest (high RMSSD → parasympathetic dominance) in low arousal
    states and lowest in the compulsive drive state, where sympathetic
    activation suppresses HRV — consistent with empirical literature on
    HRV reduction under compulsive urge [CITATION NEEDED].

    EDA is lowest in low arousal and highest in the compulsive drive state,
    reflecting sympathetic skin conductance elevation.

    Pupil size tracks arousal via the locus coeruleus–norepinephrine system.
    """
    if not 0.0 <= omega <= 1.0:
        raise ValueError(f"omega must be in [0, 1], got {omega}")

    n_obs = N_HRV_BINS * N_EDA_BINS * N_PUPIL_BINS  # 27

    # ── Ideally informative (sharp) A matrix ──────────────────────────────────
    # Rows = observation bins (flattened HRV × EDA × Pupil)
    # Cols = hidden states
    # Built as three factorised modality mappings then combined.

    # HRV: rows are [high_rmssd, med_rmssd, low_rmssd]
    # High RMSSD → low arousal; low RMSSD → compulsive drive
    A_hrv_sharp = np.array([
        #   LA_abs  MA_abs  CD_abs  LA_pres  MA_pres  CD_pres
        [0.75,   0.20,   0.05,   0.70,    0.15,    0.05],  # high RMSSD
        [0.20,   0.60,   0.20,   0.20,    0.65,    0.15],  # med  RMSSD
        [0.05,   0.20,   0.75,   0.10,    0.20,    0.80],  # low  RMSSD
    ])

    # EDA: rows are [low_scl, med_scl, high_scl]
    # High SCL → compulsive drive / cue present
    A_eda_sharp = np.array([
        [0.75,   0.20,   0.05,   0.60,    0.15,    0.05],  # low  SCL
        [0.20,   0.60,   0.20,   0.25,    0.65,    0.15],  # med  SCL
        [0.05,   0.20,   0.75,   0.15,    0.20,    0.80],  # high SCL
    ])

    # Pupil: rows are [small, medium, large]
    A_pupil_sharp = np.array([
        [0.70,   0.20,   0.05,   0.65,    0.15,    0.05],  # small
        [0.25,   0.60,   0.25,   0.25,    0.65,    0.20],  # medium
        [0.05,   0.20,   0.70,   0.10,    0.20,    0.75],  # large
    ])

    # Outer product to get joint likelihood (factorised approximation)
    A_sharp = np.einsum("is,js,ks->ijks", A_hrv_sharp, A_eda_sharp, A_pupil_sharp)
    A_sharp = A_sharp.reshape(n_obs, N_STATES)
    A_sharp = _normalise_A(A_sharp)

    # ── Uniform (maximum entropy) A matrix ────────────────────────────────────
    A_uniform = np.ones((n_obs, N_STATES)) / n_obs   # each col sums to 1

    # ── Precision-weighted mixture ────────────────────────────────────────────
    A = omega * A_sharp + (1.0 - omega) * A_uniform

    # Final normalisation to guard against floating point drift
    A = _normalise_A(A)
    return A


# ── Transition matrix B ───────────────────────────────────────────────────────

def build_transition_matrix(
    absorbing_prob: float = 0.85,
    cue_transition_prob: float = 0.30,
) -> NDArray:
    """Build the hidden state transition matrix B.

    B[:, :, u] = P(s_{t+1} | s_t, action=u)

    Two actions are defined:
        Action 0  —  resist  (attempt to inhibit arousal escalation)
        Action 1  —  engage  (approach / continue engaging with cue)

    The compulsive drive state (states 2 and 5) is implemented as a
    near-absorbing attractor: once entered, the self-transition probability
    is *absorbing_prob*, making it difficult to escape — a computational
    formalisation of the subjective irresistibility of compulsive urges.

    Parameters
    ----------
    absorbing_prob:
        Self-transition probability for the compulsive drive state.
        Must be in [0.5, 1.0]. Default 0.85 reflects empirical
        difficulty of disengaging from compulsive urge states.
    cue_transition_prob:
        Probability of transitioning to cue-present context states
        when a cue is encountered. Default 0.30.

    Returns
    -------
    NDArray
        Transition tensor of shape (N_STATES, N_STATES, N_ACTIONS=2).
        B[:, s, u] is a valid probability distribution (sums to 1)
        representing P(s' | s=s, action=u).
    """
    if not 0.5 <= absorbing_prob <= 1.0:
        raise ValueError(f"absorbing_prob must be in [0.5, 1.0], got {absorbing_prob}")

    n_actions = 2
    B = np.zeros((N_STATES, N_STATES, n_actions))

    escape = (1.0 - absorbing_prob) / (N_STATES - 1)

    for u in range(n_actions):
        # Default: diagonal (stay in same state)
        B[:, :, u] = np.eye(N_STATES) * 0.60

        # Cue-absent states: resist action keeps low arousal stable
        if u == 0:  # resist
            B[LOW_AROUSAL_CUE_ABSENT,  LOW_AROUSAL_CUE_ABSENT,  u] = 0.80
            B[MOD_AROUSAL_CUE_ABSENT,  MOD_AROUSAL_CUE_ABSENT,  u] = 0.65
            B[LOW_AROUSAL_CUE_ABSENT,  MOD_AROUSAL_CUE_ABSENT,  u] = 0.25
            B[COMP_DRIVE_CUE_ABSENT,   COMP_DRIVE_CUE_ABSENT,   u] = absorbing_prob
            B[MOD_AROUSAL_CUE_ABSENT,  COMP_DRIVE_CUE_ABSENT,   u] = escape
            B[LOW_AROUSAL_CUE_ABSENT,  COMP_DRIVE_CUE_ABSENT,   u] = escape

        else:       # engage
            B[MOD_AROUSAL_CUE_ABSENT,  LOW_AROUSAL_CUE_ABSENT,  u] = 0.50
            B[COMP_DRIVE_CUE_ABSENT,   MOD_AROUSAL_CUE_ABSENT,  u] = 0.40
            B[COMP_DRIVE_CUE_ABSENT,   COMP_DRIVE_CUE_ABSENT,   u] = absorbing_prob

        # Cue-present states mirror cue-absent with higher escalation
        B[LOW_AROUSAL_CUE_PRESENT,  LOW_AROUSAL_CUE_PRESENT,  u] = 0.70
        B[MOD_AROUSAL_CUE_PRESENT,  LOW_AROUSAL_CUE_PRESENT,  u] = 0.20
        B[COMP_DRIVE_CUE_PRESENT,   MOD_AROUSAL_CUE_PRESENT,  u] = 0.35
        B[COMP_DRIVE_CUE_PRESENT,   COMP_DRIVE_CUE_PRESENT,   u] = absorbing_prob

    # Normalise each column to ensure valid transition probabilities
    for u in range(n_actions):
        B[:, :, u] = normalise_cols(B[:, :, u])

    return B


# ── Preference matrix C ────────────────────────────────────────────────────────

def build_preference_matrix(
    compulsivity_score: float = 0.0,
    high_arousal_weight: float = 2.0,
) -> NDArray:
    """Build the log prior preference vector C (prior over observations).

    C encodes what the agent is trying to achieve — its preferences over
    observations. In this model, preferences for high-arousal observations
    are scaled by the compulsivity score, capturing the empirical finding
    that individuals with higher compulsivity assign greater motivational
    salience to arousal-associated interoceptive states.

    C[o] = log P(o) ∝ compulsivity_score * high_arousal_weight * I(o is high-arousal)

    Parameters
    ----------
    compulsivity_score:
        Normalised compulsivity severity in [0, 1]. Zero means no
        preference for high-arousal observations beyond chance;
        one means maximum preference weighting.
    high_arousal_weight:
        Scaling factor for high-arousal observation preference.
        Default 2.0 produces a 2:1 preference ratio at max compulsivity.

    Returns
    -------
    NDArray
        Log preference vector of shape (n_obs=27,). Not necessarily
        normalised (used as log-prior, not a probability).
    """
    if not 0.0 <= compulsivity_score <= 1.0:
        raise ValueError(
            f"compulsivity_score must be in [0, 1], got {compulsivity_score}"
        )

    n_obs = N_HRV_BINS * N_EDA_BINS * N_PUPIL_BINS  # 27
    C = np.zeros(n_obs)

    # Map observation indices to arousal level
    # Observation index encodes (hrv_bin, eda_bin, pupil_bin) as:
    # idx = hrv * 9 + eda * 3 + pupil
    # High arousal: low RMSSD (hrv_bin=2), high EDA (eda_bin=2), large pupil (pupil_bin=2)
    for hrv in range(N_HRV_BINS):
        for eda in range(N_EDA_BINS):
            for pupil in range(N_PUPIL_BINS):
                idx = hrv * N_EDA_BINS * N_PUPIL_BINS + eda * N_PUPIL_BINS + pupil
                # Arousal score: inverse HRV + EDA + pupil (each in 0-2)
                arousal_score = ((N_HRV_BINS - 1 - hrv) + eda + pupil) / (3 * 2)
                C[idx] = compulsivity_score * high_arousal_weight * arousal_score

    return C
