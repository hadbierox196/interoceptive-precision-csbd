"""
interoceptive_precision.agents
==============================

Agent implementations for the hierarchical Active Inference model.

Public classes
--------------
HierarchicalPrecisionAgent
    The full two-level hierarchical model. This is the primary agent
    and the central scientific contribution of the package.

SingleLevelAgent
    Flat baseline agent with fixed precision. Used for formal model
    comparison via BayesianModelSelector.
"""

from interoceptive_precision.agents.single_level import (
    SingleLevelAgent,
    SingleLevelAgentConfig,
    AgentRunResults,
)
from interoceptive_precision.agents.hierarchical import (
    HierarchicalPrecisionAgent,
    HierarchicalAgentRunResults,
)
from interoceptive_precision.agents.matrices import (
    build_likelihood_matrix,
    build_transition_matrix,
    build_preference_matrix,
    N_STATES,
    N_AROUSAL_STATES,
    N_CUE_CONTEXTS,
    N_HRV_BINS,
    N_EDA_BINS,
    N_PUPIL_BINS,
)

__all__ = [
    "HierarchicalPrecisionAgent",
    "HierarchicalAgentRunResults",
    "SingleLevelAgent",
    "SingleLevelAgentConfig",
    "AgentRunResults",
    "build_likelihood_matrix",
    "build_transition_matrix",
    "build_preference_matrix",
    "N_STATES",
    "N_AROUSAL_STATES",
    "N_CUE_CONTEXTS",
    "N_HRV_BINS",
    "N_EDA_BINS",
    "N_PUPIL_BINS",
]
