"""
interoceptive_precision
=======================

A hierarchical Active Inference model of interoceptive precision collapse
in compulsive behaviour, implementing the theoretical framework described in:

    "Interoceptive Precision Collapse: A Hierarchical Active Inference
     Model of Compulsive Sexual Behavior"

The package provides three levels of API:

High-level (recommended starting point)
----------------------------------------
>>> from interoceptive_precision import HierarchicalPrecisionAgent
>>> agent = HierarchicalPrecisionAgent(omega_0=0.8)
>>> results = agent.run(n_trials=100)

Mid-level (compose your own pipeline)
---------------------------------------
>>> from interoceptive_precision.agents import Level1Agent, Level2Calibrator
>>> from interoceptive_precision.inference import ModelInverter
>>> from interoceptive_precision.simulation import SyntheticDataGenerator

Low-level (extend the model)
------------------------------
>>> from interoceptive_precision.agents.matrices import (
...     build_likelihood_matrix,
...     build_transition_matrix,
...     build_preference_matrix,
... )

References
----------
Friston, K. (2010). The free-energy principle: a unified brain theory?
    Nature Reviews Neuroscience, 11(2), 127-138.

Seth, A. K., & Friston, K. J. (2016). Active interoceptive inference
    and the emotional brain. Philosophical Transactions of the Royal
    Society B, 371(1708), 20160007.

Parr, T., & Friston, K. J. (2019). Generalised free energy and active
    inference. Biological Cybernetics, 113(5), 495-513.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("interoceptive-precision")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"

__author__ = "Your Name"
__license__ = "MIT"

# ── Public API ────────────────────────────────────────────────────────────────
from interoceptive_precision.agents.hierarchical import HierarchicalPrecisionAgent
from interoceptive_precision.agents.single_level import SingleLevelAgent
from interoceptive_precision.inference.inverter import ModelInverter
from interoceptive_precision.simulation.generator import SyntheticDataGenerator
from interoceptive_precision.simulation.interventions import InterventionSimulator
from interoceptive_precision.analysis.model_comparison import BayesianModelSelector

__all__ = [
    "HierarchicalPrecisionAgent",
    "SingleLevelAgent",
    "ModelInverter",
    "SyntheticDataGenerator",
    "InterventionSimulator",
    "BayesianModelSelector",
    "__version__",
]
