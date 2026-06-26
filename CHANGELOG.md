# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project uses [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Planned
- Continuous observation space support (Gaussian likelihood mapping)
- HGF (Hierarchical Gaussian Filter) comparison baseline
- Empirical dataset loading utilities (WESAD, DEAP)
- Sphinx documentation site
- PyPI release

---

## [0.1.0] — 2026-01-01

### Added
- `interoceptive_precision.core` — numerically stable Active Inference
  primitives: softmax, log_stable, normalise_rows, normalise_cols,
  variational_free_energy, kl_divergence, update_beliefs,
  expected_free_energy, policy_posterior
- `interoceptive_precision.agents.matrices` — A, B, C matrix builders
  with full docstrings and biophysical rationale per entry
- `interoceptive_precision.agents.single_level.SingleLevelAgent` —
  flat baseline Active Inference agent with fixed omega
- `interoceptive_precision.agents.hierarchical.HierarchicalPrecisionAgent` —
  two-level hierarchical agent; core scientific contribution
- `interoceptive_precision.inference.inverter.ModelInverter` —
  variational Laplace inversion via L-BFGS-B with multiple restarts;
  fits omega from physiological observation sequences
- `interoceptive_precision.simulation.generator.SyntheticDataGenerator` —
  ground-truth synthetic physiological data from the generative model
- `interoceptive_precision.simulation.interventions.InterventionSimulator` —
  three intervention types (peripheral dampening, top-down recalibration,
  prior flattening) swept across timing points
- `interoceptive_precision.analysis.model_comparison.BayesianModelSelector` —
  random-effects BMS with protected exceedance probabilities
- `interoceptive_precision.visualization` — six publication-quality
  figure functions targeting PLOS Computational Biology guidelines
- Full test suite: 30+ unit tests covering core math, matrix builders,
  agent behaviour, and end-to-end integration
- `examples/full_pipeline.py` — complete runnable pipeline
- `pyproject.toml` with dev and docs extras
- `CITATION.cff` machine-readable citation

### Design decisions
- All randomness flows through seeded `np.random.Generator` instances
  for full reproducibility
- Agents are stateless between `run()` calls; call `reset()` to
  re-seed the RNG without changing parameters
- omega setter on `SingleLevelAgent` rebuilds A matrix immediately,
  so `HierarchicalPrecisionAgent` can inject precision mid-run
  without creating a new agent object
- Log model evidence is stored as `log_evidence = -free_energy_at_convergence`
  following the sign convention in Stephan et al. (2009)
