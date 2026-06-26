# Contributing

Contributions are welcome. This document describes the standards
expected for code, tests, and documentation in this package.

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/interoceptive-precision-csbd.git
cd interoceptive-precision-csbd
pip install -e ".[dev]"
```

---

## Code standards

**Style:** Black (line length 88) + Ruff for linting.

```bash
black interoceptive_precision tests
ruff check interoceptive_precision tests
```

**Types:** All public functions must have type annotations.
Run mypy before opening a PR:

```bash
mypy interoceptive_precision
```

**Docstrings:** NumPy style. Every public class and function must have:
- A one-line summary
- A Parameters section with types and descriptions
- A Returns section
- At least one Example in the Examples section

---

## Tests

Every new function or class must have a corresponding test.
Tests live in `tests/unit/` for isolated unit tests and
`tests/integration/` for end-to-end pipeline tests.

Run the full suite before opening a PR:

```bash
pytest --cov=interoceptive_precision --cov-report=term-missing
```

Coverage must not drop below 80%.

---

## Scientific integrity rules

These apply to all contributions without exception:

1. **No invented numbers.** If a parameter value is biologically
   motivated, cite the source in the docstring. If it is a free
   choice, document it as such.

2. **No silent defaults that change results.** If you change a
   default parameter value, note it in CHANGELOG.md and explain
   why in the PR description.

3. **Reproducibility.** Every stochastic function must accept a
   `seed` parameter. Every example must produce identical output
   when run with the same seed on the same platform.

4. **Identifiability before publication.** If you add a new free
   parameter, you must add a parameter recovery test showing
   r² > 0.80 on synthetic data before the PR will be merged.

---

## Adding a new intervention type

1. Add a new value to `InterventionType` enum in `simulation/interventions.py`
2. Implement `_apply_<your_intervention>()` as a private method
3. Add a branch to `_run_single_agent_with_intervention()`
4. Add a unit test in `tests/unit/test_agents.py`
5. Document the clinical analogue in the method docstring

---

## PR checklist

- [ ] `black` and `ruff` pass with no errors
- [ ] `mypy` passes with no errors
- [ ] All new public functions have NumPy-style docstrings
- [ ] New functionality has unit tests
- [ ] Coverage did not drop
- [ ] CHANGELOG.md updated under `[Unreleased]`
- [ ] If parameters changed: parameter table in `docs/source/model_specification.md` updated
