"""The redesigned core (see design/): parameter registry, trajectory as a chain of segments, and (later phases) observables, sources and
the information accumulator. Held to the golden record of the previous engine (`tests/golden`, `tests/test_golden.py`), which has been removed.

Phase 1: `params` (what is estimated), `trajectory` (where the bodies are and how the state depends on the parameters), `compile`
(Scenario -> trajectory and registry, for the closed-form dynamics)."""

import jax

jax.config.update("jax_enable_x64", True)
