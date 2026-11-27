@AGENTS.md

# gogo and DBE-P

gogo is a **consumer** of the dynamics back-end protocol (DBE-P, package `dbep`). It never integrates a numeric segment and never differentiates through a back-end's integrator.
Back-ends (the numeric propagator `didi`, analytic Kepler arcs) provide the state, the Jacobians and the dense output; gogo composes them. Read `design/dbep-migration.md`
(the order of work) and `dbep/docs/DBE-P.md` sections 8, 11 and 12 before changing `gogo/core`.

## Rules for the migration (they override older habits in this repository)

* **gogo core imports `dbep`, not `didi`.** A back-end is built outside the core (in the scenario layer or in an example) and handed to it. Only glue code and examples import `didi`.
* **State coordinates are gogo's choice.** At model construction gogo builds a `StateRequest` and a `Requires`, builds the back-end with the request, calls `dbep.check`, and binds its parameter registry
  (names, priors, scaling, which are estimated) to the descriptor's names. It needs no ephemeris to convert states. Priors and process noise are expressed in the requested coordinates.
* **Composition is gogo's job** (DBE-P section 12): chain the `J["z"]`, accumulate parameter and control sensitivities, form observation Jacobians from `dense(..., partials=True)`, use the epoch rule
  (section 12, rule 7) for boundary epochs and manoeuvre times, add process noise at step boundaries.
* **Gradients through the information accumulator treat the returned Jacobians as constants.** Gradients with respect to pass duration, observation accuracy and missing passes are gogo's own.
* **Scaling of badly conditioned slices (GM against position in km) is the registry's job**, not the back-end's.
* **Units:** km, s, kg. Times in gogo's interface stay `Duration`s; the conversion to TDB seconds past J2000 is at the boundary to the back-end.
* **Parity before removal.** Nothing in the legacy numerical path (`gogo/core/numeric.py`, `_dop853.py`) is removed until the golden tests (`tests/golden`) agree with the back-end route to a stated tolerance and the
  benchmark is no slower than stated in the migration plan.
* Orientation-dependent observations (landmarks, lidar) use the back-end's `orientation()` capability; gogo does not carry its own orientation model.

## Checks before you finish a migration step

```bash
export PYTHONPATH=.:tests
python3 -m pytest -q tests/test_dbep_consumer.py     # the consumer tests (conformance of every back-end gogo uses; chain and observation Jacobians against finite differences)
python3 -m pytest -q tests/test_golden.py            # parity with the golden results
```
Then the checks listed in AGENTS.md (settings reference, doc links, mkdocs build). Update `docs/architecture.md` and `design/dbep-migration.md` when a step is done.
