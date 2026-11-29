@AGENTS.md

# gogo and DBE-P

gogo is a **consumer** of the dynamics back-end protocol (DBE-P, package `dbep`). It never integrates a numeric segment and never differentiates through a back-end's integrator.
Back-ends (gogo's own analytic segments in `gogo/backends/`, the numeric propagator `didi`) provide the state, the Jacobians and the dense output; gogo composes them.
Read `design/dbep-migration.md` (decisions and order of work) and the protocol, `docs/DBE-P.md` in the dbep repository (https://github.com/ruaraidh/dbep), sections 8, 11
and 12, before changing `gogo/core`. The spec is not in this repository: if no checkout of dbep is at hand, ask for one rather than work from memory.

## Rules for the migration (they override older habits in this repository)

* **gogo core imports `dbep`, not `didi` and not `gogo.backends`.** A back-end is built outside the core (in the scenario layer or in an example) and handed to it. Only glue code and examples import `didi`.
* **The analytic back-ends live in `gogo/backends/`** (cruise, Kepler, secular J2, the planetocentric flyby arc) and import only `dbep` and gogo's dynamics, so they can move to didi later.
* **State coordinates are gogo's choice.** At model construction gogo builds a `StateRequest` and a `Requires`, builds the back-end with the request, calls `dbep.check`, and binds its parameter registry
  (names, priors, scaling, which are estimated) to the descriptor's names. It needs no ephemeris to convert states. Priors and process noise are expressed in the requested coordinates.
* **Axes:** DBE-P states are in ICRF axes only. gogo's `equatorial` axes are declared as ICRF; a back-end with ecliptic native axes (the flyby arc) rotates to ICRF internally. gogo never
  converts a state returned by a back-end; `gogo/frames.py` converts what the user gives (initial states, priors) once, and may rotate a reported covariance into the user's axes.
* **Composition is gogo's job** (DBE-P section 12): chain the `J["z"]`, accumulate parameter and control sensitivities, form observation Jacobians from `dense(..., partials=True)`, use the epoch rule
  (section 12, rule 7) for boundary epochs and manoeuvre times, add process noise at step boundaries.
* **Gradients through the information accumulator treat the returned Jacobians as constants.** Gradients with respect to pass duration, observation accuracy and missing passes are gogo's own.
* **Scaling of badly conditioned slices (GM against position in km) is the registry's job**, not the back-end's.
* **Units:** km, s, kg. Times in gogo's interface stay `Duration`s; inside gogo, seconds since the scenario start. The boundary to a back-end adds the start epoch (TDB seconds past
  J2000): `gogo.epoch.seconds_past_j2000` converts the UTC start epoch to TDB with the leap seconds (the same table as `didi.timescales`, checked by a test).
* **Golden tests: strict for refactors, re-recorded for intended physics changes** (AGENTS.md, "Golden results"). Nothing in the legacy numerical path (`gogo/core/numeric.py`, `_dop853.py`)
  is removed until its replacement passes the independent checks (finite differences, invariance, oracle integrations with the same forces) and the benchmark is no slower than
  stated in the migration plan. Where the maths is unchanged (the analytic back-ends, steps G0, G1, the frames work) the golden tests hold at the existing family tolerances.
  The legacy numerical path is not wrapped as a back-end: proximity operations move to didi directly.
* **One environment:** the planets, the Earth's orbit and its rotation are the scenario environment's (`gogo/backends/environment.py`: didi's `DidiEnvironment`, DE440 and its Earth
  rotation), registered as the core's factory; outside the core, `gogo/ephemeris.py` reads the same instance. gogo has no planet or Earth-rotation model of its own (removed in G3).
* Orientation-dependent observations (landmarks, lidar) use the scenario environment's `BODY:<B>` axes (DBE-P 0.9: `env.pose`, `dbep.transform`); gogo does not carry its own orientation model.

## Checks before you finish a migration step

```bash
export PYTHONPATH=.:tests
python3 -m pytest -q tests/test_dbep_consumer.py     # the consumer tests (conformance of every back-end gogo uses; chain and observation Jacobians against finite differences)
python3 -m pytest -q tests/test_golden.py            # parity with the golden results
```
Then the checks listed in AGENTS.md (settings reference, doc links, mkdocs build). Update `docs/architecture.md` and `design/dbep-migration.md` when a step is done.
