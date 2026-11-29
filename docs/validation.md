# Validation and tests

530 tests are collected (`PYTHONPATH=.:tests pytest -q`; run one pytest process per file). The strategy is that every fast result is
checked against an **independent** slow one.

## Three levels of reference

1. **Autodiff vs analytic partials.** Sensitivities from `jacfwd` against the analytic partials of the reference to
   1e-10 (cruise) / 1e-6 (observables on cruise and Kepler); the STM from the closed-form Kepler propagation against
   the variational STM from DOP853 at rtol 1e-13 to 1e-9.
2. **Engine vs reference solver** (`gogo.reference`, explicit numpy augmented system, independent dynamics, quadrature and
   bias handling): ≤ 6e-6 relative on all notebook scenarios, ≤ 2e-5 with dropouts, profiles, events and
   two-station passes (typically 2e-7); Earth orbiter 1e-3 against the reference, 2e-5 against the 50-digit solution (limited by the
   reference quadrature).
3. **50-digit arithmetic** (`reference.covariance_mp`, mpmath): the trusted baseline at ill-conditioned epochs; the engine
   agrees to ≤ 5e-6.

## Gradients

All autodiff gradients (pass start, end, weight, profile knots, event weight and epoch, bias priors) are compared with finite
differences.

## Test files

| File | Covers |
|---|---|
| `test_reference` | reference solver, mpmath baseline |
| `test_scenario`, `test_visibility`, `test_profile` | settings, windows, weight profiles |
| `test_core_trajectory` | the redesigned core, phase 1: parameter registry, trajectory chain (state, sensitivity and prior against the current engine, chain rule against `jax.jacfwd`, independent DOP853 finite differences) |
| `test_core_evolution` | the redesigned core, phase 2: evolution of the seven closed-form golden cases against the record, the arrival rule and latency (streaming, batch, events, sweep, gradient), shared biases, formations, a registered observable, the legacy engine's refusal of latency |
| `test_core_impulses` | the redesigned core, phase 3: manoeuvres and random accelerations against the record, impulse sensitivity against DOP853, the correlated (Gauss-Markov) block and its limits, composition with latency and events |
| `test_core_proximity` | the redesigned core, phase 4: proximity cases against the record, the relative numeric chain, the handover of a heliocentric cruise to proximity operations (chain rule, DOP853 finite differences of the whole flight, continuity), composition with latency |
| `test_core_flyby` | the redesigned core, phase 5: the flyby against the record (evolution, B-plane), the patched chain against `jax.jacfwd`, and an independent DOP853 integration of a flyby with a manoeuvre and random accelerations inside the planetocentric arc (sensitivities, covariance), B-plane knowledge with impulses, Monte Carlo of the chain |
| `test_core_analysis` | the redesigned core, phase 6: dropout, ranking, greedy, noise-scaling records, scenario-level studies against the legacy engine (gradients, sweeps, Monte Carlo, optimum), derivatives against finite differences, late data not part of a study, studies on a flyby with impulses |
| `test_core_switch` | the redesigned core, phase 7: every public function defaults to the core engine, the previous engine agrees, the helpers that replaced the engine internals in the notebooks |
| `test_golden` | regression of every engine family against recorded results (`tests/golden`); with `GOGO_ENGINE=core` the parity test of the engine redesign (see `design/implementation-plan.md`) |
| `test_engine_reference`, `test_kepler` | engine vs the reference solver (knowledge, gradients against finite differences, quadrature independence, the high-precision baseline), Kepler arc and STM |
| `test_backends` | gogo's analytic segments as DBE-P back-ends: the dbep conformance suite on every segment, agreement with the chain's transition, the flyby arc converted to the Sun, the scenario environment is didi's one instance |
| `test_dbep_consumer` | gogo as a DBE-P consumer: the chain steps through registered back-ends, refusals, observation Jacobians against finite differences of the pipeline |
| `test_frames_invariance` | the same scenario in ecliptic or equatorial axes gives the same knowledge (epoch state, manoeuvres, proximity), with a check that fails when a manoeuvre is not rotated |
| `test_core_chain`, `test_core_nominal` | an explicit chain (`Arc`, `Patch`, `Planetocentric`) against independent integrations, continuity at every patch; pass windows from the core's own nominal motion for every kind of motion |
| `test_rtn_noise` | random accelerations in RTN axes: the rotated prior of each interval against an independent orbit, correlated noise per axis, isotropic RTN equals inertial |
| `test_manoeuvre_time` | manoeuvre time errors (DBE-P rule 7): the time column against finite differences of an independent integration and against `jax.jacfwd`, a burn inside a flyby's planetocentric arc |
| `test_proximity_noise` | noise and time errors in proximity operations: cache columns against an independent integration, RTN about the small body, arrivals |
| `test_lunar` | lunar orbiters: two-body motion about the Moon, stations and the Earth in the Moon-centred frame, independent link geometry, passes cut where the Moon hides the spacecraft |
| `test_landmarks` | landmarks on the Moon: the direction to an independently computed landmark, sensitivities to the landmark and the Moon's orientation against finite differences, the elevation mask |
| `test_spec`, `test_studies`, `test_results` | the interface (durations, checks, lowering, every golden case round trip), studies as `Scenario` methods, named results with tables and figures, generated interface reference current |
| `test_cache` | the persistent compilation cache helper |
| `test_observables` | observables, events, the **extension contract** (a user observable registered from the test) |
| `test_orbiter`, `test_rtn` | Earth orbiter, RTN |
| `test_phase3`, `test_metrics` | dropouts, gradients, sweeps, elements, correlations |
| `test_bodies`, `test_optimize` | several bodies, optimiser |
| `test_manoeuvre`, `test_nuisance` | manoeuvres, accelerations, shared biases |
| `test_j2` | secular J2: engine vs an independent element-form implementation, vs the full-J2 numerical reference, sun-synchronous node rate, no singularity |
| `test_arc_cache` | the reader of cached arcs: quintic Hermite interpolation exact for quintics, the arc that contains an epoch (padding never read), grid step, nominal step |
| `test_proximity_arcs` | arcs joined by manoeuvres (didi's cache): state and manoeuvre-size sensitivities vs an independent DOP853 of the same forces with the same velocity changes, grid step, design of a chain of arcs, parameter layout, knowledge with manoeuvres, refusal of other bodies, `arc_sequence` through arbitrary Sun-frame waypoints (height solved for a closest approach, warnings for an impact, the mirror branch and a manoeuvre inside a pass) |
| `test_state`, `test_epoch`, `test_smallbody` | state forms and priors (cartesian, Kepler, radii; any origin and axes), required essentials and their errors, epochs and the Earth's position from the date, small body and proximity spacecraft settings, the design hand-over (`design.state`, `design.manoeuvres`) |
| `test_settings_docs` | every settings field has a description; the generated settings reference page is up to date |
| `test_frames` | frame vocabulary and definitions (every frame has one, errors list valid words), axes rotation, state/vector/covariance conversion, generated guide section current |
| `test_guide_code` | the python code blocks of "Building a scenario" and "Recipes" run |
| `test_proximity` | asteroid case: relative arc and sensitivities vs an independent DOP853, heliocentric composition and Jacobian structure, SRP, links separate body and relative state, prior forms, shared biases, errors |
| `test_presets` | noise presets, overrides, unknown names, the deep-space preset equals the former defaults |
| `test_flyby` | hyperbolic propagation and flyby engine vs a DOP853 reference, design, B-plane Jacobian, amplification, linearity check, `target_angles` |

## Not validated

Real data and real OD software: the tool is a formal covariance analysis and has not been compared with a fit of actual
tracking data or with GODOT. This is a reasonable next validation.

## Continuous integration

`.gitlab-ci.yml` runs the suite on every merge request and on the default branch (one parallel job per test file, so the
wall-clock time is that of the slowest file; a check fails if a new test file is not in the job matrix), builds the documentation with `mkdocs build --strict`
(a broken link fails the pipeline) and publishes it with GitLab Pages from the default branch. The notebooks are not
executed in CI: their outputs are stored in the repository.
