# gogo: becoming a DBE-P consumer

Status: plan, revised 2026-11-27 (supersedes the starter-kit version). Depends on `dbep` 0.9.0 (protocol `DBE-P/0.9`) and, from G3 on, on
didi steps 1 to 4 (`didi/MIGRATION.md`).

## Aim

gogo describes a scenario and computes knowledge. All dynamics reach the core through DBE-P back-ends: gogo's own analytic segments
(cruise, Kepler, secular J2, patched conic) and didi's numerical propagator. The legacy numerical path (`core/numeric.py`, `_dop853.py`)
is retired once proximity operations run on didi.

## Decisions (2026-11-27)

1. **Analytic back-ends first.** The consumer layer is built and tested against back-ends made from gogo's analytic segments. They are
   exact and are the maths the golden record was made with, so parity holds to rounding and a mismatch can only be a consumer bug.
   didi comes in afterwards, where differences of ephemeris and time scale are expected and are measured on their own.
2. **The analytic back-ends live in gogo for now**, in `gogo/backends/`, importing only `dbep` (and gogo's dynamics). They can move to
   didi later at little cost, because they depend on nothing else.
3. **Ecliptic axes stay in gogo's interface; DBE-P stays ICRF-only.** A back-end whose native axes are ecliptic (the planetocentric
   flyby arc) rotates to ICRF internally, by the fixed J2000 obliquity. gogo's `equatorial` axes (J2000 mean equator) are declared as
   ICRF: they differ by the frame bias, about 0.1 µrad, far below gogo's other approximations.
4. **Proximity goes straight to didi.** The legacy RK8 cache is not wrapped as a back-end: proximity operations use didi's integrated
   small body (didi step 4). This drops the earlier step G0 ("LegacyNumeric").

## Rules at the boundary

- **Time.** gogo's internal time stays "seconds since the scenario start". Back-ends take TDB seconds past J2000: the boundary adds the
  start epoch. Until G3 gogo treats UTC as TDB, as today (`gogo/epoch.py`), and every back-end is gogo's own, so nothing changes
  numerically. From G3 the boundary converts UTC to TDB (TT − UTC = 69.184 s since 2017, TDB − TT below 2 ms): the Earth moves by about
  2000 km in that time, so parity with the golden record is no longer to rounding (see Acceptance).
- **States.** gogo builds a `StateRequest` (centre and ICRF axes per slice) and never converts a state returned by a back-end. It still
  converts what the *user* gives (initial states, priors in ecliptic axes or Kepler elements) once, when the model is built
  (`gogo/frames.py`), and may rotate a *reported* covariance into the axes the user asked for. Those are inputs and presentation, not
  dynamics.
- **Names and units.** gogo's registry names (`probe.accel[0]`, `GM`, `Cr`) are bound to descriptor names (`gm:EROS`, `cr_a_m`) by the
  registry; DBE-P names contain no `.` or `,`. SRP: gogo's `Cr` with a fixed area-to-mass ratio in m²/kg maps to `cr_a_m` in km²/kg
  (`cr_a_m = Cr · A/m · 1e-6`); the registry carries the factor in its scaling.
- **Process noise** is already a set of impulse parameters at arc boundaries (`compile.py`), which is DBE-P's rule (section 12, rule 4).

## Order of work

**G0. Analytic back-ends.** `gogo/backends/analytic.py`: one back-end per segment type (`Cruise`, `Kepler`, `KeplerJ2`, `Planetocentric`)
with `step` from the existing `propagate`, `J["z"]` and `J["u"]["dv"]` from the existing transition matrix, `J["t"]` (zero natively: the
segments are autonomous) and `J["dt"]` (the flow derivative), exact `dense` output (an analytic arc is evaluated at any epoch, so there is no
interpolation error), centre conversion through `dbep.Converted` (the flyby planet's `planet_state` supplies the time terms) and the
ecliptic-to-ICRF rotation inside the planetocentric back-end. Time inputs in TDB seconds past J2000 (the planet's mean longitude is referred
to J2000 rather than to the scenario start). *Done when:* `check_meta`, `check_step_jacobians` (at an epoch in the scenario's decade, not
near t = 0), `check_dense` and `check_chaining` pass for every segment type, with tolerances stated in the step note, and a request for an
unsupported centre is refused at construction.

**G1. Consumer layer and composition (DBE-P section 12).** `gogo/core/backend.py`: build the `StateRequest` and `Requires` from the scenario,
build the back-ends outside the core, call `dbep.check`, bind the registry to the descriptor names. The chain (`core/trajectory.py`) takes
its arc transitions from back-end steps: chain `J["z"]`, accumulate impulse and parameter sensitivities, take observation Jacobians from
`dense(t, partials=True)`, apply the epoch rule (section 12, rule 7) at patches and manoeuvre times. *Done when:* the closed-form and flyby
golden cases pass at their **existing** tolerances (1e-9 and 1e-8: the maths is unchanged), the observation Jacobians agree with finite
differences of the whole pipeline (as in `dbep/examples/example_oscillator.py`), and the warm run time is no worse than today's
(`docs/performance.md`).

**G2. Proximity on didi** (needs didi steps 1 to 4). The proximity families (the spacecraft relative to a small body on a heliocentric
orbit, GM and SRP estimated, manoeuvres, the handover from a heliocentric cruise) use didi with the small body as an integrated body and
the spacecraft state requested relative to it. *Done when:* `dbep.check` passes at model construction, the proximity motion and its
sensitivities agree with an independent integration of the same forces, the proximity golden cases are re-recorded with a one-line reason (the
force models differ: didi has third bodies and DE440, the legacy cache has neither) and how far they moved is in the step note, and the benchmark (cost per scenario, memory of `dense(partials=True)`, compile time) is in `docs/performance.md`.

**G3. Time scale and ephemeris.** UTC to TDB at the boundary; gogo's own planet and Earth positions (Standish elements) compared with
didi's DE440 where a scenario uses both. *Done when:* the differences are measured and documented per golden family, the golden cases that
change are re-recorded in one commit with a one-line reason per family, and `core/numeric.py`, `_dop853.py` and their tests are removed (or kept as a frozen
oracle if the user asks).

**G4. Latency, manoeuvre times, process noise.** Ground latency (a delay per observation), manoeuvre and boundary epochs as estimated or
analysed parameters through section 12 rule 7, process noise through slice roles in the requested coordinates.

  *Process noise, decided (2026-11-29):* velocity noise only (no position noise: unknown forces change the velocity, and covariance analysis has no
  filter to keep humble); the velocity change of an interval stays at its middle (exact for the position at the end of the interval under a
  constant acceleration; DBE-P's step boundaries are not needed for it); and its 1-sigma may be given in the RTN axes of the nominal orbit
  (`AccelNoise(..., axes="rtn")`, one value or (R, T, N)). Done first, as its own step (below).

**G5. Orientation consumer.** Landmark and lidar observations through `backend.orientation(body, t, p)`: the rotation as a quaternion with
`J["p"]` for the estimated orientation parameters, combined with the state sensitivities as in the spec. Which package provides the
orientation model is an open DBE-P question (didi already has IAU models with the Moon's periodic terms).

## Progress

- **G0 done (2026-11-27).** `gogo/backends/analytic.py`: `SegmentBackend` (any segment with `propagate(x, dt)`: cruise, Kepler, KeplerJ2,
  Planetocentric; impulse `dv` at the start; `gm:<CENTRE>` differentiated on request; exact dense output; level 2), `GogoEnvironment` (gogo's planet
  elements as a DBE-P ephemeris, ecliptic rotated to ICRF, the Sun taken as the SSB) and `analytic_backend` (native, or `dbep.Converted` for another
  centre). `tests/test_backends.py`, 18 tests: the full conformance suite (meta, Jacobians, dense, chaining) on every segment type at a 2030 epoch
  with dbep's default tolerances; the step equals the chain's `transition` to 1e-12; the flyby arc converted to the Sun equals gogo's own
  heliocentric state rotated to ICRF to 1e-6 km at 1e8 km, and passes the Jacobian check with steps chosen for its conditioning (in the test);
  refusals. Needs dbep 0.6.2. The core does not use the back-ends yet (G1).
- **G1a (2026-11-27).** The chain takes the motion of its arcs from DBE-P back-ends: `gogo/core/backend.py` (imports `dbep` only) holds a
  factory that `gogo/__init__.py` registers (`gogo.backends.SegmentBackend`), checks every back-end with `dbep.check` (level 2, dense, `dv` in
  ICRF) when it is first used, and gives `Trajectory` the arc transitions (`arc_transition`: the step's state and `J["z"]`) at TDB seconds
  past J2000 (`Trajectory.t_epoch`, the scenario start; UTC taken as TDB until G3). Impulses and frame offsets at patches are still the
  chain's own boundary rules. Measured before the change: computing every DBE-P block where only `J["z"]` is used costs nothing under jit
  (warm evolution 0.8 to 1.0 times, identical numbers). `tests/test_dbep_consumer.py`: the chain asks the registered back-ends, a back-end
  with an RTN impulse is refused, and observation Jacobians equal finite differences of the whole pipeline (Kepler, impulses, flyby; a 0.1 %
  error in the transition matrices is caught). Next (G1b): the patches through `dbep.Converted` with `GogoEnvironment`, the epoch rule for
  manoeuvre times, the registry bound to descriptor names.
- **G1b (2026-11-27).** Heliocentric Kepler and flyby models compute in ICRF axes (decision 3): their parameters (epoch state, prior,
  manoeuvres) stay in heliocentric ecliptic axes and the chain rotates them once (`Chain.axes`); geometry, planet offsets and the B-plane pole
  follow; results (covariances, nominal states, B-plane vectors, amplification) are reported in ecliptic axes as before
  (`compile.reported_rotation`). The planetocentric arc of a flyby is requested heliocentric (`gogo.backends.chain_backend`: `dbep.Converted`
  with `GogoEnvironment`), so the chain does no frame arithmetic at patches; `Trajectory.state`, the independent reference composition, keeps
  its own. Angle observables are taken in the model axes, so they are right ascension and declination in heliocentric scenarios now (one sigma
  for both components: the knowledge is unchanged). All golden cases pass at their tolerances. Proximity scenarios stay ecliptic until stage 2.
  The epoch rule (G4) and the binding of back-end parameter names (G2) moved to the steps that need them.

- **DBE-P 0.9, step 3a (2026-11-28).** gogo on dbep 0.9.0 (`docs/design-frames-and-environment.md` in dbep, step 3 of its order of work, part 1
  of 3). `GogoEnvironment` (`gogo/backends/analytic.py`) replaces `GogoEphemeris`: gogo's planet model (and optionally its Earth) as a DBE-P
  environment over `dbep.TreeEnvironment`, the Sun at the SSB, id `gogo-kepler-planets`; it passes `dbep.check_environment`. No numbers move
  (golden, consumer, back-end and flyby tests unchanged). Found: gogo's `OBLIQUITY_J2000_DEG` (23.4392911) is the IAU 84381.448" rounded,
  1.9e-10 rad (about 29 m at 1 AU) from `dbep.OBLIQUITY_J2000`; fixed in part 2 (the core in ICRF, one obliquity). Next: part 2, then part 3
  (geometry through `dbep.transform` with the environment).

- **DBE-P 0.9, step 3b (2026-11-28): the core in ICRF.** Part 2 of 3. Every state, parameter and prior of the model is in ICRF axes for every
  family: compile rotates what is given in ecliptic axes once (epoch states, element and covariance priors, manoeuvres, the flyby design, the small
  body and the relative state of proximity operations, a handover's heliocentric state), and `gogo.frames.reported_rotation` rotates results back
  once, into the axes they were always reported in (heliocentric ecliptic for Kepler, flyby and proximity, equatorial otherwise). Gone:
  `Chain.axes`, `model_axes`, `reported_rotation` in the core, the geometry's `axes`, and the proximity "stage 2" (proximity moved with the rest:
  its force does not depend on the axes). The ecliptic planet and Earth models stay data, rotated where they are evaluated (part 3 moves them to the
  environment). With the old obliquity every golden case passed unchanged (the refactor moved nothing). Then one obliquity: gogo's was the IAU
  value rounded (1.9e-10 rad); it is now dbep's (84381.448", ECLIPJ2000), fixed, and `EarthSettings` refuses another; kepler and
  kepler_manoeuvre were re-recorded for it (1.0e-9 and 2.8e-9 against 1e-9). New `tests/test_frames_invariance.py`: the same scenario in either
  axes gives the same covariance to 1e-9 (heliocentric, Earth orbiter, proximity), and fails when an ecliptic manoeuvre is not rotated.

- **DBE-P 0.9, step 3c (2026-11-28): geometry from the environment.** Part 3 of 3. The core's geometry takes its models from the scenario's DBE-P
  environment, made by a factory that gogo registers (`core/backend.register_environment`, so the core still imports `dbep` only): the Earth's
  orbit (EARTH), its rotation (BODY:EARTH, gogo's simple model, now in `GogoEnvironment`) and the flyby planet (PLANET). Stations are points fixed
  in BODY:EARTH (`dbep.helpers.apply_pose`); `Planetocentric.offset` and the scheduling geometry (`core/nominal.py`) use the same instance, so
  the core holds no copy of these models; `Planetocentric.axes` is gone; the B-plane pole and its ecliptic reporting use dbep's ECLIPJ2000. With a
  didi back-end the same code takes DE440 and didi's Earth from `DidiEnvironment` (step G3). Golden results unchanged; times pass through TDB
  seconds past J2000 (about 1.2e-7 s resolution in 2030), so sigmas differ from before by rounding (2e-11 km, 6e-13 of the largest).
  Warm evolution (median of 9): cruise 6.0 -> 7.3 ms, geo 42 -> 46 ms, Kepler 152 -> 150 ms, flyby 244 -> 260 ms; the test files with
  scheduling run faster (the nominal geometry is jitted: golden 74 -> 41 s). What remains ecliptic in `gogo/core`: the input rotation of
  `compile` (through `gogo.frames`), the B-plane's reporting in ecliptic axes (the design's convention), and `dynamics.py`, the library of gogo's
  planet and Earth models that `GogoEnvironment` evaluates.

- **G2 (2026-11-29): proximity operations on didi.** The cached relative arc of proximity operations (and of a handover) is built from didi's
  `BodyAdapter` (an integrated small body, MIGRATION step 4 of didi) by `gogo/backends/didi_proximity.py`, registered as the core's proximity
  builder (`core/backend.register_proximity`; the core still imports `dbep` only). The cache keeps the layout the chain reads (quintic Hermite
  nodes per arc), built by DBE-P's rules only: one `step` per block of at most 256 grid intervals, chained across blocks and impulses (section
  12, rule 1); the nodes from `dense(partials=True)`; the Hermite derivatives from one-sided five-point differences of dense values (every point
  on one dense path; a central difference across a node mixes two paths and spoiled the second derivative, measured). didi integrates with a
  step of at most 6 h. Registry binding: GM is `gm:<BODY>`, Cr is `cr_a_m` = Cr A/m 1e-6. New: the relative motion depends on the small body's
  state (the Sun's tide, the Sun's direction for the pressure), so the cache has six more columns (the body's state at its start; a handover
  maps them through the body's chain at the arrival, `Chain.base_cols`).
  Physics change (intended): didi adds the Sun as a third body, uses its own solar constant and its GM of the Sun. Measured on the golden cases:
  the relative state of `proximity_manoeuvres` moves by 0.12 km after 6 days on a 10 km orbit; the covariances by 3e-4 (`proximity`) and 3e-3
  (`proximity_manoeuvres`) relative; both re-recorded (reason: didi's forces). Independent checks: the cache against didi's dense output between
  nodes (5e-12 km, 1e-12 in the sensitivities) and against a numpy DOP853 integration of the same forces (1e-9 km; the handover's 2000 km arc to
  7e-7 km, the oracle's floor); the proximity oracles of the tests now use didi's forces (`tests/didi_oracle.py`), with finite-difference steps
  re-measured (GM and Cr columns: rounding-limited, stated in the tests). Cost: a cache of 28 nodes builds in 0.1 s, the 95 000-node grid of
  `tests/test_smallbody.py` in 78 s (didi computes every Jacobian block per step and dense output recomputes the nodes), remembered per
  scenario. The legacy path (`core/numeric.py`) stays, used only when no builder is registered, until G3.

- **G3, part 1 (2026-11-29): DE440, didi's Earth rotation and TDB.** One model of the planets and of the Earth's rotation, didi's: the scenario
  environment is `DidiEnvironment` (`gogo/backends/environment.py`, registered as the core's factory, one instance), read by the core's
  geometry, the planetocentric arcs (by DBE-P name: VENUS, EARTH, BARY:MARS; `Planetocentric.planet` is that name), and, outside the core,
  through `gogo/ephemeris.py` (`Body`, `Station`), by the flyby design, the reference solver, the schedule and the frames of the user's
  inputs. Removed: gogo's planet model (`planet_state`, `earth_state`, `GogoEnvironment`, the Standish mean longitudes), the Earth-orbit fields
  of `EarthSettings`, `FlybySettings.lam0_deg` and `Planetocentric(lam0_deg=)`, the reference module's `Station`, `EarthOrbit`, `PlanetOrbit`.
  Stations sit at their geographic longitude in BODY:EARTH; a transit is when the spacecraft's ICRF right ascension equals the station's
  zenith's. The start epoch is converted from UTC to TDB (`gogo.epoch.seconds_past_j2000`: the IERS leap seconds, TT = TAI + 32.184 s, TDB -
  TT; the table is didi's too, `tests/test_epoch.py` checks the round trip).
  didi's Earth rotation was replaced first (ruaraidh/didi#10): the IAU polynomials it had were 0.3 deg off GMST at J2000 and 0.9 deg in 2040
  (90 km at a station in 2030); it is now the Earth rotation angle at UT1 = UTC and the IAU 1976 precession, checked against SOFA's test values.
  The new geometry test checks the stations against an independent closed form (GMST 1982 and the Lieske precession) to 20 m.
  Physics change (intended), all golden cases re-recorded in one commit; largest change of the sigmas / pass times: cruise families 0.4-1.0% /
  0.2% (the stations), Earth orbiter 1.4-1.5% / 0, Kepler 1.1% / 0.2% (DE440's Earth), formation 2.5%, flyby 2.4% / 0.8% (B-plane covariance
  1.0%: Venus and the Earth from DE440), proximity 1.6% / 0.2%. Speed (`docs/performance.md`): a station transform through didi's
  BODY:EARTH costs 0.6 us per epoch (didi's quaternion was put in closed form for it, 2.2 times faster); the pass windows are now remembered per
  scenario; warm evolution cruise 4.3 -> 7.0 ms, Earth orbiter 52.5 -> 5.6 ms, Kepler 74.3 -> 16.6 ms, flyby 183 -> 27 ms. Next (part 2): the legacy integrator (`core/numeric.py`, `_dop853.py`) and
  the proximity design's use of it.

- **G3, part 2 (2026-11-29): no integrator in gogo.** `core/numeric.py` (the fixed-step RK8 with variational equations) and `core/_dop853.py` are
  removed, with the tests of the integrator (`tests/test_numeric.py`). What the chain needs of a cached arc, the reader (`Trajectory`, quintic
  Hermite interpolation, `grid_step`, `nominal_step`), is `core/arc_cache.py` (`tests/test_arc_cache.py`). `compile` requires the registered
  proximity builder (didi). The design of arc sequences (`proximity.design_sequence`, `arc_sequence`) targets with didi too: each Newton step
  from the arc ends (`didi_proximity.arc_ends`: the same steps and chaining as the cache, without dense output), the cache built once for the
  result, so a design and the scenario made from it see the same forces (didi's: the Sun's tide is new to the design). didi's adapter is
  keyed by (body, step), its GM always a parameter, so the design's continuation in GM compiles once. Independent checks: didi's cache with
  impulses against an independent DOP853 of the same forces (state 1e-6 km, impulse columns against central differences, 2e-4), a design
  hits its waypoints in that integration (1e-6 km) and in its own cache (1e-10 km). Cost: a warm `arc_sequence` 1.8 s (17.8 s when every
  Newton step built a full cache). Golden results unchanged (they hold no design).

## Acceptance for every step

- the golden tests hold at the existing family tolerances where the maths is unchanged (a refactor); where the physics changes on purpose the affected
  cases are re-recorded with a one-line reason and the step's correctness is shown by independent checks (2026-11-29: the golden numbers are a
  record, not a validation);
- `dbep.check` passes at model construction;
- no gogo code converts a state returned by a back-end or differentiates through an integrator; conversions of user inputs and of reported
  covariances stay in `gogo/frames.py`;
- `gogo/core` imports `dbep`, never `gogo.backends` or `didi`: back-ends are built in the scenario layer and handed in;
- the user guide and `docs/architecture.md` describe the new route; `mkdocs build --strict` passes.

## Risks

| Risk | Handling |
|---|---|
| The extra layer slows the closed-form families, which run in milliseconds today | G1 acceptance includes the warm run time; the back-ends are pure JAX and jit with the chain |
| A parity gap that looks like a bug in either side | G0/G1 use the same maths as the record, so a gap there is a consumer bug; physical differences only enter at G2 and G3, one at a time |
| Memory and time of `dense(partials=True)` at every quadrature node (G2) | measure in G2; request partials only where an observation needs them (`partials` is a static flag) |
| A back-end's interpolation error enters the information matrix | analytic back-ends have none; didi states its order and error, and the G2 tolerance follows it |
| Conditioning of GM against position in km | registry scaling (already gogo's job) |
| Ecliptic and equatorial axes are both "inertial J2000" but not both ICRF | the rotation lives in the back-end (decision 3); the 0.1 µrad frame bias is stated, not modelled |

- **G4, process noise in RTN axes (2026-11-29).** `AccelNoise(sigma_kms2=, interval=, axes="rtn")` (and `AccelerationNoiseSettings.axes`): the
  1-sigma of every interval's velocity change on the radial, along-track and cross-track axes of the body's nominal orbit about the centre of its
  chain (the Earth or the Sun), at the middle of the interval; one value or three. The parameters stay velocity changes in ICRF; their prior
  factor is rotated per interval (`compile._rtn_noise`: blockdiag(A_j^T S), times kron(root(K), I3) when correlated, so the correlation is per
  RTN axis). Independent check (`tests/test_rtn_noise.py`): every block equals A^T S^2 A with A from a scipy DOP853 integration of the same
  orbit (1e-9), and the transposed rotation fails it; isotropic RTN noise equals inertial noise (1e-9); along-track noise grows the along-track
  error more than radial noise of the same size. The reference solver refuses `axes="rtn"`, as it refuses correlated noise. Inertial noise,
  and so every golden case, unchanged. Proximity operations still refuse random accelerations (the cached arc has no slots for them yet).

- **G4, manoeuvre time errors (2026-11-29).** `Impulse(time_error=seconds(...))` (`ExecutionError.sigma_time_s`): the time of a burn is a parameter,
  the delay (nominal 0, prior sigma_t, kind "epoch", after the burn's velocity change in the registry), composed by DBE-P section 12, rule 7: the
  column of the delay gets J["dt"] of the arc that ends at the burn, and the arc that starts there adds J["t"] - J["dt"] at its end and at every
  epoch inside it (`core/backend.arc_transition_epochs`, `Trajectory._own_arcs`, `_chain_at`; `Chain.epochs`). Chains without a time error keep
  their code path exactly (golden results unchanged). Independent checks (`tests/test_manoeuvre_time.py`): the column against central differences
  of a scipy DOP853 integration with the burn moved (1e-5, three epochs after the burn, zero before it); every column against `jax.jacfwd` of the
  plain composition (`Trajectory.state`, which moves the impulse with its parameter), for a Kepler arc and for a burn inside a flyby's
  planetocentric arc (a back-end converted to the Sun, so J["t"] is not zero); a time error costs knowledge after the burn only, and a negligible
  one equals none. Refused, with a message: the reference solver, and proximity operations (the impulses are inside didi's cached arc: next,
  with random accelerations there). Patch epochs (flyby entry and exit) stay fixed.

- **G4, proximity operations: random accelerations and manoeuvre time errors (2026-11-29).** The velocity changes of the noise are impulses
  inside didi's cached arc (`dv` controls at their times, nominal zero, three columns each), as the manoeuvres; also across an arrival. In RTN
  axes they are about the small body (heliocentric before an arrival). A manoeuvre's time error is a column of the cache (after the impulses,
  before the small body's state), composed by DBE-P section 12, rule 7 at the fixed epochs of the nodes: J["dt"] of the step that ends at the
  burn, J["t"] - J["dt"] of the first step after it (didi's dense J["t"] is the shift of the start at fixed offsets, J["dt"] the derivative with
  respect to each epoch's offset); a burn of the cruise before an arrival composes in the plain chain. Independent checks
  (`tests/test_proximity_noise.py`): noise columns and the time-error column against central differences of a scipy DOP853 integration of
  didi's forces (2e-4 and 1e-4), the RTN prior against that integration's relative orbit (1e-6), the handover against `jax.jacfwd` (1e-8).
  The settings and compile refusals are removed; golden results unchanged (no golden case has noise or a time error in proximity).
- **G5a (2026-11-29): lunar orbiters.** `Kepler(central="moon")` (dynamics 'lunar'): two-body motion about the Moon (GM of DE440), the state
  Moon-centred in ICRF axes, a new origin 'moon' (selenocentric frames; conversions through the Moon's geocentric state, `frames.convert_state`).
  Tracked from the Earth: the geometry's Earth and stations relative to the Moon from the scenario environment (`Geometry` kind 'lunar'), the
  nominal model and the scheduler likewise. A ground pass is cut where the Moon hides the spacecraft (`schedule._occultation_split`: the line of
  sight sampled every 60 s, edges to 1e-3 s; each visible arc keeps the pass number, so its per-pass bias applies to the arc). The reference
  solver refuses lunar orbiters. Checks (`tests/test_lunar.py`): the orbit against a scipy integration over 37 revolutions (1e-6 km), stations and
  Earth against the environment composed by hand, the range against that geometry, frame conversions, the occultation cuts against an
  independently built line of sight. Not modelled yet: the Earth's and the Sun's pull and the Moon's gravity field (didi, with a cache as for
  proximity operations).

- **G5b (2026-11-29): landmarks on the Moon.** `Landmark(name, lat_deg, lon_deg, radius_km, sigma_km)` (a point fixed in BODY:MOON of the
  scenario environment, didi's IAU Moon) and events with `observable="landmark"`: the direction from the spacecraft to the landmark in inertial
  axes (the camera's pointing known). The landmark's offset (3 per landmark, prior `sigma_km`) and the Moon's orientation offsets
  (`MoonOrientation`: orient:MOON:W0, ra0, dec0, priors in degrees) are parameters; the sensitivity row gains dh/drt drt/dp (`Geometry.
  landmark_position`, differentiable in p through the environment's orientation parameters; `observables.target_jacobian`). Events at the times
  asked for, kept when the spacecraft is above the landmark's horizon by `visibility_mask_deg` (default 30). Decided with the user: inertial
  direction, landmark and orientation estimated, times given with an elevation mask. Checks (`tests/test_landmarks.py`): the observation and its
  sensitivities to the landmark and the orientation against central differences of an independent computation with didi's IAU rotation matrix
  (1e-6); the elevation filter; what is seen is learned, what is not stays at its prior. Not modelled: illumination, the camera's attitude and
  calibration.
