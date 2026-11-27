# gogo — Roadmap

> Fast, differentiable covariance analysis for deep-space orbit determination:
> how does navigation *knowledge* evolve under a given tracking schedule, and how sensitive is it
> to pass duration, pass placement, observation accuracy and missing passes?
> (Name: Gogo, Estragon's companion — fits the Beckett/GODOT theme.)

Status: draft v0.21 — 2026-11-11 (Phases 0–6 done; names-only API and user guide reworked; numerical backend, J2, proximity operations and manoeuvre sequences (Apophis flyby example) done; reviewer docs added; Phases 7–8 open)

> **Note (phase 8):** `gogo/fast/` was removed. Where the phase notes below name `gogo/fast/engine.py`, `analysis.py`, `numeric.py`, `observables.py` or `dynamics.py`, the code now lives in `gogo/core` (`information.py`, `trajectory.py`, `compile.py`, `analysis.py`, `numeric.py`, `observables.py`, `dynamics.py`). The old engine's tests were ported to the core against `gogo.reference`, the golden record and DOP853.

### Progress overview (2026-11-11)
Legend: [x] done, [ ] open.

- [x] Phase 0 foundations and reference solution
- [x] Phase 1 JAX engine: weights in passes, Kepler arc, Earth motion
- [x] Phase 2 observable interface and extra observables
- [x] Phase 3 sensitivities and gradients; Earth-orbiter model
- [x] Phase 4 several stations, Earth motion, schedule optimisation
- [x] Phase 5 nuisance and process-noise parameters
- [x] Phase 6 patched-conic flybys
- [x] Noise presets; CI per test file; secular J2
- [x] Numerical backend (RK8, state, STM and parameter sensitivities)
- [x] Proximity operations around a small body (GM, SRP, lidar, optical)
- [x] Docs site, maths in `$`/`$$`, reviewer pages, link-check script
- [x] Nuisance-parameter notebook update (bias floor, prior vs posterior, bias sigma and correlation, absolute pass information)
- [x] Manoeuvres in the numerical / proximity model (arcs joined by manoeuvres, execution errors estimated) and the Apophis flyby sequence example
- [x] User interface clean-up: stations and bodies by name only, manoeuvres and random accelerations on the body, `ManoeuvreSettings.frame`, scenario helpers, arbitrary Sun-frame arc sequences (`arc_sequence`), generated settings reference, "Building a scenario", "Recipes", "Frames and conventions", "Where things live" (guide code is run by tests)
- [ ] `bias_treatment` estimate/consider switch
- [ ] Proximity fidelity (solar tide, irregular gravity, spin, landmarks)
- [ ] CR3BP (postponed)
- [ ] Phase 7 fidelity (coloured noise, light time, occultation)
- [ ] Validation against real OD data
- [ ] Phase 8 packaging (API policy, performance report, CI link check)
- [ ] DBE-P migration: analytic back-ends, consumer layer, proximity via didi (`design/dbep-migration.md`, steps G0 to G5)

### Decisions taken
- One continuous epoch state `p` through flybys (no arc break in v1).
- Light time and two-way links deferred to a late phase.
- Additional observables (delta-DOR, angles) come early; **extensibility of the observable set is a first-class design goal**.
- Reference mission (cruise + flyby from a known mission) to be provided by the user, TBD.
- ~~Internal simple Kepler / patched-conic physics only; no external physics backend.~~ **Superseded (2026-11-27):** gogo becomes a
  consumer of the dynamics back-end protocol DBE-P (package `dbep`). Its analytic segments (cruise, Kepler, J2, patched conic) become
  DBE-P back-ends that stay in gogo for now (`gogo/backends/`); numerical dynamics come from didi (formerly orbprop), starting with
  proximity operations. Plan: `design/dbep-migration.md`.
- **Phase 1 is split in two (decided 2026-11-09):** 1a re-implements the *existing* Phase 0 model
  (constant-velocity cruise, fixed Earth centre) in JAX with the cache-and-scenario machinery, so
  that the match to the Phase 0 reference is exact and cache, interpolation, bias elimination and
  gradients are validated before anything else changes. Only then does 1b change the dynamics
  (Kepler arc, Earth motion), with the reference solver extended to the same model as the new baseline.
  Rationale: a mismatch in 1a can only come from the new machinery; in a single step it could come from
  the machinery or from the dynamics.
- **Station visibility and pass phase move into Phase 3 (decided 2026-11-09).** Today the pass window is a
  user-set duration centred on meridian transit; there is no elevation mask and no placement offset. Phase 3
  starts by adding an elevation mask (rise/set solved around each transit), a placement offset relative to
  transit, and a helper that places baseline events inside the common-visibility window. Reason: the headline
  question "sensitivity to pass duration and placement" needs both, and a pass longer than the visible arc is
  not physical. This takes the visibility item out of Phase 4, which keeps the multi-station scheduling.
- **Earth orientation is not refined (decided 2026-11-09).** The station frame keeps its pole on the model-frame
  axis (equatorial z for cruise, obliquity tilt for the Kepler arc). The offset of the true pole from the ICRF
  z axis (precession about 0.36° now, nutation up to 17″) changes the diurnal-signature amplitude by a fraction
  of a percent and the transit time by about a minute: far below the other approximations. Revisit in Phase 7
  only if results are compared with a real tracking schedule (a constant orientation matrix from pole RA/Dec
  would do; nutation, UT1 and polar motion stay out).

---

## 1. Purpose and scope

Given a spacecraft trajectory (Keplerian arcs, with optional planetary flybys and maneuvers),
a set of ground stations, and a **step-like weight model** that says when observations are made
and how accurate they are, compute the **full evolution of the state knowledge** P(t),
together with its **analytic gradients** with respect to the schedule and accuracy parameters.

It is a *formal covariance* tool: no measurements are simulated or processed. Speed (microseconds to
milliseconds per scenario) is the primary design driver, so that scenario sweeps, Monte Carlo over
dropouts and gradient-based schedule optimisation are routine.

### In scope (v1)
- Range and Doppler from multiple ground stations; delta-DOR and angle observables via a common
  observable interface (see Phase 2)
- Keplerian heliocentric arcs; zero-SOI-style fixed-epoch patched-conic flybys
- Simple Earth ephemeris + Earth rotation, station lat/lon
- Step-like information-rate weights per station and observable
- Parameters: epoch state, maneuver execution errors, stochastic accelerations (piecewise constant),
  per-pass biases (Schur-eliminated)
- Filter / smoother / predictor views of knowledge
- End-to-end differentiability in JAX (float64)

### Out of scope (v1)
- Processing real measurements or producing estimates (that is the job of a full OD library)
- Light-time, two-way link legs, media-delay models (planned for later phases)
- High-fidelity force models and ephemerides
- Non-linear / non-Gaussian knowledge (only *checked* via Monte Carlo, not propagated)

---

## 2. Core formulation (reference)

Parameters `p` (normalised so that the prior information `Λ₀ = I`).
Observable sensitivities `g_{s,o}(t) = ∂h_{s,o}/∂p` (STM folded in, via autodiff).

```
Λ(T)  = Λ₀ + Σ_{s,o} ∫ w_{s,o}(t) g_{s,o}ᵀ g_{s,o} dt
      = Λ₀ + Σ_k w_k [ M(b_k) − M(a_k) ]            (piecewise-constant w)
M(t)  = ∫₀ᵗ gᵀg dτ ,   C(t) = ∫₀ᵗ g dτ              (formal definition; NOT cached, see below)
```

- `w` is an information **rate**: `w = 1 / (σ² Δt_sample)`.
- Per-pass bias (prior σ_b) → rank-one Schur update:
  `ΔΛ = w ΔM − w² ΔC ΔCᵀ / (w Δt + 1/σ_b²)`.
- Knowledge of state `x(t)`: `P(t) = J(t) Λ(t_cut)⁻¹ J(t)ᵀ`, with `J = ∂x/∂p`.
  - filter: `t_cut = t`; smoother: `t_cut = T_end`; predictor: fixed `t_cut`, growth afterwards.
- Gradients: `∂Λ/∂a_k = −w_k gᵀg(a_k)`, `∂Λ/∂b_k = +w_k gᵀg(b_k)`, `∂Λ/∂w_k = ΔM_k`,
  `∂P = −P (∂Λ) P` (plus JAX autodiff through the Hermite interpolant).

---

## 3. Architecture

```
gogo/
  fast/observables.py (2, built) observable registry: h(link, x) -> y, dim, stations; range, Doppler, delta-DOR, angles
  trajectory.py   piecewise Kepler arcs, fixed-epoch flyby map, maneuvers; x(t; p), J(t)
  ephemeris.py    simple Earth (and flyby planet) Kepler-element ephemeris; GMST rotation
  geometry.py     stations, visibility (elevation mask), range ρ and range-rate ρ̇, partials
  fast/engine.py  (1a/1b, built) autodiff g, centred per-pass quadrature, square-root information, gradients, cruise|kepler
  fast/dynamics.py (1b, built) universal-variable Kepler propagation, Earth orbit, frame rotation
  scenario.py     passes (station, observable, a, b, σ, σ_b) → Λ(t), P(t), metrics; jit/vmap/grad
  metrics.py      σ in RTN / LOS / plane-of-sky, B-plane at flybys, trace, target-epoch σ
  schedule.py     visibility windows, pass parameterisation (centre/duration inside window)
  validate.py     brute-force discrete batch LS, Monte Carlo, linearity checks
  examples/       notebooks / scripts per phase
tests/
```

Design rules
- Heavy work is kept out of the scenario loop: per-pass quadrature is a few dozen sensitivity evaluations;
  completed passes are compressed once into square-root factors (never cumulative integrals); a grid cache of `g(t)` is added only if flyby dynamics need it.
- Pure functions, no hidden state, everything `jit`-able and `vmap`-able.
- `float64` throughout; parameters normalised by prior σ; Cholesky-based solves.
- **Observables are plugins.** An observable is a small differentiable function
  `h(sc_state, t, geometry) -> y` (dimension m) plus a declaration of which stations/baselines it
  involves and its noise model. The cache stores one slot per observable type (g, M, C), keyed by
  name; scenario code never special-cases a type. Adding an observable must not require touching
  `cache.py` or `scenario.py`.

---

## 4. Phases

### Phase 0 — Foundations and reference solution
**Goal:** a trusted baseline everything else is validated against.
- JAX project skeleton, `x64` enabled, CI with pytest.
- Reference implementation (slow, explicit): simulate discrete range/Doppler samples for a
  constant-velocity cruise + rotating station, accumulate normal equations, invert.
- Analytic partials for the toy case checked against finite differences.

**Done when:** reference reproduces known textbook behaviour (e.g. Doppler declination
signature grows with pass length; range bias degeneracy with range-rate) and is stored as test data.

### Phase 1a — JAX machinery on the Phase 0 model — DONE (2026-11-09)
**Goal:** the machinery working end to end, validated against Phase 0 on the same model
(constant-velocity cruise, fixed Earth, rotating stations).

Built (`gogo/fast/engine.py`, float64):
- Sensitivities `g(t)` by forward-mode autodiff in prior-normalised parameters; checked against the
  analytic partials of the reference to 1e-10.
- Per-pass information by **centred Gauss-Legendre quadrature on the pass window** with the
  closed-form centred Schur bias elimination (`w·Cov(g) + W/(1+W·σ_b²)·ḡḡᵀ`).
- Knowledge from the **square-root information form** (stacked rows + one QR), not normal equations.
- `information_at`, `state_covariance_at`, `knowledge_at`, `evolution` (filter view; truncated passes),
  `sensitivities` (gradients of σ_los/σ_sky w.r.t. every pass start, end, weight and bias prior);
  adapters from the Phase 0 settings objects, so every Phase 0 scenario runs unchanged.

Design findings that changed the plan:
1. **No cumulative-integral cache (M(t), C(t)).** The plane-of-sky information is the within-pass variation
   of `g`, about 1e-13 of the mean outer product; differencing cumulative sums destroys it in float64.
   Centring inside each pass removes the problem and costs little. A cache of `g(t)` (not of its
   integrals) returns in 1b only if the Kepler/flyby dynamics make direct evaluation too slow.
2. **Normal equations are not accurate enough, in the reference either.** Right after the first pass the
   information matrix has cond ≈ 2e14; the float64 Phase 0 reference is off by 6e-3 there. The square-root
   form is stable to ~1e-13 (independent of the number of quadrature nodes) and agrees with 50-digit
   arithmetic to ~1e-6, limited by the midpoint rule of that reference. `reference.covariance_mp`
   (mpmath) was added as the trusted baseline for ill-conditioned epochs.

Results:
- Agreement with the Phase 0 reference on all notebook scenarios ≤ 6e-6 relative (≈ 1e-6 with a 10 s
  reference sampling; the residual is the reference's own quadrature and float64 error).
- One epoch: 0.2–0.45 ms (28 passes); gradients w.r.t. all pass parameters: ~4 ms; a 194-epoch evolution:
  ~45 ms (to be reduced later by summing completed passes once instead of re-evaluating them per epoch).
- Known limitation: the gradient of the knowledge w.r.t. the end of a pass of exactly zero length is
  reported as zero (square-root form); exact everywhere else.

### Phase 1b — Kepler arc and Earth motion — DONE (2026-11-09)
**Goal:** replace the dynamics without touching the machinery.

Built:
- Reference side (`gogo/reference.py`): `EarthOrbit`, `KeplerModel` (heliocentric ecliptic arc and its state
  transition matrix from scipy DOP853 at rtol 1e-13, so independent of the JAX solver), the observer/partials/
  state-Jacobian interface shared with `CruiseModel`, `covariance_mp` on the new model.
- JAX side (`gogo/fast/dynamics.py`, `engine.py`): universal-variable Kepler propagation with Stumpff functions
  and a **fixed number of Newton iterations** (8 up to 20 d of arc, more for longer; `kepler_iterations`),
  Earth Kepler orbit, obliquity rotation of the station frame. `Model` is now a pytree with static `kind`
  (`cruise` | `kepler`), so one engine serves both. The state transition matrix comes from plain forward-mode
  autodiff through the fixed iterations, no `custom_jvp` was needed: it matches the variational STM to 1e-9.
- Scenario: `SpacecraftSettings.dynamics`, `EarthSettings`; pass windows centred on the transit of the
  *moving* line of sight, solved per day by fixed-point iteration (transit spacing 23.90 h instead of the
  sidereal day). `velocity_kms` is relative to the Earth centre at epoch for Kepler.
- **Line of sight is now the Earth-spacecraft direction at the evaluation epoch** (`u(t)`), for both models.
  Before it was the epoch direction, which leaks plane-of-sky error into the line of sight as the spacecraft
  moves (cruise LOS at day 14: ~0.2 km before, ~1e-4 km now). Plane-of-sky values are unchanged.

Design findings:
1. **A g(t) grid cache was not needed.** The cost was re-evaluating completed passes at every epoch. `evolution`
   now compresses each full pass once into an (n x n) square-root factor and recomputes only the passes in
   progress per epoch (`max_active`, default the largest overlap); the result equals `knowledge_at` to ~1e-11
   (sky) and it is differentiable. The state transition matrix is computed once per node and shared by
   all observables.
2. The Kepler solver converges slowly on long arcs with the simple initial guess (100 d needs > 30 iterations);
   the iteration count is therefore a static model property. Elliptic orbits only: hyperbolic flyby arcs
   are Phase 6.

Results (CPU, 28 passes, 196 epochs):

| | cruise | Kepler |
|---|---|---|
| `evolution` | 3.8 ms (was 45) | 21 ms (was 285) |
| one `knowledge_at` | 0.24 ms | 2.2 ms |
| gradient w.r.t. all pass parameters | 4 ms | 32 ms |
| compilation | 1 s | 4 s |

- Agreement with the reference (float64 where cond is moderate, 50-digit at the ill-conditioned epoch after
  the first pass): ≤ 5e-6 relative on both models; autodiff gradients match finite differences.
- On the notebook scenario the moving Earth improves plane-of-sky knowledge by 20 to 30% after day 2.

### Phase 1c — Weight varying inside a pass — DONE (2026-11-09)
**Why:** data volume and quality change during a pass (elevation, weather), so the information rate is
w·f(t), not a constant per pass. Requested by the user after Phase 1b; done before Phase 2 so the observable
interface is designed with a within-pass profile in it.

Built:
- A pass carries a **profile**: factors f at m uniformly spaced knots over its window, linear in between
  (`Passes.prof` (K, m); `reference.Pass.profile`). Constant weight is the special case f = 1.
- The centred form generalises with weighted averages only: node weights W_i = w f(t_i) om_i,
  W = Σ W_i, ḡ = Σ W_i g_i / W, Λ = Σ W_i (g_i - ḡ)(g_i - ḡ)ᵀ + W/(1 + W σ_b²) ḡḡᵀ, and the square-root rows
  are √W_i (g_i - ḡ) plus the bias row. Still **one bias per pass** whatever the profile does, so a dropout in
  the middle of a pass is not equivalent to two shorter passes (tested: it keeps more information).
- Gauss-Legendre quadrature is **split at the knots** (12 nodes per segment) so kinks never lie inside a panel.
  A truncated pass (data up to t) integrates the clipped range with the profile of the full window.
- Scenario settings: `weight_profile` (all passes of an entry), `pass_profiles` ((pass number, profile), e.g.
  weather on one pass), `elevation_weighting` (sin²(elevation) of the nominal geometry, peak-normalised).
- Gradients of the knowledge w.r.t. every knot (`sensitivities(...)["prof"]`): the value of weight at each
  point of each pass.

Results:
- A constant profile reproduces all earlier results (≤ 1e-11); engine vs reference with dropout, elevation
  and per-pass profiles agrees to ≤ 2e-5 (cruise and Kepler), vs 50-digit arithmetic to ≤ 5e-6; profile
  gradients match finite differences. 13 new tests, 55 in total.
- Cost: constant-weight evolution is now faster (cruise 3.7 ms, Kepler 13 ms for 196 epochs: 12 nodes
  instead of 24); a 9-knot profile has 8 segments and costs about 5x more (cruise 16 ms, Kepler 78 ms).
- Finding (notebook section 9): the two ends of a pass carry the plane-of-sky information, the middle is
  10 to 30 times less valuable. A mid-pass dropout costs 2 to 3% right afterwards while losing the pass costs
  14 to 27%; a sin²(elevation) roll-off costs about 15% because it down-weights the ends.

Limits and later:
- Hard steps (weather) are linear ramps between knots; pass the knots where the step is, or use more knots.
- The elevation profile is a simple sin² model of the nominal geometry and does not move the pass start and
  end (no elevation mask yet). A mask that defines the window, and a σ(elevation) noise model per observable,
  belong to Phase 2 (observable plugins) and `geometry.py`.

### Phase 2 — Observable interface and extra observables — DONE (2026-11-09)
**Goal:** extensibility proven early, before the code base grows around range/Doppler.

Built:
- **Registry** (`gogo/fast/observables.py`): an `Observable` is `h(link, x) -> (dim,)` (differentiable; `link`
  holds position/velocity of one or two stations, `x` is the spacecraft state), its dimension and number of
  stations. `register`, `unregister`, `index`, `observables`. The engine builds its `lax.switch` from the
  registry, takes `jacfwd(h)` and chains it with the state transition matrix: no per-observable code anywhere
  else. Built in (stable indices): range 0, Doppler 1, **delta-DOR** 2 (two stations, delay difference in s),
  **angles** 3 (two components: longitude·cos(latitude) and latitude of the topocentric direction, in rad).
- **Vector observables:** every component is an independent measurement with the same σ and its own per-pass
  bias; sensitivities are zero-padded to the largest registered dimension. Baseline observables carry a second
  station (`Passes.station2`).
- **Discrete events** (`fast.Events`, `reference.Event`, `scenario.EventSettings`): point masses `w g gᵀ` at an
  epoch, usable by any observable, included in the filter view from their epoch on (an event at exactly t
  counts). Epochs by explicit list, regular series, or relative to a station transit
  (`transit_offset_hours`, to keep a baseline visible at both stations; `scenario.elevation_deg` checks it).
  Gradients w.r.t. event weight (`ev_w`) and epoch (`ev_t`). Evolution curves are sampled at each event and one
  second before it, and draw a diamond with the jump in full colour.
- **Reference solver** extended independently (analytic delta-DOR and angle partials, components with their own
  biases in the explicit augmented system, events in float64 and 50-digit versions).
- **Defaults for the noise (open question 2, now answered as placeholders):** delta-DOR 0.05 ns per session,
  angles 1 µrad per component; both are `EventSettings.sigma` and meant to be overridden.

Results:
- Autodiff partials match the reference to 1e-6 for all four observables on cruise and Kepler; the analytic
  partials match central differences of `h` itself. Engine vs reference with events, vector-observable passes
  with biases and two-station passes: ≤ 2e-5 (typically 2e-7); vs 50-digit arithmetic ≤ 5e-6; event gradients
  match finite differences. 29 new tests, 84 in total.
- **Extension contract met:** `tests/test_observables.py` registers a new 3-component observable from the test
  file through the public API and checks events and a continuous pass of it against a brute-force calculation
  (finite-difference partials, explicit quadrature), with zero changes to the engine or `scenario.py`.
- Cost (28 passes + 6 delta-DOR + 14 angle events): cruise 0.4 ms per epoch, 4.7 ms for a 220-epoch evolution,
  12 ms for all gradients; Kepler 1.5 ms, 14 ms, 56 ms. Range/Doppler only is as fast as before.
- Finding (notebook section 10): six delta-DOR sessions (one every 2 days) bring the plane-of-sky knowledge at
  day 14 from 4.6 km to 1.4 km; a daily 1 µrad angle measurement changes it by under 1% (75 km at 0.5 AU).
  Which session matters is again U-shaped: first and last most, middle least.

Limits and later:
- Delta-DOR here is the geometric delay difference only: no quasar-position error, station clock or media
  calibration terms (those belong to the nuisance/noise phase), and the angles are topocentric in the model
  frame (ground-based astrometry), not onboard optical navigation against a body (needs the flyby target, Phase 6).
- `register()` clears the JAX compilation caches (the registry is part of every trace), so register
  observables once at start-up. The largest registered dimension sets the padding of all sensitivities.
- Visibility is not enforced (no elevation mask on events or passes); the user places events and checks them.

### Earth-orbiter model (added 2026-11-09, between 3.0 and the rest of Phase 3)
Requested: an example with an Earth orbiter (perigee 6, apogee 17 Earth radii, inclination 15°, two 5-minute
range + Doppler passes per orbit). Added `dynamics="geo"`: geocentric two-body orbit (`reference.GeoModel`, DOP853
with STM; engine `kind="geo"`, universal variables, 16/24/32 Newton iterations for arcs up to 3/8/longer days since
a multi-revolution arc needs more), state from `OrbitSettings` (perigee/apogee as GEOCENTRIC radii in Earth radii,
inclination, angles at epoch), and an orbit-phase pass schedule (`passes_per_orbit`, `orbit_phase_deg`,
`slide_hours`; with a mask passes that are not visible are dropped, numbering by nominal slot).
Results (`tests/test_orbiter.py`, 9 tests; 107 in total; `examples/earth_orbiter_demo.ipynb`): engine agrees with the
reference to 1e-3 and with the 50-digit solution to 2e-5; period 54.92 h, e = 0.478; 9 of 13 slots in 14 d are
visible above 10° for the demo station; day-14 σ_sky 47 m, σ_los 2.5 m (prior 10 km, 1 m/s, placeholders).
Limits: two-body only (no J2, Moon, Sun, SRP), spherical rotating Earth with the pole along z, the slide rule is not a
scheduler.
RTN (added the same day, answering the request for radial / along-track / cross-track for the orbiter): position σ in
the RTN axes of the nominal trajectory (`fast.knowledge_rtn_at`, `fast.evolution_all`, `scenario.knowledge_rtn`,
`Evolution.sigma_rtn`, `ref.rtn_from_covariance`; `tests/test_rtn.py`, 4 tests; 111 in total). Result: cross-track
(47 m at day 14) dominates, radial 2.5 m, along-track 4 m. Still open from question 4: full 3x3 covariance with
correlations, velocity components, principal axes, the B-plane.

### Phase 3 — Sensitivities and gradients — **DONE 2026-11-09**
**Goal:** answer the headline questions.

Step 3.0 — station visibility and pass phase (decided 2026-11-09, first step of the phase) — **DONE 2026-11-09**:
- `TrackingSettings.elevation_mask_deg` (None keeps today's behaviour) and `offset_hours` (pass centre relative to
  the meridian transit); `pass_hours` becomes the **maximum** length, or unset to track the whole visible arc.
  Window = requested interval ∩ visible interval; a day without visibility has no pass.
- Rise and set from the nominal geometry (spherical Earth, local vertical, no refraction), solved around each
  transit like the transits themselves (numpy, scenario level; cruise and Kepler).
- Helper placing baseline events (delta-DOR) in the common-visibility window of both stations, replacing the
  hand-picked offset of the Phase 2 notebook.
- Gradients w.r.t. pass start, end and weights stay exact in the engine; a gradient w.r.t. mask angle or offset
  would be a finite difference at scenario level. Redo the rise/set solve in JAX (fixed-iteration Newton, as for
  Kepler) only if those gradients are needed.
- Tests: elevation equals the mask at rise/set to 1e-9, no window point below the mask, offset sweeps clipped by
  rise/set, no-mask results unchanged, cruise and Kepler.

Results of 3.0 (`tests/test_visibility.py`, 14 tests; 98 in total; notebook section 11):
- Window edges sit exactly on the mask; defaults unchanged; engine matches the reference with a mask.
- Visible arc for the demo station: about 12.5 h above 10°, about 10.8 h above 20° (maximum elevation 70°).
- Best common-elevation delta-DOR events sit at about 25° at both stations (sky σ at day 14: 1.14 km against
  1.37 km for the hand-picked offset).
- Placement matters at the 10% level: +2 h from transit beats centred by 7–8% for 4–8 h passes; the best
  offset flips with the sign of the declination.
Limits: numpy rise/set at scenario level; spherical Earth, no refraction; gradients w.r.t. mask and offset are
finite differences (JAX rise/set only if needed).

Results of the rest of Phase 3 (`gogo/fast/analysis.py` engine level, `gogo/analysis.py` scenario level,
`tests/test_phase3.py` 11 tests; 122 in total; `examples/missing_passes_and_sweeps_demo.ipynb`,
`examples/benchmark_phase3.py`):
- **Lost passes:** a completed pass is compressed once into its (n, n) square-root factor; losing a pass is scaling it by
  sqrt(mask), so a scenario is one small QR and many are one `vmap` (`knowledge_for_masks`; `prepare` computes the
  expensive part once). `enumerate_dropouts` (any order, e.g. all singles and pairs), `rank_passes`, `marginal_values`
  (autodiff wrt a pass weight, fractional masks), `greedy_selection` (which passes to protect first),
  `monte_carlo_dropout` (Bernoulli, per-pass probabilities, chunked `lax.map`) and `summarize`. Range and Doppler of
  one window are lost together (`groups`). Masks reproduce physically rebuilt scenarios (1e-5 on the line of sight,
  1e-7 on the sky) and the Monte Carlo matches the exact expectation over all 2^k outcomes.
- **Speed:** 1e5 dropout draws in about 0.5 s warm (1e6 in about 5 s) for 14 passes, Kepler or cruise; all singles and
  pairs in milliseconds; a whole dropout study about 1.3 s warm (6.7 s with compilation).
- **Gradients:** `schedule_gradients`: d/d start, end, duration (centre fixed), shift and weight, and the elasticity
  d ln K / d ln w, exact by autodiff; edges and weights agree with finite differences to 1e-4 (edges, 1 s step) and
  1e-5 (weight); the sum of the duration gradients matches the finite difference of whole scenarios (1e-5 relative).
- **Noise scaling:** `noise_scaling`: metric and local exponent d ln K / d ln sigma for any observation scale
  (optionally the bias prior too); the exponent equals minus twice the summed elasticities. Demo case: exponent 1.00
  (information-dominated), the bias prior hardly matters.
- **Window sweeps:** `window_sweep`: duration x shift grid for all passes at once, clipped to the visibility intervals
  (`scenario.pass_geometry`, `visible_around`); a 104-schedule map takes 1.5 s warm and reproduces scenarios rebuilt
  with `pass_hours` / `offset_hours` to 1e-6.
- **Findings (deep-space demo, sky at day 14):** losing one of 14 passes costs 3.4 to 5.3% (the last the most), two
  passes 1.02 to 1.14 times the sum of the singles (super-additive, worst pair the last two); two passes give 11.7 km
  from 2209 km, a greedy order 14, 10, 4 (spread across the arc); with p = 0.9 per pass the mean is 3.76 km against
  3.55 km and P(> 4 km) = 13%. Placement: centred is close to the worst for 4 h passes (3.55 km), shifting by -4 h or
  +4 h gives 3.13 km or 2.91 km. Earth orbiter: single losses 0.2% to 31%, 90% availability gives a 99th percentile of
  83 m total against 47 m, an irregular placement map.
Limits: epoch evaluation only (passes in progress at t are ignored), independent dropout (correlated outages need
user masks), sweeps need constant weights inside passes and shift all passes of one tracking entry together,
gradients w.r.t. schedule are at the nominal schedule (local), the greedy order is greedy, not optimal.

Original plan of the rest of the phase (all done):
- Analytic + autodiff gradients wrt pass start/end, duration, weight (accuracy).
- Missing-pass analysis: single / double dropout enumeration, marginal value ranking of passes,
  Bernoulli-dropout Monte Carlo via `vmap`.
- Sensitivity sweeps (duration × placement relative to meridian transit; σ scaling).
- Gradient checks against finite differences and against re-built caches.

**Done when:** gradients agree with finite differences to ≤ 1e-5 relative; a 10⁵-scenario
dropout Monte Carlo runs in seconds; a duration × placement sweep respects visibility.

### Phase 4 — Multiple stations and Earth motion for long arcs  (DONE, v0.15)
**Goal:** realistic tracking geometry over weeks to months.
- N stations, per-station/observable caches; station coordinates as optional (consider) parameters.
- Schedule parameterisation constrained to the visibility windows of Phase 3.0 (sigmoid centre/duration), for
  several stations.
- Gradient-based schedule optimisation example (minimise σ at a target epoch under a total
  tracking-time budget).

**Done when:** a 3-station, 60-day cruise scenario evaluates in < 5 ms; optimiser recovers a known
optimum on a synthetic case.

### Phase 5 — Nuisance and process-noise parameters  (DONE, v0.17)
**Goal:** realistic duration sensitivity.
- Per-pass (and per-group) Doppler/range biases via closed-form Schur update; verify the
  `w·Δt·Cov_pass(g)` limit and the ~Δt³ short-pass scaling.
- Maneuver execution-error parameters (step-activated `g`), piecewise-constant stochastic
  accelerations (SRP / unmodelled).
- Conditioning study with prior-normalised parameters; unobservable-direction handling.

**Done when:** results match the brute-force solver with the same nuisance parameters;
no loss of positive-definiteness across the test suite.

### Phase 6 — Flybys (patched conic)  (DONE, v0.18)
**Goal:** knowledge through gravity assists (demo on the reference mission once provided).
- Fixed-epoch patch: heliocentric → planetocentric hyperbola → heliocentric; smooth composed map;
  Φ and J via autodiff.
- Flyby metrics: B-plane knowledge before/after, amplification factor of the Jacobian.
- One continuous epoch state `p` through the flyby (decision: no arc break in v1); report the
  amplification of the Jacobian across the encounter.
- Linearity check: vmapped Monte Carlo of the non-linear map vs. linear covariance
  (nonlinearity index per flyby periapsis).

**Done when:** post-flyby covariance matches Monte Carlo within tolerance for moderate periapsis,
and the tool flags cases where linearisation fails.

**Built (v0.18)** (`gogo/flyby.py`, `FlybySettings`, `tests/test_flyby.py`, `examples/flyby_demo.ipynb`, `docs/guide/flybys.md`):
- Patched conic with fixed patch epochs: heliocentric Kepler arc to t_in, planetocentric hyperbola to t_out, heliocentric
  arc again; continuous state (translation by the planet state, planet on its own Kepler orbit); the STM is the chain of
  three two-body STMs by autodiff of the composed map. Planets: Venus, Earth, Mars (`settings.PLANETS`).
- Hyperbolic universal-variable propagation (`kepler_propagate(..., hyperbolic=True)`): guess from the hyperbolic Kepler
  equation, 4 Newton iterations. Fix found on the way: the Newton derivative must be exactly dF/dchi = r (the `(1 - zC)`
  factor on r0 was missing; it diverged after convergence on a Mars case).
- Design from v_inf, the approach direction (az, el) relative to the planet velocity and the B-plane aim (B.T, B.R); patch
  times from the hyperbolic anomaly at the patch radius (default SOI). Reference `FlybyModel`: DOP853 at rtol 1e-13.
- Outputs: B-plane knowledge (B.T, B.R, periapsis epoch; ellipses; evolution through time), amplification of the
  planetocentric arc (symplectic 6x6, position/velocity gain), `linearity_check` (Monte Carlo of the non-linear map vs the
  linear covariance: index, impact fraction, flags `linear` and `ok`).
- Observable `target_angles` (index 7): onboard direction to the flyby planet, for optical navigation.
- Findings (generic Venus flyby, day 60, v_inf 5 km/s, B = (15000, 0) km, 800 km altitude, turn 81.8 deg, 2 stations daily 4 h):
  B-plane sigma 0.07 / 0.14 km at day 58, mm after the encounter; position gain of the flyby 42.6. Weak radio (1 station, Doppler
  1 mm/s): sigma(B) at day 58 = 357 km; with daily images (days 52-59) 14.7 km at 10 urad, 6.2 km at 3 urad.
  Planets: Venus gain 42.6, turn 81.8 deg; Mars 9.7, 13.0 deg; Earth 35.2, 65.1 deg.
  Close aim (55 km altitude): the B-plane map is almost linear (index 0.02 -> 0.003) but 24 % of the samples impact at
  day 5 and ~11 % persist with radio only (0 % with images); the state after the flyby is strongly non-linear until the
  knowledge is good (index 0.31 at day 5, 0.04 at day 52+). The impact fraction is the flag that matters.
- Limits: no manoeuvres or random accelerations with a flyby, one spacecraft, no `bodies`; the Sun is ignored inside the SOI
  and the planet outside; RTN stays Sun-centred; no camera pointing or bias model for `target_angles`; a design with the
  approach along the planet motion gives a hyperbolic heliocentric orbit (docs warn).
- 181 tests pass (20 new). Run the suite file by file (`/tmp/run_all.sh`): one process with all files aborted in JAX
  compilation.

### Phase 7 — Fidelity upgrades  (OPEN; partly overtaken by steps 14–16 of section 9)
**Goal:** close the main gaps to full OD behaviour.
- Differentiable light-time (fixed-point iterations), one-way and two-way Doppler/range.
- Media/colored noise beyond per-pass biases (e.g. exponential correlation via augmented states).
- Calibration of scale factors against reference numbers from the user-provided mission
  (cruise + flyby, TBD).

**Done when:** trends (not absolute values) agree with the reference numbers on the reference
mission within an agreed tolerance, and the calibration procedure is documented.

### Phase 8 — Packaging, docs, and integration  (IN PROGRESS)
Done: documentation site (principles, guides, 9 examples, validation, limits, reviewer pages: architecture and worked example), CI with one job per test file and strict docs build, 213 tests.
Still to do: API stability policy, performance report, packaging.
- Documented public API, examples per phase, API stability policy.
- Performance report (CPU, optional GPU) and benchmark suite.

---

## 5. Validation strategy

| Level | Check |
|---|---|
| Unit | Kepler solver vs. reference; partials vs. finite differences; Hermite interpolant order |
| Integration | Cache + scenario vs. brute-force discrete normal equations |
| Gradients | Autodiff vs. finite differences; vs. rebuilt-cache results |
| Statistical | Monte Carlo covariance vs. formal P, incl. nonlinearity index near flybys |
| Physical | Known qualitative behaviour (diurnal Doppler signature, range/rate degeneracies) |
| Reference mission | Trends vs. numbers for the user-provided cruise + flyby mission (Phase 7) |

---

## 6. Performance targets

| Item | Target |
|---|---|
| Cache build (1 station, 1 arc, ~10⁴ nodes) | seconds, dominated by jit compile |
| Scenario evaluation (single, jitted, CPU) | < 1 ms (target ~10–100 µs for few passes) |
| Batched scenarios (`vmap`) | ≥ 10⁴–10⁵ per second |
| Gradient of metric wrt all pass parameters | ≤ ~5× forward cost |

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Ill-conditioned Λ (scale mixing, weak observability) | Prior-normalised parameters, float64, Cholesky/QR, explicit priors |
| Cancellation and ill-conditioning (Phase 0/1a findings: cond up to ~1e14; float64 normal equations and cumulative-integral caches lose the plane-of-sky information) | Centred per-pass moments, closed-form centred Schur bias elimination, square-root information (QR), validation against high-precision arithmetic |
| Flyby linearisation invalid for close passes | Monte Carlo linearity check, flag in output, arc-break option |
| Grid resolution misses fast dynamics near flybys / short passes | Non-uniform grid, convergence tests, Hermite consistency |
| Kepler solver gradients unstable (near-parabolic) | `custom_jvp` with implicit differentiation, universal variables |
| Optimiser schedules passes outside visibility | Parameterise within windows (sigmoid), hard bounds |
| White-noise optimism | Per-pass bias nuisance terms, later colored noise; calibration factors |
| Formal covariance mistaken for real performance | Clear labelling of outputs; Phase 6 calibration |

---

## 8. Open questions

1. Reference mission (cruise + flyby from a known mission): which one, and what reference data
   (schedule, accuracies, published OD results) is available? Needed by Phase 6.
2. Noise models for delta-DOR and angle observables: placeholder defaults adopted in Phase 2 (0.05 ns, 1 µrad); replace with the values of the reference mission, including quasar, clock and media error terms.
3. Colored-noise treatment beyond per-pass biases: needed before Phase 7?
4. Metrics beyond σ_los / σ_sky: mostly resolved by `gogo/metrics.py` (step A, v0.13). Remaining: the B-plane at
   flybys (needs the flyby phase; the Kepler solver is validated for elliptic orbits only) and velocity knowledge in
   flyby geometry.

## 9. Immediate next steps

1. ~~Phase 0: brute-force reference solver and test data.~~ Done (14 tests passing), plus `gogo/scenario.py`, `gogo/viz.py` and the example notebook `examples/knowledge_evolution_demo.ipynb`.
2. ~~Phase 1a: JAX machinery on the Phase 0 model.~~ Done (29 tests passing).
3. ~~Phase 1b: Kepler arc and Earth motion.~~ Done (42 tests passing).
3b. ~~Phase 1c: weight varying inside a pass.~~ Done (55 tests passing).
3c. ~~Phase 2: observable interface, delta-DOR, angles, discrete events.~~ Done (84 tests passing).
4. ~~Phase 3: visibility, missing-pass analysis, gradients, sweeps.~~ Done (122 tests passing), plus the Earth-orbiter model and RTN knowledge. Next: Phase 4 (several stations and long arcs) or multi-body (step B).
5. ~~Step A: metrics module.~~ Done (135 tests passing). `gogo/metrics.py` gives batched views of the 6x6 covariance
   P: RTN position and velocity, correlation matrices, principal axes (with RTN components and dominant axis), and
   Kepler-element covariance (classical a, e, i, Ω, ω, M or equinoctial a, k, h, p, q, λ, by Jacobian E: C = E P Eᵀ).
   Element covariance is also an input: `SpacecraftSettings.prior_elements_sigma` / `prior_elements_kind` or a full
   `prior_covariance` (P = E⁻¹ C E⁻ᵀ, passed to the engine as a Cholesky factor, so `prior_sigma` may be a (6,6) matrix).
   Element priors need an orbit (geo or kepler dynamics), not cruise. Earth-orbiter notebook section 6 shows it:
   day-14 σ (R, T, N) = 2.5 / 4.0 / 46.5 m, major axis cross-track, element priors matter only early.
6. ~~Step B: several bodies with inter-body observables.~~ Done (148 tests passing).
   - Engine: `Model.n_bodies` = N independent arcs of the same dynamics (parameters and state 6N), `Passes.body` /
     `body2` and `Events.body` / `body2`; `sensitivity(..., body, body2)` puts dh/dx in the blocks of the measured
     bodies. Observables with `pair=True` take two body states: `isl_range`, `isl_rate`, `isl_angles` (geometric, no
     light time). A new pair observable is one `register` call, as for the others.
   - Scenario: `Scenario.bodies` (further `SpacecraftSettings`, with `offset_km` / `offset_kms` to place a companion
     relative to another body), `TrackingSettings.body`, `LinkSettings` (windows, range / rate / bearing sigmas, biases,
     missing windows). `Evolution.body(i)` and `Evolution.relative(i, j)` give the knowledge of a body and of the
     relative state (cross-covariance included, RTN axes of body i); `state_covariance(scn, t, body, relative_to)`.
   - Checks: sensitivities against finite differences, block-diagonal covariance for independent ground links, an
     untracked body stays at its propagated prior, a link improves the relative knowledge and correlates the bodies.
     Example: `examples/formation_demo.ipynb` (two orbiters 30 km apart, day-14 relative cross-track 5 m with a
     range + rate link against 66 m with ground tracking of both).
   - Limits: no light time, occultation or link visibility (windows are specified); no prior correlation between
     bodies; mixed dynamics kinds not supported; the reference solver and `gogo.analysis` (dropouts, gradients, sweeps)
     are single-body (they see the data of all bodies but report body 0); cost grows with the state size 6N.
7. ~~Phase 4: several stations, long arcs, schedule optimisation.~~ Done.
   - Several stations and long arcs were already supported (stations and tracking entries are lists; the engine has no
     per-station state), so Phase 4 became timing and the optimiser. 3 stations, 60 days, Kepler cruise (362 engine
     passes): knowledge at day 60 in 25.7 ms with the default 12 quadrature nodes per segment, 9.2 ms (nq=4,
     5e-9 relative difference), 7.2 ms (nq=3, 1e-6), 4.9 ms (nq=2, 4e-5). The <5 ms target is met only at nq=2; nq=3
     is the default of the optimiser. `examples/benchmark_phase4.py`.
   - `gogo/optimize.py`: `optimize_schedule(scn, t, metric, budget_hours, ...)` chooses the tracking length and the
     position inside every candidate arc (the whole visible arc of each station and day, `candidate_scenario`) to
     minimise log(metric) at epoch t under a total-hours budget. Variables: length [h] and start fraction per arc,
     so every window stays inside its visible arc by construction (instead of sigmoid reparameterisation); SLSQP with
     autodiff gradients and a linear budget constraint. Returns `ScheduleOptimum` (windows, hours by station,
     nominal / equal-share / all-arcs reference knowledge, `passes()` for the engine, `x` for warm starts).
   - Result, 3 stations, 60-day Kepler cruise, target day 45, budget = the nominal 544 h: total RTN knowledge
     0.1815 km (nominal 4 h centred passes) -> 0.1343 km (-26%); 364 variables, 315 iterations, about 80 s. Most
     of the time goes to Canberra (279 h, against Goldstone 105 h and Madrid 160 h). Example:
     `examples/schedule_optimization_demo.ipynb`.
   - Checks (tests/test_optimize.py): the gradient against finite differences, budget and visibility respected, better
     than the equal share, equal to or better than a brute-force grid on a two-arc problem, a single shortened window
     sits at an arc end, stations are chosen within the budget.
   - Limits: the optimum is local; weight profiles and elevation weighting are rejected; one target epoch; the
     contiguous window per arc (no split passes); station coordinates as estimated parameters were considered and not
     added (revisit with the nuisance parameters of Phase 5).
8. Refactor (v0.16, no behaviour change): `scenario.py` split into `settings` (dataclasses), `model` (model construction),
   `schedule` (transits, visibility, windows, profiles) and the facade `scenario` (passes, events, `Evolution`, evaluation,
   `describe`; re-exports everything, so `gogo.scenario.X` still works); the station / body arguments of passes and events
   are bundled by `engine.link_ids`. 148 tests unchanged. Not done: the `TrackingSettings` redesign (breaks the API;
   to be driven by what Phase 5 needs).
9. Phase 5, first part: estimated manoeuvres and random accelerations (see the Phase 5 section above). Done.
   - Engine: `Model.man_t` / `man_body` and parameters `p = [bodies (6N), dv (3 per manoeuvre)]`; `spacecraft_state` restarts the
     arc after every manoeuvre from the state plus the velocity change; only the arc containing t is propagated, so the cost
     grows with the number of parameters, not with their square (3 stations, 60 days: 9 ms with none, 22 ms with 51
     parameters, 36 ms with 96). Everything downstream (rows, QR, evolution, analysis, optimiser) is generic in n.
   - Scenario: `ManoeuvreSettings` (time, nominal dv, isotropic execution sigma, gain error along the burn),
     `AccelerationNoiseSettings` (piecewise-constant random acceleration per axis, independent per interval, lumped as a velocity
     change at the middle of the interval).
   - Example, 3 stations, 60 days, 2 m/s burn at day 30 with 1 cm/s + 1 % error: RSS position knowledge 213 m before,
     1.2 km at the peak (1.5 days after), back within 25 % after 8 days, 13 % above the no-burn curve at day 60. Random
     acceleration noise of 1 nm/s^2 every 4 days puts the day-60 knowledge at 660 m against 175 m without.
     `examples/manoeuvre_and_process_noise_demo.ipynb`.
   - Checks (tests/test_manoeuvre.py): state jump and continuity, Jacobian against finite differences (Kepler, two burns),
     dense independent brute-force covariance for the cruise model (agrees to 0.2 %), knowledge unchanged before a
     burn and degraded after it, zero error changes nothing, gain error along the burn only, interval count and growth.
   - Not done in Phase 5: shared (per-group) biases, finite burns, timing errors, the thrust-direction error model beyond
     isotropic + gain, colored-noise media. Pass windows follow the trajectory without the manoeuvres.
10. Phase 5, second part (v0.17): shared biases and the checks. Phase 5 is complete (161 tests passing).
   - Shared (per-group) biases: parameters with the bias as prior sigma, one per component of the observable, entering every
     pass of the group as a constant column of dh/dq (`Model.bias_base` / `bias_dim`, `Passes.grp`). Passes stay additive
     information blocks, so the dropout, gradient and optimisation tools work unchanged. Scenario: `TrackingSettings.
     shared_range_bias_sigma_km`, `shared_doppler_bias_sigma_kms`, `shared_bias_every_days` (a bias independent per chunk
     of days: a drifting one). Independent of the per-pass bias.
   - Findings (1 station, 30 days, Kepler, 10 m range bias): a shared bias sets a floor on the line-of-sight knowledge
     (10 m, never averaged down); a weekly one 4.5 m, per-pass independent 3.5 m, none 0.07 m. The plane of sky is unaffected by
     a shared bias (1.32 km) and by a weekly one (+5 %), but an independent bias in every pass doubles it (2.58 km), because
     it removes the mean range of each pass. `examples/nuisance_parameters_demo.ipynb`.
   - Checks (tests/test_nuisance.py): a single pass with a shared bias equals the same pass with a per-pass bias; ordering
     none <= shared <= chunked <= per-pass; the dense brute-force covariance with a shared bias agrees (0.3 %); a short pass with a
     free bias has information w dt^3/12 g'g'^T (equal to 0.5 %, and 8x for twice the length: the roadmap's dt^3 law);
     long-pass limit w dt Cov(g) (0.2 %); the parameter covariance is symmetric, positive definite and never larger than the
     prior for cruise and Kepler models with bias, manoeuvre, acceleration-noise and multi-body parts.
   - Unobservable directions: the prior-normalised parameters make the information I + sum, so the covariance exists and is
     bounded by the prior whatever the data cannot see (the test above); no pseudo-inverse is needed.
   - Not in Phase 5, moved to Phase 7 with the media model: colored (time-correlated) measurement noise; also not done: shared
     biases for inter-body links and events, finite burns, manoeuvre timing errors, thrust-direction error models.
11. Phase 6 (v0.18): flybys. Patched-conic dynamics, hyperbolic propagation, mission design from v_inf and the B-plane aim,
   B-plane knowledge and amplification, Monte Carlo linearity check with impact fraction, onboard `target_angles`
   observable; Venus, Earth, Mars; generic mission (a real reference mission is still open). 181 tests passing.
   See the Phase 6 section for the findings.
12. Earth-orbiter noise levels (2026-11-10, user correction): the demo used deep-space quality (range 1 m, Doppler 0.1 mm/s,
   bias 0.1 mm/s) and no dynamic noise, which gave a semi-major axis 1-sigma of 2 cm at day 14. The Earth-orbiter notebook
   now uses ground tracking quality (range 5 m, Doppler 1 mm/s per 60 s, per-pass range bias 5 m, no Doppler bias: user, 10:08) and a floor of
   dynamic noise (random acceleration 1e-13 km/s^2 = 0.1 nm/s^2 per axis, a new value every 48 h). Day-14 1-sigma: a 1.2 m,
   RTN 16 / 44 / 301 m (was 2.5 / 4 / 46.5 m); with a 1 mm/s Doppler bias it is 31 / 50 / 556 m. Scan (with Doppler bias): a at day 14 is 1 to 3 m for range 2-10 m and Doppler 0.5-1 mm/s with
   1e-13 km/s^2; 1e-12 km/s^2 gives 8 to 20 m. The range-noise and Doppler-noise defaults of `TrackingSettings` (deep space) are unchanged; the
   levels are placeholders until the real station and spacecraft values are given.
   Presets (user, 10:40): `TrackingSettings.preset(name, **overrides)` and `AccelerationNoiseSettings.preset(name, **overrides)`
   with `TRACKING_PRESETS` (`ground_earth_orbit`, `deep_space`) and `ACCEL_NOISE_PRESETS` (`earth_orbit`, `deep_space`) in
   `gogo/settings.py`; `preset_names()`; tests/test_presets.py (5); docs page guide/presets.md. All examples use them; the Earth
   notebook has a section 7 that overrides one value at a time (a follows the dynamic noise, cross-track the tracking quality);
   the Earth orbiters of the missing-passes and formation notebooks now use `ground_earth_orbit` + the `earth_orbit` floor
   (they had deep-space noise). 186 tests.
   Follow-up (user, 10:17): the Doppler bias stays available but its library default is now very small, 1e-10 km/s (0.1 um/s;
   was 1e-7); the deep-space notebooks that relied on the old default now use the `deep_space` preset (Doppler bias 0.1 mm/s), so
   their numbers are unchanged. Open: what dynamic noise floor and tracking quality are right for the real orbit (SRP
   area-to-mass, drag, station ranging performance).
13. CI (2026-11-10): `.gitlab-ci.yml` (tests per file, `mkdocs build --strict`, Pages deploy on the default branch), `.gitignore`;
   docs jobs call `python -m mkdocs` and install `requirements-docs.txt`; pyproject now has the build system, `scipy` as a dependency and a `docs` extra.
14. Secular J2 (2026-11-10, step 1 of the dynamics plan): `SpacecraftSettings.j2` for the Earth orbiter. First-order secular
   theory written as rotations of the Kepler orbit (about the orbit normal by argp_dot t, about z by raan_dot t, Kepler time
   t Mdot/n): no singularity at e = 0 or i = 0, the autodiff STM contains the drift-rate dependence on a, e, i; engine
   `kepler_j2_propagate`, `Model.secular_j2` + `Model.j2`; reference `GeoModel(j2, j2_mode="secular"|"full", req)` with an
   independent element-form model (FD STM) and the full J2 acceleration with variational equations (DOP853).
   Findings (formal knowledge, same passes, secular / full-J2): 6x17 Re i=15 deg 14-60 d within 1 %; GEO-like 6.6x6.7 i=5 deg
   60 d within 0.1 % (two-body up to 14 % off); MEO within 2 %; LEO not usable (10 % to 2x). The nominal trajectory is the mean-
   element one (hundreds of km from the full path after 14 d from an osculating state). Schedule slots use the J2 anomaly rate.
   195 tests (9 new in test_j2).
   Decisions for the next steps (user, 12:32): (1) CR3BP: initial states supplied by the user (rotating barycentric frame, km and
   km/s, plus an epoch phase), Sun-Earth and Earth-Moon through `mu`; (2) asteroid: heliocentric Kepler orbit with an UNCERTAIN
   state, estimated GM (prior case dependent, 50 % or more) and Cr (SRP scale around 1, area-to-mass given), observables ground
   range/Doppler + optical angles + lidar range if easy; orientation, spin and landmarks later; (3) the numerical backend is
   accepted at about a second per arc; schedule-independent grid cache; (4) GODOT left out for now.
15. Numerical backend (2026-11-10, step 2 of the dynamics plan): `gogo/fast/numeric.py`. RK8 (DOP853 coefficients, vendored in
   `_dop853.py`) fixed step in `lax.scan`, augmented state x + Psi (epoch state and dynamic parameters) with autodiff Jacobians,
   value/1st/2nd derivative at nodes, quintic Hermite; cache independent of the schedule (14 d, 6x17 Re: 2 s build, 0.1 s
   recompiled). `Model.numeric` + `Model.traj`: x(t) = x_nom + Psi (p - p_nom); `numeric_from_model(m, force, theta, theta_sigma, t_end)`
   puts theta after the epoch state with its own prior. Forces `CENTRAL`, `central_j2`, custom `Force(acc, names)`. `states_at`,
   `monte_carlo_states`, `nonlinearity` for the exact nonlinear side. Acceptance met: central force == closed-form Kepler state,
   STM and GM column; full J2 == reference DOP853 STM. GM estimated (prior 50 %) on the 6x17 orbit: R/T/N 15.8/42/294 m ->
   22.5/81/359 m, GM learned to 4e-7. Limits: single body, no manoeuvres/flyby in the same model. 202 tests (7 new). CI matrix
   now includes test_j2 (was missing) and test_numeric. Next: CR3BP (step 3), small body (step 4).
16. Small body (2026-11-10, step 4 of the plan; CR3BP postponed by the user): `gogo/proximity.py`, `AsteroidSettings`, `Scenario.asteroid`,
   `Model.proximity`. Spacecraft relative to the body (point-mass gravity + cannonball SRP, GM and Cr estimated, numerical backend), body on
   a heliocentric Kepler arc with an uncertain state (elements or state; sigma, element sigma or covariance priors, same for the relative
   orbit), 12-state [spacecraft, body] so ground range/Doppler, lidar range, range rate and optical angles (inter-body links
   `LinkSettings(0, 1)`) and `Evolution.relative(1, 0)` work unchanged. `make_scenario` builds the carrier two-body scenario, `terminator_elements`,
   `parameter_knowledge`. Acceptance: relative state and sensitivities vs independent DOP853 (the body integrated alongside).
   Example (placeholders, 30 d, 1.5 km terminator orbit, GM 50 %, Cr 1 +- 0.2): relative position RSS ground only 0.8 m -> lidar+optical 16 mm,
   GM 1.5e-3 -> 6e-6, Cr 1e-3 -> 5e-5; the body's heliocentric position stays 0.3 km (ground-limited). The GM prior hardly matters. Not
   modelled: solar tide on the relative motion, irregular gravity, spin/orientation/landmarks, manoeuvres in the same scenario, light time.
   213 tests (11 new in test_proximity); example `examples/asteroid_demo.ipynb`.
17. Docs for reviewers (2026-11-10): `docs/architecture.md` (module map, data objects, algorithms 6.1–6.14 plus proximity 6.13b, correctness table) and
   `docs/walkthrough.md` (one Doppler pass, step by step), in a "For reviewers" nav group. All maths in every page is now `$...$` / `$$...$$`
   (the `\(..\)` and `\[..\]` forms do not render in GitLab and similar viewers); MathJax config follows the Material recommendation.
   The pages' companion scripts `examples/pass_walkthrough.py` and `tools/check_doc_links.py` are in the repository (link check clean).
18. Nuisance notebook and Apophis flyby sequence (2026-11-10).
   (a) `examples/nuisance_parameters_demo.ipynb`: new section "How well is the shared bias itself known?": the shared range bias is separable from the line of sight
   only to about 450 m (prior 10 m: not learned; 1 km: 423 m; data only: 467 m; correlation with the line-of-sight position -1.00), table of prior vs posterior, evolution panels
   (bias sigma, line-of-sight sigma, correlation); the pass-length law in absolute units with a definition of the pass information, its trace and the exponent, and the local exponent
   (3 with a free bias, 1 without; absolute information 1e5 vs 4e10 for a 6 h Doppler pass).
   (b) Library: `numeric.propagate_arcs` and `grid_step` (arcs joined by impulsive manoeuvres, execution errors as estimated parameters with exact derivatives, arc axis in the cache, one
   compilation); the proximity model accepts `Scenario.manoeuvres` (parameter layout [rel, GM, Cr, dv, body, biases]); `AsteroidSettings.step_s`; `proximity.design_sequence`
   (Newton shooting with exact Jacobian, GM continuation, backtracking), `rectangle_sequence`, `closest_approach`, `manoeuvre_settings`, `sun_frame`; compiled force cached per settings;
   `describe` handles hyperbolic relative orbits. Tests: `tests/test_proximity_arcs.py` (6; against an independent DOP853 with the same velocity changes). 219 tests.
   (c) `examples/apophis_flyby_demo.ipynb` (placeholders): 7 arcs of 4 d and 3 d in a 48 x 36 km rectangle on the Sun side (the four sides, then the diagonals), a manoeuvre at every corner,
   diagonals crossing 2.0 km above the surface at 18 cm/s; knowledge evolution for Earth only / + optical / + optical and lidar, altitude at the closest approaches in real time and after the fact,
   reconstruction of the manoeuvres, GM and Cr, sensitivity to the execution error.
   Limits found: the corner plane comes out through the body (gravity bends the arcs); the design has two mirror solutions (Sun side or far side); the Monte Carlo / linearity helpers are single-arc only.
19. **User interface clean-up (2026-11-11), a breaking change of the settings API.**
   (a) Stations and bodies are referred to by name only (`TrackingSettings.station/.body`, `LinkSettings.body_a/.body_b`, `EventSettings.stations`, `Evolution.body/.relative`, `state_covariance(body=, relative_to=)`);
   `Scenario.__post_init__` resolves the names (errors list the valid ones) and stores the indices the engine uses; `None` is allowed only when unambiguous.
   (b) `manoeuvres` and `accel_noise` are fields of `SpacecraftSettings` (so of every body); `Scenario.manoeuvres/.accel_noise` are derived read-only views.
   (c) `ManoeuvreSettings.frame` ('equatorial' | 'ecliptic'); all settings fields are described in `gogo/settings_docs.py` and the reference page is generated (`tools/gen_settings_reference.py`), a test fails for a missing description.
   (d) Scenario helpers: `drop_passes`, `degrade`, `vary_link`, `vary_event`, `degrade_event`, `add_station/tracking/link/event`, `with_manoeuvres`, `with_accel_noise`.
   (e) `proximity.arc_sequence`: arbitrary waypoints in the Sun frame with optional closest-approach constraints (shared free height), per-arc diagnostics and warnings (impact, mirror branch,
   manoeuvre inside a ground pass); `rectangle_sequence` was one example built on it (removed later: the Apophis example now writes its waypoints explicitly).
   (f) Guide: Building a scenario, Recipes, Settings reference, Frames and conventions, Where things live; their code blocks are executed by `tests/test_guide_code.py`. 226 tests.
20. **Interface round 2 (2026-11-11, done, conservative plan):** (1) frames: `gogo/frames.py` (origin + axes, definitions, conversions), generated definitions in the guide, `settings.AU`; (2) epochs (done): `start_epoch` with `end_epoch` or `duration_days`, Earth rotation and Earth/planet longitude from the date (`gogo/epoch.py`, `epoch_for_first_transit`), entries validated inside the scenario; `gmst_epoch_deg` removed, so pass timings in tests moved with the geometry (four tests pinned to a start epoch); (3a, done) spacecraft state forms `cartesian`/`kepler`/`keprad` with `origin` and `axes` (`model.initial_state`, `sc.companion`, `R_EARTH`; `OrbitSettings`, `range_km/ra_deg/dec_deg/velocity_kms` and `offset_*` removed; the obliquity default is now the frames value 23.4392911 deg); (3b, done) settings: required essentials, prior forms, `ExecutionError`, required `body` in tracking and events; (3c, done) `Scenario.spacecraft` is a tuple of spacecraft (`bodies` removed, `scn.with_spacecraft(...)`), `SrpSettings`, `SmallBodySettings`, `Scenario.small_body` and `dynamics="proximity"` (spacecraft state relative to the body, `origin` = its name; one spacecraft; `AsteroidSettings` and `make_scenario` removed, `arc_sequence(small_body, spacecraft, ...)` returns a `Design` with `.state` and `.manoeuvres(execution_error=...)`); (4, done) migration of the engine call sites, proximity, helpers, tests, builders and docs; the before/after check: the suite (253 tests, 27 files) agrees with its independent references, and the notebooks that do not depend on the Earth's position reproduce their numbers (the asteroid case: GM 6.1e-6, Cr 5.0e-5 unchanged to 1-2 %); numbers that depend on the geometry moved with the epoch model; (5, done) guide pages migrated, `docs/guide/migration.md`, `AGENTS.md`; (6, done) new plots (Earth orbit projections with the passes and the ground track with the station visibility; heliocentric overview and 3D Sun-frame arcs for Apophis) and all notebooks rebuilt; (7, done) release checks. Each step is gated by the test suite and the strict docs build, and must improve user, developer and agent experience.
21. Next steps (proposed, in rough priority order):
   a. `bias_treatment="estimate"|"consider"` switch for per-pass and shared biases, with a notebook comparing the two (consider covariance
      is never smaller than the estimate one).
   b. ~~Nuisance-parameter notebook update~~ (done, item 18a).
   c. Proximity fidelity: Sun as third body / solar tide, irregular gravity, then spin, orientation and landmarks (step C below), ~~manoeuvres inside numeric/proximity scenarios~~ (done for the
      proximity case, item 18b), flybys and per-arc caches for the other models; Monte Carlo and linearity checks for sequences of arcs (a 50 % GM error bends the arcs a lot).
   d. CR3BP (postponed by the user): inertial or rotating input, Earth–Moon phase explicit; caveat circular primaries vs real ephemerides.
   e. Phase 7 items: coloured noise, light time, occultation, Earth orientation when compared with real schedules.
   f. Validation against real OD / OEM data with real noise and dynamic-noise-floor values (GODOT deliberately left out for now).
   g. Housekeeping: ~~add the two missing scripts above~~ (done: `examples/pass_walkthrough.py`, `tools/check_doc_links.py`), run the link check in CI, split the slow test files in CI, API stability policy, performance report.
22. Step C (open-ended): proximity dynamics (small-body gravity, solar radiation pressure, manoeuvres, optical
   landmarks), probably best with GODOT ephemerides and force models.

## Engine redesign (design/)

Plan: `design/architecture-proposal.md` (what and why), `design/implementation-plan.md` (phases 0 to 7, acceptance gates), `design/executive-summary.md` (how the current engine works).

- **Phase 0 (done):** snapshot of the legacy engine, golden cases for every family (`tests/golden`, 13 cases, recorded with `tools/make_golden.py`), the parity test `tests/test_golden.py` (`GOGO_ENGINE=core` for the new core; unported cases skip). 269 tests.
- **Phase 1 (done):** `gogo/core` with the parameter registry (`params.py`), the trajectory as a chain of segments and impulses (`trajectory.py`) and `compile_trajectory` for cruise, Kepler, geo and J2 (`compile.py`); `tests/test_core_trajectory.py`. 293 tests.
- **Phase 2 (done):** observables on a state accessor (`core/observables.py`, shared registry), geometry (`core/geometry.py`), sources with the arrival rule (`core/sources.py`), per-pass and shared biases as registry parameters, the accumulator (`core/information.py`: rows, QR, knowledge at t, evolution, `delay_sweep`), `compile_model`, `scenario.evolution(engine="core")`. New capability: data latency (`latency_s`, `arrival` of the tracking, link and event settings). The evolution of the seven closed-form golden cases equals the record to 1e-9 (sigmas 1e-6); warm run time equal to the current engine. `tests/test_core_evolution.py`. 314 tests. Not yet in the core: dropout and ranking studies, gradients with respect to the schedule, noise scaling (phase 6), manoeuvres (3), proximity (4), flyby (5).
- **Phase 3 (done):** manoeuvres (execution-error prior, frames) and random accelerations as impulses on the chain (`core/compile.py`), and the correlated acceleration block: `AccelerationNoiseSettings.correlation_hours`, a first-order Gauss-Markov (ECRV) prior $\sigma^2 e^{-|\Delta t|/\tau}$ (core only; the current engine refuses it). The three golden cases with impulses equal the record to 1e-9, warm run time equal to the current engine; the impulse sensitivity equals DOP853 finite differences. `tests/test_core_impulses.py`. 327 tests. Open: the flyby with manoeuvres (phase 5).
- **Phase 4 (done):** the cached numeric segment as a relative chain in the core (the spacecraft = small body on a Kepler arc + a cached relative arc, GM, Cr and manoeuvres inside the cache; no `geometry_scenario` for the dynamics) and the **handover**: a heliocentric Kepler cruise that arrives at the small body, the relative state and its sensitivity chained into the cache (`compile.arrival_bodies`, passed as `bodies=` to `compile_model`; not in the settings until the API decisions of phase 7). Both proximity golden cases equal the record to about 1e-11 (tolerance 1e-6), warm run time equal. The schedule code still uses `geometry_scenario` for windows and visibility. `tests/test_core_proximity.py`. 340 tests. `numeric.propagate_arcs` has a `t_start`.
- **Phase 5 (done):** the flyby as a chain (`Chain.bounds`/`segments`, `Planetocentric` segment, patches as frame changes; `core/compile.py::_flyby`), **manoeuvres and random accelerations inside the planetocentric arc** (new: the current engine refuses them), the planet in the link geometry for onboard angles, and the flyby metrics on the chain (`core/bplane.py`: B-plane knowledge and evolution from $J_q P_q J_q^T$, Monte Carlo of the non-linear chain, amplification). The recorded flyby is reproduced to 1.8e-9 (family tolerance 1e-8: the record's own hyperbolic Newton is converged to about 1e-9), warm run time equal. The defining test is an independent DOP853 integration of a flyby with a manoeuvre and random accelerations inside the hyperbola. `tests/test_core_flyby.py`. 354 tests.
- **Phase 6 (done):** the analyses on the core (`core/analysis.py`: lost passes, ranking, greedy selection, Bernoulli Monte Carlo, schedule gradients, noise scaling, window sweeps; shared preparation of compressed pass factors at the cutoff), `engine="core"` on `dropout_study`, `schedule_gradients`, `noise_scaling`, `window_sweep`, `optimize_schedule`, `knowledge`, `knowledge_rtn`, `state_covariance`, and `proximity.core_parameter_knowledge`. All recorded analyses are reproduced (sigmas at 1e-6, costs at 1e-5); the studies respect the arrival rule and run on a flyby with impulses. `tests/test_core_analysis.py`. 371 tests. `design_sequence` and `arc_sequence` are numerical and never used the engine.
- **Phase 7 (switch, done):** the core is the default engine of `scenario.evolution`, `knowledge`, `knowledge_rtn`, `state_covariance`, the analyses, `optimize_schedule` and the flyby metrics (`engine="fast"` keeps the previous engine as the frozen test oracle; it is not deleted). The ten example notebooks re-executed on the core with their pages and figures regenerated; every printed number unchanged to 3 digits apart from timings. `information.physical_covariance`, `bplane.relative_to_planet`. `tests/test_core_switch.py`. 387 tests. API decisions (explicit trajectory in settings, one source type, named result objects, handover in the settings) are deliberately not taken here: they are discussed separately.
- **Phase 8a (the interface, done):** `gogo/units.py` (`Duration`, `days`, `hours`, ...) and `gogo/spec.py` (`Scenario`, `Station`, `Trajectory`, `Arc`, `Impulse`, `Flyby`, `AccelNoise`, `Prior`, `Pass`, `Event`, `Latency`; `from gogo import ...`). A scenario is lowered to the settings (`Scenario.lowered()`), so the engine is unchanged; `from_legacy` brings a settings scenario over; `drop` and `degrade` take names. All 13 golden cases round-trip; `tests/test_spec.py`; guide page `docs/guide/interface.md`. 416 tests. Next: 8b (compile from the trajectory, explicit patches, passes from the core trajectory, no `geometry_scenario`), 8c (named result objects), 8d (studies as methods, port tests, notebooks and docs). Plan: `design/implementation-plan.md` section 8.
- **Phase 8b-1 (nominal geometry from the core, done):** `gogo/core/nominal.py` gives the schedule code (transits, windows, visibility, elevation, orbit slots, weight profiles, events) the nominal motion of the core's own chain, for cruise, Kepler, J2, the patched flyby and the probe relative to a small body, in place of the reference model and the rewritten `geometry_scenario`; the engine's `Geometry` is built from the settings directly. Windows follow the motion as designed (without manoeuvres and random accelerations), as before. Golden record (core) unchanged at its tolerances, including both proximity cases. `tests/test_core_nominal.py`. 428 tests. `geometry_scenario` remains only for the previous engine (`engine="fast"`) and the reference model, the oracle. Next: 8b-2 (explicit patches and mixed dynamics compiled from the interface).
- **Phase 8c and 8d-1 (done):** named results (`gogo/results.py`: `Gradients`, `NoiseScaling`, `WindowSweep`; `.table()` and `.plot()` on `Evolution`, `DropoutStudy`, `ScheduleOptimum` and the flyby results) and the studies as methods of the interface's `Scenario` (`dropouts`, `gradient`, `noise_scaling`, `window_sweep`, `optimise`, `bplane`, `bplane_evolution`, `amplification`, `linearity_check`); `gogo.fast` removed; the interface reference is generated (`tools/gen_interface_reference.py`). `tests/test_results.py`, `tests/test_studies.py`. 8d-2 followed (below).
- **Phase 8d-2 (the port, done):** the golden cases are written with the interface (`tests/golden/cases.py`; the earlier settings-based ones stay as `cases_legacy.py`, and `tests/test_spec.py` checks that the two lower to the same settings, while the golden record, recorded by the removed engine, still holds); the guide pages (`building`, `recipes`, quickstart, presets, scenario, where, flybys, multibody, frames, proximity) and the ten notebooks (re-executed with `tools/run_notebook.py`; every printed number equals the earlier output) use `Scenario`, `Trajectory`, `Pass`, `Event`. New: `Scenario.with_companion`, `covariance(..., relative_to=)`, `evolution(covariance=True)`, `Design.elements` (arc designs as trajectory elements). `gogo.settings` is documented as internal, the settings reference is retitled, the migration page says where each field went; the constructors are retired from `gogo.scenario` (8d-3). `tests/states.py` (the test factories with the former defaults) stays: the adapter-based tests exercise the lowered form.
- **Phase 8b-2 (explicit chains, done):** `Planetocentric` and `Patch` in the interface; the lowering sets the internal `Scenario.chain` (`core.compile.Patches`), which `compile._bodies` turns into the chain of a flyby written out: heliocentric Kepler arcs, planetocentric hyperbolas, patches at fixed epochs, impulses (manoeuvres and random accelerations) in any arc, a check that an entry patch is hyperbolic. The B-plane reads the first encounter of such a chain; `engine="fast"` refuses it. The golden flyby written out equals the designed one (covariance to 1e-10); a DOP853 oracle covers impulses in both frames and a two-planet sequence. `tests/test_core_chain.py`. 427 tests (after the removal of `gogo.fast`). Not yet: other dynamics changing between arcs (cruise, Earth orbit, proximity) and the B-plane of several encounters (8c).
- **Phase 8d-3 (settings namespace retired):** the legacy constructors (`SpacecraftSettings`, `Scenario`, ... ) are no longer attributes of `gogo.scenario`; reading one issues a `DeprecationWarning` and serves the class from `gogo.settings`. The oracle tests keep building lowered scenarios (pytest ignores that one message); `tests/test_spec.py` checks the warning.
- **Phase 8d-4:** `Pass.start` / `Pass.end` (durations or epochs; default the whole scenario) set a tracking range for station passes (`TrackingSettings.start_days` / `end_days`); numbering still counts from the scenario start. Recipe "Track in time ranges"; `test_a_pass_has_a_tracking_range`.
- **Phase 8d-5:** `Scenario.cutoff(at)` (`DataCutoff`: the evolution with all the data next to the one where the data stop at `at`; `.table()`, `.plot()`, `.loss()`) and `evolution(data_until=)`; the cut-off clips the passes and zeroes the weight of later passes and events in the sources (`core.evolution.cut_sources`), so it reuses the compiled computation. `test_a_data_cutoff_equals_the_propagation_of_the_covariance_without_data`.
- **Phase 8b-3 (arrival at a small body, done):** engine `core.compile.Handover` (heliocentric Kepler arc with manoeuvres, handover at the arrival, proximity after, manoeuvres on both sides, checked against DOP853, finite differences and `jacfwd`) and the interface: a `Patch` from `Kepler(central='sun')` to `Proximity` lowers to it; `proximity.cruise_start` gives the launch state. Tests in `test_core_proximity.py`, `test_spec.py`. Open: the heliocentric state specified backwards from the arrival (`cruise_start` is the helper), a flyby and an arrival in one trajectory.
- **Open (saved for later):** compile before computing. The cost of a first `evolution` (about 13 s here) is JAX compiling for the table sizes. Options: `Scenario.compile()` (run the computation once on the scenario's own tables, for a notebook setup cell or the start-up of a web app) and JAX's persistent compilation cache (`jax_compilation_cache_dir`, so a restart skips the compile; to be measured with this code). Also open: a public `cutoff` over a list of times (the loop over `cutoff` is the supported form today) and dashed cut-off lines in `evolution_figure`.
- **tidy-5 (planned, start when asked):** (0) a trajectory contract: builders per kind of motion out of `compile.py`, accessors so `nominal.py` and `bplane.py` stop reading chain internals, a declared parameter slice; (1) remove the star imports and unused names from `scenario.py`, `model.py`, `schedule.py` (behind the deprecation shim); (2) split `spec.py` (constructors, lowering, study methods); (3) decide on retiring `gogo.settings` as the engine's input; (4) run mypy and ruff, fix the type holes and the long lines; (5) a current-state summary at the top of this file. No change of behaviour; the tests are the guard.
- **Test time (measured 2026-11-19):** the persistent compile cache (`gogo.enable_cache()`, on in `tests/conftest.py`) takes the suite from about 80 CPU-min to 47 (first run) and 16 (warm run, about 11 min wall on two streams). `test_flyby.py` and `test_core_flyby.py` use about 4 GB each: run them one after the other. Not done: a fast tier (`-m "not slow"`), shared scenario sizes, padded tables.

## DBE-P migration (design/dbep-migration.md)

Decided 2026-11-27 (supersedes "no external physics backend" in *Decisions taken*): gogo consumes dynamics through DBE-P, the protocol of
the `dbep` package. The order is analytic back-ends first, so that the consumer layer is tested against the same maths as the golden
record (parity to rounding), then proximity operations through didi's integrated small body, where differences of ephemeris and time
scale are expected and measured. The analytic back-ends live in gogo for now; the flyby back-end rotates its ecliptic states to ICRF
internally, so gogo's interface keeps `axes="ecliptic"` and DBE-P keeps ICRF only. Steps, acceptance and risks: `design/dbep-migration.md`.
