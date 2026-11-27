# gogo core redesign: implementation plan (draft)

Companion to `gogo_architecture_proposal.md`. Decisions already taken there: new subpackage `gogo/core` in the same repository; cached variational sensitivities chained by one generic matrix product; patch epochs fixed at nominal; independent impulses plus a Gauss-Markov (ECRV) covariance block; every source carries an arrival rule. The API decisions were taken after phase 7 (section 8): an explicit trajectory, one source family, named result objects, the handover declared in the trajectory.

**Status:** phase 8a done (the interface: durations, trajectories, sources, lowering to the settings; section 8); phase 8c done (named results with `.table()` and `.plot()`); phase 8d-1 done (the studies as methods of `Scenario`, `gogo.fast` removed, generated interface reference); phase 8d-2 done (golden cases, guide pages and the ten notebooks written with the interface; `gogo.settings` documented as internal, its constructors kept for one more release); phase 8b-1 done (nominal geometry from the core, no `geometry_scenario` in the core path); phase 8b-2 done (explicit chains with `Patch` and `Planetocentric` compiled from the interface); phase 0 done (golden cases, parity harness); phase 1 done (`gogo/core`: registry, trajectory chain, compile for cruise, Kepler, geo, J2); phase 2 done (observables, sources with the arrival rule, accumulator, latency; `engine="core"`); phase 3 done (manoeuvres, random accelerations, correlated Gauss-Markov block); phase 4 done (cached numeric segment, proximity operations, heliocentric arc handed over at arrival); phase 7 done (the core is the default engine, `gogo.fast` kept as the frozen oracle, notebooks re-executed; API decisions deferred); phase 6 done (the analyses on the core: dropouts, ranking, greedy, Monte Carlo, gradients, noise scaling, sweeps, schedule optimiser, `engine="core"` on the scenario-level functions); phase 5 done (the flyby as a chain with patches; manoeuvres and random accelerations inside the planetocentric arc; B-plane metrics, Monte Carlo, amplification in `core/bplane.py`).

## 1. Principles

- **Parity before features.** Each family is ported and compared with the legacy engine before anything new is added to it.
- **Both engines run side by side.** `Scenario` gets an internal switch `engine="legacy" | "core"`, so every parity test runs the same scenario through both.
- **The oracle stays independent.** The DOP853 variational solver checks every segment kind and every new composition. It is never imported by the core.
- **Small, releasable steps.** After every phase the whole suite is green and the docs build strict.

## 2. Phases

```mermaid
flowchart LR
    P0["0 Baseline<br/>golden results, parity harness"] --> P1["1 Parameters and trajectory<br/>registry, segment chain, Kepler, geo, cruise"]
    P1 --> P2["2 Observables, sources, accumulator<br/>arrival rule, latency"]
    P2 --> P3["3 Impulses<br/>manoeuvres, accel noise, ECRV block"]
    P3 --> P4["4 J2 and numeric segments<br/>proximity without the shim"]
    P4 --> P5["5 Flyby as a chain<br/>flyby + manoeuvres + accel noise"]
    P5 --> P6["6 Analysis and optimisation<br/>dropouts, sweeps, gradients"]
    P6 --> P7["7 Switch and retire legacy<br/>docs, examples, API decisions"]
    P7 --> F["Later<br/>GNSS, low thrust, custom_jvp"]
```

| Phase | Builds | New capability unlocked | Size |
|---|---|---|---|
| 0 Baseline | golden covariances for every scenario in the tests and notebooks; parity harness; composition-test skeleton | none | S |
| 1 Parameters and trajectory | parameter registry (names, priors, covariance blocks); the segment interface (`x_nom(t)`, `Psi(t)`); boundary rules (impulse, patch, frame change); Kepler, geocentric and cruise segments; `compile()` from `Scenario` for these | none | M |
| 2 Observables, sources, accumulator | observables on a state accessor; sources with the arrival rule; per-pass and shared biases; events; rows, QR, knowledge at t, evolution; formations (several bodies, inter-body links) | **latency** | L |
| 3 Impulses | manoeuvres with execution error; random accelerations; the ECRV covariance block | correlated process noise | M |
| 4 J2 and numeric segments | secular J2; the cached numeric segment (state and Psi); the chain across the arrival boundary; small body and proximity without `geometry_scenario` | heliocentric arc followed by proximity operations | L |
| 5 Flyby as a chain | planetocentric hyperbola, patches at fixed epochs; B-plane metrics, Monte Carlo, onboard angles | **flyby + manoeuvres + accel noise** | M |
| 6 Analysis and optimisation | dropouts, ranking, greedy, Monte Carlo, sweeps, noise scaling, gradients, schedule optimiser, `arc_sequence` on the new chain; compression at the cutoff | dropouts with partial passes, latency sweep | L |
| 7 Switch and retire | core becomes the default; legacy removed; docs, examples and notebooks rebuilt; API decisions applied | none | M |

Latency lands in phase 2 and flyby + manoeuvres in phase 5, so both are usable through `engine="core"` before the switch.

## 3. Acceptance gates (every phase)

1. All legacy tests pass unchanged.
2. **Parity:** for every scenario of the phase, the core covariance equals the legacy covariance to 1e-9 relative for closed-form segments and 1e-6 for numeric segments (the tolerances the numeric tests already use).
3. **Oracle:** the new pieces agree with the DOP853 variational solver (state 1e-6 km, STM 1e-8, as in the current tests).
4. **New composition tests** for what the phase unlocks (see below).
5. **Performance:** the benchmark scripts run, with one knowledge query and the evolution within 1.3 times the legacy timings (compile time reported separately).
6. Docs build strict, the settings reference and links checks pass, the CI matrix lists every test file.

## 4. New tests that define "done"

- **Latency (phase 2):** knowledge at t with delay L equals the knowledge recomputed directly from the data up to t − L; L = 0 equals the real-time result; L = infinity equals the after-the-fact result; a batch pass changes nothing before its arrival and everything after.
- **Impulse inside a hyperbola (phase 5):** the covariance of a flyby with a manoeuvre and random accelerations inside the planetocentric arc equals an independent integration of the same case (this is the check for the error you reported).
- **ECRV (phase 3):** with a very short τ the result equals independent impulses; with a very long τ it equals one shared parameter.
- **Proximity chain (phase 4):** a heliocentric Kepler arc followed by a proximity segment matches the oracle, including the sensitivity to the earlier arc's start state.
- **Composition matrix (from phase 2, grown each phase):** every trajectory feature × every measurement type runs and agrees with the oracle.

## 5. Working rules

- **Order within a phase:** write the parity and oracle tests first, then the code.
- **Memory and the test runs:** the full suite takes about 25 minutes; run it one file at a time and never together with the notebook builds (8 GB is exhausted, as happened today). The CI matrix already splits by file.
- **Docs per phase:** a short page in `docs/principles/` for each core module, `AGENTS.md` and `docs/architecture.md` updated as modules arrive, so the documentation is never behind the code.
- **No notebook rebuilds until phase 7,** except one per family as a smoke check.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Static shapes with chains of different length make `jit` recompile | segment kinds and counts are static; times and values are traced; padded fixed-size arrays for impulses; one compile per scenario structure, measured in phase 1 |
| Compile time grows with the chain | benchmark every phase; keep segment functions small and reuse them |
| Numeric parity: interpolation and boundary handling differ | compare the cache nodes and the interpolated states before comparing covariances |
| Parameter count grows (accel noise, thrust, GNSS) | per-source compression; banded structure noted as a later optimisation |
| The API question remains open | the settings layer is only an adapter in phases 1 to 6; decisions are applied in phase 7 |
| Two engines drift apart while porting | the legacy engine is frozen after phase 0 except for bug fixes, which are also made in the core |

## 7. What I would start with

Phase 0: tag the current state, generate the golden results from the tests and the ten notebooks, and write the parity harness. It needs no design decisions, it gives every later phase a reference, and it takes the guesswork out of "does the new engine agree".

## 8. Phase 8: the new interface

Decisions (taken with the owner after phase 7; the draft of what a script looks like is `api-worked-example.md`):

- **1A Explicit trajectory.** A `Trajectory` is arcs with impulses between them (`Arc`, `Impulse`), or a designed `Flyby` element with its manoeuvres; it carries the prior
  and the random accelerations of the spacecraft. The first arc carries the state.
- **2A One source family.** `Pass` (a station's passes, or `between=` the windows of a link) and `Event`, with one `Latency`.
- **3A Named results.** Labelled fields, units in the names, `.plot()` that follows the plot rules.
- **4A The handover is declared in the trajectory**, not rewritten by `geometry_scenario`.
- **Times.** A time is a `Duration` after the start (`days(59) + hours(6)`) or an absolute epoch; every length of time is a `Duration` (a bare number is refused). Other quantities keep the unit in the name.
- **Prior on the trajectory**, so that several spacecraft (`trajectories={name: Trajectory}`) each have their own. Sources refer to stations and bodies by name.

| Step | Builds | Gate | Size |
|---|---|---|---|
| **8a Constructors** (done) | `gogo/units.py`, `gogo/spec.py`: `Duration`, `Station`, `Prior`, `Cruise`, `Kepler`, `Proximity`, `Arc`, `Impulse`, `Flyby`, `AccelNoise`, `Trajectory`, `Pass`, `Event`, `Latency`, `Scenario`; checks with messages that list the valid names; **lowering** to the settings (`Scenario.lowered()`), `from_legacy`; edits by name (`drop`, `degrade`); `evolution`, `covariance`, `describe` | every golden case comes over with `from_legacy` and lowers back to the settings it came from; hand-written scenarios lower to the legacy cases; knowledge equal to 1e-12; guide page runs | M |
| **8b-1 Nominal geometry from the core** (done) | `gogo/core/nominal.py`: passes, windows, transits, elevations and orbit slots from the core's own trajectory for every kind of motion (the schedule code no longer builds a reference model or a rewritten `geometry_scenario`); the geometry of the engine built from the settings directly; `body_scenario` of a small body is that body as a Kepler body | golden record (core) at the same tolerances; the reference model as the independent check of the nominal motion, transits, elevations, orbit slots; no `geometry_scenario` in the core path | M |
| **8b-2 Compile from the trajectory** (done) | explicit chains (`Patch`, `Planetocentric`) compiled from the interface through the internal `Scenario.chain` (`core.compile.Patches`), with sources scheduled from the chain; heliocentric Kepler arcs and planetocentric hyperbolas, impulses in either; B-plane of the first encounter; refused by `engine="fast"`. Not done: other dynamics between arcs (cruise, Earth orbit, proximity) and the B-plane of several encounters (with 8c) | the explicit chain of the golden flyby equals the designed one (covariance, B-plane, evolution); DOP853 oracle for impulses and random accelerations in both frames and for a two-planet sequence; error messages | L |
| **8c Named results** (done) | `gogo/results.py` (`Gradients`, `NoiseScaling`, `WindowSweep`) and `.table()` / `.plot()` on `Evolution`, `DropoutStudy`, `ScheduleOptimum`, `BPlaneKnowledge`, `Amplification`, `Linearity` | numbers equal to the arrays they wrap; plot rule test (`tests/test_results.py`) | M |
| **8d-1 Studies as methods** (done) | `Scenario.dropouts`, `gradient`, `noise_scaling`, `window_sweep`, `optimise`, `bplane`, `bplane_evolution`, `amplification`, `linearity_check` (times and durations with units, named results); a generated reference of the interface (`tools/gen_interface_reference.py`); `gogo.fast` removed (the tests run on a thin adapter, `tests/core_api.py`) | each method equals the function it wraps (`tests/test_studies.py`); strict docs, links | M |
| **8d-2 Port** (done) | golden cases, notebooks and guide pages written with the interface's constructors instead of the settings; the old constructors stay as aliases for one release, then `gogo.settings` becomes internal | the suite, strict docs, links, settings reference | L |

Gates are those of section 3; 8a's parity is by equality of the lowered settings, because 8a adds no new maths. From 8b on the golden record is the gate.
