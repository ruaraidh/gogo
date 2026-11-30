# gogo: guide for coding agents

gogo is a fast, differentiable JAX covariance analysis for orbit-determination knowledge (information form, Gauss–Legendre pass
quadrature). You describe a **scenario** with frozen dataclasses, then ask for the knowledge (covariance) at an epoch or its
evolution. Nothing is estimated from data: everything is a prior plus measurement noise.

## The interface

Lengths of time are `Duration`s (`days(1)`, `hours(6)`; a bare number is refused); a time is a `Duration` after the start or an epoch string. Impulses are
`Impulse(name, at=, dv_kms=, error_kms=, axes=)` between arcs; a flyby is the element `Flyby(...)`, or written out with `Patch(name, at=)` between a `Kepler(central="sun")` arc and a `Planetocentric(planet=)` arc (core engine only). `from_legacy(settings_scenario)` brings a study over.
Guide: `docs/guide/interface.md`; plan: `design/implementation-plan.md` section 8.

## The 60-second recipe

```python
from gogo import Scenario, Station, Trajectory, Arc, Cruise, Prior, Pass
from gogo.units import days, hours

scn = Scenario(
    trajectories={"probe": Trajectory(Arc("cruise", Cruise(cartesian=(...6 numbers km, km/s...), origin="earth", axes="equatorial")),
                                      prior=Prior(position_km=1e3, velocity_kms=1e-3))},
    stations=(Station("madrid", lat_deg=40.4, lon_deg=-4.25),),
    sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),),
    start="2030-01-01T00:00:00", duration=days(14))
print(scn.describe())                        # always read this first
ev = scn.evolution()                         # knowledge at the start and end of every pass + a grid; ev.table(), ev.plot()
scn.covariance(days(14)).sigmas()            # the covariance at one epoch
```

## Rules that avoid most errors

* **Nothing is implied.** The scenario needs `trajectories` (a dict, one `Trajectory` per spacecraft), `stations`, `sources`, `start` and one of
  `duration` / `end`. A trajectory needs arcs (the first with a state: exactly one of `cartesian`, `kepler`, `keprad`, always with `origin` and `axes`)
  and a `prior=Prior(...)`. A source names its `station` and, with several spacecraft, its `body`. The errors say what is missing; read them, they list the valid choices.
* **Names only.** Stations, bodies (keys of `trajectories`), sources, arcs and impulses are referred to by name (`Pass.station/.body/.between`, `Event.stations/.body`,
  `scn.source(name)`, `scn.drop(name, ...)`, `scn.covariance(at, body=, relative_to=)`). Never by index.
* **Frames.** `origin` is `earth`, `sun` or `moon`, `axes` is `equatorial` or `ecliptic` (J2000 mean). Conversions: `gogo.frames`; definitions:
  `docs/guide/frames.md` (generated). Radii (`keprad`) and elements are about the centre of the origin body.
* **Units.** Every time is a `Duration` with its unit (`days(14)`, `hours(4)`; a bare number is refused); distances in km, velocities in km/s, angles in degrees.
* **Edits return copies.** Use `dataclasses.replace`, or the methods `scn.drop(source, *numbers)`, `scn.degrade(source, factor)`, `scn.with_companion(name, dr_km, dv_kms)`.
* **Manoeuvres and random accelerations live in the trajectory**: `Impulse(name, at=days(10), dv_kms=, error_kms=, gain_error=, axes=, time_error=seconds(60))` between two arcs
  (`time_error`: the burn early or late, estimated), `Trajectory(..., noise=AccelNoise(sigma_kms2=, interval=, axes="inertial" | "rtn"))` (with `"rtn"`, one sigma or `(R, T, N)`).
  Both work in proximity operations too; the reference solver refuses time errors and RTN noise.
* **Several spacecraft:** several entries of `trajectories`, same dynamics; a `Pass(between=("a", "b"), ...)` for inter-body data. `scn.with_companion("b", dr_km=..., dv_kms=...)` makes a second spacecraft next to the first.
* **Proximity operations:** `SmallBody(name, kepler|cartesian|keprad=..., axes=..., prior..., gm_km3s2=, gm_rel_sigma=)` and arcs `Proximity(small_body=, srp=Srp(cr=, cr_sigma=, area_to_mass_m2kg=))`,
  state **relative to the body**. Several spacecraft: one `Trajectory` each with its own `Proximity` arcs and `Srp` (GM and the body shared, a Cr per spacecraft, no mutual gravity; links with `Pass(between=...)`). Design arcs with `gogo.proximity.arc_sequence(small_body,
  Proximity(small_body=, srp=), waypoints, durations_days, closest_km=...)`, then `Trajectory(*design.elements(small_body, srp, error_kms=...), prior=...)`.
* **Lunar orbiters:** `Kepler(central="moon", ..., origin="moon")`, tracked from the Earth (ground passes cut where the Moon hides the spacecraft); two-body about
  the Moon. **Landmarks:** `Scenario(landmarks=(Landmark(name, lat_deg=, lon_deg=, sigma_km=),), moon_orientation=MoonOrientation(w0_sigma_deg, ra0_sigma_deg, dec0_sigma_deg))` and
  `Event(observable="landmark", landmark=name, stations=(), sigma=, times= | first=, every=, visibility_mask_deg=)`: the direction to the landmark, its position and the Moon's orientation estimated.
* Defaults for noise are **placeholders**: start from `Pass.preset(...)` / `AccelNoise.preset(...)` and override.
* The settings tables of `gogo.settings` are **internal** (the interface lowers to them with `scn.lowered()`); `from_legacy(settings_scenario)` brings an old study over.

## Where things live

| You want | Look in |
|---|---|
| Every interface field, type, default | `docs/guide/interface-reference.md` (generated; `python3 tools/gen_interface_reference.py`) |
| The internal settings tables | `docs/guide/settings.md` (generated from `gogo/settings_docs.py`; `python3 tools/gen_settings_reference.py`) |
| Which table owns what | `docs/guide/where.md` |
| Scenario tables and validation | `gogo/settings.py` |
| Epochs, states, building the reference model | `gogo/epoch.py`, `gogo/model.py` |
| Engine (information form, passes) | `gogo/core/information.py`, `gogo/core/trajectory.py`, `gogo/core/compile.py` |
| Proximity model and design | `gogo/proximity.py` |
| The scenario environment (DE440, the Earth's and the Moon's orientation), time scales | `gogo/backends/environment.py`, `gogo/ephemeris.py`, `gogo/epoch.py` |
| Landmarks, lunar orbiters | `gogo/core/geometry.py` (`landmark_position`), `gogo/scenario.py` (`landmark_elevation_deg`), `tests/test_lunar.py`, `tests/test_landmarks.py` |
| Public analysis API | `gogo/spec.py` (`Scenario` and its study methods), `gogo/results.py`, `gogo/scenario.py`, `gogo/analysis.py`, `gogo/optimize.py`, `gogo/viz.py` |
| Interface reference (generated) | `docs/guide/interface-reference.md` (`python3 tools/gen_interface_reference.py`; a test fails when it is stale) |
| Test factories with the former defaults | `tests/states.py` (`sky`, `earth_orbit`, `companion`, `a_station`, `a_tracking`, ...) |

## Old to new

See `docs/guide/migration.md`: the earlier settings constructors and where each field went in the interface.

## Checks before you finish

```bash
export PYTHONPATH=.:tests
python3 -m pytest -q tests/test_state.py tests/test_scenario.py      # quick; the full suite is bash /tmp/run_all.sh-style: one pytest per file
python3 tools/gen_settings_reference.py --check                      # settings reference up to date
python3 tools/check_doc_links.py --fix                               # code links in the docs
mkdocs build --strict                                                # docs build
```

Run one pytest process per test file and do not edit code while the suite runs. A change to a settings field needs its description
in `gogo/settings_docs.py` (a test fails otherwise) and a regenerated `docs/guide/settings.md`. Code blocks in `docs/guide/*.md` are executed
by `tests/test_guide_code.py`: keep them runnable.

**Golden results.** `tests/golden/cases.py` is a registry of small scenarios, one per family (cruise, Kepler, Earth orbiter, J2, manoeuvres, accel noise, formation, flyby, proximity); `tests/test_golden.py` compares the engine with the numbers recorded in `tests/golden/data` (recorded by the previous engine, `gogo.fast`, removed in phase 8; the independent oracles that remain are `gogo.reference` and DOP853 integrations). The numbers are a record, not a validation (the engine that made them was never checked against anything independent), so the rule depends on the change: **a refactor that must not change the physics** is held to them, and a moved number is a bug; **an intended change of the physics** (a new force model, another ephemeris, a time scale) re-records the affected cases in one commit (`PYTHONPATH=.:tests python3 tools/make_golden.py [case]`) with a one-line reason per family, and its correctness is shown by independent checks (finite differences of the pipeline, `tests/test_frames_invariance.py`, the reference solver, oracle integrations with the same forces), not by the old numbers; how far each family moved is written once in the step note. `engine="reference"` selects the slow reference solver in `evolution`, `knowledge` and `knowledge_rtn`; data latency (`latency_s`, `arrival`) is evaluated by the core only, and so is a flyby with manoeuvres or random accelerations (B-plane metrics of the core: `gogo.core.bplane`). The tests that need the vocabulary of the removed engine (model, passes, `knowledge_at`) use the adapter `tests/core_api.py`.
