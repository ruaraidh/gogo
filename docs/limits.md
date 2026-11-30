# Limits and roadmap

## What is not modelled

- **Light time:** not modelled (planned: roadmap row L). **Occultation:** only for lunar orbiters, whose ground passes are cut where the Moon hides the spacecraft (each visible arc then has its own per-pass bias); elsewhere windows are specified or come from the elevation mask.
- **Perturbations on the Earth orbiter:** two-body plus an optional secular J2 (`Kepler(j2=True)`: valid for high orbits, not LEO); no Moon, Sun, SRP or drag; spherical rotating Earth, pole along z.
- **Several spacecraft at a small body:** no mutual gravity and no back-reaction on the body; a handover (`arrival_bodies`) is for one spacecraft.
- **Mixed dynamics kinds** in one scenario; **prior correlation between bodies**.
- **Reference solver and `gogo.analysis`** are single-body: they report body 0.
- **Manoeuvre pass windows** follow the trajectory without manoeuvres.
- **Optimiser:** local optimum; no weight profiles or elevation weighting.
- **Delta-DOR:** geometric delay only (no quasar, clock or media terms). **Angles:** topocentric; `target_angles` is onboard but has no camera pointing or bias model.
- **Flybys:** patched conic only (the Sun is ignored inside the sphere of influence and the planet outside); one spacecraft; manoeuvres and random accelerations in a flyby are evaluated by the core engine only (not the reference solver); patch epochs are fixed; RTN stays Sun-centred; Venus, Earth, Mars only (positions from DE440). See [Flybys](guide/flybys.md).
- **Lunar orbiters:** two-body about the Moon only (no pull of the Earth or the Sun, no lunar gravity field: those need didi's numerical model with a cache, as for proximity operations); the reference solver refuses them.
- **Landmarks (Moon):** the direction in inertial axes with the camera pointing known; no illumination, camera attitude or calibration model; observations at the times asked for above an elevation mask. Small-body landmarks and spin are not modelled.
- **Manoeuvre time errors and RTN noise:** evaluated by the core engine; the reference solver refuses them.
- **Coloured noise** (Phase 7).
- **Linear analysis:** formal covariance of the linearised problem about the nominal; the nominal must be close to the truth.

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 0–1 | reference solver, engine, Kepler arc, weight profiles | done |
| 2 | observable registry, delta-DOR, angles, events | done |
| 3 | dropouts, gradients, sweeps, Monte Carlo | done |
| Earth orbiter, RTN, metrics, elements | | done |
| B | several bodies, inter-body observables | done |
| 4 | schedule optimisation | done |
| 5 | manoeuvres, process noise, shared biases | done |
| 6 | flybys: patched conic, B-plane, linearity check, optical angles | done |
| 6b | secular J2 for the Earth orbiter | done |
| N1 | numerical propagation backend: RK8 grid cache, STM and GM/dynamic-parameter sensitivities, quintic Hermite, nonlinear and Monte Carlo propagation | done; replaced by didi (G2, G3) |
| N2 | CR3BP (Lagrange points; inertial or rotating input states) | postponed (user, 2026-11-10) |
| N3 | small body: central gravity + SRP, uncertain body orbit, GM and Cr estimated, lidar range and optical angles | done |
| N4 | sequences of arcs joined by manoeuvres (execution errors estimated), flyby-sequence design, Apophis example | done (on didi since G3) |
| G0–G3 | DBE-P migration: dynamics from back-ends (gogo's analytic ones, didi), the core in ICRF, one environment (DE440 and didi's Earth rotation), TDB, no integrator in gogo (`design/dbep-migration.md`) | done |
| G4 | random accelerations in RTN axes, manoeuvre time errors (DBE-P rule 7), noise and time errors in proximity operations | done |
| G5 | lunar orbiters, Moon occultation of ground passes, landmarks on the Moon with its orientation estimated | done |
| 7 | coloured noise | open |
| L | simple geometric light time in the observation models: a ground pass at receive time t observes the spacecraft at t − ρ/c (one-way down; round trip for two-way), so pass times on the Earth map to the right events at the spacecraft (manoeuvres, arc boundaries, landmarks) | open (noted 2026-11-29) |
| C | proximity dynamics: landmarks and orientation on the Moon done (G5); a small body's spin and landmarks | open |

`ROADMAP.md` in the repository root holds the full plan, design findings, and results per phase.

## Open questions

These are deliberately undecided, to be settled with the project owner.

1. **Proximity dynamics (step C).** Decided (2026-11): dynamics come from DBE-P back-ends (didi for numerical arcs, cached and composed by gogo:
   `design/dbep-migration.md`). Still open: a small body's spin and landmarks, and which further use case comes first.
2. **Using a full-fidelity trajectory (e.g. OEM).** Option 1: use it as the nominal and obtain $\Phi$ from a chain of Kepler segments (or
   a table). Option 2: tune gogo's own model to fit it loosely. Open points: Earth ephemeris, frame and time scale.
3. **`TrackingSettings` redesign.** The settings class has grown many fields (schedule, noise, bias, weights); splitting it is cleaner but breaks the API.
4. **Noise defaults.** Delta-DOR and angle sigmas, prior sigmas and cadence defaults are placeholders.
