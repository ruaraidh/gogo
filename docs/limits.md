# Limits and roadmap

## What is not modelled

- **Light time and occultation:** inter-body and ground link windows are specified or come from the elevation mask.
- **Perturbations on the Earth orbiter:** two-body plus an optional secular J2 (`Kepler(j2=True)`: valid for high orbits, not LEO); no Moon, Sun, SRP or drag; spherical rotating Earth, pole along z.
- **Mixed dynamics kinds** in one scenario; **prior correlation between bodies**.
- **Reference solver and `gogo.analysis`** are single-body: they report body 0.
- **Manoeuvre pass windows** follow the trajectory without manoeuvres.
- **Optimiser:** local optimum; no weight profiles or elevation weighting.
- **Delta-DOR:** geometric delay only (no quasar, clock or media terms). **Angles:** topocentric; `target_angles` is onboard but has no camera pointing or bias model.
- **Flybys:** patched conic only (the Sun is ignored inside the sphere of influence and the planet outside); one spacecraft; no manoeuvres or random accelerations with a flyby; RTN stays Sun-centred; Venus, Earth, Mars only. See [Flybys](guide/flybys.md).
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
| N1 | numerical propagation backend: RK8 grid cache, STM and GM/dynamic-parameter sensitivities, quintic Hermite, nonlinear and Monte Carlo propagation | done |
| N2 | CR3BP (Lagrange points; inertial or rotating input states) | postponed (user, 2026-11-10) |
| N3 | small body: central gravity + SRP, uncertain body orbit, GM and Cr estimated, lidar range and optical angles | done |
| N4 | sequences of arcs joined by manoeuvres on the numerical backend (execution errors estimated), flyby-sequence design, Apophis example | done |
| 7 | coloured noise | open |
| C | proximity dynamics (landmarks, spin, orientation) | under discussion |

`ROADMAP.md` in the repository root holds the full plan, design findings, and results per phase.

## Open questions

These are deliberately undecided, to be settled with the project owner.

1. **Proximity dynamics (step C).** Proposed architecture: a *tabulated* nominal trajectory $x(t)$ and state transition matrix $\Phi(t)$ from a
   propagator such as GODOT, interpolated at the quadrature nodes, so that any dynamics (Hill/Clohessy–Wiltshire, full force models)
   enters without changing the engine. Questions: which first use case (RAMSES, PLASMA or Earth-orbit formation); table interface now or later;
   which proximity observables; the accuracy expected.
2. **Using a full-fidelity trajectory (e.g. OEM).** Option 1: use it as the nominal and obtain $\Phi$ from a chain of Kepler segments (or
   a table). Option 2: tune gogo's own model to fit it loosely. Open points: Earth ephemeris, frame and time scale.
3. **`TrackingSettings` redesign.** The settings class has grown many fields (schedule, noise, bias, weights); splitting it is cleaner but breaks the API.
4. **Noise defaults.** Delta-DOR and angle sigmas, prior sigmas and cadence defaults are placeholders.
