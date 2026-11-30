# gogo

Fast, differentiable covariance analysis for deep-space orbit determination knowledge.
How does knowledge evolve under a tracking schedule, and how sensitive is it to pass duration,
pass placement, observation accuracy and missing passes? See `ROADMAP.md` for the plan.

## Status

Phases 0, 1a, 1b, 1c, 2 and 3 are done, plus an Earth-orbiter model:
- `gogo/reference.py`: slow, explicit numpy reference solver (plus a 50-digit `covariance_mp` for validation),
- `gogo/core/`: the JAX engine (autodiff sensitivities, centred per-pass quadrature, square-root
  information, gradients) for a constant-velocity cruise or a heliocentric Kepler arc with the Earth on its
  own orbit (`Kepler(central="sun")`), and weights that vary inside a pass (weather, elevation), validated against
  the reference,
- `gogo/scenario.py` (scenario settings, passes, knowledge evolution) and `gogo/viz.py` (plots).

Observables are plugins (`gogo/core/observables.py`: range, Doppler, delta-DOR, angles, or your own via `register`),
and delta-DOR sessions / images are discrete events. Station visibility is modelled (elevation mask, rise/set windows,
`offset_hours` for pass placement, `pass_hours=None` for the whole visible arc, and `best_common_time` for placing
baseline events where both stations see the spacecraft). An Earth orbiter (`dynamics="geo"`, geocentric two-body orbit with passes scheduled by orbit phase) is in
`examples/earth_orbiter_demo.ipynb`, with position knowledge in radial / along-track / cross-track axes (`Evolution.sigma_rtn`). 
Phase 3 (`gogo/analysis.py`, `gogo/core/analysis.py`): every single and double lost pass, marginal values and a greedy
order, a Bernoulli dropout Monte Carlo (10^5 draws in about half a second), exact gradients of the knowledge with respect
to the start, end, duration, placement and weight of every pass, noise scaling, and duration x placement sweeps clipped
to visibility; see `examples/missing_passes_and_sweeps_demo.ipynb`. `gogo/metrics.py` adds RTN position and velocity, correlations, principal axes and Kepler-element covariance as output, and element covariance as a prior input (`Prior(elements_sigma=...)`, `Prior(covariance=...)`). Several spacecraft (`Scenario.trajectories`, `Pass(between=...)`) with ground tracking and inter-body range, range rate and bearing, and relative knowledge from the cross-covariance: `examples/formation_demo.ipynb`. Phase 4 (`gogo/optimize.py`): the tracking time of several stations is allocated and placed inside the visible arcs to minimise the knowledge at a target epoch under an hours budget, by autodiff gradients and SLSQP; `examples/schedule_optimization_demo.ipynb`, `examples/benchmark_phase4.py`. Phase 5 (done): estimated manoeuvre execution errors and random accelerations (`Impulse`, `AccelNoise`; `examples/manoeuvre_and_process_noise_demo.ipynb`), and biases shared by groups of passes (`shared_range_bias_sigma_km` etc.; `examples/nuisance_parameters_demo.ipynb`). Phase 6 (done): patched-conic flybys of Venus, Earth or Mars (`Flyby`; `gogo/flyby.py`): B-plane knowledge, amplification, a Monte Carlo linearity check with impact fraction, and onboard optical angles to the target planet (`target_angles`); `examples/flyby_demo.ipynb`. Noise presets (`Pass.preset("ground_earth_orbit" | "deep_space", ...)`, `AccelNoise.preset("earth_orbit" | "deep_space", ...)`) with any field overridable, used by all examples. `Kepler(central="earth", j2=True)` adds the Earth's J2 as a closed-form secular drift to the Earth orbiter. Numerical arcs (proximity operations) come from didi, the numerical DBE-P back-end, and are cached with their state, STM and dynamic-parameter sensitivities such as an estimated GM (`gogo.core.arc_cache`; docs `principles/numeric.md`). `gogo.proximity` (`SmallBody`, `Proximity`) puts a spacecraft around a small body on it: uncertain body orbit, GM and the SRP scale estimated, ground tracking plus lidar and optical links; `examples/asteroid_demo.ipynb`. With manoeuvres (execution errors estimated, impulses in didi's arcs) it also handles a sequence of hyperbolic arcs around a small body, designed by `proximity.arc_sequence`: `examples/apophis_flyby_demo.ipynb`. Several spacecraft can share the small body, each on its own arc (GM and the body shared, a Cr each): a main spacecraft and a cubesat in a terminator orbit, linked by an inter-satellite link, in `examples/apophis_cubesat_demo.ipynb`. CR3BP postponed.

The dynamics come from back-ends through the dynamics back-end protocol (DBE-P, package `dbep`): gogo's own analytic arcs and didi, the numerical propagator, which builds the cached arcs of proximity operations (gogo has no integrator of its own). One scenario environment, didi's DE440 with its Earth and Moon orientation, gives the planets, the Earth's orbit and the stations; the start epoch (UTC) is converted to TDB. Random accelerations may be given in RTN axes (`AccelNoise(axes="rtn")`), a manoeuvre's execution time may be uncertain (`Impulse(time_error=...)`), and both work in proximity operations. Lunar orbiters (`Kepler(central="moon")`) are tracked from the Earth with the Moon's occultation of the ground passes, and an onboard camera can see landmarks on the Moon (`Landmark`, `Event(observable="landmark")`) with the landmarks' positions and the Moon's orientation estimated (`MoonOrientation`). Plan and decisions: `design/dbep-migration.md`.

## Documentation

`AGENTS.md` is a one-page guide for coding agents (rules, where things live, old to new, checks). `mkdocs.yml` and `docs/`: core principles, user guide, the eight notebooks as pages, validation, performance and limits.
Start here when reviewing the code: `docs/architecture.md` (what each module does, how a call flows, the algorithms with equations and references, with links to the code) and
`docs/walkthrough.md` (one tracking pass traced step by step with real numbers, produced by `examples/pass_walkthrough.py`). `python tools/check_doc_links.py` checks that the code links in the docs still point at the right definitions (`--fix` repairs moved line numbers).

    pip install mkdocs mkdocs-material
    mkdocs serve        # or: mkdocs build  (writes site/)

The example pages are generated from the notebooks (`docs/examples/*.md`, figures in `docs/img/`).

## Example

`examples/knowledge_evolution_demo.ipynb` defines a scenario with explicit settings and walks through
geometry, knowledge evolution, longer/missing passes, pass-duration sensitivity and the value of
individual passes, and finishes with the Kepler-arc variant, weights varying inside a pass, and delta-DOR / angle events, then station visibility and pass placement. Outputs are embedded, so it can be read without running it. To run it:

    pip install numpy jax matplotlib jupyter
    jupyter lab examples/knowledge_evolution_demo.ipynb

## Tests

    pip install numpy jax pytest mpmath
    pytest

## Plot conventions

Knowledge-evolution plots are always sampled at the start and end of every pass (plus a regular grid),
drawn solid in full colour during passes and in the same colour, light, between passes.

## Benchmark

    python examples/benchmark_phase3.py

prints timings of the analyses (lost passes, Monte Carlo, gradients, sweeps); `examples/benchmark_phase4.py` times the schedule optimisation and the cost of one evolution with fewer quadrature nodes. The comparison of the engine with the reference is in the tests (`docs/validation.md`).
