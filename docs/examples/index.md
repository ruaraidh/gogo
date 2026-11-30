# Examples

Eleven notebooks, converted with their outputs and figures. They are in `examples/*.ipynb` and can be run
(`numpy jax matplotlib` plus a notebook front-end); here they can be read without running anything.

| # | Page | What it shows |
|---|---|---|
| 1 | [Knowledge evolution](knowledge_evolution_demo.md) | cruise scenario end to end: geometry, evolution, longer and missing passes, Kepler arc, weight profiles, delta-DOR and angle events, visibility and placement |
| 2 | [Missing passes and sweeps](missing_passes_and_sweeps_demo.md) | every single and double dropout, greedy order, Monte Carlo, schedule gradients, noise scaling, duration x placement sweeps |
| 3 | [Earth orbiter](earth_orbiter_demo.md) | perigee 6 / apogee 17 Earth radii, 15° inclination, two 5-minute passes per orbit, RTN knowledge, elements, principal axes; noise presets and a table of overrides, secular J2 against the full J2 |
| 4 | [Two spacecraft](formation_demo.md) | two bodies, inter-satellite link, absolute vs relative knowledge |
| 5 | [Schedule optimisation](schedule_optimization_demo.md) | allocation of tracking hours: −26% at the same budget |
| 6 | [Manoeuvres and process noise](manoeuvre_and_process_noise_demo.md) | estimated burn, random accelerations |
| 7 | [Shared biases](nuisance_parameters_demo.md) | shared vs per-pass range bias, how well the bias itself is known (about 450 m floor), the pass-length law with its definition and absolute units |
| 8 | [Flyby](flyby_demo.md) | generic Venus flyby: B-plane knowledge, amplification, optical navigation, linearity, Venus / Mars / Earth |
| 9 | [Asteroid](asteroid_demo.md) | spacecraft around a small body: uncertain body orbit, GM and SRP scale estimated, lidar and optical navigation |
| 10 | [Apophis flyby sequence](apophis_flyby_demo.md) | seven hyperbolic arcs (4 d and 3 d) in a rectangle on the Sun side, diagonals 2 km from the surface, manoeuvres with estimated execution errors; knowledge at the closest approaches |
| 11 | [Apophis with a cubesat](apophis_cubesat_demo.md) | two spacecraft at the body: the main spacecraft on the hyperbolic arcs of example 10, a cubesat released next to it and inserted into a 1.5 km terminator orbit, tracked through an inter-satellite link; knowledge of both, the insertion, GM and the Cr of each |

Benchmarks (`examples/benchmark_phase3.py`, `benchmark_phase4.py`) print timings; see [Performance](../performance.md).

!!! note
    The notebook pages are generated from the `.ipynb` files (`docs/` holds the markdown and the extracted
    figures). If you change a notebook, regenerate the page.
