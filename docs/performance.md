# Performance

CPU, float64, one core. Timings are indicative.

| Case | Time |
|---|---|
| One `knowledge_at`, 28 passes, cruise / Kepler | 0.24 ms / 2.2 ms |
| 196-epoch evolution, cruise / Kepler | 3.7 ms / 13 ms |
| Gradient w.r.t. all pass parameters, cruise / Kepler | 4 ms / 32 ms |
| Compilation, cruise / Kepler | 1 s / 4 s |
| With weight profile (9 knots) | about 5x per evolution |
| Dropout Monte Carlo, 10^5 draws | about 0.5 s |
| 3 stations, 60 days, 362 passes, one evolution, 12 nodes | 25.7 ms |
| the same with 4 / 3 / 2 nodes per segment | 9.2 / 7.2 / 4.9 ms (2 nodes: 4e-5 accuracy) |
| With 51 / 96 parameters (manoeuvres, accelerations) | 22 / 36 ms |

The speed comes from: compressing completed passes once, re-using the state transition matrix between observables, a fixed number of
Newton iterations (no data-dependent loops), forward-mode autodiff, and `vmap`/`jit` throughout.

## The first call of a session

The first knowledge evolution of a scenario in a new Python process is slow (about 13 s on a 20-day, one-station case on 2 cores) and the same call
again takes 0.2 s: the time is JAX compiling the computation for the array sizes of that scenario. A scenario with another number of passes,
events or parameters compiles again, and so does a new process.

`gogo.enable_cache()` writes the compiled code to disk, so a restarted notebook, a web server or another process loads it instead: the same
first call took 6 s instead of 27 s, and one test file (16 cases) 57 s instead of 201 s. The cache is keyed on the compiled code and the array
sizes, so changing the engine recompiles what changed and an upgrade of JAX recompiles everything. The test suite switches it on in `tests/conftest.py`
(folder `.jax_cache`; `GOGO_NO_CACHE=1` runs cold).

The whole suite as measured before steps G3–G5 (41 files, 454 cases; now 49 files, 530 cases; one process per file, two in parallel on 2 cores): about 80 CPU-minutes before the cache (about 40 min of wall
time), 47 CPU-minutes in the first run with the cache on (the files already share compilations through it) and 16 CPU-minutes, about 11 min of wall
time, in the second. `test_flyby.py` and `test_core_flyby.py` each use about 4 GB of memory: do not run them at the same time on an 8 GB machine
(the second is killed without a summary line).

Reproduce with `examples/benchmark_phase3.py` and `benchmark_phase4.py`.

## Proximity operations on didi (step G2)

The cached relative arc of proximity operations comes from didi's `BodyAdapter` (`gogo/backends/didi_proximity.py`). Its build cost grows with
the number of grid nodes: 0.1 s for the 28 nodes of the golden `proximity_manoeuvres` case, 78 s for a grid of 95 000 nodes
(`tests/test_smallbody.py`): didi computes every Jacobian block of each step and its dense output recomputes the nodes of a step, about three
integrations' worth. The cache is remembered per scenario (the tracking does not change it). Reading it is as fast as before (the same Hermite
interpolation).

## DE440 and didi's Earth rotation (step G3)

The geometry evaluates didi's environment: the Earth from DE440's Chebyshev segments, the stations through `BODY:EARTH` (the Earth rotation
angle and the IAU 1976 precession). A station transform costs 0.6 us per epoch (vmapped, with the angular velocity), about four times gogo's
former single rotation about z; DE440's Earth is cheaper than the former Kepler solve. Pass windows are remembered per scenario
(`schedule.numbered_windows`): they depend on the settings only, and recomputing them (the stations on dense time grids) was most of a warm
evolution. Warm evolution of the golden cases, median of 9, before (main at G2) and after:

| Case | Before | After |
|---|---|---|
| cruise | 4.3 ms | 7.0 ms |
| Earth orbiter | 52.5 ms | 5.6 ms |
| Kepler | 74.3 ms | 16.6 ms |
| flyby | 183.4 ms | 26.8 ms |

Compilation of an evolution grows by 1 to 2.5 s (didi's environment and its tables: cruise 2.5 -> 5.0 s, Earth orbiter 5.5 -> 7.1 s).
