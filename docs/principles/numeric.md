# Cached arcs from a numerical back-end

Closed-form dynamics (Kepler, secular J2) give the state transition matrix by autodiff of the propagator at every quadrature node. A force model
without a closed form (a small body's gravity with solar radiation pressure and the Sun's tide) comes from a **numerical DBE-P back-end**,
didi's integrated-body back-end, and is **cached**; the engine reads the cache. gogo has no integrator of its own: it composes what the back-end
returns (DBE-P section 12) and never differentiates through the back-end's integrator. Its own fixed-step integrator was removed in step G3 of
the migration (`design/dbep-migration.md`).

## How the cache is built

`gogo/backends/didi_proximity.py` builds a `core.arc_cache.Trajectory` from didi's `BodyAdapter` (registered as the core's proximity builder):

* one `step` per block of at most 256 grid intervals, the blocks and the arcs between impulses chained by the step Jacobians
  (G_{j+1} = J_z G_j + J_p + J_u[dv_j]); an impulse is the `dv` control at the start of its arc;
* the state and its sensitivities at every grid node from `dense(..., partials=True)`, chained with the start of the step the same way;
* the first and second time derivatives at the nodes from one-sided five-point differences of dense values (every point of a stencil on the same
  dense path); didi integrates with a step of at most 6 h.

The state at any time is then a **quintic Hermite** interpolant of the nodes (`core.arc_cache.interpolate`). The sensitivity columns are

$$\Psi = \partial x(t) / \partial\,[x_0\ (6),\ GM,\ C_r,\ \Delta v_1,\dots,\Delta v_M\ (3\text{ each}),\ x_{body,0}\ (6)]$$

so the execution error of every impulse is an estimated parameter with its exact derivative, and the dependence of the relative motion on the
small body's own state (the Sun's tide, the Sun's direction for the pressure) is in the last six columns.

The cache is **independent of the schedule**: every pass layout, observable, weight or what-if reuses it, and it is remembered per scenario.
The engine evaluates $x(t) = x_{nom}(t) + \Psi(t)\,(p - p_{nom})$ at the nodes: linear in the parameters with the exact derivative $\Psi$, which
is what covariance analysis needs.

```python
from gogo.core import arc_cache as A
from gogo.backends.didi_proximity import build_cache
cache = build_cache(xr, xa, gm, cr, area_to_mass, man_t, man_dv, t_end, h, t_epoch)    # relative state xr, small body xa (relative to the Sun)
x, Psi = A.interpolate(cache, t)                                                      # state (6,) and sensitivities at any time
```

The impulse times and the end must lie on the grid: `A.grid_step(intervals, h_target)` gives the largest step not above the target that divides
every arc, and `A.nominal_step(r, v, mu)` the step of 0.02 rad of orbital motion at closest approach.

## Acceptance

* `tests/test_proximity.py`: the cache against didi's dense output at the nodes (5e-12 km, sensitivities 1e-12) and against an independent
  scipy DOP853 integration of the same forces (1e-9 km); the handover's cache to 7e-7 km.
* `tests/test_proximity_arcs.py`: a sequence of arcs with impulses, the state and the columns of the impulse sizes against central differences
  of the independent integration (`tests/didi_oracle.py`); the design of an arc sequence hits its waypoints in that integration.
* `tests/test_arc_cache.py`: the Hermite reader (quintics exact, the arc that contains an epoch, padding never read) and the grid step.

## Cost

A cache of 28 nodes builds in 0.1 s; a grid of 95 000 nodes in 78 s (`tests/test_smallbody.py`): didi computes every Jacobian block of each
step and dense output recomputes the nodes. See `docs/performance.md`.
