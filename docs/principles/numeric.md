# Numerical propagation backend

Closed-form dynamics (Kepler, secular J2) give the state transition matrix by autodiff of the propagator at every
quadrature node. A force model without a closed form (full J2, solar radiation pressure, a small body's gravity, the
restricted three-body problem) is **integrated once and cached**; the engine then reads the cache.

## How it works

* A fixed-step 12-stage Runge-Kutta of order 8 (Dormand-Prince coefficients) in a `jax.lax.scan` integrates the augmented
  state: the state $x$ (6) and the sensitivities $\Psi = \partial x(t)/\partial[x_0,\theta]$ (6 × (6 + k)) to the epoch state
  and to the $k$ estimated dynamic parameters $\theta$ (GM, SRP scale, ...):

    $$\dot\Psi = \frac{\partial F}{\partial x}\,\Psi + \Big[\,0 \;\Big|\; \frac{\partial F}{\partial \theta}\Big]$$

  Both Jacobians come from forward-mode autodiff of the acceleration, so a new force model is just a function
  `acc(t, r, v, theta)`.
* The value, first and second time derivative of the augmented state are stored at every node and the state at any time
  is a **quintic Hermite** interpolant, error about $(\omega h)^6/10^4$ ($\omega$ the orbital rate at closest approach).
  The default step is $\omega h = 0.02$ rad, so interpolation and integration errors are at round-off level.
* The cache is **independent of the schedule**: every pass layout, observable, weight or what-if reuses it. A 14-day
  6 × 17 R⊕ Earth orbit is about 6 000 nodes and builds in about 2 s (0.1 s once compiled).
* The engine evaluates $x(t) = x_{nom}(t) + \Psi(t)\,(p - p_{nom})$ at the nodes: linear in the parameters with the exact
  derivative $\Psi$, which is what covariance analysis needs. Everything else (information, knowledge, RTN, gradients
  with respect to the schedule) works unchanged.

## Parameters and priors

$p = [x_0\ (6),\ \theta\ (k),\ \text{shared-bias slots}\ldots]$. The dynamic scalars sit right after the epoch state with their
own absolute prior sigma (0 holds a parameter fixed). A 50 % GM prior is `theta_sigma=[0.5 * GM]`.

```python
from gogo.core import numeric as N
traj = N.propagate_grid(N.CENTRAL, x0, theta=[GM], t_end=t_end, h=N.nominal_step(x0[:3], x0[3:], GM))   # the cached arc
x, Psi = N.interpolate(traj, t)                            # state (6,) and sensitivities (6, 6 + k) at any time
```

In a scenario the cache is built by `gogo.core.compile` for the relative arc of a proximity design (see *Proximity operations*); the
trajectory chain reads it like any other segment, and the prior of $\theta$ comes from the scenario (`gm_rel_sigma`, `cr_sigma`).

Force models: `N.CENTRAL` (point mass, θ = [GM]) and `N.central_j2(J2, Req)`; a custom `N.Force(acc, names)` is any
differentiable JAX function `acc(t, r, v, theta) -> (3,)`.

## Exact propagation, linearity and Monte Carlo

`N.states_at` integrates the full nonlinear problem for other parameters and `N.monte_carlo_states` does it for many samples
in vmapped chunks; the difference from the linear prediction of the cache is the linearity check.

## Acceptance (tests/test_numeric.py)

* A pure central force reproduces the closed-form Kepler state (1e-7 km), the 6×6 STM (relative 1e-9) and the GM column
  ($\partial x/\partial \mu$ by autodiff of the Kepler propagator, relative 1e-8), including between grid nodes.
* The full-J2 force reproduces the reference DOP853 solution with variational equations (state 1e-6 km, STM 1e-8).

## What estimating GM costs

Earth orbiter 6 × 17 R⊕, i = 15°, 14 days, preset tracking. Position knowledge radial / along / cross [m]:

| GM | R | T | N |
|---|---|---|---|
| fixed (closed form, identical numerically) | 15.8 | 42 | 294 |
| estimated, prior 50 % | 22.5 | 81 | 359 |

GM is learned to 4e-7 relative. The along-track degradation is the physical one: GM error is a mean-motion error.

## Sequences of arcs joined by manoeuvres

`propagate_arcs(force, x0, theta, man_t, man_dv, t_end, h)` integrates a **sequence of arcs**: impulsive velocity changes `man_dv[j]` (M, 3) at the known times
`man_t[j]`. The cache then has a leading arc axis (`Trajectory.Y` is `(J, K + 1, 6 + 6 m)`, `t0` the arc start times; shorter arcs are padded with unused nodes) and the state at a time
is read from the arc that contains it, by the same quintic Hermite interpolation (at the instant of a manoeuvre, the state after it). The sensitivities are to
$[x_0,\ \theta,\ \Delta v_1,\dots,\Delta v_M]$: a manoeuvre adds the three columns of its own velocity change at its time,

$$
\Psi^+ = \Psi^- + \begin{bmatrix}0\\ I_3\end{bmatrix}\ \text{in the columns of}\ \Delta v_j ,
\qquad x^+ = x^- + [0,\ \Delta v_j] ,
$$

and the variational equations carry all the columns on, so the **execution error of every manoeuvre is an estimated parameter with the exact derivative**, at no extra
cost in the integration scheme. The manoeuvre times must lie on the grid: `grid_step(intervals, h_target)` gives the largest step not above the target that divides every arc.
The arcs are integrated in a `lax.scan` over arcs (one compilation whatever the number of manoeuvres).
Acceptance (`tests/test_proximity_arcs.py`): the state at times before, at and after the manoeuvres, and the columns of the manoeuvre sizes, against central differences of an
independent DOP853 integration with the same velocity changes.

## Limits (first version)

Single body; manoeuvres only through `propagate_arcs` (in the proximity model); no flyby or secular J2 in the same model; the Monte Carlo helpers are for a single arc; low orbits need small steps (LEO, 14 d: hundreds of thousands
of nodes). Next: the restricted three-body problem and a small-body force model with SRP, built on this backend.
