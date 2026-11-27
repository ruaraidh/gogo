"""Numerical propagation backend: a force model integrated once, state and sensitivities cached, engine reads the cache.

Why a cache. The engine needs the state x(t) and the sensitivity Psi(t) = dx(t)/d[x0, theta] at every quadrature node of every
pass. Closed-form dynamics (Kepler) get Psi from autodiff of the propagator at each node. A force model without a closed
form is integrated instead, ONCE, on a uniform grid from the epoch to the end of the arc:

* fixed-step 12-stage Runge-Kutta of order 8 (Dormand-Prince coefficients), in a `jax.lax.scan`,
* state x (6), and the sensitivities Psi (6 x (6 + k)) to the epoch state and to the k estimated dynamic parameters theta
  (GM, SRP scale, ...) integrated together with the variational equations  Psi' = A Psi + [0 | dF/dtheta],  A = dF/dx
  (both Jacobians by forward-mode autodiff of the force model, so a new force model needs only its acceleration),
* the value, first and second time derivative of the augmented state at every grid node (all exact, from the right-hand side),
  so that the state at any time is a **quintic Hermite** interpolant (error ~ (w h)^6 / 1e4, w = orbital rate).

The cache does not depend on the schedule: any pass layout, any observable, any number of what-ifs reuse it. The engine
(`Model.numeric`) then evaluates  x(t) = x_nom(t) + Psi(t) (p - p_nom)  at the nodes: LINEAR in the parameters, with the
exact derivative Psi, which is precisely what covariance analysis needs. Exact (nonlinear) propagation for other
parameters, for linearity checks and for Monte Carlo is `states_at` / `monte_carlo_states` / `nonlinearity`.

Parameters. p = [x0 (6), theta (k), ...rest]: the estimated dynamic scalars sit right after the epoch state, with their
own prior sigma (absolute) in the scale; the rest of the parameter vector (shared-bias slots) follows.
"""
from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from ._dop853 import A as _A, B as _B, C as _C

jax.config.update("jax_enable_x64", True)

N_STAGES = 12


class Force(NamedTuple):
    """Acceleration model acc(t, r, v, theta) -> (3,) [km/s^2] in the integration frame, with the names of the theta entries.
    Any differentiable JAX function works; the Jacobians come from autodiff."""
    acc: Callable
    names: tuple = ("GM",)


def _central(t, r, v, th):
    return -th[0] * r / jnp.sum(r * r) ** 1.5


CENTRAL = Force(_central, ("GM",))
"""Point-mass gravity, theta = [GM] [km^3/s^2]."""


def central_j2(j2: float, req: float) -> Force:
    """Point mass plus J2 about the z axis of the integration frame (Earth equatorial inertial), theta = [GM]. `j2` is not
    estimated (a fixed constant of the model)."""
    def acc(t, r, v, th):
        r2 = jnp.sum(r * r)
        rn = jnp.sqrt(r2)
        z2 = (r[2] / rn) ** 2
        k = -1.5 * j2 * th[0] * req ** 2 / rn ** 5
        return -th[0] * r / rn ** 3 + k * r * (1.0 - 5.0 * z2) + k * jnp.array([0.0, 0.0, 2.0 * r[2]])
    return Force(acc, ("GM",))


def _rhs(force: Force, t, x, th):
    return jnp.concatenate([x[3:6], force.acc(t, x[:3], x[3:6], th)])


def _aug_rhs(force: Force, t, y, th, m):
    """Right-hand side of the augmented state y = [x (6), Psi (6 m)] (m = 6 + k columns: epoch state, then theta)."""
    x, Psi = y[:6], y[6:].reshape(6, m)
    f = _rhs(force, t, x, th)
    A = jax.jacfwd(lambda xx: _rhs(force, t, xx, th))(x)                 # (6, 6)
    B = jax.jacfwd(lambda tt: _rhs(force, t, x, tt))(th)                 # (6, k)
    dPsi = A @ Psi + jnp.concatenate([jnp.zeros((6, 6)), B, jnp.zeros((6, m - 6 - B.shape[1]))], axis=1)
    return jnp.concatenate([f, dPsi.ravel()])


def _rk8_step(rhs, t, y, h):
    ks = []
    for s in range(N_STAGES):
        ys = y if s == 0 else y + h * sum(_A[s, j] * ks[j] for j in range(s) if _A[s, j] != 0.0)
        ks.append(rhs(t + _C[s] * h, ys))
    return y + h * sum(_B[s] * ks[s] for s in range(N_STAGES) if _B[s] != 0.0)


def _scan_grid(rhs, y0, h, n_steps, t0=0.0):
    def step(y, k):
        yn = _rk8_step(rhs, t0 + k * h, y, h)
        return yn, yn
    _, ys = jax.lax.scan(step, y0, jnp.arange(n_steps, dtype=float))
    return jnp.concatenate([y0[None], ys], axis=0)


class Trajectory(NamedTuple):
    """Cached arc: augmented state and its first and second time derivative at the nodes t_k = k h, k = 0..K.

    A sequence of arcs joined by impulsive manoeuvres (`propagate_arcs`) has a leading arc axis: Y is (J, K + 1, 6 + 6 m), `t0` (J,)
    holds the start time of every arc (arcs shorter than the longest are padded with unused nodes)."""
    h: jnp.ndarray       # () step [s]
    Y: jnp.ndarray       # (K + 1, 6 + 6 m)
    dY: jnp.ndarray
    d2Y: jnp.ndarray
    t0: jnp.ndarray = None   # (J,) arc start times [s]; None for a single arc


def _derivatives(rhs, ts, Y):
    def one(t, y):
        f = rhs(t, y)
        return f, jax.jvp(rhs, (t, y), (1.0, f))[1]
    return jax.vmap(one)(ts, Y)


def propagate_grid(force: Force, x0, theta, t_end: float, h: float) -> Trajectory:
    """Integrate x and Psi from the epoch (t = 0) to at least `t_end` with step `h` and cache the result."""
    x0, theta = jnp.asarray(x0, float), jnp.atleast_1d(jnp.asarray(theta, float))
    n_steps = int(np.ceil(t_end / h)) + 1
    m = 6 + theta.shape[0]
    return _propagate_grid(force, x0, theta, jnp.asarray(h, float), n_steps, m)


@partial(jax.jit, static_argnames=("force", "n_steps", "m"))
def _propagate_grid(force, x0, theta, h, n_steps, m):
    rhs = lambda t, y: _aug_rhs(force, t, y, theta, m)
    y0 = jnp.concatenate([x0, jnp.eye(6, m).ravel()])
    Y = _scan_grid(rhs, y0, h, n_steps)
    ts = h * jnp.arange(n_steps + 1, dtype=float)
    dY, d2Y = _derivatives(rhs, ts, Y)
    return Trajectory(h, Y, dY, d2Y)


def _hermite_rows(h, u, y0, d0, dd0, y1, d1, dd1):
    u3, u4, u5 = u ** 3, u ** 4, u ** 5
    H0 = 1 - 10 * u3 + 15 * u4 - 6 * u5
    H1 = u - 6 * u3 + 8 * u4 - 3 * u5
    H2 = 0.5 * u ** 2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5
    H3 = 10 * u3 - 15 * u4 + 6 * u5
    H4 = -4 * u3 + 7 * u4 - 3 * u5
    H5 = 0.5 * u3 - u4 + 0.5 * u5
    return H0 * y0 + H1 * h * d0 + H2 * h * h * dd0 + H3 * y1 + H4 * h * d1 + H5 * h * h * dd1


def _hermite5(traj: Trajectory, t):
    n = traj.Y.shape[0] - 1
    s = t / traj.h
    k = jnp.clip(jnp.floor(s), 0, n - 1).astype(jnp.int32)
    return _hermite_rows(traj.h, s - k, traj.Y[k], traj.dY[k], traj.d2Y[k], traj.Y[k + 1], traj.dY[k + 1], traj.d2Y[k + 1])


def _hermite_arcs(traj: Trajectory, t):
    j = jnp.clip(jnp.sum(t >= traj.t0[1:]).astype(jnp.int32), 0, traj.Y.shape[0] - 1)       # the arc that contains t
    n = traj.Y.shape[1] - 1
    s = (t - traj.t0[j]) / traj.h
    k = jnp.clip(jnp.floor(s), 0, n - 1).astype(jnp.int32)
    return _hermite_rows(traj.h, s - k, traj.Y[j, k], traj.dY[j, k], traj.d2Y[j, k], traj.Y[j, k + 1], traj.dY[j, k + 1], traj.d2Y[j, k + 1])


def interpolate(traj: Trajectory, t):
    """Nominal state x (6,) and sensitivities Psi (6, m) at time t, m = 6 + k (epoch state, dynamic parameters) + 3 M (manoeuvres).
    At the instant of a manoeuvre the state after it is returned."""
    y = _hermite5(traj, t) if traj.t0 is None else _hermite_arcs(traj, t)
    return y[:6], y[6:].reshape(6, -1)


def numeric_state(traj: Trajectory, p_nom, p, t):
    """State at t for the parameters p: x_nom(t) + Psi(t) (p - p_nom) over the m leading parameters (linear in p)."""
    x, Psi = interpolate(traj, t)
    m = Psi.shape[1]
    return x + Psi @ (p[:m] - p_nom[:m])


def propagate_arcs(force: Force, x0, theta, man_t, man_dv, t_end: float, h: float, t_start: float = 0.0) -> Trajectory:
    """A sequence of arcs joined by impulsive manoeuvres: integrate x and Psi from the epoch to `t_end`, with a velocity change
    `man_dv[j]` (M, 3) at the time `man_t[j]` [s] (increasing). The sensitivities are to [x0 (6), theta (k), the M velocity changes
    (3 each)]: a manoeuvre adds the columns of its own velocity change at its time, so the execution error of every manoeuvre is
    an estimated parameter with the exact derivative. The manoeuvre times must lie on the grid (multiples of `h` apart, with
    `t_end`): `grid_step` finds a step that does. `t_start`: the epoch of `x0` (default 0): the arc then covers [t_start, t_end]
    (the force model sees the absolute time), for a relative arc that begins when the spacecraft arrives at the body."""
    x0, theta = jnp.asarray(x0, float), jnp.atleast_1d(jnp.asarray(theta, float))
    man_t = np.asarray(man_t, float).reshape(-1)
    man_dv = jnp.asarray(man_dv, float).reshape(-1, 3)
    b = np.concatenate([[t_start], man_t, [t_end]])
    n = np.rint(np.diff(b) / h).astype(int)
    if np.any(n < 1) or np.any(np.abs(np.diff(b) - n * h) > 1e-6 * h):
        raise ValueError("manoeuvre times and the end of the arc must be multiples of the step h (see grid_step)")
    return _propagate_arcs(force, x0, theta, man_dv, jnp.asarray(h, float), jnp.asarray(n), jnp.asarray(b[:-1]), int(n.max()),
                           6 + theta.shape[0] + 3 * len(man_t))


@partial(jax.jit, static_argnames=("force", "kmax", "m"))
def _propagate_arcs(force, x0, theta, man_dv, h, n_steps, starts, kmax, m):
    k = theta.shape[0]
    rhs = lambda t, y: _aug_rhs(force, t, y, theta, m)
    J = starts.shape[0]
    dvs = jnp.concatenate([jnp.zeros((1, 3)), man_dv], axis=0)             # velocity change applied at the start of arc j
    mask = (jnp.arange(J) > 0).astype(float)
    col = (6 + k + 3 * (jnp.arange(J) - 1)).clip(6 + k)

    def arc(y_prev, inp):
        t0, dv, msk, c, n_prev = inp
        x, Psi = y_prev[:6], y_prev[6:].reshape(6, m)
        blk = jax.lax.dynamic_slice(Psi, (3, c), (3, 3)) + msk * jnp.eye(3)
        Psi = jax.lax.dynamic_update_slice(Psi, blk, (3, c))
        y0 = jnp.concatenate([x.at[3:6].add(dv), Psi.ravel()])
        Y = _scan_grid(rhs, y0, h, kmax, t0)                              # padded to the longest arc
        ts = t0 + h * jnp.arange(kmax + 1, dtype=float)
        dY, d2Y = _derivatives(rhs, ts, Y)
        return Y[n_steps[jnp.argmax(starts == t0)]], (Y, dY, d2Y)

    y_init = jnp.concatenate([x0, jnp.eye(6, m).ravel()])
    _, (Ys, dYs, d2Ys) = jax.lax.scan(arc, y_init, (starts, dvs, mask, col, n_steps))
    return Trajectory(h, Ys, dYs, d2Ys, starts)


def grid_step(intervals, h_target: float) -> float:
    """Largest step <= `h_target` that divides every interval (arc lengths in seconds, rounded to whole seconds) an integer number of times."""
    from math import gcd
    from functools import reduce
    g = reduce(gcd, [int(round(x)) for x in intervals])
    return g / int(np.ceil(g / h_target))


def nominal_step(r, v, mu, factor: float = 0.02) -> float:
    """Step h such that (orbital rate at the closest approach) * h = `factor` rad: for a bound or unbound conic with GM `mu`."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn, h_ang = np.linalg.norm(r), np.linalg.norm(np.cross(r, v))
    e = np.linalg.norm(((v @ v - mu / rn) * r - (r @ v) * v) / mu)
    rp = h_ang ** 2 / mu / (1.0 + e)
    return factor * rp ** 2 / h_ang


# ---------------------------------------------------------------- exact (nonlinear) propagation
def states_at(force: Force, x0, theta, ts, t_end: float, h: float):
    """Exact nonlinear states (len(ts), 6) at times ts (within [0, t_end]) for epoch state x0 and parameters theta (no sensitivities)."""
    n_steps = int(np.ceil(t_end / h)) + 1
    return _states_at(force, jnp.asarray(x0, float), jnp.atleast_1d(jnp.asarray(theta, float)), jnp.asarray(ts, float),
                      jnp.asarray(h, float), n_steps)


@partial(jax.jit, static_argnames=("force", "n_steps"))
def _states_at(force, x0, theta, ts, h, n_steps):
    rhs = lambda t, y: _rhs(force, t, y, theta)
    Y = _scan_grid(rhs, x0, h, n_steps)
    grid = h * jnp.arange(n_steps + 1, dtype=float)
    dY, d2Y = _derivatives(rhs, grid, Y)
    tr = Trajectory(h, Y, dY, d2Y)
    return jax.vmap(lambda t: _hermite5(tr, t))(ts)


def monte_carlo_states(force: Force, x0s, thetas, ts, t_end: float, h: float, chunk: int = 32):
    """Exact states (S, len(ts), 6) for S samples of the epoch state (S, 6) and parameters (S, k), integrated in vmapped
    chunks of `chunk` samples (the grid of a chunk is the memory cost: chunk * K * 6 numbers)."""
    x0s, thetas = jnp.asarray(x0s, float), jnp.asarray(thetas, float)
    n_steps = int(np.ceil(t_end / h)) + 1
    f = jax.vmap(lambda x0, th: _states_at(force, x0, th, jnp.asarray(ts, float), jnp.asarray(h, float), n_steps))
    return jnp.concatenate([f(x0s[i:i + chunk], thetas[i:i + chunk]) for i in range(0, x0s.shape[0], chunk)], axis=0)
