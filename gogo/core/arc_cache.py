"""The cached arc the chain reads: a relative state and its sensitivities at uniform grid nodes, read by quintic Hermite interpolation.

A proximity arc (and the arc after a handover) is built by a DBE-P back-end (didi's `BodyAdapter`, `gogo/backends/didi_proximity.py`, registered
as the core's proximity builder) as one `Trajectory`: at every node t_k = t0 + k h of every arc between impulses, the augmented state
[x (6), Psi (6 x m)] and its first and second time derivative, so that the state at any time is a quintic Hermite interpolant. The core never
integrates: this module only reads the cache (`interpolate`) and chooses its grid (`grid_step`, `nominal_step`).

The columns of Psi are fixed by the builder: [relative state at the start (6), GM, Cr, the impulses (3 each), the small body's state at the
start (6)].
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


class Trajectory(NamedTuple):
    """Cached arc: augmented state and its first and second time derivative at the nodes t_k = k h, k = 0..K.

    A sequence of arcs joined by impulsive manoeuvres has a leading arc axis: Y is (J, K + 1, 6 + 6 m), `t0` (J,)
    holds the start time of every arc (arcs shorter than the longest are padded with unused nodes)."""
    h: jnp.ndarray       # () step [s]
    Y: jnp.ndarray       # (K + 1, 6 + 6 m)
    dY: jnp.ndarray
    d2Y: jnp.ndarray
    t0: jnp.ndarray = None   # (J,) arc start times [s]; None for a single arc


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
