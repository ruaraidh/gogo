"""Proximity operations on didi (design/dbep-migration.md, step G2): the cached relative arc of a spacecraft near a small body, built from
didi's DBE-P back-end `BodyAdapter` (gogo has no integrator of its own since step G3).

    cache = proximity_cache(xr, xa, gm, cr, area_to_mass, man_t, man_dv, t_end, h, t_epoch)
    arc_cache.interpolate(cache, t)          # the relative state and its sensitivities, as gogo's chain reads them

The cache has the layout of `core.arc_cache.Trajectory` (arcs between impulses, quintic Hermite nodes), so the chain reads it as before; its
sensitivity columns are [relative state at the start (6), GM, Cr, the impulses (3 each), the impulses' time errors (one each, when asked),
the small body's state at the start (6)]. The last
six are new: with didi's forces the relative motion depends on the small body's state (the Sun's tide and the Sun's direction for the radiation
pressure), which gogo's integrator ignored.

How it is built, by DBE-P's rules only (gogo composes; it does not differentiate through didi's integrator):
  * one `step` per arc between impulses, the impulse as the `dv` control at the start of its arc; the blocks of consecutive arcs are chained
    (DBE-P section 12, rule 1): G_{j+1} = J_z G_j + J_p + J_u[dv_j];
  * the nodes of each arc from `dense(..., partials=True)`, chained with the arc's start the same way;
  * the first and second time derivatives the Hermite interpolant needs, by one-sided five-point differences of dense values at the node and
    at node + i DELTA (i = 1..4; backwards from the node before, for the last node of an arc). One-sided, so that every point of a stencil is on
    the same dense path (a partial RK8 step from one node): a central difference across a node mixes two paths, whose mismatch (the integrator's
    local error) divided by DELTA^2 spoils the second derivative. The stencils are of order 4 (first derivative) and 3 (second);
  * didi integrates with a step of at most H_MAX = 6 h (the cache's grid step divided by ceil(h / H_MAX)): a stencil point is then a short
    partial step from a nearby node of didi's grid. With didi's step equal to a one-day grid step (the handover case), the backward stencil at
    an arc's last node is made of partial steps of almost a day, whose second derivative is off by 1e-13 km/s^2, and the one-day Hermite
    interval turns that into 1e-5 km (measured; 6e-7 km, the oracle's own floor, with a quarter of the step);
  * each arc is stepped in blocks of at most BLOCK grid intervals (chained like the arcs), so dense output and memory stay bounded for fine
    grids (95 000 nodes in tests/test_smallbody.py).
Parameters: GM is didi's `gm:<BODY>`; Cr enters as `cr_a_m` = Cr A/m 1e-6 [km^2/kg] (A/m in m^2/kg), so d/dCr = d/dcr_a_m A/m 1e-6.

Forces (didi's): the small body's point mass; the Sun as a third body (direct minus indirect term); cannonball radiation pressure with didi's
solar constant; the small body on its two-body heliocentric orbit. No shadow of the small body (no radius yet).
"""
from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np

from ..core import arc_cache as N

DELTA = 60.0          # s: the spacing of the one-sided differences of dense values
H_MAX = 21600.0       # s: didi's integration step is the cache's grid step divided by ceil(h / H_MAX)
BLOCK = 256           # grid intervals per didi step (dense output and memory per call stay bounded)
# five-point one-sided stencils (points 0..4 at spacing DELTA): first derivative O(DELTA^4), second derivative O(DELTA^3)
_D1 = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / 12.0
_D2 = np.array([35.0, -104.0, 114.0, -56.0, 11.0]) / 12.0


@functools.lru_cache(maxsize=8)
def _adapter(name: str, step_s: float):
    """didi's back-end for a small body `name` and an integration step: one per (body, step), compiled once. The body's GM is the parameter
    gm:<BODY> of every step (its value here is only the descriptor's default), so a design's continuation in GM reuses the adapter."""
    from didi.dbep_bodies import BodyAdapter, IntegratedBody
    body = IntegratedBody(name, central="sun", gm=1.0)
    return BodyAdapter(body, float(step_s), third_bodies=("sun",), srp=True)


_MEMO: dict = {}


def proximity_cache(xr, xa, gm, cr, area_to_mass, man_t, man_dv, t_end, h, t_epoch, t_start: float = 0.0, name: str = "smallbody",
                    time_errors=()):
    """`build_cache`, remembered for the same inputs (a scenario is compiled several times: nominal geometry, model, studies; the cache does not
    depend on the tracking, so they share one)."""
    key = tuple(np.asarray(x, float).tobytes() for x in (xr, xa, man_t, man_dv)) + tuple(float(x) for x in (gm, cr, area_to_mass, t_end, h, t_epoch,
                                                                                                          t_start)) + (name, tuple(time_errors))
    if key not in _MEMO:
        if len(_MEMO) > 32:
            _MEMO.clear()
        _MEMO[key] = build_cache(xr, xa, gm, cr, area_to_mass, man_t, man_dv, t_end, h, t_epoch, t_start, name, time_errors)
    return _MEMO[key]


def build_cache(xr, xa, gm, cr, area_to_mass, man_t, man_dv, t_end, h, t_epoch, t_start: float = 0.0, name: str = "smallbody",
                time_errors=()):
    """The cached relative arc (`core.arc_cache.Trajectory`, with arcs) from didi. `xr` (6) the spacecraft relative to the small body and `xa`
    (6) the small body relative to the Sun at `t_start` [s after the scenario start], ICRF; `gm` [km^3/s^2], `cr`, `area_to_mass` [m^2/kg];
    impulses `man_dv` (M, 3) [km/s] at `man_t` (M,) [s]; grid step `h` [s] (the impulse times and `t_end` lie on the grid, `core.arc_cache.grid_step`);
    `t_epoch` the scenario start [TDB s past J2000]. `time_errors`: the indices (into `man_t`, increasing) of the impulses whose execution time is a
    parameter: one more column each, after the impulses and before the small body's state, composed by DBE-P section 12, rule 7 at the fixed
    epochs of the nodes (J["dt"] of the arc that ends at the impulse; J["t"] - J["dt"] of the first step after it, at its end and at every node
    inside it; the later steps start at fixed epochs)."""
    man_t = np.asarray(man_t, float).reshape(-1)
    man_dv = np.asarray(man_dv, float).reshape(-1, 3)
    b = np.concatenate([[t_start], man_t, [t_end]])
    n = np.rint(np.diff(b) / h).astype(int)
    if np.any(n < 1) or np.any(np.abs(np.diff(b) - n * h) > 1e-6 * h):
        raise ValueError("impulse times and the end of the arc must be multiples of the step h (see core.arc_cache.grid_step)")
    M = len(man_t)
    tcol = {int(i): 8 + 3 * M + r for r, i in enumerate(time_errors)}       # impulse index -> its time column
    m = 6 + 2 + 3 * M + len(tcol) + 6
    sub = max(1, int(np.ceil(float(h) / H_MAX)))
    ad = _adapter(name.lower(), float(h) / sub)
    B = ad.describe().state[0].centre                                        # the DBE-P name of the small body
    s_cr = float(area_to_mass) * 1e-6                                        # d cr_a_m / d Cr
    p = {f"gm:{B}": float(gm), "cr_a_m": float(cr) * s_cr}
    i_gm, i_cr, i_dv, i_body = 6, 7, 8, 8 + 3 * M + len(tcol)
    delta = min(DELTA, float(h) / 8.0)
    z = np.concatenate([np.asarray(xr, float), np.asarray(xa, float)])
    G = np.zeros((12, m))                                                    # d z / d [rel0, GM, Cr, dv..., body0], chained along the arcs
    G[:6, :6] = np.eye(6)
    G[6:, i_body:] = np.eye(6)
    K = int(n.max())
    W = 6 + 6 * m
    Ys, dYs, d2Ys = np.zeros((len(n), K + 1, W)), np.zeros((len(n), K + 1, W)), np.zeros((len(n), K + 1, W))
    for j in range(len(n)):
        k0 = 0
        while k0 < n[j]:
            L = int(min(BLOCK, n[j] - k0))                                   # grid intervals in this step
            t0 = float(b[j]) + k0 * float(h)
            dv = man_dv[j - 1] if (j > 0 and k0 == 0) else np.zeros(3)      # an impulse acts at the start of its arc
            res = ad.step(jnp.asarray(z), {"dv": jnp.asarray(dv)}, t_epoch + t0, L * float(h), p)

            c_start = tcol.get(j - 1) if (j > 0 and k0 == 0) else None     # the time column of the impulse that starts this step

            def chained(Jz, Jp, Ju, Jt, Jdt, G=G, with_dv=(j > 0 and k0 == 0)):
                out = np.asarray(Jz) @ G
                out[:, i_gm] += np.asarray(Jp[f"gm:{B}"])
                out[:, i_cr] += np.asarray(Jp["cr_a_m"]) * s_cr
                if with_dv:
                    out[:, i_dv + 3 * (j - 1):i_dv + 3 * j] += np.asarray(Ju)
                if c_start is not None:                                      # rule 7: this step's start moves with the impulse
                    out[:, c_start] += np.asarray(Jt) - np.asarray(Jdt)
                return out

            last = k0 + L == n[j]                                            # this step ends the arc: its end node gets a backward stencil
            ks = np.arange(k0, k0 + L + (1 if last else 0))
            sign = np.where(ks < n[j], 1.0, -1.0)
            tv = ((t0 + h * (ks - k0))[None, :] + sign[None, :] * delta * np.arange(5)[:, None]).ravel()
            d = res.dense(jnp.asarray(t_epoch + tv), partials=True)
            Zd, Jd = np.asarray(d.z), d.J
            Gd = np.einsum("eij,jk->eik", np.asarray(Jd["z"])[:, :6], G)        # the rows of the relative state, chained to the parameters
            Gd[:, :, i_gm] += np.asarray(Jd["p"][f"gm:{B}"])[:, :6]
            Gd[:, :, i_cr] += np.asarray(Jd["p"]["cr_a_m"])[:, :6] * s_cr
            if j > 0 and k0 == 0:
                Gd[:, :, i_dv + 3 * (j - 1):i_dv + 3 * j] += np.asarray(Jd["u"]["dv"])[:, :6]
            if c_start is not None:                                          # rule 7 at the fixed epoch of every node of the step
                Gd[:, :, c_start] += (np.asarray(Jd["t"]) - np.asarray(Jd["dt"]))[:, :6]
            rows = np.concatenate([Zd[:, :6], Gd.reshape(len(tv), -1)], axis=1).reshape(5, len(ks), W)
            Ys[j, ks] = rows[0]
            dYs[j, ks] = np.tensordot(_D1, rows, axes=1) * (sign / delta)[:, None]
            d2Ys[j, ks] = np.tensordot(_D2, rows, axes=1) / delta ** 2
            G = chained(res.J["z"], res.J["p"], res.J["u"]["dv"], res.J["t"], res.J["dt"])
            if last and j in tcol:                                           # rule 7: the end of this arc moves with the next impulse
                G[:, tcol[j]] += np.asarray(res.J["dt"])
            z = np.asarray(res.z)
            k0 += L
        Ys[j, n[j] + 1:], dYs[j, n[j] + 1:], d2Ys[j, n[j] + 1:] = Ys[j, n[j]], dYs[j, n[j]], d2Ys[j, n[j]]     # padding, never read
    return N.Trajectory(jnp.asarray(h, float), jnp.asarray(Ys), jnp.asarray(dYs), jnp.asarray(d2Ys), jnp.asarray(b[:-1]))


def arc_ends(xr, xa, gm, cr, area_to_mass, man_t, man_dv, t_end, h, t_epoch, t_start: float = 0.0, name: str = "smallbody"):
    """The relative state (J, 6) and its sensitivities (J, 6, m) at the end of every arc between impulses (before the next impulse), the
    columns as `build_cache`'s: what a targeting needs (the design of arc sequences, `gogo.proximity.design_sequence`) without the dense output
    of the nodes, which is most of the cost of a cache. The same steps (blocks of at most BLOCK grid intervals, didi's step at most H_MAX) and the
    same chaining as `build_cache`, so its values are the cache's at those epochs."""
    man_t = np.asarray(man_t, float).reshape(-1)
    man_dv = np.asarray(man_dv, float).reshape(-1, 3)
    b = np.concatenate([[t_start], man_t, [t_end]])
    n = np.rint(np.diff(b) / h).astype(int)
    if np.any(n < 1) or np.any(np.abs(np.diff(b) - n * h) > 1e-6 * h):
        raise ValueError("impulse times and the end of the arc must be multiples of the step h (see core.arc_cache.grid_step)")
    M = len(man_t)
    m = 6 + 2 + 3 * M + 6
    sub = max(1, int(np.ceil(float(h) / H_MAX)))
    ad = _adapter(name.lower(), float(h) / sub)
    B = ad.describe().state[0].centre
    s_cr = float(area_to_mass) * 1e-6
    p = {f"gm:{B}": float(gm), "cr_a_m": float(cr) * s_cr}
    i_gm, i_cr, i_dv, i_body = 6, 7, 8, 8 + 3 * M
    z = np.concatenate([np.asarray(xr, float), np.asarray(xa, float)])
    G = np.zeros((12, m))
    G[:6, :6] = np.eye(6)
    G[6:, i_body:] = np.eye(6)
    xs, Gs = [], []
    for j in range(len(n)):
        k0 = 0
        while k0 < n[j]:
            L = int(min(BLOCK, n[j] - k0))
            first = j > 0 and k0 == 0
            dv = man_dv[j - 1] if first else np.zeros(3)
            res = ad.step(jnp.asarray(z), {"dv": jnp.asarray(dv)}, t_epoch + float(b[j]) + k0 * float(h), L * float(h), p)
            G_new = np.asarray(res.J["z"]) @ G
            G_new[:, i_gm] += np.asarray(res.J["p"][f"gm:{B}"])
            G_new[:, i_cr] += np.asarray(res.J["p"]["cr_a_m"]) * s_cr
            if first:
                G_new[:, i_dv + 3 * (j - 1):i_dv + 3 * j] += np.asarray(res.J["u"]["dv"])
            G, z = G_new, np.asarray(res.z)
            k0 += L
        xs.append(z[:6].copy())
        Gs.append(G[:6].copy())
    return np.array(xs), np.array(Gs)
