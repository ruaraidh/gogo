"""Observable registry for the JAX engine.

An observable is a small differentiable function of the spacecraft state and the geometry of its link:

    h(ctx, x) -> (dim,)         x = spacecraft state [r, v] (6,) at time t in the model frame,
                                ctx = `LinkContext`: position/velocity of the station(s) of the link at t.

plus its dimension and the number of stations it involves (1: single station, 2: baseline). Each
component of a vector observable is an independent measurement with the same sigma and its own
per-pass bias. The engine never special-cases a type: it calls `jax.jacfwd(h)` and dispatches on the
registry index, so a new observable is one `register(Observable(...))` call and touches neither the
engine nor the scenario code.

Built in (indices are stable): 0 range [km], 1 Doppler [km/s], 2 delta-DOR [s], 3 angles [rad]; inter-body
(`pair=True`, h(ctx, x_a, x_b), no station): 4 isl_range [km], 5 isl_rate [km/s], 6 isl_angles [rad]; 7 target_angles [rad]
(onboard direction to the flyby planet, `ctx.rt`; no station).
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

C_KMS = 299792.458   # km/s


class LinkContext(NamedTuple):
    """Station state(s) of the link at the measurement time, in the model frame."""
    rs1: jnp.ndarray
    vs1: jnp.ndarray
    rs2: jnp.ndarray     # second station (equal to the first for single-station observables)
    vs2: jnp.ndarray
    rt: jnp.ndarray = None   # flyby target (the planet) position / velocity in the model frame (zeros without a flyby)
    vt: jnp.ndarray = None


class Observable(NamedTuple):
    name: str
    h: Callable          # h(ctx: LinkContext, x: (6,)) -> (dim,)
    dim: int = 1
    n_stations: int = 1
    units: str = ""
    pair: bool = False   # inter-body observable: h(ctx, x_a, x_b) of two body states (ctx unused); else h(ctx, x)


_REGISTRY: list = []


def register(obs: Observable) -> int:
    """Add an observable (or replace one of the same name) and return its index.

    Compiled engine functions embed the registry, so cached compilations are dropped."""
    for i, o in enumerate(_REGISTRY):
        if o.name == obs.name:
            _REGISTRY[i] = obs
            jax.clear_caches()
            return i
    _REGISTRY.append(obs)
    jax.clear_caches()
    return len(_REGISTRY) - 1


def unregister(name: str) -> None:
    """Remove a user-registered observable. Only the last registered entry can go (indices stay stable);
    the built-in ones cannot be removed."""
    if name in BUILTIN or _REGISTRY[-1].name != name:
        raise ValueError(f"can only unregister the most recently registered non-built-in observable, not {name!r}")
    _REGISTRY.pop()
    jax.clear_caches()


def observables() -> tuple:
    return tuple(_REGISTRY)


def index(name: str) -> int:
    for i, o in enumerate(_REGISTRY):
        if o.name == name:
            return i
    raise KeyError(f"unknown observable {name!r}; registered: {[o.name for o in _REGISTRY]}")


def max_dim() -> int:
    return max(o.dim for o in _REGISTRY)


# ------------------------------------------------------------------------------- built in
def _geometry(ctx: LinkContext, x):
    d, dv = x[:3] - ctx.rs1, x[3:] - ctx.vs1
    return d, dv, jnp.sqrt(d @ d)


def h_range(ctx, x):
    return _geometry(ctx, x)[2][None]


def h_doppler(ctx, x):
    d, dv, rho = _geometry(ctx, x)
    return ((d @ dv) / rho)[None]


def h_delta_dor(ctx, x):
    """(rho_2 - rho_1) / c [s]. The quasar leg of a delta-DOR is a known constant (no state dependence)."""
    r1 = jnp.sqrt((x[:3] - ctx.rs1) @ (x[:3] - ctx.rs1))
    r2 = jnp.sqrt((x[:3] - ctx.rs2) @ (x[:3] - ctx.rs2))
    return ((r2 - r1) / C_KMS)[None]


def h_angles(ctx, x):
    """Topocentric direction in the model frame: (longitude * cos(latitude), latitude) [rad].
    The cos factor is held fixed in the derivative (stop_gradient), so both components are equal-sized
    angles on the sky and the longitude partial is the true on-sky one."""
    d = x[:3] - ctx.rs1
    rho = jnp.sqrt(d @ d)
    lon, lat = jnp.arctan2(d[1], d[0]), jnp.arcsin(d[2] / rho)
    return jnp.stack([lon * jax.lax.stop_gradient(jnp.cos(lat)), lat])


def h_target_angles(ctx, x):
    """Onboard optical navigation: direction from the spacecraft to the flyby target (the planet, whose ephemeris is known) in the
    model frame, (longitude * cos(latitude), latitude) [rad], cos factor held fixed in the derivative as in `h_angles`.
    Needs a flyby (`ctx.rt` is the planet position); pointing and camera biases are not modelled."""
    d = ctx.rt - x[:3]
    rho = jnp.sqrt(d @ d)
    lon, lat = jnp.arctan2(d[1], d[0]), jnp.arcsin(d[2] / rho)
    return jnp.stack([lon * jax.lax.stop_gradient(jnp.cos(lat)), lat])


def _rel(xa, xb):
    d, dv = xb[:3] - xa[:3], xb[3:] - xa[3:]
    return d, dv, jnp.sqrt(d @ d)


def h_isl_range(ctx, xa, xb):
    """Inter-body range |r_b - r_a| [km] (geometric: light time and clocks are ignored)."""
    return _rel(xa, xb)[2][None]


def h_isl_rate(ctx, xa, xb):
    """Inter-body range rate [km/s]."""
    d, dv, rho = _rel(xa, xb)
    return ((d @ dv) / rho)[None]


def h_isl_angles(ctx, xa, xb):
    """Direction from body a to body b in the model frame: (longitude * cos(latitude), latitude) [rad],
    with the cos factor held fixed in the derivative as in `h_angles` (an optical bearing from body a)."""
    d, _, rho = _rel(xa, xb)
    lon, lat = jnp.arctan2(d[1], d[0]), jnp.arcsin(d[2] / rho)
    return jnp.stack([lon * jax.lax.stop_gradient(jnp.cos(lat)), lat])


for _o in (Observable("range", h_range, 1, 1, "km"), Observable("doppler", h_doppler, 1, 1, "km/s"),
           Observable("delta_dor", h_delta_dor, 1, 2, "s"), Observable("angles", h_angles, 2, 1, "rad"),
           Observable("isl_range", h_isl_range, 1, 0, "km", True), Observable("isl_rate", h_isl_rate, 1, 0, "km/s", True),
           Observable("isl_angles", h_isl_angles, 2, 0, "rad", True),
           Observable("target_angles", h_target_angles, 2, 0, "rad"),
           Observable("landmark", h_target_angles, 2, 0, "rad")):         # the direction to a landmark (ctx.rt), as to a flyby target
    _REGISTRY.append(_o)
BUILTIN = tuple(o.name for o in _REGISTRY)


def state_jacobian(obs, ctx: LinkContext, x, body=0, body2=0):
    """dh/dx of the observable with registry index `obs`, shape (M, 6 N), M the largest observable dimension (smaller ones are
    zero-padded). `x` is the state (6 N,) of all bodies; `body` is the body measured (the first of an inter-body link, `body2` the second):
    the Jacobian is nonzero only in their 6-blocks."""
    M, nx = max_dim(), x.shape[0]
    xa = jax.lax.dynamic_slice(x, (6 * jnp.asarray(body, jnp.int32),), (6,))
    xb = jax.lax.dynamic_slice(x, (6 * jnp.asarray(body2, jnp.int32),), (6,))
    zero = jnp.zeros((M, nx))

    def put(d, i):
        return jax.lax.dynamic_update_slice(zero, jnp.pad(d, ((0, M - d.shape[0]), (0, 0))), (jnp.int32(0), 6 * jnp.asarray(i, jnp.int32)))

    def branch(o):
        if o.pair:
            return lambda: (lambda da, db: put(da, body) + put(db, body2))(*jax.jacfwd(o.h, argnums=(1, 2))(ctx, xa, xb))
        return lambda: put(jax.jacfwd(o.h, argnums=1)(ctx, xa), body)

    return jax.lax.switch(obs, [branch(o) for o in observables()])


def target_jacobian(obs, ctx: LinkContext, x, body=0):
    """dh/d(ctx.rt) of the observable with registry index `obs`, shape (M, 3): how the measurement moves with the target it looks at (a
    landmark, whose position depends on parameters: its own offset and the body's orientation). Zero for the observables that do not use it."""
    M = max_dim()
    xa = jax.lax.dynamic_slice(x, (6 * jnp.asarray(body, jnp.int32),), (6,))

    def branch(o):
        if o.pair:
            return lambda: jnp.zeros((M, 3))
        def f(rt):
            return o.h(ctx._replace(rt=rt), xa)
        return lambda: jnp.pad(jax.jacfwd(f)(ctx.rt), ((0, M - o.dim), (0, 0)))

    return jax.lax.switch(obs, [branch(o) for o in observables()])
