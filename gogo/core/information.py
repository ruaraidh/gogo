"""Information, knowledge and evolution in the square-root form.

The pipeline for one scenario:

    sensitivity   g(t) = (dh/dx) Psi(t) S           from the trajectory table, the geometry and the observable
    pass rows     sqrt(W_i) (g_i - gbar)  and  sqrt(W / (1 + W s_b^2)) gbar      (the per-pass bias eliminated in closed form)
    stack         [ I ; rows of the passes that have arrived ; rows of the events that have arrived ]
    QR            R_m,  P_q = R_m^-1 R_m^-T,  state covariance J P_q J^T

Which data count at time t is decided by the arrival rule of the sources (`gogo.core.sources`): with no latency it is "everything taken up to
t". Passes that have fully arrived never change again, so in an evolution each is compressed once into an (n, n) triangular factor and
only the passes still arriving are recomputed at every epoch.

The numerics follow the legacy engine (`gogo.core`) so that the two agree to rounding: Gauss-Legendre nodes split at the knots of
the weight profile, centring inside every pass, QR instead of normal equations.
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import tree_util

from . import observables as O
from .geometry import Geometry
from .sources import complete_time, EventTable, PassTable, Sources, arrived, available_end, max_concurrent
from .trajectory import Trajectory

NQ = 12     # Gauss-Legendre nodes per weight-profile segment


class _Meta:
    """Carries the registry through `jit` without being part of the compilation key: names and layout do not change the computation, and an
    object compared by identity would force a recompilation for every new model."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _Meta)

    def __hash__(self):
        return 0


@tree_util.register_pytree_node_class
class Model:
    """Trajectory + geometry + the registry of the parameters. The registry is static (names and layout); `bias_base`, `bias_dim` locate the
    shared-bias parameters in the parameter vector (bias_base < 0: none)."""

    def __init__(self, trajectory: Trajectory, geometry: Geometry, registry=None, bias_base=-1, bias_dim=0):
        self.trajectory, self.geometry, self.registry = trajectory, geometry, registry
        self.bias_base, self.bias_dim = bias_base, bias_dim

    def tree_flatten(self):
        return (self.trajectory, self.geometry), (_Meta(self.registry), self.bias_base, self.bias_dim)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, aux[0].value, aux[1], aux[2])

    @property
    def n(self) -> int:
        return self.trajectory.n

    def with_nominal(self, p_nom) -> "Model":
        """The same model with other nominal parameters (to differentiate the knowledge with respect to them)."""
        t = self.trajectory
        return Model(Trajectory(p_nom, t.scale, t.t_imp, t.chains, t.caches, t.t_epoch), self.geometry, self.registry, self.bias_base, self.bias_dim)

    @property
    def p_nom(self):
        """The nominal parameters (physical units)."""
        return self.trajectory.p_nom

    @property
    def scale(self):
        """The prior factor S: p = p_nom + S q (a vector of sigmas, or an (n, n) matrix)."""
        return self.trajectory.scale


def _scaled_columns(model: Model):
    """(n,) the sigma of every parameter (the diagonal of the prior factor)."""
    s = model.trajectory.scale
    return s if s.ndim == 1 else jnp.diag(s)


# ------------------------------------------------------------------------------------------------------------ sensitivity
def sensitivity(model: Model, arcs, t, station, station2, obs, body=0, body2=0, grp=-1):
    """g(t) = dh/dq, shape (M, n), M the largest observable dimension (smaller ones are zero-padded)."""
    x, G0 = model.trajectory.sensitivity(arcs, t)                      # (6N,), (6N, n) = Psi S
    ctx = model.geometry.link_context(t, station, station2)
    G = O.state_jacobian(obs, ctx, x, body, body2) @ G0
    g = model.geometry
    if g.landmarks is not None and (g.lm[0] >= 0 or g.lm[1] >= 0):     # a landmark's position depends on parameters (G5): dh/drt drt/dp S
        p0 = model.trajectory.p_nom
        Jrt = jax.jacfwd(lambda p: g.landmark_position(t, station, p))(p0)                  # (3, n)
        s = model.trajectory.scale
        G = G + O.target_jacobian(obs, ctx, x, body) @ (Jrt * s[None, :] if s.ndim == 1 else Jrt @ s)
    if model.bias_base < 0:
        return G
    # shared bias of the group: one parameter per component of the observable, entering the measurement with weight 1
    M, n = G.shape
    comp = jnp.arange(M)
    dims = jnp.asarray([o.dim for o in O.observables()])[obs]
    slot = model.bias_base + grp * model.bias_dim + comp
    on = (grp >= 0) & (comp < dims) & (comp < model.bias_dim)
    hot = (jnp.arange(n)[None, :] == slot[:, None]) & on[:, None]
    return G + jnp.where(hot, _scaled_columns(model)[None, :], 0.0)


# ------------------------------------------------------------------------------------------------------------ rows of a pass
def _gauss_legendre(nq):
    x, w = np.polynomial.legendre.leggauss(nq)
    return jnp.asarray(x), jnp.asarray(w)


def pass_nodes(a, b, b_eff, prof, nq):
    """Quadrature nodes on [a, b_eff] (b_eff <= b), split at the knots of the weight profile so that no kink sits inside a panel.
    Returns node times, time weights and profile factors, each (nodes,)."""
    m = prof.shape[0]
    x, wq = _gauss_legendre(nq)
    span = b - a
    s_end = (b_eff - a) / jnp.where(span > 0, span, 1.0)
    kn = jnp.linspace(0.0, 1.0, m)
    lo, hi = jnp.minimum(kn[:-1], s_end), jnp.minimum(kn[1:], s_end)
    s = 0.5 * (lo + hi)[:, None] + 0.5 * (hi - lo)[:, None] * x[None, :]
    om = 0.5 * (hi - lo)[:, None] * wq[None, :] * span
    return (a + s * span).ravel(), om.ravel(), jnp.interp(s, kn, prof).ravel()


def _safe_sqrt(x):
    """sqrt with a finite (zero) derivative at 0, so that empty passes stay differentiable."""
    pos = x > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _pass_rows(model, arcs, station, station2, body, body2, grp, obs, a, b, b_eff, w, sb2, prof, nq):
    """Square-root rows ((nodes + 1) M, n) of one pass: A^T A = sum Wi (gi - gbar)(gi - gbar)^T + W / (1 + W sb2) gbar gbar^T."""
    t, om, f = pass_nodes(a, b, b_eff, prof, nq)
    G = jax.vmap(lambda tt: sensitivity(model, arcs, tt, station, station2, obs, body, body2, grp))(t)       # (nodes, M, n)
    Wi = w * f * om
    Wt = Wi.sum()
    gbar = jnp.einsum("i,imj->mj", Wi, G) / jnp.where(Wt > 0, Wt, 1.0)
    n = G.shape[-1]
    return jnp.concatenate([(_safe_sqrt(Wi)[:, None, None] * (G - gbar[None])).reshape(-1, n),
                            _safe_sqrt(Wt / (1.0 + Wt * sb2)) * gbar], axis=0)


def pass_rows(model: Model, arcs, p: PassTable, b_eff, nq: int = NQ, idx=None):
    """Rows of every pass (or of the passes `idx`; then b_eff is that subset's end), data up to b_eff: (K, rows, n)."""
    f = [p.station, p.station2, p.body, p.body2, p.grp, p.obs, p.a, p.b, p.w, p.sb2, p.prof]
    if idx is not None:
        f = [x[idx] for x in f]
    return jax.vmap(lambda s, s2, bd, bd2, gp, o, a, b, be, w, sb2, pf: _pass_rows(model, arcs, s, s2, bd, bd2, gp, o, a, b, be, w, sb2, pf, nq))(
        *f[:8], b_eff, *f[8:])


def event_rows(model: Model, arcs, e: EventTable):
    """Unmasked square-root rows of the events, (E, M, n): row block e has A^T A = w_e g_e^T g_e."""
    G = jax.vmap(lambda s, s2, bd, bd2, o, t: sensitivity(model, arcs, t, s, s2, o, bd, bd2))(e.station, e.station2, e.body, e.body2, e.obs, e.t)
    return _safe_sqrt(e.w)[:, None, None] * G


def _events_masked(rows, e: EventTable, t):
    return (jnp.sqrt(arrived(e, t))[:, None, None] * rows).reshape(-1, rows.shape[-1])


# ------------------------------------------------------------------------------------------------------------ knowledge at t
def stacked_rows(model: Model, arcs, src: Sources, t, nq: int = NQ):
    """[I; passes that have arrived by t; events that have arrived by t]: the square-root information at time t."""
    n = model.n
    R = pass_rows(model, arcs, src.passes, available_end(src.passes, t), nq)
    blocks = [jnp.eye(n), R.reshape(-1, n)]
    if src.events is not None:
        blocks.append(_events_masked(event_rows(model, arcs, src.events), src.events, t))
    return jnp.concatenate(blocks, axis=0)


def _covariance_from_rows(rows):
    n = rows.shape[1]
    Rm = jnp.linalg.qr(rows, mode="reduced")[1]
    Ri = jax.scipy.linalg.solve_triangular(Rm, jnp.eye(n))
    return Ri @ Ri.T


def state_covariance_from(model: Model, arcs, Pq, t):
    """Covariance (6 N, 6 N) of the state of all bodies at time t [km, km/s] from the covariance of the normalised parameters."""
    _, J = model.trajectory.sensitivity(arcs, t)                         # (6N, n) = Psi S
    return J @ Pq @ J.T


@partial(jax.jit, static_argnames=("nq",))
def parameter_covariance(model: Model, src: Sources, t, nq: int = NQ):
    """Covariance of the normalised parameters q from the data that have arrived by time t."""
    arcs = model.trajectory.arcs()
    return _covariance_from_rows(stacked_rows(model, arcs, src, t, nq))


def physical_covariance(model: Model, src: Sources, t, nq: int = NQ):
    """Covariance (n, n) of the parameters in their own units (epoch states [km, km/s], dynamic parameters, impulses, biases), in the order
    of the registry (`model.registry.slice_of(name)`), from the data that have arrived by t: S P_q S^T."""
    S = model.trajectory.scale
    S = jnp.diag(S) if S.ndim == 1 else S
    return S @ parameter_covariance(model, src, jnp.asarray(t, float), nq) @ S.T


@partial(jax.jit, static_argnames=("nq",))
def state_covariance(model: Model, src: Sources, t, nq: int = NQ):
    """State covariance (6 N, 6 N) at time t from the data that have arrived by t."""
    arcs = model.trajectory.arcs()
    return state_covariance_from(model, arcs, _covariance_from_rows(stacked_rows(model, arcs, src, t, nq)), t)


@partial(jax.jit, static_argnames=("nq",))
def information(model: Model, src: Sources, t, nq: int = NQ):
    """Information matrix (n, n) of the data that have arrived by t (prior included)."""
    A = stacked_rows(model, model.trajectory.arcs(), src, t, nq)
    return A.T @ A


def delayed(src: Sources, delay) -> Sources:
    """The same sources with every pass and event delayed by `delay` seconds more (a common extra latency)."""
    ev = None if src.events is None else src.events._replace(latency=src.events.latency + delay)
    return Sources(src.passes._replace(latency=src.passes.latency + delay), ev)


def delay_sweep(model: Model, src: Sources, t, delays, nq: int = NQ):
    """State covariance (D, 6 N, 6 N) at time t when everything arrives `d` seconds later than scheduled, for every d of `delays`:
    how much knowledge a delay in the ground orbit determination costs. One compilation, one evaluation per delay (`lax.map`)."""
    return jax.lax.map(lambda d: state_covariance(model, delayed(src, d), t, nq), jnp.asarray(delays, float))


# ------------------------------------------------------------------------------------------------------------ evolution
def _merge(R, rows):
    """The upper-triangular factor of [R; rows]: the square-root information R with the information of `rows` added."""
    return jnp.linalg.qr(jnp.concatenate([R, rows], axis=0), mode="reduced")[1]


STACK_MAX_N = 24      # up to this many parameters the evolution stacks every completed pass at every sample, in parallel over the samples (fastest
                      # for small problems); above it, one pass forward in time (random accelerations add 3 parameters per interval)


def _evolution_cov(model: Model, src: Sources, t_grid, nq: int, max_active: int, out=None):
    """`out(arcs, Pq, t)` maps the parameter covariance at t to the quantity wanted (default: the state covariance). Two evaluations of the
    same knowledge: `_evolution_stacked` for up to `STACK_MAX_N` parameters, `_evolution_forward` above."""
    f = _evolution_stacked if model.n <= STACK_MAX_N else _evolution_forward
    return f(model, src, t_grid, nq, max_active, out)


def _evolution_stacked(model: Model, src: Sources, t_grid, nq: int, max_active: int, out=None):
    """Every sample on its own, in parallel (`vmap`): the identity, the factors of the passes completed by t, the fresh rows of the passes in
    progress and the events, one QR. Passes x n^3 per sample: cheap for a few parameters."""
    out = out or (lambda arcs, Pq, t: state_covariance_from(model, arcs, Pq, t))
    n, tr = model.n, model.trajectory
    arcs = tr.arcs()
    p, ev = src.passes, src.events
    # a pass that has fully arrived never changes again: compress its rows once into an (n, n) factor
    Rfull = jax.vmap(lambda A: jnp.linalg.qr(A, mode="reduced")[1])(pass_rows(model, arcs, p, p.b, nq))     # (K, n, n)
    ev_rows = None if ev is None else event_rows(model, arcs, ev)
    m = min(max_active, p.a.shape[0])

    def one(t):
        be = available_end(p, t)
        complete = be >= p.b
        active = (be > p.a) & (be < p.b)
        idx = jax.lax.top_k(active.astype(jnp.float64), m)[1]                    # passes that are partly in
        on = active[idx]
        b_i = jnp.where(on, be[idx], p.a[idx])                                   # padding: an empty pass
        fresh = pass_rows(model, arcs, p, b_i, nq, idx=idx)
        blocks = [jnp.eye(n), (Rfull * complete[:, None, None]).reshape(-1, n), fresh.reshape(-1, n)]
        if ev is not None:
            blocks.append(_events_masked(ev_rows, ev, t))
        return out(arcs, _covariance_from_rows(jnp.concatenate(blocks, axis=0)), t)

    return jax.vmap(one)(t_grid)


def _evolution_forward(model: Model, src: Sources, t_grid, nq: int, max_active: int, out=None):
    """One pass forward in time (`lax.scan`) over the passes, the events and the sample times, sorted by the time they take effect: a pass that
    has fully arrived (`complete_time`) and an event that has arrived are folded once into a running square-root information factor R (n, n);
    at a sample, the passes that are partly in are added to a copy of R. The work is (passes + events + samples) x n^3 and the memory n^2,
    instead of passes x n^3 per sample: what keeps random accelerations (3 parameters per interval) affordable. The information is the same
    sum as when every sample stacks all its rows; only the order of the rounding differs."""
    out = out or (lambda arcs, Pq, t: state_covariance_from(model, arcs, Pq, t))
    n, tr = model.n, model.trajectory
    arcs = tr.arcs()
    p, ev = src.passes, src.events
    t_grid = jnp.asarray(t_grid, float)
    K, T = p.a.shape[0], t_grid.shape[0]
    rows_full = pass_rows(model, arcs, p, p.b, nq)                               # (K, r, n): every pass, all its data
    ev_rows = None if ev is None else event_rows(model, arcs, ev)                # (E, M, n), weights included
    E = 0 if ev is None else ev.t.shape[0]
    m = min(max_active, K)
    # the items in the order they take effect; at equal times a pass or an event comes before a sample (it is in at t >= its time)
    when = jnp.concatenate([complete_time(p)] + ([ev.t + ev.latency] if E else []) + [t_grid])
    kind = jnp.concatenate([jnp.zeros(K, jnp.int32), jnp.ones(E, jnp.int32), jnp.full(T, 2, jnp.int32)])
    item = jnp.concatenate([jnp.arange(K), jnp.arange(E), jnp.arange(T)]).astype(jnp.int32)
    order = jnp.lexsort((kind, when))
    kind, item = kind[order], item[order]

    def sample(R, j):
        t = t_grid[j]
        be = available_end(p, t)
        active = (be > p.a) & (be < p.b)
        idx = jax.lax.top_k(active.astype(jnp.float64), m)[1]                    # passes that are partly in
        on = active[idx]
        b_i = jnp.where(on, be[idx], p.a[idx])                                   # padding: an empty pass
        fresh = pass_rows(model, arcs, p, b_i, nq, idx=idx)
        return out(arcs, _covariance_from_rows(jnp.concatenate([R, fresh.reshape(-1, n)], axis=0)), t)

    y0 = jax.eval_shape(sample, jnp.eye(n), 0)
    zero = jnp.zeros(y0.shape, y0.dtype)
    branches = [(lambda R, i: (_merge(R, rows_full[i]), zero)) if K else (lambda R, i: (R, zero))]
    branches.append((lambda R, i: (_merge(R, ev_rows[i]), zero)) if E else (lambda R, i: (R, zero)))
    branches.append(lambda R, i: (R, sample(R, i)))

    def step(R, ki):
        k, i = ki
        return jax.lax.switch(k, branches, R, i)

    _, ys = jax.lax.scan(step, jnp.eye(n), (kind, item))                         # the prior: identity rows of the normalised parameters
    pos = jnp.zeros(T, jnp.int32).at[jnp.where(kind == 2, item, T)].set(jnp.arange(K + E + T, dtype=jnp.int32), mode="drop")
    return ys[pos]


@partial(jax.jit, static_argnames=("nq", "max_active"))
def evolution_covariance(model: Model, src: Sources, t_grid, nq: int = NQ, max_active: int = 1):
    """State covariance (T, 6 N, 6 N) at every time of the grid from the data that have arrived by then."""
    return _evolution_cov(model, src, t_grid, nq, max_active)


@jax.jit
def nominal_states(model: Model, t_grid):
    """Nominal state (T, 6 N)."""
    arcs = model.trajectory.arcs()
    return jax.vmap(lambda t: model.trajectory.at(arcs, t)[0])(t_grid)


def rtn_axes(x):
    """Rows (R, T, N) of the radial, along-track and cross-track unit vectors of the nominal state x of the first body."""
    r, v = x[:3], x[3:6]
    R = r / jnp.linalg.norm(r)
    h = jnp.cross(r, v)
    N = h / jnp.linalg.norm(h)
    return jnp.stack([R, jnp.cross(N, R), N])


def sigmas(model: Model, P, x, t):
    """(sigma_los, sigma_sky, sigma_R, sigma_T, sigma_N) [km] of the position covariance P (3, 3) of the first body, with nominal state x."""
    d = x[:3] - model.geometry.earth_centre(t)[0]
    u = d / jnp.linalg.norm(d)
    los2 = u @ P @ u
    A = rtn_axes(x)
    rtn = jnp.sqrt(jnp.maximum(jnp.einsum("ij,jk,ik->i", A, P, A), 0.0))
    return jnp.sqrt(los2), jnp.sqrt(jnp.maximum(jnp.trace(P) - los2, 0.0)), rtn[0], rtn[1], rtn[2]


@jax.jit
def _sigmas_all(model: Model, P, x, t_grid):
    return jax.vmap(lambda Pi, xi, ti: sigmas(model, Pi[:3, :3], xi, ti))(P, x, t_grid)


class Knowledge(NamedTuple):
    """Result of an evolution: time (T,), covariance (T, 6N, 6N), nominal state (T, 6N), sigma_los / sigma_sky (T,), sigma_rtn (T, 3)."""
    t: np.ndarray
    P: np.ndarray
    x_nom: np.ndarray
    sigma_los: np.ndarray
    sigma_sky: np.ndarray
    sigma_rtn: np.ndarray


def evolution(model: Model, src: Sources, t_grid, nq: int = NQ, max_active: int | None = None) -> Knowledge:
    """Knowledge on a time grid. `max_active` (default: from the schedule and the latencies) bounds the passes in progress at once."""
    t_grid = jnp.asarray(t_grid, float)
    if max_active is None:
        max_active = max_concurrent(src.passes)
    P = evolution_covariance(model, src, t_grid, nq, max_active)
    x = nominal_states(model, t_grid)
    s = _sigmas_all(model, P, x, t_grid)
    return Knowledge(np.asarray(t_grid), np.asarray(P), np.asarray(x), np.asarray(s[0]), np.asarray(s[1]), np.stack([np.asarray(c) for c in s[2:]], axis=1))
