"""Flyby metrics on the core engine: B-plane knowledge, Monte Carlo of the non-linear map, amplification of the encounter.

The B-plane coordinates (B.T, B.R) and the time of periapsis T_p are a function of the planetocentric state at a reference epoch (default:
the nominal periapsis). Their sensitivity to the prior-normalised parameters follows from the chain, J_q = (dB/dx) G, G = Psi S the
sensitivity of the state at that epoch, so that manoeuvres and random accelerations before the periapsis (inside the planetocentric arc or
before it) are part of the knowledge of the B-plane, exactly as the chain carries them:

    P_B(t) = J_q P_q(t) J_q^T,  P_q(t): the parameter covariance given the data that have arrived by t.

The B-plane is that of the conic at the reference epoch; an impulse after it does not change it (the incoming asymptote is already
fixed by the state at the periapsis).
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp

from ..flyby import BPlaneKnowledge, Amplification, Linearity, bplane as _bplane, design, hyperbola
from ..settings import DAY, Scenario
from .compile import compile_model
from .information import _evolution_cov, parameter_covariance
from .sources import max_concurrent
from .trajectory import Planetocentric

# ECLIPJ2000 -> ICRF (DBE-P 0.9: the fixed J2000 obliquity): the B-plane's T axis is defined with the ecliptic north pole, and its results are
# reported in ecliptic axes, as the design (`gogo.flyby`) gives them.
from dbep.helpers import Q_ECLIPJ2000 as _Q_ECL, quat_to_matrix as _q2m
_ICRF_FROM_ECL = np.asarray(_q2m(jnp.asarray(_Q_ECL)))


def _flyby_segment(traj):
    for ch in traj.chains:
        for sg in ch.arc_segments():
            if isinstance(sg, Planetocentric):
                return sg
    raise ValueError("the scenario has no flyby")


def _pole(seg):
    """The ecliptic north pole in ICRF axes (the B-plane's T axis is defined with it): the third axis of ECLIPJ2000."""
    return _ICRF_FROM_ECL[:, 2]


def _to_ecliptic(seg, x):
    """States (..., 6) in ICRF axes as ecliptic states, for results reported in ecliptic axes."""
    R = _ICRF_FROM_ECL
    x = np.asarray(x)
    return np.concatenate([x[..., :3] @ R, x[..., 3:] @ R], axis=-1)        # R^T r for each row


def _b_of_state(x, seg, t_ref):
    """(B.T, B.R, T_p) from the heliocentric state at t_ref."""
    off = seg.offset(t_ref)
    return _bplane(x - off, seg.mu, t_ref, _pole(seg))


def b_map(model, arcs, t_ref):
    """(nominal (3,), J_q (3, n)): the B-plane of the nominal trajectory and its sensitivity to the normalised parameters."""
    seg = _flyby_segment(model.trajectory)
    x, G = model.trajectory.sensitivity(arcs, t_ref)
    f = lambda y: _b_of_state(y, seg, t_ref)
    return f(x), jax.jacfwd(f)(x) @ G


@jax.jit
def _bplane_at(model, src, t, t_ref):
    arcs = model.trajectory.arcs()
    nom, J = b_map(model, arcs, t_ref)
    return nom, J @ parameter_covariance(model, src, t) @ J.T


@partial(jax.jit, static_argnames=("nq", "max_active"))
def _bplane_evolution(model, src, t_grid, t_ref, nq=12, max_active=1):
    arcs = model.trajectory.arcs()
    nom, J = b_map(model, arcs, t_ref)
    return nom, _evolution_cov(model, src, t_grid, nq, max_active, out=lambda arcs, Pq, t: J @ Pq @ J.T)


def _compile(scn: Scenario):
    if scn.flyby is None and scn.chain is None:
        raise ValueError("the scenario has no flyby")
    return compile_model(scn)


def _encounter(scn: Scenario, model=None):
    """What the B-plane needs of the encounter: the `design` of a designed flyby, or for an explicit chain (patches) the first encounter of its
    nominal trajectory (its entry and exit epochs, the planet's radius, the incoming asymptote and the periapsis epoch of the conic at entry)."""
    if scn.flyby is not None:
        return design(scn)
    from types import SimpleNamespace
    from .. import flyby as fb
    ch = scn.chain
    m = next((k for k, into in enumerate(ch.into) if into), None)
    if m is None:
        raise ValueError("the trajectory has no Planetocentric arc: the B-plane needs an encounter")
    model = compile_model(scn)[0] if model is None else model
    seg = _flyby_segment(model.trajectory)
    t_in = ch.times[m]
    t_out = next((t for t, into in zip(ch.times[m + 1:], ch.into[m + 1:]) if not into), scn.t_end)
    tr = model.trajectory
    t0 = jnp.asarray(t_in + 1e-3)                                                    # just inside the planetocentric arc
    x = tr.state(t0, tr.p_nom) - seg.offset(t0)
    h = hyperbola(x, seg.mu)
    b = np.asarray(_bplane(x, seg.mu, t0, _pole(seg)))
    S = np.asarray(h["S"])
    T, R = (np.asarray(v) for v in fb.bplane_axes(jnp.asarray(S), _pole(seg)))
    S, T, R = (_to_ecliptic(seg, np.concatenate([v, np.zeros(3)]))[:3] for v in (S, T, R))      # reported in ecliptic axes, as the design
    return SimpleNamespace(t_in=t_in, t_out=t_out, t_peri=float(b[2]), S=S, T=T, R=R, radius_km=fb.PLANETS[ch.planets[m]]["radius_km"])


def bplane_knowledge(scn: Scenario, t=None, t_ref=None) -> BPlaneKnowledge:
    """Covariance of (B.T, B.R, T_p) given the data up to `t` (default: the end of the scenario)."""
    model, src = _compile(scn)
    d = _encounter(scn, model)
    t = scn.t_end if t is None else t
    nom, P = _bplane_at(model, src, jnp.asarray(t, float), jnp.asarray(d.t_peri if t_ref is None else t_ref, float))
    return BPlaneKnowledge(np.array([t]), np.asarray(nom), np.asarray(P)[None], d.S, d.T, d.R)


def bplane_evolution(scn: Scenario, t_grid=None, grid_hours: float = 6.0, t_ref=None) -> BPlaneKnowledge:
    """B-plane knowledge on a time grid (default every `grid_hours` and at the start and end of every pass, events and arrivals too)."""
    from ..scenario import all_windows, build_events
    from .evolution import sample_times
    evs = build_events(scn)
    model, src = compile_model(scn, evs)
    d = _encounter(scn, model)
    if t_grid is None:
        t_grid = sample_times(src, all_windows(scn), [e.t for e in evs], scn.t_end, grid_hours)
    t_grid = jnp.asarray(t_grid, float)
    nom, P = _bplane_evolution(model, src, t_grid, jnp.asarray(d.t_peri if t_ref is None else t_ref, float), 12, max_concurrent(src.passes))
    return BPlaneKnowledge(np.asarray(t_grid), np.asarray(nom), np.asarray(P), d.S, d.T, d.R)


def amplification(scn: Scenario) -> Amplification:
    """The state transition matrix across the planetocentric arc (heliocentric states at the exit and entry patches) and its norms."""
    model, _ = _compile(scn)
    d = _encounter(scn, model)
    tr = model.trajectory
    i0 = tr.chains[0].i0
    f = lambda t: tr.x_and_psi(t)[1][:, i0:i0 + 6]
    phi = np.asarray(f(d.t_out) @ jnp.linalg.inv(f(d.t_in)))                        # in the model axes
    seg = _flyby_segment(tr)
    R6 = np.kron(np.eye(2), _ICRF_FROM_ECL)                                          # reported in ecliptic axes (norms and singular values are the same)
    phi = R6.T @ phi @ R6
    n2 = lambda A: float(np.linalg.norm(A, 2))
    return Amplification(phi, n2(phi[:3, :3]), n2(phi[3:, 3:]), n2(phi[:3, 3:]), np.linalg.svd(phi, compute_uv=False))


@partial(jax.jit, static_argnames=("output",))
def _linearity_maps(model, dq, t_ref, t_after, output):
    tr = model.trajectory
    seg = _flyby_segment(tr)
    scale = tr.scale if tr.scale.ndim == 2 else jnp.diag(tr.scale)
    p_of = lambda q: tr.p_nom + scale @ q
    fn = (lambda p: _b_of_state(tr.state(t_ref, p), seg, t_ref)) if output == "bplane" else (lambda p: tr.state(t_after, p))
    nom = fn(tr.p_nom)
    arcs = tr.arcs()
    if output == "bplane":
        _, J = b_map(model, arcs, t_ref)
    else:
        _, J = tr.sensitivity(arcs, t_after)
    nl = jax.vmap(lambda q: fn(p_of(q)))(dq) - nom

    def rper(p):
        return hyperbola(tr.state(t_in_ref, p) - seg.offset(t_in_ref), seg.mu)["rp"]
    t_in_ref = t_ref
    return J, nl, jax.vmap(lambda q: rper(p_of(q)))(dq)


def linearity_check(scn: Scenario, t=None, output: str = "bplane", t_after=None, n: int = 4000, seed: int = 0, tol: float = 0.1,
                    t_ref=None) -> Linearity:
    """Monte Carlo of the non-linear map (the whole chain, impulses included) against the linear covariance, as `gogo.flyby.linearity_check`.
    The samples are drawn from the parameter covariance given the data up to `t`."""
    if output not in ("bplane", "state"):
        raise ValueError("output is 'bplane' or 'state'")
    model, src = _compile(scn)
    d = _encounter(scn, model)
    t = scn.t_end if t is None else t
    t_ref = d.t_peri if t_ref is None else t_ref
    t_after = (d.t_out + 2 * DAY) if t_after is None else t_after
    Pq = parameter_covariance(model, src, jnp.asarray(t, float))
    L = jnp.linalg.cholesky(Pq + 1e-300 * jnp.eye(Pq.shape[0]))
    dq = jax.random.normal(jax.random.PRNGKey(seed), (n, Pq.shape[0])) @ L.T
    J, nl, rps = _linearity_maps(model, dq, jnp.asarray(t_ref, float), jnp.asarray(t_after, float), output)
    lin = dq @ J.T
    sd_lin = jnp.sqrt(jnp.diag(J @ Pq @ J.T))
    index = float(jnp.sqrt(jnp.mean((nl - lin) ** 2)) / jnp.sqrt(jnp.mean(lin ** 2)))
    imp = float(jnp.mean(rps < d.radius_km))
    return Linearity(output, float(t), n, np.asarray(sd_lin), np.asarray(jnp.std(nl, axis=0)), np.asarray(jnp.mean(nl, axis=0)),
                     index, imp, bool(index < tol), bool(index < tol and imp == 0.0))


def relative_to_planet(model, t):
    """Nominal state of the spacecraft relative to the flyby planet, (len(t), 6) [km, km/s], for the epochs `t` [s] (one vectorised call).
    `model` comes from `compile_model`."""
    from .information import nominal_states
    seg = _flyby_segment(model.trajectory)
    t = jnp.asarray(t, float)
    return _to_ecliptic(seg, np.asarray(nominal_states(model, t)[:, :6] - jax.vmap(seg.offset)(t)))      # reported in ecliptic axes
