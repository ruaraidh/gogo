"""Scenario -> trajectory and parameter registry.

Phase 1 compiles the closed-form dynamics: cruise, heliocentric Kepler, geocentric Kepler (Earth orbiter) with or without secular J2,
and several such bodies. What the later phases bring is refused with a message that names the phase, so a scenario never silently
loses a feature:

    (nothing: the flyby, with or without manoeuvres and random accelerations, is compiled since phase 5.)

Manoeuvres and random accelerations (phase 3) are impulses on the chain of their body: every manoeuvre is a parameter block of 3 (its
execution error is the prior), every random-acceleration entry one block of 3 per interval, independent or, with `correlation_hours`, a
first-order Gauss-Markov process (the prior covariance of two intervals is sigma^2 exp(-|dt| / tau)).

The nominal state and the prior come from the same settings logic as the legacy engine (`gogo.model`): frames, epochs, orbits given
as elements or radii, priors as sigmas, covariances or elements. Only the propagation is new.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import jax.numpy as jnp

from .. import reference as ref
from . import arc_cache as A
from . import backend
from . import observables as O
from .dynamics import geo_iterations, kepler_iterations
from ..epoch import seconds_past_j2000
from ..model import _earth_orbit, _prior_factor, initial_state
from ..settings import DAY, Scenario, body_scenario
from .params import STATE_LABELS, Param, Registry
from .trajectory import Chain, Cruise, Kepler, KeplerJ2, Planetocentric, Trajectory


class Compiled(NamedTuple):
    trajectory: Trajectory
    registry: Registry


def _refuse(scn: Scenario):
    """Nothing is refused any more: every feature of the settings compiles (the flyby since phase 5; the settings reject what cannot combine)."""


# Frames (design/dbep-migration.md, "the core in ICRF"): every state, parameter and prior of the model is in ICRF axes (gogo's J2000 mean equator,
# declared as ICRF). What the user gives in ecliptic axes is rotated once here, when the scenario is compiled (`_icrf_from_ecliptic`); results are
# rotated back once when they are reported (`gogo.frames.reported_rotation`). The ecliptic planet and Earth models stay data in ecliptic elements,
# rotated by the segments and the geometry that evaluate them.


def _icrf_from_ecliptic(scn: Scenario) -> np.ndarray:
    """(3, 3) rotation r_icrf = R r_ecl (gogo.frames: the fixed J2000 obliquity, DBE-P's ECLIPJ2000)."""
    from .. import frames
    return frames.rotation("ecliptic", "equatorial", np.radians(scn.earth.obliquity_deg))


def _rotate_state(x, R):
    x = np.asarray(x, float)
    return np.concatenate([R @ x[:3], R @ x[3:]])


def _rotate_factor(S, R):
    """The prior factor of a state given in axes rotated by R (r_icrf = R r): S -> B S with B = diag(R, R). Per-component sigmas that are equal
    within the position and within the velocity stay a vector (the rotation leaves them unchanged)."""
    S = np.asarray(S, float)
    if S.ndim == 1 and np.allclose(S[:3], S[0]) and np.allclose(S[3:], S[3]):
        return S
    B = np.kron(np.eye(2), R)
    return B @ (np.diag(S) if S.ndim == 1 else S)


def _body(bs: Scenario):
    """(segment, nominal state, prior factor, mu) of the single body of the single-body scenario `bs`, in ICRF axes."""
    sp = bs.spacecraft[0]
    t_max = bs.t_end + 3 * DAY
    if sp.j2 and sp.dynamics != "geo":
        raise ValueError("`j2` is an option of the Earth orbiter (dynamics 'geo')")
    if sp.dynamics == "cruise":
        x0 = initial_state(bs)
        return Cruise(), x0, _prior_factor(sp, x0, None), None
    if sp.dynamics == "geo":
        x0 = initial_state(bs)
        seg = KeplerJ2(ref.MU_EARTH, geo_iterations(t_max), ref.J2_EARTH, ref.R_EARTH) if sp.j2 else Kepler(ref.MU_EARTH, geo_iterations(t_max))
        return seg, x0, _prior_factor(sp, x0, ref.MU_EARTH), ref.MU_EARTH
    if sp.dynamics == "lunar":                                                         # two-body about the Moon; the state Moon-centred, ICRF
        x0 = initial_state(bs, origin="moon")
        return Kepler(ref.MU_MOON, geo_iterations(t_max)), x0, _prior_factor(sp, x0, ref.MU_MOON), ref.MU_MOON
    if sp.dynamics == "kepler":
        r_geo = initial_state(bs)
        earth = _earth_orbit(bs)
        R = _icrf_from_ecliptic(bs)
        re, ve = earth.state(np.array([0.0]))                                          # the Earth's orbit is ecliptic data
        x_ecl = np.concatenate([re[0] + R.T @ r_geo[:3], ve[0] + R.T @ r_geo[3:]])
        # the prior is defined on the heliocentric ecliptic state (its elements are ecliptic elements), then rotated with the state
        return (Kepler(ref.MU_SUN, kepler_iterations(t_max)), _rotate_state(x_ecl, R), _rotate_factor(_prior_factor(sp, x_ecl, ref.MU_SUN), R),
                ref.MU_SUN)
    raise ValueError(f"unknown dynamics {sp.dynamics!r}")


def _states(scn: Scenario, reg: Registry):
    """Add the epoch state of every spacecraft to the registry; the chains of the trajectory."""
    chains = []
    for i, sp in enumerate(scn.spacecraft):
        segment, x0, factor, _ = _body(body_scenario(scn, i))
        sl = reg.add(Param(f"{sp.name}.state", x0, factor, "state", labels=[f"{sp.name}.{c}" for c in STATE_LABELS], body=sp.name))
        chains.append(Chain(segment, sl.start))
    return chains


def _frame_rotation(scn: Scenario):
    """Rotations (equatorial -> ICRF, ecliptic -> ICRF) of the manoeuvre frames: the parameters are in ICRF axes."""
    return np.eye(3), _icrf_from_ecliptic(scn)


def _symmetric_root(K):
    """A square root S of the symmetric positive semi-definite K (S S^T = K) that stays accurate when K is singular (eigenvalue form)."""
    w, V = np.linalg.eigh(K)
    return V * np.sqrt(np.clip(w, 0.0, None))


def _rtn_noise(reg: Registry, t_imp, chains, caches, t_epoch: float) -> None:
    """Random accelerations given in RTN axes (`AccelerationNoiseSettings.axes = 'rtn'`): their parameters stay velocity changes in ICRF, the
    model's axes, and their prior factor is rotated, interval by interval, from the RTN axes of the body's NOMINAL state at the middle of the
    interval (the state relative to the centre of its chain: the Earth or the Sun; for proximity operations the state relative to the small body,
    and for a handover the heliocentric state before the arrival). For interval j with A_j the rows (R, T, N) and S_j = diag(sigma)
    the 1-sigmas of the velocity change, the factor is blockdiag(A_j^T S_j) [x kron(root(K), I3) for a correlated process], so the covariance of
    intervals i, j is A_i^T S K_ij S A_j: per RTN axis as given. The noise has zero nominal value, so the nominal trajectory does not depend on it."""
    rtn = [p for p in reg if getattr(p, "rtn", None) is not None]
    if not rtn:
        return
    import jax
    import jax.numpy as jnp
    from .information import rtn_axes
    traj = Trajectory(reg.p_nom, reg.scale, t_imp, chains, caches, t_epoch)
    # the nominal states at the middle of every interval of every RTN process, in one compiled call (not one call per interval)
    all_t = np.concatenate([np.asarray(p.rtn[1], float) for p in rtn])
    states = np.asarray(jax.jit(jax.vmap(lambda t: traj.state(t, traj.p_nom)))(jnp.asarray(all_t)))
    at = 0
    for p in rtn:
        body, times, sig, root = p.rtn
        D = np.zeros((3 * len(times), 3 * len(times)))
        ch = chains[body]
        for j, t in enumerate(times):
            xs = states[at + j]
            x = xs[6 * body:6 * body + 6]
            if ch.relative and not (ch.handover and t < float(t_imp[ch.arrive])):            # about the small body
                x = x - xs[6 * ch.base:6 * ch.base + 6]
            D[3 * j:3 * j + 3, 3 * j:3 * j + 3] = np.asarray(rtn_axes(x)).T @ np.diag(sig)
        at += len(times)
        p.factor = D if root is None else D @ np.kron(root, np.eye(3))


def _impulses(scn: Scenario, reg: Registry, chains):
    """Add the manoeuvres and the random accelerations to the registry; returns (chains with their impulses, impulse times).

    Per body the impulses are in time order, as the chain requires."""
    from_eq, from_ecl = _frame_rotation(scn)
    found = {i: [] for i in range(len(chains))}                                # found[body]: (time, first parameter, time-error parameter)

    def put(body, time, j0, jt=None):
        found[body].append((time, j0, jt))

    for m, mn in enumerate(scn.manoeuvres):
        R = from_eq if mn.frame == "equatorial" else from_ecl
        dv = np.asarray(mn.dv_kms, float)
        C = mn.error.sigma_kms ** 2 * np.eye(3)
        if mn.error.sigma_gain and np.linalg.norm(dv) > 0:
            u = dv / np.linalg.norm(dv)
            C = C + (mn.error.sigma_gain * np.linalg.norm(dv)) ** 2 * np.outer(u, u)
        name = scn.spacecraft[mn.body_index].name
        sl = reg.add(Param(f"{name}.manoeuvre[{m}]", R @ dv, np.linalg.cholesky(R @ C @ R.T + 1e-300 * np.eye(3)), "impulse",
                           labels=[f"{name}.manoeuvre[{m}].d{c}" for c in "vx vy vz".split()], body=name))
        jt = None
        if mn.error.sigma_time_s:                                               # the execution time: one parameter, nominal 0 (rule 7)
            jt = reg.add(Param(f"{name}.manoeuvre[{m}].time", np.zeros(1), np.array([mn.error.sigma_time_s]), "epoch",
                               labels=[f"{name}.manoeuvre[{m}].dt"], body=name)).start
        put(mn.body_index, mn.time_days * 86400.0, sl.start, jt)
    for a, an in enumerate(scn.accel_noise):
        dt = an.interval_hours * 3600.0
        t0, t1 = an.start_days * 86400.0, (scn.t_end if an.end_days is None else an.end_days * 86400.0)
        n = int(np.floor((t1 - t0) / dt + 1e-9))
        if n <= 0:
            continue
        times = t0 + (np.arange(n) + 0.5) * dt
        sig = an.sigmas_kms2 * dt                                               # velocity change of one interval, 1-sigma per axis (3,)
        root = None if an.correlation_hours is None else _symmetric_root(        # first-order Gauss-Markov: sigma^2 exp(-|dt| / tau), per axis
            np.exp(-np.abs(times[:, None] - times[None, :]) / (an.correlation_hours * 3600.0)))
        factor = np.tile(sig, n) if root is None else np.kron(root, np.diag(sig))
        name = scn.spacecraft[an.body_index].name
        prm = Param(f"{name}.accel[{a}]", np.zeros(3 * n), factor, "impulse",
                    labels=[f"{name}.accel[{a}][{j}].d{c}" for j in range(n) for c in "vx vy vz".split()], body=name)
        if an.axes == "rtn":                                                     # rotated into ICRF once the nominal trajectory exists (_rtn_noise)
            prm.rtn = (an.body_index, times, sig, root)
        sl = reg.add(prm)
        for j in range(n):
            put(an.body_index, times[j], sl.start + 3 * j)
    out, times_sorted = [], []
    for i, ch in enumerate(chains):
        ordered = sorted(found[i], key=lambda f: f[0])                          # stable: a manoeuvre before an acceleration at the same time
        out.append(Chain(ch.segment, ch.i0, tuple((j0, len(times_sorted) + r) for r, (_, j0, _) in enumerate(ordered)),
                         epochs=tuple((len(times_sorted) + r, jt) for r, (_, _, jt) in enumerate(ordered) if jt is not None)))
        times_sorted += [t for t, _, _ in ordered]                              # the times in the order of the chains: k indexes them
    return out, np.asarray(times_sorted, float)


def _proximity(scn: Scenario, reg: Registry):
    """Proximity operations around a small body: the small body on a heliocentric Kepler arc with an uncertain state, every spacecraft
    relative to it on its own cached arc built by the registered DBE-P back-end (didi's forces: the body's point mass, the Sun, cannonball SRP),
    GM (shared) and the Cr of every spacecraft estimated, manoeuvres as impulses inside the caches. Bodies 0 .. n-1 are the spacecraft
    (heliocentric state = body + relative), body n the small body.

    Registry: the relative epoch state of every spacecraft, then `dynamics` = (GM, Cr of each spacecraft in order), then the small body's state.
    With one spacecraft that is (state, GM, Cr, body), as before. A spacecraft does not act on another, nor on the body (no back-reaction), so
    each cache depends on its own state, GM, its own Cr, its own impulses and the body's state only.

    The windows and the visibility of the ground tracking come from the nominal motion of these chains (`gogo.core.nominal`)."""
    from .. import proximity as prox
    sb, n = scn.small_body, len(scn.spacecraft)
    R = _icrf_from_ecliptic(scn)
    views = [prox.asteroid_view(sb, sp) for sp in scn.spacecraft]               # the proximity description is in ecliptic axes
    asts = [prox.icrf_view(v, R) for v in views]                                 # its states in ICRF, for the model and the force
    ast0, ast0_ecl = asts[0], views[0]
    xa = prox.body_state(ast0)
    s_rel = []
    for sp, v, ast in zip(scn.spacecraft, views, asts):
        S_rel = _rotate_factor(prox._factor(v.rel_covariance, v.rel_elements_sigma, v.rel_position_sigma_km, v.rel_velocity_sigma_kms,
                                            prox.relative_state(v), ast.gm_km3s2), R)
        s_rel.append(reg.add(Param(f"{sp.name}.state", prox.relative_state(ast), S_rel, "state",
                                   labels=[f"{sp.name}.{c}" for c in STATE_LABELS], body=sp.name)))
    theta = np.array([ast0.gm_km3s2] + [a.cr for a in asts])
    labels = ["GM", "Cr"] if n == 1 else ["GM"] + [f"{sp.name}.Cr" for sp in scn.spacecraft]
    s_dyn = reg.add(Param("dynamics", theta, np.array([ast0.gm_rel_sigma * ast0.gm_km3s2] + [a.cr_sigma for a in asts]), "dynamic", labels=labels))
    S_ast = _rotate_factor(prox._factor(ast0_ecl.covariance, ast0_ecl.elements_sigma, ast0_ecl.position_sigma_km, ast0_ecl.velocity_sigma_kms,
                                        prox.body_state(ast0_ecl), ref.MU_SUN), R)
    s_ast = reg.add(Param(f"{sb.name}.state", xa, S_ast, "state", labels=[f"{sb.name}.{c}" for c in STATE_LABELS], body=sb.name))
    plain = [Chain(None, s.start) for s in s_rel] + [Chain(Kepler(ref.MU_SUN, kepler_iterations(scn.t_end + 3 * DAY)), s_ast.start)]
    chains, t_imp = _impulses(scn, reg, plain)
    p_nom = reg.p_nom
    out, caches = [], []
    for i, (ast, s) in enumerate(zip(asts, s_rel)):
        xr = prox.relative_state(ast)
        imp = chains[i].impulses                                                                # (first parameter, index into t_imp), in time order
        mt = np.array([t_imp[k] for _, k in imp])
        dv = np.array([p_nom[j0:j0 + 3] for j0, _ in imp]).reshape(-1, 3)
        h = ast.step_s if ast.step_s else A.nominal_step(xr[:3], xr[3:], ast.gm_km3s2, ast.step_factor)
        h = A.grid_step(np.diff(np.concatenate([[0.0], mt, [scn.t_end]])), h)                  # the impulses on the grid
        eps = dict(chains[i].epochs)                                                            # impulses whose time is a parameter
        te = tuple(r for r, (_, k) in enumerate(imp) if k in eps)
        caches.append(_proximity_builder()(xr, xa, ast.gm_km3s2, ast.cr, ast.area_to_mass_m2kg, mt, dv, scn.t_end, h,
                                           seconds_past_j2000(scn.start_epoch), name=sb.name, time_errors=te))   # depends on the body's state too
        cols = (tuple(range(s.start, s.start + 6)) + (s_dyn.start, s_dyn.start + 1 + i) + tuple(j for j0, _ in imp for j in range(j0, j0 + 3))
                + tuple(eps[imp[r][1]] for r in te) + tuple(range(s_ast.start, s_ast.start + 6)))
        out.append(Chain(None, s.start, base=n, cache=i, cols=cols))
    return out + [chains[n]], t_imp, tuple(caches)


def _proximity_builder():
    """The registered builder of the cached relative arc (gogo registers didi's, `gogo.backends.didi_proximity`): the core has no integrator."""
    build = backend.proximity_cache()
    if build is None:
        raise RuntimeError("no proximity builder is registered: import gogo (it registers gogo.backends.didi_proximity)")
    return build


def _handover_bodies(scn: Scenario, reg: Registry, x_h, factor, arrival_s: float):
    """(chains, impulse times, caches) of a spacecraft that cruises on a heliocentric Kepler arc from the epoch state `x_h` (prior factor `factor`:
    (position, velocity) sigmas or a 6 x 6 root), may make manoeuvres on the way, and **arrives** at the small body of the scenario at the epoch
    `arrival_s` [s], where proximity operations begin; manoeuvres after the arrival are made in the proximity arc. See `Handover`."""
    from .. import proximity as prox
    if scn.small_body is None:
        raise ValueError("a handover needs a proximity scenario (`small_body=`)")
    sp, sb = scn.spacecraft[0], scn.small_body
    ast_ecl = prox.asteroid_view(sb, sp)
    R = _icrf_from_ecliptic(scn)
    ast = prox.icrf_view(ast_ecl, R)
    xa = prox.body_state(ast)
    x_h = np.asarray(x_h, float)                                               # ICRF, like everything in the model
    ps = np.asarray(factor, float)
    factor = np.concatenate([np.full(3, ps[0]), np.full(3, ps[1])]) if ps.shape == (2,) else ps
    theta = np.array([ast.gm_km3s2, ast.cr])
    S_ast = _rotate_factor(prox._factor(ast_ecl.covariance, ast_ecl.elements_sigma, ast_ecl.position_sigma_km, ast_ecl.velocity_sigma_kms,
                                        prox.body_state(ast_ecl), ref.MU_SUN), R)
    n_it = kepler_iterations(scn.t_end + 3 * DAY)
    seg = Kepler(ref.MU_SUN, n_it)
    s_h = reg.add(Param(f"{sp.name}.state", x_h, factor, "state", labels=[f"{sp.name}.{c}" for c in STATE_LABELS], body=sp.name))
    s_dyn = reg.add(Param("dynamics", theta, np.array([ast.gm_rel_sigma * ast.gm_km3s2, ast.cr_sigma]), "dynamic", labels=["GM", "Cr"]))
    s_ast = reg.add(Param(f"{sb.name}.state", xa, S_ast, "state", labels=[f"{sb.name}.{c}" for c in STATE_LABELS], body=sb.name))
    chains, t_all = _impulses(scn, reg, [Chain(None, s_h.start), Chain(seg, s_ast.start)])
    imp = chains[0].impulses
    times = [t_all[k] for _, k in imp]
    if any(abs(t - arrival_s) < 1e-6 for t in times):
        raise ValueError("a manoeuvre at the very epoch of the arrival is ambiguous: put it a little before (cruise) or after (proximity)")
    pre = tuple((j0, k + 1) for (j0, k), t in zip(imp, times) if t < arrival_s)           # impulses of the heliocentric part; t_imp[0] is the arrival
    post = [(j0, t) for (j0, _), t in zip(imp, times) if t > arrival_s]                    # impulses inside the proximity arc
    eps = dict(chains[0].epochs)                                                           # impulses whose time is a parameter (DBE-P rule 7)
    pre_epochs = tuple((k + 1, eps[k]) for (_, k), t in zip(imp, times) if t < arrival_s and k in eps)
    post_k = [k for (_, k), t in zip(imp, times) if t > arrival_s]
    te = tuple(r for r, k in enumerate(post_k) if k in eps)
    mt = np.array([t for _, t in post])
    dv = np.array([reg.p_nom[j0:j0 + 3] for j0, _ in post]).reshape(-1, 3)
    # nominal state at the arrival: the heliocentric arc through the manoeuvres before it, minus the body
    x, tp = jnp.asarray(x_h), 0.0
    for j0, k in pre:
        tk = float(t_all[k - 1])
        x = seg.propagate(x, tk - tp).at[3:].add(jnp.asarray(reg.p_nom[j0:j0 + 3]))
        tp = tk
    xa_arr = np.asarray(seg.propagate(jnp.asarray(xa), arrival_s))                                    # the body at the arrival
    xr0 = np.asarray(seg.propagate(x, arrival_s - tp)) - xa_arr                                        # relative state at the arrival
    h0 = ast.step_s if ast.step_s else A.nominal_step(xr0[:3], xr0[3:], ast.gm_km3s2, ast.step_factor)
    h = A.grid_step(np.diff(np.concatenate([[arrival_s], mt, [scn.t_end]])), h0)
    cols = (s_dyn.start, s_dyn.start + 1) + tuple(j for j0, _ in post for j in range(j0, j0 + 3)) + tuple(eps[post_k[r]] for r in te)
    cache = _proximity_builder()(xr0, xa_arr, ast.gm_km3s2, ast.cr, ast.area_to_mass_m2kg, mt, dv, scn.t_end, h,   # its last 6 columns are
                                 seconds_past_j2000(scn.start_epoch), t_start=arrival_s, name=sb.name,            # the body's state at the arrival
                                 time_errors=te)
    return ([Chain(seg, s_h.start, impulses=pre, base=1, cache=0, cols=cols, arrive=0, base_cols=True, epochs=pre_epochs), chains[1]],
            np.concatenate([[arrival_s], np.asarray(t_all, float)]), (cache,))


def arrival_bodies(x_helio, prior_sigma, arrival_s: float):
    """Bodies of a spacecraft that cruises on a heliocentric Kepler arc and **arrives** at the small body of a proximity scenario at the
    epoch `arrival_s` [s], where proximity operations begin (a handover: the state relative to the small body at the arrival, and its
    sensitivity to the heliocentric epoch state and to everything else, are the start of the cached arc).

    `x_helio`: heliocentric ecliptic state of the spacecraft at the scenario epoch [km, km/s]; `prior_sigma`: (position, velocity) 1-sigma or
    a 6 x 6 prior factor in the same axes (both rotated to the model's ICRF axes here). The scenario supplies the small body (state, prior, GM, SRP), the manoeuvres (before the arrival they are made in the
    heliocentric arc, after it in the proximity arc) and the integration settings; its own relative epoch state is not used. Pass the result as
    `bodies=` to `compile_model`. The patch epoch is fixed at its nominal value (the arrival does not move with the estimated state)."""
    def bodies(scn, reg):
        R = _icrf_from_ecliptic(scn)
        ps = np.asarray(prior_sigma, float)
        factor = ps if ps.shape == (2,) else _rotate_factor(ps, R)
        return _handover_bodies(scn, reg, _rotate_state(x_helio, R), factor, arrival_s)
    return bodies


@dataclass(frozen=True)
class Handover:
    """The arrival at a small body, as `Scenario.chain` (the interface sets it for a trajectory with a `Patch` from a heliocentric Kepler arc to a
    proximity arc): at the epoch `arrival_s` [s] the heliocentric state of the spacecraft (the scenario's own, a Kepler arc with its manoeuvres)
    becomes a state relative to the scenario's small body, and the motion goes on as proximity operations. Hashable, so the nominal geometry of the
    scenario is cached. A callable `(scenario, registry) -> (chains, impulse times, caches)`, as `Patches`."""
    arrival_s: float
    handover = True

    def __call__(self, scn: Scenario, reg: Registry):
        _, x0, factor, _ = _body(body_scenario(scn, 0))
        return _handover_bodies(scn, reg, x0, factor, self.arrival_s)


def _flyby(scn: Scenario, reg: Registry):
    """The patched-conic flyby as a chain: heliocentric Kepler arc, patch at the entry epoch, planetocentric hyperbola, patch at the exit
    epoch, heliocentric Kepler arc. The design (`gogo.flyby.design`) gives the epoch state and the patch epochs; manoeuvres and random
    accelerations are impulses in whichever arc they fall (the new capability of the core engine)."""
    from .. import flyby as fb
    d = fb.design(scn)
    sp = scn.spacecraft[0]
    n_it = max(kepler_iterations(scn.t_end + 3 * DAY), 12)
    R = _icrf_from_ecliptic(scn)
    factor = _rotate_factor(_prior_factor(sp, d.p0, ref.MU_SUN), R)                       # the design is heliocentric ecliptic: rotated here
    sl = reg.add(Param(f"{sp.name}.state", _rotate_state(d.p0, R), factor, "state", labels=[f"{sp.name}.{c}" for c in STATE_LABELS], body=sp.name))
    chains, t_imp = _impulses(scn, reg, [Chain(None, sl.start)])
    imp, t_imp = chains[0].impulses, np.asarray(t_imp, float)
    seg_h = Kepler(ref.MU_SUN, n_it)
    seg_p = Planetocentric(d.mu_planet, n_it, d.planet.name, epoch=seconds_past_j2000(scn.start_epoch))
    items = [(t_imp[k], 1, j0, k) for j0, k in imp]
    t_all = list(t_imp) + [d.t_in, d.t_out]
    items += [(d.t_in, 0, None, len(t_imp)), (d.t_out, 2, None, len(t_imp) + 1)]
    items.sort(key=lambda it: (it[0], it[1]))                                         # on a tie: entry patch, impulse, exit patch
    bounds = tuple((j0, k) for _, _, j0, k in items)
    segments, cur = [seg_h], seg_h
    for _, kind, _, _ in items:
        if kind == 0:
            cur = seg_p
        elif kind == 2:
            cur = seg_h
        segments.append(cur)
    return ([Chain(seg_h, sl.start, impulses=imp, bounds=bounds, segments=tuple(segments), epochs=chains[0].epochs)], np.asarray(t_all, float),
            ())


@dataclass(frozen=True)
class Patches:
    """The patches of a chain that changes its central body (set as `Scenario.chain` by the interface): at the epochs `times` [s], in time order, the
    motion goes from heliocentric to planetocentric about `planets[k]` (a name of `settings.PLANETS`; its motion is the scenario environment's)
    or back. `into[k]` says which: True when patch k enters the planetocentric arc named `names[k]`, False when it leaves it.

    A callable `(scenario, registry) -> (chains, impulse times, caches)`, the form that `compile_model` takes as `bodies=`: the epoch state is the one
    of the scenario's spacecraft (a heliocentric Kepler arc), its manoeuvres and random accelerations are impulses in whichever arc they fall,
    and the planetocentric arcs are hyperbolas about the planets; the patch epochs are fixed at their nominal values."""
    names: tuple
    times: tuple
    planets: tuple
    into: tuple

    def __call__(self, scn: Scenario, reg: Registry):
        from .. import flyby as fb
        sp = scn.spacecraft[0]
        segment, x0, factor, _ = _body(body_scenario(scn, 0))
        n_it = max(segment.n_iter, 12)
        sl = reg.add(Param(f"{sp.name}.state", x0, factor, "state", labels=[f"{sp.name}.{c}" for c in STATE_LABELS], body=sp.name))
        chains, t_imp = _impulses(scn, reg, [Chain(None, sl.start)])
        imp, t_imp = chains[0].impulses, np.asarray(t_imp, float)
        seg_h = Kepler(ref.MU_SUN, n_it)
        after = []                                                            # the segment after each patch
        for planet, into in zip(self.planets, self.into):
            if into:
                po, mu_p, _, _ = fb.planet_orbit(scn, planet)
                after.append(Planetocentric(mu_p, n_it, po.name, epoch=seconds_past_j2000(scn.start_epoch)))
            else:
                after.append(seg_h)
        items = [(t_imp[k], 1, j0, k) for j0, k in imp]
        t_all = list(t_imp)
        for m, (t, into) in enumerate(zip(self.times, self.into)):
            items.append((t, 0 if into else 2, None, len(t_all)))
            t_all.append(float(t))
        patch_of = {k: m for m, k in enumerate(range(len(t_imp), len(t_all)))}
        items.sort(key=lambda it: (it[0], it[1]))                             # on a tie: entry patches, impulses, exit patches
        bounds = tuple((j0, k) for _, _, j0, k in items)
        segments, cur = [seg_h], seg_h
        for _, kind, _, k in items:
            if kind != 1:
                cur = after[patch_of[k]]
            segments.append(cur)
        chain = Chain(seg_h, sl.start, impulses=imp, bounds=bounds, segments=tuple(segments), epochs=chains[0].epochs)
        self._check_hyperbolic(scn, reg, chain, np.asarray(t_all, float), after)
        return [chain], np.asarray(t_all, float), ()

    def _check_hyperbolic(self, scn, reg, chain, t_all, after):
        """The nominal state at every entry patch must be hyperbolic about its planet (otherwise the patch epoch or the state is wrong)."""
        import jax.numpy as jnp
        traj = Trajectory(reg.p_nom, reg.scale, t_all, [chain], (), seconds_past_j2000(scn.start_epoch))
        for m, (name, t, into) in enumerate(zip(self.names, self.times, self.into)):
            if not into:
                continue
            seg = after[m]
            x = np.asarray(traj.state(jnp.asarray(t + 1e-6), traj.p_nom)) - np.asarray(seg.offset(jnp.asarray(t + 1e-6)))
            r, v = np.linalg.norm(x[:3]), np.linalg.norm(x[3:])
            if v * v / 2 - seg.mu / r <= 0.0:
                raise ValueError(f"patch {name!r}: at day {t / DAY:.3f} the spacecraft is {r:,.0f} km from the planet and bound to it (v = {v:.3f} km/s, "
                                 f"escape speed {np.sqrt(2 * seg.mu / r):.3f} km/s): the epoch of the patch or the state is not that of a flyby")


def _bodies(scn: Scenario, reg: Registry):
    """(chains, impulse times, cached arcs) of the scenario; the registry receives the parameters (states, dynamics, impulses)."""
    if scn.chain is not None:
        return scn.chain(scn, reg)
    if scn.small_body is not None:
        return _proximity(scn, reg)
    if scn.flyby is not None:
        return _flyby(scn, reg)
    chains, t_imp = _impulses(scn, reg, _states(scn, reg))
    return chains, t_imp, ()


def _landmarks(scn: Scenario, reg: Registry):
    """(positions (L, 3) [km] in BODY:MOON or None, (first parameter of the landmark offsets or -1, of the Moon's orientation offsets or -1)):
    the landmarks of a lunar orbiter (G5) and the parameters their observations depend on, added to the registry when they are estimated."""
    if not scn.landmarks:
        return None, (-1, -1)
    pos = np.array([[l.radius_km * np.cos(np.radians(l.lat_deg)) * np.cos(np.radians(l.lon_deg)),
                     l.radius_km * np.cos(np.radians(l.lat_deg)) * np.sin(np.radians(l.lon_deg)),
                     l.radius_km * np.sin(np.radians(l.lat_deg))] for l in scn.landmarks])
    j_lm = j_or = -1
    if any(l.sigma_km > 0 for l in scn.landmarks):
        j_lm = reg.add(Param("landmarks", np.zeros(3 * len(scn.landmarks)), np.repeat([l.sigma_km for l in scn.landmarks], 3), "landmark",
                             labels=[f"{l.name}.d{c}" for l in scn.landmarks for c in "xyz"])).start
    mo = scn.moon_orientation
    if mo is not None and np.any(mo.sigmas_rad > 0):
        j_or = reg.add(Param("moon.orientation", np.zeros(3), mo.sigmas_rad, "orientation", labels=["moon.W0", "moon.ra0", "moon.dec0"])).start
    return pos, (j_lm, j_or)


def compile_trajectory(scn: Scenario) -> Compiled:
    """Trajectory (one chain per spacecraft) and registry (the epoch state of every spacecraft, in the order of `scn.spacecraft`)."""
    _refuse(scn)
    reg = Registry()
    chains, t_imp, caches = _bodies(scn, reg)
    _rtn_noise(reg, t_imp, chains, caches, seconds_past_j2000(scn.start_epoch))
    return Compiled(Trajectory(reg.p_nom, reg.scale, t_imp, chains, caches, seconds_past_j2000(scn.start_epoch)), reg)


def compile_model(scn: Scenario, events=None, bodies=None):
    """The whole model of a scenario: trajectory, registry (states, then the shared biases), geometry, and the sources of data.

    Returns `(Model, Sources)`; see `gogo.core.information` for what is computed from them. `events`: the reference events, when the caller has
    built them already. `bodies`: a function (scenario, registry) -> (chains, impulse times, caches) that replaces the bodies of the scenario,
    for trajectories that settings cannot describe yet (`arrival_bodies`)."""
    from .geometry import Geometry
    from .information import Model
    from .sources import compile_sources
    _refuse(scn)
    reg = Registry()
    chains, t_imp, caches = (bodies or _bodies)(scn, reg)
    _rtn_noise(reg, t_imp, chains, caches, seconds_past_j2000(scn.start_epoch))
    sources, sigmas = compile_sources(scn, events)
    bias_base, bias_dim = -1, 0
    if sigmas:
        bias_dim = max(o.dim for o in O.observables() if o.name in ("range", "doppler"))
        bias_base = reg.n
        reg.add(Param("shared_bias", np.zeros(len(sigmas) * bias_dim), np.repeat(sigmas, bias_dim), "bias",
                      labels=[f"shared_bias[{g}].{c}" for g in range(len(sigmas)) for c in range(bias_dim)]))
    landmarks, lm = _landmarks(scn, reg)
    dyn = scn.spacecraft[0].dynamics
    heliocentric = scn.flyby is not None or dyn in ("kepler", "proximity")
    kind = "kepler" if heliocentric else dyn                                     # 'lunar': the Earth moves about the Moon-centred origin
    planet = next((sg.planet for sg in (chains[0].segments or ()) if isinstance(sg, Planetocentric)), None)
    t_epoch = seconds_past_j2000(scn.start_epoch)
    geom = Geometry([np.radians(s.lat_deg) for s in scn.stations], [np.radians(s.lon_deg) for s in scn.stations],
                    [s.radius_km for s in scn.stations], env=backend.environment(), t_epoch=t_epoch, kind=kind,
                    planet=planet, landmarks=landmarks, lm=lm)
    traj = Trajectory(reg.p_nom, reg.scale, t_imp, chains, caches, seconds_past_j2000(scn.start_epoch))
    return Model(traj, geom, reg, bias_base, bias_dim), sources
