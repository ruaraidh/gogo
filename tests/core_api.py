"""Test adapter: the vocabulary of the removed engine (the removed `gogo.fast`: model, passes, knowledge_at, ...) over `gogo.core`, so that the physics
checks written against it (engine against the independent reference solver, analytic partials, finite differences) run unchanged on the engine
that replaced it. `passes` is a view of the core `Sources` with the arrays of the passes as attributes and `_replace`."""
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp

from gogo.core import analysis as CA, information as I, observables as O
from gogo.core.compile import compile_model
from gogo.core.information import NQ

_CACHE: dict = {}


def _to_ecliptic(model):
    """The removed engine worked in heliocentric ecliptic axes, as the reference solver still does. The core computes in ICRF axes (parameters
    included); this is the rotation r_ecl = M r_icrf of its state-like outputs for a heliocentric model, or None for other models."""
    g = model.geometry
    if g.kind != "kepler":
        return None
    from gogo import frames
    return frames.obliquity_matrix(np.radians(frames.OBLIQUITY_J2000_DEG))


def param_rotation(model):
    """(n, n) matrix B with p_model = B p_ecl: the core's parameters are in ICRF axes, the reference solver's and the removed engine's (and the
    independent oracles of the tests) in heliocentric ecliptic axes for a heliocentric model. Epoch states (6) and impulses (3 per impulse) are
    rotated; biases and dynamic parameters are not. Identity for other models. A sensitivity to the model's parameters, G, is G B with respect
    to the ecliptic ones."""
    return param_rotation_of(model.registry, _to_ecliptic(model))


def param_rotation_of(registry, M):
    """`param_rotation` from a registry and the rotation M (r_ecl = M r_icrf, or None)."""
    n = registry.n
    if M is None:
        return np.eye(n)
    R = np.asarray(M).T                                                                      # r_icrf = R r_ecl
    B = np.eye(n)
    for prm, sl in zip(registry, registry.slices.values()):
        if prm.kind == "state":
            for k in range(sl.start, sl.stop, 3):
                B[k:k + 3, k:k + 3] = R
        elif prm.kind == "impulse":
            for k in range(sl.start, sl.stop, 3):
                B[k:k + 3, k:k + 3] = R
    return B


def _rows(M, x):
    """x (..., 3 k) with every 3-block rotated by M."""
    if M is None:
        return x
    sh = x.shape
    return (x.reshape(sh[:-1] + (-1, 3)) @ M.T).reshape(sh)


def _compiled(scn):
    try:
        key = hash(scn), scn
    except TypeError:
        key = id(scn)
    k = id(scn) if not isinstance(key, tuple) else key[0]
    if k not in _CACHE or (isinstance(key, tuple) and _CACHE[k][0] != scn):
        _CACHE[k] = (scn, compile_model(scn))
    return _CACHE[k][1]


class Passes:
    """View of `Sources`: `.a .b .w ...` are the arrays of its pass table; `_replace(**fields)` returns a changed copy."""

    def __init__(self, src):
        self.src = src

    @property
    def passes(self):
        return self.src.passes

    def __getattr__(self, name):
        if name in self.src.passes._fields:
            return getattr(self.src.passes, name)
        raise AttributeError(name)

    @property
    def events(self):
        return self.src.events

    def _replace(self, **kw):
        ev = {k: kw.pop(k) for k in ("events",) if k in kw}
        return Passes(self.src._replace(passes=self.src.passes._replace(**kw), **ev))


def _src(p):
    return p.src if isinstance(p, Passes) else p


def model_from_scenario(scn):
    return _compiled(scn)[0]


def passes_from_scenario(scn):
    return Passes(_compiled(scn)[1])


def passes_from_reference(passes, events=()):
    from gogo.core.sources import sources_from_reference
    return Passes(sources_from_reference(list(passes), list(events))[0])


def make_passes(station, obs, a, b, w, sb2, station2=None, body=None, body2=None, prof=None, grp=None):
    """A `Passes` view from arrays (the old `Passes(...)` constructor)."""
    from gogo.core.sources import PassTable, Sources
    K = len(station)
    z = jnp.zeros(K, jnp.int32)
    st2 = jnp.asarray(station) if station2 is None else station2
    bd = z if body is None else body
    t = PassTable(station=station, station2=st2, body=bd, body2=bd if body2 is None else body2, obs=obs, a=a, b=b, w=w, sb2=sb2,
                  prof=jnp.ones((K, 2)) if prof is None else prof, grp=jnp.full(K, -1, jnp.int32) if grp is None else grp,
                  latency=jnp.zeros(K), batch=jnp.zeros(K, bool))
    return Passes(Sources(t, None))


def make_events(station, station2, obs, t, w, body=None, body2=None):
    from gogo.core.sources import EventTable
    K = len(station)
    bd = jnp.zeros(K, jnp.int32) if body is None else body
    return EventTable(station=station, station2=station2, body=bd, body2=bd if body2 is None else body2, obs=obs, t=t, w=w, latency=jnp.zeros(K))


def pass_information_matrix(model, station, station2, obs, a, b, b_eff, w, sb2, prof, nq=NQ, body=0, body2=0, grp=-1):
    R = I._pass_rows(model, model.trajectory.arcs(), station, station2, body, body2, grp, obs, a, b, b_eff, w, sb2, prof, nq)
    return R.T @ R


def knowledge_at(model, passes, t, nq=NQ):
    s = CA.sigma_at(model, _src(passes), t, nq)
    return s[0], s[1]


def knowledge_rtn_at(model, passes, t, nq=NQ):
    return CA.sigma_at(model, _src(passes), t, nq)[2:]


def state_covariance_at(model, passes, t, nq=NQ):
    return I.state_covariance(model, _src(passes), t, nq)


def parameter_covariance_at(model, passes, t, nq=NQ):
    return I.parameter_covariance(model, _src(passes), t, nq)


def information_at(model, passes, t, nq=NQ):
    return I.information(model, _src(passes), t, nq)


def _evo(model, passes, t_grid, nq, max_active):
    src = _src(passes)
    t_grid = jnp.asarray(t_grid, float)
    ma = I.max_concurrent(src.passes) if max_active is None else max_active
    P = I._evolution_cov(model, src, t_grid, nq, ma)
    x = I.nominal_states(model, t_grid)
    return P, x, I._sigmas_all(model, P, x, t_grid)


def evolution_all(model, passes, t_grid, nq=NQ, max_active=None):
    return tuple(_evo(model, passes, t_grid, nq, max_active)[2])


def evolution(model, passes, t_grid, nq=NQ, max_active=None):
    a = evolution_all(model, passes, t_grid, nq, max_active)
    return a[0], a[1]


def evolution_covariance(model, passes, t_grid, nq=NQ, max_active=None):
    P, x, _ = _evo(model, passes, t_grid, nq, max_active)
    return P, x


def nominal_states(model, t_grid):
    return _rows(_to_ecliptic(model), I.nominal_states(model, t_grid))


def sensitivities(model, passes, t, metric="total", nq=NQ):
    g = CA.schedule_gradients(model, _src(passes), t, metric, nq)
    out = {"a": g["start"], "b": g["end"], "w": g["weight"], **g}
    if "event_weight" in g:
        out.update(ev_w=g["event_weight"], ev_t=g["event_time"])
    src = _src(passes)
    f = lambda pr: CA.metric_value(CA._sigma_at(model, src._replace(passes=src.passes._replace(prof=pr)), jnp.asarray(t, float), nq), metric)
    out["prof"] = jax.grad(f)(src.passes.prof)
    return out


def spacecraft_state(model, t, p):
    return _rows(_to_ecliptic(model), model.trajectory.state(t, p))


def sensitivity(model, t, station, station2, obs, body=0, body2=0, grp=-1):
    return I.sensitivity(model, model.trajectory.arcs(), t, station, station2, obs, body, body2, grp)


def scaled(M, scale):
    return M * scale if scale.ndim == 1 else M @ scale


def earth_centre_state(model, t):
    M = _to_ecliptic(model)
    r, v = model.geometry.earth_centre(t)
    return (r, v) if M is None else (M @ r, M @ v)


def rtn_axes(model, t):
    return I.rtn_axes(spacecraft_state(model, t, model.p_nom)[:6])


def manoeuvre_list(scn):
    """[(body index, time [s], nominal dv (3,), prior covariance (3, 3))] of the manoeuvres and random-acceleration intervals of a scenario, in
    the order of the parameters (by body, then time), in the axes of the model (ecliptic for dynamics 'kepler', equatorial otherwise)."""
    from gogo.core.dynamics import ecliptic_from_equatorial
    out = []
    M = np.asarray(ecliptic_from_equatorial(np.radians(scn.earth.obliquity_deg)))
    kepler = scn.spacecraft[0].dynamics == "kepler"
    for mn in scn.manoeuvres:
        dv = np.asarray(mn.dv_kms, float)
        C = mn.error.sigma_kms ** 2 * np.eye(3)
        if mn.error.sigma_gain and np.linalg.norm(dv) > 0:
            u = dv / np.linalg.norm(dv)
            C = C + (mn.error.sigma_gain * np.linalg.norm(dv)) ** 2 * np.outer(u, u)
        if mn.frame == "equatorial":
            R = M if kepler else np.eye(3)
        else:
            R = np.eye(3) if kepler else M.T
        out.append((mn.body_index, mn.time_days * 86400.0, R @ dv, R @ C @ R.T))
    for an in scn.accel_noise:
        dt = an.interval_hours * 3600.0
        t0, t1 = an.start_days * 86400.0, (scn.t_end if an.end_days is None else an.end_days * 86400.0)
        for j in range(int(np.floor((t1 - t0) / dt + 1e-9))):
            out.append((an.body_index, t0 + (j + 0.5) * dt, np.zeros(3), (an.sigma_kms2 * dt) ** 2 * np.eye(3)))
    return sorted(out, key=lambda m: (m[0], m[1]))


def with_p_nom(model, p):
    return model.with_nominal(p)


def bplane_of_parameters(model, p, t_ref):
    """(B.T, B.R, time of periapsis) of the trajectory with the epoch parameters `p` (differentiable)."""
    from gogo.core.bplane import _b_of_state, _flyby_segment
    m = model.with_nominal(p)
    x, _ = m.trajectory.at(m.trajectory.arcs(), t_ref)
    return _b_of_state(x, _flyby_segment(m.trajectory), t_ref)


def link_context(model, t, station, station2):
    M = _to_ecliptic(model)
    ctx = model.geometry.link_context(t, station, station2)
    return ctx if M is None else O.LinkContext(*(M @ a for a in ctx))


def max_concurrent(passes):
    from gogo.core.sources import max_concurrent as mc
    return mc(_src(passes).passes)


class _Analysis:
    """`gogo.core.analysis` with the `Passes` view accepted where it takes `Sources`."""

    def __getattr__(self, name):
        fn = getattr(CA, name)
        if not callable(fn):
            return fn

        def call(*a, **k):
            a = tuple(_src(x) if isinstance(x, Passes) else x for x in a)
            return fn(*a, **k)
        return call


A = _Analysis()


# namespaces with the names the tests used
eng = SimpleNamespace(model_from_scenario=model_from_scenario, passes_from_scenario=passes_from_scenario, knowledge_at=knowledge_at,
                       knowledge_rtn_at=knowledge_rtn_at, state_covariance_at=state_covariance_at, parameter_covariance_at=parameter_covariance_at,
                       information_at=information_at, evolution=evolution, evolution_all=evolution_all, evolution_covariance=evolution_covariance,
                       nominal_states=nominal_states, sensitivities=sensitivities, register=O.register, Observable=O.Observable,
                       passes_from_reference=passes_from_reference, Passes=make_passes, Events=make_events)
from gogo.core.geometry import station_state  # noqa: E402
from gogo.core.dynamics import ecliptic_from_equatorial  # noqa: E402

E = SimpleNamespace(link_context=link_context, with_p_nom=with_p_nom, bplane_of_parameters=bplane_of_parameters, pass_information_matrix=pass_information_matrix, earth_centre_state=earth_centre_state, OBS_RANGE=0, OBS_DOPPLER=1, rtn_axes=rtn_axes, manoeuvre_list=manoeuvre_list, station_state=station_state, ecliptic_from_equatorial=ecliptic_from_equatorial, spacecraft_state=spacecraft_state, sensitivity=sensitivity, scaled=scaled, max_concurrent=max_concurrent,
                    knowledge_at=knowledge_at, knowledge_rtn_at=knowledge_rtn_at, state_covariance_at=state_covariance_at,
                    parameter_covariance_at=parameter_covariance_at, evolution_covariance=evolution_covariance, nominal_states=nominal_states,
                    model_from_scenario=model_from_scenario, passes_from_scenario=passes_from_scenario, Passes=Passes)
eng.engine = E
