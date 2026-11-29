"""gogo's analytic segments as DBE-P back-ends (design/dbep-migration.md, step G0).

    seg = Kepler(mu=398600.4418, n_iter=kepler_iterations(86400.0))
    backend = analytic_backend(seg, "EARTH")                                           # native: r, v relative to EARTH, ICRF axes
    res = backend.step(z, {"dv": dv}, t, dt, {})                                       # res.J["z"], res.J["u"]["dv"], res.J["t"], res.J["dt"]
    res.dense(t_obs, partials=True)                                                    # exact: the arc is evaluated at every epoch

    helio = analytic_backend(Planetocentric(mu_venus, n_it, venus_el), "VENUS", state=want_sun, ephemeris=GogoEnvironment({"VENUS": venus_el}, t_ref))

One generic back-end, `SegmentBackend`, wraps any segment of `gogo.core.trajectory` (`Cruise`, `Kepler`, `KeplerJ2`, `Planetocentric`): anything
with `propagate(x, dt)`. The map of a step is "impulse `dv` at the start, then `propagate` over `dt`", the same as an arc of gogo's chain, and every
Jacobian block comes from `jax.jacfwd` of it.

Conventions (DBE-P orbital/1):
  * state `r` [km], `v` [km/s] relative to the native `centre`, ICRF axes. gogo's equatorial axes (J2000 mean equator) are declared as ICRF (they
    differ by the frame bias, about 0.1 microradian). Two-body motion does not depend on the axes, so a Cruise, Kepler or Planetocentric segment
    propagates an ICRF state as it is; KeplerJ2 needs its pole along z, which is the equatorial (ICRF) z axis.
  * time `t` in TDB seconds past J2000. The segments are autonomous, so `J["t"]` is zero natively; it is non-zero once a moving centre is
    converted (`dbep.Converted`, through `GogoEnvironment`).
  * control `dv` (3,) km/s, ICRF (declared: `Control.frame`, DBE-P 0.7), applied at the start of the step. gogo's impulses are inertial
    (equatorial or ecliptic axes, rotated to ICRF when the model is built).
  * parameter `gm:<CENTRE>` [km^3/s^2] when the segment has a `mu`; differentiated only if asked (`differentiate=`), since gogo does not estimate GMs.
  * dense output is exact: the segment is evaluated at each epoch, so there is no interpolation error and `dense` at t + dt equals the step.

Other centres come from `dbep.Converted` with `GogoEnvironment`, gogo's own planet model as a DBE-P environment (DBE-P 0.9, section 8.7: Kepler
elements in ecliptic axes, rotated to ICRF here). gogo's heliocentric frame is centred on the Sun, so the environment hangs the Sun at the
solar-system barycentre; that is gogo's model today and is stated in its id.
"""
from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

import dbep
from dbep.helpers import TreeEnvironment, quat_z

from ..core.dynamics import earth_state, ecliptic_from_equatorial, planet_state
from ..frames import OBLIQUITY_J2000_DEG

jax.config.update("jax_enable_x64", True)

_UNITS = {"r": "km", "v": "km/s"}
_ICRF_FROM_ECLIPTIC = np.asarray(ecliptic_from_equatorial(np.radians(OBLIQUITY_J2000_DEG))).T       # r_icrf = M r_ecl


class GogoEnvironment(TreeEnvironment):
    """gogo's planet model as a DBE-P environment (DBE-P 0.9, section 8.7): each planet a Kepler orbit about the Sun, elements (a, e, inc, node,
    varpi, lam0, mu_sun) in the ecliptic frame with the mean longitude `lam0` at the epoch `t_ref` [TDB s past J2000] (gogo's elements are referred
    to the scenario start); optionally the Earth, `earth` = (a, e, varpi, lam0, mu_sun) on its ecliptic Kepler orbit, at the same epoch. States
    are rotated to ICRF with the J2000 mean obliquity (or `rotation`, r_icrf = M r_ecl). The Sun is at the SSB: gogo's heliocentric frame is
    Sun-centred. Axes: ICRF, ECLIPJ2000 and BODY:EARTH, gogo's Earth rotation: about the ICRF z axis at the rate `OMEGA_EARTH`, the angle zero
    at `t_ref` (the stations' longitudes carry the sidereal angle of the start, as `Geometry` always took them)."""

    def __init__(self, planets: dict, t_ref: float = 0.0, rotation=None, earth=None):
        self.planets = {k.upper(): tuple(float(x) for x in v) for k, v in planets.items()}
        self.t_ref = float(t_ref)
        M = _ICRF_FROM_ECLIPTIC if rotation is None else np.asarray(rotation, float).reshape(3, 3)      # numpy: the environment outlives any trace

        def planet(el):
            el = np.asarray(el, float)
            return lambda t: (lambda rv: jnp.concatenate([M @ rv[0], M @ rv[1]]))(planet_state(t - self.t_ref, jnp.asarray(el)))

        segments = {"SUN": ("SSB", lambda t: jnp.zeros(6) + 0.0 * t)}
        segments.update({name: ("SUN", planet(el)) for name, el in self.planets.items()})
        if earth is not None:
            e = tuple(float(x) for x in earth)
            segments["EARTH"] = ("SUN", lambda t: (lambda rv: jnp.concatenate([M @ rv[0], M @ rv[1]]))(earth_state(t - self.t_ref, *e)))
        from ..core.geometry import OMEGA_EARTH
        t0 = self.t_ref
        super().__init__("gogo-kepler-planets", segments, {"EARTH": lambda t, p: quat_z(OMEGA_EARTH * (t - t0))})


@functools.lru_cache(maxsize=64)
def gogo_environment(planet: tuple | None = None, earth: tuple | None = None, t_ref: float = 0.0) -> GogoEnvironment:
    """The `GogoEnvironment` of a scenario (one instance per set of models, so the core's compiled code is shared): the flyby planet `planet`
    (named PLANET), the Earth's orbit `earth`, both referred to `t_ref`. Registered as the core's environment factory (`gogo/__init__.py`)."""
    return GogoEnvironment({"PLANET": planet} if planet is not None else {}, t_ref, earth=earth)


class SegmentBackend:
    """One gogo segment as a DBE-P back-end in its native coordinates (`centre`, ICRF). Requests for other centres: `analytic_backend`."""

    def __init__(self, segment, centre: str, *, state: dbep.StateRequest | None = None, differentiate=()):
        self.segment, self.centre = segment, centre.upper()
        for sr in (state.slices if state else ()):
            if sr.name not in _UNITS:
                raise dbep.DBEPUnsupported(f"no state slice {sr.name!r} (the state is 'r', 'v')")
            if sr.centre and sr.centre != self.centre:
                raise dbep.DBEPUnsupported(f"slice {sr.name!r}: centre {sr.centre!r} requested, the native centre is {self.centre!r} "
                                           "(use analytic_backend with an ephemeris to convert)")
            if sr.axes and sr.axes != "ICRF":
                raise dbep.DBEPUnsupported(f"slice {sr.name!r}: axes {sr.axes!r} not supported (only ICRF)")
            if sr.unit and sr.unit != _UNITS[sr.name]:
                raise dbep.DBEPUnsupported(f"slice {sr.name!r}: unit {sr.unit!r} requested, native is {_UNITS[sr.name]!r}")
        self._gm = f"gm:{self.centre}" if hasattr(segment, "mu") else None
        params = (dbep.Param(self._gm, (), float(segment.mu), "km^3/s^2", self._gm in differentiate),) if self._gm else ()
        unknown = [d for d in differentiate if d not in [q.name for q in params]]
        if unknown:
            raise ValueError(f"cannot differentiate {unknown}: the parameters are {[q.name for q in params]}")
        self._diff = tuple(q.name for q in params if q.differentiated)
        self._d = dbep.Descriptor(
            profile="orbital/1", time=dbep.TimeConvention("TDB", "J2000", "s"),
            state=(dbep.Slice("r", 3, "position", "km", "ICRF", self.centre), dbep.Slice("v", 3, "velocity", "km/s", "ICRF", self.centre)),
            controls=(dbep.Control("dv", (3,), "delta_v", "km/s"),), params=params,
            capabilities=dbep.Capabilities(level=2, dense=True, batch=False, jit=True, reverse=True),
            ephemeris="")
        self._meta = self._d.state_meta()
        self._run = jax.jit(self._flow_and_jac)
        self._run_dense = jax.jit(jax.vmap(self._flow_and_jac, in_axes=(None, None, 0)))
        self._run_dense_states = jax.jit(jax.vmap(self._flow_only, in_axes=(None, None, 0)))

    def describe(self) -> dbep.Descriptor:
        return self._d

    # -- the map: impulse at the start, then the segment over dt
    def _flow(self, inp, fixed):
        p = {**fixed, **inp["p"]}
        seg = dataclasses.replace(self.segment, mu=p[self._gm]) if self._gm else self.segment
        x = inp["z"].at[3:].add(inp["u"]["dv"])
        return seg.propagate(x, inp["dt"]) + 0.0 * inp["t"]                      # autonomous: J["t"] is an explicit zero block

    def _flow_and_jac(self, inp, fixed, dt=None):
        if dt is not None:
            inp = {**inp, "dt": dt}
        g = lambda i: self._flow(i, fixed)
        return g(inp), jax.jacfwd(g)(inp)

    def _flow_only(self, inp, fixed, dt):
        return self._flow({**inp, "dt": dt}, fixed)

    def step(self, z, u, t, dt, p) -> dbep.StepResult:
        f64 = lambda a: jnp.asarray(a, dtype=jnp.float64)
        pp = {q.name: f64(p.get(q.name, q.default)) for q in self._d.params}
        inp = {"z": f64(z), "u": {"dv": f64(u.get("dv", jnp.zeros(3)))}, "t": f64(t), "dt": f64(dt),
               "p": {k: v for k, v in pp.items() if k in self._diff}}
        fixed = {k: v for k, v in pp.items() if k not in self._diff}
        z1, J = self._run(inp, fixed)
        status = jnp.where(jnp.all(jnp.isfinite(z1)), 0, 1 << 5).astype(jnp.int32)

        def dense(t_vec, partials=False):
            tau = jnp.asarray(t_vec, dtype=jnp.float64) - inp["t"]
            if not partials:
                return dbep.DenseResult(z=self._run_dense_states(inp, fixed, tau), meta=self._meta, J=None)
            zs, Js = self._run_dense(inp, fixed, tau)
            return dbep.DenseResult(z=zs, meta=self._meta, J=Js)

        return dbep.StepResult(z=z1, J=J, status=status, meta=self._meta, _dense=dense)


def analytic_backend(segment, centre: str, *, state: dbep.StateRequest | None = None, ephemeris=None, differentiate=()):
    """A back-end that honours `state`: the native one when the request is for `centre` (or empty), else `dbep.Converted` over it with
    `ephemeris` (a `GogoEnvironment`, or any DBE-P environment); a centre it does not have is refused at construction (`DBEPUnsupported`)."""
    native_req = dbep.StateRequest(tuple(dataclasses.replace(s, centre="") for s in state.slices)) if state else None
    native = SegmentBackend(segment, centre, state=native_req, differentiate=differentiate)
    wants_other = state is not None and any(s.centre and s.centre != native.centre for s in state.slices)
    if not wants_other:
        return SegmentBackend(segment, centre, state=state, differentiate=differentiate)
    if ephemeris is None:
        raise dbep.DBEPUnsupported(f"a centre other than {native.centre!r} is requested and no ephemeris is given")
    return dbep.Converted(native, state, ephemeris)


_SUN = dbep.StateRequest((dbep.SliceRequest("r", centre="SUN", axes="ICRF", unit="km"), dbep.SliceRequest("v", centre="SUN", axes="ICRF", unit="km/s")))


def chain_backend(segment):
    """The back-end the core's chain uses for a segment (registered in `gogo/__init__.py`; design/dbep-migration.md step G1b). A planetocentric
    arc is requested heliocentric: `dbep.Converted` over its planet-centred back-end, with the segment's own planet (elements at its `epoch`,
    rotated by its `axes`), so every arc of a chain shares one state (heliocentric, ICRF) and the patches need no frame arithmetic in gogo. The
    other segments are used in their native coordinates."""
    from ..core.trajectory import Planetocentric
    if not isinstance(segment, Planetocentric):
        return SegmentBackend(segment, "NATIVE")
    eph = gogo_environment(tuple(segment.planet), None, float(segment.epoch))
    return dbep.Converted(SegmentBackend(segment, "PLANET"), _SUN, eph)
