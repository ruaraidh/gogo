"""The nominal geometry of a body, taken from the core's own trajectory, for scheduling.

The schedule code (transits, visibility, elevation, orbit slots) needs the nominal position of the body, the stations and the Earth. It used to
take them from a separate reference model, and from a rewritten "geometry scenario" for proximity operations. Here they come from the same chain that the
engine propagates (`compile_trajectory`), so a pass window and the information gathered in it follow the same motion, for every kind of motion the
core compiles (cruise, Kepler, J2, a flyby with its patches, a probe relative to a small body).

`Nominal` has the interface that the schedule code uses on a model (`spacecraft`, `observer`, `earth`, `p_nom`, `right_ascension`, `mu`, `j2`, `req`).

The nominal trajectory is that WITHOUT manoeuvres and random accelerations: pass windows follow the motion as designed. (Windows that follow a manoeuvred
trajectory shift the transits by a fraction of a second per mm/s of manoeuvre per day; a deliberate change that is not made here.)
"""
from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from .. import reference as ref
from ..settings import Scenario
from .compile import compile_trajectory, icrf_from_ecliptic, model_axes
from .trajectory import Chain, KeplerJ2


@jax.jit
def _states(traj, ts):
    return jax.vmap(lambda t: traj.state(t, traj.p_nom))(ts)


class Nominal:
    """Nominal motion of body `body` of a scenario and the geometry around it (stations, Earth), as the schedule code wants it."""

    def __init__(self, scn: Scenario, body: int = 0):
        from ..model import _earth_orbit
        self.traj = compile_trajectory(scn).trajectory
        self.body = body
        dyn = scn.spacecraft[0].dynamics
        self.heliocentric = scn.flyby is not None or dyn in ("kepler", "proximity")
        self.stations = [ref.Station(lat=np.radians(s.lat_deg), lon0=np.radians(scn.gmst_deg + s.lon_deg), radius=s.radius_km) for s in scn.stations]
        self.obliquity = np.radians(scn.earth.obliquity_deg)
        # the schedule code reads heliocentric states in ecliptic axes; a model in ICRF axes (step G1b) is rotated back once, in `_state`
        self._to_ecl = icrf_from_ecliptic(scn).T if (self.heliocentric and model_axes(scn) == "icrf") else None
        self.earth = _earth_orbit(scn) if self.heliocentric else None
        self.p_nom = self._state(np.zeros(1))[0]
        ch = self.traj.chains[body]
        seg = ch.arc_segments()[0] if not ch.relative else None
        self.mu = getattr(seg, "mu", None)
        self.j2 = getattr(seg, "j2", 0.0) if isinstance(seg, KeplerJ2) else 0.0
        self.req = getattr(seg, "req", ref.R_EARTH)

    def _state(self, t):
        y = np.asarray(_states(self.traj, jnp.asarray(t, float)))[:, 6 * self.body:6 * self.body + 6]
        if self._to_ecl is not None:
            y = np.concatenate([y[:, :3] @ self._to_ecl.T, y[:, 3:] @ self._to_ecl.T], axis=1)
        return y

    # --- the interface of a reference model ---------------------------------------------------------------------------
    def spacecraft(self, t, p=None):
        """(position, velocity) (n, 3) of the nominal body at the times `t` [s], in the model frame (heliocentric ecliptic or geocentric equatorial)."""
        y = self._state(np.atleast_1d(np.asarray(t, float)))
        return y[:, :3], y[:, 3:]

    def observer(self, st, t):
        t = np.atleast_1d(np.asarray(t, float))
        rs, vs = self.stations[st].state(t)
        if self.earth is None:
            return rs, vs
        re, ve = self.earth.state(t)
        M = ref.ecliptic_from_equatorial(self.obliquity)
        return re + rs @ M.T, ve + vs @ M.T

    def right_ascension(self, t):
        """Geocentric equatorial right ascension [rad] of the nominal body."""
        t = np.atleast_1d(np.asarray(t, float))
        r, _ = self.spacecraft(t)
        if self.earth is None:
            return np.arctan2(r[:, 1], r[:, 0])
        d = (r - self.earth.state(t)[0]) @ ref.ecliptic_from_equatorial(self.obliquity)      # ecliptic to equatorial
        return np.arctan2(d[:, 1], d[:, 0])


_CACHE: dict = {}


def nominal_model(scn: Scenario, body: int = 0) -> Nominal:
    """The `Nominal` of body `body` of `scn`. Scenarios that differ only in what is measured (tracking, links, events) or in manoeuvres and random accelerations share one."""
    bare = replace(scn, tracking=(), links=(), events=(), spacecraft=tuple(replace(s, manoeuvres=(), accel_noise=()) for s in scn.spacecraft))
    try:
        key = (bare, body)
        hash(key)
    except TypeError:                                    # an array in the settings: no cache
        return Nominal(bare, body)
    if key not in _CACHE:
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = Nominal(bare, body)
    return _CACHE[key]
