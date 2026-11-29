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
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .. import reference as ref
from ..settings import Scenario
import dbep
from dbep.helpers import apply_pose

from ..epoch import seconds_past_j2000
from ..frames import reported_rotation
from . import backend
from .compile import compile_trajectory
from .geometry import station_body_fixed
from .trajectory import Chain, KeplerJ2


@jax.jit
def _states(traj, ts):
    return jax.vmap(lambda t: traj.state(t, traj.p_nom))(ts)


class Nominal:
    """Nominal motion of body `body` of a scenario and the geometry around it (stations, Earth), as the schedule code wants it."""

    def __init__(self, scn: Scenario, body: int = 0):
        self.traj = compile_trajectory(scn).trajectory
        self.body = body
        dyn = scn.spacecraft[0].dynamics
        self.heliocentric = scn.flyby is not None or dyn in ("kepler", "proximity")
        self._centre = "SUN" if self.heliocentric else "MOON" if dyn == "lunar" else None      # the origin of the model frame, when not the Earth
        self.stations = [station_body_fixed(np.radians(s.lat_deg), np.radians(s.lon_deg), s.radius_km) for s in scn.stations]
        # the schedule code reads heliocentric states in ecliptic axes; the model is ICRF, so they are rotated once (`_out`)
        self._to_ecl = reported_rotation(scn)
        # the Earth's orbit and rotation from the scenario's environment: the instance the engine's geometry uses (DBE-P 0.9, section 8.7)
        self._t0 = seconds_past_j2000(scn.start_epoch)
        self._env = backend.environment()
        self.earth = _EarthView(self) if self._centre else None
        self.p_nom = self._state(np.zeros(1))[0]
        ch = self.traj.chains[body]
        seg = ch.arc_segments()[0] if not ch.relative else None
        self.mu = getattr(seg, "mu", None)
        self.j2 = getattr(seg, "j2", 0.0) if isinstance(seg, KeplerJ2) else 0.0
        self.req = getattr(seg, "req", ref.R_EARTH)

    def _icrf(self, t):
        return np.asarray(_states(self.traj, jnp.asarray(t, float)))[:, 6 * self.body:6 * self.body + 6]

    def _out(self, y):
        """(n, 6) ICRF states in the axes the schedule code reads."""
        if self._to_ecl is None:
            return y
        return np.concatenate([y[:, :3] @ self._to_ecl.T, y[:, 3:] @ self._to_ecl.T], axis=1)

    def _state(self, t):
        return self._out(self._icrf(t))

    def _earth_icrf(self, t):
        """(n, 6) ICRF state of the Earth relative to the model frame's origin (the Sun, the Moon; zeros for an Earth-centred scenario)."""
        t = np.atleast_1d(np.asarray(t, float))
        if self._centre is None:
            return np.zeros((len(t), 6))
        return np.asarray(_poses(self._env, dbep.Frame("EARTH"), dbep.Frame(self._centre), jnp.asarray(self._t0 + t)))

    # --- the interface of a reference model ---------------------------------------------------------------------------
    def spacecraft(self, t, p=None):
        """(position, velocity) (n, 3) of the nominal body at the times `t` [s], in the model frame (heliocentric ecliptic or geocentric equatorial)."""
        y = self._state(np.atleast_1d(np.asarray(t, float)))
        return y[:, :3], y[:, 3:]

    def observer(self, st, t):
        t = np.atleast_1d(np.asarray(t, float))
        x = np.asarray(_stations(self._env, jnp.asarray(self.stations[st]), jnp.asarray(self._t0 + t)))      # geocentric ICRF
        y = self._out(self._earth_icrf(t) + x)
        return y[:, :3], y[:, 3:]

    def right_ascension(self, t):
        """Geocentric equatorial right ascension [rad] of the nominal body."""
        t = np.atleast_1d(np.asarray(t, float))
        d = self._icrf(t)[:, :3] - self._earth_icrf(t)[:, :3]                          # geocentric ICRF (equatorial)
        return np.arctan2(d[:, 1], d[:, 0])


class _EarthView:
    """`earth.state(t)` -> (position, velocity) (n, 3) of the Earth in the axes the schedule code reads, from the environment."""

    def __init__(self, nominal):
        self._n = nominal

    def state(self, t):
        y = self._n._out(self._n._earth_icrf(t))
        return y[:, :3], y[:, 3:]


@partial(jax.jit, static_argnums=(0, 1, 2))
def _poses(env, frame, rel, ts):
    return jax.vmap(lambda tt: env.pose(frame, rel, tt).offset)(ts)


@partial(jax.jit, static_argnums=(0,))
def _stations(env, rb, ts):
    """(n, 6) geocentric ICRF states of the station fixed at `rb` in BODY:EARTH."""
    def one(tt):
        return apply_pose(env.pose(dbep.Frame("SSB", "BODY:EARTH"), dbep.Frame("SSB"), tt), jnp.concatenate([rb, jnp.zeros(3)]))
    return jax.vmap(one)(ts)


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
