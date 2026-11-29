"""The scenario's ephemeris and Earth rotation for the code outside the core (flyby design, the reference solver, scheduling, the frames of
the user's inputs), in numpy. Everything comes from the one environment the core and the back-ends use (`core.backend.environment()`, DBE-P
0.9 section 8.7: didi's DE440 and its Earth rotation), so the design, the oracle and the engine see the same planets and the same stations.

    Body("VENUS", t_epoch).state(t)       # (r, v), each (n, 3): heliocentric, ecliptic J2000 axes, at t [s after the start]
    Station(lat, lon, radius, t_epoch).state(t)    # (r, v), each (n, 3): geocentric ICRF, a point fixed in BODY:EARTH

`t_epoch` is the scenario start in TDB seconds past J2000 (`gogo.epoch.seconds_past_j2000`).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import dbep
import jax
import jax.numpy as jnp
import numpy as np
from dbep.helpers import apply_pose

from .core import backend

jax.config.update("jax_enable_x64", True)


def environment():
    """The scenario environment (the registered factory's: didi's)."""
    return backend.environment()


@functools.lru_cache(maxsize=64)
def _offsets(target: str, centre: str, axes: str):
    env = environment()
    return jax.jit(jax.vmap(lambda t: env.pose(dbep.Frame(target, axes), dbep.Frame(centre, axes), t).offset))


@functools.lru_cache(maxsize=4)
def _body_fixed():
    env = environment()
    rot = lambda t: env.pose(dbep.Frame("SSB", "BODY:EARTH"), dbep.Frame("SSB"), t)
    return jax.jit(jax.vmap(lambda x, t: apply_pose(rot(t), x), in_axes=(None, 0)))


def state(target: str, centre: str, t_epoch: float, t, axes: str = "ICRF") -> np.ndarray:
    """(n, 6) state of `target` relative to `centre` (DBE-P names) in `axes`, at `t` [s after the start]."""
    t = np.atleast_1d(np.asarray(t, float))
    return np.asarray(_offsets(target, centre, axes)(jnp.asarray(float(t_epoch) + t)))


@dataclass(frozen=True)
class Body:
    """A body of the environment (`name`, a DBE-P name: "EARTH", "VENUS", "BARY:MARS") relative to the Sun in ecliptic J2000 axes, as the flyby
    design and the reference solver read it (`state(t)` -> (r, v))."""
    name: str
    t_epoch: float

    def state(self, t):
        x = state(self.name, "SUN", self.t_epoch, t, "ECLIPJ2000")
        return x[:, :3], x[:, 3:]


def station_body_fixed(lat, lon, radius) -> np.ndarray:
    """(6,) position (and zero velocity) of a station in BODY:EARTH: geodetic latitude and east longitude [rad] on a sphere of `radius` [km]."""
    cl = np.cos(lat)
    return np.array([radius * cl * np.cos(lon), radius * cl * np.sin(lon), radius * np.sin(lat), 0.0, 0.0, 0.0])


@dataclass(frozen=True)
class Station:
    """A ground station fixed in BODY:EARTH (`lat`, `lon` [rad], `radius` [km]); `state(t)` -> (r, v) geocentric ICRF (the velocity is the
    Earth's rotation)."""
    lat: float
    lon: float
    radius: float
    t_epoch: float

    def state(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        x = np.asarray(_body_fixed()(jnp.asarray(station_body_fixed(self.lat, self.lon, self.radius)), jnp.asarray(float(self.t_epoch) + t)))
        return x[:, :3], x[:, 3:]

    def right_ascension(self, t):
        """(n,) right ascension [rad] of the station's meridian in ICRF axes."""
        r, _ = self.state(t)
        return np.arctan2(r[:, 1], r[:, 0])


@functools.lru_cache(maxsize=8)
def _body_point(axes: str, centre: str):
    env = environment()
    rot = lambda t: env.pose(dbep.Frame(centre, axes), dbep.Frame(centre), t)
    return jax.jit(jax.vmap(lambda x, t: apply_pose(rot(t), x), in_axes=(None, 0)))


def moon_point(lat, lon, radius, t_epoch: float, t) -> np.ndarray:
    """(n, 3) position [km] relative to the Moon's centre, ICRF, of a point fixed in BODY:MOON at latitude, east longitude [rad] and radius."""
    t = np.atleast_1d(np.asarray(t, float))
    x = jnp.asarray(station_body_fixed(lat, lon, radius))
    return np.asarray(_body_point("BODY:MOON", "MOON")(x, jnp.asarray(float(t_epoch) + t)))[:, :3]
