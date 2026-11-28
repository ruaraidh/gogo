"""Where the stations are: the geometry of the links, apart from the trajectory of the spacecraft.

The ground stations sit on the rotating Earth. Every vector is in ICRF axes. For a heliocentric scenario ('kepler') the Earth centre moves on its
orbit; for the Earth-centred scenarios ('cruise', 'geo') it is the origin. The models (the Earth's orbit, the Earth's rotation, the flyby planet)
come from the scenario's DBE-P environment (`backend.environment`, DBE-P 0.9 section 8.7): the same instance the back-ends use, so the core holds
none of its own. A station is a point fixed in BODY:EARTH. The observables see only a `LinkContext`: the position and velocity of the one or two
stations of a link at the measurement time.
"""
from __future__ import annotations

import dbep
import jax.numpy as jnp
from dbep.helpers import apply_pose
from jax import tree_util

from . import observables as O

OMEGA_EARTH = 7.2921159e-5  # rad/s


def station_body_fixed(lat, lon0, radius):
    """Position of a station in BODY:EARTH (z along the pole; the longitude `lon0` includes the sidereal angle at the scenario start)."""
    cl = jnp.cos(lat)
    return radius * jnp.stack([cl * jnp.cos(lon0), cl * jnp.sin(lon0), jnp.sin(lat)])


def station_state(t, lat, lon0, radius):
    """Position and velocity of a station on the rotating Earth, geocentric equatorial frame (closed form of gogo's Earth rotation, kept for
    the schedule code and as the reference of the geometry's test)."""
    ang = OMEGA_EARTH * t + lon0
    c, s, cl, sl = jnp.cos(ang), jnp.sin(ang), jnp.cos(lat), jnp.sin(lat)
    r = radius * jnp.stack([cl * c, cl * s, sl])
    v = radius * OMEGA_EARTH * jnp.stack([-cl * s, cl * c, 0.0 * s])
    return r, v


@tree_util.register_pytree_node_class
class Geometry:
    """Stations and the Earth. `kind` (static): 'cruise' | 'geo' (Earth at the origin) or 'kepler' (heliocentric: the Earth moves). `env`
    (static): the scenario's DBE-P environment, with EARTH (heliocentric scenarios), BODY:EARTH and, for a flyby, PLANET; `t_epoch`: the scenario
    start [TDB s past J2000], which turns the core's time (seconds after the start) into the environment's."""

    def __init__(self, lat, lon0, radius, env=None, t_epoch=0.0, kind="cruise", has_planet=False):
        self.lat, self.lon0, self.radius = (jnp.asarray(x, float) for x in (lat, lon0, radius))
        self.t_epoch = jnp.asarray(t_epoch, float)
        self.env, self.kind, self.has_planet = env, kind, has_planet

    def tree_flatten(self):
        return (self.lat, self.lon0, self.radius, self.t_epoch), (self.kind, self.has_planet, self.env)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children[:3], env=aux[2], t_epoch=children[3], kind=aux[0], has_planet=aux[1])

    def _offset(self, name, t):
        """(position, velocity) of the centre `name` relative to the Sun at `t` [s after the start], ICRF."""
        o = self.env.pose(dbep.Frame(name), dbep.Frame("SUN"), self.t_epoch + t).offset
        return o[:3], o[3:]

    def earth_centre(self, t):
        """Earth-centre position and velocity in the model frame (the origin unless heliocentric)."""
        if self.kind == "kepler":
            return self._offset("EARTH", t)
        z = jnp.zeros(3) * t
        return z, z

    def link_context(self, t, station, station2) -> O.LinkContext:
        """Positions and velocities of the stations of a link at time t in the model frame (`rt`, `vt`: the flyby planet, zero without one)."""
        re, ve = self.earth_centre(t)
        rot = self.env.pose(dbep.Frame("SSB", "BODY:EARTH"), dbep.Frame("SSB"), self.t_epoch + t)      # BODY:EARTH -> ICRF (a rotation: one centre)

        def at(st):
            x = apply_pose(rot, jnp.concatenate([station_body_fixed(self.lat[st], self.lon0[st], self.radius[st]), jnp.zeros(3)]))
            return re + x[:3], ve + x[3:]

        (r1, v1), (r2, v2) = at(station), at(station2)
        z = jnp.zeros(3) * t
        rt, vt = self._offset("PLANET", t) if self.has_planet else (z, z)            # the flyby planet: target of onboard angles
        return O.LinkContext(r1, v1, r2, v2, rt, vt)
