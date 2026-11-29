"""Where the stations are: the geometry of the links, apart from the trajectory of the spacecraft.

The ground stations sit on the rotating Earth. Every vector is in ICRF axes. For a heliocentric scenario ('kepler') the Earth centre moves on its
orbit; for the Earth-centred scenarios ('cruise', 'geo') it is the origin. The models (the Earth's orbit, the Earth's rotation, the flyby planet)
come from the scenario's DBE-P environment (`backend.environment`, DBE-P 0.9 section 8.7): the same instance the back-ends use, so the core holds
none of its own. A station is a point fixed in BODY:EARTH. The observables see only a `LinkContext`: the position and velocity of the one or two
stations of a link at the measurement time.
"""
from __future__ import annotations

import dbep
import jax
import jax.numpy as jnp
from dbep.helpers import apply_pose
from jax import tree_util

from . import observables as O

def station_body_fixed(lat, lon, radius):
    """Position of a station in BODY:EARTH (z along the pole of date, x towards the Greenwich meridian): geodetic latitude and east longitude
    [rad] on a sphere of `radius` [km]."""
    cl = jnp.cos(lat)
    return radius * jnp.stack([cl * jnp.cos(lon), cl * jnp.sin(lon), jnp.sin(lat)])


@tree_util.register_pytree_node_class
class Geometry:
    """Stations and the Earth. `kind` (static): 'cruise' | 'geo' (Earth at the origin), 'kepler' (heliocentric: the Earth moves) or 'lunar'
    (Moon-centred: the Earth moves about the origin). `env`
    (static): the scenario's DBE-P environment, with EARTH, BODY:EARTH and the planets; `planet` (static): the DBE-P name of the flyby planet,
    or None; `t_epoch`: the scenario start [TDB s past J2000], which turns the core's time (seconds after the start) into the environment's.
    Stations: geodetic latitude, east longitude [rad] and radius [km], fixed in BODY:EARTH.

    Landmarks (G5, lunar orbiters): `landmarks` (L, 3) their positions [km] in BODY:MOON; `lm` the static (first parameter of their offsets
    or -1, first parameter of the Moon's orientation offsets (W0, ra0, dec0) or -1). The target of the link (`rt`) is the landmark whose index
    is the event's `station` (`landmark_position`)."""

    def __init__(self, lat, lon, radius, env=None, t_epoch=0.0, kind="cruise", planet=None, landmarks=None, lm=(-1, -1)):
        self.lat, self.lon, self.radius = (jnp.asarray(x, float) for x in (lat, lon, radius))
        self.t_epoch = jnp.asarray(t_epoch, float)
        self.env, self.kind, self.planet = env, kind, planet
        self.landmarks = None if landmarks is None else jnp.asarray(landmarks, float).reshape(-1, 3)
        self.lm = tuple(lm)

    def tree_flatten(self):
        return (self.lat, self.lon, self.radius, self.t_epoch, self.landmarks), (self.kind, self.planet, self.env, self.lm)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children[:3], env=aux[2], t_epoch=children[3], kind=aux[0], planet=aux[1], landmarks=children[4], lm=aux[3])

    def landmark_position(self, t, k, p=None):
        """Position [km] of landmark `k` relative to the Moon's centre, ICRF, at `t` [s after the start], with the parameters `p` (its offset
        in BODY:MOON, the Moon's orientation offsets); None: nominal. Differentiable in p (the sensitivity of a landmark observation)."""
        k = jnp.clip(jnp.asarray(k, jnp.int32), 0, self.landmarks.shape[0] - 1)
        x = self.landmarks[k]
        j_lm, j_or = self.lm
        po = None
        if p is not None:
            if j_lm >= 0:
                x = x + jax.lax.dynamic_slice(p, (j_lm + 3 * k,), (3,))
            if j_or >= 0:
                d = {q.name: q.default for q in self.env.params()}
                po = {n: d[n] + p[j_or + i] for i, n in enumerate(("orient:MOON:W0", "orient:MOON:ra0", "orient:MOON:dec0"))}
        pose = self.env.pose(dbep.Frame("MOON", "BODY:MOON"), dbep.Frame("MOON"), self.t_epoch + t, po)
        return apply_pose(pose, jnp.concatenate([x, jnp.zeros(3)]))[:3]

    def _offset(self, name, t, centre="SUN"):
        """(position, velocity) of the centre `name` relative to `centre` at `t` [s after the start], ICRF."""
        o = self.env.pose(dbep.Frame(name), dbep.Frame(centre), self.t_epoch + t).offset
        return o[:3], o[3:]

    def earth_centre(self, t):
        """Earth-centre position and velocity in the model frame: relative to the Sun ('kepler'), to the Moon ('lunar'), the origin otherwise."""
        if self.kind == "kepler":
            return self._offset("EARTH", t)
        if self.kind == "lunar":
            return self._offset("EARTH", t, "MOON")
        z = jnp.zeros(3) * t
        return z, z

    def link_context(self, t, station, station2) -> O.LinkContext:
        """Positions and velocities of the stations of a link at time t in the model frame (`rt`, `vt`: the flyby planet, zero without one)."""
        re, ve = self.earth_centre(t)
        rot = self.env.pose(dbep.Frame("SSB", "BODY:EARTH"), dbep.Frame("SSB"), self.t_epoch + t)      # BODY:EARTH -> ICRF (a rotation: one centre)

        def at(st):
            x = apply_pose(rot, jnp.concatenate([station_body_fixed(self.lat[st], self.lon[st], self.radius[st]), jnp.zeros(3)]))
            return re + x[:3], ve + x[3:]

        (r1, v1), (r2, v2) = at(station), at(station2)
        z = jnp.zeros(3) * t
        rt, vt = self._offset(self.planet, t) if self.planet is not None else (z, z)            # the flyby planet: target of onboard angles
        if self.landmarks is not None:                                                       # a landmark (its index is the event's station)
            rt = self.landmark_position(t, station)
        return O.LinkContext(r1, v1, r2, v2, rt, vt)
