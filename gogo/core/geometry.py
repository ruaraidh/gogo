"""Where the stations are: the geometry of the links, apart from the trajectory of the spacecraft.

The ground stations sit on the rotating Earth. For a heliocentric scenario ('kepler') the Earth centre moves on its own Kepler orbit and
the station vectors are rotated from the equatorial into the ecliptic frame; for the Earth-centred scenarios ('cruise', 'geo') the Earth
centre is the origin and the frame is equatorial. The observables see only a `LinkContext`: the position and velocity of the one or two
stations of a link at the measurement time.
"""
from __future__ import annotations

import jax.numpy as jnp
from jax import tree_util

from . import observables as O
from .dynamics import earth_state, ecliptic_from_equatorial, planet_state

OMEGA_EARTH = 7.2921159e-5  # rad/s


def station_state(t, lat, lon0, radius):
    """Position and velocity of a station on the rotating Earth, geocentric equatorial frame."""
    ang = OMEGA_EARTH * t + lon0
    c, s, cl, sl = jnp.cos(ang), jnp.sin(ang), jnp.cos(lat), jnp.sin(lat)
    r = radius * jnp.stack([cl * c, cl * s, sl])
    v = radius * OMEGA_EARTH * jnp.stack([-cl * s, cl * c, 0.0 * s])
    return r, v


@tree_util.register_pytree_node_class
class Geometry:
    """Stations and the Earth. `kind` (static): 'cruise' | 'geo' (Earth at the origin, equatorial frame) or 'kepler' (heliocentric:
    `earth` = [a, e, varpi, lam0, mu_sun] moves the stations). `axes` (static): the model axes of a heliocentric geometry, 'icrf' (the stations
    stay in equatorial axes, the Earth's and the planet's ecliptic orbits are rotated by the obliquity `eps`) or 'ecliptic' (the stations are
    rotated into ecliptic axes)."""

    def __init__(self, lat, lon0, radius, earth=None, eps=0.0, kind="cruise", planet=None, axes="icrf"):
        self.lat, self.lon0, self.radius = (jnp.asarray(x, float) for x in (lat, lon0, radius))
        self.earth = jnp.zeros(5) if earth is None else jnp.asarray(earth, float)
        self.eps, self.kind = jnp.asarray(eps, float), kind
        self.planet = jnp.zeros(7) if planet is None else jnp.asarray(planet, float)      # flyby planet [a, e, inc, node, varpi, lam0, mu_sun]
        self.has_planet = planet is not None
        if axes not in ("icrf", "ecliptic"):
            raise ValueError(f"model axes {axes!r}: 'icrf' or 'ecliptic'")
        self.axes = axes

    def tree_flatten(self):
        return (self.lat, self.lon0, self.radius, self.earth, self.eps, self.planet), (self.kind, self.has_planet, self.axes)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children[:5], kind=aux[0], planet=children[5] if aux[1] else None, axes=aux[2])

    def _from_ecliptic(self, r, v):
        """An ecliptic vector pair in the model axes."""
        if self.axes == "ecliptic":
            return r, v
        Mt = ecliptic_from_equatorial(self.eps).T
        return Mt @ r, Mt @ v

    def earth_centre(self, t):
        """Earth-centre position and velocity in the model frame (the origin unless heliocentric)."""
        if self.kind == "kepler":
            return self._from_ecliptic(*earth_state(t, self.earth[0], self.earth[1], self.earth[2], self.earth[3], self.earth[4]))
        z = jnp.zeros(3) * t
        return z, z

    def link_context(self, t, station, station2) -> O.LinkContext:
        """Positions and velocities of the stations of a link at time t in the model frame (`rt`, `vt`: the flyby planet, zero without one)."""
        re, ve = self.earth_centre(t)
        M = ecliptic_from_equatorial(self.eps) if self.kind == "kepler" and self.axes == "ecliptic" else None

        def at(st):
            rs, vs = station_state(t, self.lat[st], self.lon0[st], self.radius[st])
            if M is not None:
                rs, vs = M @ rs, M @ vs
            return re + rs, ve + vs

        (r1, v1), (r2, v2) = at(station), at(station2)
        z = jnp.zeros(3) * t
        rt, vt = self._from_ecliptic(*planet_state(t, self.planet)) if self.has_planet else (z, z)    # the flyby planet: target of onboard angles
        return O.LinkContext(r1, v1, r2, v2, rt, vt)
