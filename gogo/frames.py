"""Reference frames: the vocabulary (`origin` + `axes`), their definitions, and conversions between them.

A frame is an **origin** (where the position vector starts) and a set of **axes** (where x, y, z point). Both are plain words, so a
setting reads `origin="earth", axes="equatorial"` and a wrong word raises an error that lists the valid ones:

    origin   'earth' | 'sun'              centre of the frame (a small body can also be an origin, see `Proximity`)
    axes     'equatorial' | 'ecliptic'    J2000 mean equator / mean ecliptic

All frames here are inertial: they do not rotate. Frames that rotate or are tied to an orbit (Earth-fixed, RTN, ...) are listed in
`OTHER_FRAMES` with their definitions. `DEFINITIONS` is the single source of the frame definitions of the guide
(`docs/guide/frames.md` is generated from it by `tools/gen_frames_section.py`); `tests/test_frames.py` fails when a frame has no definition.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ORIGINS = ("earth", "sun", "moon")
AXES = ("equatorial", "ecliptic")
OBLIQUITY_J2000_DEG = 84381.448 / 3600.0      # mean obliquity of the ecliptic at J2000 [deg] (IAU, 84381.448"): the value that defines
                                              # ECLIPJ2000 in DBE-P (dbep.OBLIQUITY_J2000), so gogo and its back-ends use one rotation

_ORIGIN_ADJ = {"earth": "geocentric", "sun": "heliocentric", "moon": "selenocentric"}


@dataclass(frozen=True)
class Frame:
    """An inertial frame: `origin` ('earth' | 'sun' | 'moon') and `axes` ('equatorial' | 'ecliptic'). `name` is e.g. 'geocentric_equatorial'."""
    origin: str
    axes: str

    def __post_init__(self):
        check_origin(self.origin)
        check_axes(self.axes)

    @property
    def name(self) -> str:
        return f"{_ORIGIN_ADJ[self.origin]}_{self.axes}"


def check_origin(origin: str) -> str:
    if origin not in ORIGINS:
        raise ValueError(f"unknown origin {origin!r}; valid: {list(ORIGINS)} (see the frame definitions in the guide)")
    return origin


def check_axes(axes: str) -> str:
    if axes not in AXES:
        raise ValueError(f"unknown axes {axes!r}; valid: {list(AXES)} (see the frame definitions in the guide)")
    return axes


# ---------------------------------------------------------------------------------------------------------------- definitions
_EQ = ("x: towards the J2000 mean vernal equinox (the direction of the Sun at the March equinox, where the ecliptic crosses the equator "
       "going north); z: along the Earth's J2000 mean rotation axis (celestial north pole); y = z × x (completes the right-handed set, "
       "90° east of x along the equator)")
_EC = ("x: towards the J2000 mean vernal equinox (the same direction as the equatorial x); z: normal to the J2000 mean ecliptic, "
       "towards ecliptic north; y = z × x (completes the right-handed set)")

DEFINITIONS = {
    "geocentric_equatorial": dict(
        origin="Earth centre", axes=_EQ,
        use=("The model frame of cruise and Earth-orbiter states, the frame of right ascension and declination, and (rotated by the Earth "
             "rotation angle) of the ground stations. Approximates GCRF/EME2000.")),
    "heliocentric_equatorial": dict(
        origin="Sun centre", axes=_EQ,
        use="The same axes as the geocentric equatorial frame with the origin moved to the Sun: only the origin differs."),
    "heliocentric_ecliptic": dict(
        origin="Sun centre", axes=_EC,
        use=("The model frame of heliocentric arcs (`dynamics='kepler'`), of flybys and of the small body's orbit. "
             "Ecliptic longitude is measured from x towards y, latitude towards z.")),
    "geocentric_ecliptic": dict(
        origin="Earth centre", axes=_EC,
        use="The ecliptic axes with the origin at the Earth: the Earth's motion about the Sun is described in the heliocentric version."),
    "selenocentric_equatorial": dict(
        origin="Moon centre", axes=_EQ,
        use=("The model frame of lunar orbiters (`Kepler(central='moon')`): the equatorial axes with the origin at the Moon's centre (the Moon's "
             "position from the scenario environment, DE440).")),
    "selenocentric_ecliptic": dict(
        origin="Moon centre", axes=_EC,
        use="The ecliptic axes with the origin at the Moon's centre."),
}

OTHER_FRAMES = {
    "earth_fixed": dict(
        what="Rotating frame of the stations.",
        definition=("Origin: Earth centre. z: the mean pole of date; x: towards the Greenwich meridian on the mean equator of date; y completes "
                    "the set (DBE-P `BODY:EARTH` of the scenario environment: didi's Earth rotation angle with UT1 = UTC and the IAU 1976 "
                    "precession, no nutation). Stations are at `lat_deg`, `lon_deg` (east) and `radius_km` in it.")),
    "line_of_sight_plane_of_sky": dict(
        what="Directions as seen from the Earth.",
        definition=("Line of sight: the unit vector from the Earth centre to the spacecraft. Plane of sky: the plane normal to it. "
                    "`sigma_los` is the 1-sigma along the line of sight, `sigma_sky` the total over the two axes of the plane of sky.")),
    "rtn": dict(
        what="Orbit-attached axes of a body.",
        definition=("Origin: the body. R: radial, along the position from the central body; N: normal to the orbit plane, along the angular "
                    "momentum; T = N × R (along the velocity for a circular orbit). `sigma_rtn` and `StateCovariance` use the axes of the body's "
                    "own orbit; a relative covariance uses the axes of the reference body.")),
    "body_centred_ecliptic": dict(
        what="Relative state around a small body.",
        definition=("Origin: the small body's centre. Axes parallel to the heliocentric ecliptic frame (x towards the J2000 vernal equinox, z towards "
                    "ecliptic north). The spacecraft's relative state in a proximity scenario is expressed in it.")),
    "sun_side_body": dict(
        what="Waypoint frame of proximity designs (`proximity.sun_frame`).",
        definition=("Origin: the small body's centre. x: towards the Sun; y: in the ecliptic plane, normal to the Sun line, roughly along the "
                    "body's orbit (z_ecliptic × x, normalised); z = x × y, roughly north.")),
    "b_plane": dict(
        what="Flyby targeting plane.",
        definition=("Origin: the planet. S: the incoming asymptote direction; T = S × ecliptic north (normalised); R = S × T. The aim point is "
                    "(`b_t_km`, `b_r_km`) in the (T, R) plane.")),
}


def all_frames() -> list:
    """The inertial frames, as `Frame` objects."""
    return [Frame(o, a) for o in ORIGINS for a in AXES]


def describe(name: str | None = None) -> str:
    """Definition of one frame (by name, e.g. 'geocentric_equatorial' or 'rtn'), or the list of all of them."""
    if name is None:
        return "\n".join(f"{k}: {v['origin']}" for k, v in DEFINITIONS.items()) + "\n" + "\n".join(f"{k}: {v['what']}" for k, v in OTHER_FRAMES.items())
    if name in DEFINITIONS:
        d = DEFINITIONS[name]
        return f"{name}\n  origin: {d['origin']}\n  axes: {d['axes']}\n  use: {d['use']}"
    if name in OTHER_FRAMES:
        d = OTHER_FRAMES[name]
        return f"{name}\n  {d['what']}\n  {d['definition']}"
    raise ValueError(f"unknown frame {name!r}; known: {list(DEFINITIONS) + list(OTHER_FRAMES)}")


# ---------------------------------------------------------------------------------------------------------------- conversions
def obliquity_matrix(obliquity_rad: float) -> np.ndarray:
    """M with r_ecliptic = M r_equatorial (rotation about the common x axis by the obliquity)."""
    c, s = np.cos(obliquity_rad), np.sin(obliquity_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def rotation(src_axes: str, dst_axes: str, obliquity_rad: float = np.radians(OBLIQUITY_J2000_DEG)) -> np.ndarray:
    """3x3 matrix R with v_dst = R v_src for a vector (a velocity change, an offset, a direction) given in `src_axes` axes."""
    check_axes(src_axes), check_axes(dst_axes)
    if src_axes == dst_axes:
        return np.eye(3)
    M = obliquity_matrix(obliquity_rad)
    return M if dst_axes == "ecliptic" else M.T


def convert_vector(v, src_axes: str, dst_axes: str, obliquity_rad: float = np.radians(OBLIQUITY_J2000_DEG)) -> np.ndarray:
    """A vector (3,) or an array of vectors (..., 3) from `src_axes` to `dst_axes` axes (origin does not matter for a direction)."""
    return np.asarray(v, float) @ rotation(src_axes, dst_axes, obliquity_rad).T


def convert_covariance(P, src_axes: str, dst_axes: str, obliquity_rad: float = np.radians(OBLIQUITY_J2000_DEG)) -> np.ndarray:
    """A covariance of a 3-vector (3x3) or of a state (6x6, position and velocity) rotated between axes."""
    P = np.asarray(P, float)
    R = rotation(src_axes, dst_axes, obliquity_rad)
    R = R if P.shape[-1] == 3 else np.kron(np.eye(P.shape[-1] // 3), R)
    return R @ P @ R.T


def convert_state(x, src: Frame, dst: Frame, earth_state_ecliptic=None, obliquity_rad: float = np.radians(OBLIQUITY_J2000_DEG),
                  moon_state_ecliptic=None) -> np.ndarray:
    """State (6,) [km, km/s] from frame `src` to frame `dst`. Changing the origin needs the states of the origins at that instant, in ecliptic
    axes: `earth_state_ecliptic` (6,) the Earth relative to the Sun (between the Sun and the Earth or the Moon), `moon_state_ecliptic` (6,) the
    Moon relative to the Earth (between the Moon and the Earth or the Sun). The frames are inertial, so velocities simply add."""
    x = np.asarray(x, float)
    xe = np.concatenate([convert_vector(x[:3], src.axes, "ecliptic", obliquity_rad), convert_vector(x[3:], src.axes, "ecliptic", obliquity_rad)])
    if src.origin != dst.origin:
        def offset(origin):                                  # the origin relative to the Earth (the Sun's only when the Sun is involved)
            if origin == "earth":
                return np.zeros(6)
            if origin == "moon":
                if moon_state_ecliptic is None:
                    raise ValueError(f"changing the origin from {src.origin!r} to {dst.origin!r} needs the Moon's geocentric state (`moon_state_ecliptic`)")
                return np.asarray(moon_state_ecliptic, float)
            if earth_state_ecliptic is None:
                raise ValueError(f"changing the origin from {src.origin!r} to {dst.origin!r} needs the Earth's heliocentric state "
                                 "(`earth_state_ecliptic`)")
            return -np.asarray(earth_state_ecliptic, float)
        xe = xe + offset(src.origin) - offset(dst.origin)
    return np.concatenate([convert_vector(xe[:3], "ecliptic", dst.axes, obliquity_rad), convert_vector(xe[3:], "ecliptic", dst.axes, obliquity_rad)])


# ------------------------------------------------------------------------------------------------- the model's axes and the reported axes
# The engine (gogo/core) works in ICRF axes for every scenario (design/dbep-migration.md, the core in ICRF): gogo's equatorial axes are taken as
# ICRF, and what is given in ecliptic axes is rotated when the scenario is compiled. Results go back to the axes they have always been reported
# in: heliocentric ecliptic for heliocentric scenarios (Kepler, flyby, proximity), equatorial (ICRF) otherwise.
def reported_axes(scn) -> str:
    """'ecliptic' for a heliocentric scenario (dynamics 'kepler' or 'proximity', or a flyby), 'equatorial' otherwise."""
    heliocentric = getattr(scn, "flyby", None) is not None or scn.spacecraft[0].dynamics in ("kepler", "proximity")
    return "ecliptic" if heliocentric else "equatorial"


def reported_rotation(scn):
    """(3, 3) rotation r_reported = M r_icrf, or None when results are reported in ICRF (equatorial) axes."""
    if reported_axes(scn) == "equatorial":
        return None
    return obliquity_matrix(np.radians(scn.earth.obliquity_deg))
