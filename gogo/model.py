"""Model construction: the reference-solver model (nominal state, prior, stations, Earth orbit) of a scenario. The Earth, the planets and the
stations come from the scenario environment (`gogo.ephemeris`), the one the core uses."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import reference as ref
from .settings import *   # noqa: F401,F403
from .settings import HOUR, DAY, Scenario, SpacecraftSettings, StationSettings, EarthSettings
from . import frames as _frames


def epoch_for_first_transit(sc: SpacecraftSettings, station: StationSettings, hours: float, date: str = "2030-01-01") -> str:
    """Start epoch (UTC ISO string, within the day `date`) at which the first meridian transit at `station` happens `hours` after the
    epoch (handy to keep the first pass away from t = 0). The Earth rotation is the scenario environment's; use the result as `Scenario.start_epoch`.
    The spacecraft is taken at its geocentric right ascension at the start of the day (exact for 'cruise', a good start for 'kepler')."""
    from . import epoch as E
    from types import SimpleNamespace
    ra = right_ascension_deg(SimpleNamespace(earth=EarthSettings(), start_epoch=date, small_body=None, proximity=False), sc)
    from .ephemeris import Station
    day0 = E.format_epoch(E.parse_epoch(date).replace(hour=0, minute=0, second=0, microsecond=0))
    zenith = Station(np.radians(station.lat_deg), np.radians(station.lon_deg), station.radius_km, E.seconds_past_j2000(day0)).right_ascension
    # the station's zenith (as `schedule.transit_times`) must reach the spacecraft's right ascension `hours` after the start: from the start of
    # the day, then a few fixed-point corrections (the zenith's right ascension does not advance uniformly: the pole of date is tilted)
    t = ((ra - np.degrees(zenith(np.array([hours * HOUR]))[0])) % 360.0) / np.degrees(ref.OMEGA_EARTH)        # s after 00:00 UTC
    for _ in range(4):
        d = (ra - np.degrees(zenith(np.array([t + hours * HOUR]))[0]) + 180.0) % 360.0 - 180.0
        t = (t + d / np.degrees(ref.OMEGA_EARTH)) % (86400.0 * 360.0 / E.SIDEREAL_RATE_DEG_PER_DAY)
    return E.add_days(day0, t / 86400.0)


# ------------------------------------------------------------------------ model and passes
def _earth_orbit(scn: Scenario):
    """The Earth relative to the Sun from the scenario environment (`gogo.ephemeris.Body`: `state(t)` in ecliptic axes, t after the start)."""
    from .ephemeris import Body
    from .epoch import seconds_past_j2000
    return Body("EARTH", seconds_past_j2000(scn.start_epoch))


def _stations(scn: Scenario):
    """The scenario's stations, fixed in BODY:EARTH of the scenario environment (`gogo.ephemeris.Station`)."""
    from .ephemeris import Station
    from .epoch import seconds_past_j2000
    t0 = seconds_past_j2000(scn.start_epoch)
    return [Station(np.radians(s.lat_deg), np.radians(s.lon_deg), s.radius_km, t0) for s in scn.stations]


def _prior_factor(sc: SpacecraftSettings, p_nom, mu):
    """Prior of the epoch state as the model wants it: a vector of per-axis sigmas, or a (6, 6) factor S with
    S S^T the covariance when the prior is given as a full covariance or in Kepler elements."""
    if sc.prior_covariance is not None:
        P0 = np.asarray(sc.prior_covariance, float)
    elif sc.prior_elements_sigma is not None:
        if mu is None:
            raise ValueError("a prior in Kepler elements needs dynamics 'geo' or 'kepler'")
        from . import metrics
        sig = np.asarray(sc.prior_elements_sigma, float).copy()
        sig[[i for i, u in enumerate(metrics.UNITS[sc.prior_elements_kind]) if u == "rad"]] *= np.pi / 180.0
        P0 = metrics.state_covariance_from_elements(p_nom, mu, sigma=sig, kind=sc.prior_elements_kind)
    else:
        return np.array([sc.prior_sigma[0]] * 3 + [sc.prior_sigma[1]] * 3)
    return np.linalg.cholesky(0.5 * (P0 + P0.T))


def initial_state(scn: Scenario, sc: SpacecraftSettings | None = None, origin: str = "earth", axes: str = "equatorial") -> np.ndarray:
    """The state (x, y, z, vx, vy, vz) [km, km/s] of a spacecraft at the start epoch, in the frame (`origin`, `axes`) asked for
    (default: geocentric equatorial). Whatever form the settings use (`cartesian`, `kepler`, `keprad`, any origin and axes) is converted."""
    if scn.proximity:                                   # proximity: heliocentric geometry of the small body
        from .proximity import geometry_scenario
        scn = geometry_scenario(scn)
    sc = scn.spacecraft[0] if sc is None else sc
    form = sc.state_form
    if form is None:
        raise ValueError(f"spacecraft {sc.name!r} has no state: give `cartesian=`, `kepler=` or `keprad=` with `origin=` and `axes=` "
                         "(or design it, see `proximity.arc_sequence`)")
    v = np.asarray(getattr(sc, form), float)
    if form != "cartesian":
        mu = {"earth": ref.MU_EARTH, "moon": ref.MU_MOON}.get(sc.origin, ref.MU_SUN)
        a, e = (v[0], v[1]) if form == "kepler" else (0.5 * (v[0] + v[1]), (v[1] - v[0]) / (v[1] + v[0]))
        if not a > 0 or not 0 <= e < 1:
            raise ValueError(f"`{form}` describes an elliptic orbit (positive semi-major axis, 0 <= e < 1); got a = {a:g} km, e = {e:g}")
        r, w = ref.state_from_elements(a, e, *np.radians(v[2:]), mu=mu)
        v = np.concatenate([r, w])
    src, dst = _frames.Frame(sc.origin, sc.axes), _frames.Frame(origin, axes)
    if src.origin == dst.origin:
        return _frames.convert_state(v, src, dst, obliquity_rad=np.radians(scn.earth.obliquity_deg))
    if sc.dynamics in ("cruise", "geo") and "sun" in (src.origin, dst.origin):
        raise ValueError(f"dynamics {sc.dynamics!r} has the Earth at the centre: give the state with origin='earth' (a heliocentric state needs dynamics 'kepler')")
    re, ve = _earth_orbit(scn).state(np.array([0.0]))
    moon = _moon_state(scn) if "moon" in (src.origin, dst.origin) else None
    return _frames.convert_state(v, src, dst, earth_state_ecliptic=np.concatenate([re[0], ve[0]]), obliquity_rad=np.radians(scn.earth.obliquity_deg),
                                 moon_state_ecliptic=moon)


def _moon_state(scn: Scenario) -> np.ndarray:
    """(6,) the Moon relative to the Earth at the start epoch, ecliptic axes, from the scenario environment."""
    from .ephemeris import state
    from .epoch import seconds_past_j2000
    return state("MOON", "EARTH", seconds_past_j2000(scn.start_epoch), 0.0, "ECLIPJ2000")[0]


def right_ascension_deg(scn: Scenario, sc: SpacecraftSettings | None = None) -> float:
    """Geocentric right ascension [deg] of the spacecraft at the start epoch."""
    x = initial_state(scn, sc)
    return float(np.degrees(np.arctan2(x[1], x[0])) % 360.0)


def companion(scn: Scenario, name: str, dr_km=(0.0, 0.0, 0.0), dv_kms=(0.0, 0.0, 0.0), axes: str = "equatorial") -> SpacecraftSettings:
    """A second body placed relative to the first spacecraft of `scn`: the same settings (dynamics, prior, ...) under `name`, with the
    state shifted by `dr_km` and `dv_kms` given in `axes` ('equatorial' | 'ecliptic', centred on the same origin). The result has a
    `cartesian` state; add it to the `Scenario.spacecraft` tuple."""
    sc = scn.spacecraft[0]
    x = initial_state(scn, sc, origin=sc.origin, axes=axes) + np.concatenate([np.asarray(dr_km, float), np.asarray(dv_kms, float)])
    return replace(sc, name=name, cartesian=tuple(float(c) for c in x), kepler=None, keprad=None, axes=axes)


def build_model(scn: Scenario):
    if scn.proximity:
        from .proximity import geometry_scenario
        scn = geometry_scenario(scn)
    sc = scn.spacecraft[0]
    if scn.flyby is None:
        x0 = initial_state(scn)
        r_geo, v_geo = x0[:3], x0[3:]
    else:
        r_geo = v_geo = np.zeros(3)                           # the flyby design computes the state
    stations = _stations(scn)
    if sc.dynamics == "cruise":
        p_nom = np.concatenate([r_geo, v_geo])
        return ref.CruiseModel(p_nom=p_nom, prior_sigma=_prior_factor(sc, p_nom, None), stations=stations)
    if sc.j2 and sc.dynamics != "geo":
        raise ValueError("`j2` is an option of the Earth orbiter (dynamics 'geo')")
    if sc.dynamics == "geo":
        p_nom = np.concatenate([r_geo, v_geo])
        return ref.GeoModel(p_nom=p_nom, prior_sigma=_prior_factor(sc, p_nom, ref.MU_EARTH), stations=stations, t_max=scn.t_end + 3 * DAY,
                            j2=ref.J2_EARTH if sc.j2 else 0.0, j2_mode="secular", req=ref.R_EARTH)
    if sc.dynamics == "lunar":
        raise NotImplementedError("the reference solver has no lunar orbiter: lunar orbiters (dynamics 'lunar') are evaluated by the core engine")
    if sc.dynamics != "kepler":
        raise ValueError(f"unknown dynamics {sc.dynamics!r}")
    earth = _earth_orbit(scn)
    eps = np.radians(scn.earth.obliquity_deg)
    M = ref.ecliptic_from_equatorial(eps)
    re, ve = earth.state(np.array([0.0]))
    p_nom = np.concatenate([re[0] + M @ r_geo, ve[0] + M @ v_geo])
    if scn.flyby is not None:
        from . import flyby
        d = flyby.design(scn)
        return ref.FlybyModel(p_nom=d.p0, prior_sigma=_prior_factor(sc, d.p0, ref.MU_SUN), stations=stations, earth=earth,
                              obliquity=eps, t_max=scn.t_end + 3 * DAY, planet=d.planet, mu_planet=d.mu_planet,
                              t_in=d.t_in, t_out=d.t_out)
    return ref.KeplerModel(p_nom=p_nom, prior_sigma=_prior_factor(sc, p_nom, ref.MU_SUN), stations=stations, earth=earth, obliquity=eps,
                           t_max=scn.t_end + 3 * DAY)


