"""Spacecraft states for the tests (the settings have no default state): keyword dictionaries for `SpacecraftSettings`."""
from dataclasses import replace

import numpy as np

from gogo import scenario as sc
from gogo import reference as ref


def sky(range_km=7.5e7, ra_deg=45.0, dec_deg=20.0, velocity_kms=(4.0, -6.0, 3.0), prior_sigma=(1e3, 1e-3)) -> dict:
    """A cruise state from the line of sight (geocentric, equatorial axes): the former default of the settings."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    u = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return dict(cartesian=tuple(float(c) for c in (*(range_km * u), *velocity_kms)), origin="earth", axes="equatorial", prior_sigma=prior_sigma)


def earth_orbit(perigee_radii=6.0, apogee_radii=17.0, inclination_deg=15.0, raan_deg=0.0, arg_perigee_deg=0.0, mean_anomaly_deg=0.0) -> dict:
    """An Earth orbit from geocentric radii in Earth radii (the former `OrbitSettings`), as `keprad`."""
    return dict(keprad=(perigee_radii * ref.R_EARTH, apogee_radii * ref.R_EARTH, inclination_deg, raan_deg, arg_perigee_deg, mean_anomaly_deg),
                origin="earth", axes="equatorial")


def companion(scn, name, dr=(0.0, 0.0, 0.0), dv=(0.0, 0.0, 0.0)):
    return sc.companion(scn, name, dr_km=dr, dv_kms=dv)


def Scenario(**kw):
    """`sc.Scenario` with the former defaults for what the settings now require (one station, one default tracking entry, the
    default cruise spacecraft, start 2030-01-01, 14 days): lets a test state only what it varies."""
    kw.setdefault("spacecraft", sc.SpacecraftSettings(**sky()))
    kw.setdefault("stations", (a_station(),))
    kw.setdefault("tracking", (a_tracking(),))
    kw.setdefault("start_epoch", "2030-01-01T00:00:00")
    if "duration_days" not in kw and "end_epoch" not in kw:
        kw["duration_days"] = 14.0
    return sc.Scenario(**kw)


def man(time_days=10.0, dv_kms=(0.0, 0.0, 0.0), sigma_kms=1e-5, sigma_gain=0.0, frame="equatorial"):
    """`ManoeuvreSettings` with the former defaults."""
    return sc.ManoeuvreSettings(time_days=time_days, dv_kms=dv_kms, error=sc.ExecutionError(sigma_kms, sigma_gain), frame=frame)


# --- the former defaults of the entries whose essentials are now required --------------------------------------------------
def a_station(name="Station A", lat_deg=40.0, lon_deg=0.0, **kw):
    return sc.StationSettings(name, lat_deg, lon_deg, **kw)


def a_tracking(**kw):
    """`TrackingSettings` with the former defaults (Station A, body 'spacecraft', 4 h passes, Doppler 0.1 mm/s, range 1 m, 60 s)."""
    return sc.TrackingSettings(**{**dict(station="Station A", body="spacecraft", pass_hours=4.0, doppler_sigma_kms=1e-7, range_sigma_km=1e-3, sample_s=60.0), **kw})


def a_tracking_preset(name, **kw):
    return sc.TrackingSettings.preset(name, **{**dict(station="Station A", body="spacecraft", pass_hours=4.0), **kw})


def an_event(**kw):
    return sc.EventSettings(**{**dict(observable="delta_dor", stations=("Station A", "Station B"), body="spacecraft", sigma=5e-11), **kw})


def a_link(body_a="spacecraft", body_b="second", **kw):
    if not any(k in kw for k in ("range_sigma_km", "rate_sigma_kms", "angle_sigma_rad")):
        kw["range_sigma_km"] = 1e-3
    return sc.LinkSettings(body_a, body_b, **{**dict(period_hours=24.0, duration_hours=1.0), **kw})


def an_accel_noise(**kw):
    return sc.AccelerationNoiseSettings(**{**dict(sigma_kms2=1e-12, interval_hours=48.0), **kw})


# --- proximity: (small body, spacecraft) from a compact description ---------------------------------------------------
def _elements_state(el, mu):
    from gogo import reference as ref
    a, e, i, node, argp, M = el
    r, v = ref.state_from_elements(a, e, np.radians(i), np.radians(node), np.radians(argp), np.radians(M), mu)
    return np.concatenate([r, v])


def proximity_pair(ast):
    """(SmallBodySettings, SpacecraftSettings) of a compact `AsteroidSettings` description (elements or states, priors, GM, SRP):
    what the tests of the proximity model use as their starting point."""
    from gogo import reference as ref
    xa = np.asarray(ast.state_km_kms, float) if ast.state_km_kms is not None else _elements_state((ast.elements[0] * ref.AU,) + tuple(ast.elements[1:]), ref.MU_SUN)
    xr = np.asarray(ast.rel_state_km_kms, float) if ast.rel_state_km_kms is not None else _elements_state(ast.rel_elements, ast.gm_km3s2)

    def prior(cov, els, pos, vel):
        return dict(prior_covariance=cov) if cov is not None else dict(prior_elements_sigma=els) if els is not None else dict(prior_sigma=(pos, vel))
    body = sc.SmallBodySettings(name="asteroid", cartesian=tuple(map(float, xa)), axes="ecliptic", gm_km3s2=ast.gm_km3s2, gm_rel_sigma=ast.gm_rel_sigma,
                                **prior(ast.covariance, ast.elements_sigma, ast.position_sigma_km, ast.velocity_sigma_kms))
    craft = sc.SpacecraftSettings(name="spacecraft", dynamics="proximity", cartesian=tuple(map(float, xr)), origin="asteroid", axes="ecliptic",
                                  srp=sc.SrpSettings(cr=ast.cr, cr_sigma=ast.cr_sigma, area_to_mass_m2kg=ast.area_to_mass_m2kg),
                                  step_s=ast.step_s, step_factor=ast.step_factor,
                                  **prior(ast.rel_covariance, ast.rel_elements_sigma, ast.rel_position_sigma_km, ast.rel_velocity_sigma_kms))
    return body, craft


def prox_scenario(ast, stations, tracking, start_epoch, duration_days, links=(), earth=None, events=()):
    body, craft = proximity_pair(ast)
    return sc.Scenario((craft,), tuple(stations), tuple(tracking), small_body=body, links=tuple(links), events=tuple(events),
                       start_epoch=start_epoch, duration_days=duration_days, **({"earth": earth} if earth else {}))
