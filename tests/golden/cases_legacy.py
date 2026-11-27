"""Golden cases: one small named scenario per family of the engine, written explicitly (no helpers from the examples).

The registry is the contract of the core redesign (docs/architecture-redesign): every engine, legacy or core, must give the same
knowledge for these scenarios. `FAMILIES` says which tolerance a case needs and which extra analyses are recorded for it.

Cases are kept short (days, not weeks) so that all of them together run in a few minutes. They are built from `tests/states.py`
(explicit states) so that the settings, not a builder function, are the specification.
"""
from __future__ import annotations

from dataclasses import replace

from gogo import scenario as sc
from gogo.settings import (ExecutionError, FlybySettings, ManoeuvreSettings, SmallBodySettings, SpacecraftSettings, SrpSettings)

from states import (Scenario, a_link, a_station, a_tracking, a_tracking_preset, an_accel_noise, an_event, companion, earth_orbit, man, sky)

STB = lambda: a_station(name="Station B", lat_deg=-31.0, lon_deg=116.0)
AU = 149597870.7


# ----------------------------------------------------------------------------------------------- deep space, closed form
def cruise():
    """Cruise (constant velocity), one station, per-pass Doppler and range biases."""
    return Scenario(spacecraft=(SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-4)), dynamics="cruise"),),
                    stations=(a_station(),), tracking=(a_tracking(pass_hours=4.0, doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-2),),
                    duration_days=8.0)


def cruise_events():
    """Cruise, two stations, delta-DOR events and an elevation-limited pass."""
    return Scenario(spacecraft=(SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-4)), dynamics="cruise"),),
                    stations=(a_station(), STB()), tracking=(a_tracking(station="Station A", pass_hours=4.0, elevation_mask_deg=10.0),),
                    events=(an_event(times_days=(3.5, 6.0)),), duration_days=8.0)


def kepler():
    """Heliocentric Kepler arc, two stations."""
    return Scenario(spacecraft=(SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-4)), dynamics="kepler"),),
                    stations=(a_station(), STB()),
                    tracking=(a_tracking(station="Station A", pass_hours=4.0, doppler_bias_sigma_kms=1e-7),
                              a_tracking(station="Station B", pass_hours=4.0, doppler_bias_sigma_kms=1e-7)),
                    duration_days=10.0)


def shared_bias():
    """Cruise with biases shared by the passes of a group (the nuisance-parameter machinery)."""
    return Scenario(spacecraft=(SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-4)), dynamics="cruise"),),
                    stations=(a_station(),), tracking=(a_tracking(pass_hours=3.0, shared_range_bias_sigma_km=2e-2, shared_doppler_bias_sigma_kms=1e-7),),
                    duration_days=6.0)


# ----------------------------------------------------------------------------------------------- Earth orbiter
def _orbiter(**kw):
    return Scenario(spacecraft=(SpacecraftSettings(dynamics="geo", **earth_orbit(), prior_sigma=(10.0, 1e-3), **kw),),
                    stations=(a_station(lat_deg=40.0, lon_deg=0.0),),
                    tracking=(a_tracking_preset("ground_earth_orbit", passes_per_orbit=2, pass_hours=5 / 60, slide_hours=6.0, elevation_mask_deg=10.0),),
                    start_epoch="2030-01-01T12:00:00", duration_days=5.0)


def geo():
    return _orbiter()


def geo_j2():
    return _orbiter(j2=True)


# ----------------------------------------------------------------------------------------------- manoeuvres and random accelerations
MAN = man(time_days=4.5, dv_kms=(2e-3, 0.0, 0.0), sigma_kms=5e-4, sigma_gain=0.01)


def kepler_manoeuvre():
    return replace(kepler(), spacecraft=(replace(kepler().spacecraft[0], manoeuvres=(MAN,)),))


def cruise_accel_noise():
    s = cruise()
    return replace(s, spacecraft=(replace(s.spacecraft[0], manoeuvres=(MAN,), accel_noise=(an_accel_noise(sigma_kms2=1e-11, interval_hours=24.0),)),))


def geo_manoeuvre():
    s = _orbiter()
    return replace(s, spacecraft=(replace(s.spacecraft[0], manoeuvres=(man(time_days=2.0, dv_kms=(1e-4, 0.0, 0.0), sigma_kms=1e-5),),
                                          accel_noise=(an_accel_noise(sigma_kms2=1e-12, interval_hours=12.0),)),))


# ----------------------------------------------------------------------------------------------- several bodies
def formation():
    """Two Earth orbiters (the second 30 km ahead) with an inter-body range link."""
    base = _orbiter()
    second = companion(base, "second", dr=(30.0, 0.0, 0.0), dv=(0.0, 1e-3, 0.0))
    return replace(base, spacecraft=(base.spacecraft[0], second),
                   tracking=(a_tracking_preset("ground_earth_orbit", passes_per_orbit=2, pass_hours=5 / 60, slide_hours=6.0, elevation_mask_deg=10.0),),
                   links=(a_link("spacecraft", "second", period_hours=6.0, duration_hours=1.0, range_sigma_km=1e-3),))


# ----------------------------------------------------------------------------------------------- flyby
def flyby():
    """Venus flyby (patched conic): heliocentric arc, planetocentric hyperbola, heliocentric arc; two stations and a delta-DOR event."""
    trk = a_tracking(station="Station A", pass_hours=3.0, doppler_bias_sigma_kms=1e-7)
    trk2 = a_tracking(station="Station B", pass_hours=3.0, doppler_bias_sigma_kms=1e-7)
    return Scenario(spacecraft=(SpacecraftSettings(dynamics="kepler", prior_sigma=(1e3, 1e-3), **{k: v for k, v in sky().items() if k != "prior_sigma"}),),
                    stations=(a_station(), STB()), tracking=(trk, trk2), events=(an_event(times_days=(6.0, 9.0)),), duration_days=11.0,
                    flyby=FlybySettings(planet="venus", encounter_day=8.0, v_inf_kms=5.0, b_t_km=15000.0))


# ----------------------------------------------------------------------------------------------- small body and proximity
def _asteroid(**kw):
    return SmallBodySettings(name="asteroid", kepler=(0.9223 * AU, 0.1914, 3.34, 203.9, 126.7, 60.0), axes="ecliptic", prior_sigma=(100.0, 1e-5),
                             gm_km3s2=4e-9, gm_rel_sigma=0.5, **kw)


def _probe(**kw):
    return SpacecraftSettings(dynamics="proximity", cartesian=(10.0, 0.0, 0.0, 0.0, 2e-5, 0.0), origin="asteroid", axes="ecliptic",
                              srp=SrpSettings(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005), prior_sigma=(0.05, 1e-6), **kw)


def proximity():
    """Hyperbolic arc around a small body, ground tracking plus a lidar and an optical link."""
    links = (a_link("spacecraft", "asteroid", range_sigma_km=1e-4, period_hours=24.0, duration_hours=6.0),
             a_link("spacecraft", "asteroid", angle_sigma_rad=1e-4, period_hours=24.0, duration_hours=6.0))
    return sc.Scenario((_probe(),), (a_station(),), (a_tracking_preset("deep_space", pass_hours=6.0),), small_body=_asteroid(), links=links,
                       start_epoch="2030-01-01T00:00:00", duration_days=8.0)


def proximity_manoeuvres():
    """The same with two manoeuvres (execution error estimated) and random accelerations."""
    mans = (ManoeuvreSettings(time_days=3.0, dv_kms=(1e-5, -2e-5, 0.5e-5), error=ExecutionError(1e-6, 0.01), frame="ecliptic"),
            ManoeuvreSettings(time_days=5.0, dv_kms=(-3e-5, 1e-5, 2e-5), error=ExecutionError(1e-6, 0.01), frame="ecliptic"))
    s = proximity()
    return replace(s, spacecraft=(replace(s.spacecraft[0], manoeuvres=mans),))


# ----------------------------------------------------------------------------------------------- registry
# family -> relative tolerance of the covariance comparison, and the analyses recorded besides the evolution
CASES = {
    "cruise": cruise, "cruise_events": cruise_events, "kepler": kepler, "shared_bias": shared_bias,
    "geo": geo, "geo_j2": geo_j2,
    "kepler_manoeuvre": kepler_manoeuvre, "cruise_accel_noise": cruise_accel_noise, "geo_manoeuvre": geo_manoeuvre,
    "formation": formation, "flyby": flyby, "proximity": proximity, "proximity_manoeuvres": proximity_manoeuvres,
}

# 'closed': closed-form segments (tolerance 1e-9); 'numeric': cached numerical arcs (1e-6, the tolerance of the numeric tests)
FAMILY = {n: "numeric" if n.startswith("proximity") else "flyby" if n == "flyby" else "closed" for n in CASES}
# "flyby": the recorded flyby (12 fixed Newton iterations of the hyperbolic arc, amplified by the encounter) is itself converged only to about
# 1e-9: the core with 25 more iterations differs from the record by 1.2e-9 and from its own 12-iteration result by 6e-10.
RTOL = {"closed": 1e-9, "numeric": 1e-6, "flyby": 1e-8}

# analyses recorded besides the evolution (keys of `outputs.ANALYSES`)
EXTRAS = {
    "cruise": ("dropout", "noise_scaling"), "kepler": ("dropout", "noise_scaling"), "cruise_events": ("dropout",),
    "geo": ("dropout",), "formation": ("dropout",), "flyby": ("bplane",), "kepler_manoeuvre": ("noise_scaling",),
    "proximity": ("dropout",),
}
