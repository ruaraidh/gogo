"""Golden cases: one small named scenario per family of the engine, written in the interface (`gogo.spec`): trajectories, stations and named sources,
with every sigma and every duration written out (no helpers from the examples, no presets).

The registry is the contract of the engine: it must give the knowledge recorded in `tests/golden/data` for these scenarios (the record was made by the
engine that preceded `gogo.core`). `FAMILY` says which tolerance a case needs and `EXTRAS` which extra analyses are recorded for it.
`tests/golden/cases_legacy.py` holds the same cases in the earlier settings; `tests/test_spec.py` checks that the two lower to the same settings.

Cases are kept short (days, not weeks) so that all of them together run in a few minutes.
"""
from __future__ import annotations

from dataclasses import replace

from gogo import (AccelNoise, Arc, Cruise, Event, Flyby, Impulse, Kepler, Pass, Prior, Proximity, Scenario, SmallBody, Srp, Station, Trajectory)
from gogo.units import days, hours, minutes, seconds

AU = 149597870.7
START = "2030-01-01T00:00:00"

# a deep-space state: 7.5e7 km from the Earth towards RA 45 deg, Dec 20 deg, equatorial axes, with a velocity of (4, -6, 3) km/s
DEEP = (49834726.82915061, 49834726.8291506, 25651510.749425154, 4.0, -6.0, 3.0)
# an Earth orbit from its radii: perigee 6 and apogee 17 Earth radii, i = 15 deg
ORBIT = (38268.822, 108428.329, 15.0, 0.0, 0.0, 0.0)

STATION_A = Station("Station A", lat_deg=40.0, lon_deg=0.0)
STATION_B = Station("Station B", lat_deg=-31.0, lon_deg=116.0)


def doppler_range(name, station, length, **bias):
    """Doppler and range of a station, 0.1 mm/s and 1 m per 60 s sample, with the biases given (per pass: `doppler_bias_sigma_kms`, ...)."""
    return Pass(name=name, observable="doppler+range", station=station, length=length, doppler_sigma_kms=1e-7, range_sigma_km=1e-3, sample=seconds(60), **bias)


def deep_space(dynamics, prior=Prior(position_km=100.0, velocity_kms=1e-4), *elements, **noise):
    return Trajectory(Arc("arc1", dynamics), *elements, prior=prior, **noise)


# ----------------------------------------------------------------------------------------------- deep space, closed form
def cruise():
    """Cruise (constant velocity), one station, per-pass Doppler and range biases."""
    return Scenario(trajectories={"spacecraft": deep_space(Cruise(cartesian=DEEP, origin="earth", axes="equatorial"))}, stations=(STATION_A,),
                    sources=(doppler_range("tracking", "Station A", hours(4), doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-2),),
                    start=START, duration=days(8))


def cruise_events():
    """Cruise, two stations, delta-DOR events and an elevation-limited pass."""
    return Scenario(trajectories={"spacecraft": deep_space(Cruise(cartesian=DEEP, origin="earth", axes="equatorial"))}, stations=(STATION_A, STATION_B),
                    sources=(replace(doppler_range("tracking", "Station A", hours(4)), elevation_mask_deg=10.0),
                             Event(name="ddor", observable="delta_dor", stations=("Station A", "Station B"), times=(days(3.5), days(6.0)), sigma=5e-11)),
                    start=START, duration=days(8))


def kepler():
    """Heliocentric Kepler arc, two stations."""
    return Scenario(trajectories={"spacecraft": deep_space(Kepler(central="sun", cartesian=DEEP, origin="earth", axes="equatorial"))},
                    stations=(STATION_A, STATION_B),
                    sources=(doppler_range("tracking_a", "Station A", hours(4), doppler_bias_sigma_kms=1e-7),
                             doppler_range("tracking_b", "Station B", hours(4), doppler_bias_sigma_kms=1e-7)),
                    start=START, duration=days(10))


def shared_bias():
    """Cruise with biases shared by the passes of a group (the nuisance-parameter machinery)."""
    return Scenario(trajectories={"spacecraft": deep_space(Cruise(cartesian=DEEP, origin="earth", axes="equatorial"))}, stations=(STATION_A,),
                    sources=(doppler_range("tracking", "Station A", hours(3), shared_doppler_bias_sigma_kms=1e-7, shared_range_bias_sigma_km=2e-2),),
                    start=START, duration=days(6))


# ----------------------------------------------------------------------------------------------- Earth orbiter
def _orbiter(**kw):
    """An Earth orbiter, two passes of 5 minutes per orbit slid by 6 h, 1 mm/s... see the sigmas below."""
    track = Pass(name="tracking", observable="doppler+range", station="Station A", length=minutes(5), passes_per_orbit=2, slide=hours(6),
                 elevation_mask_deg=10.0, doppler_sigma_kms=1e-6, range_sigma_km=5e-3, sample=seconds(60), range_bias_sigma_km=5e-3)
    return Scenario(trajectories={"spacecraft": Trajectory(Arc("arc1", Kepler(central="earth", keprad=ORBIT, origin="earth", axes="equatorial", **kw)),
                                                           prior=Prior(position_km=10.0, velocity_kms=1e-3))},
                    stations=(Station("Station A", lat_deg=40.0, lon_deg=0.0),), sources=(track,), start="2030-01-01T12:00:00", duration=days(5))


def geo():
    return _orbiter()


def geo_j2():
    return _orbiter(j2=True)


# ----------------------------------------------------------------------------------------------- manoeuvres and random accelerations
def _with_trajectory(scn, name, *elements, **kw):
    t = scn.trajectories[name]
    return replace(scn, trajectories={**scn.trajectories, name: Trajectory(*elements, prior=t.prior, **kw)})


def kepler_manoeuvre():
    s = kepler()
    return _with_trajectory(s, "spacecraft", Arc("arc1", s.trajectories["spacecraft"].elements[0].dynamics),
                            Impulse("tcm", at=days(4.5), dv_kms=(2e-3, 0.0, 0.0), error_kms=5e-4, gain_error=0.01, axes="equatorial"),
                            Arc("arc2", Kepler(central="sun")))


def cruise_accel_noise():
    s = cruise()
    return _with_trajectory(s, "spacecraft", s.trajectories["spacecraft"].elements[0],
                            Impulse("tcm", at=days(4.5), dv_kms=(2e-3, 0.0, 0.0), error_kms=5e-4, gain_error=0.01, axes="equatorial"), Arc("arc2", Cruise()),
                            noise=(AccelNoise(sigma_kms2=1e-11, interval=hours(24)),))


def geo_manoeuvre():
    s = _orbiter()
    return _with_trajectory(s, "spacecraft", s.trajectories["spacecraft"].elements[0],
                            Impulse("tcm", at=days(2.0), dv_kms=(1e-4, 0.0, 0.0), error_kms=1e-5, axes="equatorial"), Arc("arc2", Kepler(central="earth")),
                            noise=(AccelNoise(sigma_kms2=1e-12, interval=hours(12)),))


# ----------------------------------------------------------------------------------------------- several bodies
def formation():
    """Two Earth orbiters (the second 30 km ahead) with an inter-body range link."""
    base = _orbiter()
    second = Trajectory(Arc("arc1", Kepler(central="earth", cartesian=(38298.82200000001, 0.0, 0.0, 0.0, 3.7912308271014803, 1.015589289249388),
                                           origin="earth", axes="equatorial")), prior=base.trajectories["spacecraft"].prior)
    link = Pass(name="link", observable="range", between=("spacecraft", "second"), length=hours(1), every=hours(6), range_sigma_km=1e-3, sample=seconds(60))
    return replace(base, trajectories={**base.trajectories, "second": second}, sources=(replace(base.sources[0], body="spacecraft"), link))


# ----------------------------------------------------------------------------------------------- flyby
def flyby():
    """Venus flyby (patched conic): heliocentric arc, planetocentric hyperbola, heliocentric arc; two stations and a delta-DOR event."""
    probe = Trajectory(Flyby(planet="venus", encounter=days(8.0), v_inf_kms=5.0, b_t_km=15000.0), prior=Prior(position_km=1e3, velocity_kms=1e-3))
    return Scenario(trajectories={"spacecraft": probe}, stations=(STATION_A, STATION_B),
                    sources=(doppler_range("tracking_a", "Station A", hours(3), doppler_bias_sigma_kms=1e-7),
                             doppler_range("tracking_b", "Station B", hours(3), doppler_bias_sigma_kms=1e-7),
                             Event(name="ddor", observable="delta_dor", stations=("Station A", "Station B"), times=(days(6.0), days(9.0)), sigma=5e-11)),
                    start=START, duration=days(11))


# ----------------------------------------------------------------------------------------------- small body and proximity
ASTEROID = SmallBody(name="asteroid", kepler=(0.9223 * AU, 0.1914, 3.34, 203.9, 126.7, 60.0), axes="ecliptic", prior_sigma=(100.0, 1e-5), gm_km3s2=4e-9, gm_rel_sigma=0.5)
PROBE = Proximity(cartesian=(10.0, 0.0, 0.0, 0.0, 2e-5, 0.0), axes="ecliptic", small_body=ASTEROID, srp=Srp(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005))


def proximity():
    """Hyperbolic arc around a small body, ground tracking plus a lidar and an optical link."""
    lidar = Pass(name="lidar", observable="range", between=("spacecraft", "asteroid"), length=hours(6), every=days(1), range_sigma_km=1e-4, sample=seconds(60))
    optical = Pass(name="optical", observable="angle", between=("spacecraft", "asteroid"), length=hours(6), every=days(1), angle_sigma_rad=1e-4, sample=seconds(60))
    return Scenario(trajectories={"spacecraft": Trajectory(Arc("arc1", PROBE), prior=Prior(position_km=0.05, velocity_kms=1e-6))}, stations=(STATION_A,),
                    sources=(doppler_range("tracking", "Station A", hours(6), doppler_bias_sigma_kms=1e-7), lidar, optical), start=START, duration=days(8))


def proximity_manoeuvres():
    """The same with two manoeuvres (execution error estimated)."""
    s = proximity()
    follow = Proximity(small_body=ASTEROID, srp=PROBE.srp)
    return _with_trajectory(s, "spacecraft", Arc("arc1", PROBE),
                            Impulse("tcm1", at=days(3.0), dv_kms=(1e-5, -2e-5, 0.5e-5), error_kms=1e-6, gain_error=0.01, axes="ecliptic"), Arc("arc2", follow),
                            Impulse("tcm2", at=days(5.0), dv_kms=(-3e-5, 1e-5, 2e-5), error_kms=1e-6, gain_error=0.01, axes="ecliptic"), Arc("arc3", follow))


# ----------------------------------------------------------------------------------------------- registry
# family -> relative tolerance of the covariance comparison, and the analyses recorded besides the evolution
INTERFACE = {
    "cruise": cruise, "cruise_events": cruise_events, "kepler": kepler, "shared_bias": shared_bias,
    "geo": geo, "geo_j2": geo_j2,
    "kepler_manoeuvre": kepler_manoeuvre, "cruise_accel_noise": cruise_accel_noise, "geo_manoeuvre": geo_manoeuvre,
    "formation": formation, "flyby": flyby, "proximity": proximity, "proximity_manoeuvres": proximity_manoeuvres,
}

# the same cases as the settings the engine reads (what most tests and the golden harness take)
CASES = {name: (lambda f=f: f().lowered()) for name, f in INTERFACE.items()}

# 'closed': closed-form segments (tolerance 1e-9); 'numeric': cached numerical arcs (1e-6, the tolerance of the numeric tests)
FAMILY = {n: "numeric" if n.startswith("proximity") else "flyby" if n == "flyby" else "closed" for n in CASES}
# "flyby": the recorded flyby (12 fixed Newton iterations of the hyperbolic arc, amplified by the encounter) is itself converged only to about
# 1e-9: the core with 25 more iterations differs from the record by 1.2e-9 and from its own 12-iteration result by 6e-10.
RTOL = {"closed": 1e-9, "numeric": 1e-6, "flyby": 1e-8}

# Per-key tolerances of single cases, each with its reason (they replace the family's and compare's defaults for that key only).
# "formation": dropping the first link pass leaves the problem nearly unobservable (the next element of dropout.single jumps from 0.189
# to 13.4), so rounding is amplified and that row depends on the machine, not only on the code: with the same code and JAX 0.12.1,
# dropout.single[0] differed by 2.7e-6 between the legacy record and one machine, and by 1.5e-6 between the re-record (2026-11-27) and a
# GitHub runner, while another runner matched. dropout.marginal is computed from those sigmas (1.2e-9 to 1.7e-9 seen).
KEY_RTOL = {"formation": {"dropout.single": 1e-5, "dropout.marginal": 1e-8}}

# analyses recorded besides the evolution (keys of `outputs.ANALYSES`)
EXTRAS = {
    "cruise": ("dropout", "noise_scaling"), "kepler": ("dropout", "noise_scaling"), "cruise_events": ("dropout",),
    "geo": ("dropout",), "formation": ("dropout",), "flyby": ("bplane",), "kepler_manoeuvre": ("noise_scaling",),
    "proximity": ("dropout",),
}
