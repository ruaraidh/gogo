"""Noise presets: bundles of values to start from, every field can be overridden."""
import numpy as np
import pytest

import gogo.scenario as sc
from states import Scenario, earth_orbit, a_station, a_tracking, a_tracking_preset, an_accel_noise

WHO = dict(station="Station A", body="spacecraft", pass_hours=4.0)      # what a preset does not decide

T = sc.TrackingSettings
A = sc.AccelerationNoiseSettings


def test_preset_values_and_override():
    t = T.preset("ground_earth_orbit", **WHO)
    assert (t.range_sigma_km, t.doppler_sigma_kms, t.sample_s) == (5e-3, 1e-6, 60.0)
    assert t.range_bias_sigma_km == 5e-3 and t.doppler_bias_sigma_kms == 1e-10
    o = T.preset("ground_earth_orbit", **{**WHO, "pass_hours": 0.5}, range_sigma_km=1e-3, doppler_bias_sigma_kms=None)
    assert o.range_sigma_km == 1e-3 and o.pass_hours == 0.5 and o.doppler_bias_sigma_kms is None
    assert o.doppler_sigma_kms == 1e-6          # untouched fields keep the preset value


def test_deep_space_preset_reproduces_the_old_defaults():
    d = T.preset("deep_space", **WHO)
    assert d == a_tracking(doppler_bias_sigma_kms=1e-7)          # the former library defaults
    assert A.preset("deep_space") == an_accel_noise()                # the former defaults of the acceleration noise


def test_default_doppler_bias_is_tiny_but_present():
    assert a_tracking().doppler_bias_sigma_kms == 1e-10
    with pytest.raises(TypeError, match="station"):
        T()                                               # the essentials are required


def test_unknown_names_list_the_available_ones():
    with pytest.raises(ValueError, match="ground_earth_orbit"):
        T.preset("nope")
    with pytest.raises(ValueError, match="earth_orbit"):
        A.preset("nope")
    names = sc.preset_names()
    assert set(names) == {"tracking", "accel_noise"} and "deep_space" in names["tracking"]


def test_preset_scenario_runs_and_overrides_matter():
    base = Scenario(
        spacecraft=(sc.SpacecraftSettings(dynamics="geo", **earth_orbit(perigee_radii=6.0, apogee_radii=17.0, inclination_deg=15.0),
                                         prior_sigma=(10.0, 1e-3), accel_noise=(A.preset("earth_orbit"),)),),
        stations=(a_station(lat_deg=40.0, lon_deg=0.0),),
        tracking=(a_tracking_preset("ground_earth_orbit", passes_per_orbit=2, pass_hours=5 / 60, slide_hours=6.0, elevation_mask_deg=10.0),),
        duration_days=8.0)
    better = base.vary(0, range_sigma_km=1e-3, doppler_sigma_kms=1e-7)
    from dataclasses import replace
    worse = base.with_spacecraft(accel_noise=(A.preset("earth_orbit", sigma_kms2=1e-12),))
    i = -1
    tot = lambda s: float(np.linalg.norm(sc.evolution(s).sigma_rtn[i]))
    assert tot(better) < tot(base) < tot(worse)
    assert "Accel noise" in sc.describe(base)
