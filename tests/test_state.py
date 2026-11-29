"""Spacecraft state forms: cartesian / kepler / keprad with an origin and axes, converted to the model frame; clear errors."""
import numpy as np
import pytest
from dataclasses import replace

from gogo import scenario as sc, reference as ref, frames
from states import Scenario, earth_orbit, sky, a_station, a_tracking


def _scn(**spacecraft):
    return Scenario(spacecraft=(sc.SpacecraftSettings(**{"prior_sigma": (1e3, 1e-3), **spacecraft}),), duration_days=3.0)


def test_the_three_forms_describe_the_same_orbit():
    rp, ra = 6.0 * ref.R_EARTH, 17.0 * ref.R_EARTH
    a, e = 0.5 * (rp + ra), (ra - rp) / (ra + rp)
    kr = _scn(dynamics="geo", keprad=(rp, ra, 15.0, 30.0, 40.0, 50.0), origin="earth", axes="equatorial")
    ke = _scn(dynamics="geo", kepler=(a, e, 15.0, 30.0, 40.0, 50.0), origin="earth", axes="equatorial")
    x = sc.initial_state(kr)
    assert np.allclose(x, sc.initial_state(ke), rtol=1e-12)
    ca = _scn(dynamics="geo", cartesian=tuple(x), origin="earth", axes="equatorial")
    assert np.allclose(sc.build_model(ca).p_nom, sc.build_model(kr).p_nom)
    assert abs(np.linalg.norm(x[:3]) - 0) > 0 and ref.kepler_elements(x[:3], x[3:])[0] == pytest.approx(a, rel=1e-12)


def test_axes_and_origin_are_converted_to_the_model_frame():
    eq = _scn(dynamics="kepler", **sky())
    x_eq = sc.initial_state(eq)
    ecl = frames.convert_state(x_eq, frames.Frame("earth", "equatorial"), frames.Frame("earth", "ecliptic"))
    same = _scn(dynamics="kepler", cartesian=tuple(ecl), origin="earth", axes="ecliptic")
    assert np.allclose(sc.build_model(same).p_nom, sc.build_model(eq).p_nom, rtol=1e-12, atol=1e-6)
    helio = sc.initial_state(eq, origin="sun", axes="ecliptic")                     # the same state seen from the Sun
    via_sun = _scn(dynamics="kepler", cartesian=tuple(helio), origin="sun", axes="ecliptic")
    assert np.allclose(sc.build_model(via_sun).p_nom, sc.build_model(eq).p_nom, rtol=1e-12, atol=1e-3)
    assert np.allclose(sc.initial_state(via_sun), x_eq, rtol=1e-9, atol=1e-3)


def test_heliocentric_elements_use_the_gravity_of_the_sun():
    s = _scn(dynamics="kepler", kepler=(1.2 * ref.AU, 0.1, 5.0, 60.0, 100.0, 10.0), origin="sun", axes="ecliptic")
    xs = sc.initial_state(s, origin="sun", axes="ecliptic")
    assert ref.kepler_elements(xs[:3], xs[3:], ref.MU_SUN)[0] == pytest.approx(1.2 * ref.AU, rel=1e-12)


def test_exactly_one_prior_form():
    with pytest.raises(ValueError, match="the prior is missing.*prior_sigma"):
        sc.SpacecraftSettings(**sky(prior_sigma=None))
    with pytest.raises(ValueError, match="exactly one prior form"):
        sc.SpacecraftSettings(**sky(), prior_elements_sigma=(1, 1, 1, 1, 1, 1))
    with pytest.raises(ValueError, match="position sigma"):
        sc.SpacecraftSettings(**sky(prior_sigma=(1.0,)))


def test_missing_or_inconsistent_states_are_refused_with_a_helpful_message():
    with pytest.raises(ValueError, match="exactly one state form"):
        sc.SpacecraftSettings(prior_sigma=(1, 1), cartesian=(1, 2, 3, 4, 5, 6), kepler=(1, 0, 0, 0, 0, 0), origin="earth", axes="equatorial")
    with pytest.raises(ValueError, match="needs 6 numbers"):
        sc.SpacecraftSettings(prior_sigma=(1, 1), cartesian=(1, 2, 3), origin="earth", axes="equatorial")
    with pytest.raises(ValueError, match="`origin`"):
        sc.SpacecraftSettings(prior_sigma=(1, 1), cartesian=(1, 2, 3, 4, 5, 6))
    with pytest.raises(ValueError, match="unknown origin 'mars'.*earth, sun, moon"):
        sc.SpacecraftSettings(prior_sigma=(1, 1), cartesian=(1, 2, 3, 4, 5, 6), origin="mars", axes="equatorial")
    with pytest.raises(ValueError, match="unknown axes"):
        sc.SpacecraftSettings(prior_sigma=(1, 1), cartesian=(1, 2, 3, 4, 5, 6), origin="earth", axes="galactic")
    with pytest.raises(ValueError, match="has no state"):
        Scenario(spacecraft=(sc.SpacecraftSettings(prior_sigma=(1e3, 1e-3)),), duration_days=3.0)
    with pytest.raises(ValueError, match="elliptic"):
        sc.initial_state(_scn(dynamics="geo", kepler=(-1e4, 1.5, 0, 0, 0, 0), origin="earth", axes="equatorial"))
    with pytest.raises(ValueError, match="Earth at the centre"):
        sc.build_model(_scn(dynamics="cruise", cartesian=(1e8, 0, 0, 1, 0, 0), origin="sun", axes="ecliptic"))


def test_a_scenario_without_a_state_is_fine_for_a_flyby_which_designs_it():
    s = Scenario(spacecraft=(sc.SpacecraftSettings(dynamics="kepler", prior_sigma=(1e3, 1e-3)),), flyby=sc.FlybySettings(), duration_days=80.0)
    assert sc.build_model(s).p_nom.shape == (6,)


def test_describe_reports_an_earth_orbit_whatever_the_form():
    txt = sc.describe(_scn(dynamics="geo", **earth_orbit()))
    assert "perigee 6 / apogee 17 Earth radii" in txt and "inclination 15 deg" in txt


def test_scenario_essentials_are_required_and_the_errors_say_what_to_give():
    spacecraft = (sc.SpacecraftSettings(**sky()),)
    st, tr = (a_station(),), (a_tracking(),)
    with pytest.raises(ValueError, match="tuple of spacecraft"):
        sc.Scenario(spacecraft[0], st, tr, start_epoch="2030-01-01", duration_days=3.0)
    with pytest.raises(TypeError, match="spacecraft"):
        sc.Scenario(stations=st, tracking=tr, start_epoch="2030-01-01", duration_days=3.0)
    with pytest.raises(TypeError, match="stations"):
        sc.Scenario(spacecraft, tracking=tr, start_epoch="2030-01-01", duration_days=3.0)
    with pytest.raises(TypeError, match="start_epoch"):
        sc.Scenario(spacecraft, st, tr, duration_days=3.0)
    with pytest.raises(ValueError, match="length of the scenario is missing.*duration_days.*end_epoch"):
        sc.Scenario(spacecraft, st, tr, start_epoch="2030-01-01")
    assert sc.Scenario(spacecraft, st, tr, start_epoch="2030-01-01", end_epoch="2030-01-04").duration_days == 3.0
