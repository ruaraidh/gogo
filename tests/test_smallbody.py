"""The public proximity settings: SmallBodySettings (state forms, axes, priors, required GM), SrpSettings and spacecraft with
dynamics='proximity' (state relative to the body, origin = its name), the design flow `arc_sequence` -> `design.state` /
`design.manoeuvres(...)`, and the errors that say what to give."""
import numpy as np
import pytest
from dataclasses import replace

from gogo import proximity as X, reference as ref, frames
from core_api import E, param_rotation
from gogo.settings import SmallBodySettings, SpacecraftSettings, SrpSettings, Scenario, ExecutionError
from states import a_station, a_tracking_preset

AU = ref.AU
ELEM = (0.9223 * AU, 0.1914, 3.34, 203.9, 126.7, 60.0)


def body(**kw):
    return SmallBodySettings(**{**dict(name="asteroid", kepler=ELEM, axes="ecliptic", prior_sigma=(100.0, 1e-5), gm_km3s2=4e-9, gm_rel_sigma=0.5), **kw})


SRP = SrpSettings(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005)


def craft(**kw):
    return SpacecraftSettings(**{**dict(dynamics="proximity", srp=SRP, prior_sigma=(0.05, 1e-6)), **kw})


def scenario(sb, sp, days=10.0):
    return Scenario((sp,), (a_station(),), (a_tracking_preset("deep_space", pass_hours=6.0),), small_body=sb,
                    start_epoch="2030-01-01T00:00:00", duration_days=days)


def test_state_forms_of_the_small_body_agree():
    cart = X.small_body_state(body())
    assert np.allclose(X.small_body_state(body(kepler=None, cartesian=tuple(cart))), cart, rtol=1e-12)
    a, e = ELEM[0], ELEM[1]
    kr = body(kepler=None, keprad=(a * (1 - e), a * (1 + e), *ELEM[2:]))
    assert np.allclose(X.small_body_state(kr), cart, rtol=1e-9)


def test_equatorial_axes_are_rotated_to_ecliptic():
    cart = X.small_body_state(body())
    eq = frames.convert_state(cart, frames.Frame("sun", "ecliptic"), frames.Frame("sun", "equatorial"))
    assert np.allclose(X.small_body_state(body(kepler=None, cartesian=tuple(eq), axes="equatorial")), cart, rtol=1e-12)


def test_relative_state_uses_the_gm_of_the_body_and_its_axes():
    sb = body()
    r = (3.0, 0.02, 60.0, 0.0, 0.0, 0.0)
    xr = X.spacecraft_state(craft(kepler=r, origin="asteroid", axes="ecliptic"), sb)
    expect_r, expect_v = ref.state_from_elements(3.0, 0.02, np.radians(60.0), 0.0, 0.0, 0.0, sb.gm_km3s2)
    assert np.allclose(xr, np.concatenate([expect_r, expect_v]), rtol=1e-12)
    eq = frames.convert_state(xr, frames.Frame("sun", "ecliptic"), frames.Frame("sun", "equatorial"))
    assert np.allclose(X.spacecraft_state(craft(cartesian=tuple(eq), origin="asteroid", axes="equatorial"), sb), xr, rtol=1e-12)


def test_the_scenario_resolves_names_and_builds_the_proximity_model():
    sb = body()
    sp = craft(cartesian=(3.0, 0.0, 0.0, 0.0, 1e-5, 0.0), origin="asteroid", axes="ecliptic")
    s = scenario(sb, sp)
    assert s.body_names == ("spacecraft", "asteroid") and s.n_bodies == 2
    m = E.model_from_scenario(s)
    p_ecl = param_rotation(m).T @ np.asarray(m.p_nom)                                   # the model's parameters are ICRF, the description ecliptic
    assert m.trajectory.caches and np.allclose(p_ecl[8:14], X.small_body_state(sb), rtol=1e-12)
    assert np.isclose(float(m.p_nom[6]), sb.gm_km3s2) and np.isclose(float(m.p_nom[7]), SRP.cr)


def test_a_design_supplies_the_state_and_the_manoeuvres():
    sb, sp = body(), craft()                                   # no state yet: the design gives it
    d = X.arc_sequence(sb, sp, [(8.0, -8.0, 0.0), (8.0, 8.0, 0.0), (8.0, 8.0, 6.0)], (3.0, 3.0))
    assert d.origin == "asteroid" and d.axes == "ecliptic" and len(d.cartesian) == 6 and d.state["step_s"] == d["h"]
    err = ExecutionError(sigma_kms=1e-6, sigma_gain=0.01)
    sp2 = replace(sp, **d.state, manoeuvres=d.manoeuvres(execution_error=err))
    s = scenario(sb, sp2, days=6.0)
    assert len(s.manoeuvres) == 1 and s.manoeuvres[0].error == err and s.manoeuvres[0].frame == "ecliptic"
    assert np.allclose(X.spacecraft_state(sp2, sb), d["x0"], rtol=1e-12)
    assert np.isfinite(np.asarray(E.model_from_scenario(s).scale)).all()


def test_errors_say_what_to_give():
    with pytest.raises(TypeError, match="gm_km3s2"):
        SmallBodySettings(name="a", kepler=ELEM, axes="ecliptic", prior_sigma=(1.0, 1e-6))
    with pytest.raises(ValueError, match="needs its state"):
        body(kepler=None)
    with pytest.raises(ValueError, match="axes"):
        body(axes=None)
    with pytest.raises(ValueError, match="origin='sun'"):
        body(origin="earth")
    with pytest.raises(ValueError, match="exactly one prior"):
        body(prior_elements_sigma=(1, 1, 1, 1, 1, 1))
    with pytest.raises(TypeError, match="cr_sigma"):
        SrpSettings(cr=1.0, area_to_mass_m2kg=0.1)
    with pytest.raises(ValueError, match="small body it is relative to"):
        Scenario((craft(cartesian=(3.0, 0, 0, 0, 0, 0), origin="asteroid", axes="ecliptic"),), (a_station(),), (a_tracking_preset("deep_space"),),
                 start_epoch="2030-01-01", duration_days=5.0)
