"""Secular J2 for the Earth orbiter: the rotation-form engine model against an independent element-form implementation,
the full-J2 numerical reference as the truth, and the physical checks (sun-synchronous node rate, no singularity)."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from dataclasses import replace

from gogo import reference as ref, scenario as sc
from core_api import eng
from core_api import E
from gogo.core import dynamics as D


from dataclasses import replace as _replace
from states import Scenario, earth_orbit, man, a_station, a_tracking_preset


def W(scn, **kw):
    """Scenario with spacecraft-level fields (manoeuvres, accel_noise) replaced."""
    return scn.with_spacecraft(**kw)

DAY = 86400.0


def scenario(j2=True, days=14.0, **orbit):
    return Scenario(
        spacecraft=(sc.SpacecraftSettings(dynamics="geo", **earth_orbit(**orbit), prior_sigma=(10.0, 1e-3), j2=j2),),
        stations=(a_station(lat_deg=40.0, lon_deg=0.0),),
        tracking=(a_tracking_preset("ground_earth_orbit", passes_per_orbit=2, pass_hours=5 / 60, slide_hours=6.0, elevation_mask_deg=10.0),),
        start_epoch="2030-01-01T12:00:00", duration_days=days)


def test_j2_acceleration_and_gradient():
    mu, j2, req = ref.MU_EARTH, ref.J2_EARTH, ref.R_EARTH
    r = np.array([20000.0, -15000.0, 30000.0])
    G = ref.j2_gradient(r, mu, j2, req)
    Gn = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3)
        d[k] = 1e-2
        Gn[:, k] = (ref.j2_acceleration(r + d, mu, j2, req) - ref.j2_acceleration(r - d, mu, j2, req)) / 2e-2
    assert np.abs(G - Gn).max() / np.abs(G).max() < 1e-7
    a_eq = ref.j2_acceleration(np.array([7000.0, 0.0, 0.0]), mu, j2, req)       # in the equatorial plane: -3/2 J2 mu R^2 / r^4, outward-negative
    assert abs(a_eq[0] / (-1.5 * j2 * mu * req ** 2 / 7000.0 ** 4) - 1.0) < 1e-12 and abs(a_eq[1]) + abs(a_eq[2]) == 0


def test_sun_synchronous_node_rate():
    """A circular 98.19 deg orbit at 7078 km regresses the node at about +0.9856 deg/day (the sun-synchronous condition)."""
    a, inc = 7078.0, np.radians(98.19)
    r, v = ref.state_from_elements(a, 1e-4, inc, 0.3, 0.2, 0.0)
    od, wd, Md = ref.secular_j2_rates(r, v)
    assert abs(np.degrees(od) * DAY - 0.9856) < 0.01
    # the engine turns the orbit normal at the same rate
    p = jnp.asarray(np.concatenate([r, v]))
    r1, v1 = D.kepler_j2_propagate(p[:3], p[3:], 86400.0, ref.MU_EARTH, 32, ref.J2_EARTH, ref.R_EARTH)
    h0, h1 = np.cross(r, v), np.cross(np.asarray(r1), np.asarray(v1))
    n0, n1 = np.array([-h0[1], h0[0]]), np.array([-h1[1], h1[0]])
    dOmega = np.degrees(np.arctan2(n0[0] * n1[1] - n0[1] * n1[0], n0 @ n1))
    assert abs(dOmega - 0.9856) < 0.01


def test_engine_equals_element_form_state_and_stm():
    s = scenario()
    m = sc.build_model(s)
    em = eng.model_from_scenario(s)
    t = np.array([0.0, 7200.0, 2.5 * DAY, 9 * DAY, 14 * DAY])
    x_e = np.array([np.asarray(E.spacecraft_state(em, ti, em.p_nom)) for ti in t])
    x_r = np.concatenate(m.spacecraft(t, m.p_nom), axis=1)
    assert np.abs(x_e - x_r).max() < 1e-7                                      # km, km/s: round-off of the element round trip
    assert np.abs(x_e[0] - m.p_nom).max() < 1e-9                               # the epoch state is p
    J_e = np.array([np.asarray(jax.jacfwd(lambda p, ti=ti: E.spacecraft_state(em, ti, p))(em.p_nom)) for ti in t])
    J_r = m.state_jacobian(t)
    assert np.abs(J_e[0] - np.eye(6)).max() < 1e-12
    for k in range(1, len(t)):
        assert np.abs(J_e[k] - J_r[k]).max() / np.abs(J_r[k]).max() < 1e-6


def test_no_singularity_for_circular_equatorial_orbit():
    """In the rotation form there is nothing singular at e = 0 or i = 0 (the classical elements are): the STM is finite and
    the equatorial circular orbit keeps its radius and moves at the J2-corrected rate."""
    a = 42164.0
    p = jnp.asarray([a, 0.0, 0.0, 0.0, np.sqrt(ref.MU_EARTH / a), 0.0])
    f = lambda q, t: jnp.concatenate(D.kepler_j2_propagate(q[:3], q[3:], t, ref.MU_EARTH, 32, ref.J2_EARTH, ref.R_EARTH))
    J = jax.jacfwd(f)(p, 5 * DAY)
    assert np.all(np.isfinite(np.asarray(J)))
    x = f(p, 5 * DAY)
    assert abs(np.linalg.norm(np.asarray(x[:3])) - a) < 1e-6
    od, wd, Md = ref.secular_j2_rates(np.asarray(p[:3]), np.asarray(p[3:]))
    expected = (Md + od + wd) * 5 * DAY                                        # mean anomaly + node + perigee advance the in-plane angle
    diff = (np.arctan2(float(x[1]), float(x[0])) - expected + np.pi) % (2 * np.pi) - np.pi
    assert abs(diff) < 1e-6


def test_knowledge_matches_full_j2_better_than_two_body():
    """GEO-like orbit, 14 days: the secular model reproduces the knowledge of the full J2 integration (reference, DOP853)
    to a fraction of a per cent, where two-body is off by a few per cent."""
    kw = dict(perigee_radii=6.6, apogee_radii=6.7, inclination_deg=5.0)
    s = scenario(True, **kw)
    m = sc.build_model(s)
    mf = ref.GeoModel(**{**m.__dict__, "j2_mode": "full", "_dense": None})
    passes = sc.build_passes(s)
    t = 14 * DAY
    full = np.array(ref.rtn_from_covariance(mf, ref.covariance(mf, sc.clip_passes(passes, t)), t))
    sec = np.array(sc.knowledge_rtn(s, t))
    two = np.array(sc.knowledge_rtn(scenario(False, **kw), t))
    assert np.abs(sec / full - 1).max() < 0.005
    assert np.abs(two / full - 1).max() > 0.02


def test_evolution_runs_with_j2_and_is_consistent():
    s = scenario(days=6.0)
    ev = sc.evolution(s, grid_hours=6.0)
    assert np.all(np.isfinite(ev.sigma_rtn)) and ev.sigma_rtn[-1].sum() > 0
    k = sc.knowledge_rtn(s, 6.0 * DAY)
    j = int(np.searchsorted(ev.t, 6.0 * DAY))
    assert np.allclose(ev.sigma_rtn[min(j, len(ev.t) - 1)], k, rtol=2e-3)


def test_schedule_uses_the_corrected_anomaly_rate_and_describe_mentions_j2():
    s, s0 = scenario(True), scenario(False)
    trk = s.tracking[0]
    t, t0 = sc.orbit_slots(s, trk), sc.orbit_slots(s0, trk)
    assert 0 < np.abs(t - t0)[-3:].max() < 120.0         # a few seconds to a minute after six revolutions
    assert "secular J2" in sc.describe(s) and "secular J2" not in sc.describe(s0)


def test_errors():
    with pytest.raises(ValueError, match="Earth orbiter"):
        sc.build_model(scenario().with_spacecraft(dynamics="kepler"))


def test_manoeuvre_and_second_body_with_j2():
    from gogo.settings import ManoeuvreSettings, AccelerationNoiseSettings
    s = W(scenario(days=6.0), manoeuvres=(man(time_days=3.0, dv_kms=(0.0, 1e-3, 0.0), sigma_kms=1e-5),),
                accel_noise=(AccelerationNoiseSettings.preset("earth_orbit"),))
    ev = sc.evolution(s, grid_hours=6.0)
    assert np.all(np.isfinite(ev.sigma_rtn))
