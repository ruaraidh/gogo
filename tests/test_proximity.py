"""Proximity operations around a small body: the relative arc (gravity + cannonball SRP) against an independent adaptive DOP853
integration, the heliocentric composition, the dynamic parameters GM and Cr, the observables (ground, lidar range, optical angles)
and the separation of body and relative state, the prior forms, and the errors."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from dataclasses import replace

from gogo import reference as ref, scenario as sc, proximity as X
from core_api import eng
from core_api import E
from gogo.core import dynamics as D
from gogo.core import arc_cache as N
from gogo.settings import StationSettings, TrackingSettings, LinkSettings, AccelerationNoiseSettings
from gogo.proximity import AsteroidSettings


from dataclasses import replace as _replace
from states import proximity_pair, prox_scenario, a_station, a_tracking_preset, an_accel_noise


def icrf(x):
    """A heliocentric or relative state of the proximity description (ecliptic axes) in the model's ICRF axes (the core works in ICRF)."""
    from gogo import frames
    R = frames.obliquity_matrix(np.radians(frames.OBLIQUITY_J2000_DEG)).T
    x = np.asarray(x, float)
    return np.concatenate([R @ x[:3], R @ x[3:]])


def icrf_inv(v):
    from gogo import frames
    return frames.obliquity_matrix(np.radians(frames.OBLIQUITY_J2000_DEG)) @ np.asarray(v, float)


def W(scn, **kw):
    """Scenario with spacecraft-level fields (manoeuvres, accel_noise) replaced."""
    return scn.with_spacecraft("spacecraft", **kw)

DAY = 86400.0
AST0 = AsteroidSettings(elements=(1.1, 0.2, 5.0, 60.0, 100.0, 210.0))
AST = replace(AST0, rel_elements=X.terminator_elements(proximity_pair(AST0)[0], 1.5, 0.02))
AST_V = X.asteroid_view(*proximity_pair(AST))        # the engine description of the pair
LINK = LinkSettings("spacecraft", "asteroid", range_sigma_km=1e-4, angle_sigma_rad=1e-4, sample_s=600.0, period_hours=24.0, duration_hours=6.0)


def scenario(ast=AST, links=(LINK,), days=30.0, **kw):
    return prox_scenario(ast, stations=(a_station(),), start_epoch="2030-01-01T00:00:00",
                           tracking=(a_tracking_preset("deep_space", pass_hours=6.0),), links=links, duration_days=days, **kw)


@pytest.fixture(scope="module")
def full():
    s = scenario()
    return s, E.model_from_scenario(s), E.passes_from_scenario(s)


def test_scenario_carrier_places_both_bodies_at_the_body_state():
    s = scenario()
    base = E.model_from_scenario(X.geometry_scenario(s))
    xa = icrf(X.body_state(AST_V))
    assert s.n_bodies == 2
    assert np.abs(np.asarray(base.p_nom[:6]) - xa).max() < 1e-6 * np.abs(xa).max()      # frame round trip
    assert np.abs(np.asarray(base.p_nom[6:12]) - xa).max() < 1e-6 * np.abs(xa).max()


def test_terminator_orbit_normal_points_to_the_sun():
    el = X.terminator_elements(proximity_pair(AST0)[0], 2.0, 0.0)
    r, v = ref.state_from_elements(2.0, 0.0, np.radians(el[2]), np.radians(el[3]), 0.0, 0.0, AST0.gm_km3s2)
    h = np.cross(r, v)
    assert np.dot(h / np.linalg.norm(h), X.sun_direction(proximity_pair(AST0)[0])) > 1 - 1e-12


def test_srp_acceleration_and_direction():
    f = X.force(AST_V, 30 * DAY)
    xa = X.body_state(AST_V)
    # at t = 0, r = 0 gives a singular gravity: use the SRP part only through GM = 0
    a = np.asarray(f.acc(0.0, jnp.asarray([1.0, 0.0, 0.0]), jnp.zeros(3), jnp.asarray([0.0, 1.0])))
    d = np.linalg.norm(xa[:3] + np.array([1.0, 0, 0]))
    expect = AST.area_to_mass_m2kg * 4.56e-6 * 1e-3 * (ref.AU / d) ** 2
    assert abs(np.linalg.norm(a) / expect - 1) < 1e-12
    assert np.dot(a / np.linalg.norm(a), (xa[:3] + [1.0, 0, 0]) / d) > 1 - 1e-12          # away from the Sun
    a2 = np.asarray(f.acc(0.0, jnp.asarray([1.0, 0.0, 0.0]), jnp.zeros(3), jnp.asarray([0.0, 2.0])))
    assert abs(np.linalg.norm(a2) / np.linalg.norm(a) - 2) < 1e-12                          # linear in Cr


def test_relative_arc_state_and_sensitivities_against_independent_dop853(full):
    from scipy.integrate import solve_ivp
    s, m, _ = full
    ast = AST_V
    xr, xa = icrf(X.relative_state(ast)), icrf(X.body_state(ast))          # the model's axes: the independent integration runs in them too
    from didi.constants import AU_KM, C_LIGHT_M_S, SOLAR_FLUX_W_M2
    from didi.ephemeris import body_gm
    k_srp = ast.area_to_mass_m2kg * SOLAR_FLUX_W_M2 / C_LIGHT_M_S * 1e-3 * AU_KM ** 2        # didi's radiation pressure (step G2)
    mu_s = body_gm("sun")

    def run(x0, gm, cr, t):
        """Independent: pure numpy right-hand side, the body's heliocentric two-body motion integrated together with the relative arc."""
        y0 = np.concatenate([xa, x0])

        def rhs2(tt, y):
            ra, r = y[:3], y[6:9]
            rs = ra + r
            return np.concatenate([y[3:6], -ref.MU_SUN * ra / np.linalg.norm(ra) ** 3, y[9:12],
                                   -gm * r / np.linalg.norm(r) ** 3 + cr * k_srp * rs / np.linalg.norm(rs) ** 3
                                   + mu_s * ((-ra - r) / np.linalg.norm(ra + r) ** 3 + ra / np.linalg.norm(ra) ** 3)])     # the Sun's tide
        return solve_ivp(rhs2, (0, t), y0, method="DOP853", rtol=1e-13, atol=1e-15).y[6:, -1]

    t = 11.3 * DAY
    x, Psi = N.interpolate(m.trajectory.caches[0], t)
    ref_x = run(xr, ast.gm_km3s2, ast.cr, t)
    assert np.abs(np.asarray(x) - ref_x).max() < 1e-9                                        # km (sub-micrometre) over 11 d
    # Cr: a step of 1e-3. The pressure is linear in Cr, and the column's error falls from 4.5e-3 to 1.0e-4, 6.1e-5, 4.1e-6, 1.4e-7 for steps
    # of 1e-7 to 1e-3 (rounding), then the orbit's own non-linearity shows (2.3e-6 at 1e-2); measured with didi's forces (step G2)
    for j, dp in ((6, 1e-6 * ast.gm_km3s2), (7, 1e-3)):
        th = [ast.gm_km3s2, ast.cr]
        up, dn = list(th), list(th)
        up[j - 6] += dp
        dn[j - 6] -= dp
        fd = (run(xr, *up, t) - run(xr, *dn, t)) / (2 * dp)
        assert np.abs(np.asarray(Psi[:, j]) - fd).max() / np.abs(fd).max() < 1e-5          # FD truncation limited
    for k in (0, 4):                                                                          # epoch state columns
        d = np.zeros(6)
        d[k] = 1e-6 if k < 3 else 1e-11
        fd = (run(xr + d, ast.gm_km3s2, ast.cr, t) - run(xr - d, ast.gm_km3s2, ast.cr, t)) / (2 * d[k])
        assert np.abs(np.asarray(Psi[:, k]) - fd).max() / np.abs(fd).max() < 1e-5


def test_heliocentric_state_is_body_plus_relative_and_columns(full):
    s, m, _ = full
    t = 7.7 * DAY
    x = np.asarray(m.trajectory.state(t, m.p_nom))                                          # the model's states: ICRF
    xa = icrf(X.body_state(AST_V))
    ka = np.concatenate([np.asarray(a) for a in D.kepler_propagate(jnp.asarray(xa[:3]), jnp.asarray(xa[3:]), t, ref.MU_SUN, 40)])
    assert np.abs(x[6:] - ka).max() < 1e-6                                                    # km, km/s
    rel, _ = N.interpolate(m.trajectory.caches[0], t)
    assert np.abs((x[:6] - x[6:]) - np.asarray(rel)).max() < 1e-7
    J = np.asarray(jax.jacfwd(lambda p: m.trajectory.state(t, p))(m.p_nom))                    # (12, n)
    assert J.shape == (12, 14)
    # the body's state moves the spacecraft as much as the body, plus its effect on the relative motion (the Sun's tide and the direction
    # of the radiation pressure, which didi models: step G2): that part is the cache's body columns
    rel_body = np.asarray(N.interpolate(m.trajectory.caches[0], t)[1])[:, -6:]
    assert np.abs(J[:6, 8:14] - J[6:, 8:14] - rel_body).max() < 1e-12 * np.abs(J[6:, 8:14]).max() and np.abs(rel_body).max() > 0
    assert np.abs(J[6:, :8]).max() == 0                                                      # the body does not depend on the relative arc
    assert np.abs(J[:6, :6] - np.asarray(N.interpolate(m.trajectory.caches[0], t)[1])[:, :6]).max() < 1e-12
    x_ecl = np.asarray(E.spacecraft_state(m, t, m.p_nom))                                     # reported (ecliptic) by the test adapter
    assert np.abs(x_ecl[6:] - np.concatenate([icrf_inv(ka[:3]), icrf_inv(ka[3:])])).max() < 1e-6


def test_lidar_and_optical_separate_relative_state_and_learn_gm_and_cr(full):
    s, m, p = full
    t = 30 * DAY
    s0 = scenario(links=())
    m0, p0 = E.model_from_scenario(s0), E.passes_from_scenario(s0)
    a, b = X.parameter_knowledge(s0, t), X.parameter_knowledge(s, t)
    assert b["GM_rel"] < 0.05 * a["GM_rel"] and b["Cr"] < 0.2 * a["Cr"]                       # links nail the relative orbit
    assert b["GM_rel"] < 1e-4 and a["GM_rel"] < 0.5 * 0.1                                     # GM learned from the 50 % prior
    ra = sc.state_covariance(s0, t, body="spacecraft", relative_to="asteroid")
    rb = sc.state_covariance(s, t, body="spacecraft", relative_to="asteroid")
    sa, sb = np.sqrt(np.trace(ra.P[:3, :3])), np.sqrt(np.trace(rb.P[:3, :3]))
    assert sb < 0.2 * sa
    # the heliocentric position of the body hardly benefits: ground tracking still carries it
    ba = np.sqrt(np.trace(sc.state_covariance(s0, t, body="asteroid").P[:3, :3]))
    bb = np.sqrt(np.trace(sc.state_covariance(s, t, body="asteroid").P[:3, :3]))
    assert bb <= ba * (1 + 1e-6)


def test_dynamic_parameters_can_be_held(full):
    s, _, p = full
    s_fixed = scenario(ast=replace(AST, gm_rel_sigma=0.0, cr_sigma=0.0))
    fixed = E.model_from_scenario(s_fixed)
    free = E.model_from_scenario(s)
    kf, kr = np.asarray(E.knowledge_rtn_at(fixed, p, 30 * DAY)), np.asarray(E.knowledge_rtn_at(free, p, 30 * DAY))
    assert (kf <= kr * (1 + 1e-9)).all()
    assert X.parameter_knowledge(s_fixed, 30 * DAY)["GM"] < 1e-20


def test_prior_forms_agree():
    xr, xa = X.relative_state(AST_V), X.body_state(AST_V)
    P_rel = np.diag([0.05] * 3 + [1e-6] * 3) ** 2
    P_ast = np.diag([100.0] * 3 + [1e-5] * 3) ** 2
    a = E.model_from_scenario(scenario())
    b = E.model_from_scenario(scenario(ast=replace(AST, rel_covariance=tuple(map(tuple, P_rel)), covariance=tuple(map(tuple, P_ast)))))
    Sa, Sb = np.asarray(a.scale), np.asarray(b.scale)
    assert np.abs(Sa @ Sa.T - Sb @ Sb.T).max() < 1e-12 * np.abs(Sa @ Sa.T).max()
    c = E.model_from_scenario(scenario(ast=replace(AST, rel_elements_sigma=(0.01, 1e-3, 0.01, 0.01, 0.01, 0.01),
                                                    elements_sigma=(1e3, 1e-6, 1e-5, 1e-5, 1e-5, 1e-5))))
    Sc = np.asarray(c.scale)
    assert np.isfinite(Sc).all() and np.abs(Sc[:6, :6]).max() > 0 and abs(Sc[6, 6] - 0.5 * AST.gm_km3s2) < 1e-20
    d = E.model_from_scenario(scenario(ast=replace(AST, state_km_kms=tuple(xa), rel_state_km_kms=tuple(xr))))
    assert np.abs(np.asarray(d.p_nom) - np.asarray(a.p_nom)).max() < 1e-9 * np.abs(np.asarray(a.p_nom)).max()


def test_shared_bias_and_evolution_run(full):
    s, m, p = full
    s2 = replace(s, tracking=(replace(s.tracking[0], shared_doppler_bias_sigma_kms=1e-7),))
    m2 = E.model_from_scenario(s2)
    assert m2.bias_base == 14 and m2.p_nom.shape[0] == 14 + 1 * m2.bias_dim
    ev = sc.evolution(replace(s, duration_days=6.0), grid_hours=12.0, covariance=True)
    rel = ev.relative("asteroid", "spacecraft")
    assert rel.P.shape[-2:] == (6, 6) and np.isfinite(rel.P).all() and ev.n_bodies == 2


def test_errors_say_what_to_change():
    s = scenario()
    sp = s.spacecraft[0]
    with pytest.raises(ValueError, match="random accelerations"):
        W(s, accel_noise=(an_accel_noise(),))
    with pytest.raises(ValueError, match="more than one spacecraft.*not supported yet"):
        replace(s, spacecraft=(sp, replace(sp, name="second")))
    with pytest.raises(ValueError, match="needs the small body"):
        replace(s, small_body=None)
    with pytest.raises(ValueError, match="is the NAME of the small body"):
        replace(sp, origin="sun")
    with pytest.raises(ValueError, match="origin='asteroid'"):
        replace(s, spacecraft=(replace(sp, origin="elsewhere"),))
    with pytest.raises(ValueError, match="needs `srp="):
        replace(s, spacecraft=(replace(sp, srp=None),))
    with pytest.raises(ValueError, match="needs spacecraft with dynamics='proximity'"):
        replace(s, spacecraft=(replace(sp, dynamics="kepler", origin="sun"),))


def test_describe_mentions_the_proximity_model():
    txt = sc.describe(scenario())
    assert "Small body" in txt and "cannonball SRP" in txt and "Link         spacecraft -> asteroid" in txt and "Prior (1s)" not in txt
