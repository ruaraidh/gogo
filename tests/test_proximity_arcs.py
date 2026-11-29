"""Sequences of arcs joined by impulsive manoeuvres on the numerical backend and in the proximity model: the cache against an independent
DOP853 integration (state and the sensitivities to the manoeuvre sizes), the design of a chain of arcs through waypoints, the parameter layout of the
proximity model with manoeuvres, and the rectangle sequence of a flyby scenario."""
import numpy as np
import jax.numpy as jnp
import pytest
from dataclasses import replace
from scipy.integrate import solve_ivp

from gogo import proximity as X
from core_api import E, param_rotation
from gogo.core import numeric as N
from gogo.proximity import AsteroidSettings
from gogo.settings import StationSettings, TrackingSettings, ManoeuvreSettings, ExecutionError
from states import proximity_pair, prox_scenario, a_station, a_tracking_preset, an_accel_noise

DAY = 86400.0
GM = 4e-9


def central(t, y):
    r = y[:3]
    return np.concatenate([y[3:], -GM * r / np.linalg.norm(r) ** 3])


def reference(x0, man_t, man_dv, ts):
    """Independent integration with the velocity changes applied at their times (DOP853, tight tolerances)."""
    out, y, t0 = [], np.array(x0, float), 0.0
    bounds = list(man_t) + [ts[-1]]
    ts = np.asarray(ts)
    for j, tb in enumerate(bounds):
        sel = ts[(ts >= t0) & ((ts < tb) | (j == len(bounds) - 1))]
        s = solve_ivp(central, (t0, tb), y, method="DOP853", rtol=1e-13, atol=1e-16, t_eval=sel if len(sel) and sel[-1] == tb else np.append(sel, tb))
        out.append(s.y.T[:len(sel)])
        y, t0 = s.y[:, -1].copy(), tb                                   # the state at tb (the last t_eval point)
        if j < len(man_t):
            y[3:] += man_dv[j]
    return np.concatenate(out)


X0 = np.array([5.0, -8.0, 3.0, 2e-5, 6e-5, -1e-5])
MT = np.array([2.0 * DAY, 4.0 * DAY])
MDV = np.array([[1e-5, -2e-5, 0.5e-5], [-3e-5, 1e-5, 2e-5]])
FORCE = N.CENTRAL


def test_arcs_state_and_manoeuvre_columns_match_an_independent_integration():
    h = N.grid_step(np.diff([0.0, *MT, 6 * DAY]), 800.0)
    tr = N.propagate_arcs(FORCE, X0, [GM], MT, MDV, 6 * DAY, h)
    ts = np.array([0.5, 1.9999, 2.0, 2.5, 3.9, 4.0, 5.2, 6.0]) * DAY
    ref = reference(X0, MT, MDV, ts)
    got = np.array([np.asarray(N.interpolate(tr, t)[0]) for t in ts])
    assert np.abs(got[:, :3] - ref[:, :3]).max() < 1e-6                    # km on 10 km, 6 days, 5 manoeuvre events of cm/s
    assert np.abs(got[:, 3:] - ref[:, 3:]).max() < 1e-12
    # sensitivities to the manoeuvre sizes against central differences of the independent integration
    eps = 1e-8
    for j in range(2):
        for ax in range(3):
            dp, dm = MDV.copy(), MDV.copy()
            dp[j, ax] += eps; dm[j, ax] -= eps
            fd = (reference(X0, MT, dp, ts) - reference(X0, MT, dm, ts)) / (2 * eps)
            col = 6 + 1 + 3 * j + ax
            an = np.array([np.asarray(N.interpolate(tr, t)[1])[:, col] for t in ts])
            assert np.abs(an - fd).max() < 2e-4 * max(1.0, np.abs(fd).max()), (j, ax)
    # a manoeuvre does not act before its time
    assert np.all(np.asarray(N.interpolate(tr, 1.0 * DAY)[1])[:, 7:] == 0.0)


def test_arcs_need_manoeuvres_on_the_grid_and_grid_step_finds_one():
    with pytest.raises(ValueError):
        N.propagate_arcs(FORCE, X0, [GM], MT, MDV, 6 * DAY, 777.0)
    h = N.grid_step([3 * DAY, 4 * DAY, 2 * DAY], 700.0)
    assert h <= 700.0 and all(abs(x / h - round(x / h)) < 1e-9 for x in (3 * DAY, 4 * DAY, 2 * DAY))


AST = AsteroidSettings(elements=(0.9223, 0.1914, 3.34, 203.9, 126.7, 60.0), gm_km3s2=GM, area_to_mass_m2kg=0.0, cr_sigma=0.0)


def test_design_sequence_hits_the_waypoints_and_matches_an_independent_integration():
    E_ = X.sun_frame(proximity_pair(AST)[0])
    W = np.array([x[0] * E_[0] + x[1] * E_[1] + x[2] * E_[2] for x in ([1.0, -8.0, -6.0], [1.0, 8.0, -6.0], [1.0, 8.0, 6.0])])
    d = X.design_sequence(*proximity_pair(AST), W, [2, 3], continuation=(0.0, 0.5, 1.0))
    ts = np.array([0.0, 2 * DAY, 5 * DAY])
    ref = reference(d["x0"], d["man_t"], d["man_dv"], ts)                 # no SRP (area 0), so the model is central gravity
    assert np.abs(ref[:, :3] - W).max() < 1e-6
    assert d["man_dv"].shape == (1, 3) and np.linalg.norm(d["man_dv"]) > 1e-6


def scenario(days=6.0, sig=1e-6, gain=0.01):
    ast = replace(AST, rel_state_km_kms=tuple(X0), step_s=800.0)
    base = prox_scenario(ast, stations=(a_station(),), start_epoch="2030-01-01T00:00:00",
                           tracking=(a_tracking_preset("deep_space", pass_hours=6.0, shared_range_bias_sigma_km=1e-2),), duration_days=days)
    mans = tuple(X.manoeuvre_settings(dict(man_t=[t], man_dv=[dv]), ExecutionError(sig, gain))[0] for t, dv in zip(MT, MDV))
    return base.with_spacecraft("spacecraft", manoeuvres=mans)


def test_proximity_model_layout_and_state_with_manoeuvres():
    s = scenario()
    m = E.model_from_scenario(s)
    assert m.trajectory.caches and len(m.trajectory.t_imp) == 2
    p = np.asarray(m.p_nom)
    B = param_rotation(m)                                                              # the model's parameters are ICRF; X0 is ecliptic
    assert np.allclose((B.T @ p)[:6], X0) and np.isclose(p[6], GM)
    assert m.bias_base == 14 + 6 and p.shape[0] == 14 + 6 + 1                         # [rel 6, GM, Cr, body 6, dv 6, biases]
    S = np.asarray(m.scale)
    assert S[14, 14] > 0                    # execution error prior on the first velocity change
    ts = np.array([1.0, 2.5, 4.5, 5.9]) * DAY
    got = np.array([np.asarray(E.spacecraft_state(m, t, m.p_nom)) for t in ts])
    # the reference in ecliptic axes, as the reported states, with didi's forces (step G2): the body's gravity and the Sun's tide (no pressure:
    # the area is zero), the body on its own orbit
    from didi_oracle import relative_motion
    ast = X.asteroid_view(s.small_body, s.spacecraft[0])
    ref = relative_motion(X0, X.body_state(ast), GM, 0.0, 0.0, MT, (B.T @ np.asarray(m.p_nom))[14:20].reshape(2, 3), ts)
    assert np.abs(got[:, :6] - got[:, 6:] - ref).max() < 1e-6                           # relative state


def test_proximity_knowledge_with_manoeuvres_runs_and_execution_errors_cost_knowledge():
    out = []
    for sig in (1e-7, 1e-4):
        s = scenario(sig=sig, gain=0.0)
        s = replace(s, links=(__import__("gogo.settings", fromlist=["LinkSettings"]).LinkSettings(
            "spacecraft", "asteroid", range_sigma_km=1e-4, angle_sigma_rad=1e-4, sample_s=600.0, period_hours=24.0, duration_hours=6.0),))
        m, pp = E.model_from_scenario(s), E.passes_from_scenario(s)
        k = X.parameter_knowledge(s, s.t_end)
        out.append(float(np.sqrt(np.trace(k["rel"][:3, :3]))))
        assert np.isfinite(k["GM"]) and k["body"].shape == (6, 6)
    assert out[1] >= out[0]


# ------------------------------------------------------------------ arbitrary arc sequences (Sun frame)
APO = AsteroidSettings(elements=(0.9223, 0.1914, 3.34, 203.9, 126.7, 0.0), position_sigma_km=100.0, velocity_sigma_kms=1e-5,
                       gm_km3s2=4.0e-9, gm_rel_sigma=0.5, cr=1.0, cr_sigma=0.2, area_to_mass_m2kg=0.005)


def test_arc_sequence_through_arbitrary_waypoints_hits_them_in_the_sun_frame():
    pts = [(30.0, -20.0, 0.0), (25.0, 10.0, 15.0), (35.0, 30.0, -10.0), (30.0, -5.0, 5.0)]
    d = X.arc_sequence(*proximity_pair(APO), pts, (3.0, 4.0, 3.0))
    Ef = d["frame"]
    assert d["x_sun_km"] is None and len(d["man_t"]) == 2
    for j, t in enumerate(np.concatenate([[0.0], np.cumsum([3.0, 4.0, 3.0]) * DAY])):
        got = np.asarray(N.interpolate(d["traj"], t)[0])[:3]
        assert np.allclose(Ef @ got, pts[j], atol=1e-6)                          # sunward, y, z coordinates of the waypoints
    assert all(a["side"] == "sun" for a in d["arcs"]) and d["warnings"] == []


def test_arc_sequence_solves_the_height_for_a_closest_approach():
    d = X.arc_sequence(*proximity_pair(APO), [(None, -10.0, -8.0), (None, 10.0, 8.0), (None, 10.0, -8.0), (None, -10.0, 8.0)], (3.0, 3.0, 3.0),
                       closest_km={0: 3.0}, radius_km=0.17, warn=False)
    assert abs(d["arcs"][0]["altitude_km"] - 3.0) < 5e-3 and d["x_sun_km"] > 0.17


def test_arc_sequence_warns_about_an_impact_and_a_manoeuvre_inside_a_pass_and_validates_input():
    with pytest.warns(UserWarning, match="inside the body"):
        X.arc_sequence(*proximity_pair(APO), [(-8.0, -8.0, 0.0), (8.0, 8.0, 0.0), (8.0, -8.0, 4.0)], (6.0, 6.0), radius_km=6.0)      # straight through a 6 km body
    pts = [(2.0, -12, -9), (2.0, 12, 9), (2.0, 12, -9), (2.0, -12, 9), (2.0, -12, -9)]               # arc 2 comes out on the far side
    with pytest.warns(UserWarning, match="mirror"):
        X.arc_sequence(*proximity_pair(APO), pts, (3, 3, 3, 3))
    scn = prox_scenario(replace(APO, rel_state_km_kms=(10.0, 0, 0, 0, 1e-5, 0)), stations=(a_station(),), start_epoch="2030-01-01T00:00:00",
                          tracking=(a_tracking_preset("deep_space", pass_hours=23.0),), duration_days=12.0)
    with pytest.warns(UserWarning, match="ground tracking pass"):
        X.arc_sequence(*proximity_pair(APO), [(30.0, -20.0, 0.0), (25.0, 10.0, 15.0), (35.0, 30.0, -10.0)], (3.0, 4.0), scn=scn)
    with pytest.raises(ValueError):
        X.arc_sequence(*proximity_pair(APO), [(None, 0.0, 0.0), (30.0, 5.0, 0.0)], (3.0,))                                              # x=None needs a constraint
