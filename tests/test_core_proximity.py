"""Redesign phase 4: the cached numeric segment and proximity operations in `gogo.core`, with a heliocentric arc handed over at arrival.

Held to the golden record of the legacy engine (both proximity cases), `jax.jacfwd` of the composition (the chain rule through the cache and
the handover) and an independent DOP853 integration of the whole flight: heliocentric Kepler arcs of the spacecraft and the small body, then
the relative motion with point-mass gravity, solar pressure and manoeuvres."""
from dataclasses import replace

import numpy as np
from didi.constants import AU_KM, C_LIGHT_M_S, SOLAR_FLUX_W_M2
from didi.ephemeris import body_gm as _didi_gm

MU_SUN_DIDI = _didi_gm("sun")
import jax
import jax.numpy as jnp
import pytest
from scipy.integrate import solve_ivp

from gogo import proximity as prox, reference as ref
from gogo.core import information as I
from gogo.core.compile import Handover, arrival_bodies, compile_model, compile_trajectory
from golden import cases, compare, outputs

DAY, HOUR = 86400.0, 3600.0
T_ARR = 2.0 * DAY
X_REL = np.array([2000.0, 500.0, -300.0, 2e-4, -1e-4, 5e-5])           # the spacecraft relative to the body at the epoch of the cruise


def err(a, b):
    return compare.error("x.P", a, b)


def col_err(a, b):
    """Largest error of the columns of a against b, each relative to the largest entry of its column of b (all-zero columns must be zero)."""
    a, b = np.asarray(a), np.asarray(b)
    scale = np.abs(b).max(axis=0)
    return float(np.max(np.abs(a - b).max(axis=0) / np.where(scale > 0, scale, 1.0)))


# ------------------------------------------------------------------------------------------------------------------------ parity
@pytest.mark.parametrize("name", ("proximity", "proximity_manoeuvres"))
def test_evolution_matches_the_legacy_record(name):
    want = {k: v for k, v in np.load(cases.__file__.replace("cases.py", f"data/{name}.npz")).items() if k.startswith("evolution.")}
    got = outputs.record(outputs.CoreEngine(), cases.CASES[name](), ())
    bad = compare.compare(got, want, cases.RTOL[cases.FAMILY[name]])
    assert not bad, f"{name}: " + ", ".join(f"{k} {e:.2e}" for k, e in bad)


# ------------------------------------------------------------------------------------------------------------------------ the structure
def test_the_spacecraft_is_the_body_plus_a_cached_relative_arc():
    c = compile_trajectory(cases.CASES["proximity_manoeuvres"]())
    reg, traj = c.registry, c.trajectory
    assert [p.kind for p in reg] == ["state", "dynamic", "state", "impulse", "impulse"]
    assert reg.names[6:8] == ("GM", "Cr") and reg.n == 8 + 6 + 6
    ch0, ch1 = traj.chains
    assert ch0.relative and not ch0.handover and ch0.base == 1 and not ch1.relative
    assert len(ch0.cols) == 8 + 6 + 6 and len(traj.caches) == 1                     # + the body's state: didi's relative motion depends on it
    x, Psi = traj.x_and_psi(1.5 * DAY)
    assert x.shape == (12,) and Psi.shape == (12, reg.n)
    assert np.allclose(np.asarray(Psi[6:, :8]), 0.0)                                 # the body does not depend on the relative state, GM, Cr
    assert np.allclose(np.asarray(Psi[:6, 14:]), 0.0)                                # a later manoeuvre does not touch the earlier state


def test_the_chain_through_the_cache_equals_the_derivative_of_the_composition():
    traj = compile_trajectory(cases.CASES["proximity_manoeuvres"]()).trajectory
    for t in (1.0 * DAY, 4.0 * DAY, 7.0 * DAY):
        _, Psi = traj.x_and_psi(t)
        J = jax.jacfwd(lambda p: traj.state(t, p))(traj.p_nom)
        assert col_err(Psi, J) < 1e-12


def test_a_trajectory_with_caches_is_a_pytree_and_works_under_jit_and_vmap():
    traj = compile_trajectory(cases.CASES["proximity"]()).trajectory
    leaves, tree = jax.tree_util.tree_flatten(traj)
    back = jax.tree_util.tree_unflatten(tree, leaves)
    assert back.chains == traj.chains and len(back.caches) == 1
    ts = jnp.asarray([1.0, 3.0, 5.0]) * DAY
    xs = jax.jit(lambda tj, t: jax.vmap(lambda u: tj.x_and_psi(u)[0])(t))(traj, ts)
    assert xs.shape == (3, 12) and np.isfinite(np.asarray(xs)).all()


# ------------------------------------------------------------------------------------------------------------------------ handover
@pytest.fixture(scope="module")
def flight():
    scn = cases.CASES["proximity_manoeuvres"]()
    ast = prox.asteroid_view(scn.small_body, scn.spacecraft[0])
    xa = prox.body_state(ast)
    x_h = xa + X_REL
    model, src = compile_model(scn, bodies=arrival_bodies(x_h, (10.0, 1e-5), T_ARR))
    return scn, ast, xa, x_h, model, src


def _icrf(x):
    """An ecliptic state of the proximity description in the model's ICRF axes."""
    from gogo import frames
    R = frames.rotation("ecliptic", "equatorial")
    x = np.asarray(x, float)
    return np.concatenate([R @ x[:3], R @ x[3:]])


def oracle(scn, ast, p, reg, t, t_arr=T_ARR):
    """Spacecraft state relative to the small body at t for the parameters p (registry order), by DOP853: two-body arcs to the arrival, then the
    relative motion of the spacecraft about the body with its gravity, solar pressure and the manoeuvres. The body is integrated once,
    on its own, and the relative motion about it separately, so that the 1e8 km of the heliocentric state do not set the noise of the
    relative state."""
    sl = reg.slices
    x_h, xa = p[sl["spacecraft.state"]], p[sl["asteroid.state"]]
    GM, Cr = p[sl["dynamics"]]
    mans = sorted(((m.time_days * DAY, p[sl[f"spacecraft.manoeuvre[{i}]"]]) for i, m in enumerate(scn.manoeuvres)), key=lambda m: m[0])
    k = ast.area_to_mass_m2kg * SOLAR_FLUX_W_M2 / C_LIGHT_M_S * 1e-3 * AU_KM ** 2     # didi's radiation pressure (step G2)
    two = lambda s, u: np.concatenate([u[3:6], -ref.MU_SUN * u[:3] / np.linalg.norm(u[:3]) ** 3])
    body = solve_ivp(two, (0.0, scn.t_end), xa, method="DOP853", rtol=1e-13, atol=1e-10, dense_output=True).sol
    x_c, t_c = x_h, 0.0
    for tm, dv in (m for m in mans if m[0] < t_arr):                       # the manoeuvres before the arrival are made on the heliocentric arc
        x_c = solve_ivp(two, (t_c, tm), x_c, method="DOP853", rtol=1e-13, atol=1e-10).y[:, -1] + np.concatenate([np.zeros(3), dv])
        t_c = tm
    sc_arr = solve_ivp(two, (t_c, t_arr), x_c, method="DOP853", rtol=1e-13, atol=1e-10).y[:, -1]
    mans = [m for m in mans if m[0] > t_arr]

    def rhs(s, r):                                                         # didi's forces (step G2): the body, the Sun's tide, the pressure
        rb = body(s)[:3]
        rs, sun = rb + r[:3], -rb
        tide = MU_SUN_DIDI * ((sun - r[:3]) / np.linalg.norm(sun - r[:3]) ** 3 - sun / np.linalg.norm(sun) ** 3)
        return np.concatenate([r[3:], -GM * r[:3] / np.linalg.norm(r[:3]) ** 3 + Cr * k * rs / np.linalg.norm(rs) ** 3 + tide])

    r, t0 = sc_arr - body(t_arr), t_arr
    for tm, dv in mans + [(t, None)]:
        if tm > t:
            break
        r = solve_ivp(rhs, (t0, tm), r, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]
        t0 = tm
        if dv is not None:
            r = r + np.concatenate([np.zeros(3), dv])
    if t > t0:
        r = solve_ivp(rhs, (t0, t), r, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]
    return r


def test_the_handover_registry_and_chain(flight):
    scn, ast, xa, x_h, model, src = flight
    reg, traj = model.registry, model.trajectory
    assert [p.kind for p in reg] == ["state", "dynamic", "state", "impulse", "impulse"]
    ch = traj.chains[0]
    assert ch.handover and ch.arrive == 0 and float(traj.t_imp[0]) == T_ARR and len(ch.cols) == 2 + 6
    assert np.allclose(np.asarray(traj.p_nom[:6]), _icrf(x_h))                     # given in ecliptic axes, the model's parameter is ICRF


def test_before_the_arrival_the_spacecraft_is_on_its_own_heliocentric_arc(flight):
    scn, ast, xa, x_h, model, src = flight
    traj = model.trajectory
    t = 1.0 * DAY
    x, Psi = traj.x_and_psi(t)
    kep = traj.chains[0].segment.propagate(jnp.asarray(_icrf(x_h)), t)
    assert np.allclose(np.asarray(x[:6]), np.asarray(kep), rtol=1e-12)
    assert np.allclose(np.asarray(Psi[:6, 6:]), 0.0)                                   # it knows nothing of GM, Cr or the body yet


def test_the_state_is_continuous_at_the_arrival(flight):
    traj = flight[4].trajectory
    dt = 1e-3
    (xb, Pb), (xa_, Pa) = traj.x_and_psi(T_ARR - dt), traj.x_and_psi(T_ARR + dt)
    assert np.max(np.abs(np.asarray(xa_[:6] - xb[:6]))) < 2 * 25.0 * dt                # 2 ms of motion at 25 km/s: the state does not jump
    assert col_err(Pa[:6], Pb[:6]) < 1e-6


def test_the_chain_through_the_handover_equals_the_derivative_of_the_composition(flight):
    traj = flight[4].trajectory
    for t in (1.0 * DAY, 2.5 * DAY, 4.0 * DAY, 7.0 * DAY):
        _, Psi = traj.x_and_psi(t)
        J = jax.jacfwd(lambda p: traj.state(t, p))(traj.p_nom)
        assert col_err(Psi, J) < 1e-9


@pytest.mark.parametrize("t_days", (2.5, 4.0, 6.5))
def test_the_sensitivity_through_the_handover_equals_finite_differences_of_an_independent_integration(flight, t_days):
    scn, ast, xa, x_h, model, src = flight
    reg, traj = model.registry, model.trajectory
    t = t_days * DAY
    p0 = np.asarray(traj.p_nom)
    x, Psi_all = traj.x_and_psi(t)
    rel = np.asarray(x[:6] - x[6:])                                                   # relative to the body: the heliocentric sum would drown the effects in rounding
    assert np.max(np.abs(oracle(scn, ast, p0, reg, t) - rel)) < 1e-8 * np.abs(rel).max()
    steps = np.full(reg.n, 1e-6)
    steps[reg.slice_of("spacecraft.state")] = [100.0, 100.0, 100.0, 1e-5, 1e-5, 1e-5]
    steps[reg.slice_of("asteroid.state")] = [100.0, 100.0, 100.0, 1e-5, 1e-5, 1e-5]
    steps[reg.slice_of("dynamics")] = [5e-9, 1e-3]
    # GM: 5e-9 km^3/s^2, about the GM itself. Its effect on the relative state is small just after the arrival, so its column is limited by
    # rounding: with didi's forces (step G2) at 4 days the error falls from 6.5e-4 to 6.0e-5 to 1.5e-5 for steps of 5e-11, 5e-10, 5e-9, and no
    # larger step is meaningful; the other columns stay below 1e-6. Hence the tolerance 3e-5 (it was 1e-5 with gogo's earlier forces)
    Psi = np.asarray(Psi_all[:6] - Psi_all[6:])
    fd = np.stack([(oracle(scn, ast, p0 + steps[j] * np.eye(reg.n)[j], reg, t) - oracle(scn, ast, p0 - steps[j] * np.eye(reg.n)[j], reg, t)) / (2 * steps[j])
                   for j in range(reg.n)], axis=1)
    active = np.abs(fd).max(axis=0) > 0
    assert col_err(Psi[:, active], fd[:, active]) < 3e-5


def test_the_knowledge_of_a_cruise_followed_by_proximity_operations(flight):
    scn, ast, xa, x_h, model, src = flight
    t = np.array([1.0, 1.9, 2.1, 3.5, 7.0]) * DAY
    k = I.evolution(model, src, t)
    assert np.isfinite(k.P).all() and k.P.shape == (5, 12, 12)
    # the prior of the arrival state: nothing is known about GM or Cr before the arrival, the data in the cruise cannot reach them
    S = np.asarray(model.registry.S)
    Pq = np.asarray(I.parameter_covariance(model, src, 1.9 * DAY))
    Pp = S @ Pq @ S.T
    gm = model.registry.slice_of("dynamics").start
    assert np.isclose(Pp[gm, gm], S[gm, gm] ** 2, rtol=1e-9)
    # the same data later: the position knowledge at the end is better than at the arrival
    assert k.sigma_sky[-1] < k.sigma_sky[2]


T_ARR_LATE = 4.0 * DAY                                                  # after the first manoeuvre (day 3), before the second (day 5)


@pytest.fixture(scope="module")
def flight_late():
    scn = cases.CASES["proximity_manoeuvres"]()
    ast = prox.asteroid_view(scn.small_body, scn.spacecraft[0])
    xa = prox.body_state(ast)
    x_h = xa + X_REL
    model, src = compile_model(scn, bodies=arrival_bodies(x_h, (10.0, 1e-5), T_ARR_LATE))
    return scn, ast, xa, x_h, model, src


def test_a_manoeuvre_before_the_arrival_is_made_on_the_heliocentric_arc(flight_late):
    scn, ast, xa, x_h, model, src = flight_late
    reg, traj = model.registry, model.trajectory
    ch = traj.chains[0]
    assert [p.kind for p in reg] == ["state", "dynamic", "state", "impulse", "impulse"]
    assert ch.handover and ch.arrive == 0 and float(traj.t_imp[0]) == T_ARR_LATE
    assert len(ch.impulses) == 1 and float(traj.t_imp[ch.impulses[0][1]]) == 3.0 * DAY          # tcm1 before the arrival: a heliocentric impulse
    assert len(ch.cols) == 2 + 3                                                                  # the cache has GM, Cr and tcm2 only


def test_the_chain_with_a_manoeuvre_before_the_arrival_equals_the_derivative_of_the_composition(flight_late):
    traj = flight_late[4].trajectory
    for t in (1.0 * DAY, 3.5 * DAY, 4.5 * DAY, 6.0 * DAY, 7.0 * DAY):
        _, Psi = traj.x_and_psi(t)
        J = jax.jacfwd(lambda p: traj.state(t, p))(traj.p_nom)
        assert col_err(Psi, J) < 1e-9


@pytest.mark.parametrize("t_days", (4.5, 6.5))
def test_the_sensitivity_with_a_manoeuvre_before_the_arrival_equals_finite_differences_of_an_independent_integration(flight_late, t_days):
    scn, ast, xa, x_h, model, src = flight_late
    reg, traj = model.registry, model.trajectory
    t = t_days * DAY
    p0 = np.asarray(traj.p_nom)
    x, Psi_all = traj.x_and_psi(t)
    rel = np.asarray(x[:6] - x[6:])
    assert np.max(np.abs(oracle(scn, ast, p0, reg, t, T_ARR_LATE) - rel)) < 1e-8 * np.abs(rel).max()
    steps = np.full(reg.n, 1e-6)
    steps[reg.slice_of("spacecraft.state")] = [100.0, 100.0, 100.0, 1e-5, 1e-5, 1e-5]
    steps[reg.slice_of("asteroid.state")] = [100.0, 100.0, 100.0, 1e-5, 1e-5, 1e-5]
    steps[reg.slice_of("dynamics")] = [5e-9, 1e-3]                                   # GM acts only a short time after the arrival: as large a step as is meaningful (see above)
    Psi = np.asarray(Psi_all[:6] - Psi_all[6:])
    fd = np.stack([(oracle(scn, ast, p0 + steps[j] * np.eye(reg.n)[j], reg, t, T_ARR_LATE) - oracle(scn, ast, p0 - steps[j] * np.eye(reg.n)[j], reg, t, T_ARR_LATE)) / (2 * steps[j])
                   for j in range(reg.n)], axis=1)
    active = np.abs(fd).max(axis=0) > 0
    assert active[reg.slice_of("spacecraft.manoeuvre[0]")].all()                      # the early manoeuvre reaches the relative state
    assert col_err(Psi[:, active], fd[:, active]) < 3e-5                                 # the GM column's rounding floor (see the handover test)


def test_the_early_manoeuvre_error_is_known_better_after_the_arrival_than_before(flight_late):
    scn, ast, xa, x_h, model, src = flight_late
    k = I.evolution(model, src, np.array([1.0, 2.9, 3.1, 7.0]) * DAY)
    assert np.isfinite(k.P).all()
    S = np.asarray(model.registry.S)
    sl = model.registry.slice_of("spacecraft.manoeuvre[0]")
    Pp = lambda t: (S @ np.asarray(I.parameter_covariance(model, src, t)) @ S.T)[sl, sl]
    assert np.trace(Pp(7.0 * DAY)) < np.trace(Pp(2.9 * DAY)) * (1.0 + 1e-9)             # data after the burn cannot make it worse known


def test_a_manoeuvre_at_the_arrival_is_ambiguous():
    scn = cases.CASES["proximity_manoeuvres"]()
    ast = prox.asteroid_view(scn.small_body, scn.spacecraft[0])
    with pytest.raises(ValueError, match="very epoch of the arrival"):
        compile_model(scn, bodies=arrival_bodies(prox.body_state(ast) + X_REL, (10.0, 1e-5), 3.0 * DAY))


def _arrival_scenario(arrival_s):
    """The proximity case as a settings scenario that cruises from the heliocentric state and arrives at `arrival_s`: what the interface lowers to."""
    scn = cases.CASES["proximity_manoeuvres"]()
    ast = prox.asteroid_view(scn.small_body, scn.spacecraft[0])
    x_h = tuple(float(c) for c in prox.body_state(ast) + X_REL)
    sp = replace(scn.spacecraft[0], dynamics="kepler", cartesian=x_h, kepler=None, keprad=None, origin="sun", axes="ecliptic", prior_sigma=(10.0, 1e-5),
                 prior_elements_sigma=None, prior_covariance=None)
    return replace(scn, spacecraft=(sp,), chain=Handover(arrival_s)), scn, x_h


@pytest.mark.parametrize("arrival_s", (T_ARR, T_ARR_LATE))
def test_the_arrival_chain_of_a_scenario_equals_the_explicit_bodies(arrival_s):
    arrive, scn, x_h = _arrival_scenario(arrival_s)
    assert hash(arrive.chain) == hash(Handover(arrival_s)) and not arrive.proximity and scn.proximity
    m1, s1 = compile_model(arrive)
    m2, s2 = compile_model(scn, bodies=arrival_bodies(x_h, (10.0, 1e-5), arrival_s))
    assert np.allclose(np.asarray(m1.trajectory.p_nom), np.asarray(m2.trajectory.p_nom), rtol=1e-12)
    t = np.array([1.0, 3.5, 6.0]) * DAY
    k1, k2 = I.evolution(m1, s1, t), I.evolution(m2, s1, t)                             # the same data: the windows of s2 follow a proximity nominal motion
    d = np.sqrt(np.einsum("tii->ti", k1.P))                                              # compare with each matrix scaled by its own sigmas
    assert np.abs((k1.P - k2.P) / (d[:, :, None] * d[:, None, :])).max() < 1e-7


def test_the_nominal_geometry_of_an_arrival_follows_the_chain():
    from gogo.core.nominal import nominal_model
    arrive, _, x_h = _arrival_scenario(T_ARR_LATE)
    nom = nominal_model(arrive)
    r, v = nom.spacecraft(np.array([0.0, 2.0 * DAY, 4.0 * DAY, 6.0 * DAY]))
    assert np.isfinite(r).all() and np.allclose(r[0], x_h[:3], rtol=1e-12)
    from gogo.scenario import all_windows
    assert all_windows(arrive)                                                              # the passes are scheduled from the same chain


def test_an_arrival_refuses_random_accelerations_and_a_missing_small_body():
    arrive, scn, _ = _arrival_scenario(T_ARR)
    from gogo import settings as S
    with pytest.raises(ValueError, match="random accelerations"):
        replace(arrive, spacecraft=(replace(arrive.spacecraft[0], accel_noise=(S.AccelerationNoiseSettings(sigma_kms2=1e-12, interval_hours=24.0),)),))
    with pytest.raises(ValueError, match="small_body"):
        replace(arrive, small_body=None)


# ------------------------------------------------------------------------------------------------------------------------ composition
def test_proximity_composes_with_latency():
    scn = cases.CASES["proximity_manoeuvres"]()
    late = replace(scn, tracking=tuple(replace(t, latency_s=3 * HOUR) for t in scn.tracking), links=tuple(replace(l, latency_s=3 * HOUR) for l in scn.links))
    model, s_late = compile_model(late)
    _, s_now = compile_model(scn)
    for t in (2.5 * DAY, 4.2 * DAY):
        assert err(np.asarray(I.parameter_covariance(model, s_late, t + 3 * HOUR)), np.asarray(I.parameter_covariance(model, s_now, t))) < 1e-9
