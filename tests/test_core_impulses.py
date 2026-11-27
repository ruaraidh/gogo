"""Redesign phase 3: manoeuvres, random accelerations and the correlated (first-order Gauss-Markov) acceleration block of `gogo.core`.

Held to the golden record of the legacy engine (manoeuvres and independent accelerations), an independent DOP853 integration (the
sensitivity of the later state to a velocity change), and the limits of the correlated block (a very short correlation time is independent
impulses, a very long one is one shared parameter)."""
from dataclasses import replace

import numpy as np
import jax
import pytest
from scipy.integrate import solve_ivp

from gogo import reference as ref, scenario as sc
from gogo.core import information as I
from gogo.core.compile import compile_model, compile_trajectory
from golden import cases, cases_legacy, compare, outputs

DAY, HOUR = 86400.0, 3600.0
WITH_IMPULSES = ("kepler_manoeuvre", "cruise_accel_noise", "geo_manoeuvre")


def err(a, b):
    return compare.error("x.P", a, b)


def with_noise(scn, **kw):
    sp = scn.spacecraft[0]
    return replace(scn, spacecraft=(replace(sp, accel_noise=tuple(replace(a, **kw) for a in sp.accel_noise)),))


# ------------------------------------------------------------------------------------------------------------------------ parity
@pytest.mark.parametrize("name", WITH_IMPULSES)
def test_evolution_matches_the_legacy_record(name):
    want = {k: v for k, v in np.load(cases.__file__.replace("cases.py", f"data/{name}.npz")).items() if k.startswith("evolution.")}
    got = outputs.record(outputs.CoreEngine(), cases.CASES[name](), ())
    bad = compare.compare(got, want, cases.RTOL[cases.FAMILY[name]])
    assert not bad, f"{name}: " + ", ".join(f"{k} {e:.2e}" for k, e in bad)


# ------------------------------------------------------------------------------------------------------------------------ the registry
def test_manoeuvres_and_accelerations_are_registry_parameters_with_their_priors():
    scn = cases.CASES["cruise_accel_noise"]()
    c = compile_trajectory(scn)
    kinds = [p.kind for p in c.registry]
    assert kinds == ["state", "impulse", "impulse"]
    man, acc = list(c.registry)[1:]
    assert man.nominal.tolist() == [2e-3, 0.0, 0.0] and acc.size == 3 * 8             # 8 days, an interval of 24 h
    S = c.registry.S
    sl = c.registry.slice_of(man.name)
    C = S[sl, sl] @ S[sl, sl].T                                                         # execution error: 5e-4 isotropic + 1 % gain along the burn
    assert np.allclose(C, np.diag([5e-4 ** 2 + (0.01 * 2e-3) ** 2, 5e-4 ** 2, 5e-4 ** 2]), rtol=1e-12)
    assert np.allclose(np.diag(c.registry.prior_covariance)[c.registry.slice_of(acc.name)], (1e-11 * 86400.0) ** 2)
    ch = c.trajectory.chains[0]
    ts = np.asarray(c.trajectory.t_imp)[[k for _, k in ch.impulses]]
    assert len(ch.impulses) == 9 and np.all(np.diff(ts) >= 0)                          # nine impulses, in time order


def test_a_manoeuvre_in_the_ecliptic_frame_is_rotated_into_the_model_axes():
    scn = cases.CASES["geo_manoeuvre"]()
    sp = replace(scn.spacecraft[0], manoeuvres=(replace(scn.spacecraft[0].manoeuvres[0], dv_kms=(1e-4, 5e-5, 0.0)),))   # not along the rotation axis
    scn = replace(scn, spacecraft=(sp,))
    eq = compile_trajectory(scn).registry
    ecl = compile_trajectory(replace(scn, spacecraft=(replace(sp, manoeuvres=tuple(replace(m, frame="ecliptic") for m in sp.manoeuvres)),))).registry
    a, b = eq.slice_of("spacecraft.manoeuvre[0]"), ecl.slice_of("spacecraft.manoeuvre[0]")
    v_eq, v_ecl = eq.p_nom[a], ecl.p_nom[b]
    assert np.isclose(np.linalg.norm(v_eq), np.linalg.norm(v_ecl)) and not np.allclose(v_eq, v_ecl)       # same size, other axes
    eps = np.radians(scn.earth.obliquity_deg)
    assert np.allclose(ref.ecliptic_from_equatorial(eps).T @ np.asarray(sp.manoeuvres[0].dv_kms), v_ecl)    # an Earth orbiter: equatorial axes


# ------------------------------------------------------------------------------------------------------------------------ oracle
def test_the_sensitivity_to_a_velocity_change_equals_finite_differences_of_an_independent_integration():
    scn = cases.CASES["kepler_manoeuvre"]()
    c = compile_trajectory(scn)
    traj, reg = c.trajectory, c.registry
    j0 = reg.slice_of("spacecraft.manoeuvre[0]").start
    x0, dv0 = np.asarray(traj.p_nom[:6]), np.asarray(traj.p_nom[j0:j0 + 3])
    t_m, t = float(traj.t_imp[0]), 7.0 * DAY
    rhs = lambda s, u: np.concatenate([u[3:], -ref.MU_SUN * u[:3] / np.linalg.norm(u[:3]) ** 3])
    leg = lambda y, a, b: solve_ivp(rhs, (a, b), y, method="DOP853", rtol=1e-13, atol=1e-12).y[:, -1]

    def flow(dv):
        y = leg(x0, 0.0, t_m)
        y = y + np.concatenate([np.zeros(3), dv])
        return leg(y, t_m, t)

    h = 1e-6
    fd = np.stack([(flow(dv0 + h * e) - flow(dv0 - h * e)) / (2 * h) for e in np.eye(3)], axis=1)
    x, Psi = traj.x_and_psi(t)
    from gogo.core.compile import reported_rotation
    M = reported_rotation(scn)
    if M is not None:                                     # the independent integration is in ecliptic axes; the model computes in ICRF (G1b)
        M6 = np.kron(np.eye(2), M)
        x, Psi = M6 @ np.asarray(x), M6 @ np.asarray(Psi)
    assert np.max(np.abs(np.asarray(x) - flow(dv0))) / np.max(np.abs(flow(dv0))) < 1e-9
    assert np.max(np.abs(np.asarray(Psi)[:, j0:j0 + 3] - fd)) / np.max(np.abs(fd)) < 1e-6
    assert np.allclose(np.asarray(traj.x_and_psi(0.5 * t_m)[1])[:, j0:j0 + 3], 0.0)    # a later manoeuvre does not touch the earlier state


# ------------------------------------------------------------------------------------------------------------------------ the correlated block
@pytest.fixture(scope="module")
def noisy():
    return cases.CASES["geo_manoeuvre"]()


def Pstate(scn, t):
    model, src = compile_model(scn)
    return model, src, np.asarray(I.state_covariance(model, src, float(t)))


def test_the_correlated_prior_is_sigma_squared_exp_of_minus_dt_over_tau(noisy):
    scn = with_noise(noisy, correlation_hours=30.0)
    reg = compile_trajectory(scn).registry
    name = [p.name for p in reg if ".accel" in p.name][0]
    sl = reg.slice_of(name)
    C = reg.prior_covariance[sl, sl]
    sig2 = (1e-12 * 12 * HOUR) ** 2
    assert np.isclose(C[0, 0], sig2, rtol=1e-12)
    assert np.isclose(C[0, 3], sig2 * np.exp(-12.0 / 30.0), rtol=1e-12)                # the next interval, 12 h later
    assert np.isclose(C[0, 6], sig2 * np.exp(-24.0 / 30.0), rtol=1e-12)
    assert C[0, 1] == 0.0 and C[0, 4] == 0.0                                           # axes stay independent


def test_a_very_short_correlation_time_is_independent_impulses(noisy):
    t = 4.5 * DAY
    _, _, P0 = Pstate(noisy, t)
    _, _, P1 = Pstate(with_noise(noisy, correlation_hours=1e-6), t)
    assert err(P1, P0) < 1e-9


def test_a_very_long_correlation_time_is_one_shared_parameter(noisy):
    scn = with_noise(noisy, correlation_hours=1e9)
    model, src = compile_model(scn)
    t = float(4.5 * DAY)
    Pq = np.asarray(I.parameter_covariance(model, src, t))
    S = np.asarray(model.registry.S)
    Pp = S @ Pq @ S.T                                                                   # posterior covariance of the physical parameters
    sl = model.registry.slice_of([p.name for p in model.registry if ".accel" in p.name][0])
    i, j = sl.start, sl.start + 3                                                       # the same axis in two intervals
    var_i, var_diff = Pp[i, i], Pp[i, i] + Pp[j, j] - 2 * Pp[i, j]
    assert var_diff < 1e-6 * var_i                                                      # their difference is known exactly: one parameter
    _, _, Pind = Pstate(noisy, t)
    _, _, Pc = Pstate(scn, t)
    assert err(Pc, Pind) > 1e-6                                                         # and the knowledge differs from independent impulses


def test_a_moderate_correlation_time_lies_between_the_limits(noisy):
    t = 4.5 * DAY
    sky = lambda scn: float(np.sqrt(np.trace(Pstate(scn, t)[2][:3, :3])))
    s_ind, s_mid, s_long = sky(noisy), sky(with_noise(noisy, correlation_hours=24.0)), sky(with_noise(noisy, correlation_hours=1e9))
    assert min(s_ind, s_long) * 0.5 < s_mid < max(s_ind, s_long) * 2.0 and len({round(s_ind, 9), round(s_mid, 9), round(s_long, 9)}) == 3


# ------------------------------------------------------------------------------------------------------------------------ composition
def test_impulses_compose_with_latency_events_and_biases():
    base = cases.CASES["cruise_accel_noise"]()
    ev = cases_legacy.an_event(times_days=(3.5, 6.0))
    scn = replace(base, stations=(base.stations[0], cases_legacy.STB()), events=(replace(ev, stations=("Station A", "Station B")),))
    late = replace(scn, tracking=tuple(replace(t, latency_s=2 * HOUR, doppler_bias_sigma_kms=1e-7) for t in scn.tracking),
                   events=tuple(replace(e, latency_s=2 * HOUR) for e in scn.events))
    on = replace(late, tracking=tuple(replace(t, latency_s=0.0) for t in late.tracking), events=tuple(replace(e, latency_s=0.0) for e in late.events))
    model, s_late = compile_model(late)
    _, s_on = compile_model(on)
    for t in (3.4 * DAY, 5.0 * DAY, 7.5 * DAY):
        a = np.asarray(I.parameter_covariance(model, s_late, t + 2 * HOUR))
        b = np.asarray(I.parameter_covariance(model, s_on, t))
        assert err(a, b) < 1e-9


def test_the_knowledge_is_differentiable_in_the_manoeuvre_execution_error(noisy):
    model, src = compile_model(noisy)
    t = float(4.0 * DAY)
    base = model.trajectory.scale

    def sky(s):                                                                         # scale the whole prior of the manoeuvre block
        sl = model.registry.slice_of("spacecraft.manoeuvre[0]")
        scale = base.at[sl, sl].multiply(s)
        m = type(model)(type(model.trajectory)(model.trajectory.p_nom, scale, model.trajectory.t_imp, model.trajectory.chains),
                        model.geometry, model.registry, model.bias_base, model.bias_dim)
        P = I.state_covariance(m, src, t)[:3, :3]
        return jax.numpy.sqrt(jax.numpy.trace(P))

    g, h = float(jax.grad(sky)(1.0)), 1e-4
    assert g >= 0 and np.isclose(g, (float(sky(1.0 + h)) - float(sky(1.0 - h))) / (2 * h), rtol=1e-4)


# ------------------------------------------------------------------------------------------------------------------------ the reference solver
def test_the_reference_solver_refuses_a_correlated_acceleration(noisy):
    with pytest.raises(NotImplementedError, match="core|correlat"):
        sc.evolution(with_noise(noisy, correlation_hours=24.0), grid_hours=24.0, engine="reference")


def test_correlation_time_is_validated(noisy):
    with pytest.raises(ValueError, match="positive"):
        with_noise(noisy, correlation_hours=0.0)
