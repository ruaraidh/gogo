"""Random accelerations and manoeuvre time errors in proximity operations: the velocity changes of the noise are impulses inside didi's cached arc (`dv` controls at their
times, nominal zero), with their own sensitivity columns, like the manoeuvres; in RTN axes, about the small body.

Independent checks: the columns of a noise impulse against central differences of a scipy DOP853 integration of didi's forces with that impulse
(`tests/didi_oracle.py`); the RTN prior against the relative orbit of the same independent integration; the knowledge gets worse with noise.
A manoeuvre's time error is a column of the cache composed by DBE-P section 12, rule 7 at the fixed epochs of the nodes: checked against central
differences of the independent integration with the burn moved."""
from dataclasses import replace

import numpy as np
import pytest

from gogo.core import information as I
from gogo.core.compile import compile_model, compile_trajectory
from gogo.settings import AccelerationNoiseSettings
from golden import cases
from didi_oracle import relative_motion

DAY, HOUR = 86400.0, 3600.0
NOISE = AccelerationNoiseSettings(sigma_kms2=1e-11, interval_hours=24.0)


def noisy(scn, **kw):
    sp = scn.spacecraft[0]
    return replace(scn, spacecraft=(replace(sp, accel_noise=(replace(NOISE, **kw),)),))


@pytest.fixture(scope="module")
def prox():
    return noisy(cases.CASES["proximity_manoeuvres"]())     # two manoeuvres, a velocity change of the noise every day for 8 days


def oracle(c, scn, p, ts):
    """The relative state at `ts` from the independent integration, every impulse of the spacecraft's chain applied with its value in `p`."""
    traj = c.trajectory
    ch = traj.chains[0]
    xr, xa = np.asarray(p[:6]), np.asarray(p[8:14])                                        # [relative state, GM, Cr, body state, ...], ICRF
    gm, cr = float(p[6]), float(p[7])
    am = scn.spacecraft[0].srp.area_to_mass_m2kg
    # a proximity chain holds its impulses in the cache's columns: [relative state, GM, Cr, impulse k (3 each, the order of t_imp), body state]
    imp = [(float(traj.t_imp[k]), np.asarray(p[list(ch.cols[8 + 3 * k:11 + 3 * k])])) for k in range(len(traj.t_imp))]
    return relative_motion(xr, xa, gm, cr, am, [t for t, _ in imp], [d for _, d in imp], ts)


def test_noise_impulses_are_cache_columns_equal_to_finite_differences_of_an_independent_integration(prox):
    c = compile_trajectory(prox)
    traj, reg = c.trajectory, c.registry
    sl = reg.slice_of("spacecraft.accel[0]")
    assert sl.stop - sl.start == 3 * 8
    p0 = np.asarray(traj.p_nom)
    ts = np.array([2.7, 4.6, 7.9]) * DAY
    got = np.array([np.asarray(traj.x_and_psi(t)[1]) for t in ts])
    rel = got[:, :6] - got[:, 6:12]                                                       # the relative state's sensitivities
    assert np.abs(np.array([np.asarray(traj.x_and_psi(t)[0])[:6] - np.asarray(traj.x_and_psi(t)[0])[6:] for t in ts]) - oracle(c, prox, p0, ts)).max() < 1e-6
    eps = 1e-9
    for j in (sl.start + 3, sl.start + 3 * 4 + 1, sl.start + 3 * 6 + 2):                  # days 2, 5 and 7 (an axis of each)
        dp = np.zeros_like(p0)
        dp[j] = eps
        fd = (oracle(c, prox, p0 + dp, ts) - oracle(c, prox, p0 - dp, ts)) / (2 * eps)
        assert np.abs(rel[:, :, j] - fd).max() < 2e-4 * max(1.0, np.abs(fd).max()), j
    t_noise = float(traj.t_imp[[k for k in range(len(traj.t_imp)) if traj.chains[0].cols[8 + 3 * k] == sl.start + 3 * 6][0]])
    assert np.all(np.asarray(traj.x_and_psi(t_noise - 3600.0)[1])[:6, sl.start + 3 * 6:sl.start + 3 * 7] == 0.0)   # not before its time


def test_noise_costs_relative_knowledge(prox):
    base = cases.CASES["proximity_manoeuvres"]()
    t = 7.5 * DAY
    P0, P1 = (np.asarray(I.state_covariance(*compile_model(s), t)) for s in (base, prox))
    rel = lambda P: P[:3, :3] - P[:3, 6:9] - P[6:9, :3] + P[6:9, 6:9]
    assert np.trace(rel(P1)) > np.trace(rel(P0))


def test_rtn_noise_in_proximity_is_about_the_small_body():
    scn = noisy(cases.CASES["proximity_manoeuvres"](), sigma_kms2=(1e-11, 3e-11, 0.5e-11), axes="rtn")
    c = compile_trajectory(scn)
    sl = c.registry.slice_of("spacecraft.accel[0]")
    C = c.registry.prior_covariance[sl, sl]
    S2 = np.diag((np.array([1e-11, 3e-11, 0.5e-11]) * DAY) ** 2)
    p0 = np.asarray(c.trajectory.p_nom)
    worst = 0.0
    for j in range(8):
        t = (j + 0.5) * DAY
        x = oracle(c, scn, p0, [t])[0]                                                    # the relative state, independently
        r, v = x[:3], x[3:]
        R = r / np.linalg.norm(r)
        N = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
        A = np.stack([R, np.cross(N, R), N])
        worst = max(worst, np.abs(C[3 * j:3 * j + 3, 3 * j:3 * j + 3] - A.T @ S2 @ A).max() / S2.max())
    assert worst < 1e-6                                                                   # the oracle's relative state agrees to 1e-6 km at 10 km


def test_an_arrival_with_noise_before_and_after_the_arrival():
    from test_core_proximity import T_ARR, _arrival_scenario
    arrive, _, _ = _arrival_scenario(T_ARR)
    with_noise = noisy(arrive)
    m, s = compile_model(with_noise)
    m0, s0 = compile_model(arrive)
    t = 6.0 * DAY
    P1, P0 = np.asarray(I.state_covariance(m, s, t)), np.asarray(I.state_covariance(m0, s0, t))
    assert np.isfinite(P1).all() and np.trace(P1[:3, :3]) > np.trace(P0[:3, :3])



def test_a_time_error_in_proximity_is_a_cache_column_equal_to_moving_the_burn_in_an_independent_integration():
    base = cases.CASES["proximity_manoeuvres"]()
    sp = base.spacecraft[0]
    mans = (replace(sp.manoeuvres[0], error=replace(sp.manoeuvres[0].error, sigma_time_s=120.0)),) + sp.manoeuvres[1:]
    scn = replace(base, spacecraft=(replace(sp, manoeuvres=mans),))
    c = compile_trajectory(scn)
    traj, reg = c.trajectory, c.registry
    jt = reg.slice_of("spacecraft.manoeuvre[0].time").start
    assert jt in traj.chains[0].cols
    p0 = np.asarray(traj.p_nom)
    T = float(traj.t_imp[0])                                                             # tcm1 at day 3
    ts = np.array([3.0 * DAY + 4 * HOUR, 4.2 * DAY, 7.9 * DAY])
    ch = traj.chains[0]
    xr, xa, gm, cr = p0[:6], p0[8:14], float(p0[6]), float(p0[7])
    am = scn.spacecraft[0].srp.area_to_mass_m2kg
    imp = [(float(traj.t_imp[k]), p0[list(ch.cols[8 + 3 * k:11 + 3 * k])]) for k in range(len(traj.t_imp))]

    def moved(dT):
        times = [t + (dT if k == 0 else 0.0) for k, (t, _) in enumerate(imp)]
        return relative_motion(xr, xa, gm, cr, am, times, [d for _, d in imp], ts)

    h = 60.0                                                                              # s (the state is smooth in the burn time)
    fd = (moved(h) - moved(-h)) / (2 * h)
    got = np.array([np.asarray(traj.x_and_psi(t)[1])[:6, jt] - np.asarray(traj.x_and_psi(t)[1])[6:12, jt] for t in ts])
    assert np.abs(got - fd).max() < 1e-4 * np.abs(fd).max()
    assert np.abs(fd[:, :3]).max() > 1e-6                                                 # km per s of delay: something to see
    assert np.all(np.asarray(traj.x_and_psi(T - HOUR)[1])[:, jt] == 0.0)                 # nothing before the burn


def test_a_time_error_of_a_burn_before_an_arrival():
    """A handover: the burn of the heliocentric cruise has a time error; the relative state handed to the cache at the arrival carries it."""
    import jax
    from test_core_proximity import T_ARR, _arrival_scenario
    arrive, _, _ = _arrival_scenario(T_ARR)
    sp = arrive.spacecraft[0]
    early = tuple(replace(m, time_days=0.5 * T_ARR / DAY, error=replace(m.error, sigma_time_s=60.0)) for m in sp.manoeuvres[:1])
    scn = replace(arrive, spacecraft=(replace(sp, manoeuvres=early),))
    traj = compile_trajectory(scn).trajectory
    t = 0.75 * T_ARR                                                                       # after the burn, before the arrival: the plain chain
    _, Psi = traj.x_and_psi(t)
    J = jax.jacfwd(lambda p: traj.state(t, p))(traj.p_nom)
    assert np.abs(np.asarray(Psi) - np.asarray(J)).max() < 1e-8 * np.abs(np.asarray(J)).max()
    m, s = compile_model(scn)
    assert np.isfinite(np.asarray(I.state_covariance(m, s, T_ARR + 2 * DAY))).all()
