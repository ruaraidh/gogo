"""Phase 5: manoeuvre execution errors and random accelerations as estimated parameters."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

from gogo import scenario as sc, reference as ref
from core_api import eng
from core_api import E
from gogo.scenario import DAY, HOUR


from dataclasses import replace as _replace
from states import Scenario, an_accel_noise, man, sky, a_station, a_tracking


def W(scn, **kw):
    """Scenario with spacecraft-level fields (manoeuvres, accel_noise) replaced."""
    return scn.with_spacecraft(**kw)


def scenario(dynamics="cruise", days=10.0, **kw):
    return Scenario(spacecraft=(sc.SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-4)), dynamics=dynamics),),
                       stations=(a_station(),), tracking=(a_tracking(pass_hours=4.0),),
                       duration_days=days, **kw)


MAN = man(time_days=4.5, dv_kms=(2e-3, 0.0, 0.0), sigma_kms=5e-4)


def test_state_continuity_and_jump_kepler():
    scn = W(scenario("kepler"), manoeuvres=(MAN,))
    m = eng.model_from_scenario(scn)
    tm = 4.5 * DAY
    before = np.asarray(E.spacecraft_state(m, tm - 1e-3, m.p_nom))
    after = np.asarray(E.spacecraft_state(m, tm, m.p_nom))
    R = np.asarray(eng.engine.ecliptic_from_equatorial(np.radians(scn.earth.obliquity_deg)))
    assert np.allclose(after[:3], before[:3], atol=1e-3)
    assert np.allclose(after[3:] - before[3:], R @ np.array(MAN.dv_kms), atol=1e-8)
    # no later arc is entered before the manoeuvre time
    plain = eng.model_from_scenario(W(scn, manoeuvres=()))
    assert np.allclose(E.spacecraft_state(m, 3 * DAY, m.p_nom), E.spacecraft_state(plain, 3 * DAY, plain.p_nom), rtol=1e-12)


def test_jacobian_matches_finite_differences_kepler():
    scn = W(scenario("kepler"), manoeuvres=(MAN, man(time_days=7.0, sigma_kms=1e-4)))
    m = eng.model_from_scenario(scn)
    n = m.p_nom.shape[0]
    assert n == 12
    for t in (3 * DAY, 6 * DAY, 9 * DAY):
        J = np.asarray(jax.jacfwd(E.spacecraft_state, argnums=2)(m, t, m.p_nom))
        assert not np.isnan(J).any()
        for j in range(n):
            h = 1.0 if j < 3 else 1e-5
            e = np.zeros(n); e[j] = h
            fd = (np.asarray(E.spacecraft_state(m, t, m.p_nom + e)) - np.asarray(E.spacecraft_state(m, t, m.p_nom - e))) / (2 * h)
            assert np.allclose(J[:, j], fd, rtol=2e-5, atol=6e-8 / h), (t / DAY, j)
    # a manoeuvre only moves the later trajectory
    J = np.asarray(jax.jacfwd(E.spacecraft_state, argnums=2)(m, 3 * DAY, m.p_nom))
    assert np.abs(J[:, 6:]).max() == 0.0


def brute_force_cruise(scn, t_eval, nq=600, shared_range_sigma=None):
    """Independent dense solution for the cruise model: numpy dynamics, finite-difference partials, rectangle quadrature."""
    refm = sc.build_model(scn)
    mans = E.manoeuvre_list(scn)
    p0 = np.concatenate([refm.p_nom] + [dv for _, _, dv, _ in mans])
    S = np.diag(np.concatenate([np.asarray(refm.prior_sigma)] + [np.sqrt(np.diag(C)) for *_, C in mans]))
    tm = np.array([t for _, t, _, _ in mans])
    nb = 0 if shared_range_sigma is None else 1            # one more parameter: a range bias shared by every range pass
    if nb:
        p0 = np.concatenate([p0, [0.0]])
        S = __import__('scipy.linalg', fromlist=['block_diag']).block_diag(S, [[shared_range_sigma]])

    def state(t, p):
        r, v = p[:3] + t * p[3:6], p[3:6].copy()
        for k, tk in enumerate(tm):
            d = p[6 + 3 * k:9 + 3 * k]
            if t >= tk:
                r = r + d * (t - tk); v = v + d
        return r, v

    st = refm.stations[0]

    def h(t, q, kind):
        r, v = state(t, p0 + S @ q)
        rs, vs = (x[0] for x in st.state(t))                     # the station of the scenario environment
        d, dv = r - rs, v - vs
        rho = np.linalg.norm(d)
        if kind == "range":
            return rho + (p0 + S @ q)[-1] if nb else rho
        return d @ dv / rho

    n = len(p0)
    L = np.eye(n)
    for ps in sc.build_passes(scn):
        if ps.a >= t_eval:
            continue
        b = min(ps.b, t_eval)
        tt = ps.a + (np.arange(nq) + 0.5) * (b - ps.a) / nq
        G = np.zeros((nq, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1e-3
            G[:, j] = [(h(t, e, ps.observable) - h(t, -e, ps.observable)) / 2e-3 for t in tt]
        W = ps.w * (b - ps.a) / nq
        gb = G.mean(0)
        L += W * (G - gb).T @ (G - gb)
        sb2 = 0.0 if ps.sigma_bias is None else ps.sigma_bias ** 2
        Wt = W * nq
        L += Wt / (1 + Wt * sb2) * np.outer(gb, gb)
    Pq = np.linalg.inv(L)
    J = np.zeros((3, n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1e-3
        J[:, j] = (state(t_eval, p0 + S @ e)[0] - state(t_eval, p0 - S @ e)[0]) / 2e-3
    return J @ Pq @ J.T


def test_knowledge_matches_dense_brute_force_cruise():
    scn = W(scenario("cruise", days=9.0), manoeuvres=(MAN,))
    for t_eval in (4.4 * DAY, 8.9 * DAY):
        want = brute_force_cruise(scn, t_eval)
        m, p = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
        got = np.asarray(eng.state_covariance_at(m, p, t_eval))[:3, :3]
        assert np.allclose(np.sqrt(np.trace(got)), np.sqrt(np.trace(want)), rtol=2e-3), t_eval / DAY
        assert np.allclose(np.sqrt(np.diag(got)), np.sqrt(np.diag(want)), rtol=5e-3)


def test_manoeuvre_error_only_matters_after_it_and_recovers():
    scn = scenario("kepler", days=12.0)
    man = W(scn, manoeuvres=(MAN,))
    a, b = sc.evolution(scn, grid_hours=6.0), sc.evolution(man, grid_hours=6.0)
    tm = MAN.time_days * DAY
    before = b.t < tm
    assert np.allclose(a.sigma_rtn[before], b.sigma_rtn[before], rtol=1e-6)
    j = int(np.searchsorted(b.t, tm + 1 * HOUR))
    assert b.sigma_rtn[j].sum() > 1.5 * a.sigma_rtn[j].sum()          # the execution error shows right after the burn
    assert b.sigma_rtn[-1].sum() < b.sigma_rtn[j:].max(axis=0).sum()  # and the later tracking recovers part of it


def test_zero_error_manoeuvre_changes_nothing_and_gain_error_is_along_the_burn():
    scn = scenario("kepler", days=8.0)
    quiet = W(scn, manoeuvres=(replace(MAN, dv_kms=(0.0, 0.0, 0.0), error=sc.ExecutionError(1e-12, 0.0)),))
    a, b = sc.evolution(scn, grid_hours=12.0), sc.evolution(quiet, grid_hours=12.0)
    assert np.allclose(a.sigma_rtn, b.sigma_rtn, rtol=1e-4)
    C = E.manoeuvre_list(W(scn, manoeuvres=(replace(MAN, error=sc.ExecutionError(1e-4, 0.1)),)))[0][3]
    u = np.array(MAN.dv_kms) / np.linalg.norm(MAN.dv_kms)
    assert np.isclose(u @ C @ u, 1e-8 + (0.1 * np.linalg.norm(MAN.dv_kms)) ** 2)
    v = np.array([0.0, 1.0, 0.0])
    assert np.isclose(v @ C @ v, 1e-8)


def test_random_acceleration_intervals_grow_the_error_with_time():
    scn = scenario("cruise", days=12.0)
    noisy = W(scn, accel_noise=(an_accel_noise(sigma_kms2=2e-11, interval_hours=48.0),))
    lst = E.manoeuvre_list(noisy)
    assert len(lst) == 6 and all(np.isclose(np.sqrt(C[0, 0]), 2e-11 * 48 * HOUR) for *_, C in lst)
    m = eng.model_from_scenario(noisy)
    assert m.p_nom.shape[0] == 6 + 18
    a, b = sc.evolution(scn, grid_hours=12.0), sc.evolution(noisy, grid_hours=12.0)
    assert np.all(b.sigma_rtn[-1] >= a.sigma_rtn[-1] * (1 - 1e-9))
    assert b.sigma_rtn[-1].sum() > 1.05 * a.sigma_rtn[-1].sum()
