"""Phase 1a: the JAX engine against the Phase 0 reference solver (same model, new machinery)."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from gogo import scenario as sc, reference as ref
from core_api import eng
from core_api import E
from states import sky, Scenario

DAY, HOUR = sc.DAY, sc.HOUR


@pytest.fixture(scope="module")
def scn():
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=6.0)
    s = sc.replace(s, start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))
    return s.vary(doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-3)   # both observables biased


@pytest.fixture(scope="module")
def fm(scn):
    return eng.model_from_scenario(scn), eng.passes_from_scenario(scn)


@pytest.fixture(scope="module")
def rm(scn):
    return sc.build_model(scn), sc.build_passes(scn)


def test_sensitivities_match_analytic_partials(scn, fm, rm):
    model, _ = fm
    refm, _ = rm
    for t in (0.0, 3 * HOUR, 40 * HOUR):
        for name, idx in (("range", 0), ("doppler", 1)):
            g = np.asarray(E.sensitivity(model, t, 0, 0, idx)[0])
            _, dh = ref.OBSERVABLES[name]
            g_ref = dh(refm, 0, np.array([t]), refm.p_nom)[0] * refm.prior_sigma
            assert np.allclose(g, g_ref, rtol=1e-10, atol=1e-14 * np.abs(g_ref).max())


@pytest.mark.parametrize("frac", [0.0, 0.3, 0.5, 1.0, 1.0001])
def test_knowledge_matches_reference(scn, fm, rm, frac):
    """Before, during and after passes: 1e-5 relative (the reference's own normal-equation noise floor is ~1e-6)."""
    model, passes = fm
    refm, refp = rm
    w0, w1 = sc.all_windows(scn)[3]               # a pass in the middle
    t = w0 + frac * (w1 - w0) if frac <= 1 else w1 + 5 * HOUR
    got = np.array([float(x) for x in eng.knowledge_at(model, passes, t)])
    want = np.array(sc.knowledge_at(refm, refp, t, dt=10.0))
    assert np.allclose(got, want, rtol=1e-5)


def test_end_of_arc_and_state_covariance(scn, fm, rm):
    model, passes = fm
    refm, refp = rm
    t = scn.t_end
    P = np.asarray(eng.state_covariance_at(model, passes, t))
    Pref = ref.state_covariance(refm, ref.covariance(refm, sc.clip_passes(refp, t), dt=10.0), t)
    assert np.abs(P - Pref).max() < 1e-5 * np.abs(Pref).max()


def test_independent_of_number_of_quadrature_nodes(scn, fm):
    model, passes = fm
    t = scn.t_end
    a = np.array([float(x) for x in eng.knowledge_at(model, passes, t, nq=12)])
    b = np.array([float(x) for x in eng.knowledge_at(model, passes, t, nq=24)])
    c = np.array([float(x) for x in eng.knowledge_at(model, passes, t, nq=48)])
    assert np.allclose(a, c, rtol=1e-10) and np.allclose(b, c, rtol=1e-10)


def test_square_root_form_consistent_with_normal_equations(scn, fm):
    model, passes = fm
    t = scn.t_end
    L = np.asarray(eng.information_at(model, passes, t))
    P_sr = np.asarray(eng.parameter_covariance_at(model, passes, t))
    assert np.abs(L @ P_sr - np.eye(6)).max() < 1e-3          # conditioning limits this check, not the QR form
    assert np.allclose(L, np.linalg.inv(P_sr), rtol=1e-4, atol=0)


def test_evolution_is_pointwise_knowledge(scn, fm):
    model, passes = fm
    t = jnp.asarray(sc.sample_times(sc.all_windows(scn), scn.t_end, 6 * HOUR))
    los, sky = eng.evolution(model, passes, t)
    for i in (0, len(t) // 2, len(t) - 1):
        kl, ks = eng.knowledge_at(model, passes, t[i])
        assert float(los[i]) == pytest.approx(float(kl), rel=1e-7)   # LOS is ~1e-5 of the total: noise-level
        assert float(sky[i]) == pytest.approx(float(ks), rel=1e-11)   # rounding: the batched and the single evaluation of the station (DE440's Earth rotation) differ by 4e-12


def test_knowledge_improves_within_each_pass_and_never_nan(scn, fm):
    model, passes = fm
    for a, b in sc.all_windows(scn):
        s0 = float(eng.knowledge_at(model, passes, a)[1])
        s1 = float(eng.knowledge_at(model, passes, b)[1])
        assert np.isfinite(s0) and np.isfinite(s1) and s1 < s0


def test_zero_length_pass_contributes_nothing_and_has_finite_gradient(scn, fm):
    model, passes = fm
    k = 5
    p0 = passes._replace(b=passes.b.at[k].set(passes.a[k]))
    t = scn.t_end
    L_with = np.asarray(eng.information_at(model, passes, t))
    L_zero = np.asarray(eng.information_at(model, p0, t))
    assert np.all(np.isfinite(L_zero)) and np.any(L_with != L_zero)
    g = eng.sensitivities(model, p0, t)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in g.values())


def test_gradients_match_finite_differences(scn, fm):
    model, passes = fm
    t = scn.t_end
    g = eng.sensitivities(model, passes, t, metric="sky")
    k = 7

    def sky(**kw):
        return float(eng.knowledge_at(model, passes._replace(**kw), t)[1])

    for name, field, h in (("a", "a", 1.0), ("b", "b", 1.0)):
        arr = np.asarray(getattr(passes, field))
        up, dn = arr.copy(), arr.copy()
        up[k] += h; dn[k] -= h
        fd = (sky(**{field: jnp.asarray(up)}) - sky(**{field: jnp.asarray(dn)})) / (2 * h)
        assert float(g[name][k]) == pytest.approx(fd, rel=1e-5)
    w = np.asarray(passes.w)
    up, dn = w.copy(), w.copy(); up[k] *= 1 + 1e-4; dn[k] *= 1 - 1e-4
    fd = (sky(w=jnp.asarray(up)) - sky(w=jnp.asarray(dn))) / (up[k] - dn[k])
    assert float(g["w"][k]) == pytest.approx(fd, rel=1e-4)


def test_pass_gradient_signs(scn, fm):
    """Starting a pass later or ending it earlier cannot help; more weight cannot hurt."""
    model, passes = fm
    g = eng.sensitivities(model, passes, scn.t_end, metric="sky")
    assert np.all(np.asarray(g["a"]) >= -1e-12) and np.all(np.asarray(g["b"]) <= 1e-12)
    assert np.all(np.asarray(g["w"]) <= 1e-12)


def test_matches_high_precision_reference_where_float64_fails(scn, fm, rm):
    """Right after the first pass the normal matrix has cond ~1e14: the float64 reference is off by
    ~1e-2 there, the square-root JAX form is not. Checked against 50-digit arithmetic."""
    pytest.importorskip("mpmath")
    model, passes = fm
    refm, refp = rm
    t = sc.all_windows(scn)[0][1]                                  # end of the first pass
    Pq = ref.covariance_mp(refm, sc.clip_passes(refp, t), dt=20.0)
    los, sky = ref.knowledge_from_covariance(refm, Pq, t)
    got = np.array([float(x) for x in eng.knowledge_at(model, passes, t)])
    assert np.allclose(got, [los, sky], rtol=5e-6)
