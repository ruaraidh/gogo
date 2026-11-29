"""Phase 1b: heliocentric Kepler arc + moving Earth. JAX engine vs the scipy/mpmath reference."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from gogo import scenario as sc, reference as ref
from core_api import eng
from core_api import E, param_rotation
from gogo.core import dynamics as D
from states import sky, Scenario

DAY, HOUR = sc.DAY, sc.HOUR


@pytest.fixture(scope="module")
def scn():
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=6.0)
    s = sc.replace(s.with_spacecraft(dynamics="kepler"),
                   start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))
    return s.vary(doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-3)


@pytest.fixture(scope="module")
def fm(scn):
    return eng.model_from_scenario(scn), eng.passes_from_scenario(scn)


@pytest.fixture(scope="module")
def rm(scn):
    return sc.build_model(scn), sc.build_passes(scn)


def test_kepler_propagation_matches_ode(fm, rm):
    model, refm = fm[0], rm[0]
    t = np.array([0.0, 3600.0, DAY, 5 * DAY])
    r, v = refm.spacecraft(t, refm.p_nom)
    for i, tt in enumerate(t):
        x = np.asarray(E.spacecraft_state(model, tt, model.p_nom))
        assert np.abs(x[:3] - r[i]).max() < 1e-6 and np.abs(x[3:] - v[i]).max() < 1e-12


def test_earth_ephemeris_matches_reference(fm, rm):
    model, refm = fm[0], rm[0]
    for tt in (0.0, 1e6, 3e6, 1e7):
        re, ve = E.earth_centre_state(model, tt)
        rr, vv = refm.earth.state(np.array([tt]))
        assert np.abs(np.asarray(re) - rr[0]).max() < 1e-6 and np.abs(np.asarray(ve) - vv[0]).max() < 1e-12
    assert np.linalg.norm(rr[0]) / ref.AU == pytest.approx(0.99, abs=0.02)


def test_autodiff_stm_matches_variational_stm(fm, rm):
    model, refm = fm[0], rm[0]
    for tt in (HOUR, DAY, 5 * DAY):
        J = np.asarray(jax.jacfwd(E.spacecraft_state, argnums=2)(model, tt, model.p_nom)) @ param_rotation(model)   # the core's parameters are ICRF
        Jr = refm.state_jacobian(np.array([tt]))[0]
        assert np.abs(J - Jr).max() / np.abs(Jr).max() < 1e-9


def test_sensitivities_match_reference_partials(scn, fm, rm):
    model, refm = fm[0], rm[0]
    for t in (0.0, 3 * HOUR, 40 * HOUR):
        for name, idx in (("range", 0), ("doppler", 1)):
            g = np.asarray(E.sensitivity(model, t, 0, 0, idx)[0]) @ param_rotation(model)       # ecliptic parameters, as the reference
            g_ref = ref.OBSERVABLES[name][1](refm, 0, np.array([t]), refm.p_nom)[0] * refm.prior_sigma
            assert np.allclose(g, g_ref, rtol=1e-6, atol=1e-8 * np.abs(g_ref).max())


def test_transit_windows_are_centred_on_the_meridian(scn, rm):
    refm = rm[0]
    st = refm.stations[0]                     # fixed in BODY:EARTH of the scenario environment: its meridian is the station's right ascension
    for tc in sc.transit_times(scn, 0, refm)[:4]:
        d = refm.right_ascension(np.array([tc]))[0] - st.right_ascension(np.array([tc]))[0]
        assert abs((d + np.pi) % (2 * np.pi) - np.pi) < 1e-9
    # RA drift makes the day slightly shorter than the sidereal day
    dts = np.diff(sc.transit_times(scn, 0, refm))
    assert np.all(dts < sc.SIDEREAL_DAY) and np.all(dts > sc.SIDEREAL_DAY - 300)


@pytest.mark.parametrize("frac", [0.5, 2.0])
def test_knowledge_matches_reference(scn, fm, rm, frac):
    model, passes = fm
    refm, refp = rm
    w0, w1 = sc.all_windows(scn)[3]
    t = w0 + frac * (w1 - w0) if frac <= 1 else w1 + 5 * HOUR
    got = np.array([float(x) for x in eng.knowledge_at(model, passes, t)])
    want = np.array(sc.knowledge_at(refm, refp, t, dt=10.0))
    assert np.allclose(got, want, rtol=1e-5)


def test_matches_high_precision_reference_after_first_pass(scn, fm, rm):
    pytest.importorskip("mpmath")
    model, passes = fm
    refm, refp = rm
    t = sc.all_windows(scn)[0][1]
    Pq = ref.covariance_mp(refm, sc.clip_passes(refp, t), dt=20.0)
    want = np.array(ref.knowledge_from_covariance(refm, Pq, t))
    got = np.array([float(x) for x in eng.knowledge_at(model, passes, t)])
    assert np.allclose(got, want, rtol=1e-4)                                    # limited by the reference quadrature (dt = 20 s) over the pass, not by the fast engine


def test_gradients_match_finite_differences(scn, fm):
    model, passes = fm
    t = scn.t_end
    g = eng.sensitivities(model, passes, t, metric="sky")
    k = 7

    def sky(**kw):
        return float(eng.knowledge_at(model, passes._replace(**kw), t)[1])

    for field in ("a", "b"):
        arr = np.asarray(getattr(passes, field))
        up, dn = arr.copy(), arr.copy()
        up[k] += 1.0; dn[k] -= 1.0
        fd = (sky(**{field: jnp.asarray(up)}) - sky(**{field: jnp.asarray(dn)})) / 2.0
        assert float(g[field][k]) == pytest.approx(fd, rel=1e-4)


def test_gradient_wrt_model_parameters_is_finite(fm):
    """The whole chain (Kepler solve, Earth, stations, QR) is differentiable w.r.t. the nominal state."""
    model, passes = fm
    t = float(passes.b[-1])
    f = lambda p: E.knowledge_at(E.with_p_nom(model, p), passes, t)[1]
    g = np.asarray(jax.grad(f)(model.p_nom))
    assert np.all(np.isfinite(g)) and np.abs(g).max() > 0


def test_evolution_runs_and_jits(scn):
    evo = sc.evolution(scn, grid_hours=6.0)
    assert np.all(np.isfinite(evo.sigma_sky)) and evo.sigma_sky[-1] < evo.sigma_sky[0]


def test_evolution_gradient_matches_pointwise_gradient(scn, fm):
    """The cached evolution is differentiable and agrees with the direct per-epoch gradient."""
    model, passes = fm
    t = jnp.asarray([float(passes.b[3]) + 3 * HOUR])
    f_evo = lambda a, b, w: eng.evolution(model, passes._replace(a=a, b=b, w=w), t, max_active=E.max_concurrent(passes))[1].sum()
    f_pt = lambda a, b, w: eng.knowledge_at(model, passes._replace(a=a, b=b, w=w), t[0])[1]
    ge = jax.grad(f_evo, argnums=(0, 1, 2))(passes.a, passes.b, passes.w)
    gp = jax.grad(f_pt, argnums=(0, 1, 2))(passes.a, passes.b, passes.w)
    for x, y in zip(ge, gp):
        x, y = np.asarray(x), np.asarray(y)
        assert np.allclose(x, y, rtol=1e-6, atol=1e-9 * np.abs(y).max())
