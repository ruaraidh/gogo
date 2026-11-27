"""Phase 5: shared (per-group) biases, the short-pass and long-pass limits of the pass information, positivity."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

from gogo import scenario as sc
from core_api import eng
from core_api import E
from gogo.core import observables as O
from gogo.scenario import DAY, HOUR

from test_manoeuvre import brute_force_cruise


from dataclasses import replace as _replace
from states import Scenario, an_accel_noise, companion, a_link, man, sky, a_station, a_tracking


def W(scn, **kw):
    """Scenario with spacecraft-level fields (manoeuvres, accel_noise) replaced."""
    return scn.with_spacecraft(**kw)


def scenario(days=6.0, dynamics="cruise", **trk):
    t = dict(pass_hours=3.0, doppler_bias_sigma_kms=None)
    t.update(trk)
    return Scenario(spacecraft=(sc.SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-4)), dynamics=dynamics),),
                       stations=(a_station(),), tracking=(a_tracking(**t),), duration_days=days)


def state_cov(scn, t=None):
    m, p = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
    return np.asarray(eng.state_covariance_at(m, p, scn.t_end if t is None else t))[:3, :3]


def test_single_pass_shared_bias_equals_per_pass_bias():
    a = scenario(days=1.0, range_bias_sigma_km=2e-2)
    b = scenario(days=1.0, shared_range_bias_sigma_km=2e-2)
    assert eng.passes_from_scenario(a).a.shape == eng.passes_from_scenario(b).a.shape
    assert np.allclose(state_cov(a), state_cov(b), rtol=1e-6)


def test_shared_bias_sits_between_no_bias_and_independent_biases():
    none = state_cov(scenario())
    shared = state_cov(scenario(shared_range_bias_sigma_km=2e-2))
    chunked = state_cov(scenario(shared_range_bias_sigma_km=2e-2, shared_bias_every_days=2.0))
    each = state_cov(scenario(range_bias_sigma_km=2e-2))
    t = lambda P: np.trace(P)
    assert t(none) < t(shared) < t(chunked) <= t(each) * (1 + 1e-9)
    p = eng.passes_from_scenario(scenario(shared_range_bias_sigma_km=2e-2, shared_bias_every_days=2.0))
    assert sorted(set(np.asarray(p.grp)[np.asarray(p.grp) >= 0].tolist())) == [0, 1, 2]


def test_shared_bias_matches_dense_brute_force():
    scn = scenario(days=5.0, shared_range_bias_sigma_km=2e-2)
    got = state_cov(scn)
    want = brute_force_cruise(scn, scn.t_end, shared_range_sigma=2e-2)
    assert np.allclose(np.sqrt(np.diag(got)), np.sqrt(np.diag(want)), rtol=3e-3)
    # the shared bias really is a parameter: it limits the line of sight (the plane of sky is hardly affected)
    los = lambda s_: float(eng.knowledge_at(eng.model_from_scenario(s_), eng.passes_from_scenario(s_), s_.t_end)[0])
    assert los(scn) > 3 * los(scenario(days=5.0))


def test_shared_bias_limits_the_line_of_sight_knowledge():
    """A bias common to all range passes cannot be separated from the range itself: sigma_los never goes below it."""
    scn = scenario(days=8.0, dynamics="kepler", shared_range_bias_sigma_km=1e-2)
    los, sky = eng.knowledge_at(eng.model_from_scenario(scn), eng.passes_from_scenario(scn), scn.t_end)
    assert 0.9e-2 < float(los) < 1.1e-2


def pass_setup(dt, sb2, center=2.5 * DAY, w=1e6):
    scn = scenario(days=5.0)
    m = eng.model_from_scenario(scn)
    return m, dict(station=0, station2=0, obs=O.index("doppler"), a=center - dt / 2, b=center + dt / 2, w=w, sb2=sb2,
                   prof=jnp.ones(2))


def info(m, kw, nq=12):
    return np.asarray(E.pass_information_matrix(m, kw["station"], kw["station2"], kw["obs"], kw["a"], kw["b"], kw["b"],
                                                kw["w"], kw["sb2"], kw["prof"], nq))


def test_short_pass_information_scales_as_dt_cubed():
    """With a free per-pass bias only the variation of g inside the pass carries information: w dt^3 / 12 g' g'^T."""
    m, kw = pass_setup(300.0, 1e12)
    L1 = info(m, kw)
    m, kw2 = pass_setup(600.0, 1e12)
    L2 = info(m, kw2)
    assert np.allclose(L2, 8 * L1, rtol=2e-2, atol=2e-2 * np.abs(L1).max() * 8)
    # and equals the linearised closed form
    c = 2.5 * DAY
    h = 1.0
    g = lambda t: np.asarray(E.sensitivity(m, t, 0, 0, O.index("doppler")))[0]
    gp = (g(c + h) - g(c - h)) / (2 * h)
    want = kw["w"] * 300.0 ** 3 / 12 * np.outer(gp, gp)
    assert np.allclose(L1, want, rtol=5e-3, atol=5e-3 * np.abs(want).max())


def test_long_pass_limit_is_w_dt_times_the_covariance_of_g():
    m, kw = pass_setup(6 * HOUR, 1e12)
    L = info(m, kw)
    t = np.linspace(kw["a"], kw["b"], 4001)
    G = np.asarray(jax.jit(jax.vmap(lambda x: E.sensitivity(m, x, 0, 0, O.index("doppler"))))(jnp.asarray(t)))[:, 0, :]
    C = np.cov(G.T, bias=True)
    want = kw["w"] * (kw["b"] - kw["a"]) * C
    assert np.allclose(L, want, rtol=2e-3, atol=2e-3 * np.abs(want).max())
    # no bias: the mean of g carries information as well, and the information can only grow
    L0 = info(m, dict(kw, sb2=0.0))
    assert np.all(np.linalg.eigvalsh(L0 - L) > -1e-9 * np.abs(L0).max())


def check_psd(scn):
    m, p = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
    for t in (0.5 * scn.t_end, scn.t_end):
        Pq = np.asarray(eng.engine.parameter_covariance_at(m, p, t))
        assert np.allclose(Pq, Pq.T, rtol=1e-9, atol=1e-14)
        w = np.linalg.eigvalsh(0.5 * (Pq + Pq.T))
        assert w.min() > 0 and w.max() <= 1 + 1e-9        # positive definite, and never worse than the prior (identity)


def test_covariance_stays_positive_definite_and_bounded_by_the_prior_for_every_model_part():
    burn = man(time_days=2.0, dv_kms=(1e-3, 0, 0), sigma_kms=1e-4, sigma_gain=0.05)
    noise = an_accel_noise(sigma_kms2=1e-11, interval_hours=24.0)
    for dyn in ("cruise", "kepler"):
        base = scenario(days=5.0, dynamics=dyn, shared_range_bias_sigma_km=1e-2, doppler_bias_sigma_kms=1e-7)
        check_psd(base)
        check_psd(W(base, manoeuvres=(burn,), accel_noise=(noise,)))
        check_psd(replace(base, spacecraft=(*base.spacecraft, companion(base, "second", dr=(5.0, 0, 0))),
                          links=(a_link("spacecraft", "second", range_sigma_km=1e-3, period_hours=12.0, duration_hours=1.0),)))
