"""Phase 1c: weight profile inside a pass (weather dropout, elevation roll-off)."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from gogo import scenario as sc, reference as ref
from core_api import eng, Passes
from states import sky, Scenario

DAY, HOUR = sc.DAY, sc.HOUR
DROPOUT = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)


def make(dynamics="cruise", **vary):
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=6.0)
    s = sc.replace(s.with_spacecraft(dynamics=dynamics),
                   start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))
    return s.vary(doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-3, **vary)


def engine(s, t=None):
    t = s.t_end if t is None else t
    return np.array([float(x) for x in eng.knowledge_at(eng.model_from_scenario(s), eng.passes_from_scenario(s), t)])


def test_constant_profile_reproduces_unprofiled_results():
    base = engine(make())
    for prof in ((1.0, 1.0), (1.0,) * 7):
        assert np.allclose(engine(make(weight_profile=prof)), base, rtol=1e-11)


def test_uniform_scaling_is_a_weight_scaling():
    a = engine(make(weight_profile=(0.5, 0.5, 0.5)))
    s = make()
    m, p = eng.model_from_scenario(s), eng.passes_from_scenario(s)
    b = np.array([float(x) for x in eng.knowledge_at(m, p._replace(w=0.5 * p.w), s.t_end)])
    assert np.allclose(a, b, rtol=1e-11)


@pytest.mark.parametrize("kw", [dict(weight_profile=DROPOUT), dict(elevation_weighting=True, pass_hours=8.0),
                                dict(pass_profiles=((3, DROPOUT),), track_range=False)])
@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
def test_engine_matches_reference_with_profiles(kw, dynamics):
    s = make(dynamics, **kw)
    rm, rp = sc.build_model(s), sc.build_passes(s)
    w0, w1 = sc.all_windows(s)[3]
    for t in (0.5 * (w0 + w1), w1 + 4 * HOUR, s.t_end):         # mid-pass (truncated), between, end
        assert np.allclose(engine(s, t), sc.knowledge_at(rm, rp, t, dt=10.0), rtol=2e-5)


def test_matches_high_precision_reference_with_profile():
    pytest.importorskip("mpmath")
    s = make(weight_profile=DROPOUT)
    rm, rp = sc.build_model(s), sc.build_passes(s)
    t = sc.all_windows(s)[0][1]
    want = np.array(ref.knowledge_from_covariance(rm, ref.covariance_mp(rm, sc.clip_passes(rp, t), dt=20.0), t))
    assert np.allclose(engine(s, t), want, rtol=5e-6)


def test_dropout_keeps_one_bias_per_pass():
    """A dropout inside a pass is NOT the same as two shorter passes: the pass shares one bias, so it keeps
    more information than the split version, which has to eliminate two biases."""
    s = make(track_range=False, pass_hours=6.0)
    w = sc.pass_windows(s, s.tracking[0])[2]
    mid_a, mid_b = w[0] + 0.4 * (w[1] - w[0]), w[0] + 0.6 * (w[1] - w[0])
    drop = engine(s.vary(pass_profiles=((3, (1, 1, 1, 1, 0, 0, 1, 1, 1, 1)),)))
    # the same two data segments as separate passes, each with its own bias
    m, p = eng.model_from_scenario(s), eng.passes_from_scenario(s)
    k = 2
    dup = jax.tree.map(lambda x: jnp.concatenate([x, x[k:k + 1]]), p.src.passes)
    dup = dup._replace(b=dup.b.at[k].set(w[0] + 0.4 * (w[1] - w[0])), a=dup.a.at[-1].set(w[0] + 0.6 * (w[1] - w[0])))
    split = Passes(p.src._replace(passes=dup))
    two = np.array([float(x) for x in eng.knowledge_at(m, split, s.t_end)])
    assert drop[1] < two[1]
    assert drop[1] > engine(s)[1]          # and losing data still hurts


def test_loss_of_weight_hurts_and_is_monotone():
    full = engine(make())[1]
    drop = engine(make(weight_profile=DROPOUT))[1]
    zero = engine(make(weight_profile=(0.0, 0.0)))[1]
    assert full < drop < zero


def test_profile_gradients_match_finite_differences():
    s = make(weight_profile=(1.0, 0.8, 0.6, 0.8, 1.0))
    m, p = eng.model_from_scenario(s), eng.passes_from_scenario(s)
    t = s.t_end
    g = eng.sensitivities(m, p, t)["prof"]
    assert g.shape == p.prof.shape and np.all(np.asarray(g) <= 1e-12)     # more weight never hurts
    k, j, h = 7, 2, 1e-3
    up, dn = p.prof.at[k, j].add(h), p.prof.at[k, j].add(-h)
    f = lambda pr: float(eng.knowledge_at(m, p._replace(prof=pr), t)[1])
    assert float(g[k, j]) == pytest.approx((f(up) - f(dn)) / (2 * h), rel=1e-4)


def test_edge_gradients_with_profile_and_evolution_cache():
    s = make(weight_profile=DROPOUT)
    m, p = eng.model_from_scenario(s), eng.passes_from_scenario(s)
    t = jnp.asarray(sc.sample_times(sc.all_windows(s), s.t_end, 6 * HOUR))
    los, sky = eng.evolution(m, p, t)
    for i in (1, len(t) // 2, len(t) - 1):
        kl, ks = eng.knowledge_at(m, p, t[i])
        assert float(sky[i]) == pytest.approx(float(ks), rel=1e-10)
    g = eng.sensitivities(m, p, s.t_end)
    assert np.all(np.isfinite(np.asarray(g["a"]))) and np.all(np.isfinite(np.asarray(g["b"])))
    k, h = 7, 1.0
    f = lambda pp: float(eng.knowledge_at(m, pp, s.t_end)[1])
    fd = (f(p._replace(a=p.a.at[k].add(h))) - f(p._replace(a=p.a.at[k].add(-h)))) / (2 * h)
    assert float(g["a"][k]) == pytest.approx(fd, rel=1e-4)
