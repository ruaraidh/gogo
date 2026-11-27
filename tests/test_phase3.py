"""Phase 3: dropout analysis, schedule gradients, noise scaling, window sweeps."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from dataclasses import replace

from gogo import scenario as sc, analysis as an
from core_api import eng
from core_api import A
from test_orbiter import scenario as orbiter
from states import Scenario, sky, a_station, a_tracking


@pytest.fixture(scope="module")
def deep():
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=8.0, tracking=(a_tracking(station="Station A", pass_hours=4.0, elevation_mask_deg=10.0),),
                    stations=(a_station(), a_station(name="B", lat_deg=-35.0, lon_deg=148.0)))
    return replace(s, start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))


@pytest.fixture(scope="module")
def setup(deep):
    return eng.model_from_scenario(deep), eng.passes_from_scenario(deep), an.pass_groups(deep)


def test_groups_pair_range_and_doppler(deep, setup):
    _, p, g = setup
    assert len(g) == p.a.shape[0] == 2 * len(an.pass_labels(deep))
    assert (g[0::2] == g[1::2]).all() and (np.diff(g[::2]) == 1).all()


def test_all_kept_equals_knowledge_and_lost_equals_rebuilt_scenario(deep, setup):
    m, p, g = setup
    G = g.max() + 1
    t = deep.t_end
    sig = np.asarray(A.knowledge_for_masks(m, p, np.vstack([np.ones(G), 1 - np.eye(G)[2]]), t, g))
    los, sky = (float(x) for x in eng.knowledge_at(m, p, t))
    assert sig[0, 0] == pytest.approx(los, rel=1e-6) and sig[0, 1] == pytest.approx(sky, rel=1e-9)
    number = an.pass_labels(deep)[2].number                       # losing group 2 = missing_passes=(number,)
    lost = sc.knowledge(deep.vary(0, missing_passes=(number,)), t)
    assert sig[1, 0] == pytest.approx(lost[0], rel=1e-5) and sig[1, 1] == pytest.approx(lost[1], rel=1e-7)


def test_losing_more_is_never_better_and_pairs_are_consistent(deep, setup):
    m, p, g = setup
    combos1, s1, base = A.enumerate_dropouts(m, p, 1, deep.t_end, g)
    combos2, s2, _ = A.enumerate_dropouts(m, p, 2, deep.t_end, g)
    tot = lambda s: np.asarray(A.metric_value(s, "total"))
    t1 = dict(zip(map(tuple, combos1), tot(s1)))
    assert (tot(s1) >= float(A.metric_value(base, "total")) - 1e-12).all()
    for (i, j), v in zip(combos2, tot(s2)):
        assert v >= max(t1[(i,)], t1[(j,)]) * (1 - 1e-9)
    assert len(combos2) == len(g) // 2 * (len(g) // 2 - 1) // 2


def test_marginal_value_equals_finite_difference_of_the_weight(deep, setup):
    m, p, g = setup
    G = g.max() + 1
    d = A.marginal_values(m, p, deep.t_end, g, "total")
    for k in (0, 3):
        h = 1e-4
        up, dn = np.ones((2, G)), np.ones((2, G))
        up[:, k] += h
        dn[:, k] -= h
        f = lambda mk: float(A.metric_value(A.knowledge_for_masks(m, p, mk[:1], deep.t_end, g)[0], "total"))
        assert d[k] == pytest.approx((f(up) - f(dn)) / (2 * h), rel=1e-5)
    assert (d < 0).all()


def test_ranking_matches_single_dropouts_and_greedy_is_monotone(deep, setup):
    m, p, g = setup
    r = A.rank_passes(m, p, deep.t_end, g)
    assert (np.diff(r["cost"][r["order"]]) <= 1e-12).all()
    gr = A.greedy_selection(m, p, deep.t_end, g)
    assert sorted(gr["order"]) == list(range(g.max() + 1)) and (np.diff(gr["metric"]) <= 1e-12).all()
    base = float(A.metric_value(A.knowledge_for_masks(m, p, np.ones((1, g.max() + 1)), deep.t_end, g)[0], "total"))
    assert gr["metric"][-1] == pytest.approx(base, rel=1e-9)


def test_monte_carlo_matches_exact_expectation_and_limits(deep, setup):
    m, p, g = setup
    G = g.max() + 1
    # exact expectation over all 2^G outcomes (use the first 7 passes only, the others always kept)
    k = 7
    allm = np.array([[(i >> j) & 1 for j in range(k)] + [1] * (G - k) for i in range(2 ** k)], float)
    prob = 0.7
    w = np.array([prob ** r.sum() * (1 - prob) ** (k - r[:k].sum() - 0) if False else prob ** r[:k].sum() * (1 - prob) ** (k - r[:k].sum()) for r in allm])
    v = np.asarray(A.metric_value(A.knowledge_for_masks(m, p, allm, deep.t_end, g), "total"))
    exact = float((w * v).sum())
    pv = np.array([prob] * k + [1.0] * (G - k))
    mc = A.monte_carlo_dropout(m, p, pv, 40000, deep.t_end, g, seed=3)
    s = A.summarize(mc)
    assert abs(s["mean"] - exact) < 4 * s["std"] / np.sqrt(s["n"])
    one = A.monte_carlo_dropout(m, p, 1.0, 100, deep.t_end, g)
    assert np.allclose(one["sigma"], one["sigma"][0]) and (one["kept"] == G).all()
    none = A.monte_carlo_dropout(m, p, 0.0, 100, deep.t_end, g)
    assert (none["kept"] == 0).all() and none["sigma"][0, 3] > 10 * one["sigma"][0, 3]


def test_dropout_study_runs_and_formats(deep):
    st = an.dropout_study(deep, p_available=0.8, mc_n=2000, threshold=1.0)
    assert st.pair_matrix().shape == (len(st.labels),) * 2
    assert "Monte Carlo" in st.table() and st.mc_summary["quantiles"][0.5] > 0


def test_schedule_gradients_match_finite_differences(deep, setup):
    m, p, g = setup
    t = deep.t_end
    gr = A.schedule_gradients(m, p, t, "total")

    def f(da=0.0, db=0.0, k=3, dw=0.0):
        a, b, w = np.array(p.a), np.array(p.b), np.array(p.w)
        a[k] += da; b[k] += db; w[k] += dw
        return float(A.metric_value(jnp.concatenate([jnp.zeros(2), jnp.stack(eng.engine.knowledge_rtn_at(m, p._replace(a=jnp.asarray(a), b=jnp.asarray(b), w=jnp.asarray(w)), t))]), "total"))

    h = 1.0
    k = 3
    assert gr["start"][k] == pytest.approx((f(da=h) - f(da=-h)) / (2 * h), rel=1e-4)
    assert gr["end"][k] == pytest.approx((f(db=h) - f(db=-h)) / (2 * h), rel=1e-4)
    assert gr["duration"][k] == pytest.approx((f(da=-h / 2, db=h / 2) - f(da=h / 2, db=-h / 2)) / (2 * h), rel=1e-4)
    assert gr["shift"][k] == pytest.approx((f(da=h, db=h) - f(da=-h, db=-h)) / (2 * h), rel=1e-4)
    dw = float(p.w[k]) * 1e-4
    assert gr["weight"][k] == pytest.approx((f(dw=dw) - f(dw=-dw)) / (2 * dw), rel=1e-5)
    assert gr["elasticity"].sum() < 0 and (gr["elasticity"] <= 1e-12).all()           # more information never hurts


def test_noise_scaling_and_exponent(deep, setup):
    m, p, _ = setup
    s = np.array([0.5, 1.0, 2.0])
    v, ex = A.noise_scaling(m, p, s, deep.t_end, "total")
    assert (np.diff(v) > 0).all()                                                       # noisier data, worse knowledge
    h = 1e-5
    vp, _ = A.noise_scaling(m, p, [np.exp(h)], deep.t_end, "total")
    vm, _ = A.noise_scaling(m, p, [np.exp(-h)], deep.t_end, "total")
    assert ex[1] == pytest.approx((np.log(vp[0]) - np.log(vm[0])) / (2 * h), rel=1e-5)
    assert 0 < ex[1] <= 2.0 + 1e-9                                                      # between prior-dominated and information-dominated
    # and the exponent is minus twice the summed elasticities
    gr = A.schedule_gradients(m, p, deep.t_end, "total")
    assert ex[1] == pytest.approx(-2 * gr["elasticity"].sum(), rel=1e-6)


def test_window_sweep_reproduces_scenarios(deep):
    durs, shifts = [2.0, 4.0], [0.0, 2.0]
    S = an.window_sweep(deep, durs, shifts, metric="total")   # default epoch: the end of the scenario
    assert S.shape == (2, 2)
    for i, d in enumerate(durs):
        for j, o in enumerate(shifts):
            s2 = deep.vary(0, pass_hours=d, offset_hours=o)
            tot = np.linalg.norm(sc.knowledge_rtn(s2, deep.t_end))
            assert S[i, j] == pytest.approx(tot, rel=1e-6)


def test_window_sweep_on_the_orbiter_runs_and_longer_is_better():
    scn = orbiter()
    S = an.window_sweep(scn, [2 / 60, 5 / 60, 20 / 60], [0.0], metric="cross")
    assert S.shape == (3, 1) and (np.diff(S[:, 0]) < 0).all()
    base = sc.knowledge_rtn(scn, scn.t_end)[2]
    assert S[1, 0] == pytest.approx(base, rel=1e-6)
