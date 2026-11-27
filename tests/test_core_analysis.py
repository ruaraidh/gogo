"""Redesign phase 6: the analyses of `gogo.core` (lost passes, ranking, greedy selection, Monte Carlo, schedule gradients, noise scaling,
window sweeps, schedule optimisation, parameter knowledge).

Held to the golden record of the legacy analyses, to finite differences of the knowledge itself, and to what the core adds: data that have not arrived by the epoch are not part
of the study (latency), and the studies run on a flyby with a manoeuvre and random accelerations."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from gogo import analysis as an, optimize as op, proximity as X, scenario as sc
from gogo.core import analysis as CA
from gogo.core.compile import compile_model
from gogo.scenario import DAY, HOUR
from golden import cases, compare, outputs
from states import Scenario, a_station, a_tracking, sky
from test_core_flyby import flyby_with_impulses

GOLDEN = [("cruise", "dropout"), ("cruise", "noise_scaling"), ("kepler", "dropout"), ("kepler", "noise_scaling"), ("cruise_events", "dropout"),
          ("geo", "dropout"), ("formation", "dropout"), ("kepler_manoeuvre", "noise_scaling"), ("proximity", "dropout")]


def mask_scenario(days=4.0, stations=2, **kw):
    stn = (a_station("A", 40.0, 0.0), a_station("B", -35.0, 150.0))[:stations]
    trk = tuple(a_tracking(station=stn[i].name, pass_hours=3.0, elevation_mask_deg=10.0, **kw) for i in range(stations))
    return Scenario(spacecraft=(sc.SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-3))),), stations=stn, tracking=trk, duration_days=days)


# ------------------------------------------------------------------------------------------------------------------------ parity
@pytest.mark.parametrize("name,analysis", GOLDEN)
def test_the_analyses_match_the_legacy_record(name, analysis):
    want = {k: v for k, v in np.load(cases.__file__.replace("cases.py", f"data/{name}.npz")).items() if k.split(".")[0] == analysis}
    got = outputs.record(outputs.CoreEngine(), cases.CASES[name](), (analysis,))
    got = {k: v for k, v in got.items() if k.split(".")[0] == analysis}
    bad = compare.compare(got, want, cases.RTOL[cases.FAMILY[name]], cases.KEY_RTOL.get(name))
    assert not bad, f"{name}/{analysis}: " + ", ".join(f"{k} {e:.2e}" for k, e in bad)


def test_scenario_level_studies_run_on_a_visibility_mask():
    scn = mask_scenario()
    b = an.dropout_study(scn, p_available=0.8, mc_n=4000)
    assert np.all(np.isfinite(b.baseline)) and np.all(b.single >= b.baseline - 1e-9) and len(b.ranking["order"]) == len(b.labels)
    assert b.mc_summary["quantiles"].keys() and b.mc["sigma"].shape[0] == 4000
    g = an.schedule_gradients(scn)
    for k in ("value", "start", "end", "duration", "shift", "weight", "elasticity"):
        assert np.all(np.isfinite(g[k])), k
    w = an.window_sweep(scn, [1.0, 2.0, 3.0], [-1.0, 0.0, 1.0])
    assert w.shape == (3, 3) and np.all(np.isfinite(w))


def test_knowledge_and_state_covariance_agree_with_the_reference_solver():
    scn = cases.CASES["kepler"]()
    t = scn.t_end
    assert np.allclose(sc.knowledge(scn, t), sc.knowledge(scn, t, engine="reference"), rtol=1e-4)
    assert np.allclose(sc.knowledge_rtn(scn, t), sc.knowledge_rtn(scn, t, engine="reference"), rtol=1e-4)
    b = sc.state_covariance(scn, t)
    assert np.all(np.isfinite(b.P)) and np.allclose(b.P, b.P.T, rtol=1e-9, atol=0)


def test_parameter_knowledge_of_a_proximity_scenario_is_the_one_of_the_registry():
    scn = cases.CASES["proximity"]()
    b = X.parameter_knowledge(scn)
    assert b["GM"] > 0 and b["Cr"] > 0 and np.isclose(b["GM_rel"], b["GM"] / scn.small_body.gm_km3s2, rtol=1e-9)
    assert np.all(np.sqrt(np.diag(b["rel"])) > 0) and np.all(np.sqrt(np.diag(b["body"])) > 0)


# ------------------------------------------------------------------------------------------------------------------------ derivatives
def test_gradients_match_finite_differences_of_the_knowledge():
    scn = mask_scenario(3.0, stations=1)
    model, src = compile_model(scn)
    t = scn.t_end
    g = CA.schedule_gradients(model, src, t)
    p = src.passes
    f = lambda w: float(CA.metric_value(CA.sigma_at(model, src._replace(passes=p._replace(w=w)), t), "total"))
    k = int(np.argmax(np.abs(g["weight"])))
    h = 1e-6 * float(p.w[k])
    e = jnp.zeros_like(p.w).at[k].set(h)
    fd = (f(p.w + e) - f(p.w - e)) / (2 * h)
    assert np.isclose(g["weight"][k], fd, rtol=1e-5)
    kk = int(np.argmax(np.abs(g["end"])))
    fb = lambda b: float(CA.metric_value(CA.sigma_at(model, src._replace(passes=p._replace(b=b)), t), "total"))
    hb = 1.0                                                                            # one second
    eb = jnp.zeros_like(p.b).at[kk].set(hb)
    assert np.isclose(g["end"][kk], (fb(p.b + eb) - fb(p.b - eb)) / (2 * hb), rtol=1e-4)


def test_the_marginal_value_of_a_pass_is_the_derivative_of_the_metric_with_its_weight():
    scn = mask_scenario(3.0, stations=1)
    model, src = compile_model(scn)
    from gogo.analysis import pass_groups
    groups = pass_groups(scn)
    prep = CA.prepare(model, src, scn.t_end, groups)
    m = CA.marginal_values(model, src, scn.t_end, groups, prep=prep)
    G = int(groups.max()) + 1
    k, h = int(np.argmin(m)), 1e-6
    up, dn = np.ones((1, G)), np.ones((1, G))
    up[0, k] += h
    dn[0, k] -= h
    v = lambda mask: float(CA.metric_value(CA.knowledge_for_masks(model, src, mask, scn.t_end, groups, prep=prep)[0], "total"))
    assert np.isclose(m[k], (v(up) - v(dn)) / (2 * h), rtol=1e-5)


# ------------------------------------------------------------------------------------------------------------------------ latency
def test_data_that_have_not_arrived_are_not_part_of_the_study():
    """Batch passes with a long latency: at the end of the scenario the last passes are still on their way. Losing them costs nothing, their
    schedule gradients vanish, and the baseline is the knowledge the evolution gives."""
    scn = mask_scenario(4.0, stations=1, latency_s=30 * HOUR, arrival="batch")
    study = an.dropout_study(scn, p_available=None, mc_n=0)
    late = np.array([lb.b + 30 * HOUR > scn.t_end for lb in study.labels])
    assert late.any() and (~late).any()
    cost = np.asarray(study.ranking["cost"])
    assert np.allclose(cost[late], 0.0, atol=1e-12) and np.all(cost[~late] > 0)
    assert np.allclose(study.single[late], study.baseline, rtol=1e-12)
    ev = sc.evolution(scn, grid_hours=12.0)
    assert np.isclose(ev.sigma_los[-1], study.baseline[0], rtol=1e-6)
    g = an.schedule_gradients(scn)
    ge = np.asarray(g["groups"])
    assert np.all(g["weight"][np.isin(ge, np.nonzero(late)[0])] == 0.0)


# ------------------------------------------------------------------------------------------------------------------------ the optimiser
def test_the_schedule_optimum_respects_the_budget_and_beats_the_equal_share():
    scn = mask_scenario(4.0, stations=1)
    b = op.optimize_schedule(scn, budget_hours=6.0, nq=4)
    assert b.success and b.length_h.sum() <= 6.0 + 1e-6
    assert b.objective < 0.999 * b.objective_reference
    cand = op.candidate_scenario(scn)
    p = b.passes(cand)
    s = CA.sigma_at(*compile_model(cand)[:1], p, b.t, 4)
    assert np.allclose(np.asarray(s), b.sigma, rtol=1e-6)


# ------------------------------------------------------------------------------------------------------------------------ the new reach
def test_the_studies_run_on_a_flyby_with_a_manoeuvre_and_random_accelerations():
    scn = flyby_with_impulses()
    study = an.dropout_study(scn, p_available=0.9, mc_n=2000)
    model, src = compile_model(scn)
    assert np.isclose(float(CA.metric_value(study.baseline, "total")), float(CA.metric_value(CA.sigma_at(model, src, scn.t_end), "total")), rtol=1e-9)
    assert np.all(np.isfinite(study.ranking["cost"])) and np.all(study.ranking["cost"] >= -1e-12)
    assert study.mc_summary["mean"] >= float(CA.metric_value(study.baseline, "total")) * (1 - 1e-9)
    metric, exponent = an.noise_scaling(scn, [0.5, 1.0, 2.0])
    assert np.all(np.diff(metric) > 0) and np.all(exponent >= 0)
