"""Redesign phase 2: observables, sources, the information accumulator and data latency of `gogo.core`.

Held to three references: the golden record of the legacy engine (the evolution of every closed-form case), the accumulator's own
invariants (data that arrive late give the covariance of the earlier epoch; more delay never helps), and the legacy engine's refusal to
evaluate what only the core can."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from core_api import eng
from gogo import scenario as sc
from gogo.core import information as I, sources as S
from gogo.core.compile import compile_model
from golden import cases, compare, outputs

DAY, HOUR = 86400.0, 3600.0
CLOSED = ("cruise", "cruise_events", "kepler", "shared_bias", "geo", "geo_j2", "formation")


def with_latency(scn, latency_s=0.0, arrival="streaming", event_latency_s=0.0):
    return replace(scn, tracking=tuple(replace(t, latency_s=latency_s, arrival=arrival) for t in scn.tracking),
                   events=tuple(replace(e, latency_s=event_latency_s) for e in scn.events))


def Pq(model, src, t):
    return np.asarray(I.parameter_covariance(model, src, float(t)))


def err(a, b):
    return compare.error("x.P", a, b)


# ------------------------------------------------------------------------------------------------------------------------ parity
@pytest.mark.parametrize("name", CLOSED)
def test_evolution_matches_the_legacy_record(name):
    want = {k: v for k, v in np.load(cases.__file__.replace("cases.py", f"data/{name}.npz")).items() if k.startswith("evolution.")}
    got = outputs.record(outputs.CoreEngine(), cases.CASES[name](), ())
    rtol = cases.RTOL[cases.FAMILY[name]]
    bad = compare.compare(got, want, rtol)
    assert not bad, f"{name}: " + ", ".join(f"{k} {e:.2e}" for k, e in bad)


# ------------------------------------------------------------------------------------------------------------------------ the arrival rule
def _table(a, b, latency, batch):
    a, b, latency = (jnp.asarray(x, float) for x in (a, b, latency))
    K = a.shape[0]
    z = jnp.zeros(K, jnp.int32)
    return S.PassTable(z, z, z, z, z, a, b, jnp.ones(K), jnp.zeros(K), jnp.ones((K, 2)), z - 1, latency, jnp.asarray(batch))


def test_arrival_rule_of_streaming_and_batch_passes():
    p = _table([0.0, 0.0, 0.0, 0.0], [100.0, 100.0, 100.0, 100.0], [0.0, 30.0, 0.0, 30.0], [False, False, True, True])
    end = lambda t: np.asarray(S.available_end(p, t))
    assert np.allclose(end(-5.0), [0, 0, 0, 0])
    assert np.allclose(end(50.0), [50, 20, 0, 0])             # streaming: the data taken up to t - L; batch: nothing yet
    assert np.allclose(end(100.0), [100, 70, 100, 0])         # a batch pass with no latency is complete at its end
    assert np.allclose(end(129.0), [100, 99, 100, 0])
    assert np.allclose(end(130.0), [100, 100, 100, 100])      # everything has arrived at b + L
    assert np.allclose(end(1e9), [100, 100, 100, 100])
    e = S.EventTable(*([jnp.zeros(2, jnp.int32)] * 5), jnp.asarray([10.0, 10.0]), jnp.ones(2), jnp.asarray([0.0, 5.0]))
    assert np.allclose(S.arrived(e, 12.0), [1.0, 0.0]) and np.allclose(S.arrived(e, 15.0), [1.0, 1.0]) and np.allclose(S.arrived(e, 9.9), [0.0, 0.0])


def test_the_number_of_passes_in_progress_counts_the_latency_shifted_windows():
    p = _table([0.0, 50.0, 200.0], [100.0, 150.0, 300.0], [0.0, 0.0, 0.0], [False] * 3)
    assert S.max_concurrent(p) == 2
    assert S.max_concurrent(p._replace(batch=jnp.asarray([True] * 3))) == 1           # a batch pass is never partly in
    assert S.max_concurrent(p._replace(latency=jnp.asarray([0.0, 500.0, 1000.0]))) == 1   # delayed apart, they no longer overlap


# ------------------------------------------------------------------------------------------------------------------------ latency
@pytest.fixture(scope="module")
def cruise():
    scn = cases.CASES["cruise"]()
    model, src = compile_model(scn)
    return scn, model, src


def test_streaming_latency_gives_the_covariance_of_the_earlier_epoch(cruise):
    scn, model, src0 = cruise
    L = 2.0 * HOUR
    _, srcL = compile_model(with_latency(scn, L))
    a, b = np.asarray(src0.passes.a), np.asarray(src0.passes.b)
    for t in (a[0] + 1000.0, 0.5 * (a[2] + b[2]), b[4] + 300.0, b[-1] + 3 * DAY):        # in a pass, after the pass, at the end
        assert err(Pq(model, srcL, t + L), Pq(model, src0, t)) < 1e-9


def test_batch_arrival_waits_for_the_whole_pass(cruise):
    scn, model, src0 = cruise
    L = 1.0 * HOUR
    _, srcB = compile_model(with_latency(scn, L, "batch"))
    a, b = np.unique(np.asarray(src0.passes.a)), np.unique(np.asarray(src0.passes.b))      # one window per pass (range and Doppler share it)
    j = 3
    after = Pq(model, src0, b[j] + 100.0)                                                 # everything up to the end of pass j
    assert err(Pq(model, srcB, b[j] + L + 100.0), after) < 1e-9                           # arrived
    assert err(Pq(model, srcB, b[j] + L - 1.0), Pq(model, src0, b[j - 1] + 100.0)) < 1e-9  # not yet: still the previous pass
    mid = 0.5 * (a[j + 1] + b[j + 1])
    assert err(Pq(model, srcB, mid + L), after) < 1e-9                                    # a batch pass in progress adds nothing
    assert err(Pq(model, srcB, 0.5 * a[0]), np.eye(model.n)) < 1e-12                      # nothing at all: the prior


def test_a_late_event_arrives_at_its_time_plus_the_latency():
    scn = cases.CASES["cruise_events"]()
    L = 1.0 * DAY
    lat = with_latency(scn, 0.0, event_latency_s=L)
    model, s_lat = compile_model(lat)
    _, s_now = compile_model(scn)
    _, s_none = compile_model(replace(scn, events=()))
    tk = np.asarray(s_now.events.t)[0]
    t_before, t_after = tk + 0.5 * L, tk + L + 600.0
    assert err(Pq(model, s_lat, t_before), Pq(model, s_none, t_before)) < 1e-9             # the event has not arrived
    assert err(Pq(model, s_lat, t_after), Pq(model, s_now, t_after)) < 1e-9               # it has
    assert err(Pq(model, s_now, t_before), Pq(model, s_none, t_before)) > 1e-6            # and it did matter


def test_more_delay_never_helps_and_a_long_one_is_the_prior(cruise):
    scn, model, src = cruise
    t = float(np.asarray(src.passes.b)[5]) + 600.0
    P = np.asarray(I.delay_sweep(model, src, t, [0.0, 1 * HOUR, 6 * HOUR, 1 * DAY, 100 * DAY]))
    sky = [np.sqrt(np.trace(p[:3, :3])) for p in P]                                        # RSS position sigma
    assert all(sky[i] <= sky[i + 1] * (1 + 1e-9) for i in range(4)), sky
    J = np.asarray(model.trajectory.sensitivity(model.trajectory.arcs(), t)[1])             # the prior, mapped to the state at t
    assert err(P[-1], J @ J.T) < 1e-9                                                      # nothing has arrived after 100 days
    assert sky[0] < 0.1 * sky[-1]


def test_the_delay_sweep_equals_separate_runs(cruise):
    scn, model, src = cruise
    t, ds = float(np.asarray(src.passes.b)[4]) + 900.0, [0.0, 3 * HOUR, 20 * HOUR]
    P = np.asarray(I.delay_sweep(model, src, t, ds))
    for d, p in zip(ds, P):
        one = np.asarray(I.state_covariance(model, I.delayed(src, d), t))
        assert err(p, one) < 1e-12
    _, src_h = compile_model(with_latency(scn, 3 * HOUR))
    assert err(P[1], np.asarray(I.state_covariance(model, src_h, t))) < 1e-9               # = settings with that latency


def test_the_knowledge_is_differentiable_in_the_latency(cruise):
    scn, model, src = cruise
    t = float(0.5 * (np.asarray(src.passes.a)[4] + np.asarray(src.passes.b)[4]))        # a pass in progress

    def sky(d):
        P = I.state_covariance(model, I.delayed(src, d), t)[:3, :3]
        return jnp.sqrt(jnp.trace(P))

    g = float(jax.grad(sky)(1000.0))
    h = 1.0
    fd = float((sky(1000.0 + h) - sky(1000.0 - h)) / (2 * h))
    assert g > 0 and np.isclose(g, fd, rtol=1e-4)


def test_the_evolution_samples_the_arrival_times():
    scn = with_latency(cases.CASES["cruise"](), 2 * HOUR)
    e = sc.evolution(scn, grid_hours=24.0, engine="core")
    b = np.array([w[1] for w in e.windows])
    for x in b + 2 * HOUR:
        assert np.isclose(e.t, x, atol=1e-6).any()
    e0 = sc.evolution(cases.CASES["cruise"](), grid_hours=24.0, engine="core")
    assert np.all(e.sigma_sky[np.isin(e.t, e0.t)] >= e0.sigma_sky[np.isin(e0.t, e.t)] * (1 - 1e-9))


# ------------------------------------------------------------------------------------------------------------------------ composition
def test_shared_biases_are_registry_parameters():
    scn = cases.CASES["shared_bias"]()
    model, src = compile_model(scn)
    assert model.bias_base == 6 and model.bias_dim >= 1
    kinds = [p.kind for p in model.registry]
    assert kinds == ["state", "bias"]
    names = model.registry.names
    assert names[model.bias_base].startswith("shared_bias[0]") and len(names) == model.n
    assert int(np.asarray(src.passes.grp).max()) + 1 == (model.n - model.bias_base) // model.bias_dim


def test_a_formation_has_several_bodies_and_inter_body_links():
    scn = cases.CASES["formation"]()
    model, src = compile_model(scn)
    assert model.trajectory.n_bodies == 2 and model.n == 12
    assert (np.asarray(src.passes.body) != np.asarray(src.passes.body2)).any()            # an inter-body link
    e = sc.evolution(scn, grid_hours=24.0, covariance=True, engine="core")
    assert e.P.shape[1:] == (12, 12) and e.x_nom.shape[1] == 12


def test_a_registered_observable_works_in_the_core():
    from gogo.core import observables as CO
    CO.register(CO.Observable("range_sq", lambda ctx, x: ((x[:3] - ctx.rs1) @ (x[:3] - ctx.rs1))[None] / 1e3, 1, 1, "km2"))
    try:
        i = CO.index("range_sq")
        scn = cases.CASES["cruise"]()
        model, _ = compile_model(scn)
        arcs = model.trajectory.arcs()
        g = I.sensitivity(model, arcs, 4 * DAY, 0, 0, i)
        r = I.sensitivity(model, arcs, 4 * DAY, 0, 0, CO.index("range"))
        x = np.asarray(model.trajectory.at(arcs, 4 * DAY)[0])[:3]
        d = x - np.asarray(model.geometry.link_context(4 * DAY, 0, 0).rs1)
        assert np.allclose(np.asarray(g)[0], 2 * np.linalg.norm(d) / 1e3 * np.asarray(r)[0], rtol=1e-9)    # d(rho^2/1e3) = 2 rho drho / 1e3
    finally:
        CO.unregister("range_sq")


# ------------------------------------------------------------------------------------------------------------------------ the reference solver
def test_the_reference_solver_refuses_what_only_the_default_engine_evaluates():
    late = with_latency(cases.CASES["cruise"](), 3600.0)
    with pytest.raises(NotImplementedError, match="core"):
        sc.evolution(late, grid_hours=24.0, engine="reference")
    with pytest.raises(NotImplementedError, match="core"):
        sc.evolution(with_latency(cases.CASES["cruise_events"](), 0.0, event_latency_s=3600.0), grid_hours=24.0, engine="reference")


def test_latency_settings_are_validated():
    t = cases.CASES["cruise"]().tracking[0]
    with pytest.raises(ValueError, match="arrival"):
        replace(t, arrival="sometimes")
    with pytest.raises(ValueError, match="negative"):
        replace(t, latency_s=-1.0)
    with pytest.raises(ValueError, match="negative"):
        replace(cases.CASES["cruise_events"]().events[0], latency_s=-5.0)
