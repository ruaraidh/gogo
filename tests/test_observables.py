"""Phase 2: observable registry, delta-DOR, angles, discrete events, and the extension contract."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from gogo import scenario as sc, reference as ref
from core_api import eng
from core_api import E, param_rotation
from gogo.core import observables as O
from states import Scenario, an_event, sky, a_station, a_tracking

DAY, HOUR = sc.DAY, sc.HOUR
STB = a_station(name="Station B", lat_deg=-31.0, lon_deg=116.0)


def make(dynamics="cruise", events=(), days=6.0, **vary):
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=days, stations=(a_station(), STB), tracking=(a_tracking(station="Station A"),))
    s = sc.replace(s.with_spacecraft(dynamics=dynamics), events=tuple(events),
                   start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))
    return s.vary(doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-3, **vary)


DDOR = an_event(first_day=2.0, every_days=1.0, transit_offset_hours=-3.9)
ANG = an_event(observable="angles", stations=("Station A",), times_days=(1.5, 3.5), sigma=1e-6)


def engine(s, t):
    return np.array([float(x) for x in eng.knowledge_at(eng.model_from_scenario(s), eng.passes_from_scenario(s), t)])


def reference(s, t, dt=10.0):
    return np.array(sc.knowledge_at(sc.build_model(s), sc.build_passes(s), t, dt=dt, events=sc.build_events(s)))


# ---------------------------------------------------------------------------------- registry
def test_builtin_registry_is_stable():
    assert [o.name for o in O.observables()][:4] == ["range", "doppler", "delta_dor", "angles"]
    assert (O.index("range"), O.index("doppler")) == (E.OBS_RANGE, E.OBS_DOPPLER)
    assert [o.dim for o in O.observables()][:4] == [1, 1, 1, 2]
    assert [o.n_stations for o in O.observables()][:4] == [1, 1, 2, 1]
    with pytest.raises(KeyError):
        O.index("nope")


# ---------------------------------------------------------------------------------- partials
@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
@pytest.mark.parametrize("name,sts", [("delta_dor", (0, 1)), ("angles", (0,)), ("range", (0,)), ("doppler", (0,))])
def test_autodiff_partials_match_reference(dynamics, name, sts):
    s = make(dynamics)
    model, refm = eng.model_from_scenario(s), sc.build_model(s)
    for t in (0.0, 5 * HOUR, 60 * HOUR):
        g = np.asarray(E.sensitivity(model, t, sts[0], sts[-1], O.index(name)))
        g_ref = ref.observable_partials(refm, name, sts, np.array([t]), refm.p_nom)[0] * refm.prior_sigma
        g = (g @ param_rotation(model))[: g_ref.shape[0]]                    # the core's parameters are ICRF, the reference's ecliptic
        if name == "angles" and dynamics == "kepler":
            # Angles are taken in the model axes: ecliptic longitude/latitude in the reference, right ascension/declination since the heliocentric
            # model computes in ICRF (step G1b). The two pairs are the same on-sky directions rotated in the plane of the sky, and both components
            # have one sigma, so what enters the information is the same: compare g^T g, not the components.
            gg, gr = g.T @ g, g_ref.T @ g_ref
            assert np.allclose(gg, gr, rtol=1e-6, atol=1e-8 * np.abs(gr).max())
            continue
        assert np.allclose(g, g_ref, rtol=1e-6, atol=1e-8 * np.abs(g_ref).max())
        assert np.abs(np.asarray(E.sensitivity(model, t, sts[0], sts[-1], O.index(name)))[g_ref.shape[0]:]).max(initial=0) == 0


@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
def test_reference_partials_match_finite_differences_of_h(dynamics):
    """Independent check of the analytic partials: central differences of h itself."""
    s = make(dynamics)
    m = sc.build_model(s)
    p, t = m.p_nom, np.array([3 * HOUR, 40 * HOUR])
    lat0 = np.arcsin((lambda d: d[:, 2] / np.linalg.norm(d, axis=1))(m.spacecraft(t, p)[0] - m.observer(0, t)[0]))

    def h_ang(tt, pp):                                          # cos(latitude) held at the nominal value
        d = m.spacecraft(tt, pp)[0] - m.observer(0, tt)[0]
        return np.stack([np.arctan2(d[:, 1], d[:, 0]) * np.cos(lat0), np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1))], 1)

    cases = (("delta_dor", (0, 1), lambda tt, pp: ref.h_delta_dor(m, 0, 1, tt, pp)[:, None]),
             ("angles", (0,), h_ang))
    for name, sts, h in cases:
        G = ref.observable_partials(m, name, sts, t, p)
        for j in range(6):
            step = 3e3 if j < 3 else 3e-2
            e = np.eye(6)[j] * step
            fd = (h(t, p + e) - h(t, p - e)) / (2 * step)
            assert np.allclose(fd, G[:, :, j], rtol=1e-4, atol=1e-6 * np.abs(G).max()), (name, j)


# ---------------------------------------------------------------------------------- knowledge
@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
@pytest.mark.parametrize("events", [(DDOR,), (ANG,), (DDOR, ANG)])
def test_engine_matches_reference_with_events(dynamics, events):
    s = make(dynamics, events)
    for t in (1.7 * DAY, 2.2 * DAY, 4.5 * DAY, s.t_end):
        assert np.allclose(engine(s, t), reference(s, t), rtol=2e-5), (dynamics, t)


def test_matches_high_precision_reference_with_events():
    pytest.importorskip("mpmath")
    s = make("cruise", (ANG,))
    rm, rp, ev = sc.build_model(s), sc.build_passes(s), sc.build_events(s)
    t = sc.all_windows(s)[2][1]
    Pq = ref.covariance_mp(rm, sc.clip_passes(rp, t), dt=20.0, events=[e for e in ev if e.t <= t])
    assert np.allclose(engine(s, t), ref.knowledge_from_covariance(rm, Pq, t), rtol=5e-6)


def test_vector_observable_pass_with_bias_matches_reference():
    """Continuous angle passes: two components, each with its own bias."""
    s = make("cruise", ())
    rm = sc.build_model(s)
    base = sc.build_passes(s)
    extra = [ref.Pass(0, "angles", a, b, 1e-6, 60.0, 5e-7) for a, b in sc.all_windows(s)[:3]]
    passes = base + extra
    fm, fp = eng.model_from_scenario(s), eng.passes_from_reference(passes)
    t = sc.all_windows(s)[3][1]
    got = np.array([float(x) for x in eng.knowledge_at(fm, fp, t)])
    want = np.array(sc.knowledge_at(rm, passes, t, dt=10.0))
    assert np.allclose(got, want, rtol=2e-5)


def test_baseline_pass_with_two_stations_matches_reference():
    s = make("cruise", ())
    rm = sc.build_model(s)
    wins = sc.all_windows(s)
    extra = [ref.Pass(0, "delta_dor", a, a + 1.5 * HOUR, 5e-11, 60.0, 1e-11, station2=1) for a, _ in wins[2:4]]
    passes = sc.build_passes(s) + extra
    fm, fp = eng.model_from_scenario(s), eng.passes_from_reference(passes)
    t = wins[4][1]
    got = np.array([float(x) for x in eng.knowledge_at(fm, fp, t)])
    assert np.allclose(got, sc.knowledge_at(rm, passes, t, dt=10.0), rtol=2e-5)


def test_brute_force_augmented_system_agrees_with_schur_form():
    """Explicit bias parameters per component (augmented normal matrix) vs the centred Schur complement,
    with events and vector observables in the mix."""
    s = make("cruise", (DDOR, ANG))
    rm = sc.build_model(s)
    passes = sc.build_passes(s) + [ref.Pass(0, "angles", a, b, 1e-6, 60.0, 5e-7) for a, b in sc.all_windows(s)[3:5]]
    ev = sc.build_events(s)
    A = ref.covariance_augmented(rm, passes, dt=20.0, events=ev)
    B = ref.covariance(rm, passes, dt=20.0, events=ev)
    assert np.allclose(A, B, rtol=5e-5, atol=1e-5 * np.abs(B).max())     # explicit matrix: float64-conditioning limited


# ---------------------------------------------------------------------------------- event behaviour
def test_event_is_a_jump_at_its_epoch_and_helps():
    s = make("cruise", (DDOR,))
    te = sc.build_events(s)[0].t
    before, at = engine(s, te - 1.0)[1], engine(s, te)[1]
    assert at < 0.9 * before                                   # a delta-DOR session is a big step in the sky knowledge
    assert engine(s, s.t_end)[1] < engine(make("cruise"), s.t_end)[1]


def test_events_appear_in_the_evolution_samples_and_curve():
    s = make("cruise", (DDOR,))
    evo = sc.evolution(s, grid_hours=6.0)
    te = np.array(evo.events)
    assert len(te) == 4 and all(np.any(np.isclose(evo.t, x)) and np.any(np.isclose(evo.t, x - 1.0)) for x in te)
    i = int(np.argmin(np.abs(evo.t - te[0])))
    assert evo.sigma_sky[i] < evo.sigma_sky[i - 1]


def test_more_weight_is_better_and_evolution_cache_matches_pointwise():
    s = make("kepler", (DDOR, ANG))
    m, p = eng.model_from_scenario(s), eng.passes_from_scenario(s)
    t = jnp.asarray(sc.sample_times(sc.all_windows(s), s.t_end, 6 * HOUR, [e.t for e in sc.build_events(s)]))
    los, sky = eng.evolution(m, p, t)
    for i in (1, len(t) // 3, len(t) // 2, len(t) - 1):
        kl, ks = eng.knowledge_at(m, p, t[i])
        assert float(sky[i]) == pytest.approx(float(ks), rel=1e-10)
    stronger = p._replace(events=p.events._replace(w=4.0 * p.events.w))
    assert float(eng.knowledge_at(m, stronger, s.t_end)[1]) < float(eng.knowledge_at(m, p, s.t_end)[1])


def test_event_gradients_match_finite_differences():
    s = make("cruise", (DDOR, ANG))
    m, p = eng.model_from_scenario(s), eng.passes_from_scenario(s)
    t = s.t_end
    g = eng.sensitivities(m, p, t)
    assert g["ev_w"].shape == p.events.w.shape and np.all(np.asarray(g["ev_w"]) <= 1e-12)    # weight never hurts
    f = lambda ev: float(eng.knowledge_at(m, p._replace(events=ev), t)[1])
    for k in (1, 3):
        h = 1e-4 * float(p.events.w[k])
        fd = (f(p.events._replace(w=p.events.w.at[k].add(h))) - f(p.events._replace(w=p.events.w.at[k].add(-h)))) / (2 * h)
        assert float(g["ev_w"][k]) == pytest.approx(fd, rel=1e-4)
        ht = 5.0
        fd = (f(p.events._replace(t=p.events.t.at[k].add(ht))) - f(p.events._replace(t=p.events.t.at[k].add(-ht)))) / (2 * ht)
        assert float(g["ev_t"][k]) == pytest.approx(fd, rel=1e-3, abs=1e-9)


def test_scenario_validation_and_describe():
    bad = make("cruise", (an_event(observable="delta_dor", stations=("Station A",), times_days=(2.0,)),))
    with pytest.raises(ValueError):
        sc.build_events(bad)
    txt = sc.describe(make("cruise", (DDOR, ANG)))
    assert "Events" in txt and "delta_dor" in txt and "angles" in txt


def test_event_visibility_helper():
    s = make("cruise", (DDOR,))
    te = sc.build_events(s)[0].t
    assert sc.elevation_deg(s, 0, te)[0] > 10 and sc.elevation_deg(s, 1, te)[0] > 5     # up at both stations


# ---------------------------------------------------------------------------- extension contract
@pytest.fixture()
def toy():
    """A new observable defined here, in a test file, and registered through the public API only."""
    def h_toy(ctx, x):                                            # 3 components: position relative to the station [Mm]
        return (x[:3] - ctx.rs1) / 1e3

    idx = eng.register(eng.Observable("toy_rel_pos", h_toy, dim=3, n_stations=1, units="Mm"))
    yield idx
    O.unregister("toy_rel_pos")


def _toy_numpy(refm, t, p):
    d = (refm.spacecraft(t, p)[0] - refm.observer(0, t)[0]) / 1e3
    return d


def _fd_partials(refm, t):
    """Independent partials of the toy observable: central differences wrt the physical epoch state, in q-space."""
    G = np.zeros((len(t), 3, 6))
    for j in range(6):
        step = 3e3 if j < 3 else 3e-2
        e = np.eye(6)[j] * step
        G[:, :, j] = (_toy_numpy(refm, t, refm.p_nom + e) - _toy_numpy(refm, t, refm.p_nom - e)) / (2 * step)
    return G * refm.prior_sigma


def test_toy_observable_needs_no_change_to_engine_or_scenario(toy):
    """Events and a continuous pass of a brand-new, 3-component observable; brute-force information from
    finite-difference partials and explicit quadrature, compared with the engine."""
    s = make("cruise", ())
    refm = sc.build_model(s)
    m = eng.model_from_scenario(s)
    base = eng.passes_from_scenario(s)
    assert O.max_dim() == 3 and toy == len(O.BUILTIN)

    t_ev, sig = np.array([1.2 * DAY, 3.1 * DAY]), 2e-4
    ev = eng.Events(station=jnp.zeros(2, jnp.int32), station2=jnp.zeros(2, jnp.int32), obs=jnp.full(2, toy, jnp.int32),
                     t=jnp.asarray(t_ev), w=jnp.full(2, 1 / sig ** 2))
    a, b, w = 2.0 * DAY, 2.0 * DAY + 4 * HOUR, 1.0 / (1e-3 ** 2 * 60.0)
    pass_ = eng.Passes(station=jnp.zeros(1, jnp.int32), obs=jnp.asarray([toy], jnp.int32), a=jnp.asarray([a]),
                        b=jnp.asarray([b]), w=jnp.asarray([w]), sb2=jnp.zeros(1))
    t_eval = 5.0 * DAY
    got = np.array([float(x) for x in eng.knowledge_at(m, pass_._replace(events=ev), t_eval)])

    # brute force: prior + events + fine rectangle quadrature of the pass (no bias), numpy only
    L = np.eye(6)
    for t in t_ev:
        G = _fd_partials(refm, np.array([t]))[0]
        L += G.T @ G / sig ** 2
    n = 4000
    tt = a + (np.arange(n) + 0.5) * (b - a) / n
    G = _fd_partials(refm, tt)
    L += w * (b - a) / n * np.einsum("nmi,nmj->ij", G, G)
    want = ref.knowledge_from_covariance(refm, np.linalg.inv(L), t_eval)
    assert np.allclose(got, want, rtol=2e-4)

    # the engine's other observables are unaffected by the larger padded dimension
    s2 = make("cruise", (DDOR,))
    assert np.allclose(engine(s2, s2.t_end), reference(s2, s2.t_end), rtol=2e-5)


def test_unregister_restores_the_registry():
    n0 = len(O.observables())
    idx = eng.register(eng.Observable("tmp", lambda ctx, x: x[:1], 1, 1))
    assert idx == n0 and len(O.observables()) == n0 + 1
    O.unregister("tmp")
    assert len(O.observables()) == n0
    with pytest.raises(ValueError):
        O.unregister("range")
