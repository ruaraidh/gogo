"""Several bodies: block structure, inter-body observables, consistency with the single-body engine."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

from gogo import scenario as sc
from core_api import eng
from core_api import E
from gogo.core import observables as O

from states import Scenario, companion, earth_orbit, a_link, sky, a_station, a_tracking

HOUR = 3600.0


def two_body():
    """(single-body scenario, its model, the two-body model of the formation with a ground-tracked companion)."""
    scn = formation(link=False, track_second=True)
    single = replace(scn, spacecraft=scn.spacecraft[:1], tracking=scn.tracking[:1], links=())
    return single, eng.model_from_scenario(single), eng.model_from_scenario(scn), scn


def test_independent_ground_links_give_block_diagonal_covariance():
    single, m1, m2, both = two_body()
    t = jnp.asarray([3.0 * 86400])
    P1, _ = E.evolution_covariance(m1, eng.passes_from_scenario(single), t)
    P, x = E.evolution_covariance(m2, eng.passes_from_scenario(both), t)
    assert P.shape == (1, 12, 12) and x.shape == (1, 12)
    # each body is tracked by its own passes: the cross block vanishes, and body 0 is the single-body result
    assert np.allclose(P[0, :6, :6], P1[0], rtol=1e-6, atol=1e-12)
    assert np.abs(P[0, :6, 6:]).max() < 1e-9 * np.abs(P[0]).max()


def test_pair_sensitivity_matches_finite_differences():
    _, _, m2, _ = two_body()
    t = 1.3 * 86400
    for name in ("isl_range", "isl_rate", "isl_angles"):
        o = O.index(name)
        g = np.asarray(E.sensitivity(m2, t, 0, 0, o, 0, 1))
        dim = O.observables()[o].dim

        x0 = E.spacecraft_state(m2, t, m2.p_nom)
        d0 = x0[6:9] - x0[:3]
        cl0 = np.cos(np.arcsin(d0[2] / np.linalg.norm(d0)))

        def h(q):
            x = E.spacecraft_state(m2, t, m2.p_nom + E.scaled(jnp.eye(12), m2.scale) @ q)
            v = O.observables()[o].h(None, x[:6], x[6:])
            if name == "isl_angles":      # the longitude is on-sky: cos(latitude) is held at its nominal value
                d = x[6:9] - x[:3]
                v = jnp.stack([jnp.arctan2(d[1], d[0]) * cl0, v[1]])
            return v

        eps = 1e-4
        fd = np.stack([(np.asarray(h(eps * e)) - np.asarray(h(-eps * e))) / (2 * eps) for e in np.eye(12)], axis=1)
        assert np.allclose(g[:dim], fd, rtol=1e-4, atol=1e-9 * max(1.0, np.abs(fd).max())), name
        assert np.abs(g[dim:]).max(initial=0) == 0


def test_inter_body_range_alone_leaves_common_mode_unobserved():
    """Only the link (no ground tracking): the range along the line of sight between the bodies is well measured, the common motion is not."""
    scn = replace(formation(range_sigma_km=1e-3), tracking=())
    m2, p = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
    t = jnp.asarray([3.0 * 86400])
    prior = np.diag(np.asarray(m2.scale) ** 2)
    x = np.asarray(E.nominal_states(m2, t)[0])
    d = x[6:9] - x[:3]
    d = d / np.linalg.norm(d)
    T = np.zeros((3, 12)); T[:, :3] = -np.eye(3); T[:, 6:9] = np.eye(3)
    Pstate = np.asarray(E.evolution_covariance(m2, p, t)[0][0])
    rel = T @ Pstate @ T.T
    assert np.sqrt(d @ rel @ d) < 0.05 * np.sqrt(d @ (T @ prior @ T.T) @ d) + 1e-3
    com = np.concatenate([np.eye(3), np.zeros((3, 3)), np.eye(3), np.zeros((3, 3))], axis=1) / 2          # the mean position of the two bodies
    assert np.sqrt(np.trace(com @ Pstate @ com.T)) > 0.5 * np.sqrt(np.trace(com @ prior @ com.T))


# ------------------------------------------------------------------------------------- scenario level



def formation(link=True, track_second=False, **lk):
    base = Scenario(spacecraft=(sc.SpacecraftSettings(dynamics="geo", **earth_orbit(),
                                                        prior_sigma=(10.0, 1e-3)),),
                       stations=(a_station(lat_deg=40.0, lon_deg=0.0),),
                       tracking=(a_tracking(passes_per_orbit=2, pass_hours=0.2, slide_hours=6.0),),
                       duration_days=6.0)
    second = companion(base, "second", dr=(30.0, 0.0, 0.0), dv=(0.0, 1e-3, 0.0))
    trk = base.tracking + ((a_tracking(body="second", passes_per_orbit=2, pass_hours=0.2, slide_hours=6.0),)
                           if track_second else ())
    links = (a_link("spacecraft", "second", period_hours=6.0, duration_hours=1.0, **lk),) if link else ()
    return replace(base, spacecraft=(*base.spacecraft, second), tracking=trk, links=links)


def test_untracked_companion_does_not_change_body_zero():
    scn = formation(link=False)
    single = replace(scn, spacecraft=scn.spacecraft[:1], links=())
    ev, ev1 = sc.evolution(scn, grid_hours=12.0, covariance=True), sc.evolution(single, grid_hours=12.0)
    assert ev.n_bodies == 2 and ev.P.shape[1:] == (12, 12)
    assert np.allclose(ev.sigma_rtn, ev1.sigma_rtn, rtol=1e-5)
    # body 1 is still at its prior, propagated to the last epoch
    m = eng.model_from_scenario(scn)
    t = float(ev.t[-1])
    Phi = np.asarray(jax.jacfwd(E.spacecraft_state, argnums=2)(m, t, m.p_nom))[6:, 6:]
    S = np.diag(np.asarray(m.scale)[6:])
    assert np.allclose(ev.P[-1][6:, 6:], Phi @ S @ S.T @ Phi.T, rtol=1e-6, atol=1e-12)


def test_inter_body_link_improves_relative_knowledge_and_correlates_bodies():
    free = sc.evolution(formation(link=False, track_second=True), grid_hours=12.0, covariance=True)
    linked = sc.evolution(formation(range_sigma_km=1e-3, rate_sigma_kms=1e-7), grid_hours=12.0, covariance=True)
    rel_free = np.linalg.norm(free.relative("spacecraft", "second").sigmas()[-1, :3])
    rel_link = np.linalg.norm(linked.relative("spacecraft", "second").sigmas()[-1, :3])
    assert rel_link < 0.2 * rel_free
    # the link correlates the two bodies
    P = linked.P[-1]
    assert np.abs(P[:3, 6:9]).max() > 1e-3 * np.abs(P[:3, :3]).max()
    # the relative state is not an orbit
    try:
        linked.relative("spacecraft", "second").elements()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_state_covariance_for_body_and_relative_and_describe():
    scn = formation(range_sigma_km=1e-3)
    t = 3.0 * 86400
    own = sc.state_covariance(scn, t, body="second")
    rel = sc.state_covariance(scn, t, body="second", relative_to="spacecraft")
    ev = sc.evolution(scn, grid_hours=12.0, covariance=True)
    i = int(np.argmin(np.abs(ev.t - t)))
    assert abs(ev.t[i] - t) < 1.0
    assert np.allclose(own.P, ev.body("second").P[i], rtol=1e-6, atol=1e-12)
    assert np.allclose(rel.P, ev.relative("spacecraft", "second").P[i], rtol=1e-6, atol=1e-12)
    text = sc.describe(scn)
    assert "Body 1" in text and "Link" in text


def test_pass_groups_cover_every_engine_pass_including_links():
    from gogo import analysis as an
    scn = formation(range_sigma_km=1e-3, rate_sigma_kms=1e-7, track_second=True)
    g = an.pass_groups(scn)
    assert len(g) == eng.passes_from_scenario(scn).a.shape[0]
    assert g.max() + 1 == len(an.pass_labels(scn))
