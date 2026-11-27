"""Earth orbiter: geocentric Kepler model, orbit-phase pass schedule."""
import numpy as np
import jax
import jax.numpy as jnp
from dataclasses import replace

from gogo import reference as ref, scenario as sc
from core_api import eng
from states import Scenario, earth_orbit, a_station, a_tracking


def scenario(**trk):
    t = dict(passes_per_orbit=2, pass_hours=5 / 60, slide_hours=6.0, elevation_mask_deg=10.0)
    t.update(trk)
    return Scenario(spacecraft=(sc.SpacecraftSettings(dynamics="geo", **earth_orbit(),
                                                       prior_sigma=(10.0, 1e-3)),),
                       stations=(a_station(lat_deg=40.0, lon_deg=0.0),),
                       tracking=(a_tracking(**t),), duration_days=14.0)


def test_elements_round_trip_and_orbit_size():
    rp, ra = 6.0 * ref.R_EARTH, 17.0 * ref.R_EARTH
    r, v = ref.state_from_elements(0.5 * (rp + ra), (ra - rp) / (ra + rp), np.radians(15), 0.3, 0.7, 1.1)
    a, e, n, M = ref.kepler_elements(r, v)
    assert abs(a - 0.5 * (rp + ra)) < 1e-6 and abs(e - (ra - rp) / (ra + rp)) < 1e-12
    assert abs(M - 1.1) < 1e-10 and abs(n - np.sqrt(ref.MU_EARTH / a ** 3)) < 1e-15
    h = np.cross(r, v)
    assert abs(np.degrees(np.arccos(h[2] / np.linalg.norm(h))) - 15.0) < 1e-9


def test_model_perigee_apogee_and_period():
    scn = scenario()
    m = sc.build_model(scn)
    a, e, n, _ = ref.kepler_elements(m.p_nom[:3], m.p_nom[3:], m.mu)
    P = 2 * np.pi / n
    t = np.linspace(0, P, 4001)
    r = np.linalg.norm(m.spacecraft(t, m.p_nom)[0], axis=1) / ref.R_EARTH
    assert abs(r.min() - 6.0) < 1e-3 and abs(r.max() - 17.0) < 1e-3
    assert abs(P / 3600 - 54.92) < 0.01


def test_engine_matches_reference_state_and_stm():
    scn = scenario()
    m = sc.build_model(scn)
    fm = eng.model_from_scenario(scn)
    t = np.array([5 * 3600.0, 3.3 * 86400, 9.7 * 86400, 13.9 * 86400])
    X = jax.vmap(lambda tt: eng.engine.spacecraft_state(fm, tt, fm.p_nom))(jnp.asarray(t))
    P = jax.vmap(lambda tt: jax.jacfwd(eng.engine.spacecraft_state, argnums=2)(fm, tt, fm.p_nom))(jnp.asarray(t))
    r, v = m.spacecraft(t, m.p_nom)
    J = m.state_jacobian(t)
    assert np.abs(np.asarray(X[:, :3]) - r).max() < 1e-4
    assert np.abs(np.asarray(P) - J).max() / np.abs(J).max() < 1e-8


def test_slots_are_evenly_spaced_in_mean_anomaly():
    scn = scenario(slide_hours=0.0, elevation_mask_deg=None, orbit_phase_deg=30.0)
    m = sc.build_model(scn)
    slots = sc.orbit_slots(scn, scn.tracking[0], m)
    _, _, n, _ = ref.kepler_elements(m.p_nom[:3], m.p_nom[3:], m.mu)
    P = 2 * np.pi / n
    assert len(slots) in (12, 13)                    # 2 per orbit over 14 d (6.1 orbits)
    assert np.allclose(slots[2:] - slots[:-2], P, atol=1e-6)
    for c in slots[:4]:                              # mean anomaly at a slot: 30 deg or 210 deg
        r, v = m.spacecraft(np.array([c]), m.p_nom)
        M = np.degrees(ref.kepler_elements(r[0], v[0], m.mu)[3])
        assert min(abs(M - 30.0), abs(M - 210.0)) < 1e-6


def test_pass_windows_are_visible_and_length_is_respected():
    scn = scenario()
    m = sc.build_model(scn)
    wins = sc.numbered_windows(scn, scn.tracking[0])
    assert 0 < len(wins) < 13
    for k, a, b in wins:
        assert abs((b - a) - 300.0) < 1e-6 or a == 0.0 or abs(b - scn.t_end) < 1e-6
        el = sc.elevation_deg(scn, 0, np.array([a, 0.5 * (a + b), b]), m)
        assert el.min() >= 10.0 - 1e-6
    # no slide: the nominal slots are used, the mask drops the ones that are not visible
    nos = scenario(slide_hours=0.0)
    assert len(sc.numbered_windows(nos, nos.tracking[0])) < len(wins)


def test_missing_passes_use_slot_numbers():
    scn = scenario()
    full = sc.numbered_windows(scn, scn.tracking[0])
    trk = replace(scn.tracking[0], missing_passes=(full[2][0],))
    gone = sc.numbered_windows(scn, trk)
    assert [w[0] for w in gone] == [w[0] for i, w in enumerate(full) if i != 2]


def test_engine_matches_reference_knowledge():
    scn = scenario()
    fm, fp = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
    rm, rp = sc.build_model(scn), sc.build_passes(scn)
    for day, tol in ((3.0, 3e-2), (8.0, 1e-3), (14.0, 1e-3)):    # the reference samples a 5 min pass at 60 s: coarse
        t = day * 86400.0
        los, sky = eng.knowledge_at(fm, fp, t)
        rlos, rsky = sc.knowledge_at(rm, rp, t)
        assert abs(float(los) - rlos) < tol * rlos and abs(float(sky) - rsky) < tol * rsky
    # right after the weakly constrained first passes: against the 50-digit solution with fine sampling
    t = 3.0 * 86400.0
    P = ref.covariance_mp(rm, sc.clip_passes(rp, t), dt=5.0)
    mlos, msky = ref.knowledge_from_covariance(rm, np.array(P, dtype=float), t)
    los, sky = eng.knowledge_at(fm, fp, t)
    assert abs(float(los) - mlos) < 2e-3 * mlos and abs(float(sky) - msky) < 2e-3 * msky


def test_knowledge_improves_and_losing_passes_costs():
    scn = scenario()
    full = sc.knowledge(scn, scn.t_end)[1]
    lost = sc.knowledge(scn.vary(0, missing_passes=(2, 4)), scn.t_end)[1]
    shorter = sc.knowledge(scn.vary(0, pass_hours=2 / 60), scn.t_end)[1]
    assert full < sc.knowledge(scn, 3 * 86400.0)[1]
    assert lost > full and shorter > full


def test_describe_mentions_orbit():
    txt = sc.describe(scenario())
    assert "Earth orbit" in txt and "2 passes per orbit" in txt and "period 54.92 h" in txt
