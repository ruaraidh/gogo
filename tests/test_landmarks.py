"""Landmarks on the Moon (step G5b): the direction from a lunar orbiter to a point fixed in BODY:MOON, observed onboard; the landmark's position
and the Moon's orientation (orient:MOON:W0, ra0, dec0) may be estimated.

Independent checks: the landmark's position from didi's IAU rotation MATRIX of the Moon (`didi.orientation.iau_model("moon")`, with its constants
replaced for the perturbed cases), not the environment's quaternion that the engine uses; the observation and its sensitivities to the
landmark offset and to the orientation offsets against central differences of that independent computation; the elevation filter of the events
against the elevation computed from it; the knowledge of what is seen improves, of what is not seen stays at its prior."""
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gogo import Event, Landmark, MoonOrientation
from gogo.core import information as I
from gogo.core import observables as O
from gogo.core.compile import compile_model
from gogo.epoch import seconds_past_j2000
from gogo.scenario import build_events, landmark_elevation_deg
from gogo.units import minutes
from test_lunar import START, lunar

LMS = (Landmark("a", 10.0, 20.0, sigma_km=0.1), Landmark("b", -30.0, 60.0, sigma_km=0.1), Landmark("c", 45.0, -40.0, sigma_km=0.1))
ORIENT = MoonOrientation(0.01, 0.01, 0.01)


def with_landmarks(mask=10.0, every=minutes(1)):
    base = lunar()
    evs = tuple(Event(name=f"cam_{l.name}", observable="landmark", stations=(), landmark=l.name, sigma=1e-4, first=every, every=every,
                      visibility_mask_deg=mask) for l in LMS)
    return replace(base, sources=base.sources + evs, landmarks=LMS, moon_orientation=ORIENT)


@pytest.fixture(scope="module")
def low():
    return with_landmarks().lowered()


def independent_landmark(lm, t, dW0=0.0, dra0=0.0, ddec0=0.0, dl=np.zeros(3)):
    """Position [km] relative to the Moon's centre, ICRF: didi's IAU Moon as a rotation matrix (ICRF -> body-fixed, transposed), its constant
    terms moved by the offsets."""
    from didi.orientation.iau import _rotation, iau_model
    m = iau_model("moon")
    ra0, dec0, w0, rate = m.constants()
    R = np.asarray(_rotation(*m.angles_with(seconds_past_j2000(START) + t, ra0 + dra0, dec0 + ddec0, w0 + dW0, rate)))
    la, lo = np.radians(lm.lat_deg), np.radians(lm.lon_deg)
    x = lm.radius_km * np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]) + dl
    return R.T @ x


def angles(d):
    rho = np.linalg.norm(d)
    lon, lat = np.arctan2(d[1], d[0]), np.arcsin(d[2] / rho)
    return lon, lat


def test_the_observation_is_the_direction_to_the_independent_landmark(low):
    m, src = compile_model(low)
    ev = [e for e in build_events(low) if e.observable == "landmark"]
    assert ev
    e = ev[len(ev) // 2]
    k, t = e.stations[0], e.t
    x = np.asarray(m.trajectory.state(t, m.trajectory.p_nom))
    ctx = m.geometry.link_context(t, k, k)
    got = np.asarray(O.observables()[O.index("landmark")].h(ctx, jnp.asarray(x)))
    lon, lat = angles(independent_landmark(LMS[k], t) - x[:3])
    assert abs(got[1] - lat) < 1e-10 and abs(got[0] - lon * np.cos(lat)) < 1e-10


def test_the_sensitivities_to_the_landmark_and_the_orientation_equal_finite_differences(low):
    m, src = compile_model(low)
    reg = m.registry
    ev = [e for e in build_events(low) if e.observable == "landmark"]
    e = ev[len(ev) // 2]
    k, t = e.stations[0], e.t
    arcs = m.trajectory.arcs()
    G = np.asarray(I.sensitivity(m, arcs, t, k, k, O.index("landmark")))                         # dh/dq: dh/dp times the prior sigmas
    S = np.asarray(m.trajectory.scale)
    x = np.asarray(m.trajectory.state(t, m.trajectory.p_nom))
    cosl = np.cos(angles(independent_landmark(LMS[k], t) - x[:3])[1])                               # the cos factor is held fixed, as in h

    def h(**kw):
        lon, lat = angles(independent_landmark(LMS[k], t, **kw) - x[:3])
        return np.array([lon * cosl, lat])

    j_or = reg.slice_of("moon.orientation").start
    eps = 1e-7                                                                                     # rad
    for i, key in enumerate(("dW0", "dra0", "ddec0")):
        fd = (h(**{key: eps}) - h(**{key: -eps})) / (2 * eps)
        assert np.abs(G[:2, j_or + i] / S[j_or + i] - fd).max() < 1e-6 * np.abs(fd).max(), key
    j_lm = reg.slice_of("landmarks").start + 3 * k
    for i in range(3):
        dl = np.zeros(3)
        dl[i] = 1e-4                                                                               # km
        fd = (h(dl=dl) - h(dl=-dl)) / 2e-4
        assert np.abs(G[:2, j_lm + i] / S[j_lm + i] - fd).max() < 1e-6 * np.abs(fd).max(), i
    other = [j for j in range(reg.slice_of("landmarks").start, reg.slice_of("landmarks").stop) if not j_lm <= j < j_lm + 3]
    assert np.all(G[:, other] == 0.0)                                                              # the other landmarks are not seen


def test_events_are_kept_above_the_mask_only(low):
    ev = [e for e in build_events(low) if e.observable == "landmark"]
    t_all = np.arange(1, int(low.t_end / 60.0) + 1) * 60.0
    for k in range(len(LMS)):
        kept = np.array([e.t for e in ev if e.stations[0] == k])
        el = landmark_elevation_deg(low, k, t_all)
        assert set(np.round(kept, 6)) == set(np.round(t_all[el >= 10.0], 6))
        if len(kept):                                                                              # the elevation itself, independently
            t = kept[0]
            x = np.asarray(compile_model(low)[0].trajectory.state(t, compile_model(low)[0].trajectory.p_nom))[:3]
            p = independent_landmark(LMS[k], t)
            want = np.degrees(np.arcsin((x - p) @ (p / np.linalg.norm(p)) / np.linalg.norm(x - p)))
            assert abs(landmark_elevation_deg(low, k, [t])[0] - want) < 1e-6


def test_what_is_seen_is_learned_and_what_is_not_stays_at_its_prior(low):
    m, src = compile_model(low)
    P = np.asarray(I.physical_covariance(m, src, low.t_end))
    reg = m.registry
    so = reg.slice_of("moon.orientation")
    assert np.all(np.sqrt(np.diag(P[so, so])) < np.radians(0.01))                                 # the orientation is learned
    sl = reg.slice_of("landmarks")
    sig = np.sqrt(np.diag(P[sl, sl])).reshape(-1, 3)
    seen = {e.stations[0] for e in build_events(low) if e.observable == "landmark"}
    for k in range(len(LMS)):
        if k in seen:
            assert np.all(sig[k] < 0.1)
        else:
            assert np.allclose(sig[k], 0.1, rtol=1e-6)
    assert seen                                                                                    # the scenario sees at least one


def test_the_settings_say_what_to_change():
    base = lunar()
    with pytest.raises(ValueError, match="needs `landmark`"):
        replace(base, sources=base.sources + (Event(name="cam", observable="landmark", stations=(), sigma=1e-4, first=minutes(1), every=minutes(1)),),
                landmarks=LMS).lowered()
    with pytest.raises(ValueError, match="stations=\\(\\)"):
        replace(base, sources=base.sources + (Event(name="cam", observable="landmark", stations=("madrid",), landmark="a", sigma=1e-4,
                                                    first=minutes(1), every=minutes(1)),), landmarks=LMS).lowered()
    from golden import cases
    with pytest.raises(ValueError, match="lunar orbiters"):
        replace(cases.INTERFACE["geo"](), landmarks=LMS).lowered()
