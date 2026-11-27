"""Phase 8b-1: the schedule code takes the nominal geometry from the core's own trajectory (`gogo.core.nominal`), for every kind of motion, and no longer
needs the rewritten geometry scenario of proximity operations.

The independent check is the reference model (`model.build_model`, a DOP853 integration or an element-form J2), which gave the geometry before.
"""
from dataclasses import replace

import numpy as np
import pytest

from gogo import schedule as sch
from gogo import scenario as sc
from gogo.core.nominal import nominal_model
from gogo.model import build_model

from golden import cases

T = np.array([0.0, 3600.0, 4.5 * 86400.0, 7.0 * 86400.0])


@pytest.mark.parametrize("name", ["cruise", "kepler", "geo", "geo_j2", "flyby"])
def test_the_nominal_motion_is_the_reference_motion(name):
    scn = cases.CASES[name]()
    nom, ref = nominal_model(scn), build_model(scn)
    r, v = nom.spacecraft(T)
    r0, v0 = ref.spacecraft(T, ref.p_nom)
    assert np.allclose(r, r0, rtol=0, atol=1e-5 * (1 + np.linalg.norm(r0, axis=1).max() / 1e6)), name       # km, DOP853 against closed form
    assert np.allclose(v, v0, rtol=0, atol=1e-9 + 1e-9 * np.abs(v0).max())
    for st in range(len(scn.stations)):
        assert np.allclose(nom.observer(st, T)[0], ref.observer(st, T)[0], rtol=1e-12, atol=1e-6)
    assert np.allclose(nom.right_ascension(T), ref.right_ascension(T) if hasattr(ref, "right_ascension") else np.arctan2(r0[:, 1], r0[:, 0]), atol=1e-12)


@pytest.mark.parametrize("name", ["kepler", "flyby"])
def test_the_transits_and_elevations_agree(name):
    scn = cases.CASES[name]()
    ref = build_model(scn)
    a, b = sch.transit_times(scn, 0), sch.transit_times(scn, 0, model=ref)
    assert a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-3)                                  # milliseconds
    t = np.linspace(0.0, 3 * 86400.0, 50)
    assert np.allclose(sch.sin_elevation(nominal_model(scn), 0, t), sch.sin_elevation(ref, 0, t), atol=1e-10)


def test_the_orbit_slots_agree_with_j2():
    scn = cases.geo_j2().lowered()
    trk = scn.tracking[0]
    assert np.allclose(sch.orbit_slots(scn, trk), sch.orbit_slots(scn, trk, model=build_model(scn)), rtol=0, atol=1e-3)


def test_a_second_body_has_its_own_nominal():
    scn = cases.formation().lowered()
    n0, n1 = nominal_model(scn, 0), nominal_model(scn, 1)
    d = n1.spacecraft(T)[0] - n0.spacecraft(T)[0]
    assert abs(np.linalg.norm(d[0]) - 30.0) < 1e-6 and np.linalg.norm(n1.p_nom - n0.p_nom) > 0
    assert np.allclose(n1.spacecraft(T)[0], build_model(sc.body_scenario(scn, 1)).spacecraft(T, build_model(sc.body_scenario(scn, 1)).p_nom)[0], rtol=0, atol=1e-5)


def test_windows_follow_the_motion_as_designed_not_the_manoeuvres():
    """The documented limit: pass windows are those of the trajectory without manoeuvres and random accelerations."""
    for name, bare in (("kepler_manoeuvre", cases.kepler), ("cruise_accel_noise", cases.cruise)):
        scn, ref = cases.CASES[name](), bare().lowered()
        assert np.allclose(sch.numbered_windows(scn, scn.tracking[0]), sch.numbered_windows(ref, ref.tracking[0]), rtol=0, atol=1e-9), name


def test_proximity_needs_no_geometry_scenario(monkeypatch):
    """The windows of a proximity scenario come from the probe's own nominal motion (small body plus relative arc), not from a rewritten scenario."""
    from gogo import proximity
    scn = cases.proximity().lowered()
    nom = nominal_model(scn)
    r0 = nom.spacecraft(np.zeros(1))[0][0]
    assert abs(np.linalg.norm(r0 - nominal_model(sc.body_scenario(scn, 1)).spacecraft(np.zeros(1))[0][0]) - 10.0) < 1e-6        # 10 km from the body

    def boom(*a, **k):
        raise AssertionError("geometry_scenario was called")
    monkeypatch.setattr(proximity, "geometry_scenario", boom)
    w = sch.numbered_windows(scn, scn.tracking[0])
    assert len(w) >= 6 and all(b > a for _, a, b in w)
    ev = sc.evolution(scn, grid_hours=24.0)                                                             # the whole core path
    assert np.all(np.isfinite(ev.sigma_rtn))


def test_the_flyby_windows_use_the_patched_trajectory():
    scn = cases.flyby().lowered()
    w = sch.numbered_windows(scn, scn.tracking[0])
    assert len(w) >= 8
    nom = nominal_model(scn)
    assert nom.heliocentric and nom.earth is not None
