"""Frame invariance: the same scenario written in ecliptic or in equatorial axes gives the same knowledge (design/dbep-migration.md, the core in
ICRF). The engine works in ICRF and rotates what is given in ecliptic axes once, when the scenario is compiled; this checks that rotation for the
epoch state, the manoeuvres and proximity operations, without recorded numbers: an independent check of what the golden tests only record.

The manoeuvres are given components off the x axis: x is the axis of the obliquity rotation, so a manoeuvre along it (as in the golden
cases) is the same in both axes and would hide a missing rotation.

Tolerance 1e-9 of the largest covariance element: the two scenarios differ by rotations of their inputs (rounding at 1e-16), and the
covariance is computed from them by the same arithmetic. A model that forgets to rotate an ecliptic manoeuvre fails it (checked below).
"""
from dataclasses import replace

import numpy as np
import pytest

from gogo import Arc, Impulse, Kepler, Proximity, Trajectory, frames
from gogo.units import days

import golden.cases as cases

ECL, EQ = frames.Frame("earth", "ecliptic"), frames.Frame("earth", "equatorial")


def to_axes(v, src, dst):
    return tuple(float(c) for c in frames.convert_vector(np.asarray(v, float), src, dst))


def same(a, b, tol=1e-9):
    A, B = np.asarray(a.P), np.asarray(b.P)
    return float(np.max(np.abs(A - B))) / float(np.max(np.abs(A))) < tol, float(np.max(np.abs(A - B))) / float(np.max(np.abs(A)))


DV = (2e-3, 1e-3, -5e-4)


def kepler_equatorial():
    """kepler_manoeuvre with a manoeuvre off the x axis, in equatorial axes."""
    s = cases.kepler_manoeuvre()
    t = s.trajectories["spacecraft"]
    arc1, tcm, arc2 = t.elements
    return replace(s, trajectories={"spacecraft": Trajectory(arc1, replace(tcm, dv_kms=DV), arc2, prior=t.prior)})


def kepler_in_ecliptic():
    """The same with its epoch state and its manoeuvre written in ecliptic axes."""
    s = kepler_equatorial()
    t = s.trajectories["spacecraft"]
    arc1, tcm, arc2 = t.elements
    x = frames.convert_state(np.asarray(cases.DEEP), EQ, ECL)
    dyn = replace(arc1.dynamics, cartesian=tuple(float(c) for c in x), axes="ecliptic")
    tcm_e = replace(tcm, dv_kms=to_axes(tcm.dv_kms, "equatorial", "ecliptic"), axes="ecliptic")
    return replace(s, trajectories={"spacecraft": Trajectory(Arc("arc1", dyn), tcm_e, arc2, prior=t.prior)})


def test_heliocentric_state_and_manoeuvre_in_either_axes():
    ok, err = same(kepler_equatorial().covariance(days(10)), kepler_in_ecliptic().covariance(days(10)))
    assert ok, err


def test_earth_orbiter_manoeuvre_in_either_axes():
    s = cases.geo_manoeuvre()
    t = s.trajectories["spacecraft"]
    arc1, tcm, arc2 = t.elements
    tcm = replace(tcm, dv_kms=(1e-4, 5e-5, -3e-5))
    s = replace(s, trajectories={"spacecraft": Trajectory(arc1, tcm, arc2, prior=t.prior, noise=t.noise)})
    e = replace(s, trajectories={"spacecraft": Trajectory(arc1, replace(tcm, dv_kms=to_axes(tcm.dv_kms, "equatorial", "ecliptic"), axes="ecliptic"),
                                                          arc2, prior=t.prior, noise=t.noise)})
    ok, err = same(s.covariance(days(3)), e.covariance(days(3)))
    assert ok, err


def test_proximity_in_either_axes():
    """proximity_manoeuvres with the relative state and the manoeuvres written in equatorial axes (the small body stays in ecliptic elements)."""
    s = cases.proximity_manoeuvres()
    t = s.trajectories["spacecraft"]
    arc1, tcm1, arc2, tcm2, arc3 = t.elements
    p = arc1.dynamics
    x = np.asarray(p.cartesian, float)
    p_eq = replace(p, cartesian=to_axes(x[:3], "ecliptic", "equatorial") + to_axes(x[3:], "ecliptic", "equatorial"), axes="equatorial")
    imp = lambda m: replace(m, dv_kms=to_axes(m.dv_kms, "ecliptic", "equatorial"), axes="equatorial")
    e = replace(s, trajectories={"spacecraft": Trajectory(Arc("arc1", p_eq), imp(tcm1), arc2, imp(tcm2), arc3, prior=t.prior)})
    ok, err = same(s.covariance(days(8)), e.covariance(days(8)))
    assert ok, err


def test_the_check_fails_when_an_ecliptic_manoeuvre_is_not_rotated(monkeypatch):
    """The test can fail: with the ecliptic -> ICRF rotation of manoeuvres removed, the two scenarios differ."""
    import gogo.core.compile as C
    monkeypatch.setattr(C, "_frame_rotation", lambda scn: (np.eye(3), np.eye(3)))
    ok, err = same(kepler_equatorial().covariance(days(10)), kepler_in_ecliptic().covariance(days(10)))
    assert not ok and err > 1e-6, err
