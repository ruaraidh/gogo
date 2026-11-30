"""Several spacecraft in proximity operations: every spacecraft on its own cached arc about the small body (didi's forces), GM and the body's state
shared, a Cr per spacecraft, manoeuvres per spacecraft. No spacecraft acts on another or on the body.

Independent checks: the columns of the second spacecraft's arc (its epoch state, GM, its Cr, its manoeuvre, the body's state) against central
differences of a scipy DOP853 integration of the same forces (`tests/didi_oracle.py`), and zero columns for everything of the other spacecraft;
the knowledge does not depend on the order in which the spacecraft are given; a spacecraft without data leaves the other's knowledge as it is
alone."""
import numpy as np
import pytest

from gogo import Arc, Impulse, Pass, Prior, Proximity, Scenario, SmallBody, Srp, Station, Trajectory
from gogo.core import information as I
from gogo.core.compile import compile_model, compile_trajectory
from gogo.settings import AU
from gogo.units import days, hours, seconds
from didi_oracle import relative_motion

DAY = 86400.0
BODY = SmallBody(name="asteroid", kepler=(0.9223 * AU, 0.1914, 3.34, 203.9, 126.7, 0.0), axes="ecliptic", prior_sigma=(100.0, 1e-5),
                 gm_km3s2=4.0e-9, gm_rel_sigma=0.5)
SRP_A, SRP_B = Srp(cr=1.0, cr_sigma=0.2, area_to_mass_m2kg=0.005), Srp(cr=1.3, cr_sigma=0.3, area_to_mass_m2kg=0.02)
DV = (2e-5, -1e-5, 3e-5)                                                    # the cubesat's manoeuvre [km/s, ecliptic]
T_DV = 1.5                                                                  # day


def trajectories():
    probe = Trajectory(Arc("a", Proximity(small_body=BODY, srp=SRP_A, cartesian=(10.0, 5.0, 0.0, 0.0, -2e-5, 1e-5), axes="ecliptic")),
                       prior=Prior(position_km=0.05, velocity_kms=1e-6))
    cubesat = Trajectory(Arc("b1", Proximity(small_body=BODY, srp=SRP_B, cartesian=(0.0, 2.0, 0.5, 0.0, 0.0, 4.5e-5), axes="ecliptic")),
                         Impulse("ins", at=days(T_DV), dv_kms=DV, error_kms=1e-6, axes="ecliptic"),
                         Arc("b2", Proximity(small_body=BODY, srp=SRP_B)), prior=Prior(position_km=0.02, velocity_kms=2e-6))
    return {"probe": probe, "cubesat": cubesat}


STATION = Station("station_a", lat_deg=40.0, lon_deg=0.0)
GROUND = Pass.preset("deep_space", name="ground", observable="doppler+range", station="station_a", length=hours(6), body="probe")
OPTICAL = Pass(name="optical", observable="angle", between=("probe", "asteroid"), angle_sigma_rad=1e-4, sample=seconds(600), start=hours(0),
               length=hours(6), every=hours(24))
ISL = Pass(name="isl", observable="range", between=("probe", "cubesat"), range_sigma_km=1e-3, sample=seconds(600), start=hours(3),
           length=hours(6), every=hours(24))


def scenario(order=("probe", "cubesat"), sources=(GROUND, OPTICAL, ISL)):
    tr = trajectories()
    return Scenario(trajectories={k: tr[k] for k in order}, stations=(STATION,), sources=sources, start="2030-01-01T00:00:00", duration=days(3))


@pytest.fixture(scope="module")
def two():
    return compile_trajectory(scenario().lowered())


def test_the_registry_has_a_state_and_a_cr_per_spacecraft_and_one_gm(two):
    reg = two.registry
    assert [p.name for p in reg][:4] == ["probe.state", "cubesat.state", "dynamics", "asteroid.state"]
    assert list(next(p for p in reg if p.name == "dynamics").labels) == ["GM", "probe.Cr", "cubesat.Cr"]
    np.testing.assert_allclose(two.trajectory.p_nom[reg.slice_of("dynamics")], [4.0e-9, 1.0, 1.3])
    ch = two.trajectory.chains
    assert [c.cache for c in ch] == [0, 1, None] and ch[0].base == ch[1].base == 2


def test_the_second_arc_equals_finite_differences_of_an_independent_integration(two):
    traj, reg = two.trajectory, two.registry
    p0 = np.asarray(traj.p_nom)
    s_b, s_a, s_m = reg.slice_of("cubesat.state"), reg.slice_of("asteroid.state"), reg.slice_of("cubesat.manoeuvre[0]")
    gm, cr_b = reg.slice_of("dynamics").start, reg.slice_of("dynamics").start + 2

    def oracle(p, ts):
        return relative_motion(p[s_b], p[s_a], float(p[gm]), float(p[cr_b]), SRP_B.area_to_mass_m2kg, [T_DV * DAY], [p[s_m]], ts)

    ts = np.array([0.9, 2.2, 2.95]) * DAY
    xs = np.array([np.asarray(traj.x_and_psi(t)[0]) for t in ts])
    Ps = np.array([np.asarray(traj.x_and_psi(t)[1]) for t in ts])
    assert np.abs(xs[:, 6:12] - xs[:, 12:18] - oracle(p0, ts)).max() < 1e-6          # the nominal arc
    rel = Ps[:, 6:12] - Ps[:, 12:18]
    for j, eps in ((s_b.start, 1e-3), (s_b.start + 4, 1e-9), (gm, 4e-12), (cr_b, 1e-2), (s_m.start + 2, 1e-9), (s_a.start + 1, 1.0)):
        dp = np.zeros_like(p0)
        dp[j] = eps
        fd = (oracle(p0 + dp, ts) - oracle(p0 - dp, ts)) / (2 * eps)
        assert np.abs(rel[:, :, j] - fd).max() < 2e-4 * max(1.0, np.abs(fd).max()), j
    # nothing of the other spacecraft moves this one: its state, its Cr
    for j in list(range(reg.slice_of("probe.state").start, reg.slice_of("probe.state").stop)) + [gm + 1]:
        assert np.all(rel[:, :, j] == 0.0), j
    # and this one moves nothing of the other
    for j in list(range(s_b.start, s_b.stop)) + [cr_b, s_m.start]:
        assert np.all(Ps[:, 0:6, j] == 0.0), j


def _relative_cov(scn, t, name):
    m, src = compile_model(scn.lowered())
    P = np.asarray(I.state_covariance(m, src, t))
    i = 6 * [s.name for s in scn.lowered().spacecraft].index(name)
    n = 6 * len(scn.lowered().spacecraft)                                         # the small body comes after the spacecraft
    J = np.zeros((6, P.shape[0]))
    J[:, i:i + 6], J[:, n:n + 6] = np.eye(6), -np.eye(6)
    return J @ P @ J.T


def test_the_knowledge_does_not_depend_on_the_order_of_the_spacecraft():
    t = 2.8 * DAY
    a, b = scenario(("probe", "cubesat")), scenario(("cubesat", "probe"))
    for name in ("probe", "cubesat"):
        Pa, Pb = _relative_cov(a, t, name), _relative_cov(b, t, name)
        np.testing.assert_allclose(Pa, Pb, rtol=1e-6, atol=1e-12 * np.abs(Pa).max())


def test_a_spacecraft_without_data_leaves_the_other_as_it_is_alone_and_data_between_them_help_both():
    t = 2.8 * DAY
    tr = trajectories()
    alone = Scenario(trajectories={"probe": tr["probe"]}, stations=(STATION,), sources=(GROUND, OPTICAL), start="2030-01-01T00:00:00", duration=days(3))
    silent = scenario(sources=(GROUND, OPTICAL))
    np.testing.assert_allclose(_relative_cov(silent, t, "probe"), _relative_cov(alone, t, "probe"), rtol=1e-8)
    linked = scenario()
    assert np.trace(_relative_cov(linked, t, "cubesat")[:3, :3]) < 1e-2 * np.trace(_relative_cov(silent, t, "cubesat")[:3, :3])


def test_every_proximity_spacecraft_is_checked():
    tr = trajectories()
    bad = Trajectory(Arc("c", Proximity(small_body=BODY, srp=None, cartesian=(1.0, 0.0, 0.0, 0.0, 6e-5, 0.0), axes="ecliptic")),
                     prior=Prior(position_km=0.05, velocity_kms=1e-6))
    with pytest.raises(ValueError, match="'third'"):
        Scenario(trajectories={**tr, "third": bad}, stations=(STATION,), sources=(GROUND,), start="2030-01-01T00:00:00", duration=days(3)).lowered()
