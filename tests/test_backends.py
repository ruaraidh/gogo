"""gogo's analytic segments as DBE-P back-ends (design/dbep-migration.md, step G0): the dbep conformance suite on every segment type at a 2030
epoch, agreement with the chain's own `transition`, the flyby arc converted to the Sun (the ecliptic-to-ICRF rotation of decision 3), refusals.

Tolerances: dbep's defaults (Jacobians 1e-6 in its scale-free measure, dense 1e-9, chaining 1e-5); the maps are closed-form, so the measured
errors are far smaller. Needs dbep >= 0.6.2."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from gogo.backends import SegmentBackend, analytic_backend, environment
from gogo.core.dynamics import ecliptic_from_equatorial, kepler_iterations
from gogo.core.trajectory import Cruise, Kepler, KeplerJ2, Planetocentric, transition
from gogo.frames import OBLIQUITY_J2000_DEG

T0 = 9.47e8                                   # TDB s past J2000: January 2030, where gogo's scenarios start
MU_SUN, MU_EARTH, MU_VENUS = 1.32712440018e11, 398600.4418, 324858.592
DV = {"dv": np.array([1e-3, -2e-3, 5e-4])}

CASES = {
    "cruise": (lambda: SegmentBackend(Cruise(), "SUN"), np.array([1.4e8, 3.0e7, 1.0e6, -6.0, 28.0, 0.5]), 5 * 86400.0),
    "kepler_geo": (lambda: SegmentBackend(Kepler(MU_EARTH, kepler_iterations(86400.0)), "EARTH", differentiate=("gm:EARTH",)),
                   np.array([42164.0, 0.0, 0.0, 0.0, 3.0746, 0.0]), 86400.0),
    "kepler_j2": (lambda: SegmentBackend(KeplerJ2(MU_EARTH, kepler_iterations(86400.0), 1.08262668e-3, 6378.137), "EARTH",
                                         differentiate=("gm:EARTH",)),
                  np.array([7000.0, 0.0, 0.0, 0.0, 5.3, 5.3]), 21600.0),
    "kepler_sun": (lambda: SegmentBackend(Kepler(MU_SUN, kepler_iterations(30 * 86400.0)), "SUN", differentiate=("gm:SUN",)),
                   np.array([1.4e8, 3.0e7, 1.0e6, -6.0, 28.0, 0.5]), 30 * 86400.0),
    "planetocentric": (lambda: SegmentBackend(Planetocentric(MU_VENUS, 25, "VENUS"), "VENUS"),
                       np.array([-60000.0, 15000.0, 2000.0, 5.0, -0.3, 0.1]), 6 * 3600.0),
}


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    make, z, dt = CASES[request.param]
    return make(), z, dt


def test_conformance(case):
    b, z, dt = case
    d = b.describe()
    centre = d.state[0].centre
    want = dbep.StateRequest((dbep.SliceRequest("r", centre=centre, axes="ICRF", unit="km"), dbep.SliceRequest("v", centre=centre, axes="ICRF", unit="km/s")))
    dbep.check(dbep.Requires("orbital/1", level=2, roles=("position", "velocity"), state=want, dense=True, controls=("dv",),
                             control_frames=(("dv", "ICRF"),)), d)                  # gogo's impulses are inertial (ICRF after the input rotation)
    dbep.check_meta(b, z, DV, T0, dt, {})
    errs = dbep.check_step_jacobians(b, z, DV, T0, dt, {})
    assert errs["t"] == 0.0                                            # autonomous: the time block is an exact zero
    dbep.check_dense(b, z, DV, T0, dt, {})
    dbep.check_chaining(b, z, DV, T0, dt / 3, 2 * dt / 3, {})


def test_step_equals_the_chain_transition(case):
    """The back-end's map is the chain's arc: impulse, then the segment; J["z"] is the chain's Phi, J["u"]["dv"] its velocity columns."""
    b, z, dt = case
    res = b.step(z, DV, T0, dt, {})
    x0 = jnp.asarray(z).at[3:].add(DV["dv"])
    x1, Phi = transition(b.segment, x0, dt)
    assert np.max(np.abs(np.asarray(res.z) - np.asarray(x1))) <= 1e-12 * np.max(np.abs(np.asarray(x1)))
    assert np.allclose(np.asarray(res.J["z"]), np.asarray(Phi), rtol=1e-12, atol=1e-14)
    assert np.allclose(np.asarray(res.J["u"]["dv"]), np.asarray(Phi)[:, 3:], rtol=1e-12, atol=1e-14)


def test_dense_is_the_arc_at_each_epoch(case):
    b, z, dt = case
    res = b.step(z, DV, T0, dt, {})
    taus = np.array([0.0, 0.25, 0.6, 1.0]) * dt
    dn = res.dense(T0 + taus, partials=True)
    x0 = jnp.asarray(z).at[3:].add(DV["dv"])
    for i, tau in enumerate(taus):
        assert np.allclose(np.asarray(dn.z[i]), np.asarray(b.segment.propagate(x0, tau)), rtol=1e-12, atol=1e-9)
    assert np.allclose(np.asarray(dn.J["z"][0]), np.eye(6), atol=1e-12)          # at the start of the step
    assert res.dense(T0 + taus).J is None


def test_flyby_arc_converted_to_the_sun():
    """Planetocentric arc requested heliocentric: Converted with the scenario environment (didi's DE440). The state equals gogo's own
    heliocentric state (planet-centred state plus the planet's heliocentric ICRF offset from the environment); the time terms of the moving
    planet pass the finite-difference check."""
    env = environment()
    want = dbep.StateRequest((dbep.SliceRequest("r", centre="SUN", axes="ICRF"), dbep.SliceRequest("v", centre="SUN", axes="ICRF")))
    b = analytic_backend(Planetocentric(MU_VENUS, 25, "VENUS"), "VENUS", state=want, ephemeris=env)
    dbep.check(dbep.Requires("orbital/1", level=2, state=want, dense=True), b.describe())
    assert "de440" in b.describe().ephemeris
    zp = CASES["planetocentric"][1]                                    # planet-centred, ICRF
    dt = 6 * 3600.0
    off = lambda t: np.asarray(env.pose(dbep.Frame("VENUS"), dbep.Frame("SUN"), t).offset)       # heliocentric ICRF
    z_sun = zp + off(T0)
    res = b.step(z_sun, {}, T0, dt, {})
    xp1 = np.asarray(Planetocentric(MU_VENUS, 25, "VENUS").propagate(jnp.asarray(zp), dt))     # planet-centred ICRF at the end
    expect = xp1 + off(T0 + dt)
    assert np.max(np.abs(np.asarray(res.z) - expect)) < 1e-6           # km, at 1e8 km
    # Finite-difference steps for this case. The converted step recovers a 6e4 km planet-centred state from two 1.1e8 km heliocentric ones, so
    # rounding of about 1e-8 km is amplified by the hyperbola. Measured with gogo's former planet model (error against step): z 1.7e-5 / 1.7e-7 /
    # 6.4e-6 for 0.1 / 0.01 / 1e-4 (dbep's default, 1e-6 of the heliocentric slice, is 110 km and leaves the linear range); dt 4.1e-5 / 2.1e-7 /
    # 2.2e-10 and t 7.5e-8 / 2.7e-8 / 2.7e-6 for 1e-3 / 0.1 / 1 s. The steps below sit at the bottom of those curves.
    errs = dbep.check_step_jacobians(b, z_sun, DV, T0, dt, {}, h={"default": 1e-6, "z": 1e-2}, h_time=0.1)
    assert max(errs.values()) < 1e-6
    assert np.max(np.abs(np.asarray(res.J["t"]))) > 1e-3               # the moving centre makes the time block non-zero (native: zero)
    dbep.check_dense(b, z_sun, DV, T0, dt, {})


def test_refusals():
    seg = Kepler(MU_EARTH, 20)
    with pytest.raises(dbep.DBEPUnsupported):                          # another centre without an ephemeris
        analytic_backend(seg, "EARTH", state=dbep.StateRequest((dbep.SliceRequest("r", centre="SUN"),)))
    with pytest.raises(dbep.DBEPUnsupported):                          # a centre the ephemeris does not have
        analytic_backend(seg, "EARTH", state=dbep.StateRequest((dbep.SliceRequest("r", centre="MARS"), dbep.SliceRequest("v", centre="MARS"))),
                         ephemeris=environment())                 # didi's kernel has BARY:MARS, not MARS
    for sl in ((dbep.SliceRequest("r", axes="ECLIPJ2000"),), (dbep.SliceRequest("v", unit="m/s"),), (dbep.SliceRequest("m"),)):
        with pytest.raises(dbep.DBEPUnsupported):
            SegmentBackend(seg, "EARTH", state=dbep.StateRequest(sl))
    with pytest.raises(ValueError, match="cannot differentiate"):
        SegmentBackend(Cruise(), "SUN", differentiate=("gm:SUN",))


def test_results_leave_jit():
    b = CASES["kepler_geo"][0]()
    z = CASES["kepler_geo"][1]
    out = jax.jit(lambda zz: b.step(zz, DV, T0, 3600.0, {}))(z)
    assert np.allclose(np.asarray(out.z), np.asarray(b.step(z, DV, T0, 3600.0, {}).z), rtol=1e-14, atol=0)


def test_the_scenario_environment_is_didis_one_instance():
    """The core's environment factory gives didi's DidiEnvironment (DE440, the Earth's rotation angle and IAU 1976 precession), one instance,
    passing dbep's environment checks on the frames gogo reads (composition, inverse, velocities against finite differences); gogo's ecliptic
    obliquity is dbep's ECLIPJ2000 (84381.448")."""
    from gogo.core import backend
    env = backend.environment()
    assert env is backend.environment() is environment() and env.id == "de440+pck00011+era-p76"
    frames = [dbep.Frame("SSB"), dbep.Frame("VENUS", "ECLIPJ2000"), dbep.Frame("EARTH"), dbep.Frame("SUN", "ECLIPJ2000"),
              dbep.Frame("EARTH", "BODY:EARTH"), dbep.Frame("BARY:MARS")]
    dbep.check_environment(env, frames, T0)
    assert abs(dbep.OBLIQUITY_J2000 - np.radians(OBLIQUITY_J2000_DEG)) < 1e-16


def _lieske(T):
    a = np.pi / 648000.0
    return ((2306.2181 + (0.30188 + 0.017998 * T) * T) * T * a, (2306.2181 + (1.09468 + 0.018203 * T) * T) * T * a,
            (2004.3109 - (0.42665 + 0.041833 * T) * T) * T * a)


def _r3(x):
    return np.array([[np.cos(x), np.sin(x), 0.0], [-np.sin(x), np.cos(x), 0.0], [0.0, 0.0, 1.0]])


def _r2(x):
    return np.array([[np.cos(x), 0.0, -np.sin(x)], [0.0, 1.0, 0.0], [np.sin(x), 0.0, np.cos(x)]])


def test_geometry_takes_its_models_from_the_environment():
    """The core's geometry (stations, Earth, flyby planet) comes from the scenario environment (BODY:EARTH, EARTH, VENUS). The stations are checked
    against an independent closed form: geographic longitude and latitude rotated by GMST (gogo's IAU 1982 formula from the UTC epoch) and the
    IAU 1976 precession, x_icrf = P^T R3(-GMST) x_fixed, which is didi's model up to the two GMST expressions (0.3 arcsec, 10 m at the surface).
    The Earth and the planet equal the environment's offsets."""
    from gogo import epoch as E
    from gogo.core import backend
    from gogo.core.geometry import Geometry
    start = "2030-01-01T00:00:00"
    t_epoch = E.seconds_past_j2000(start)
    env = backend.environment()
    lat, lon, rad = np.array([0.7, -0.5]), np.array([0.3, 2.0]), np.array([6378.137, 6371.0])
    g = Geometry(lat, lon, rad, env=env, t_epoch=t_epoch, kind="kepler", planet="VENUS")
    for t in (0.0, 3600.0, 5.3e5):
        lc = g.link_context(jnp.asarray(t), 0, 1)
        e = np.asarray(env.pose(dbep.Frame("EARTH"), dbep.Frame("SUN"), t_epoch + t).offset)
        gmst = np.radians(E.gmst_deg(E.add_days(start, t / 86400.0)))
        zeta, z, theta = _lieske((t_epoch + t) / (36525.0 * 86400.0))
        M = (_r3(gmst) @ _r3(-z) @ _r2(theta) @ _r3(-zeta)).T                       # Earth-fixed -> ICRF
        for st, r in ((0, lc.rs1), (1, lc.rs2)):
            xf = rad[st] * np.array([np.cos(lat[st]) * np.cos(lon[st]), np.cos(lat[st]) * np.sin(lon[st]), np.sin(lat[st])])
            assert np.max(np.abs(np.asarray(r) - (e[:3] + M @ xf))) < 0.02
        assert np.linalg.norm(np.asarray(lc.vs1) - e[3:]) == pytest.approx(7.2921e-5 * rad[0] * np.cos(lat[0]), rel=1e-3)
        p = np.asarray(env.pose(dbep.Frame("VENUS"), dbep.Frame("SUN"), t_epoch + t).offset)
        assert np.max(np.abs(np.asarray(lc.rt) - p[:3])) < 1e-6 and np.max(np.abs(np.asarray(lc.vt) - p[3:])) < 1e-12
