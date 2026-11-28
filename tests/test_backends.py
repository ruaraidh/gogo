"""gogo's analytic segments as DBE-P back-ends (design/dbep-migration.md, step G0): the dbep conformance suite on every segment type at a 2030
epoch, agreement with the chain's own `transition`, the flyby arc converted to the Sun (the ecliptic-to-ICRF rotation of decision 3), refusals.

Tolerances: dbep's defaults (Jacobians 1e-6 in its scale-free measure, dense 1e-9, chaining 1e-5); the maps are closed-form, so the measured
errors are far smaller. Needs dbep >= 0.6.2."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from gogo.backends import GogoEnvironment, SegmentBackend, analytic_backend
from gogo.core.dynamics import ecliptic_from_equatorial, kepler_iterations, planet_state
from gogo.core.trajectory import Cruise, Kepler, KeplerJ2, Planetocentric, transition
from gogo.frames import OBLIQUITY_J2000_DEG

T0 = 9.47e8                                   # TDB s past J2000: January 2030, where gogo's scenarios start
MU_SUN, MU_EARTH, MU_VENUS = 1.32712440018e11, 398600.4418, 324858.592
VENUS = (1.08209e8, 0.006772, 0.05925, 1.33832, 2.29568, 3.17614, MU_SUN)   # a, e, inc, node, varpi, lam0 [rad], mu_sun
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
    "planetocentric": (lambda: SegmentBackend(Planetocentric(MU_VENUS, 25, VENUS), "VENUS"),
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
    """Planetocentric arc requested heliocentric: Converted with gogo's planet model. The state equals gogo's own heliocentric state (planet-centred
    state plus the planet's ecliptic offset), rotated to ICRF; the time terms of the moving planet pass the finite-difference check."""
    t_ref = T0 - 10 * 86400.0
    eph = GogoEnvironment({"VENUS": VENUS}, t_ref)
    want = dbep.StateRequest((dbep.SliceRequest("r", centre="SUN", axes="ICRF"), dbep.SliceRequest("v", centre="SUN", axes="ICRF")))
    b = analytic_backend(Planetocentric(MU_VENUS, 25, VENUS), "VENUS", state=want, ephemeris=eph)
    dbep.check(dbep.Requires("orbital/1", level=2, state=want, dense=True), b.describe())
    assert "gogo-kepler-planets" in b.describe().ephemeris
    zp = CASES["planetocentric"][1]                                    # planet-centred, ICRF
    dt = 6 * 3600.0
    M = np.asarray(ecliptic_from_equatorial(np.radians(OBLIQUITY_J2000_DEG)))       # r_ecl = M r_icrf
    rot = lambda x, R: np.concatenate([R @ x[:3], R @ x[3:]])
    off = lambda t: np.concatenate([np.asarray(a) for a in planet_state(t - t_ref, jnp.asarray(VENUS))])     # ecliptic, heliocentric
    z_sun = zp + rot(off(T0), M.T)                                     # heliocentric ICRF at the start
    res = b.step(z_sun, {}, T0, dt, {})
    xp1 = np.asarray(Planetocentric(MU_VENUS, 25, VENUS).propagate(jnp.asarray(zp), dt))     # planet-centred ICRF at the end
    expect = xp1 + rot(off(T0 + dt), M.T)
    assert np.max(np.abs(np.asarray(res.z) - expect)) < 1e-6           # km, at 1e8 km
    # Finite-difference steps for this case. The converted step recovers a 6e4 km planet-centred state from two 1.1e8 km heliocentric ones, so
    # rounding of about 1e-8 km is amplified by the hyperbola. Measured (error against step): z 1.7e-5 / 1.7e-7 / 6.4e-6 for 0.1 / 0.01 / 1e-4
    # (dbep's default, 1e-6 of the heliocentric slice, is 110 km and leaves the linear range); dt 4.1e-5 / 2.1e-7 / 2.2e-10 and t 7.5e-8 /
    # 2.7e-8 / 2.7e-6 for 1e-3 / 0.1 / 1 s. The steps below sit at the bottom of those curves.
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
                         ephemeris=GogoEnvironment({"VENUS": VENUS}))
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


def test_gogo_environment_passes_the_environment_checks():
    """gogo's planet model as a DBE-P 0.9 environment: composition, inverse, velocities against finite differences (dbep.check_environment);
    the Sun is the SSB; an unknown body is refused; the Earth equals gogo's ecliptic Earth rotated with gogo's obliquity.
    gogo's obliquity is dbep's (the J2000 value 84381.448", which defines ECLIPJ2000): one rotation for gogo and its back-ends."""
    earth = (1.495978707e8, 0.0167, np.radians(102.9), np.radians(100.0), MU_SUN)
    env = GogoEnvironment({"VENUS": VENUS}, T0 - 10 * 86400.0, earth=earth)
    frames = [dbep.Frame("SSB"), dbep.Frame("VENUS", "ECLIPJ2000"), dbep.Frame("EARTH"), dbep.Frame("SUN", "ECLIPJ2000")]
    dbep.check_environment(env, frames, T0)
    assert np.max(np.abs(np.asarray(env.pose(dbep.Frame("SUN"), dbep.Frame("SSB"), T0).offset))) == 0.0
    with pytest.raises(KeyError):
        env.pose(dbep.Frame("MARS"), dbep.Frame("SUN"), T0)
    assert abs(dbep.OBLIQUITY_J2000 - np.radians(OBLIQUITY_J2000_DEG)) < 1e-16
    from gogo.core.dynamics import earth_state
    r, v = earth_state(T0 - (T0 - 10 * 86400.0), *earth)
    M = np.asarray(ecliptic_from_equatorial(np.radians(OBLIQUITY_J2000_DEG))).T                   # r_icrf = M r_ecl
    got = np.asarray(env.pose(dbep.Frame("EARTH"), dbep.Frame("SUN"), T0).offset)
    assert np.max(np.abs(got - np.concatenate([M @ np.asarray(r), M @ np.asarray(v)]))) < 1e-6


def test_geometry_takes_its_models_from_the_environment():
    """The core's geometry (stations, Earth, flyby planet) comes from the scenario's DBE-P environment (BODY:EARTH, EARTH, PLANET) and equals
    gogo's closed forms: the station on the rotating Earth (`station_state`) and the Earth's and the planet's Kepler orbits rotated to ICRF.
    Times go through TDB seconds past J2000 (about 1.2e-7 s resolution in 2030), so the agreement is to that rounding."""
    from gogo.core import backend
    from gogo.core.dynamics import earth_state
    from gogo.core.geometry import Geometry, station_state
    t_epoch = 9.47e8
    earth = (1.495978707e8, 0.0167, np.radians(102.9), np.radians(100.0), MU_SUN)
    env = backend.environment(VENUS, earth, t_epoch)
    g = Geometry([0.7, -0.5], [0.3, 2.0], [6378.137, 6371.0], env=env, t_epoch=t_epoch, kind="kepler", has_planet=True)
    M = np.asarray(ecliptic_from_equatorial(np.radians(OBLIQUITY_J2000_DEG))).T
    for t in (0.0, 3600.0, 5.3e5):
        lc = g.link_context(jnp.asarray(t), 0, 1)
        re, ve = (M @ np.asarray(a) for a in earth_state(t, *earth))
        for st, (r, v) in ((0, (lc.rs1, lc.vs1)), (1, (lc.rs2, lc.vs2))):
            rs, vs = (np.asarray(a) for a in station_state(t, g.lat[st], g.lon0[st], g.radius[st]))
            assert np.max(np.abs(np.asarray(r) - (re + rs))) < 1e-5 and np.max(np.abs(np.asarray(v) - (ve + vs))) < 1e-9
        rp, vp = (M @ np.asarray(a) for a in planet_state(t, jnp.asarray(VENUS)))
        assert np.max(np.abs(np.asarray(lc.rt) - rp)) < 1e-5 and np.max(np.abs(np.asarray(lc.vt) - vp)) < 1e-9
    assert backend.environment(VENUS, earth, t_epoch) is env                       # one instance per set of models: compiled code is shared
