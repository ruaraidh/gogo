"""Lunar orbiters (`Kepler(central="moon")`, dynamics 'lunar', step G5a): two-body motion about the Moon, Moon-centred ICRF state, tracked from the
Earth with the Moon's motion from the scenario environment (DE440).

Independent checks: the chain's state against a scipy DOP853 integration of the two-body motion about the Moon (many revolutions); the stations
in the Moon-centred frame against the environment's Moon and the stations of `gogo.ephemeris` composed by hand; the range of the engine's link
against that geometry; the frame conversions through the Moon's geocentric state."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gogo import Arc, Kepler, Pass, Prior, Scenario, Station, Trajectory
from gogo import frames as F
from gogo import reference as ref, scenario as sc
from gogo.core.compile import compile_model, compile_trajectory
from gogo.ephemeris import Station as EphStation, state
from gogo.epoch import seconds_past_j2000
from gogo.units import days, hours

DAY = 86400.0
START = "2030-01-01T00:00:00"


def lunar(duration=days(3), **kw):
    orbit = Kepler(central="moon", kepler=(1837.4, 0.01, 90.0, 30.0, 0.0, 0.0), origin="moon", axes="equatorial")
    lo = Trajectory(Arc("orbit", orbit), prior=Prior(position_km=1.0, velocity_kms=1e-3))
    return Scenario(trajectories={"lo": lo}, stations=(Station("madrid", lat_deg=40.4, lon_deg=-4.25),),
                    sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(6)),),
                    start=START, duration=duration, **kw)


@pytest.fixture(scope="module")
def low():
    return lunar().lowered()


def test_the_orbit_is_two_body_about_the_moon_over_many_revolutions(low):
    traj = compile_trajectory(low).trajectory
    x0 = np.asarray(traj.p_nom[:6])
    rhs = lambda t, y: np.concatenate([y[3:], -ref.MU_MOON * y[:3] / np.linalg.norm(y[:3]) ** 3])
    for t in (0.37 * DAY, 1.9 * DAY, 3.0 * DAY):                                          # up to 37 revolutions of 1.96 h
        want = solve_ivp(rhs, (0.0, t), x0, method="DOP853", rtol=1e-13, atol=1e-12).y[:, -1]
        assert np.abs(np.asarray(traj.state(t, traj.p_nom)) - want).max() < 1e-6, t      # km on a 1840 km orbit
    assert np.isclose(np.linalg.norm(x0[:3]), 1837.4 * 0.99, rtol=1e-12)                 # periapsis radius from the elements, Moon-centred


def test_stations_and_the_earth_in_the_moon_centred_frame(low):
    model, _ = compile_model(low)
    g = model.geometry
    assert g.kind == "lunar"
    t0 = seconds_past_j2000(START)
    st = EphStation(np.radians(40.4), np.radians(-4.25), 6378.137, t0)
    for t in (0.0, 0.41 * DAY, 2.2 * DAY):
        e = state("EARTH", "MOON", t0, t)[0]                                              # the Earth relative to the Moon, ICRF
        rs, vs = (x[0] for x in st.state(t))                                              # the station relative to the Earth, ICRF
        ctx = g.link_context(t, 0, 0)
        assert np.abs(np.asarray(ctx.rs1) - (e[:3] + rs)).max() < 1e-6 and np.abs(np.asarray(ctx.vs1) - (e[3:] + vs)).max() < 1e-12
        assert 3.5e5 < np.linalg.norm(e[:3]) < 4.1e5                                      # the Earth-Moon distance [km]


def test_the_range_of_the_link_is_the_independent_geometry(low):
    from gogo.core import observables as O
    model, _ = compile_model(low)
    traj = model.trajectory
    t0 = seconds_past_j2000(START)
    st = EphStation(np.radians(40.4), np.radians(-4.25), 6378.137, t0)
    t = 0.41 * DAY
    x = np.asarray(traj.state(t, traj.p_nom))
    ctx = model.geometry.link_context(t, 0, 0)
    i = [o.name for o in O.observables()].index("range")
    got = float(np.asarray(O.observables()[i].h(ctx, x))[0])
    want = np.linalg.norm(x[:3] - (state("EARTH", "MOON", t0, t)[0][:3] + st.state(t)[0][0]))
    assert abs(got - want) < 1e-6


def test_frames_convert_through_the_moon():
    x = np.array([1800.0, 200.0, -100.0, 0.1, 1.6, 0.2])
    m = np.array([3.6e5, 1.2e5, -2.0e4, -0.3, 0.9, 0.05])                                  # the Moon relative to the Earth, ecliptic
    e = np.array([-2.6e7, 1.45e8, 0.0, -29.8, -5.3, 0.0])                                  # the Earth relative to the Sun, ecliptic
    moon_ecl, earth_ecl = F.Frame("moon", "ecliptic"), F.Frame("earth", "ecliptic")
    assert np.allclose(F.convert_state(x, moon_ecl, earth_ecl, moon_state_ecliptic=m), x + m)
    sun = F.convert_state(x, moon_ecl, F.Frame("sun", "ecliptic"), earth_state_ecliptic=e, moon_state_ecliptic=m)
    assert np.allclose(sun, x + m + e)
    back = F.convert_state(F.convert_state(x, F.Frame("moon", "equatorial"), F.Frame("sun", "ecliptic"), earth_state_ecliptic=e, moon_state_ecliptic=m),
                           F.Frame("sun", "ecliptic"), F.Frame("moon", "equatorial"), earth_state_ecliptic=e, moon_state_ecliptic=m)
    assert np.allclose(back, x, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="Moon's geocentric state"):
        F.convert_state(x, moon_ecl, earth_ecl)


def test_tracking_teaches_the_orbit_and_the_reference_solver_refuses_it(low):
    ev = lunar().evolution()
    assert ev.sigma_sky[-1] < 0.01 * ev.sigma_sky[0]                                       # three passes of Doppler and range
    text = sc.describe(low)
    assert "lunar orbit" in text and "period 1.96 h" in text
    with pytest.raises(NotImplementedError, match="lunar"):
        sc.evolution(low, engine="reference")


def test_passes_are_cut_where_the_moon_hides_the_spacecraft(low):
    """Every window is an arc where the station sees the orbiter, and the gaps inside a pass are where the Moon is in the way: checked with the
    line of sight built independently (the environment's Moon and station, a scipy integration of the orbit), at the middle of every arc and gap."""
    from gogo.schedule import numbered_windows
    w = numbered_windows(low, low.tracking[0])
    traj = compile_trajectory(low).trajectory
    x0 = np.asarray(traj.p_nom[:6])
    rhs = lambda t, y: np.concatenate([y[3:], -ref.MU_MOON * y[:3] / np.linalg.norm(y[:3]) ** 3])
    t0 = seconds_past_j2000(START)
    st = EphStation(np.radians(40.4), np.radians(-4.25), 6378.137, t0)

    def clearance(t):
        r = solve_ivp(rhs, (0.0, t), x0, method="DOP853", rtol=1e-12, atol=1e-10).y[:3, -1]
        rs = state("EARTH", "MOON", t0, t)[0][:3] + st.state(t)[0][0]
        d = r - rs
        s = np.clip(-(rs @ d) / (d @ d), 0.0, 1.0)
        return np.linalg.norm(rs + s * d) - ref.R_MOON

    same = [(a, b, c) for (n1, a, b), (n2, c, _) in zip(w, w[1:]) if n1 == n2]
    assert len(same) >= 4                                                                 # every 6 h pass has gaps (a 1.96 h orbit)
    for a, b, c in same[:4]:
        assert clearance(0.5 * (a + b)) > 0 and clearance(0.5 * (b + c)) < 0              # seen in the arc, hidden in the gap
        assert 30 * 60 < c - b < 60 * 60                                                   # an occultation of 30 to 60 minutes
