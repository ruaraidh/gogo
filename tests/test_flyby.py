"""Phase 6: flybys. Hyperbolic propagation, patched-conic dynamics against an independent DOP853 reference, mission design,
B-plane knowledge, amplification, linearity check and the onboard target-angle observable."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from scipy.integrate import solve_ivp

from gogo import scenario as sc, reference as ref, flyby as F
from core_api import E, param_rotation
from gogo.core import observables as O
from gogo.core.dynamics import kepler_propagate
from gogo.settings import FlybySettings, PLANETS


from dataclasses import replace as _replace
from states import Scenario, an_event, man, a_station, a_tracking


def W(scn, **kw):
    """Scenario with spacecraft-level fields (manoeuvres, accel_noise) replaced."""
    return scn.with_spacecraft(**kw)

DAY, HOUR = sc.DAY, sc.HOUR
STB = a_station(name="Station B", lat_deg=-31.0, lon_deg=116.0)


def scenario(planet="venus", days=11.0, enc=8.0, events=(), prior_km=1e3, **fl):
    fl = dict(dict(planet=planet, encounter_day=enc, v_inf_kms=5.0, b_t_km=15000.0), **fl)
    trk = a_tracking(station="Station A", pass_hours=3.0, doppler_bias_sigma_kms=1e-7)
    trk2 = a_tracking(station="Station B", pass_hours=3.0, doppler_bias_sigma_kms=1e-7)
    return Scenario(spacecraft=(sc.SpacecraftSettings(dynamics="kepler", prior_sigma=(prior_km, 1e-3)),),
                       stations=(a_station(), STB), tracking=(trk, trk2), duration_days=days, events=tuple(events),
                       flyby=FlybySettings(**fl))


# ------------------------------------------------------------------------------------------- dynamics
def two_body(x0, dt, mu):
    f = lambda t, y: np.concatenate([y[3:], -mu * y[:3] / np.linalg.norm(y[:3]) ** 3])
    return solve_ivp(f, (0.0, dt), x0, rtol=1e-13, atol=1e-10, method="DOP853").y[:, -1]


@pytest.mark.parametrize("dt", [-5000.0, 1000.0, 1e5, 3e5, 6e5])
def test_hyperbolic_propagation(dt):
    mu, vinf, rp, r0 = 324858.592, 5.0, 7000.0, 616000.0
    a = -mu / vinf ** 2
    e = 1 - rp / a
    nu = -np.arccos((a * (1 - e ** 2) / r0 - 1) / e)
    h = np.sqrt(mu * a * (1 - e ** 2))
    x0 = np.concatenate([r0 * np.array([np.cos(nu), np.sin(nu), 0.0]), mu / h * np.array([-np.sin(nu), e + np.cos(nu), 0.0])])
    ref_x = two_body(x0, dt, mu)
    r, v = kepler_propagate(jnp.asarray(x0[:3]), jnp.asarray(x0[3:]), dt, mu, 6, True)
    assert np.abs(np.concatenate([r, v]) - ref_x).max() < 1e-4 * max(1.0, np.abs(dt) / 3e5)
    # the same iteration count also gives the derivative (state transition matrix)
    J = np.asarray(jax.jacfwd(lambda x: jnp.concatenate(kepler_propagate(x[:3], x[3:], dt, mu, 6, True)))(jnp.asarray(x0)))
    J8 = np.asarray(jax.jacfwd(lambda x: jnp.concatenate(kepler_propagate(x[:3], x[3:], dt, mu, 12, True)))(jnp.asarray(x0)))
    assert np.abs(J - J8).max() < 1e-9 * np.abs(J).max()


def test_the_flyby_planets_are_the_environments():
    """A flyby planet is the planet of the scenario environment (DE440): the design's Body is the environment's offset rotated to ecliptic axes,
    and its heliocentric orbit is the planet's (semi-major axis from the energy, inclination to the ecliptic)."""
    import dbep
    from gogo.backends import environment
    from gogo.epoch import seconds_past_j2000
    scn = scenario("venus")
    t0 = seconds_past_j2000(scn.start_epoch)
    known = {"venus": (0.7233, 3.39), "mars": (1.5237, 1.85), "earth": (1.0000, 0.0)}           # a [AU], inclination [deg] (J2000 mean elements)
    for name, (a_au, inc) in known.items():
        po, mu, _, _ = F.planet_orbit(scn, name)
        assert po.name == PLANETS[name]["frame"] and mu == PLANETS[name]["mu"]
        r, v = (x[0] for x in po.state(30 * DAY))
        x = np.asarray(environment().pose(dbep.Frame(po.name, "ECLIPJ2000"), dbep.Frame("SUN", "ECLIPJ2000"), t0 + 30 * DAY).offset)
        assert np.max(np.abs(np.concatenate([r, v]) - x)) < 1e-6                  # km at 2e8 km: rounding of the jitted evaluation
        a = 1.0 / (2.0 / np.linalg.norm(r) - v @ v / ref.MU_SUN)
        assert a / ref.AU == pytest.approx(a_au, abs=0.01 if name != "earth" else 0.02)        # the Earth (not the barycentre) wobbles with the Moon
        h = np.cross(r, v)
        assert np.degrees(np.arccos(h[2] / np.linalg.norm(h))) == pytest.approx(inc, abs=0.05)


@pytest.mark.parametrize("planet,kw", [("venus", {}), ("mars", dict(approach_az_deg=180.0, b_t_km=20000.0)),
                                       ("earth", dict(b_t_km=25000.0))])
def test_engine_matches_dop853_reference_through_the_flyby(planet, kw):
    scn = scenario(planet, days=12.0, enc=9.0, **kw)
    d = F.design(scn)
    rm, m = sc.build_model(scn), E.model_from_scenario(scn)
    ts = np.array([1.0, 3 * DAY, d.t_in - 10, d.t_in + 10, d.t_peri - 3600, d.t_peri, d.t_peri + 3600, d.t_out - 10, d.t_out + 10, 11.5 * DAY])
    rr, vr = rm.spacecraft(ts, rm.p_nom)
    Phi = rm.state_jacobian(ts)
    for t, r, v, P in zip(ts, rr, vr, Phi):
        x = np.asarray(E.spacecraft_state(m, t, m.p_nom))
        J = np.asarray(jax.jacfwd(E.spacecraft_state, argnums=2)(m, t, m.p_nom)) @ param_rotation(m)      # the reference's parameters are ecliptic
        assert np.abs(x[:3] - r).max() < 1e-8 * np.linalg.norm(r) + 1e-3
        assert np.abs(x[3:] - v).max() < 1e-6
        assert np.abs(J - P).max() < 2e-6 * np.abs(P).max()


# ------------------------------------------------------------------------------------------- design
@pytest.mark.parametrize("planet,kw", [("venus", dict(b_t_km=15000.0, b_r_km=3000.0)), ("mars", dict(approach_az_deg=180.0, b_t_km=-9000.0, b_r_km=4000.0,
                                       approach_el_deg=10.0)), ("earth", dict(b_t_km=25000.0, approach_el_deg=-20.0))])
def test_design_realises_the_requested_hyperbola(planet, kw):
    scn = scenario(planet, days=12.0, enc=9.0, **kw)
    d, fl = F.design(scn), scn.flyby
    m = E.model_from_scenario(scn)
    # the engine's nominal trajectory is at the periapsis at the encounter epoch, at the designed radius
    po = F.planet_orbit(scn)[0]
    pstate = lambda t: np.concatenate([np.asarray(a).reshape(-1) for a in po.state(t)])
    x = np.asarray(E.spacecraft_state(m, d.t_peri, m.p_nom))
    xpc = x - pstate(d.t_peri)
    assert abs(np.linalg.norm(xpc[:3]) - d.periapsis_km) < 1e-4
    assert abs(np.dot(xpc[:3], xpc[3:])) < 1e-6 * d.periapsis_km * np.linalg.norm(xpc[3:])     # radial velocity zero at periapsis
    # B-plane coordinates of the nominal trajectory are the requested ones, and the time of periapsis is the encounter epoch
    b = np.asarray(E.bplane_of_parameters(m, m.p_nom, d.t_peri))
    assert abs(b[0] - fl.b_t_km) < 1e-4 and abs(b[1] - fl.b_r_km) < 1e-4 and abs(b[2] - d.t_peri) < 1e-4
    # excess velocity and turn angle
    xin = np.asarray(E.spacecraft_state(m, d.t_in, m.p_nom)) - pstate(d.t_in)
    mu = PLANETS[planet]["mu"]
    assert abs(np.sqrt(xin[3:] @ xin[3:] - 2 * mu / np.linalg.norm(xin[:3])) - fl.v_inf_kms) < 1e-9
    assert abs(np.linalg.norm(xin[:3]) - (PLANETS[planet]["soi_km"])) < 1e-3
    # the heliocentric starting state is a bound or at least a sensible heliocentric orbit (the design is generic)
    assert np.linalg.norm(d.p0[:3]) < 3 * ref.AU
    # direction of the approach: S is the unit asymptote and T, R complete a right-handed frame
    assert abs(np.linalg.norm(d.S) - 1) < 1e-12 and np.allclose(np.cross(d.T, d.R), d.S, atol=1e-12)
    assert abs(d.periapsis_km - d.e * 0 - PLANETS[planet]["mu"] / fl.v_inf_kms ** 2 * (d.e - 1)) < 1e-6


def test_design_errors():
    with pytest.raises(ValueError):
        F.design(scenario(enc=1.0))                       # the planetocentric arc would start before the epoch
    with pytest.raises(ValueError):
        sc.build_model(sc.replace(scenario(), spacecraft=(*scenario().spacecraft, sc.SpacecraftSettings(name="b", dynamics="kepler", prior_sigma=(1e3, 1e-3)))))
    E.model_from_scenario(W(scenario(), manoeuvres=(man(time_days=2.0),)))        # a manoeuvre before the encounter is part of the chain now


# ------------------------------------------------------------------------------------------- knowledge
def reference_cov(scn, t):
    rm = sc.build_model(scn)
    passes = sc.clip_passes(sc.build_passes(scn), t)
    return ref.covariance(rm, passes, dt=30.0)


def test_knowledge_matches_reference_solver():
    scn = scenario(days=11.0, enc=8.0)
    for t in (3.5 * DAY, 8.0 * DAY, 10.5 * DAY):                         # before, at, after the periapsis
        e = np.array(sc.knowledge(scn, t))
        r = np.array(sc.knowledge(scn, t, engine="reference"))
        assert np.allclose(e, r, rtol=2e-3), (t / DAY, e, r)


def test_bplane_map_matches_numpy_reference():
    """J from the engine against a central-difference Jacobian of an independent numpy B-plane computation (DOP853 state)."""
    scn = scenario(days=11.0, enc=8.0, b_t_km=15000.0, b_r_km=2000.0)
    rm, m, d = sc.build_model(scn), E.model_from_scenario(scn), F.design(scn)
    mu = PLANETS["venus"]["mu"]

    def b_numpy(p):
        r, v = rm.spacecraft(np.array([d.t_in]), p)
        pl = rm.planet.state(np.array([d.t_in]))
        x = np.concatenate([r[0] - pl[0][0], v[0] - pl[1][0]])
        r, v = x[:3], x[3:]
        h = np.cross(r, v); hh = h / np.linalg.norm(h)
        ev = np.cross(v, h) / mu - r / np.linalg.norm(r); e = np.linalg.norm(ev)
        a = -1 / (2 / np.linalg.norm(r) - v @ v / mu)
        ph = ev / e; qh = np.cross(hh, ph)
        S = ph / e + np.sqrt(e * e - 1) / e * qh
        B = a * np.sqrt(e * e - 1) * np.cross(S, hh)
        T = np.cross(S, [0, 0, 1.0]); T /= np.linalg.norm(T); R = np.cross(S, T)
        Y = r @ v / np.sqrt(mu * a); Hh = np.arcsinh(Y / e)
        return np.array([B @ T, B @ R, d.t_in - np.sqrt(a ** 3 / mu) * (Y - Hh)])

    B = param_rotation(m)                                     # the reference model's parameters are ecliptic, the core's ICRF: p_core = B p_ref
    p0 = B.T @ np.asarray(m.p_nom)
    assert np.allclose(b_numpy(p0), np.asarray(E.bplane_of_parameters(m, m.p_nom, d.t_peri)), rtol=1e-9, atol=1e-6)
    J_fd = np.zeros((3, 6))
    for i, h in enumerate([1.0, 1.0, 1.0, 1e-6, 1e-6, 1e-6]):
        dp = np.zeros(6); dp[i] = h
        J_fd[:, i] = (b_numpy(p0 + dp) - b_numpy(p0 - dp)) / (2 * h)
    J_ad = (np.asarray(jax.jacfwd(lambda p: E.bplane_of_parameters(m, p, d.t_peri))(m.p_nom)) @ B)[:, :6]
    assert np.abs(J_ad - J_fd).max() < 2e-5 * np.abs(J_ad).max()


def test_bplane_knowledge_consistency_and_behaviour():
    scn = scenario(days=11.0, enc=8.0)
    be = F.bplane_evolution(scn)
    for t in (2.0 * DAY, 6.0 * DAY, 9.5 * DAY):
        bk = F.bplane_knowledge(scn, t)
        i = int(np.argmin(np.abs(be.t - t)))
        # same covariance through the parameter route and through Phi^-1 of the state route
        bk2 = F.bplane_knowledge(scn, be.t[i])
        assert np.allclose(bk2.cov[0], be.cov[i], rtol=2e-5, atol=1e-12)
    # valid covariance, knowledge improves with data, and the encounter itself pins the B-plane down
    assert all(np.linalg.eigvalsh(c).min() > -1e-12 * np.abs(c).max() for c in be.cov)
    assert be.sigma_b[np.searchsorted(be.t, 6 * DAY)] < be.sigma_b[np.searchsorted(be.t, 1 * DAY)]
    assert be.sigma_b[-1] < be.sigma_b[np.searchsorted(be.t, 7.5 * DAY)]
    a, b, ang = be.ellipse(np.searchsorted(be.t, 6 * DAY))
    assert a >= b >= 0


def test_amplification_is_the_state_transition_across_the_arc():
    scn = scenario()
    amp = F.amplification(scn)
    d = F.design(scn)
    rm = sc.build_model(scn)
    Phi = rm.state_jacobian(np.array([d.t_in, d.t_out]))
    ref_phi = Phi[1] @ np.linalg.inv(Phi[0])
    assert np.abs(amp.phi - ref_phi).max() < 2e-6 * np.abs(ref_phi).max()
    assert abs(np.linalg.det(amp.phi) - 1.0) < 1e-6                       # symplectic: volume preserving
    assert amp.position_gain > 1.0 and amp.velocity_gain > 1.0
    assert np.all(amp.singular_values > 0)


def test_linearity_check():
    scn = scenario(days=11.0, enc=8.0)
    good = F.linearity_check(scn, t=7.5 * DAY, n=2000)
    assert good.ok and good.linear and good.index < 0.02 and good.impact_fraction == 0
    assert np.allclose(good.sigma_mc, good.sigma_lin, rtol=0.15)
    # a poorly known, close flyby: the linear covariance is unreliable and part of the samples hit the planet
    bad = F.linearity_check(sc.replace(scenario(days=11.0, enc=8.0, b_t_km=7200.0, prior_km=2e4), tracking=()), t=1.0, n=2000, tol=0.05)
    assert not bad.ok and (bad.index > 0.05 or bad.impact_fraction > 0)
    state = F.linearity_check(scn, t=7.5 * DAY, output="state", t_after=9.5 * DAY, n=1000)
    assert state.index < 0.05


# --------------------------------------------------------------------------- onboard target angles
def test_target_angles_events_and_reference():
    ev = an_event(observable="target_angles", stations=(), times_days=(4.0, 5.0, 6.0, 7.0), sigma=1e-6)
    scn = scenario(events=(ev,))
    m, p = E.model_from_scenario(scn), E.passes_from_scenario(scn)
    evs = sc.build_events(scn)
    assert len(evs) == 4 and evs[0].stations == ()
    # information of one event: engine vs the independent numpy partials (analytic) of the reference solver
    rm = sc.build_model(scn)
    for e in evs:
        G = ref.observable_partials(rm, "target_angles", (), np.array([e.t]), rm.p_nom)[0] @ ref.prior_matrix(rm)
        Gj = np.asarray(E.sensitivity(m, e.t, 0, 0, O.index("target_angles")))[:2] @ param_rotation(m)     # ecliptic parameters, as the reference
        # angles in the model axes: ecliptic in the reference, ICRF in the core since step G1b; the same on-sky directions rotated in the plane
        # of the sky, with one sigma for both, so the information is the same (compare G^T G, not the components)
        assert np.allclose(G.T @ G, Gj.T @ Gj, rtol=1e-5, atol=1e-9 * np.abs(G.T @ G).max())
    # autodiff partials of h against finite differences of h itself
    t = 5.0 * DAY
    ctx = E.link_context(m, t, 0, 0)
    d0 = ctx.rt - E.spacecraft_state(m, t, m.p_nom)[:3]
    cl = float(np.hypot(d0[0], d0[1]) / np.linalg.norm(d0))            # cos(latitude) is held fixed in the partials of the angle observables

    def f(p_):
        d = ctx.rt - E.spacecraft_state(m, t, p_)[:3]
        return jnp.stack([jnp.arctan2(d[1], d[0]) * cl, jnp.arcsin(d[2] / jnp.linalg.norm(d))])

    J = np.asarray(jax.jacfwd(lambda p_: O.h_target_angles(ctx, E.spacecraft_state(m, t, p_)))(m.p_nom))
    for i, h in enumerate([10.0] * 3 + [1e-5] * 3):
        dp = np.zeros(6); dp[i] = h
        fd = (np.asarray(f(m.p_nom + dp)) - np.asarray(f(m.p_nom - dp))) / (2 * h)
        assert np.allclose(J[:, i], fd, rtol=1e-4, atol=1e-12)
    # the images tighten the knowledge of the B-plane before the flyby
    k0 = F.bplane_knowledge(scenario(), 7.0 * DAY)
    k1 = F.bplane_knowledge(scn, 7.0 * DAY)
    assert k1.sigma_b[0] < 0.8 * k0.sigma_b[0]


def test_gradients_and_describe():
    scn = scenario(days=11.0, enc=8.0)
    from gogo import analysis
    g = analysis.schedule_gradients(scn, t=8.5 * DAY, metric="total")
    assert np.all(np.isfinite(g["start"])) and np.all(np.isfinite(g["end"])) and np.all(np.isfinite(g["weight"]))
    s = sc.describe(scn)
    assert "venus flyby" in s and "Patched conic" in s
