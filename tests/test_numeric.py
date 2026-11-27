"""Numerical propagation backend: cached RK8 arc with sensitivities. Acceptance: a pure central force reproduces the closed-form
Kepler state, STM and GM sensitivity; the full-J2 force reproduces the reference DOP853 solution; the engine knowledge equals the
closed-form engine's."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from dataclasses import replace

from gogo import reference as ref, scenario as sc
from core_api import E
from gogo.core import dynamics as D
from gogo.core import numeric as N
from states import Scenario, earth_orbit, a_station, a_tracking_preset

DAY = 86400.0
MU = ref.MU_EARTH


def scenario(days=14.0, **orbit):
    return Scenario(
        spacecraft=(sc.SpacecraftSettings(dynamics="geo", **earth_orbit(**orbit), prior_sigma=(10.0, 1e-3)),),
        stations=(a_station(lat_deg=40.0, lon_deg=0.0),),
        tracking=(a_tracking_preset("ground_earth_orbit", passes_per_orbit=2, pass_hours=5 / 60, slide_hours=6.0, elevation_mask_deg=10.0),),
        duration_days=days)


ORBIT = dict(perigee_radii=5.0, apogee_radii=9.0, inclination_deg=40.0, raan_deg=30.0, arg_perigee_deg=60.0, mean_anomaly_deg=20.0)


@pytest.fixture(scope="module")
def base():
    s = scenario(**ORBIT)
    return s, E.model_from_scenario(s), E.passes_from_scenario(s)


def kepler_phi(p, t):
    return np.asarray(jax.jacfwd(lambda q: jnp.concatenate(D.kepler_propagate(q[:3], q[3:6], t, MU, 40)))(jnp.asarray(p)))


def test_hermite_basis_reproduces_quintics():
    h = 10.0
    ts = h * np.arange(6)
    f = lambda t: 1.0 + 2.0 * t - 0.3 * t ** 2 + 0.01 * t ** 3 - 1e-3 * t ** 4 + 2e-5 * t ** 5
    d1 = lambda t: 2.0 - 0.6 * t + 0.03 * t ** 2 - 4e-3 * t ** 3 + 1e-4 * t ** 4
    d2 = lambda t: -0.6 + 0.06 * t - 12e-3 * t ** 2 + 4e-4 * t ** 3
    tr = N.Trajectory(jnp.asarray(h), jnp.asarray(f(ts))[:, None], jnp.asarray(d1(ts))[:, None], jnp.asarray(d2(ts))[:, None])
    for t in (0.0, 3.3, 10.0, 27.5, 49.9):
        assert abs(float(N._hermite5(tr, t)[0]) - f(t)) < 1e-9 * abs(f(t))


def test_central_force_reproduces_kepler_state_stm_and_gm(base):
    s, m, _ = base
    p0 = np.asarray(m.p_nom)
    t_end = 14 * DAY
    h = N.nominal_step(p0[:3], p0[3:], MU)
    traj = N.propagate_grid(N.CENTRAL, p0, [MU], t_end, h)
    ts = np.array([0.0, 1234.5, 3 * DAY + 77.0, 9.37 * DAY, 14 * DAY])
    for t in ts:
        x, Psi = N.interpolate(traj, t)
        xk = np.concatenate([np.asarray(a) for a in D.kepler_propagate(jnp.asarray(p0[:3]), jnp.asarray(p0[3:]), t, MU, 40)])
        assert np.abs(np.asarray(x) - xk).max() < 1e-7                                    # km, km/s (grid + interpolation)
        Pk = kepler_phi(p0, t)
        assert np.abs(np.asarray(Psi[:, :6]) - Pk).max() / max(np.abs(Pk).max(), 1.0) < 1e-9
        gm = np.asarray(jax.jacfwd(lambda mu: jnp.concatenate(D.kepler_propagate(jnp.asarray(p0[:3]), jnp.asarray(p0[3:]), t, mu, 40)))(MU))
        assert np.abs(np.asarray(Psi[:, 6]) - gm).max() / max(np.abs(gm).max(), 1e-12) < 1e-8


def test_full_j2_force_reproduces_reference():
    s = scenario(days=10.0, **ORBIT).with_spacecraft(j2=True)
    ref_full = replace(sc.build_model(s), j2_mode="full", t_max=10 * DAY)
    m = E.model_from_scenario(s.with_spacecraft(j2=False))
    force = N.central_j2(ref.J2_EARTH, ref.R_EARTH)
    p0 = np.asarray(m.p_nom, float)
    mn_traj = N.propagate_grid(force, p0[:6], [MU], 10 * DAY, N.nominal_step(p0[:3], p0[3:6], MU))
    ts = np.array([2000.0, 2 * DAY, 6.5 * DAY, 10 * DAY])
    xr = np.concatenate(ref_full.spacecraft(ts, ref_full.p_nom), axis=1)
    Jr = ref_full.state_jacobian(ts)
    for i, t in enumerate(ts):
        x, Psi = N.interpolate(mn_traj, t)
        assert np.abs(np.asarray(x) - xr[i]).max() < 1e-6
        assert np.abs(np.asarray(Psi[:, :6]) - Jr[i]).max() / np.abs(Jr[i]).max() < 1e-8


def test_exact_nonlinear_states_and_monte_carlo(base):
    s, m, _ = base
    p0 = np.asarray(m.p_nom)
    t_end = 5 * DAY
    h = N.nominal_step(p0[:3], p0[3:], MU)
    ts = np.array([1 * DAY, 3 * DAY, 5 * DAY])
    dp = np.array([1.0, -2.0, 0.5, 1e-4, 2e-4, -1e-4, 1e-4 * MU])
    # exact states for the perturbed Kepler orbit
    xe = np.asarray(N.states_at(N.CENTRAL, p0[:6] + dp[:6], [MU + dp[6]], ts, t_end, h))
    xk = np.array([np.concatenate([np.asarray(a) for a in D.kepler_propagate(jnp.asarray(p0[:3] + dp[:3]), jnp.asarray(p0[3:6] + dp[3:6]), t, MU + dp[6], 40)]) for t in ts])
    assert np.abs(xe - xk).max() < 1e-6
    mc = np.asarray(N.monte_carlo_states(N.CENTRAL, np.stack([p0[:6], p0[:6] + dp[:6], p0[:6]]), np.array([[MU], [MU + dp[6]], [MU]]), ts, t_end, h, chunk=2))
    assert mc.shape == (3, 3, 6) and np.abs(mc[1] - xe).max() < 1e-7 and np.abs(mc[0] - mc[2]).max() < 1e-7
