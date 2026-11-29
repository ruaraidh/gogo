"""Random accelerations in RTN axes (`AccelNoise(..., axes="rtn")`, `AccelerationNoiseSettings.axes`): the prior of every interval's velocity change
is rotated from the radial, along-track and cross-track axes of the nominal orbit into ICRF, the model's axes.

Independent checks: the RTN axes from a scipy DOP853 integration of the same two-body motion (with the nominal manoeuvre), not from gogo's chain;
isotropic RTN noise equals inertial noise (rotation-invariant); a wrong rotation (the transpose) fails the block check."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gogo import reference as ref, scenario as sc
from gogo.core import information as I
from gogo.core.compile import compile_model, compile_trajectory
from gogo.settings import AccelerationNoiseSettings
from golden import cases

DAY, HOUR = 86400.0, 3600.0
SIG = (1e-12, 3e-12, 0.5e-12)                       # km/s^2: R, T, N


def with_noise(scn, **kw):
    sp = scn.spacecraft[0]
    return replace(scn, spacecraft=(replace(sp, accel_noise=tuple(replace(a, **kw) for a in sp.accel_noise)),))


@pytest.fixture(scope="module")
def geo():
    return cases.CASES["geo_manoeuvre"]()           # an Earth orbiter, a manoeuvre at day 2, noise every 12 h


def independent_rtn(scn, c, t):
    """Rows (R, T, N) at t from a scipy integration of the two-body motion from the epoch state, the nominal manoeuvre applied at its time."""
    x0 = np.asarray(c.trajectory.p_nom[:6])
    man = scn.spacecraft[0].manoeuvres[0]
    t_m, dv = man.time_days * DAY, c.registry.p_nom[c.registry.slice_of("spacecraft.manoeuvre[0]")]
    rhs = lambda s, u: np.concatenate([u[3:], -ref.MU_EARTH * u[:3] / np.linalg.norm(u[:3]) ** 3])
    leg = lambda y, a, b: y if b == a else solve_ivp(rhs, (a, b), y, method="DOP853", rtol=1e-13, atol=1e-12).y[:, -1]
    y = leg(x0, 0.0, min(t, t_m))
    if t > t_m:
        y = leg(y + np.concatenate([np.zeros(3), dv]), t_m, t)
    r, v = y[:3], y[3:]
    R = r / np.linalg.norm(r)
    N = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
    return np.stack([R, np.cross(N, R), N])


def test_each_interval_has_the_rtn_prior_of_the_independent_orbit(geo):
    scn = with_noise(geo, sigma_kms2=SIG, axes="rtn")
    c = compile_trajectory(scn)
    sl = c.registry.slice_of("spacecraft.accel[0]")
    C = c.registry.prior_covariance[sl, sl]
    an = scn.spacecraft[0].accel_noise[0]
    dt = an.interval_hours * HOUR
    times = (np.arange(C.shape[0] // 3) + 0.5) * dt
    S2 = np.diag((np.asarray(SIG) * dt) ** 2)
    worst, worst_transposed = 0.0, 0.0
    for j, t in enumerate(times):
        A = independent_rtn(scn, c, t)
        block = C[3 * j:3 * j + 3, 3 * j:3 * j + 3]
        worst = max(worst, np.abs(block - A.T @ S2 @ A).max() / S2.max())
        worst_transposed = max(worst_transposed, np.abs(block - A @ S2 @ A.T).max() / S2.max())
        assert np.allclose(C[3 * j:3 * j + 3, 3 * (j + 1):], 0.0)                          # independent intervals
    assert worst < 1e-9                                                                     # the rotation, against the independent orbit
    assert worst_transposed > 0.1                                                           # the check sees a wrong (transposed) rotation


def test_correlated_rtn_noise_is_correlated_per_rtn_axis(geo):
    scn = with_noise(geo, sigma_kms2=SIG, axes="rtn", correlation_hours=30.0)
    c = compile_trajectory(scn)
    sl = c.registry.slice_of("spacecraft.accel[0]")
    C = c.registry.prior_covariance[sl, sl]
    dt = 12 * HOUR
    S = np.diag(np.asarray(SIG) * dt)
    A0, A1 = independent_rtn(scn, c, 0.5 * dt), independent_rtn(scn, c, 1.5 * dt)
    assert np.abs(C[0:3, 3:6] - A0.T @ S @ (np.exp(-12.0 / 30.0) * np.eye(3)) @ S @ A1).max() < 1e-9 * S.max() ** 2


def test_isotropic_rtn_noise_equals_inertial_noise(geo):
    """The same sigma on R, T and N is a rotation of an isotropic covariance: the knowledge equals the inertial case's."""
    a = with_noise(geo, axes="inertial")
    b = with_noise(geo, axes="rtn")
    t = 4.5 * DAY
    Pa = np.asarray(I.state_covariance(*compile_model(a), t))
    Pb = np.asarray(I.state_covariance(*compile_model(b), t))
    assert np.abs(Pa - Pb).max() < 1e-9 * np.abs(Pa).max()


def test_along_track_noise_grows_the_along_track_error_most(geo):
    """All the noise along-track against all of it radial (same size): along-track noise drifts the orbit along-track (a period change), so the
    along-track sigma grows more than with the same noise radially."""
    t = 4.5 * DAY
    out = {}
    for name, s in (("T", (0.0, 3e-12, 0.0)), ("R", (3e-12, 0.0, 0.0))):
        ev = sc.evolution(with_noise(geo, sigma_kms2=s, axes="rtn"), grid_hours=12.0)
        out[name] = ev.sigma_rtn[np.argmin(np.abs(ev.t - t))]
    assert out["T"][1] > out["R"][1]


def test_settings_validate_the_axes_and_the_sigmas():
    AccelerationNoiseSettings(sigma_kms2=SIG, interval_hours=12.0, axes="rtn")
    AccelerationNoiseSettings(sigma_kms2=1e-12, interval_hours=12.0, axes="rtn")
    with pytest.raises(ValueError, match="need axes='rtn'"):
        AccelerationNoiseSettings(sigma_kms2=SIG, interval_hours=12.0)
    with pytest.raises(ValueError, match="'inertial' or 'rtn'"):
        AccelerationNoiseSettings(sigma_kms2=1e-12, interval_hours=12.0, axes="lvlh")
    with pytest.raises(ValueError, match="one value or three"):
        AccelerationNoiseSettings(sigma_kms2=(1e-12, 2e-12), interval_hours=12.0, axes="rtn")


def test_the_interface_lowers_rtn_noise_and_the_reference_solver_refuses_it():
    from gogo import AccelNoise, Trajectory
    from gogo.units import hours
    isc = cases.INTERFACE["geo_manoeuvre"]()
    tr = isc.trajectories["spacecraft"]
    isc = replace(isc, trajectories={"spacecraft": Trajectory(*tr.elements, prior=tr.prior, noise=(AccelNoise(sigma_kms2=SIG, interval=hours(12), axes="rtn"),))})
    low = isc.lowered()
    an = low.spacecraft[0].accel_noise[0]
    assert an.axes == "rtn" and an.sigma_kms2 == SIG
    assert "(R, T, N)" in sc.describe(low)
    with pytest.raises(NotImplementedError, match="RTN"):
        sc.evolution(low, engine="reference")
