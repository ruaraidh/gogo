"""Manoeuvre execution-time errors (`Impulse(time_error=...)`, `ExecutionError.sigma_time_s`): the time of a burn is a parameter (nominal 0,
prior sigma_t), composed by DBE-P section 12, rule 7 (J["dt"] of the arc that ends at the burn, J["t"] - J["dt"] of the arc that starts there).

Independent checks: an inertial impulse on two-body motion moves the later state by Phi(t, T) [-dv; 0] per second of delay (the old velocity
stays on for longer); here that is checked against central differences of a scipy DOP853 integration with the burn moved, not against gogo's
chain. And the composed columns equal `jax.jacfwd` of the plain composition (`Trajectory.state`, which moves the impulse with its parameter),
for a Kepler arc and for a flyby whose planetocentric arc (a back-end converted to the Sun, J["t"] not zero) holds the burn."""
from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gogo import reference as ref, scenario as sc
from gogo.core import information as I
from gogo.core.compile import compile_model, compile_trajectory
from gogo.settings import ExecutionError
from golden import cases

DAY = 86400.0
SIG_T = 60.0                                          # s


def with_time_error(scn, sigma_t=SIG_T):
    sp = scn.spacecraft[0]
    mans = tuple(replace(m, error=replace(m.error, sigma_time_s=sigma_t)) for m in sp.manoeuvres)
    return replace(scn, spacecraft=(replace(sp, manoeuvres=mans),))


@pytest.fixture(scope="module")
def kepler():
    return with_time_error(cases.CASES["kepler_manoeuvre"]())          # heliocentric, a 2 m/s burn at day 4.5


def test_the_time_error_is_one_parameter_after_the_manoeuvre(kepler):
    reg = compile_trajectory(kepler).registry
    names = [p.name for p in reg]
    assert names == ["spacecraft.state", "spacecraft.manoeuvre[0]", "spacecraft.manoeuvre[0].time"]
    sl = reg.slice_of("spacecraft.manoeuvre[0].time")
    assert reg.p_nom[sl].tolist() == [0.0] and np.isclose(reg.prior_covariance[sl, sl][0, 0], SIG_T ** 2)
    assert [p.name for p in compile_trajectory(cases.CASES["kepler_manoeuvre"]()).registry][-1] == "spacecraft.manoeuvre[0]"   # none without it


def test_the_time_column_equals_finite_differences_of_an_independent_integration(kepler):
    c = compile_trajectory(kepler)
    traj, reg = c.trajectory, c.registry
    j0, jt = reg.slice_of("spacecraft.manoeuvre[0]").start, reg.slice_of("spacecraft.manoeuvre[0].time").start
    x0, dv = np.asarray(traj.p_nom[:6]), np.asarray(traj.p_nom[j0:j0 + 3])
    T = float(traj.t_imp[0])
    rhs = lambda s, u: np.concatenate([u[3:], -ref.MU_SUN * u[:3] / np.linalg.norm(u[:3]) ** 3])
    leg = lambda y, a, b: solve_ivp(rhs, (a, b), y, method="DOP853", rtol=1e-13, atol=1e-12).y[:, -1]

    def flow(t_burn, t):
        y = leg(x0, 0.0, t_burn) + np.concatenate([np.zeros(3), dv])
        return leg(y, t_burn, t)

    # the state is smooth in the burn time: a step of 100 s keeps the truncation (h^2) small and the rounding of states of 1e8 km (3e-8 km over
    # 2 h, about 1e-10 km/s) far below the tolerance; 10 s left 3e-9 km/s of rounding, measured
    h = 100.0
    for t in (T + 3600.0, 7.0 * DAY, 12.0 * DAY):
        fd = (flow(T + h, t) - flow(T - h, t)) / (2 * h)
        col = np.asarray(traj.x_and_psi(t)[1])[:, jt]
        assert np.abs(col - fd).max() < 1e-5 * np.abs(fd).max(), t
        assert np.abs(fd[:3]).max() > 1e-4                                       # km per s of delay: the check has something to see
    assert np.allclose(np.asarray(traj.x_and_psi(0.5 * T)[1])[:, jt], 0.0)       # nothing before the burn


def test_the_composed_columns_equal_jacfwd_of_the_plain_composition(kepler):
    c = compile_trajectory(kepler)
    traj = c.trajectory
    for t in (2.0 * DAY, 4.5 * DAY + 1.0, 9.3 * DAY):
        _, Psi = traj.x_and_psi(t)
        J = jax.jacfwd(lambda p: traj.state(t, p))(traj.p_nom)
        assert np.abs(np.asarray(Psi) - np.asarray(J)).max() < 1e-8 * max(1.0, np.abs(np.asarray(J)).max()), t


def test_a_burn_inside_the_planetocentric_arc_of_a_flyby():
    """The flyby's planetocentric arc is a back-end converted to the Sun: the planet moves, so J["t"] is not zero and rule 7 needs it."""
    from gogo.settings import ManoeuvreSettings
    scn = cases.CASES["flyby"]()
    mans = (ManoeuvreSettings(time_days=7.4, dv_kms=(1e-4, -5e-5, 2e-5), error=ExecutionError(2e-5, 0.01, 30.0), frame="ecliptic"),)
    scn = replace(scn, spacecraft=(replace(scn.spacecraft[0], manoeuvres=mans),))
    traj = compile_trajectory(scn).trajectory
    for t in (7.6 * DAY, 8.5 * DAY, 9.8 * DAY):                                  # inside the planetocentric arc and after the exit patch
        _, Psi = traj.x_and_psi(t)
        J = jax.jacfwd(lambda p: traj.state(t, p))(traj.p_nom)
        assert np.abs(np.asarray(Psi) - np.asarray(J)).max() < 1e-7 * np.abs(np.asarray(J)).max(), t


def test_a_time_error_costs_knowledge_after_the_burn_and_none_before(kepler):
    base = cases.CASES["kepler_manoeuvre"]()
    t_before, t_after = 4.0 * DAY, 6.0 * DAY
    P0b, P1b = (np.asarray(I.state_covariance(*compile_model(s), t_before)) for s in (base, kepler))
    P0a, P1a = (np.asarray(I.state_covariance(*compile_model(s), t_after)) for s in (base, kepler))
    assert np.abs(P1b - P0b).max() < 1e-9 * np.abs(P0b).max()                   # before the burn the time error changes nothing
    assert np.trace(P1a[:3, :3]) > np.trace(P0a[:3, :3])                         # after it, the position is less well known
    tiny = np.asarray(I.state_covariance(*compile_model(with_time_error(base, 1e-9)), t_after))
    assert np.abs(tiny - P0a).max() < 1e-9 * np.abs(P0a).max()                  # a negligible time error is no time error


def test_refusals_and_the_interface():
    from gogo import Impulse
    from gogo.units import days, seconds
    i = Impulse("tcm", at=days(1), dv_kms=(1e-3, 0, 0), error_kms=1e-5, axes="equatorial", time_error=seconds(30))
    assert i.time_error.s == 30.0
    with pytest.raises(ValueError):
        Impulse("tcm", at=days(1), dv_kms=(1e-3, 0, 0), error_kms=1e-5, axes="equatorial", time_error=30.0)       # a bare number is refused
    with pytest.raises(ValueError, match="negative"):
        ExecutionError(1e-5, 0.0, -1.0)
    scn = with_time_error(cases.CASES["kepler_manoeuvre"]())
    assert "time 60 s" in sc.describe(scn)
    with pytest.raises(NotImplementedError, match="time errors"):
        sc.evolution(scn, engine="reference")
    prox = with_time_error(cases.CASES["proximity_manoeuvres"]())
    with pytest.raises(NotImplementedError, match="proximity"):
        compile_trajectory(prox)
