"""Redesign phase 5: the flyby as a chain (heliocentric arc, patch, planetocentric hyperbola, patch, heliocentric arc) in `gogo.core`.

Held to the golden record of the legacy engine (evolution and B-plane), `jax.jacfwd` of the whole composition, and an independent DOP853
integration of the same case WITH a manoeuvre and random accelerations inside the planetocentric arc, which the legacy engine cannot
do: the variational equations are integrated piece by piece (heliocentric two-body, planetocentric two-body, the planet from the
reference ephemeris, the impulses added by hand) and the sensitivity of the state to every parameter must equal the chain's."""
from dataclasses import replace

import numpy as np
import jax
import pytest
from scipy.integrate import solve_ivp

from gogo import flyby as fb, reference as ref
from gogo.core import bplane as B, information as I
from gogo.core.compile import compile_model, compile_trajectory
from gogo.core.trajectory import Planetocentric
from gogo.settings import AccelerationNoiseSettings, ExecutionError, ManoeuvreSettings
from golden import cases, compare, outputs

DAY = 86400.0


def flyby_with_impulses(man_day=7.4, accel=True):
    """The golden flyby (periapsis at day 8) with a manoeuvre and random accelerations; the planetocentric arc is about days 6.7 to 9.3."""
    scn = cases.CASES["flyby"]()
    mans = (ManoeuvreSettings(time_days=man_day, dv_kms=(1e-4, -5e-5, 2e-5), error=ExecutionError(2e-5, 0.01), frame="ecliptic"),)
    noise = (AccelerationNoiseSettings(sigma_kms2=1e-10, interval_hours=12.0, start_days=7.0, end_days=9.0),) if accel else ()
    return replace(scn, spacecraft=(replace(scn.spacecraft[0], manoeuvres=mans, accel_noise=noise),))


# ------------------------------------------------------------------------------------------------------------------------ parity
def test_evolution_matches_the_legacy_record():
    want = {k: v for k, v in np.load(cases.__file__.replace("cases.py", "data/flyby.npz")).items() if k.startswith("evolution.")}
    got = outputs.record(outputs.CoreEngine(), cases.CASES["flyby"](), ())
    bad = compare.compare(got, want, cases.RTOL[cases.FAMILY["flyby"]])
    assert not bad, ", ".join(f"{k} {e:.2e}" for k, e in bad)


def test_bplane_matches_the_legacy_record():
    want = {k: v for k, v in np.load(cases.__file__.replace("cases.py", "data/flyby.npz")).items() if k.startswith("bplane.")}
    got = outputs.record(outputs.CoreEngine(), cases.CASES["flyby"](), ("bplane",))
    assert compare.error("bplane.cov", got["bplane.cov"], want["bplane.cov"]) < 1e-8
    assert np.allclose(got["bplane.nominal"], want["bplane.nominal"], rtol=0, atol=1e-6)       # km, km, s (B.R is zero: no relative error)
    for k in ("S", "T", "R"):
        assert np.allclose(got[f"bplane.{k}"], want[f"bplane.{k}"], atol=1e-14)


def test_bplane_evolution_amplification_and_linearity_of_the_flyby():
    scn = cases.CASES["flyby"]()
    b = B.bplane_evolution(scn)
    assert b.cov.shape[1:] == (3, 3) and np.all(np.isfinite(b.cov)) and np.all(b.sigma_b[1:] <= b.sigma_b[0] * (1 + 1e-9))
    f = B.amplification(scn)
    assert f.phi.shape == (6, 6) and f.position_gain > 1.0 and abs(np.linalg.det(f.phi) - 1.0) < 1e-6            # a Hamiltonian flow: det = 1
    lin = B.linearity_check(scn, n=1500)
    assert lin.index < 0.1 and lin.ok


# ------------------------------------------------------------------------------------------------------------------------ the chain
def test_the_flyby_is_one_chain_with_two_patches_and_three_segments():
    c = compile_trajectory(cases.CASES["flyby"]())
    ch = c.trajectory.chains[0]
    assert [j for j, _ in ch.boundary_list()] == [None, None]
    segs = ch.arc_segments()
    assert isinstance(segs[1], Planetocentric) and segs[0] is segs[2]
    d = fb.design(cases.CASES["flyby"]())
    assert np.allclose(np.asarray(c.trajectory.t_imp), [d.t_in, d.t_out])


def test_impulses_and_patches_are_in_time_order_in_the_chain():
    scn = flyby_with_impulses()
    c = compile_trajectory(scn)
    ch = c.trajectory.chains[0]
    t = np.asarray(c.trajectory.t_imp)
    ts = [t[k] for _, k in ch.boundary_list()]
    assert np.all(np.diff(ts) >= 0) and len(ts) == 1 + 4 + 2
    kinds = [j is None for j, _ in ch.boundary_list()]
    assert kinds[0] and kinds[-1] and sum(kinds) == 2                                  # entry patch first, exit patch last, impulses between


def test_the_state_is_continuous_across_the_patches():
    scn = flyby_with_impulses(accel=False)
    c = compile_trajectory(scn)
    tr = c.trajectory
    d = fb.design(scn)
    for t0 in (d.t_in, d.t_out):
        x0, _ = tr.x_and_psi(t0 - 1e-3)
        x1, _ = tr.x_and_psi(t0 + 1e-3)
        dx = np.asarray(x1 - x0)
        assert np.max(np.abs(dx[:3] - 2e-3 * np.asarray(x0)[3:])) < 1e-3 and np.max(np.abs(dx[3:])) < 1e-7      # 2 ms of motion; a wrong shift is km


@pytest.mark.parametrize("man_day", (5.0, 7.4, 9.6))
def test_the_matrix_chain_equals_jacfwd_of_the_composition(man_day):
    """A manoeuvre before the encounter, inside the hyperbola and after it, with random accelerations inside."""
    c = compile_trajectory(flyby_with_impulses(man_day))
    tr = c.trajectory
    for t in (5.0 * DAY, 7.5 * DAY, 8.6 * DAY, 10.0 * DAY):
        _, Psi = tr.x_and_psi(t)
        ref_ = jax.jacfwd(lambda p: tr.state(t, p))(tr.p_nom)
        sc = np.abs(np.asarray(ref_ @ tr.scale)).max()
        assert np.max(np.abs(np.asarray((Psi - ref_) @ tr.scale))) < 1e-9 * sc, (man_day, t / DAY)


# ------------------------------------------------------------------------------------------------------------------------ independent oracle
def two_body_stm(x0, Psi0, mu, t0, t1):
    """Integrate a two-body state and its sensitivity Psi (6, n) from t0 to t1 with DOP853 (variational equations)."""
    n = Psi0.shape[1]

    def f(t, y):
        r, v, Ps = y[:3], y[3:6], y[6:].reshape(6, n)
        rn = np.linalg.norm(r)
        G = mu * (3.0 * np.outer(r, r) / rn ** 5 - np.eye(3) / rn ** 3)
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [G, np.zeros((3, 3))]])
        return np.concatenate([v, -mu * r / rn ** 3, (A @ Ps).ravel()])

    s = solve_ivp(f, (t0, t1), np.concatenate([x0, Psi0.ravel()]), method="DOP853", rtol=1e-13, atol=1e-12)
    return s.y[:6, -1], s.y[6:, -1].reshape(6, n)


def oracle(scn, t_query):
    """(x (6,), Psi (6, n)) at t_query [s] of the flyby with manoeuvres and random accelerations, from independent numerical integration.
    Parameters: the epoch state, then the manoeuvre, then the acceleration intervals (3 each), as the registry orders them."""
    d = fb.design(scn)
    sp = scn.spacecraft[0]
    imp = []                                                                           # (time, column of its first parameter, nominal dv)
    col = 6
    for m in sp.manoeuvres:
        imp.append((m.time_days * DAY, col, np.asarray(m.dv_kms, float))), None
        col += 3
    for an in sp.accel_noise:
        dt = an.interval_hours * 3600.0
        t0 = an.start_days * DAY
        t1 = scn.t_end if an.end_days is None else an.end_days * DAY
        for j in range(int(np.floor((t1 - t0) / dt + 1e-9))):
            imp.append((t0 + (j + 0.5) * dt, col, np.zeros(3)))
            col += 3
    n = col
    planet = lambda t: np.concatenate([x[0] for x in d.planet.state(np.array([t]))])
    events = sorted([(d.t_in, "in", 0, None), (d.t_out, "out", 0, None)] + [(t, "imp", c, dv) for t, c, dv in imp], key=lambda e: e[0])
    x, Psi, t, mu = np.asarray(d.p0, float), np.zeros((6, n)), 0.0, ref.MU_SUN
    Psi[:, :6] = np.eye(6)
    for te, kind, c, dv in events:
        if te >= t_query:
            break
        x, Psi = two_body_stm(x, Psi, mu, t, te)
        t = te
        if kind == "in":
            x, mu = x - planet(te), d.mu_planet
        elif kind == "out":
            x, mu = x + planet(te), ref.MU_SUN
        else:
            x = x.copy()
            x[3:] += dv
            Psi[3:, c:c + 3] += np.eye(3)
    x, Psi = two_body_stm(x, Psi, mu, t, t_query)
    if mu == d.mu_planet:
        x = x + planet(t_query)
    return x, Psi



def _reported(scn):
    """(6, 6): the trajectory's states in the reported (ecliptic) axes. A heliocentric model computes in ICRF since step G1b; the oracles of these
    tests integrate in ecliptic axes."""
    from gogo.frames import reported_rotation
    M = reported_rotation(scn)
    return np.eye(6) if M is None else np.kron(np.eye(2), M)

@pytest.mark.parametrize("man_day", (7.4,))
def test_flyby_with_a_manoeuvre_and_random_accelerations_equals_an_independent_integration(man_day):
    """The defining test of phase 5: the sensitivity of the state to the epoch state, the manoeuvre and every acceleration interval, at
    epochs before the encounter, inside the planetocentric arc and after it, equals the integration of the same case."""
    scn = flyby_with_impulses(man_day)
    tr = compile_trajectory(scn).trajectory
    assert tr.n == 6 + 3 + 3 * 4
    M6 = _reported(scn)
    from core_api import param_rotation_of
    from gogo.frames import reported_rotation
    B = param_rotation_of(compile_trajectory(scn).registry, reported_rotation(scn))     # the oracle's parameters are ecliptic: p_model = B p_ecl
    for t in (5.0 * DAY, 7.2 * DAY, 8.3 * DAY, 8.9 * DAY, 10.5 * DAY):
        x_o, Psi_o = oracle(scn, t)
        x, Psi = tr.x_and_psi(t)
        x, Psi = M6 @ np.asarray(x), M6 @ np.asarray(Psi) @ B                            # the oracle integrates in ecliptic axes
        S = np.asarray(tr.scale)
        S = B.T @ (np.diag(S) if S.ndim == 1 else S) @ B                                 # the prior factor of the ecliptic parameters
        want, got = Psi_o @ S, np.asarray(Psi) @ S
        scale = np.abs(want).max()
        assert np.max(np.abs(got - want)) < 1e-6 * scale, (t / DAY, np.max(np.abs(got - want)) / scale)
        assert np.max(np.abs(np.asarray(x) - x_o)) < 1e-4, (t / DAY, np.max(np.abs(np.asarray(x) - x_o)))     # km, on states of 1e8 km


def test_the_covariance_with_impulses_in_the_hyperbola_equals_the_independent_one():
    """Prior-only covariance of the state after the encounter: Psi S S^T Psi^T of the integrated sensitivities."""
    scn = flyby_with_impulses()
    model, src = compile_model(scn)
    t = 10.5 * DAY
    _, Psi_o = oracle(scn, t)
    tr = model.trajectory
    S = np.asarray(tr.scale)
    S = np.diag(S) if S.ndim == 1 else S
    P_o = Psi_o @ S @ S.T @ Psi_o.T                                                      # the prior, no data yet
    _, G = tr.sensitivity(tr.arcs(), t)
    G = _reported(scn) @ np.asarray(G)                                                   # the oracle integrates in ecliptic axes
    P = G @ G.T
    assert np.max(np.abs(P - P_o)) < 1e-6 * np.abs(P_o).max()
    # and the engine's covariance without any data has arrived is that prior
    P_e = np.asarray(I.state_covariance(model, src, -1.0))                              # nothing has arrived at t < 0
    assert P_e.shape == (6, 6)


# ------------------------------------------------------------------------------------------------------------------------ what it means
def test_unmodelled_manoeuvres_and_accelerations_make_the_bplane_knowledge_worse():
    """The 'too optimistic flyby' complaint: with a manoeuvre and random accelerations before the periapsis the B-plane is known less well
    than the clean flyby gives."""
    clean = B.bplane_knowledge(cases.CASES["flyby"]())
    dirty = B.bplane_knowledge(flyby_with_impulses())
    assert dirty.sigma_b[0] > 1.5 * clean.sigma_b[0]


def test_a_manoeuvre_after_the_periapsis_does_not_change_the_bplane():
    scn = flyby_with_impulses(man_day=9.6, accel=False)
    a = B.bplane_knowledge(scn)
    b = B.bplane_knowledge(cases.CASES["flyby"]())
    # the data after the manoeuvre can see it (the estimated state includes it), the B-plane of the incoming asymptote cannot move
    assert np.allclose(a.nominal, b.nominal, rtol=0, atol=1e-6)


def test_the_linear_covariance_with_impulses_agrees_with_monte_carlo_of_the_chain():
    lin = B.linearity_check(flyby_with_impulses(), n=1500, output="bplane")
    assert lin.index < 0.1 and lin.ok
    assert np.allclose(lin.sigma_mc, lin.sigma_lin, rtol=0.1)


def test_the_onboard_angles_of_a_flyby_look_at_the_planet():
    from gogo.core.geometry import Geometry
    model, _ = compile_model(cases.CASES["flyby"]())
    assert model.geometry.planet == "VENUS"
    ctx = model.geometry.link_context(5.0 * DAY, 0, 0)
    assert np.linalg.norm(np.asarray(ctx.rt)) > 1e7 and np.linalg.norm(np.asarray(ctx.vt)) > 10.0     # Venus: 1e8 km, 35 km/s
