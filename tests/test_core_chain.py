"""Redesign phase 8b-2: a chain written out in the interface (`Arc`, `Patch`, `Planetocentric`) compiles in the core engine.

Held to: the designed `Flyby` (the explicit chain of the same flyby gives its covariance and B-plane), an independent DOP853 integration of
chains the design cannot make (a gravity-assist sequence of two planets, impulses and random accelerations in both frames), and the error
messages of a chain that is not one."""
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import gogo
from gogo import (Arc, Impulse, Kepler, Patch, Planetocentric, Trajectory, AccelNoise, days, hours, seconds, from_legacy)
from gogo import flyby as fb, reference as ref
from gogo.core import bplane as B
from gogo.core.compile import Patches, compile_trajectory
from golden import cases

DAY = 86400.0


# ---------------------------------------------------------------------------------------------------------------- the cases
def designed():
    """(interface scenario with the `Flyby` element, design) of the golden flyby."""
    legacy = cases.CASES["flyby"]()
    return from_legacy(legacy), fb.design(legacy), legacy


def explicit(isc, d, legacy, extra=(), noise=None, second_planet=None):
    """The same flyby written out: heliocentric arc, patch, planetocentric arc, patch, heliocentric arc, plus `extra` elements spliced in by
    (time, element) order. `second_planet`: (planet, t_enter, t_leave) adds a second encounter (nonsensical geometry, valid mathematics)."""
    name = next(iter(isc.trajectories))
    tr = isc.trajectories[name]
    lam = legacy.flyby.lam0_deg
    seq = [(None, Arc("in", Kepler(central="sun", origin="sun", cartesian=tuple(float(x) for x in d.p0), axes="ecliptic"))),
           (d.t_in, Patch("enter", at=seconds(d.t_in))), (None, Arc("flyby", Planetocentric(planet=legacy.flyby.planet, lam0_deg=lam))),
           (d.t_out, Patch("leave", at=seconds(d.t_out))), (None, Arc("out", Kepler(central="sun")))]
    if second_planet is not None:
        pl, t0, t1 = second_planet
        seq += [(t0, Patch("enter2", at=seconds(t0))), (None, Arc("second", Planetocentric(planet=pl))), (t1, Patch("leave2", at=seconds(t1))),
                (None, Arc("out2", Kepler(central="sun")))]
    return replace(isc, trajectories={name: Trajectory(*splice(seq, extra), prior=tr.prior, noise=tr.noise if noise is None else noise)})


def splice(seq, extra):
    """Put impulses (given with their time in seconds) at their place among arcs and patches, splitting the arc they fall in."""
    out, cur = [], None
    arcs = [e for _, e in seq if isinstance(e, Arc)]
    bounds = sorted([(t, e) for t, e in seq if t is not None] + [(t, e) for t, e in extra], key=lambda x: x[0])
    kinds = [type(a.dynamics) for a in arcs]
    out = [arcs[0]]
    k = 0
    for t, e in bounds:
        if isinstance(e, Patch):
            k += 1
            out += [e, arcs[k]]
        else:
            dyn = out[-1].dynamics
            nxt = Arc(f"{out[-1].name}_{e.name}", Kepler(central="sun") if isinstance(dyn, Kepler) else Planetocentric(planet=dyn.planet, lam0_deg=dyn.lam0_deg))
            out += [e, nxt]
    return out


def impulse(name, t_s, frame="ecliptic"):
    return (t_s, Impulse(name, at=seconds(t_s), dv_kms=(1e-4, -5e-5, 2e-5), error_kms=2e-5, axes=frame, gain_error=0.01))


# ---------------------------------------------------------------------------------------------------------------- parity with the design
def test_the_explicit_chain_gives_the_covariance_of_the_designed_flyby():
    isc, d, legacy = designed()
    ex = explicit(isc, d, legacy)
    for t in (days(3), days(7), days(10), days(12)):
        a, b = isc.covariance(t).P, ex.covariance(t).P
        assert np.max(np.abs(a - b)) < 1e-8 * np.abs(a).max(), t


def test_the_explicit_chain_gives_the_evolution_of_the_designed_flyby():
    isc, d, legacy = designed()
    a, b = isc.evolution(), explicit(isc, d, legacy).evolution()
    assert a.t.shape == b.t.shape and np.allclose(a.t, b.t, rtol=0, atol=1e-3)
    assert np.max(np.abs(a.sigma_los - b.sigma_los)) < 1e-8 * np.abs(a.sigma_los).max()


def test_the_explicit_chain_gives_the_bplane_of_the_designed_flyby():
    isc, d, legacy = designed()
    a = B.bplane_knowledge(isc.lowered())
    b = B.bplane_knowledge(explicit(isc, d, legacy).lowered())
    assert np.allclose(a.nominal, b.nominal, rtol=0, atol=1e-5)                     # km, km, s
    assert np.max(np.abs(a.cov - b.cov)) < 1e-6 * np.abs(a.cov).max()
    for k in ("S", "T", "R"):
        assert np.allclose(getattr(a, k), getattr(b, k), atol=1e-9)


def test_the_lowering_of_a_chain_keeps_the_patches():
    isc, d, legacy = designed()
    low = explicit(isc, d, legacy).lowered()
    assert low.flyby is None and isinstance(low.chain, Patches)
    assert low.chain.names == ("enter", "leave") and low.chain.into == (True, False)
    assert np.allclose(low.chain.times, [d.t_in, d.t_out])
    assert from_legacy(legacy).lowered().chain is None and isc.lowered().chain is None


# ---------------------------------------------------------------------------------------------------------------- the independent oracle
def two_body_stm(x0, Psi0, mu, t0, t1):
    n = Psi0.shape[1]

    def f(t, y):
        r, v, Ps = y[:3], y[3:6], y[6:].reshape(6, n)
        rn = np.linalg.norm(r)
        G = mu * (3.0 * np.outer(r, r) / rn ** 5 - np.eye(3) / rn ** 3)
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [G, np.zeros((3, 3))]])
        return np.concatenate([v, -mu * r / rn ** 3, (A @ Ps).ravel()])

    s = solve_ivp(f, (t0, t1), np.concatenate([x0, Psi0.ravel()]), method="DOP853", rtol=1e-13, atol=1e-12)
    return s.y[:6, -1], s.y[6:, -1].reshape(6, n)


def chain_oracle(scn, t_query, n_man_params):
    ch, sp = scn.chain, scn.spacecraft[0]
    planets = {pl: fb.planet_orbit(scn, pl, lam)[:2] for pl, lam in zip(ch.planets, ch.lam0_deg)}
    imp, col = [], 6
    for m in sp.manoeuvres:
        imp.append((m.time_days * DAY, col, np.asarray(m.dv_kms, float)))
        col += n_man_params
    for an in sp.accel_noise:
        dt = an.interval_hours * 3600.0
        t0 = an.start_days * DAY
        t1 = scn.t_end if an.end_days is None else an.end_days * DAY
        for j in range(int(np.floor((t1 - t0) / dt + 1e-9))):
            imp.append((t0 + (j + 0.5) * dt, col, np.zeros(3)))
            col += 3
    n = col
    pstate = lambda pl, t: np.concatenate([x[0] for x in planets[pl][0].state(np.array([t]))])
    events = [(t, "in" if into else "out", 0, None, pl) for t, into, pl in zip(ch.times, ch.into, ch.planets)]
    events = sorted(events + [(t, "imp", c, dv, None) for t, c, dv in imp], key=lambda e: e[0])
    from gogo.frames import reported_rotation
    M = reported_rotation(scn)                                                          # the model's epoch state is ICRF; this oracle is ecliptic
    x0 = np.asarray(compile_trajectory(scn).trajectory.p_nom, float)[:6]
    x0 = x0 if M is None else np.concatenate([M @ x0[:3], M @ x0[3:]])
    x, Psi, t, mu, cur = x0, np.zeros((6, n)), 0.0, ref.MU_SUN, None
    Psi[:, :6] = np.eye(6)
    for te, kind, c, dv, pl in events:
        if te >= t_query:
            break
        x, Psi = two_body_stm(x, Psi, mu, t, te)
        t = te
        if kind == "in":
            x, mu, cur = x - pstate(pl, te), planets[pl][1], pl
        elif kind == "out":
            x, mu, cur = x + pstate(cur, te), ref.MU_SUN, None
        else:
            x = x.copy()
            x[3:] += dv
            Psi[3:, c:c + 3] += np.eye(3)
    x, Psi = two_body_stm(x, Psi, mu, t, t_query)
    if cur is not None:
        x = x + pstate(cur, t_query)
    return x, Psi


def check_against_oracle(iscn, times, tol=1e-6):
    low = iscn.lowered()
    tr = compile_trajectory(low).trajectory
    npar_man = 3                                                                        # the execution error per axis
    S = np.asarray(tr.scale)
    S = np.diag(S) if S.ndim == 1 else S
    from gogo.frames import reported_rotation
    from core_api import param_rotation_of
    M = reported_rotation(low)
    M6 = np.eye(6) if M is None else np.kron(np.eye(2), M)                               # the oracle integrates in ecliptic axes (the model: ICRF)
    B = param_rotation_of(compile_trajectory(low).registry, M)                           # its parameters are ecliptic too: p_model = B p_ecl
    S_e = B.T @ S @ B                                                                    # the prior factor of the ecliptic parameters
    for t in times:
        x_o, Psi_o = chain_oracle(low, t, npar_man)
        assert Psi_o.shape[1] == tr.n, (Psi_o.shape, tr.n)
        x, Psi = tr.x_and_psi(t)
        x, Psi = M6 @ np.asarray(x), M6 @ np.asarray(Psi) @ B
        want, got = Psi_o @ S_e, np.asarray(Psi) @ S_e
        assert np.max(np.abs(got - want)) < tol * np.abs(want).max(), (t / DAY, np.max(np.abs(got - want)) / np.abs(want).max())
        assert np.max(np.abs(np.asarray(x) - x_o)) < 1e-4, (t / DAY, np.max(np.abs(np.asarray(x) - x_o)))


def test_impulses_in_the_heliocentric_and_the_planetocentric_arc_equal_an_independent_integration():
    isc, d, legacy = designed()
    ex = explicit(isc, d, legacy, extra=[impulse("before", 5.0 * DAY), impulse("inside", 7.4 * DAY), impulse("after", 9.6 * DAY)],
                  noise=(AccelNoise(sigma_kms2=1e-10, interval=hours(12), start=days(7), end=days(9)),))
    check_against_oracle(ex, (5.5 * DAY, 7.2 * DAY, 7.6 * DAY, 8.3 * DAY, 8.9 * DAY, 10.5 * DAY))


def test_a_sequence_of_two_planets_equals_an_independent_integration():
    isc, d, legacy = designed()
    t_end = legacy.t_end
    t0, t1 = d.t_out + 0.30 * (t_end - d.t_out), d.t_out + 0.45 * (t_end - d.t_out)
    ex = explicit(isc, d, legacy, extra=[impulse("between", d.t_out + 0.1 * (t_end - d.t_out)), impulse("mid", 0.5 * (t0 + t1))],
                  second_planet=("mars", t0, t1))
    low = ex.lowered()
    assert low.chain.planets == ("venus", "venus", "mars", "mars") and low.chain.into == (True, False, True, False)
    check_against_oracle(ex, (7.0 * DAY, d.t_out + 0.2 * (t_end - d.t_out), 0.5 * (t0 + t1) + 1000.0, t1 + 0.1 * (t_end - t1), t_end - 1.0))


def test_the_state_is_continuous_across_every_patch():
    isc, d, legacy = designed()
    t_end = legacy.t_end
    t0, t1 = d.t_out + 0.30 * (t_end - d.t_out), d.t_out + 0.45 * (t_end - d.t_out)
    tr = compile_trajectory(explicit(isc, d, legacy, second_planet=("mars", t0, t1)).lowered()).trajectory
    for t in (d.t_in, d.t_out, t0, t1):
        x0, _ = tr.x_and_psi(t - 1e-3)
        x1, _ = tr.x_and_psi(t + 1e-3)
        dx = np.asarray(x1 - x0)
        assert np.max(np.abs(dx[:3] - 2e-3 * np.asarray(x0)[3:])) < 1e-3 and np.max(np.abs(dx[3:])) < 1e-7


def test_the_covariance_with_the_second_encounter_runs_and_is_symmetric_positive():
    isc, d, legacy = designed()
    t_end = legacy.t_end
    ex = explicit(isc, d, legacy, second_planet=("mars", d.t_out + 0.3 * (t_end - d.t_out), d.t_out + 0.45 * (t_end - d.t_out)))
    P = ex.covariance(days(12)).P
    assert np.allclose(P, P.T, rtol=1e-9, atol=0) and np.all(np.linalg.eigvalsh(P) > 0)


# ---------------------------------------------------------------------------------------------------------------- what is refused
def _traj(*els):
    return Trajectory(*els, prior=gogo.Prior(position_km=1000.0, velocity_kms=1e-3))


SUN = dict(central="sun", origin="sun", cartesian=(1.5e8, 0, 0, 0, 30.0, 0), axes="ecliptic")


def test_a_patch_joins_a_heliocentric_and_a_planetocentric_arc():
    with pytest.raises(ValueError, match="joins a heliocentric arc"):
        _traj(Arc("a", Kepler(**SUN)), Patch("p", at=days(1)), Arc("b", Kepler(central="sun")))
    with pytest.raises(ValueError, match="joins a heliocentric arc"):
        _traj(Arc("a", Kepler(**SUN)), Patch("p", at=days(1)), Arc("b", Planetocentric(planet="venus")), Patch("q", at=days(2)), Arc("c", Planetocentric(planet="mars")))


def test_an_impulse_does_not_change_the_central_body():
    with pytest.raises(ValueError, match="different motion"):
        _traj(Arc("a", Kepler(**SUN)), Impulse("i", at=days(1), dv_kms=(0, 0, 0), error_kms=1e-5, axes="ecliptic"), Arc("b", Planetocentric(planet="venus")))


def test_the_first_arc_carries_the_state_and_is_not_planetocentric():
    with pytest.raises(ValueError, match="first arc"):
        _traj(Arc("a", Planetocentric(planet="venus")))
    with pytest.raises(ValueError, match="no state"):
        Planetocentric(planet="venus", cartesian=(1, 2, 3, 4, 5, 6), axes="ecliptic")
    with pytest.raises(ValueError, match="unknown planet"):
        Planetocentric(planet="pluto")


def test_elements_are_in_time_order_and_inside_the_scenario():
    bad = _traj(Arc("a", Kepler(**SUN)), Patch("p", at=days(5)), Arc("b", Planetocentric(planet="venus")), Patch("q", at=days(4)), Arc("c", Kepler(central="sun")))
    isc, d, legacy = designed()
    st = isc.stations
    with pytest.raises(ValueError, match="time order"):
        replace(isc, trajectories={"spacecraft": bad}).lowered()
    late = _traj(Arc("a", Kepler(**SUN)), Patch("p", at=days(500)), Arc("b", Planetocentric(planet="venus")))
    with pytest.raises(ValueError, match="outside the scenario"):
        replace(isc, trajectories={"spacecraft": late}).lowered()


def test_a_bound_orbit_at_an_entry_patch_is_refused_with_the_numbers():
    """A spacecraft that drifts along with Venus (100,000 km away, 0.1 km/s) is bound to it: that is not a flyby."""
    isc, d, legacy = designed()
    po, _, _, _ = fb.planet_orbit(legacy, "venus", legacy.flyby.lam0_deg)
    r, v = (np.asarray(x[0]) for x in po.state(np.array([0.0])))
    x0 = tuple(float(c) for c in np.concatenate([r + [1e5, 0, 0], v + [0, 0.1, 0]]))
    bad = replace(isc, trajectories={"spacecraft": Trajectory(
        Arc("in", Kepler(central="sun", origin="sun", cartesian=x0, axes="ecliptic")), Patch("enter", at=seconds(10.0)),
        Arc("flyby", Planetocentric(planet="venus", lam0_deg=legacy.flyby.lam0_deg)), prior=isc.trajectories["spacecraft"].prior)})
    with pytest.raises(ValueError, match=r"patch 'enter'.*bound to it.*escape speed"):
        compile_trajectory(bad.lowered())
