"""Redesign phase 1: the parameter registry and the trajectory chain of `gogo.core`.

Held to three references: the legacy engine (state and sensitivity of the same scenarios), `jax.jacfwd` of the whole composition (the matrix
chain must equal the derivative of the function it chains), and an independent DOP853 integration (finite differences of the exact flow)."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from scipy.integrate import solve_ivp

from gogo import reference as ref
from gogo.core import params as P, trajectory as T
from gogo.core.compile import compile_trajectory
from core_api import E
from golden import cases

DAY = 86400.0
CLOSED = ("cruise", "cruise_events", "kepler", "shared_bias", "geo", "geo_j2", "formation")


def col_err(a, b):
    """Largest error of the columns of a against b, each relative to the largest entry of its column of b."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b).max(axis=0) / np.maximum(np.abs(b).max(axis=0), 1e-300)))


def vec_err(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(np.abs(b), 1e-9 * np.abs(b).max())))


# ------------------------------------------------------------------------------------------------------------------------ registry
def test_registry_layout_names_slices_and_the_prior_map():
    reg = P.Registry([P.Param("a.state", np.arange(6.0), [1, 1, 1, 2, 2, 2], labels=P.STATE_LABELS),
                      P.Param("dv", [1e-3, 0, 0], 0.5 * np.eye(3), kind="impulse")])
    assert reg.n == 9 and reg.slice_of("dv") == slice(6, 9) and reg.slices["a.state"] == slice(0, 6)
    assert reg.names[:2] == ("x", "y") and reg.names[6] == "dv[0]"
    assert not reg.scale.ndim == 1                                          # a full block makes the factor a matrix
    S = reg.S
    assert S.shape == (9, 9) and np.allclose(np.diag(S)[:6], [1, 1, 1, 2, 2, 2]) and np.allclose(S[6:, 6:], 0.5 * np.eye(3))
    assert np.allclose(reg.prior_covariance[6:, 6:], 0.25 * np.eye(3))
    q = np.linspace(-1, 1, 9)
    p = reg.physical(q)
    assert np.allclose(p, reg.p_nom + S @ q) and np.allclose(reg.normalised(p), q)
    assert "impulse" in reg.describe()


def test_registry_vector_scale_when_every_block_is_diagonal_and_errors():
    reg = P.Registry([P.Param("a", np.zeros(2), [1.0, 2.0]), P.Param("b", np.zeros(1), [3.0])])
    assert reg.scale.shape == (3,) and np.allclose(reg.scale, [1, 2, 3])
    with pytest.raises(ValueError, match="two parameters named"):
        reg.add(P.Param("a", [0.0], [1.0]))
    with pytest.raises(KeyError, match="no parameter named"):
        reg.slice_of("zzz")
    with pytest.raises(ValueError, match="prior factor"):
        P.Param("c", np.zeros(3), np.ones(2))
    with pytest.raises(ValueError, match="negative sigma"):
        P.Param("c", np.zeros(2), [1.0, -1.0])
    with pytest.raises(ValueError, match="kind"):
        P.Param("c", [0.0], [1.0], kind="nonsense")
    with pytest.raises(ValueError, match="labels"):
        P.Param("c", np.zeros(2), [1.0, 1.0], labels=["only one"])


# ------------------------------------------------------------------------------------------------------------------------ chain rule
@pytest.mark.parametrize("name", ["kepler", "geo_j2", "formation"])
def test_matrix_chain_equals_jacfwd_of_the_composition(name):
    traj = compile_trajectory(cases.CASES[name]()).trajectory
    for t in (0.3 * DAY, 3.1 * DAY):
        _, Psi = traj.x_and_psi(t)
        J = jax.jacfwd(traj.state, argnums=1)(t, traj.p_nom)
        assert col_err(Psi, J) < 1e-9


def test_impulse_chain_with_several_impulses_and_two_bodies_equals_jacfwd():
    seg = T.Kepler(ref.MU_EARTH, 24)
    x0a = np.array([7000.0, 0, 0, 0, 7.5, 1.0])
    x0b = np.array([0, 8000.0, 100.0, -7.0, 0, 1.0])
    p = np.concatenate([x0a, x0b, [1e-3, 0, 0], [0, 2e-3, 0], [0, 0, -1e-3]])
    t_imp = np.array([0.5 * DAY, 1.5 * DAY, 1.0 * DAY])                    # impulses 0 and 1 of body a, impulse 2 of body b
    traj = T.Trajectory(p, np.ones(p.size), t_imp, [T.Chain(seg, 0, ((12, 0), (15, 1))), T.Chain(seg, 6, ((18, 2),))])
    arcs = traj.arcs()
    for t in (0.2 * DAY, 0.5 * DAY, 1.2 * DAY, 2.0 * DAY):
        x, Psi = traj.at(arcs, t)
        # 1e-11: the chain steps through the DBE-P back-end (compiled on its own, step G1), the reference composes `propagate` eagerly;
        # the two round differently by a few float64 spacings (5e-12 seen on the smallest component). Under jit they are identical.
        assert vec_err(x, traj.state(t, traj.p_nom)) < 1e-11
        assert col_err(Psi, jax.jacfwd(traj.state, argnums=1)(t, traj.p_nom)) < 1e-9
    # an impulse changes only the velocity of its own body, from its own time on
    assert np.allclose(traj.state(0.4 * DAY, jnp.asarray(p)), traj.state(0.4 * DAY, jnp.asarray(p).at[12].set(0.0)))
    d = np.asarray(traj.state(0.6 * DAY, jnp.asarray(p)) - traj.state(0.6 * DAY, jnp.asarray(p).at[12].set(0.0)))
    assert np.abs(d[:6]).max() > 0 and np.allclose(d[6:], 0.0)


# ------------------------------------------------------------------------------------------------------------------------ independent oracle
def test_sensitivity_to_the_epoch_state_equals_finite_differences_of_an_independent_integration():
    scn = cases.CASES["kepler"]()
    traj = compile_trajectory(scn).trajectory
    x0, t = np.asarray(traj.p_nom), 4.0 * DAY
    f = lambda y: solve_ivp(lambda s, u: np.concatenate([u[3:], -ref.MU_SUN * u[:3] / np.linalg.norm(u[:3]) ** 3]), (0.0, t), y,
                            method="DOP853", rtol=1e-13, atol=1e-12).y[:, -1]
    h = np.array([10.0, 10.0, 10.0, 1e-5, 1e-5, 1e-5])
    fd = np.stack([(f(x0 + h[j] * np.eye(6)[j]) - f(x0 - h[j] * np.eye(6)[j])) / (2 * h[j]) for j in range(6)], axis=1)
    x, Psi = traj.x_and_psi(t)
    from gogo.core.compile import reported_rotation
    M6 = np.kron(np.eye(2), reported_rotation(scn))       # the independent integration is in ecliptic axes; the model computes in ICRF (G1b)
    x, Psi = M6 @ np.asarray(x), M6 @ np.asarray(Psi)
    assert vec_err(x, f(x0)) < 1e-9
    assert col_err(Psi, fd) < 1e-6


# ------------------------------------------------------------------------------------------------------------------------ pytree, jit, vmap
def test_trajectory_is_a_pytree_and_works_under_jit_and_vmap():
    traj = compile_trajectory(cases.CASES["kepler"]()).trajectory
    leaves, tree = jax.tree_util.tree_flatten(traj)
    again = jax.tree_util.tree_unflatten(tree, leaves)
    assert again.chains == traj.chains and again.n == traj.n == 6

    @jax.jit
    def many(tr, ts):
        arcs = tr.arcs()
        return jax.vmap(lambda t: tr.at(arcs, t))(ts)

    ts = jnp.linspace(0.0, 8 * DAY, 7)
    xs, Ps = many(traj, ts)
    assert xs.shape == (7, 6) and Ps.shape == (7, 6, 6)
    x3, P3 = traj.x_and_psi(ts[3])
    assert vec_err(xs[3], x3) < 1e-12 and col_err(Ps[3], P3) < 1e-12


def test_sensitivity_to_the_normalised_parameters_is_psi_times_the_prior_factor():
    comp = compile_trajectory(cases.CASES["kepler"]())
    traj = comp.trajectory
    x, G = traj.sensitivity(traj.arcs(), 2 * DAY)
    _, Psi = traj.x_and_psi(2 * DAY)
    assert np.allclose(G, Psi @ comp.registry.S, rtol=1e-13, atol=1e-300)


def test_trajectory_rejects_inconsistent_chains():
    seg = T.Cruise()
    with pytest.raises(ValueError, match="beyond the end"):
        T.Trajectory(np.zeros(6), np.ones(6), [1.0], [T.Chain(seg, 0, ((6, 0),))])
    with pytest.raises(ValueError, match="time order"):
        T.Trajectory(np.zeros(12), np.ones(12), [1.0, 2.0], [T.Chain(seg, 0, ((6, 1), (9, 0)))])


# ------------------------------------------------------------------------------------------------------------------------ compile
def test_compile_names_the_parameters_after_the_spacecraft():
    reg = compile_trajectory(cases.CASES["formation"]()).registry
    assert reg.slices == {"spacecraft.state": slice(0, 6), "second.state": slice(6, 12)}
    assert reg.names[0] == "spacecraft.x" and reg.names[11] == "second.vz"
