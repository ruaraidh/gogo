"""The cached arc the chain reads (`gogo.core.arc_cache`): quintic Hermite interpolation of the nodes, the choice of the arc that contains an epoch,
and the grid step. The cache itself is built by didi (`gogo.backends.didi_proximity`) and checked against didi's dense output and an independent
integration in tests/test_proximity.py and tests/test_proximity_arcs.py; gogo has no integrator of its own since step G3."""
import numpy as np
import jax.numpy as jnp

from gogo.core import arc_cache as A


def quintic(t):
    f = 1.0 + 2.0 * t - 0.3 * t ** 2 + 0.01 * t ** 3 - 1e-3 * t ** 4 + 2e-5 * t ** 5
    d1 = 2.0 - 0.6 * t + 0.03 * t ** 2 - 4e-3 * t ** 3 + 1e-4 * t ** 4
    d2 = -0.6 + 0.06 * t - 12e-3 * t ** 2 + 4e-4 * t ** 3
    return f, d1, d2


def test_hermite_basis_reproduces_quintics():
    h = 10.0
    ts = h * np.arange(6)
    f, d1, d2 = (jnp.asarray(x)[:, None] for x in quintic(ts))
    tr = A.Trajectory(jnp.asarray(h), f, d1, d2)
    for t in (0.0, 3.3, 10.0, 27.5, 49.9):
        assert abs(float(A._hermite5(tr, t)[0]) - quintic(t)[0]) < 1e-9 * abs(quintic(t)[0])


def test_arcs_are_chosen_by_their_start_and_padding_is_never_read():
    """Two arcs (the second starts at t = 30 with an offset of 100, as after an impulse) of different lengths: an epoch reads the arc that contains
    it, the state at the instant of the impulse is the one after it, and the padded nodes of the shorter arc are never used."""
    h = 10.0
    ts = h * np.arange(4)                                                          # nodes of each arc, relative to its start
    rows = []
    for off, n in ((0.0, 3), (100.0, 2)):
        f, d1, d2 = (np.asarray(x, float) for x in quintic(ts))
        f = f + off
        for x in (f, d1, d2):
            x[n + 1:] = np.nan                                                     # padding
        rows.append((f, d1, d2))
    Y, dY, d2Y = (jnp.asarray(np.stack([r[k] for r in rows]))[..., None] for k in range(3))
    tr = A.Trajectory(jnp.asarray(h), Y, dY, d2Y, jnp.asarray([0.0, 30.0]))
    for t, want in ((12.5, quintic(12.5)[0]), (29.999, quintic(29.999)[0]), (30.0, 100.0 + quintic(0.0)[0]), (47.0, 100.0 + quintic(17.0)[0])):
        x = A._hermite_arcs(tr, t)
        assert abs(float(x[0]) - want) < 1e-9 * abs(want), t


def test_grid_step_divides_every_interval():
    h = A.grid_step([3 * 86400.0, 4 * 86400.0, 2 * 86400.0], 700.0)
    assert h <= 700.0 and all(abs(x / h - round(x / h)) < 1e-9 for x in (3 * 86400.0, 4 * 86400.0, 2 * 86400.0))


def test_nominal_step_is_the_requested_angle_of_orbital_motion_at_closest_approach():
    mu, r, v = 4e-9, np.array([2.0, 0.0, 0.0]), np.array([0.0, 6e-5, 0.0])
    h = A.nominal_step(r, v, mu, factor=0.02)
    hn = np.linalg.norm(np.cross(r, v))
    e = np.linalg.norm(((v @ v - mu / 2.0) * r - (r @ v) * v) / mu)
    rp = hn ** 2 / mu / (1 + e)
    assert abs(h * hn / rp ** 2 - 0.02) < 1e-12
