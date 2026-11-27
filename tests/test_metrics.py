"""Covariance views (RTN position and velocity, correlations, principal axes, Kepler elements) and priors in elements."""
import numpy as np
import pytest
import jax.numpy as jnp
from dataclasses import replace

from gogo import scenario as sc, reference as ref, metrics as mt
from core_api import eng
from test_orbiter import scenario
from states import sky, Scenario

MU = ref.MU_EARTH


def state(a=70000.0, e=0.3, inc=15.0, om_node=0.4, om=0.9, M=1.3):
    r, v = ref.state_from_elements(a, e, np.radians(inc), om_node, om, M, MU)
    return np.concatenate([r, v])


def random_cov(seed=0):
    A = np.random.default_rng(seed).normal(size=(6, 6))
    return A @ A.T * np.diag([1, 1, 1, 1e-6, 1e-6, 1e-6]).__mul__(1.0)


def test_rtn_rotation_is_orthonormal_and_batched():
    x = np.stack([state(M=m) for m in (0.2, 1.0, 2.5)])
    Q = mt.rtn_rotation(x)
    assert Q.shape == (3, 3, 3)
    assert np.allclose(Q @ np.swapaxes(Q, -1, -2), np.eye(3), atol=1e-13)
    assert np.allclose(Q[:, 0], x[:, :3] / np.linalg.norm(x[:, :3], axis=1, keepdims=True))
    assert (np.einsum("ij,ij->i", Q[:, 1], x[:, 3:]) > 0).all() and np.allclose(np.einsum("ij,ij->i", Q[:, 2], x[:, 3:]), 0, atol=1e-9)


def test_to_rtn_preserves_traces_and_correlation_is_valid():
    P, x = random_cov(1), state()
    Pr = mt.to_rtn(P, x)
    assert np.trace(Pr[:3, :3]) == pytest.approx(np.trace(P[:3, :3]), rel=1e-12)
    assert np.trace(Pr[3:, 3:]) == pytest.approx(np.trace(P[3:, 3:]), rel=1e-12)
    C = mt.correlation(Pr)
    assert np.allclose(np.diag(C), 1.0) and np.allclose(C, C.T) and np.abs(C).max() <= 1 + 1e-12


def test_principal_axes_reconstruct_the_covariance():
    P, x = random_cov(2), state()
    pa = mt.principal_axes(P, x)
    V, s = pa["axes"], pa["sigma"]
    assert (np.diff(s) <= 0).all() and np.allclose(V.T @ V, np.eye(3), atol=1e-12)
    assert np.allclose(V @ np.diag(s ** 2) @ V.T, P[:3, :3], rtol=1e-10, atol=1e-12 * np.abs(P).max())
    assert np.allclose(pa["axes_rtn"], mt.rtn_rotation(x) @ V)
    pv = mt.principal_axes(P, x, "velocity")
    assert np.allclose(pv["sigma"] ** 2, np.sort(np.linalg.eigvalsh(P[3:, 3:]))[::-1])


@pytest.mark.parametrize("kind", mt.KINDS)
def test_elements_roundtrip_and_jacobian(kind):
    x = state()
    el = mt.elements(x, MU, "classical")
    assert np.allclose(el, [70000.0, 0.3, np.radians(15), 0.4, 0.9, 1.3], rtol=1e-12, atol=1e-12)
    E = mt.elements_jacobian(x, MU, kind)
    for j in range(6):                                           # finite differences, central
        h = 1e-3 * (1.0 if j < 3 else 1e-3)
        d = np.zeros(6)
        d[j] = h
        fd = (mt.elements(x + d, MU, kind) - mt.elements(x - d, MU, kind)) / (2 * h)
        assert np.allclose(E[:, j], fd, rtol=1e-5, atol=1e-5 * np.abs(E[:, j]).max())


def test_elements_survive_zero_argument_of_perigee_and_node():
    x = state(om_node=0.0, om=0.0)                               # the orbiter of the notebooks: Omega = omega = 0
    E = mt.elements_jacobian(x, MU, "classical")
    assert np.isfinite(E).all()
    assert mt.elements(x, MU)[4] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("kind", mt.KINDS)
def test_state_covariance_from_elements_roundtrip(kind):
    x = state()
    sig = np.array([1.0, 1e-5, 1e-6, 1e-6, 2e-6, 3e-6])
    P = mt.state_covariance_from_elements(x, MU, sigma=sig, kind=kind)
    _, C = mt.element_covariance(P, x, MU, kind)
    assert np.allclose(C / np.outer(sig, sig), np.eye(6), atol=1e-8)


def test_prior_in_elements_reaches_the_engine_and_matches_the_reference():
    sig_deg = (5.0, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3)               # km, -, deg, deg, deg, deg
    scn = scenario()
    scn = replace(scn, spacecraft=(scn.spacecraft[0].with_prior(prior_elements_sigma=sig_deg),))
    model = sc.build_model(scn)
    S = np.asarray(model.prior_sigma)
    assert S.shape == (6, 6)
    # at t = 0 no pass has happened: the state covariance is the prior, i.e. the elements have the requested sigmas
    c = sc.state_covariance(scn, 0.0)
    _, C = mt.element_covariance(c.P, c.x, MU)
    want = np.array([5.0, 1e-4] + [np.radians(1e-3)] * 4)
    assert np.allclose(np.sqrt(np.diag(C)), want, rtol=1e-7)
    # the prior is correlated in the state, so the engine and the reference must agree with it
    t = scn.t_end
    los, sky = sc.knowledge(scn, t)
    rlos, rsky = sc.knowledge(scn, t, engine="reference")
    assert sky == pytest.approx(rsky, rel=1e-3) and los == pytest.approx(rlos, rel=1e-2)


def test_full_prior_covariance_equals_per_axis_sigmas():
    scn = scenario()
    sp = scn.spacecraft[0]
    P0 = np.diag([sp.prior_sigma[0] ** 2] * 3 + [sp.prior_sigma[1] ** 2] * 3)
    scn2 = replace(scn, spacecraft=(sp.with_prior(prior_covariance=tuple(map(tuple, P0))),))
    a, b = sc.knowledge_rtn(scn, scn.t_end), sc.knowledge_rtn(scn2, scn.t_end)
    assert np.allclose(a, b, rtol=1e-9)


def test_elements_prior_needs_a_gravitational_parameter():
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky(prior_sigma=None), prior_elements_sigma=(1, 1, 1, 1, 1, 1)),))
    with pytest.raises(ValueError):
        sc.build_model(s)


def test_evolution_covariance_matches_pointwise_and_the_rtn_sigmas():
    scn = scenario()
    ev = sc.evolution(scn, grid_hours=12.0, covariance=True)
    cov = ev.covariance()
    assert cov.P.shape == (len(ev.t), 6, 6) and cov.x.shape == (len(ev.t), 6)
    assert np.allclose(cov.sigmas()[:, :3], ev.sigma_rtn, rtol=1e-9)
    for i in (3, len(ev.t) - 1):
        one = sc.state_covariance(scn, ev.t[i])
        assert np.allclose(one.P, cov.P[i], rtol=1e-8, atol=1e-14)
    v, C, s = cov.elements()
    assert v.shape == (len(ev.t), 6) and C.shape == (len(ev.t), 6, 6) and np.isfinite(s).all()
    with pytest.raises(ValueError):
        sc.evolution(scn, grid_hours=12.0).covariance()


def test_table_renders_for_one_epoch():
    txt = sc.state_covariance(scenario(), 10 * 86400.0).table()
    assert "principal axes" in txt and "Omega" in txt and "correlations (RTN)" in txt
