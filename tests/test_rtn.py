"""Radial / along-track / cross-track position knowledge."""
import numpy as np
import jax.numpy as jnp

from gogo import scenario as sc, reference as ref
from core_api import eng
from test_orbiter import scenario


def test_axes_are_orthonormal_and_point_the_right_way():
    scn = scenario()
    fm = eng.model_from_scenario(scn)
    for t in (0.0, 5e4, 3e5):
        A = np.asarray(eng.engine.rtn_axes(fm, t))
        assert np.allclose(A @ A.T, np.eye(3), atol=1e-12)
        x = np.asarray(eng.engine.spacecraft_state(fm, t, fm.p_nom))
        assert np.allclose(A[0], x[:3] / np.linalg.norm(x[:3]), atol=1e-12)          # R along the position
        assert A[1] @ x[3:] > 0 and abs(A[2] @ x[3:]) < 1e-9                         # T along the motion, N out of plane


def test_rtn_is_a_rotation_of_the_same_covariance():
    scn = scenario()
    fm, fp = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
    t = 9 * 86400.0
    los, sky = (float(x) for x in eng.knowledge_at(fm, fp, t))
    R, T, N = (float(x) for x in eng.knowledge_rtn_at(fm, fp, t))
    assert abs(R ** 2 + T ** 2 + N ** 2 - (los ** 2 + sky ** 2)) < 1e-9 * (los ** 2 + sky ** 2)     # same trace


def test_engine_matches_reference_and_evolution_matches_pointwise():
    scn = scenario()
    fm, fp = eng.model_from_scenario(scn), eng.passes_from_scenario(scn)
    t = np.array([6 * 86400.0, 10 * 86400.0, 14 * 86400.0])
    _, _, R, T, N = eng.evolution_all(fm, fp, jnp.asarray(t))
    for i, x in enumerate(t):
        p = [float(v) for v in eng.knowledge_rtn_at(fm, fp, x)]
        assert np.allclose([R[i], T[i], N[i]], p, rtol=1e-6)
        r = sc.knowledge_rtn(scn, x, engine="reference")
        assert np.allclose(p, r, rtol=2e-3)


def test_scenario_evolution_carries_rtn_and_matches_the_rss():
    ev = sc.evolution(scenario(), grid_hours=6.0)
    assert ev.sigma_rtn.shape == (len(ev.t), 3)
    assert np.allclose(np.sum(ev.sigma_rtn ** 2, axis=1), ev.sigma_los ** 2 + ev.sigma_sky ** 2, rtol=1e-9)
    assert (ev.sigma_along > 0).all() and ev.sigma_radial[-1] < ev.sigma_radial[0]
