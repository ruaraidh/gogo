"""The public functions run on the core engine (it is the only one; `evolution` and `knowledge` can also be asked for the slow reference solver)."""
import inspect

import numpy as np
import pytest

from gogo import analysis as an, flyby as fb, optimize as op, proximity as X, scenario as sc
from gogo.core import bplane as B, information as I
from gogo.core.compile import compile_model
from golden import cases

DAY = 86400.0
NO_ENGINE_ARGUMENT = [sc.state_covariance, an.dropout_study, an.schedule_gradients, an.noise_scaling, an.window_sweep, op.optimize_schedule,
                      fb.bplane_knowledge, fb.bplane_evolution, fb.amplification, fb.linearity_check]


@pytest.mark.parametrize("fn", NO_ENGINE_ARGUMENT, ids=lambda f: f.__name__)
def test_the_functions_have_no_engine_argument(fn):
    assert "engine" not in inspect.signature(fn).parameters


@pytest.mark.parametrize("fn", [sc.evolution, sc.knowledge, sc.knowledge_rtn], ids=lambda f: f.__name__)
def test_the_scenario_functions_default_to_the_core_and_offer_the_reference_solver(fn):
    assert inspect.signature(fn).parameters["engine"].default == "core"


def test_the_default_evolution_is_the_core_and_agrees_with_the_reference_solver():
    scn = cases.CASES["kepler"]()
    a, b = sc.evolution(scn, grid_hours=12.0), sc.evolution(scn, grid_hours=12.0, engine="core")
    assert np.array_equal(a.sigma_rtn, b.sigma_rtn)
    r = sc.evolution(scn, grid_hours=48.0, engine="reference")
    keep = np.isin(a.t, r.t)
    assert np.allclose(a.sigma_sky[keep][-3:], r.sigma_sky[np.isin(r.t, a.t)][-3:], rtol=1e-3)


def test_physical_covariance_is_the_parameter_covariance_in_the_units_of_the_parameters():
    scn = cases.CASES["kepler_manoeuvre"]()
    model, src = compile_model(scn)
    P = np.asarray(I.physical_covariance(model, src, -1.0))                           # nothing has arrived: the prior
    reg = model.registry
    s = reg.slice_of(f"{scn.spacecraft[0].name}.manoeuvre[0]")
    assert s.stop - s.start == 3
    assert np.allclose(np.sqrt(np.diag(P)[s]), np.sqrt(np.diag(reg.prior_covariance)[s]), rtol=1e-12)
    assert np.sqrt(P[0, 0]) == pytest.approx(scn.spacecraft[0].prior_sigma[0], rel=1e-9)


def test_relative_to_planet_is_the_planetocentric_arc_of_the_design():
    scn = cases.CASES["flyby"]()
    d = fb.design(scn)
    model, _ = compile_model(scn)
    x = B.relative_to_planet(model, np.array([d.t_in, d.t_peri, d.t_out]))
    assert np.allclose(x[0], d.x_in, rtol=1e-8, atol=1e-3)
    assert np.linalg.norm(x[1, :3]) == pytest.approx(d.periapsis_km, rel=1e-8)
