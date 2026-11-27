"""Phase 8d: the studies as methods of `Scenario`, written in the interface (durations with units, times as durations or epochs). Each method returns the named
result of `gogo.results` (or the study object) holding exactly the numbers of the function it wraps."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Prior, Pass, from_legacy
from gogo import analysis as an, flyby as F, optimize as op, results as R
from gogo.units import days, hours, seconds
from golden import cases

STATE = (4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0)


@pytest.fixture(scope="module")
def scn():
    stations = (Station("madrid", lat_deg=40.4, lon_deg=-4.25), Station("canberra", lat_deg=-35.4, lon_deg=149.0))
    sources = tuple(Pass(name=f"{s.name}", observable="doppler+range", station=s.name, length=hours(3), elevation_mask_deg=10.0,
                         doppler_sigma_kms=1e-7, range_sigma_km=1e-3, sample=seconds(60), doppler_bias_sigma_kms=1e-6) for s in stations)
    return Scenario(trajectories={"probe": Trajectory(Arc("cruise", Kepler(central="sun", origin="earth", cartesian=STATE, axes="equatorial")),
                                                      prior=Prior(position_km=1e3, velocity_kms=1e-3))},
                    stations=stations, sources=sources, start="2030-01-01T00:00:00", duration=days(5))


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_dropouts_equal_the_function_and_take_times_with_units(scn):
    s = scn.dropouts(at=days(4), p_available=None)
    ref = an.dropout_study(scn.lowered(), 4 * 86400.0, "total", None)
    assert np.array_equal(s.single, ref.single) and np.array_equal(s.pair_sigma, ref.pair_sigma) and s.t == 4 * 86400.0
    same = scn.dropouts(at="2030-01-05T00:00:00", p_available=None)                          # an epoch is the same time
    assert same.t == s.t and np.array_equal(same.single, s.single)
    with pytest.raises(ValueError, match="is a time"):
        scn.dropouts(at=4.0)
    assert isinstance(s.plot(), plt.Figure)


def test_gradient_noise_scaling_and_window_sweep_return_named_results(scn):
    g = scn.gradient(at=days(4))
    d = an.schedule_gradients(scn.lowered(), 4 * 86400.0, "total")
    assert isinstance(g, R.Gradients) and np.array_equal(g.weight, d["weight"]) and g.at == 4 * 86400.0
    n = scn.noise_scaling((0.5, 1.0, 2.0))
    assert isinstance(n, R.NoiseScaling) and np.array_equal(n.values, an.noise_scaling(scn.lowered(), (0.5, 1.0, 2.0), scn.duration.s)[0]) and n.at == scn.duration.s
    w = scn.window_sweep([hours(1), hours(2), hours(3)], [hours(-1), hours(0), hours(1)])
    assert isinstance(w, R.WindowSweep) and np.array_equal(w.durations_h, [1.0, 2.0, 3.0]) and w.values.shape == (3, 3)
    with pytest.raises(ValueError, match="duration with a unit"):
        scn.window_sweep([1.0, 2.0], [hours(0)])


def test_optimise_takes_a_budget_with_a_unit(scn):
    o = scn.optimise(budget=hours(8), maxiter=10)
    assert isinstance(o, op.ScheduleOptimum) and abs(o.budget_h - 8.0) < 1e-9
    with pytest.raises(ValueError, match="duration with a unit"):
        scn.optimise(budget=8.0)


def test_the_flyby_studies_are_methods_too():
    fl = from_legacy(cases.CASES["flyby"]())
    b = fl.bplane()
    assert isinstance(b, F.BPlaneKnowledge) and np.array_equal(b.cov, F.bplane_knowledge(fl.lowered()).cov)
    assert fl.bplane_evolution(grid=hours(24)).cov.shape[0] > 2
    a = fl.amplification()
    assert np.array_equal(a.phi, F.amplification(fl.lowered()).phi)
    lin = fl.linearity_check(samples=200)
    assert lin.n == 200 and isinstance(lin, F.Linearity)


def test_the_interface_reference_is_up_to_date():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "tools" / "gen_interface_reference.py"), "--check"], cwd=root)
    assert r.returncode == 0, "run: python tools/gen_interface_reference.py"
