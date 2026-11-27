"""Phase 8c: the named results. They hold exactly the numbers of the analyses they wrap, label them, print a table and draw a figure that follows
the plot conventions (solid line, lighter between passes, samples at the edges of every pass)."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from gogo import analysis as an, results as R, scenario as sc
from gogo.scenario import DAY
from states import Scenario, a_station, a_tracking, sky


@pytest.fixture(scope="module")
def scn():
    stn = (a_station("A", 40.0, 0.0), a_station("B", -35.0, 150.0))
    trk = tuple(a_tracking(station=s.name, pass_hours=3.0, elevation_mask_deg=10.0) for s in stn)
    return Scenario(spacecraft=(sc.SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-3))),), stations=stn, tracking=trk, duration_days=4.0)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_gradients_hold_the_arrays_of_the_analysis_and_sum_over_the_window(scn):
    d = an.schedule_gradients(scn, metric="total")
    g = R.Gradients.from_study(d, "total", scn.t_end)
    for k in ("start", "end", "duration", "shift", "weight", "elasticity"):
        assert np.array_equal(getattr(g, k), d[k])
    assert g.value == d["value"] and g.labels == tuple(d["labels"])
    assert g.per_window("weight").shape == (len(g.labels),)
    assert np.isclose(g.per_window("elasticity").sum(), g.elasticity.sum(), rtol=1e-12)       # range and Doppler of a window are summed
    assert np.isclose(g.duration[0], 0.5 * (g.end[0] - g.start[0]))
    assert len(g.table().splitlines()) == len(g.labels) + 2
    assert isinstance(g.plot(), plt.Figure)


def test_noise_scaling_holds_the_values_and_the_exponent(scn):
    scales = np.array([0.5, 1.0, 2.0])
    out = an.noise_scaling(scn, scales, metric="total")
    n = R.NoiseScaling.from_study(out, scales, "total", scn.t_end)
    assert np.array_equal(n.values, out[0]) and np.array_equal(n.exponent, out[1]) and np.array_equal(n.scales, scales)
    assert n.values[0] < n.values[1] < n.values[2]
    assert "exponent" in n.table() and isinstance(n.plot(), plt.Figure)


def test_window_sweep_finds_its_best_cell(scn):
    dur, shift = [1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]
    v = an.window_sweep(scn, dur, shift, metric="total")
    w = R.WindowSweep.from_study(v, dur, shift, "total", scn.t_end)
    assert np.array_equal(w.values, v) and w.values.shape == (3, 3)
    d, s, m = w.best()
    assert m == np.nanmin(v) and d in dur and s in shift
    assert w.table().splitlines()[-1].startswith("best:") and isinstance(w.plot(), plt.Figure)


def test_the_plot_of_an_evolution_follows_the_conventions(scn):
    ev = sc.evolution(scn, grid_hours=6.0)
    fig = ev.plot()
    ax = fig.axes[0]
    lines = [l for l in ax.lines if l.get_linestyle() != "None" and len(l.get_xdata()) > 1]
    solid = [l for l in lines if l.get_alpha() in (None, 1.0)]
    light = [l for l in lines if l.get_alpha() not in (None, 1.0)]
    assert solid and light and all(l.get_linestyle() == "-" for l in lines)                   # lighter, never dashed
    s = np.searchsorted(ev.t, [a for a, _ in ev.windows])
    e = np.searchsorted(ev.t, [b for _, b in ev.windows])
    assert np.allclose(ev.t[s], [a for a, _ in ev.windows]) and np.allclose(ev.t[e], [b for _, b in ev.windows])   # sampled at the edges of every pass
    assert "pass" in ev.table().lower()


def test_every_result_of_a_study_has_a_table_and_a_figure(scn):
    from gogo import optimize as op
    s = an.dropout_study(scn, p_available=0.9, mc_n=2000)
    assert "metric" in s.table() and isinstance(s.plot(), plt.Figure)
    opt = op.optimize_schedule(scn, budget_hours=10.0, maxiter=15)
    assert opt.table().count("\n") >= len(opt.labels) and isinstance(opt.plot(), plt.Figure)


def test_the_flyby_results_have_a_table_and_a_figure():
    from gogo import flyby as F
    from golden import cases
    fl = cases.CASES["flyby"]()
    k = F.bplane_evolution(fl, grid_hours=24.0)
    assert "B-plane" in k.table() and isinstance(k.plot(), plt.Figure)
    assert "position gain" in F.amplification(fl).table()
    lin = F.linearity_check(fl, n=200)
    assert "linearity check" in lin.table()
