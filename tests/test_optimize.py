"""Phase 4: schedule optimisation under a tracking-time budget."""
import itertools
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

from gogo import scenario as sc, optimize as op
from core_api import eng
from core_api import A
from gogo.scenario import HOUR, DAY
from states import Scenario, sky, a_station, a_tracking


def two_arcs(days=3.0, stations=1, **kw):
    stn = (a_station("A", 40.0, 0.0), a_station("B", -35.0, 150.0))[:stations]
    trk = tuple(a_tracking(station=stn[i].name, pass_hours=3.0, elevation_mask_deg=10.0, **kw) for i in range(stations))
    return Scenario(spacecraft=(sc.SpacecraftSettings(**sky(prior_sigma=(100.0, 1e-3))),), stations=stn, tracking=trk,
                       duration_days=days)


def test_budget_respected_windows_inside_arcs_and_better_than_nominal():
    scn = two_arcs(4.0)
    r = op.optimize_schedule(scn, budget_hours=6.0, nq=4)
    assert r.success and r.length_h.sum() <= 6.0 + 1e-6
    assert np.all(r.windows[:, 0] >= r.arcs[:, 0] - 1e-6) and np.all(r.windows[:, 1] <= r.arcs[:, 1] + 1e-6)
    ref = op.optimize_schedule(scn, budget_hours=6.0, nq=4, maxiter=0)      # equal share, centred
    assert r.objective < 0.999 * ref.objective


def test_one_arc_half_budget_sits_at_an_edge():
    """Cruise geometry: the information about the plane of sky grows with the spread of the line of sight, so a window
    shorter than the visible arc is best placed at one end of it, not in the middle."""
    scn = replace(two_arcs(1.5), start_epoch="2030-01-01T18:00:00")        # puts the full visible arc at about 20-32 h
    cand = op.candidate_scenario(scn)
    cand = replace(cand, tracking=(replace(cand.tracking[0], missing_passes=(1,)),))     # only the full arc (19.9-32.4 h)
    r = op.optimize_schedule(scn, t=1.5 * DAY, budget_hours=5.0, candidates=cand, nq=4)
    assert len(r.length_h) == 1 and r.length_h[0] > 4.99
    assert min(r.start_fraction[0], 1 - r.start_fraction[0]) < 0.02


def test_matches_brute_force_grid_on_a_two_arc_problem():
    scn = two_arcs(3.0)
    t = 2.9 * DAY
    cand = op.candidate_scenario(scn)
    r = op.optimize_schedule(scn, t=t, budget_hours=5.0, candidates=cand, nq=4)
    labels = r.labels
    model, passes = eng.model_from_scenario(cand), eng.passes_from_scenario(cand)
    gid = jnp.asarray(op.an.pass_groups(cand))
    arcs = r.arcs
    f, sig = op._objective(op._sigma_function(model, passes.src, t, 4), gid, jnp.asarray(arcs[:, 0]), jnp.asarray(arcs[:, 1] - arcs[:, 0]), "total")
    G = len(labels)
    best = np.inf
    for share in np.linspace(0, 1, 11):
        for s1, s2 in itertools.product((0.0, 0.5, 1.0), repeat=2):
            x = np.zeros(2 * G)
            cap = (arcs[:, 1] - arcs[:, 0]) / HOUR
            x[0] = min(share * 5.0, cap[0]); x[1] = min(5.0 - x[0], cap[1])
            x[G], x[G + 1] = s1, s2
            best = min(best, float(f(jnp.asarray(x))[0]))
    assert float(f(jnp.asarray(np.concatenate([r.length_h, r.start_fraction])))[0]) <= best + 1e-9


def test_gradient_matches_finite_differences():
    scn = two_arcs(2.0)
    cand = op.candidate_scenario(scn)
    model, passes = eng.model_from_scenario(cand), eng.passes_from_scenario(cand)
    gid = jnp.asarray(op.an.pass_groups(cand))
    lab = op.an.pass_labels(cand)
    arcs = np.array([[l.a, l.b] for l in lab])
    f, _ = op._objective(op._sigma_function(model, passes.src, 2 * DAY, 6), gid, jnp.asarray(arcs[:, 0]), jnp.asarray(arcs[:, 1] - arcs[:, 0]), "sky")
    G = len(lab)
    x = np.concatenate([0.4 * (arcs[:, 1] - arcs[:, 0]) / HOUR, np.full(G, 0.3)])
    v, g = f(jnp.asarray(x))
    for i in (0, 1, G, G + 1):
        e = np.zeros(2 * G); e[i] = 1e-4
        fd = (float(f(jnp.asarray(x + e))[0]) - float(f(jnp.asarray(x - e))[0])) / 2e-4
        assert abs(float(g[i]) - fd) < 1e-5 * max(1.0, abs(fd)) + 1e-8


def test_station_choice_follows_the_geometry():
    """With two stations and a budget for one station's worth of time the optimiser uses both stations and never more than
    the budget; every arc keeps its own station."""
    scn = two_arcs(3.0, stations=2)
    r = op.optimize_schedule(scn, budget_hours=8.0, nq=4)
    assert set(r.stations) == {0, 1}
    assert abs(sum(r.hours_by_station().values()) - r.length_h.sum()) < 1e-9
    assert r.length_h.sum() <= 8.0 + 1e-6
    assert "total at day" in r.summary()

