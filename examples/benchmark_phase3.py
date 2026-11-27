"""Phase 3 timings: lost-pass enumeration, Bernoulli Monte Carlo, schedule gradients, noise scaling, window sweeps.

    python examples/benchmark_phase3.py
"""
import pathlib
import sys
import time
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from gogo import analysis as an, scenario as sc, settings as S
from gogo.core import analysis as A


def timed(f, *a, **k):
    t0 = time.time()
    out = f(*a, **k)
    first = time.time() - t0
    t0 = time.time()
    out = f(*a, **k)
    return out, first, time.time() - t0


def run(name, scn, durations, shifts):
    _, model, passes, groups, labels = an._setup(scn)
    G = len(labels)
    prep = A.prepare(model, passes, scn.t_end, groups)
    print(f"\n{name}: {G} passes ({passes.passes.a.shape[0]} engine passes)")
    rows = [
        ("single dropouts", lambda: A.enumerate_dropouts(model, passes, 1, scn.t_end, groups, prep=prep)),
        ("double dropouts", lambda: A.enumerate_dropouts(model, passes, 2, scn.t_end, groups, prep=prep)),
        ("Monte Carlo, 1e5 draws", lambda: A.monte_carlo_dropout(model, passes, 0.9, 100_000, scn.t_end, groups, prep=prep)),
        ("Monte Carlo, 1e6 draws", lambda: A.monte_carlo_dropout(model, passes, 0.9, 1_000_000, scn.t_end, groups, prep=prep)),
        ("greedy selection", lambda: A.greedy_selection(model, passes, scn.t_end, groups, prep=prep)),
        ("gradients (a, b, w)", lambda: A.schedule_gradients(model, passes, scn.t_end)),
        ("noise scaling, 9 values + exponent", lambda: A.noise_scaling(model, passes, np.geomspace(0.25, 4, 9), scn.t_end)),
        (f"window sweep {len(durations)}x{len(shifts)}", lambda: an.window_sweep(scn, durations, shifts)),
    ]
    print(f"  {'':38} first call   warm")
    for n, f in rows:
        _, t1, t2 = timed(f)
        print(f"  {n:38} {t1:8.2f} s {t2:8.3f} s")


sp, st = S.SpacecraftSettings(cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial", prior_sigma=(1e3, 1e-3)), S.StationSettings(name="Station A", lat_deg=40.0, lon_deg=0.0)
trk = S.TrackingSettings.preset("deep_space", station="Station A", body="spacecraft", pass_hours=4.0, elevation_mask_deg=10.0)
base = S.Scenario(spacecraft=(sp,), stations=(st,), tracking=(trk,), duration_days=14.0, start_epoch=sc.epoch_for_first_transit(sp, st, 12.0))
run("cruise, 14 passes", base, np.arange(2, 11, 2.0), np.arange(-4, 5, 1.0))
run("Kepler arc, 14 passes", replace(base, spacecraft=(replace(sp, dynamics="kepler"),)), np.arange(2, 11, 2.0), np.arange(-4, 5, 1.0))
orbiter = S.Scenario(
    spacecraft=(S.SpacecraftSettings(dynamics="geo", keprad=(6.0 * sc.R_EARTH, 17.0 * sc.R_EARTH, 15.0, 0.0, 0.0, 0.0), origin="earth", axes="equatorial",
                                      prior_sigma=(10.0, 1e-3)),),
    stations=(S.StationSettings(name="Station A", lat_deg=40.0, lon_deg=0.0),),
    tracking=(S.TrackingSettings.preset("ground_earth_orbit", station="Station A", body="spacecraft", passes_per_orbit=2, pass_hours=5 / 60,
                                         slide_hours=6.0, elevation_mask_deg=10.0),),
    start_epoch="2030-01-01T00:00:00", duration_days=14.0)
run("Earth orbiter, 9 passes of 5 min", orbiter, np.array([2, 5, 10, 20, 60]) / 60, np.arange(-2, 2.1, 0.5))
