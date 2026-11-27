"""Phase 4 timings: a 3-station, 60-day Kepler cruise, and a schedule optimisation under a time budget.

    python examples/benchmark_phase4.py
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import jax
import numpy as np
from gogo import optimize as op, scenario as sc, settings as S
from gogo.core import analysis as CA
from gogo.core.compile import compile_model
from gogo.scenario import DAY

stn = (S.StationSettings("Goldstone", 35.4, -116.9), S.StationSettings("Madrid", 40.4, -4.25),
       S.StationSettings("Canberra", -35.4, 149.0))
trk = tuple(S.TrackingSettings.preset("deep_space", station=stn[i].name, body="spacecraft", pass_hours=4.0, elevation_mask_deg=10.0) for i in range(3))
scn = S.Scenario(spacecraft=(S.SpacecraftSettings(dynamics="kepler", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial", prior_sigma=(1e3, 1e-3)),), stations=stn, tracking=trk, start_epoch="2030-01-01T00:00:00", duration_days=60.0)
m, p = compile_model(scn)
print(f"3 stations, 60 days: {p.passes.a.shape[0]} engine passes")
ref = [float(x) for x in jax.jit(lambda m, p: CA.sigma_at(m, p, scn.t_end, 12)[:2])(m, p)]
for nq in (12, 4, 3, 2):
    g = jax.jit(lambda m, p, nq=nq: CA.sigma_at(m, p, scn.t_end, nq)[:2])
    g(m, p)[0].block_until_ready()
    t0 = time.time()
    for _ in range(30):
        g(m, p)[0].block_until_ready()
    ms = (time.time() - t0) / 30 * 1e3
    v = [float(x) for x in g(m, p)]
    print(f"  knowledge at day 60, nq={nq:2d}: {ms:6.1f} ms, relative difference from nq=12 {max(abs(a / b - 1) for a, b in zip(v, ref)):.1e}")

t0 = time.time()
r = op.optimize_schedule(scn, t=45 * DAY, maxiter=600)
print(f"\nschedule optimisation (364 variables): {time.time() - t0:.0f} s, {r.iterations} iterations, success={r.success}")
print(r.summary())
