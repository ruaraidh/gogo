<!-- generated from schedule_optimization_demo.ipynb by nb2md.py -->
# gogo · example: three stations, 60 days, and where to spend the tracking time

A deep-space cruise tracked by three stations (Goldstone, Madrid, Canberra). Nominally every station tracks
the spacecraft for 4 h around its meridian transit every day, above 10° elevation: 544 h of tracking in the 45 days
before a decision epoch (day 45, say a manoeuvre). The question of Phase 4: **with the same number of tracking
hours, where inside the visible arcs should the time be spent to know the position best at day 45?**

The knowledge at day 45 is an exact, differentiable function of every pass start and end, so the schedule is found
with a gradient-based optimiser (SLSQP, gradients by autodiff), with every window kept inside the visible arc of its
station and day, and the total length held at the budget.

Contents
1. Setup and nominal schedule
2. Optimised schedule at the same budget
3. Where the time goes
4. How much does the budget buy?
5. Notes

## 1 · Setup and nominal schedule

```python
import sys, pathlib, time
root = pathlib.Path.cwd()
if not (root / "gogo").exists():
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from dataclasses import replace

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Prior, Pass, viz, optimize as op
from gogo.units import days, hours
DAY, HOUR = 86400.0, 3600.0
viz.apply_style()

stations = (Station("goldstone", 35.4, -116.9), Station("madrid", 40.4, -4.25), Station("canberra", -35.4, 149.0))
tracking = tuple(Pass.preset("deep_space", name=s.name, observable="doppler+range", station=s.name, length=hours(4), elevation_mask_deg=10.0) for s in stations)
# a heliocentric Kepler arc, Earth on its own orbit; state at the start epoch: x, y, z [km], vx, vy, vz [km/s] from the Earth centre in equatorial axes (0.5 AU away),
# known a priori to 1000 km and 1 m/s per axis
probe = Trajectory(Arc("cruise", Kepler(central="sun", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial")),
                   prior=Prior(position_km=1e3, velocity_kms=1e-3))
scn = Scenario(trajectories={"probe": probe}, stations=stations, sources=tracking, start="2030-01-01T00:00:00", duration=days(60))
T = days(45)
print(scn.describe().split("Observables")[0])
nom = scn.evolution(grid=hours(6))
i = int(np.searchsorted(nom.t, T.s))
print(f"nominal schedule, day 45: R/T/N = {nom.sigma_rtn[i] * 1e3} m, sky {nom.sigma_sky[i] * 1e3:.0f} m, los {nom.sigma_los[i] * 1e3:.1f} m")
```

```text
Epoch        2030-01-01T00:00:00 to 2030-03-02T00:00:00 UTC (60 d); Greenwich sidereal angle at the start 100.69 deg
Spacecraft   range 7.5e+07 km (0.50 AU) from the Earth, RA 45.0 deg, Dec 20.0 deg, v = (4.0, -6.0, 3.0) km/s
Prior (1s)   position 1000 km/axis, velocity 1 m/s/axis
Station      goldstone: lat 35.4 deg, lon -116.9 deg E
Station      madrid: lat 40.4 deg, lon -4.2 deg E
Station      canberra: lat -35.4 deg, lon 149.0 deg E
Tracking     goldstone: passes of 4 h at most centred on meridian transit, above 10 deg elevation, every sidereal day, 61 passes in 60 d, first transit 4.1 h after epoch
```

```text
nominal schedule, day 45: R/T/N = [53.09530228 40.92878983 51.28503998] m, sky 84 m, los 0.0 m
```

## 2 · Optimised schedule at the same budget

```python
t0 = time.time()
opt = scn.optimise(at=T, metric="total", maxiter=600)
print(f"{time.time() - t0:.0f} s, {opt.iterations} iterations, converged: {opt.success}")
print(opt.summary())
print(f"R/T/N at day 45: nominal {nom.sigma_rtn[i] * 1e3} m  ->  optimised {opt.sigma[2:] * 1e3} m")
print(f"tracking every arc in full (no budget): total {np.sqrt((opt.sigma_all[2:] ** 2).sum()) * 1e3:.0f} m")
```

```text
152 s, 535 iterations, converged: True
total at day 45.0: optimised 0.06146 km, nominal schedule 0.08441 km (-27.2%), equal share of the arcs 0.08409 km; budget 544.0 of 544.0 h over 116 of 136 arcs; by station 0: 123.2 h, 1: 172.6 h, 2: 248.2 h
R/T/N at day 45: nominal [53.09530228 40.92878983 51.28503998] m  ->  optimised [39.03666443 28.86959633 37.68751653] m
tracking every arc in full (no budget): total 50 m
```

## 3 · Where the time goes

```python
lab = opt.labels
day = np.array([0.5 * (a + b) / DAY for a, b in opt.arcs])
st = np.array(opt.stations)
fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
for s in range(3):
    m = st == s
    ax[s].bar(day[m], (opt.arcs[m, 1] - opt.arcs[m, 0]) / HOUR, width=0.8, color=viz.COLORS[s], alpha=0.18, label="visible arc")
    ax[s].bar(day[m], opt.length_h[m], width=0.5, color=viz.COLORS[s], label="optimised tracking")
    ax[s].axhline(4.0, color="k", lw=1, ls=":", label="nominal 4 h")
    ax[s].set_ylabel("hours"); ax[s].set_title(stations[s].name, loc="left", fontsize=10)
ax[0].legend(ncol=3, fontsize=8); ax[2].set_xlabel("days")
```

```text
Text(0.5, 0, 'days')
```

![figure 1](../img/so_01.png)

```python
# inside the arcs: where the windows sit (one station, days 20-32)
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True, sharex=False)
for s in range(3):
    idx = [k for k in range(len(lab)) if st[k] == s and 20 * DAY <= opt.arcs[k, 0] < 32 * DAY]
    for r, k in enumerate(idx):
        a0, a1 = opt.arcs[k] / HOUR
        c = 0.5 * (a0 + a1)
        ax[s].plot([a0 - c, a1 - c], [r, r], color=viz.COLORS[s], alpha=0.25, lw=7, solid_capstyle="butt")
        w0, w1 = opt.windows[k] / HOUR
        if w1 - w0 > 1e-3:
            ax[s].plot([w0 - c, w1 - c], [r, r], color=viz.COLORS[s], lw=7, solid_capstyle="butt")
    ax[s].set_title(stations[s].name); ax[s].set_xlabel("hours from arc centre"); ax[s].set_yticks([])
ax[0].set_ylabel("one row per day, 20-32")
```

```text
Text(0, 0.5, 'one row per day, 20-32')
```

![figure 2](../img/so_02.png)

Reading: the optimiser does not simply take the middle of each arc. At Goldstone and Madrid it uses a window of
a few hours at the **later** end of every arc, and at Canberra, whose arcs are shorter, nearly the whole arc. The hours
are shared unequally between the stations (see the totals above): the value of an hour depends on the geometry of
the arc, in particular on how much the line of sight changes in it, which is what carries the plane-of-sky information
in a cruise.

## 4 · How much does the budget buy?

```python
nominal_h = opt.budget_h
rows = []
x0 = opt.x
for f in (0.25, 0.5, 1.0, 1.5):
    B = f * nominal_h
    x_start = np.concatenate([np.minimum(x0[:len(lab)] * f, (opt.arcs[:, 1] - opt.arcs[:, 0]) / HOUR), x0[len(lab):]])
    r = scn.optimise(budget=hours(B), at=T, metric="total", x0=x_start, maxiter=400)
    rows.append((f, B, r.objective, r.objective_reference))
    print(f"budget {B:6.0f} h ({f:4.2f} x nominal): optimised {r.objective * 1e3:8.1f} m, equal share of the arcs {r.objective_reference * 1e3:8.1f} m"
          f"  ({r.objective / r.objective_reference - 1:+.0%})")
rows = np.array(rows)
fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
ax.plot(rows[:, 1], rows[:, 2] * 1e3, "o-", color=viz.COLORS[0], label="optimised")
ax.plot(rows[:, 1], rows[:, 3] * 1e3, "o-", color=viz.COLORS[1], label="equal share, centred")
ax.axvline(nominal_h, color="k", ls=":", lw=1); ax.set_xlabel("tracking hours before day 45"); ax.set_ylabel("RSS position knowledge, m")
ax.set_yscale("log"); ax.legend(); ax.grid(alpha=0.3)
```

```text
budget    136 h (0.25 x nominal): optimised    106.1 m, equal share of the arcs    169.5 m  (-37%)
```

```text
budget    272 h (0.50 x nominal): optimised     79.6 m, equal share of the arcs    119.7 m  (-34%)
```

```text
budget    544 h (1.00 x nominal): optimised     61.5 m, equal share of the arcs     84.1 m  (-27%)
```

```text
budget    816 h (1.50 x nominal): optimised     55.0 m, equal share of the arcs     68.0 m  (-19%)
```

![figure 3](../img/so_03.png)

## 5 · Notes
* The objective is the knowledge at one epoch. Intermediate knowledge (before day 45) is whatever the schedule gives.
* Windows are optimised inside candidate arcs given by the elevation mask; a different mask or the arcs of other
  stations are a change of scenario, not of method.
* The optimum is local (the problem is not convex); warm starts (`x0`) from a different budget or a nominal schedule
  usually land on the same objective to within a percent or so.
* Weight profiles, elevation weighting and events are not part of the parameterisation (events stay as they are).
* Station coordinates as estimated parameters were considered and not added: they would change the model, not the
  scheduling question; revisit with the nuisance parameters of Phase 5.
