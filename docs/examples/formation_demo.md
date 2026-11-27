<!-- generated from formation_demo.ipynb by nb2md.py -->
# gogo · example: two spacecraft and an inter-satellite link

Two spacecraft on the same highly elliptical Earth orbit (perigee 6, apogee 17 Earth radii, inclination 15°), the
second displaced by 30 km and 1 m/s from the first. Both are known a priori to 10 km and 1 m/s per axis. One ground
station tracks the first with two 5-minute range + Doppler passes per orbit. The question: **how well is the
second one known, and how well is it known *relative to* the first, with and without a measurement between them?**

Each body is an independent Kepler arc; the bodies are coupled only through the measurements, so
the covariance has cross-blocks and the relative knowledge is not just the sum of the two. The inter-satellite link
is geometric (range, range rate, bearing; no light time or occultation).

## 1 · Scenario

```python
import sys, pathlib
root = pathlib.Path.cwd()
if not (root / "gogo").exists():
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Prior, Pass, AccelNoise, viz
from gogo.units import days, hours, minutes, seconds
from gogo.settings import R_EARTH
viz.apply_style()

# sat1: a Kepler orbit about the Earth (radii from the Earth centre), known a priori to 10 km and 1 m/s, with a floor of dynamic noise
sat1 = Trajectory(Arc("orbit", Kepler(central="earth", keprad=(6.0 * R_EARTH, 17.0 * R_EARTH, 15.0, 0.0, 0.0, 0.0), origin="earth", axes="equatorial")),
                  prior=Prior(position_km=10.0, velocity_kms=1e-3), noise=AccelNoise.preset("earth_orbit"))
ground = Pass.preset("ground_earth_orbit", name="ground", observable="doppler+range", station="station_a", body="sat1",
                     passes_per_orbit=2, length=minutes(5), slide=hours(6), elevation_mask_deg=10.0)
single = Scenario(trajectories={"sat1": sat1}, stations=(Station("station_a", lat_deg=40.0, lon_deg=0.0),), sources=(ground,),
                  start="2030-01-01T00:00:00", duration=days(14))
# the second satellite: the state of sat1 shifted by 30 km along x and 1 m/s along y (geocentric equatorial axes)
base = single.with_companion("sat2", dr_km=(30.0, 0.0, 0.0), dv_kms=(0.0, 1e-3, 0.0), of="sat1")
link = Pass(name="link", observable="range", between=("sat1", "sat2"), length=hours(1), every=hours(12), range_sigma_km=1e-3, sample=seconds(60))
link_rate = replace(link, observable="range+range_rate", rate_sigma_kms=1e-7)

cases = {
    "ground on 1 only":              base,
    "ground on both":                replace(base, sources=(ground, replace(ground, name="ground2", body="sat2"))),
    "ground on 1 + link, range":     replace(base, sources=(ground, link)),
    "ground on 1 + link, range+rate": replace(base, sources=(ground, link_rate)),
}
print(cases["ground on 1 + link, range+rate"].describe())
```

```text
Epoch        2030-01-01T00:00:00 to 2030-01-15T00:00:00 UTC (14 d); Greenwich sidereal angle at the start 100.69 deg
Spacecraft   Earth orbit, perigee 6 / apogee 17 Earth radii (geocentric), inclination 15 deg (equator), period 54.92 h, e = 0.478
Prior (1s)   position 10 km/axis, velocity 1 m/s/axis
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Tracking     station_a: 2 passes per orbit of 0.0833333 h at most, first at mean anomaly 0 deg, sliding up to +-6 h to the best visibility, above 10 deg elevation, 8 passes in 14 d
Observables  Doppler 1 mm/s per 60 s, per-pass bias 0.0001 mm/s; range 5 m per 60 s, per-pass bias 5 m  (1-sigma)
Missing      none
Weight       constant inside each pass
Body 1       sat2: offset (30.0, 0.0, 0.0) km, (0.0, 0.001, 0.0) km/s from the spacecraft; prior position 10 km/axis, velocity 1 m/s/axis
Accel noise  sat1: 0.1 nm/s^2 per axis, independent every 48 h (from day 0)
Accel noise  sat2: 0.1 nm/s^2 per axis, independent every 48 h (from day 0)
Link         sat1 -> sat2: range [km] 0.001, rate [km/s] 1e-07 per 60 s, 1 h every 12 h, 28 windows
```

## 2 · Knowledge of each body and of their separation

```python
evs = {k: s.evolution(grid=hours(4), covariance=True) for k, s in cases.items()}
print(f"{'case':34s}  {'sat1 R/T/N [m]':>24s}  {'sat2 R/T/N [m]':>24s}  {'relative R/T/N [m]':>24s}")
for k, ev in evs.items():
    f = lambda s: "  ".join(f"{x * 1e3:7.1f}" for x in s[-1, :3])
    print(f"{k:34s}  {f(ev.body('sat1').sigmas()):>24s}  {f(ev.body('sat2').sigmas()):>24s}  {f(ev.relative('sat1', 'sat2').sigmas()):>24s}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
for k, (name, ev) in enumerate(evs.items()):
    col = viz.COLORS[k]
    viz.plot_evolution(ax[0], ev, np.linalg.norm(ev.body("sat2").sigmas()[:, :3], axis=1) * 1e3, col)
    viz.plot_evolution(ax[1], ev, np.linalg.norm(ev.relative("sat1", "sat2").sigmas()[:, :3], axis=1) * 1e3, col)
    ax[1].plot([], [], color=col, label=name)
ax[0].set_title("sat2: position 1-sigma (RSS)"); ax[1].set_title("sat2 relative to sat1 (RSS)")
for a in ax:
    a.set_yscale("log"); a.set_xlabel("days"); a.grid(alpha=0.3)
ax[0].set_ylabel("m"); ax[1].legend(fontsize=8)
```

```text
case                                          sat1 R/T/N [m]            sat2 R/T/N [m]        relative R/T/N [m]
ground on 1 only                       17.4     54.8    314.2  3863605.3  9437245.5  12862.1  7168224.1  7252972.6  12872.4
ground on both                         17.4     54.8    314.2     17.1     41.7    241.1     33.6     64.8    396.1
ground on 1 + link, range               3.8     35.2     57.9      4.4     31.3     53.1     12.1      9.1     30.9
ground on 1 + link, range+rate          2.4     33.7     54.8      2.8     29.0     46.8     11.1      7.6     19.5
```

```text
<matplotlib.legend.Legend at 0x7f825347bcb0>
```

![figure 1](../img/fm_01.png)

Reading: ground tracking of sat1 alone leaves sat2 at its a-priori knowledge, which only grows as the epoch
error is carried along the orbit (thousands of km after two weeks). Tracking both from the ground gives each
a good absolute position, but the two errors are mostly independent, so their difference is not better known than
either. The link measures the difference directly, which is what the relative column shows. Because the two arcs
follow the same orbit, the link also helps the absolute knowledge of both.

## 3 · Correlation between the two bodies

```python
ev = evs["ground on 1 + link, range+rate"]
P = ev.P[-1]
d = np.sqrt(np.diag(P))
C = P / np.outer(d, d)
fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
lab = [f"{b}{n}" for b in (1, 2) for n in ("x", "y", "z", "vx", "vy", "vz")]
ax.set_xticks(range(12), lab, fontsize=7); ax.set_yticks(range(12), lab, fontsize=7)
ax.set_title("correlation, model frame, day 14"); fig.colorbar(im)
```

```text
<matplotlib.colorbar.Colorbar at 0x7f8252651fd0>
```

![figure 2](../img/fm_02.png)

## 4 · Notes and limits
* Light time, occultation, clocks and relative dynamics (proximity forces) are not modelled; bodies that are
  close enough for their mutual forces to matter are the next phase (step C).
* The analysis layer (`gogo.analysis`: dropouts, gradients, sweeps) still works on the position of the first body
  (the spacecraft) only; tracking and links of the other bodies are included in the data.
