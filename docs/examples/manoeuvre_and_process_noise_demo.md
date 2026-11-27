<!-- generated from manoeuvre_and_process_noise_demo.ipynb by nb2md.py -->
# gogo · example: a manoeuvre, unmodelled accelerations, and how fast the knowledge recovers

Two things the tracking cannot see directly limit orbit knowledge: **the size of a manoeuvre** (the burn is only
known to its execution accuracy) and **small unmodelled accelerations** (solar radiation pressure, outgassing). Both
are estimated parameters here: a manoeuvre adds 3 parameters (its velocity change, with the execution error as
prior), and a random acceleration adds 3 per interval (a piecewise-constant acceleration, independent from one
interval to the next). The later tracking then has to recover them, and the knowledge evolution shows how fast.

Contents
1. Scenario
2. A manoeuvre at day 30: the jump and the recovery
3. How many stations does the recovery need?
4. Unmodelled accelerations: a floor under the knowledge
5. Notes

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

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Impulse, AccelNoise, Prior, Pass, viz
from gogo.units import days, hours
DAY, HOUR = 86400.0, 3600.0
viz.apply_style()

stations = (Station("goldstone", 35.4, -116.9), Station("madrid", 40.4, -4.25), Station("canberra", -35.4, 149.0))
tracking = tuple(Pass.preset("deep_space", name=s.name, observable="doppler+range", station=s.name, length=hours(4), elevation_mask_deg=10.0) for s in stations)

# state at the start epoch: x, y, z [km], vx, vy, vz [km/s] from the Earth centre in equatorial axes (0.5 AU away); a heliocentric Kepler arc, Earth on its own orbit
cruise = Arc("cruise", Kepler(central="sun", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial"))
prior = Prior(position_km=1e3, velocity_kms=1e-3)        # a-priori 1-sigma per axis of the epoch state
base = Scenario(trajectories={"probe": Trajectory(cruise, prior=prior)}, stations=stations, sources=tracking,
                start="2030-01-01T00:00:00", duration=days(60))

burn = Impulse("tcm", at=days(30), dv_kms=(0.0, 2e-3, 5e-4), error_kms=1e-5, gain_error=0.01, axes="equatorial")      # 2 m/s burn
with_burn = replace(base, trajectories={"probe": Trajectory(cruise, burn, Arc("after", Kepler(central="sun")), prior=prior)})
print(with_burn.describe().split("Observables")[0].split("canberra")[0])
print([l for l in with_burn.describe().splitlines() if l.startswith("Manoeuvre")][0])

def rss(ev):
    return np.linalg.norm(ev.sigma_rtn, axis=1) * 1e3          # m

a = base.evolution(grid=hours(6))
b = with_burn.evolution(grid=hours(6))
```

```text
Epoch        2030-01-01T00:00:00 to 2030-03-02T00:00:00 UTC (60 d); Greenwich sidereal angle at the start 100.69 deg
Spacecraft   range 7.5e+07 km (0.50 AU) from the Earth, RA 45.0 deg, Dec 20.0 deg, v = (4.0, -6.0, 3.0) km/s
Prior (1s)   position 1000 km/axis, velocity 1 m/s/axis
Station      goldstone: lat 35.4 deg, lon -116.9 deg E
Station      madrid: lat 40.4 deg, lon -4.2 deg E
Station
```

```text
Manoeuvre    probe at day 30: dv (0, 0.002, 0.0005) km/s, execution error 1 cm/s per axis + 1.0% gain
```

## 2 · A manoeuvre at day 30: the jump and the recovery

```python
tm = burn.at.s
def at(ev, t):
    return ev.sigma_rtn[int(np.argmin(np.abs(ev.t - t)))] * 1e3
print(f"{'':28s} {'R [m]':>8s} {'T [m]':>8s} {'N [m]':>8s}   RSS [m]")
for label, ev, t in [("no manoeuvre, day 30", a, tm), ("just before the burn", b, tm - 1 * HOUR), ("1 day before the burn", b, tm - 1 * DAY), ("1 day after the burn", b, tm + 1 * DAY),
                     ("+2 days", b, tm + 2 * DAY), ("+3 days", b, tm + 3 * DAY), ("+7 days", b, tm + 7 * DAY), ("+30 days (day 60)", b, 60 * DAY),
                     ("no manoeuvre, day 60", a, 60 * DAY)]:
    s = at(ev, t)
    print(f"{label:28s} {s[0]:8.1f} {s[1]:8.1f} {s[2]:8.1f}   {np.linalg.norm(s):7.1f}")

fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
viz.plot_evolution(ax, a, rss(a), viz.COLORS[0]); viz.plot_evolution(ax, b, rss(b), viz.COLORS[1])
ax.plot([], [], color=viz.COLORS[0], label="no manoeuvre"); ax.plot([], [], color=viz.COLORS[1], label="2 m/s burn at day 30, 1 cm/s + 1 % error")
ax.axvline(burn.at.days, color="k", lw=1, ls=":")
ax.set_yscale("log"); ax.set_xlabel("days"); ax.set_ylabel("RSS position knowledge, m"); ax.set_xlim(20, 60); ax.set_ylim(top=3e3)
ax.legend(); ax.grid(alpha=0.3)
```

```text
                                R [m]    T [m]    N [m]   RSS [m]
no manoeuvre, day 30            102.4     66.9    137.0     183.7
just before the burn            102.5     67.0    137.2     183.9
1 day before the burn           111.1     69.3    150.3     199.3
1 day after the burn            921.4    353.9    529.2    1119.9
+2 days                        1051.2    364.8    629.5    1278.4
+3 days                         580.0    186.2    382.7     719.4
+7 days                         145.6     56.4    159.6     223.3
+30 days (day 60)                39.5     48.7     92.4     111.7
no manoeuvre, day 60             19.9     15.6     23.4      34.4
```

![figure 1](../img/mn_01.png)

Reading: before the burn the knowledge is identical, since the manoeuvre parameters are not yet observable and
cannot affect the past. Right after it, the execution error (1 cm/s per axis plus the 1 % gain error along the burn) is
a velocity error that grows into a position error every day. With three stations tracking daily, the
following passes measure the velocity change and the knowledge returns to its previous level within days.

## 3 · How many stations does the recovery need?

```python
one = replace(with_burn, sources=(tracking[1],), stations=(stations[1],))
c = one.evolution(grid=hours(6))
two = replace(with_burn, sources=tracking[:2], stations=stations[:2])
d = two.evolution(grid=hours(6))
fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
for k, (name, ev) in enumerate([("3 stations", b), ("2 stations (Goldstone, Madrid)", d), ("1 station (Madrid)", c)]):
    viz.plot_evolution(ax, ev, rss(ev), viz.COLORS[k + 1]); ax.plot([], [], color=viz.COLORS[k + 1], label=name)
ax.axvline(burn.at.days, color="k", lw=1, ls=":")
ax.set_yscale("log"); ax.set_xlabel("days"); ax.set_ylabel("RSS position knowledge, m"); ax.set_xlim(25, 45)
ax.legend(); ax.grid(alpha=0.3)
def recovery(ev, factor=1.25):
    r, t = rss(ev), ev.t
    before = r[int(np.searchsorted(t, tm)) - 1]
    after = t > tm
    k = int(np.argmax(np.where(after, r, 0)))
    ok = np.where((t > t[k]) & (r <= factor * before))[0]
    return before, r[k], (t[k] - tm) / DAY, (None if len(ok) == 0 else (t[ok[0]] - tm) / DAY)
print(f"{'':11s} {'before burn':>12s} {'peak':>9s} {'peak at':>9s} {'back within 25 % of before':>28s}")
for name, ev in [("3 stations", b), ("2 stations", d), ("1 station", c)]:
    bf, pk, tp, rec = recovery(ev)
    print(f"{name:11s} {bf:10.0f} m {pk:7.0f} m {tp:6.1f} d   {'not within 30 days' if rec is None else f'{rec:5.1f} days after the burn':>28s}")
```

```text
             before burn      peak   peak at   back within 25 % of before
3 stations         184 m    1603 m    1.7 d        6.8 days after the burn
2 stations         829 m    1955 m    1.7 d        3.8 days after the burn
1 station         1375 m    3037 m    2.7 d        2.8 days after the burn
```

![figure 2](../img/mn_02.png)

## 4 · Unmodelled accelerations: a floor under the knowledge

```python
fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
print("random acceleration, 1-sigma per axis, independent every 4 days (15 intervals, 45 more parameters)")
for k, s in enumerate((0.0, 3e-13, 1e-12, 3e-12)):
    scn = base if s == 0 else replace(base, trajectories={"probe": Trajectory(cruise, prior=prior, noise=AccelNoise(sigma_kms2=s, interval=hours(96)))})
    ev = scn.evolution(grid=hours(6))
    viz.plot_evolution(ax, ev, rss(ev), viz.COLORS[k], markers=False)
    ax.plot([], [], color=viz.COLORS[k], label="none" if s == 0 else f"{s * 1e12:g} nm/s$^2$")
    print(f"  {s * 1e12:5.2g} nm/s^2: RSS at day 60 {rss(ev)[-1]:7.1f} m, minimum over days 20-60 {rss(ev)[(ev.t > 20 * DAY)].min():7.1f} m")
ax.set_yscale("log"); ax.set_xlabel("days"); ax.set_ylabel("RSS position knowledge, m"); ax.set_xlim(0, 60)
ax.legend(title="acceleration noise"); ax.grid(alpha=0.3)
```

```text
random acceleration, 1-sigma per axis, independent every 4 days (15 intervals, 45 more parameters)
```

```text
      0 nm/s^2: RSS at day 60    34.4 m, minimum over days 20-60    34.4 m
```

```text
    0.3 nm/s^2: RSS at day 60   410.7 m, minimum over days 20-60   405.3 m
```

```text
      1 nm/s^2: RSS at day 60   562.0 m, minimum over days 20-60   507.2 m
```

```text
      3 nm/s^2: RSS at day 60   741.5 m, minimum over days 20-60   540.5 m
```

![figure 3](../img/mn_03.png)

Reading: without process noise more data always helps, the knowledge keeps falling. With it, the tracking can
only recover the acceleration of the intervals it has already measured, and the newest intervals are always poorly known, so the
curve flattens at a level set by the acceleration noise and the interval length rather than by the number of passes.

## 5 · Notes
* A manoeuvre is an impulsive velocity change at a known time; finite burns, the thrust-direction error model
  beyond an isotropic error plus a gain error, and manoeuvre timing errors are not modelled.
* Random accelerations are lumped as a velocity change at the middle of each interval, exact for the position at the
  end of the interval and approximate inside it.
* Pass windows (visibility, transits) follow the trajectory without the manoeuvres.
* Each interval or manoeuvre adds 3 parameters; the engine stays fast for a few dozen (about 40 ms at 96 parameters for the
  three-station 60-day case).
