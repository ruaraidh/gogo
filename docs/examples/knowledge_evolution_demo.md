<!-- generated from knowledge_evolution_demo.ipynb by nb2md.py -->
# gogo · example: knowledge evolution of a deep-space cruise

How well do we *know* a spacecraft's position as tracking accumulates, and how does that knowledge
react to **pass duration, pass placement, observation accuracy and lost passes**?

This notebook defines one scenario with explicit settings, then looks at how the position knowledge
evolves, and finally varies the settings. It uses the **fast JAX engine** (`gogo.core`) on a simple
model (constant-velocity cruise, rotating Earth, fixed Earth centre), validated against the slow,
explicit reference solver (see the cross-check in section 4). Section 8 switches the same scenario to the
Phase 1b model: a heliocentric Kepler arc with the Earth on its own orbit.

**What is computed.** No measurements are simulated. For a set of observation passes we accumulate the
information matrix of the estimated epoch state and invert it, so the results are *formal* 1σ
uncertainties (a covariance analysis). They show trends, not realistic absolute performance.

Contents
1. Setup
2. Scenario settings
3. Geometry
4. Knowledge evolution
5. Variants: longer passes, missing passes
6. Sensitivity to pass duration
7. Which pass matters most?
8. Kepler arc and Earth motion (Phase 1b)
9. Weight varying inside a pass: weather and elevation (Phase 1c)
10. More observables: delta-DOR and angles as discrete events (Phase 2)
11. Visibility and pass placement (Phase 3.0)

## 1 · Setup

```python
import sys, pathlib
root = pathlib.Path.cwd()
if not (root / "gogo").exists():           # running from examples/
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from gogo import Scenario, Station, Trajectory, Arc, Cruise, Kepler, Prior, Pass, Event
from gogo import scenario as sc          # `sc` also holds the lower-level functions that read the settings the interface lowers to
from gogo import viz
from gogo.model import epoch_for_first_transit
from gogo.units import days, hours, seconds
viz.apply_style()

L = lambda s: s.lowered()                # the scenario as the settings the lower-level functions read
```

## 2 · Scenario settings

Everything that defines the study lives in a few small, frozen dataclasses, so a variant is one
`dataclasses.replace(...)` call away.

| Table | Fields |
|---|---|
| `Trajectory` | the arcs, the state of the first arc, a-priori 1σ of the epoch state |
| `Station` | name, latitude, longitude |
| `Pass` | pass length, lost passes, which observables, per-sample accuracy, per-pass biases |
| `Scenario` | the above plus the start and span of the study (the Earth rotation angle follows from the start epoch) |

**Observation weights are information *rates*.** A noise level "σ per `sample` seconds" means the
tracking delivers information at a rate `w = 1 / (σ² · sample)`. Results therefore do not depend on
how finely we sample inside a pass. Passes are **continuous step-like weights**: `w` inside a pass, zero outside.

**Per-pass bias.** Real Doppler and range data carry slowly varying errors (troposphere, plasma,
station calibration). We model a constant bias for each pass and marginalise it. Its effect is
large when range is not available: a constant offset in the Doppler absorbs the mean line-of-sight
velocity, so only the *variation* of the signal within a pass carries information (section 6).

```python
probe = Trajectory(
    # state at the start epoch: x, y, z [km] and vx, vy, vz [km/s], from the Earth centre in equatorial axes
    # (about 0.5 AU away, towards RA 45 deg, Dec 20 deg; constant inertial velocity in this model)
    Arc("cruise", Cruise(cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial")),
    prior=Prior(position_km=1e3, velocity_kms=1e-3),        # a-priori 1-sigma per axis of the epoch state: position [km], velocity [km/s]
)

station = Station("station_a", lat_deg=40.0, lon_deg=0.0)

tracking = Pass(
    name="tracking", observable="doppler+range", station="station_a",     # range and Doppler
    length=hours(4),                # one pass per sidereal day, centred on meridian transit
    missing=(),                     # 1-based numbers of lost passes
    doppler_sigma_kms=1e-7,         # 0.1 mm/s per sample ...
    range_sigma_km=1e-3,            # 1 m per sample ...
    sample=seconds(60),             # ... at this reference cadence
    doppler_bias_sigma_kms=1e-7,    # per-pass Doppler bias, 1-sigma (None: no bias)
    range_bias_sigma_km=None,       # per-pass range bias, 1-sigma (None: no bias)
)

# Place the first meridian transit 12 h after the epoch, so the first pass is not cut by t = 0
draft = Scenario(trajectories={"probe": probe}, stations=(station,), sources=(tracking,), start="2030-01-01T00:00:00", duration=days(14))
start = epoch_for_first_transit(L(draft).spacecraft[0], L(draft).stations[0], hours=12.0)      # start epoch (UTC) with the first transit 12 h later

base = replace(draft, start=start)

def vary(s, **fields):
    "copy of the scenario with fields of its tracking changed"
    return replace(s, sources=(replace(s.source("tracking"), **fields), *s.sources[1:]))

print(base.describe())
```

```text
Epoch        2030-01-01T08:13:54.584587 to 2030-01-15T08:13:54.584587 UTC (14 d); Greenwich sidereal angle at the start 224.51 deg
Spacecraft   range 7.5e+07 km (0.50 AU) from the Earth, RA 45.0 deg, Dec 20.0 deg, v = (4.0, -6.0, 3.0) km/s
Prior (1s)   position 1000 km/axis, velocity 1 m/s/axis
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Tracking     station_a: passes of 4 h centred on meridian transit, every sidereal day, 14 passes in 14 d, first transit 12.0 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass
```

The noise values above are those of the `deep_space` preset: `Pass.preset("deep_space", name="tracking", observable="doppler+range", station="station_a", length=hours(4))`
gives the same settings in one line, and any keyword overrides a value (see the *Noise presets* page of the user guide).

## 3 · Geometry

Top left: the cruise path in an Earth-centred frame. The spacecraft is so far away that its 14-day
displacement is only a few per cent of the distance. Top right: Earth seen from the north pole with the
station's daily track; the thick arc is the pass, centred on the moment the spacecraft crosses the
station's meridian. Bottom left: elevation of the spacecraft at the station. Bottom right: the
range-rate (Doppler) signature, which is the line-of-sight velocity plus a diurnal term from Earth's
rotation. The curvature of that term inside a pass is what tells us about the *direction* of the
spacecraft in the plane of the sky.

```python
fig = viz.geometry_figure(L(base), show_days=3.0)
plt.show()
```

![figure 1](../img/ke_01.png)

## 4 · Knowledge evolution

The curve shows the 1σ position knowledge **using the data available up to each time**. Plotting rules
used throughout gogo:

* the evolution is **always sampled at the start and the end of every pass** (plus a regular 2 h grid);
  the value at a pass start is the knowledge just before it, at a pass end just after it,
* the line is **solid and full-colour during passes** and the **same colour, light, between passes**.

Position knowledge is split into the **line of sight** (what range measures directly) and the
**plane of sky** (RSS of the two perpendicular axes, what Doppler constrains through Earth's rotation).

```python
ev_base = base.evolution(grid=hours(2), label="4 h daily")
fig = viz.evolution_figure([ev_base], title="Baseline: one 4 h pass per sidereal day")
plt.show()
```

![figure 2](../img/ke_02.png)

```python
print(f"{'pass':>4} {'start [d]':>10} {'end [d]':>8} | {'sky before':>11} {'sky after':>10} | {'LOS before':>11} {'LOS after':>10}   [km]")
for k, a, b, s0, s1, l0, l1 in ev_base.pass_table()[:8]:
    print(f"{k:>4} {a:>10.2f} {b:>8.2f} | {s0:>11.2f} {s1:>10.2f} | {l0:>11.3f} {l1:>10.3f}")
```

```text
pass  start [d]  end [d] |  sky before  sky after |  LOS before  LOS after   [km]
   1       0.42     0.58 |     1415.13     711.24 |    1000.648      0.023
   2       1.41     1.58 |      726.96      12.85 |       0.269      0.000
   3       2.41     2.58 |       26.41       8.61 |       0.004      0.000
   4       3.41     3.58 |       10.99       7.72 |       0.000      0.000
   5       4.41     4.57 |        9.27       7.06 |       0.000      0.000
   6       5.40     5.57 |        8.18       6.54 |       0.000      0.000
   7       6.40     6.57 |        7.40       6.12 |       0.000      0.000
   8       7.40     7.56 |        6.81       5.77 |       0.000      0.000
```

**Cross-check against the Phase 0 reference.** The fast engine is compared with the slow reference solver
(explicit samples every 10 s, float64 normal equations) at a few epochs. Where the information matrix is
extremely ill-conditioned (right after the first pass, condition number about 1e14) the float64
reference itself loses accuracy; there the engine was checked against 50-digit arithmetic instead
(`examples/pass_walkthrough.py`).

```python
from gogo import reference as ref
rm, rp = sc.build_model(L(base)), sc.build_passes(L(base))
wins = sc.all_windows(L(base))
print(f"{'epoch':>26} {'engine sky':>11} {'reference sky':>14} {'rel. diff':>10}")
for label, t in [("end of pass 1", wins[0][1]), ("end of pass 3", wins[2][1]),
                 ("end of pass 8", wins[7][1]), ("end of the arc", L(base).t_end)]:
    f = sc.knowledge(L(base), t)[1]
    r = sc.knowledge_at(rm, rp, t, dt=10.0)[1]
    print(f"{label:>26} {f:>11.3f} {r:>14.3f} {abs(f / r - 1):>10.1e}")
```

```text
                     epoch  engine sky  reference sky  rel. diff
```

```text
             end of pass 1     711.237        710.659    8.1e-04
             end of pass 3       8.613          8.613    1.6e-06
             end of pass 8       5.767          5.767    7.2e-07
            end of the arc       4.564          4.564    1.3e-06
```

Reading the table: the **first pass barely constrains the plane of sky** (about 2×), while line of sight
is good immediately because range measures it directly. The **second pass**, one day later, improves
the sky position by well over an order of magnitude, because the diurnal signature now has to fit two
different rotations of the Earth. After that, each pass gives a smaller, steady improvement, and between
passes the knowledge degrades because the velocity uncertainty is extrapolated forward.

## 5 · Variants: longer passes and missing passes

`dataclasses.replace` and `Scenario.drop(...)` copy the scenario with some of its sources replaced. The first series is drawn
thickest and underneath, so curves that coincide (here until the first lost pass) remain visible.

```python
variants = {
    "4 h daily (baseline)":          base,
    "8 h daily":                     vary(base, length=hours(8)),
    "4 h daily, passes 6 and 7 lost": base.drop("tracking", 6, 7),
}
evs = [s.evolution(label=name) for name, s in variants.items()]

lost_windows = sc.all_windows(L(base))[5:7]          # the two lost passes, to grey out
fig = viz.evolution_figure(evs, title="Pass duration and lost passes", shade_missing=lost_windows,
                           ylim_sky=(1, 1500))
plt.show()
```

![figure 3](../img/ke_03.png)

```python
at_days = (4, 7, 10, 14)
print(f"Plane-of-sky 1-sigma [km] at selected days")
print(f"{'':32}" + "".join(f"{'day ' + str(d):>10}" for d in at_days))
for ev in evs:
    print(f"{ev.label:32}" + "".join(f"{ev.at(d * sc.DAY)[1]:>10.2f}" for d in at_days))
```

```text
Plane-of-sky 1-sigma [km] at selected days
                                     day 4     day 7    day 10    day 14
4 h daily (baseline)                  8.45      6.46      5.42      4.56
8 h daily                             3.17      2.41      2.02      1.70
4 h daily, passes 6 and 7 lost        8.45     10.88      5.96      4.73
```

Doubling the pass length improves the sky position by about 2.7×, i.e. information grows faster than
the tracking time (next section). Losing two passes costs most while the gap is open (about 70% worse at
day 7) and the loss is almost gone once tracking resumes: the damage depends on *when* the gap falls
relative to the epoch you care about.

## 6 · Sensitivity to pass duration

At the end of the last pass, how does the plane-of-sky knowledge depend on pass length? We compare
range + Doppler with Doppler only, each with and without the per-pass Doppler bias.

```python
hrs = np.array([1, 2, 3, 4, 6, 8, 10, 12], float)

def final_sky(scn):
    return sc.knowledge(L(scn), sc.all_windows(L(scn))[-1][1])[1]

configs = {
    "range + Doppler, per-pass bias":   {},
    "range + Doppler, no bias":         dict(doppler_bias_sigma_kms=None),
    "Doppler only, per-pass bias":      dict(observable="doppler"),
    "Doppler only, no bias":            dict(observable="doppler", doppler_bias_sigma_kms=None),
}
fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
sel = hrs <= 8
for (name, kw), color in zip(configs.items(), viz.COLORS):
    y = np.array([final_sky(vary(base, length=hours(float(h)), **kw)) for h in hrs])
    slope = np.polyfit(np.log(hrs[sel]), np.log(y[sel]), 1)[0]
    ax.loglog(hrs, y, "o-", color=color, lw=2, label=f"{name} (slope {slope:.2f})")
    print(f"{name:34} sigma_sky at 4 h = {y[3]:6.2f} km, slope {slope:.2f}")
ax.set_xlabel("pass duration [h]"); ax.set_ylabel("σ plane-of-sky after last pass [km]")
ax.set_title("Sensitivity to pass duration (14 d of daily passes)")
ax.set_xticks(hrs); ax.set_xticklabels([f"{h:g}" for h in hrs]); ax.legend()
plt.show()
```

```text
range + Doppler, per-pass bias     sigma_sky at 4 h =   4.43 km, slope -1.41
range + Doppler, no bias           sigma_sky at 4 h =   3.54 km, slope -1.39
```

```text
Doppler only, per-pass bias        sigma_sky at 4 h =  17.56 km, slope -2.06
Doppler only, no bias              sigma_sky at 4 h =  14.91 km, slope -2.06
```

![figure 4](../img/ke_04.png)

Knowledge improves faster than the tracking time: σ falls like duration to the power of about −1.4
to −1.7 (information ∝ duration³ or so), because the plane-of-sky information comes from how the Doppler
changes *within* a pass, from Earth's rotation, and that variation grows with the length of the arc covered.
With range available, the per-pass bias hardly matters (range pins the line of sight). Without range, a
Doppler bias makes the knowledge noticeably worse (about 40% at 4 h), but the penalty shrinks quickly with pass length (under 15% from 6 h on), since long passes see enough of the diurnal variation to separate the bias.

## 7 · Which pass matters most?

Remove one pass at a time and compare the knowledge at the end of the last pass with the baseline.

```python
import time
t_start = time.perf_counter()
n = len(sc.all_windows(L(base)))
ref_val = final_sky(base)
loss = []
for k in range(1, n + 1):
    # compare at the same epoch: the end of the baseline's last pass
    loss.append(sc.knowledge(L(base.drop("tracking", k)), sc.all_windows(L(base))[-1][1])[1] / ref_val - 1.0)
loss = np.array(loss) * 100

fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
ax.bar(np.arange(1, n + 1), loss, color=viz.COLORS[0], width=0.65)
ax.set_xlabel("lost pass number"); ax.set_ylabel("increase of σ plane-of-sky [%]")
ax.set_title("Cost of losing a single pass (knowledge at the end of the last pass)")
ax.set_xticks(np.arange(1, n + 1))
plt.show()
print(f"{n + 1} scenarios evaluated in {time.perf_counter() - t_start:.2f} s (including building the passes)")
print("Largest single-pass losses (pass number, increase in %):",
      [(int(i + 1), round(float(loss[i]), 1)) for i in np.argsort(loss)[::-1][:3]])
```

![figure 5](../img/ke_05.png)

```text
15 scenarios evaluated in 2.19 s (including building the passes)
Largest single-pass losses (pass number, increase in %): [(14, 11.3), (13, 8.9), (12, 7.0)]
```

Passes are not equal, and what matters depends on the epoch of interest. At the end of the arc the **last**
passes are the most valuable (11% for the very last): the most recent data directly anchors the knowledge at
that epoch. An early lost pass is largely recovered by later ones (about 1.5 to 3%), the first passes a
little more costly than mid-arc ones. The same plot at another epoch looks different (for instance, a
lost pass hurts most just after it was due, as the day-7 gap in section 5 shows), so for a
schedule trade evaluate it at the epochs that matter, such as a manoeuvre or a delivery time.

## 8 · Kepler arc and Earth motion (Phase 1b)

The same scenario, same relative geometry at epoch, but now the spacecraft follows a heliocentric Kepler
arc and the Earth moves on its own orbit (obliquity-tilted station frame, pass windows centred on the
per-day transit of the *moving* line of sight). One setting changes: `dynamics="kepler"`.

```python
import time
kep = replace(base, trajectories={"probe": Trajectory(Arc("cruise", Kepler(central="sun", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial")), prior=probe.prior)})
cr = base.evolution(grid=hours(2), label="cruise (fixed Earth)")
ke = kep.evolution(grid=hours(2), label="Kepler + Earth motion")

fig = viz.evolution_figure([cr, ke], title="Cruise vs Kepler arc with Earth motion")
plt.show()

print("sigma plane-of-sky [km] / line-of-sight [km]")
print(f"{'day':>4} {'cruise':>22} {'kepler':>22}")
for d in (1, 2, 4, 7, 10, 14):
    t = d * sc.DAY
    (c_los, c_sky), (k_los, k_sky) = cr.at(t), ke.at(t)
    print(f"{d:4d} {c_sky:13.2f} /{c_los:7.3f} {k_sky:13.2f} /{k_los:7.3f}")

from gogo.core import information as I
from gogo.core.compile import compile_model
import jax, jax.numpy as jnp
m, p = compile_model(L(kep))
tg = jnp.asarray(sc.sample_times(sc.all_windows(L(kep)), L(kep).t_end, 2 * sc.HOUR))
jax.block_until_ready(I.evolution_covariance(m, p, tg, max_active=2))
t0 = time.perf_counter()
for _ in range(10):
    jax.block_until_ready(I.evolution_covariance(m, p, tg, max_active=2))
dt = (time.perf_counter() - t0) / 10
print(f"\nKepler evolution, {len(tg)} epochs: {dt * 1e3:.0f} ms (after one-time compilation)")
```

![figure 6](../img/ke_06.png)

```text
sigma plane-of-sky [km] / line-of-sight [km]
 day                 cruise                 kepler
   1        718.14 /  0.096        726.17 /  0.097
   2         19.17 /  0.002         58.22 /  0.011
   4          8.45 /  0.000          6.62 /  0.000
   7          6.46 /  0.000          4.84 /  0.000
  10          5.42 /  0.000          3.95 /  0.000
  14          4.56 /  0.000          3.19 /  0.000
```

```text

Kepler evolution, 196 epochs: 17 ms (after one-time compilation)
```

Moving the Earth on its orbit gives the tracking a longer, curved baseline, so plane-of-sky knowledge
is better at every epoch after the first day (roughly 20 to 30% here, a third on day 2). The first day is nearly the same: the
first pass sets the knowledge. The Kepler engine costs a few times more per epoch than cruise but still
evaluates the whole curve in tens of milliseconds, and gradients with respect to pass times and weights
work the same way.

## 9 · Weight varying inside a pass: weather and elevation (Phase 1c)

The information rate does not have to be constant during a pass. `Pass` takes a **weight profile**:
factors at uniformly spaced knots across the pass (linear in between), for all passes (`weight_profile`), for
chosen passes (`pass_profiles`, e.g. weather on pass 6), and optionally `elevation_weighting`, which scales the
weight by sin²(elevation) of the nominal geometry (noise growing as 1/sin(el)), normalised to 1 at the peak.
The pass keeps **one** bias whatever the profile does, so a dropout in the middle of a pass is not the same as
two shorter passes. Here 6 h passes:

```python
six = vary(base, length=hours(6))
dropout = (1, 1, 0, 0, 0, 1, 1)                 # the middle ~40% of pass 6 is lost (linear ramps)
cases = {
    "constant weight": six,
    "pass 6: weather dropout": vary(six, pass_profiles=((6, dropout),)),
    "pass 6 lost": six.drop("tracking", 6),
    "sin²(elevation) weight": vary(six, elevation_weighting=True),
}
print(cases["pass 6: weather dropout"].describe().splitlines()[-1])
evs = [c.evolution(grid=hours(2), label=k) for k, c in cases.items()]
fig = viz.evolution_figure(evs, title="Weight profiles inside a pass")
plt.show()

print("sigma plane-of-sky [km]")
print(f"{'':26}" + "".join(f"{'day ' + str(d):>10}" for d in (6.5, 7.2, 14)))
for k, c in cases.items():
    print(f"{k:26}" + "".join(f"{sc.knowledge(L(c), d * sc.DAY)[1]:10.2f}" for d in (6.5, 7.2, 14)))
```

```text
Weight       pass 6: (1, 1, 0, 0, 0, 1, 1)
```

![figure 7](../img/ke_07.png)

```text
sigma plane-of-sky [km]
                             day 6.5   day 7.2    day 14
constant weight                 3.92      3.70      2.54
```

```text
pass 6: weather dropout         4.02      3.77      2.55
pass 6 lost                     4.96      4.21      2.58
```

```text
sin²(elevation) weight          4.50      4.26      2.93
```

Losing the middle of a pass costs little (2 to 3% right afterwards, under half a percent at the end) compared
with losing the whole pass (14 to 27% right afterwards, 1.6% at the end), because what a pass tells us about
the plane of sky is the *variation* of the signature across it, which the two ends carry. An elevation roll-off
is expensive here (about 15% at every epoch): it weights down the edges of every pass, exactly the part that
matters. The next cell asks the same question directly with
gradients.

```python
import jax, jax.numpy as jnp
from gogo.core.analysis import sigma_at
from gogo.core.compile import compile_model
prof9 = vary(six, weight_profile=(1.0,) * 9)
m, p = compile_model(L(prof9))
g = np.asarray(jax.grad(lambda pf: sigma_at(m, p._replace(passes=p.passes._replace(prof=pf)), L(prof9).t_end)[1])(p.passes.prof))   # (passes, knots): d sigma_sky / d weight factor
per_pass = g.reshape(-1, 2, g.shape[1]).sum(1)                        # Doppler + range rows of each pass
x = np.linspace(0, 1, g.shape[1])
fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
for k, col in zip((0, 1, 6, 13), viz.COLORS):
    ax.plot(x, -per_pass[k] * 1e3, "o-", color=col, label=f"pass {k + 1}")
ax.set_xlabel("position inside the pass (0 = start, 1 = end)")
ax.set_ylabel("−dσ/dweight [m per unit factor]")
ax.set_title("Value of weight at each point of a pass, for the knowledge at the end of the arc")
ax.legend(); plt.show()
```

![figure 8](../img/ke_08.png)

The ends of a pass are the most valuable and the middle the least (by a factor of 10 to 30), for every pass.
Across passes the value is U-shaped: the first pass and the last ones matter most for the knowledge at the end
of the arc, the middle ones least. This is what makes schedule trades such as "shorten the pass or trim its tails?"
answerable from one gradient evaluation.

## 10 · More observables: delta-DOR and angles as discrete events (Phase 2)

Range and Doppler stream continuously, so they are passes with an information *rate*. Delta-DOR sessions and optical
images are single measurements: **discrete events**, point masses in time (`Event`). Each observable is
registered once in `gogo.core.observables` (a differentiable `h(link, state)`, its dimension and the number of
stations it uses); the engine and the scenario code know nothing about individual types.

```python
from gogo.core import observables
print(f"{'observable':>10} {'components':>11} {'stations':>9}  units")
for o in observables.observables():
    print(f"{o.name:>10} {o.dim:>11} {o.n_stations:>9}  {o.units}")
```

```text
observable  components  stations  units
     range           1         1  km
   doppler           1         1  km/s
 delta_dor           1         2  s
    angles           2         1  rad
 isl_range           1         0  km
  isl_rate           1         0  km/s
isl_angles           2         0  rad
target_angles           2         0  rad
```

Delta-DOR needs a baseline, so the scenario gets a second station. Delta-DOR sessions are placed every second day,
3.9 h before the meridian transit at station A, so that the spacecraft is above the horizon at both stations
(the elevations are checked below). Defaults for the noise are placeholders: 0.05 ns per delta-DOR delay and
1 µrad (0.2 arcsec) per angle component.

```python
two = replace(base, stations=(station, Station("station_b", lat_deg=-31.0, lon_deg=116.0)))
dd = Event(name="ddor", observable="delta_dor", stations=("station_a", "station_b"), first=days(3), every=days(2), transit_offset=hours(-3.9), sigma=5e-11)
ang = Event(name="angles", observable="angles", stations=("station_a",), first=days(1), every=days(1), transit_offset=hours(0), sigma=1e-6)
cases = {
    "range + Doppler only": two,
    "+ delta-DOR every 2 days": replace(two, sources=(tracking, dd)),
    "+ daily angle measurement": replace(two, sources=(tracking, ang)),
}
print(cases["+ delta-DOR every 2 days"].describe().splitlines()[-1])
te = [e.t for e in sc.build_events(L(cases["+ delta-DOR every 2 days"]))]
print("elevation at the delta-DOR epochs [deg] (A, B):",
      [(round(float(sc.elevation_deg(L(two), 0, t)[0])), round(float(sc.elevation_deg(L(two), 1, t)[0]))) for t in te])

evs = [c.evolution(grid=hours(2), label=k) for k, c in cases.items()]
fig = viz.evolution_figure(evs, title="Discrete events: delta-DOR and angles")
plt.show()
print("sigma plane-of-sky [km]")
print(f"{'':28}" + "".join(f"{'day ' + str(d):>9}" for d in (2.5, 4, 7, 14)))
for k, c in cases.items():
    print(f"{k:28}" + "".join(f"{sc.knowledge(L(c), d * sc.DAY)[1]:9.2f}" for d in (2.5, 4, 7, 14)))
```

```text
Events       delta_dor station_a - station_b: 6 events, sigma 5e-11 per component, first at day 3.33
elevation at the delta-DOR epochs [deg] (A, B): [(38, 13), (39, 12), (40, 11), (41, 10), (42, 9), (43, 8)]
```

![figure 9](../img/ke_09.png)

```text
sigma plane-of-sky [km]
                              day 2.5    day 4    day 7   day 14
```

```text
range + Doppler only            12.20     8.45     6.46     4.56
```

```text
+ delta-DOR every 2 days        12.20     5.48     2.11     1.37
```

```text
+ daily angle measurement       12.02     8.39     6.41     4.53
```

A delta-DOR session is a **jump**: it measures the plane-of-sky position directly, along the baseline, whereas
Doppler has to build it from the slow rotation signature of the Earth. Six sessions bring the plane-of-sky knowledge
at day 14 from 4.6 km to 1.4 km. The angle measurement is hopeless in comparison: 1 µrad is 75 km at 0.5 AU,
so a daily image barely helps. The point of the exercise is the comparison, which now takes a few lines.

```python
import jax.numpy as jnp
ce = cases["+ delta-DOR every 2 days"]
import jax
from gogo.core.analysis import sigma_at
from gogo.core.compile import compile_model
m, p = compile_model(L(ce))
end = float(sigma_at(m, p, L(ce).t_end)[1])
loss = []
for k in range(len(te)):                       # lose one session: set its weight to zero
    q = p._replace(events=p.events._replace(w=p.events.w.at[k].set(0.0)))
    loss.append(float(sigma_at(m, q, L(ce).t_end)[1]) / end - 1.0)
fig, ax = plt.subplots(figsize=(9, 4.0), constrained_layout=True)
ax.bar(np.arange(1, len(te) + 1), np.array(loss) * 100, color=viz.COLORS[0], width=0.6)
ax.set_xticks(np.arange(1, len(te) + 1)); ax.set_xticklabels([f"day {t / sc.DAY:.1f}" for t in te])
ax.set_ylabel("increase of σ plane-of-sky at day 14 [%]"); ax.set_title("Cost of losing one delta-DOR session")
plt.show()
g = jax.grad(lambda w: sigma_at(m, p._replace(events=p.events._replace(w=w)), L(ce).t_end)[1])(p.events.w)
print("d(sigma_sky)/d(log weight) per session [m]:", np.round(np.asarray(g * p.events.w) * 1e3, 1))
```

![figure 10](../img/ke_10.png)

```text
d(sigma_sky)/d(log weight) per session [m]: [-11.   -3.4  -0.2  -1.4  -7.1 -17.1]
```

The first and the last session are the most valuable for the knowledge at the end of the arc (losing the last one
costs about 2.6%), the middle ones the least. The gradient with respect to each session's weight (and to its epoch,
`g["ev_t"]`) comes from the same single evaluation as for passes.

**Adding your own observable** takes one call and no change to the engine or the scenario code:

```python
from gogo.core import observables as O
import jax.numpy as jnp

def h_my_obs(link, x):          # link.rs1, link.vs1 (and rs2, vs2 for a baseline); x = spacecraft [r, v]
    return jnp.array([...])     # one entry per component, differentiable

O.register(O.Observable("my_obs", h_my_obs, dim=1, n_stations=1, units="..."))
```

It can then be used in passes and in events through the engine (`PassTable(..., obs=O.index("my_obs"))`,
`EventTable(...)`). `tests/test_observables.py` does exactly this with a three-component toy observable and checks it
against a brute-force calculation.

## 11 · Visibility and pass placement (Phase 3.0)

Until now a pass was a fixed duration centred on the meridian transit, whether or not the spacecraft was
above the horizon. A `Pass` has `elevation_mask_deg`, `offset` (where the pass sits relative to
transit) and `length`, which becomes the **maximum** length (`None`: the whole visible arc). The window is the
requested interval intersected with the visible interval, so a pass pushed towards the horizon is cut by the
rise or set time. Rise and set come from the nominal geometry (spherical Earth, no refraction).

```python
masked = vary(base, length=None, elevation_mask_deg=20.0)
print(masked.describe().splitlines()[3])
w = sc.all_windows(L(masked))
print(f"visible arc above 20 deg: {np.mean([b - a for a, b in w[1:-1]]) / sc.HOUR:.2f} h per day; "
      f"maximum elevation {np.max(sc.elevation_deg(L(masked), 0, np.linspace(0, sc.DAY, 2000))):.0f} deg")
evs = [base.evolution(grid=hours(2), label="4 h centred on transit (no mask)"),
       masked.evolution(grid=hours(2), label="whole arc above 20 deg")]
viz.evolution_figure(evs, title="Fixed 4 h passes vs the whole visible arc")
plt.show()
```

```text
Station      station_a: lat 40.0 deg, lon 0.0 deg E
visible arc above 20 deg: 10.81 h per day; maximum elevation 70 deg
```

![figure 11](../img/ke_11.png)

Tracking the whole visible arc (about 9 h a day here) is a very different scenario from 4 h at transit. For
questions about *duration and placement* the sweep below is the natural tool: every combination of requested
duration and offset, with a 10 degree mask, evaluated at the end of the arc.

```python
from matplotlib.colors import LogNorm
durs = (2, 4, 6, 8, 10, 12)
offs = (-6, -4, -2, 0, 2, 4, 6)
S = np.full((len(durs), len(offs)), np.nan)
D = np.zeros_like(S)
for i, d in enumerate(durs):
    for j, o in enumerate(offs):
        s = vary(base, length=hours(float(d)), offset=hours(float(o)), elevation_mask_deg=10.0)
        wins = sc.all_windows(L(s))
        S[i, j] = sc.knowledge(L(s), L(s).t_end)[1]
        D[i, j] = np.mean([b - a for a, b in wins]) / sc.HOUR

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
for a, M, ttl, fmt, cmap in ((ax[0], S, "σ plane-of-sky at day 14 [km]", "{:.1f}", "Blues_r"),
                             (ax[1], D, "mean pass length actually tracked [h]", "{:.1f}", "Blues")):
    im = a.imshow(M, origin="lower", cmap=cmap, aspect="auto",
                  norm=LogNorm() if M is S else None)
    a.set_xticks(range(len(offs))); a.set_xticklabels(offs); a.set_yticks(range(len(durs))); a.set_yticklabels(durs)
    a.set_xlabel("offset of pass centre from transit [h]"); a.set_ylabel("requested pass length [h]"); a.set_title(ttl)
    for i in range(len(durs)):
        for j in range(len(offs)):
            a.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                   color="white" if (M[i, j] < np.nanmedian(M)) == (M is D) else "#14130e")
plt.show()
j0, j2 = offs.index(0), offs.index(2)
print("gain of +2 h over centred, per requested length:",
      {d: f"{(S[i, j0] / S[i, j2] - 1) * 100:.0f}%" for i, d in enumerate(durs) if d in (4, 6, 8)})
```

![figure 12](../img/ke_12.png)

```text
gain of +2 h over centred, per requested length: {4: '8%', 6: '8%', 8: '7%'}
```

Left: knowledge. Right: how long the passes really are, which shows where the horizon takes over (the bottom corners:
a 12 h pass fills the 12.5 h visible arc, and anything pushed 6 h off transit is cut by half or more). Within the
visible arc, longer is better with diminishing returns, and **placement matters at the 10% level**: here a pass 2 h
after transit beats a centred one by 7 to 8% for 4 to 8 h passes. The best offset depends on geometry, not just
on duration: with the declination changed from +20 to −20 degrees the best offset flips to slightly *before* transit
(checked outside this notebook), so placement should be explored per scenario rather than assumed centred.

**Baseline events** get the same treatment: `Event(visibility_mask_deg=...)` places each delta-DOR session at
the time when the *lowest* elevation over its stations is highest, and drops days without common visibility.

```python
auto = Event(name="ddor", observable="delta_dor", stations=("station_a", "station_b"), first=days(3), every=days(2), visibility_mask_deg=10.0, sigma=5e-11)
hand = dd                                   # section 10: transit - 3.9 h
for name, ev in (("transit - 3.9 h (section 10)", hand), ("best common elevation", auto)):
    s_ = replace(two, sources=(tracking, ev))
    Ls = L(s_)
    t_ = sc.event_times(Ls, Ls.events[0])
    el = [(round(float(sc.elevation_deg(Ls, 0, t)[0])), round(float(sc.elevation_deg(Ls, 1, t)[0]))) for t in t_[:3]]
    print(f"{name:30} elevations (A, B) of the first events: {el}   sigma_sky at day 14: {sc.knowledge(Ls, Ls.t_end)[1]:.2f} km")
```

```text
transit - 3.9 h (section 10)   elevations (A, B) of the first events: [(38, 13), (39, 12), (40, 11)]   sigma_sky at day 14: 1.37 km
best common elevation          elevations (A, B) of the first events: [(25, 25), (25, 25), (25, 25)]   sigma_sky at day 14: 1.14 km
```

## Notes and next steps

* **Formal covariance:** results assume linearised, white measurement noise plus the per-pass biases;
  calibrate against a full orbit determination before quoting absolute numbers.
* **Model:** sections 1 to 7 use constant-velocity cruise and a fixed Earth centre, section 8 a Kepler arc with
  Earth motion, section 9 weights varying inside a pass, section 10 delta-DOR and angle events. Section 11 adds elevation masks, pass placement and visible-baseline events (Phase 3.0). Next: gradient-based
  sweeps and missing-pass analysis, several stations over long arcs, process noise and flybys (see `ROADMAP.md`).
* **Speed:** everything here runs on the JAX engine, which evaluates a whole knowledge curve in milliseconds
  and provides gradients with respect to pass start, end, duration and accuracy.
