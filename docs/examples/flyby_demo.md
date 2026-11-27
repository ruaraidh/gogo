<!-- generated from flyby_demo.ipynb by nb2md.py -->
# gogo · example: a planetary flyby — B-plane knowledge, optical navigation and when the linear analysis fails

A generic interplanetary mission (all numbers are placeholders, none is a real mission) flies by Venus on day 60. This notebook
shows

1. how a flyby is described and what the patched-conic model does,
2. the knowledge of the spacecraft state and of the **B-plane** (the plane through the planet's centre perpendicular to the
   incoming asymptote: where the spacecraft is aimed) as radio tracking accumulates,
3. what the flyby does to a position error (the **amplification** of the state transition matrix),
4. the value of **onboard optical navigation** (images of the planet) when the radio tracking is poor,
5. a **linearity check**: a Monte Carlo of the non-linear map against the linear covariance, which flags the epochs at which the
   linear analysis can not be trusted,
6. the same radio schedule for Venus, Mars and the Earth.

Contents
1. The scenario and the nominal flyby
2. Knowledge through the encounter
3. The B-plane
4. What the flyby does to an error
5. Optical navigation
6. Linearity
7. Venus, Mars, Earth
8. Notes

## 1 · The scenario and the nominal flyby

The flyby is *designed* from its encounter: `Flyby` gives the planet, the time of the periapsis, the excess velocity
$v_\infty$ and its direction (relative to the planet's own heliocentric velocity), and the aim point $(B\cdot T, B\cdot R)$ in the
B-plane. The planetocentric hyperbola follows, and the heliocentric state at the epoch is found by propagating backwards, so the
estimated state is, as always, the state at $t=0$. The planetocentric arc runs between two **fixed epochs**, where the
spacecraft crosses the sphere of influence on the way in and on the way out (the patch epochs); before and after it the
motion is heliocentric. The state is continuous across the patches, so the state transition matrix is the chain of the three
two-body ones.

```python
import sys, pathlib
root = pathlib.Path.cwd()
if not (root / "gogo").exists():
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from dataclasses import replace

from gogo import Scenario, Station, Trajectory, Flyby, Prior, Pass, Event, viz, flyby as F
from gogo import scenario as sc
from gogo.core import bplane as B
from gogo.core.compile import compile_model
from gogo.units import days, hours
from gogo.settings import PLANETS
DAY, HOUR = 86400.0, 3600.0
viz.apply_style()
C = viz.COLORS

stations = (Station("station_a", lat_deg=40.0, lon_deg=0.0), Station("station_b", lat_deg=-31.0, lon_deg=116.0))

# range 1 m and Doppler 0.1 mm/s per 60 s, a 4-hour pass per station per day, Doppler bias 0.1 mm/s per pass
tracking = tuple(Pass.preset("deep_space", name=s.name, observable="doppler+range", station=s.name, length=hours(4)) for s in stations)

# the nominal trajectory is designed from the encounter: Venus at day 60, 5 km/s excess speed, aimed 15000 km off in the B-plane
flyby = Flyby(planet="venus", encounter=days(60), v_inf_kms=5.0, b_t_km=15000.0, b_r_km=0.0)
prior = Prior(position_km=1e3, velocity_kms=1e-3)

scn = Scenario(trajectories={"probe": Trajectory(flyby, prior=prior)}, stations=stations, sources=tracking, start="2030-01-01T00:00:00", duration=days(70))
print(scn.describe())
d = F.design(scn.lowered())
print()
print(f"periapsis radius {d.periapsis_km:.0f} km, altitude {d.periapsis_km - d.radius_km:.0f} km, e = {d.e:.3f}, turn {d.turn_deg:.1f} deg")
print(f"patch epochs: day {d.t_in / DAY:.3f} and day {d.t_out / DAY:.3f}  (planetocentric arc {(d.t_out - d.t_in) / DAY:.2f} d)")
```

```text
Epoch        2030-01-01T00:00:00 to 2030-03-12T00:00:00 UTC (70 d); Greenwich sidereal angle at the start 100.69 deg
Spacecraft   heliocentric arc to a venus flyby: periapsis at day 60, v_inf 5 km/s, B = (15000, 0) km (B.T, B.R), periapsis radius 6851 km (800 km altitude), turn 81.8 deg
Patched conic  planetocentric arc from day 58.67 to day 61.33; state at the epoch 0.95 AU from the Sun
Prior (1s)   position 1000 km/axis, velocity 1 m/s/axis
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Station      station_b: lat -31.0 deg, lon 116.0 deg E
Tracking     station_a: passes of 4 h centred on meridian transit, every sidereal day, 70 passes in 70 d, first transit 8.7 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass
Tracking     station_b: passes of 4 h centred on meridian transit, every sidereal day, 71 passes in 70 d, first transit 0.9 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass

periapsis radius 6851 km, altitude 800 km, e = 1.527, turn 81.8 deg
patch epochs: day 58.670 and day 61.330  (planetocentric arc 2.66 d)
```

```python
# the nominal planetocentric trajectory in the plane of the hyperbola, and the B-plane geometry
m, _ = compile_model(scn.lowered())
t = np.unique(np.concatenate([np.linspace(d.t_in, d.t_out, 300), d.t_peri + np.linspace(-6, 6, 400) * HOUR]))
xs = B.relative_to_planet(m, t)          # one compiled, vectorised call (a Python loop over epochs takes minutes)
hy = F.hyperbola(jnp.asarray(d.x_in), d.mu_planet)
ph, qh = np.asarray(hy["p_hat"]), np.asarray(hy["q_hat"])
X, Y = xs[:, :3] @ ph, xs[:, :3] @ qh

fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1]})
ax[0].plot(X / 1e3, Y / 1e3, color=C[0], lw=2)
ax[0].add_patch(plt.Circle((0, 0), d.radius_km / 1e3, color="#d9d7d0", ec=viz.INK2))
ax[0].plot([X[0] / 1e3], [Y[0] / 1e3], "o", color=C[0]); ax[0].plot([X[-1] / 1e3], [Y[-1] / 1e3], "s", color=C[0])
ax[0].set_aspect("equal"); ax[0].set_xlim(-450, 100); ax[0].set_xlabel("toward periapsis [10³ km]"); ax[0].set_ylabel("[10³ km]")
ax[0].set_title("Planetocentric arc (patch to patch)")
ax[1].plot(X / 1e3, Y / 1e3, color=C[0], lw=2)
ax[1].add_patch(plt.Circle((0, 0), d.radius_km / 1e3, color="#d9d7d0", ec=viz.INK2))
ax[1].set_xlim(-40, 40); ax[1].set_ylim(-40, 40); ax[1].set_aspect("equal")
ax[1].set_title("Close to the planet")
ax[1].set_title("Close to the planet"); ax[1].set_xlabel("[10³ km]")
plt.show()
```

![figure 1](../img/fl_01.png)

## 2 · Knowledge through the encounter

Two stations, one 4-hour pass per station and day (range 1 m and Doppler 0.1 mm/s per 60 s samples, a Doppler bias of
0.1 mm/s per pass), prior $1000$ km and $1$ m/s per axis. `sc.evolution` gives the heliocentric position knowledge as before; the
B-plane knowledge comes from `flyby.bplane_evolution`. Both are plotted with the usual conventions (full colour during passes, light
between passes, markers at the pass edges).

```python
ev = scn.evolution(grid=hours(2), covariance=True)
be = F.bplane_evolution(scn.lowered(), t_grid=ev.t)

fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
for q, c in zip(("radial", "along", "cross"), C):
    viz.plot_evolution(ax[0], ev, q, c, lw=2)
ax[0].set_yscale("log"); ax[0].set_ylabel("σ position [km]"); ax[0].set_title("Heliocentric position knowledge: radial (blue), along-track (orange), cross-track (aqua)")
for k, (q, lab) in enumerate((("bt", "σ B·T"), ("br", "σ B·R"))):
    viz.plot_evolution(ax[1], be.as_evolution(scn.lowered(), q), "sky", C[k], lw=2)
ax[1].set_yscale("log"); ax[1].set_ylabel("σ B-plane [km]"); ax[1].set_xlabel("days since epoch")
ax[1].set_title("B-plane knowledge: B·T (blue), B·R (orange)")
for a in ax:
    a.axvspan(d.t_in / DAY, d.t_out / DAY, color="#8a897f", alpha=0.18, lw=0)
plt.show()

for day in (5, 20, 40, 58, 59.9, 60.5, 62, 70):
    i = min(np.searchsorted(be.t, day * DAY), len(be.t) - 1)
    print(f"day {be.t[i] / DAY:5.1f}   σ(B·T) {be.sigma_bt[i]:9.4f} km   σ(B·R) {be.sigma_br[i]:9.4f} km   σ(time of periapsis) {be.sigma_tof[i]:8.4f} s   "
          f"σ(RTN) = {np.round(ev.sigma_rtn[min(np.searchsorted(ev.t, day * DAY), len(ev.t) - 1)], 4)} km")
```

![figure 2](../img/fl_02.png)

```text
day   5.0   σ(B·T)    1.3997 km   σ(B·R)    1.8761 km   σ(time of periapsis)   0.1974 s   σ(RTN) = [0.0943 0.1184 0.1525] km
day  20.0   σ(B·T)    0.1760 km   σ(B·R)    0.2666 km   σ(time of periapsis)   0.0178 s   σ(RTN) = [0.0074 0.039  0.0931] km
day  40.0   σ(B·T)    0.0084 km   σ(B·R)    0.0142 km   σ(time of periapsis)   0.0006 s   σ(RTN) = [0.0011 0.0019 0.009 ] km
day  58.0   σ(B·T)    0.0005 km   σ(B·R)    0.0033 km   σ(time of periapsis)   0.0001 s   σ(RTN) = [0.0004 0.0004 0.0036] km
day  59.9   σ(B·T)    0.0004 km   σ(B·R)    0.0033 km   σ(time of periapsis)   0.0001 s   σ(RTN) = [0.0003 0.0004 0.0029] km
day  60.5   σ(B·T)    0.0000 km   σ(B·R)    0.0002 km   σ(time of periapsis)   0.0000 s   σ(RTN) = [0.0001 0.0003 0.003 ] km
day  62.0   σ(B·T)    0.0000 km   σ(B·R)    0.0002 km   σ(time of periapsis)   0.0000 s   σ(RTN) = [0.0003 0.001  0.0111] km
day  70.0   σ(B·T)    0.0000 km   σ(B·R)    0.0000 km   σ(time of periapsis)   0.0000 s   σ(RTN) = [0.0002 0.0008 0.0091] km
```

Reading the figure: the line-of-sight and plane-of-sky structure of the earlier examples is there (Doppler and range fix the line of sight
at once, the plane of sky only after the geometry has changed). The B-plane knowledge before the encounter is of order 0.1 km
($B\cdot T$) to 0.15 km ($B\cdot R$) at day 58; the radial/along/cross position knowledge there is the same order. Tracking through
the encounter (day 58.7 to 61.3, grey) then improves the B-plane knowledge by orders of magnitude, because the bending of the trajectory by the planet is
measured by the same data: after the flyby the position and velocity are known to metres, and the B-plane coordinates *retrodicted* from them to
millimetres, since a small change of the aim changes the exit direction by a lot (the lever arm of the 8 days of travel after the encounter).

## 3 · The B-plane

The B-plane is where flyby people look: $B\cdot T$ and $B\cdot R$ set the periapsis radius, the plane of the hyperbola and so the
turn, and the **linearised time of flight** (here the time of periapsis passage) sets when. The covariance of $(B\cdot T,
B\cdot R, T_p)$ is $J\,P_q\,J^\top$ with $J$ the autodiff Jacobian of the whole map (heliocentric arc, patch, hyperbola elements). The grey
disc is the impact cross-section of the planet: a spacecraft whose B-vector is inside it hits the planet.

```python
fig, ax = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
els = [(f"day {dd}", scn.bplane(days(dd)).ellipse(0), c) for dd, c in ((2, C[3]), (10, C[1]), (30, C[2]), (58, C[0]))]
viz.plot_bplane(ax[0], d, els, lim=5000.0)
ax[0].set_title("1σ B-plane ellipses at 2, 10, 30 and 58 days")
els2 = [(f"day {dd}", scn.bplane(days(dd)).ellipse(0), c) for dd, c in ((30, C[2]), (58, C[0]), (59.5, C[1]), (60.5, C[3]))]
viz.plot_bplane(ax[1], d, els2, lim=3.0)
ax[1].set_title("close to the aim point (±3 km)")
plt.show()
```

![figure 3](../img/fl_03.png)

## 4 · What the flyby does to an error

Across the planetocentric arc an error at the entry patch is mapped to the exit patch by the 6×6 state transition matrix. Its
singular values and the norms of its blocks say how much the flyby amplifies position and velocity errors. The matrix is
symplectic (determinant 1): the flyby stretches some directions and squeezes others.

```python
amp = scn.amplification()
print(f"position gain  ||d r_out / d r_in||   = {amp.position_gain:6.1f}")
print(f"velocity gain  ||d v_out / d v_in||   = {amp.velocity_gain:6.1f}")
print(f"coupling       ||d r_out / d v_in||   = {amp.coupling:.3g} s")
print("singular values of the 6×6 matrix:", np.array2string(amp.singular_values, precision=3))
print(f"determinant = {np.linalg.det(amp.phi):.6f}")
i_in, i_out = np.searchsorted(ev.t, d.t_in), np.searchsorted(ev.t, d.t_out) + 1
print(f"\nposition knowledge (RTN, km) just before the entry patch: {np.round(ev.sigma_rtn[i_in - 1], 4)}")
print(f"                                 just after the exit patch: {np.round(ev.sigma_rtn[i_out], 4)}")
```

```text
position gain  ||d r_out / d r_in||   =   42.6
velocity gain  ||d v_out / d v_in||   =   42.6
coupling       ||d r_out / d v_in||   = 5.26e+06 s
singular values of the 6×6 matrix: [5.260e+06 4.967e+06 2.149e+05 4.654e-06 2.013e-07 1.901e-07]
determinant = 1.000000

position knowledge (RTN, km) just before the entry patch: [0.0004 0.0004 0.0035]
                                 just after the exit patch: [0.0002 0.0007 0.008 ]
```

## 5 · Optical navigation

A small spacecraft with one station, **Doppler only** (1 mm/s per 60 s, a 2-hour pass per day) knows the B-plane poorly. Images of
the planet against the stars measure its direction from the spacecraft (`target_angles`: an onboard observable
of the known planet ephemeris, two angles per image) and with the distance shrinking each image constrains the position
across the line of sight better and better. Daily images from day 52 with $10\,\mu$rad or $3\,\mu$rad per component:

```python
poor = (Pass.preset("deep_space", name="poor", observable="doppler", station="station_a", length=hours(2), doppler_sigma_kms=1e-6, doppler_bias_sigma_kms=1e-6),)
def images(sigma, first=52.0):
    return (Event(name="images", observable="target_angles", stations=(), times=tuple(days(float(k)) for k in np.arange(first, 59.1, 1.0)), sigma=sigma),)

weak = replace(scn, stations=stations[:1], sources=poor)                  # one station, Doppler only
cases = {"radio only (1 mm/s Doppler, one station)": weak,
         "+ daily images, 10 µrad": replace(weak, sources=(*poor, *images(1e-5))),
         "+ daily images, 3 µrad": replace(weak, sources=(*poor, *images(3e-6)))}
fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
res = {}
for (name, s), c in zip(cases.items(), C):
    b = s.bplane_evolution(grid=hours(12))
    res[name] = b
    viz.plot_evolution(ax, b.as_evolution(s.lowered(), "b"), "sky", c, lw=2.2)
ax.set_yscale("log"); ax.set_xlabel("days since epoch"); ax.set_ylabel("σ(B) = RSS of B·T and B·R [km]")
ax.set_title("B-plane knowledge with a weak radio link, with and without images of the planet")
ax.legend([plt.Line2D([], [], color=c, lw=2.2) for c in C[:3]], list(cases), loc="upper right")
plt.show()
for name, b in res.items():
    print(f"{name:45s}", "  ".join(f"day {dd}: {b.sigma_b[min(np.searchsorted(b.t, dd * DAY), len(b.t) - 1)]:8.2f} km" for dd in (51.9, 55, 58, 59.5)))
```

![figure 4](../img/fl_04.png)

```text
radio only (1 mm/s Doppler, one station)      day 51.9:    40.01 km  day 55:    36.71 km  day 58:    34.79 km  day 59.5:    32.01 km
+ daily images, 10 µrad                       day 51.9:    40.01 km  day 55:    13.98 km  day 58:     6.95 km  day 59.5:     4.34 km
+ daily images, 3 µrad                        day 51.9:    40.01 km  day 55:     7.16 km  day 58:     3.15 km  day 59.5:     1.74 km
```

## 6 · Linearity

The covariance of a linear analysis is only right if the map from the parameters to the quantity of interest is nearly linear over
the size of the uncertainty. `linearity_check` draws samples from the parameter covariance at an epoch, maps each through the
**full non-linear patched-conic propagation**, and compares with the linear prediction. `index` is the rms difference over the
rms linear deviation (0: linear); `impact_fraction` is the fraction of samples whose periapsis radius is inside the planet.

Two outputs matter: the **B-plane** coordinates (the aim) and the **state after the flyby** (here at day 65). Here the aim is **close**:
$B\cdot T = 14\,000$ km, a periapsis only about 55 km above the surface, with the weak radio link, with and without images.

```python
close = dict(b_t_km=14000.0, b_r_km=0.0)
s_close = replace(scn, stations=stations[:1], sources=poor, trajectories={"probe": Trajectory(replace(flyby, **close), prior=prior)})
s_img = replace(s_close, sources=(*poor, *images(1e-5)))
dc = F.design(s_close.lowered())
print(f"periapsis altitude {dc.periapsis_km - dc.radius_km:.0f} km, impact parameter of the planet "
      f"{np.sqrt(dc.radius_km**2 + 2*dc.mu_planet*dc.radius_km/dc.v_inf_kms**2):.0f} km, aim |B| = {np.hypot(dc.b_t_km, dc.b_r_km):.0f} km\n")
epochs = (5, 20, 40, 51.9, 55, 58)
rows = []
for dd in epochs:
    r = {}
    for tag, s in (("radio", s_close), ("images", s_img)):
        r[tag, "B"] = s.linearity_check(at=days(dd), samples=3000, tolerance=0.05)
        r[tag, "x"] = s.linearity_check(at=days(dd), output="state", after=days(65), samples=3000, tolerance=0.05)
    rows.append(r)
    print(f"day {dd:5.1f}  radio only:  B-plane σ {np.hypot(*r['radio', 'B'].sigma_lin[:2]):8.1f} km, index {r['radio', 'B'].index:6.3f} | state at day 65: σ {np.linalg.norm(r['radio', 'x'].sigma_lin[:3]):9.0f} km, "
          f"index {r['radio', 'x'].index:6.3f} (linear: {r['radio', 'x'].linear}) | impacts {r['radio', 'B'].impact_fraction:5.1%}")
    print(f"            + images:    B-plane σ {np.hypot(*r['images', 'B'].sigma_lin[:2]):8.1f} km, index {r['images', 'B'].index:6.3f} | state at day 65: σ {np.linalg.norm(r['images', 'x'].sigma_lin[:3]):9.0f} km, "
          f"index {r['images', 'x'].index:6.3f} (linear: {r['images', 'x'].linear}) | impacts {r['images', 'B'].impact_fraction:5.1%}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
ax[0].plot(epochs, [r["radio", "x"].index for r in rows], "o-", color=C[0], label="state at day 65, radio only")
ax[0].plot(epochs, [r["images", "x"].index for r in rows], "o-", color=C[1], label="state at day 65, + images")
ax[0].plot(epochs, [r["radio", "B"].index for r in rows], "s--", color=C[0], alpha=0.5, label="B-plane, radio only")
ax[0].axhline(0.05, color=viz.INK2, ls=":"); ax[0].set_yscale("log"); ax[0].set_xlabel("epoch of the knowledge [days]"); ax[0].set_ylabel("nonlinearity index")
ax[0].set_title("Linear covariance vs Monte Carlo (dotted: tolerance)"); ax[0].legend(fontsize=8)
ax[1].plot(epochs, [100 * r["radio", "B"].impact_fraction for r in rows], "o-", color=C[0], label="radio only")
ax[1].plot(epochs, [100 * r["images", "B"].impact_fraction for r in rows], "o-", color=C[1], label="+ images")
ax[1].set_xlabel("epoch of the knowledge [days]"); ax[1].set_ylabel("samples that hit the planet [%]"); ax[1].set_title("Impact probability of the sampled B-planes"); ax[1].legend()
plt.show()
```

```text
periapsis altitude 55 km, impact parameter of the planet 13925 km, aim |B| = 14000 km
```

```text
day   5.0  radio only:  B-plane σ   3473.9 km, index  0.015 | state at day 65: σ    552554 km, index  0.296 (linear: False) | impacts 45.6%
            + images:    B-plane σ   3473.9 km, index  0.015 | state at day 65: σ    552554 km, index  0.296 (linear: False) | impacts 45.6%
```

```text
day  20.0  radio only:  B-plane σ    503.1 km, index  0.002 | state at day 65: σ     79996 km, index  0.047 (linear: True) | impacts 38.8%
            + images:    B-plane σ    503.1 km, index  0.002 | state at day 65: σ     79996 km, index  0.047 (linear: True) | impacts 38.8%
```

```text
day  40.0  radio only:  B-plane σ     83.6 km, index  0.000 | state at day 65: σ     13280 km, index  0.008 (linear: True) | impacts  0.6%
            + images:    B-plane σ     83.6 km, index  0.000 | state at day 65: σ     13280 km, index  0.008 (linear: True) | impacts  0.6%
```

```text
day  51.9  radio only:  B-plane σ     40.0 km, index  0.000 | state at day 65: σ      6350 km, index  0.004 (linear: True) | impacts  0.0%
            + images:    B-plane σ     40.0 km, index  0.000 | state at day 65: σ      6350 km, index  0.004 (linear: True) | impacts  0.0%
```

```text
day  55.0  radio only:  B-plane σ     36.7 km, index  0.000 | state at day 65: σ      5826 km, index  0.003 (linear: True) | impacts  0.0%
            + images:    B-plane σ     14.0 km, index  0.000 | state at day 65: σ      2220 km, index  0.001 (linear: True) | impacts  0.0%
```

```text
day  58.0  radio only:  B-plane σ     34.8 km, index  0.000 | state at day 65: σ      5521 km, index  0.003 (linear: True) | impacts  0.0%
            + images:    B-plane σ      7.0 km, index  0.000 | state at day 65: σ      1106 km, index  0.001 (linear: True) | impacts  0.0%
```

![figure 5](../img/fl_05.png)

## 7 · Venus, Mars, Earth

The same two-station radio schedule (section 2) for a flyby of each planet on day 60 at $v_\infty = 5$ km/s. The approach direction
(azimuth in the planet's orbit plane from its heliocentric velocity: 0° along its motion, 180° against it) is set so that the
heliocentric orbit is bound: from Earth the spacecraft arrives at Venus faster than Venus and at Mars slower than Mars.

```python
setups = {"venus": dict(approach_az_deg=0.0, b_t_km=15000.0), "mars": dict(approach_az_deg=180.0, b_t_km=15000.0),
          "earth": dict(approach_az_deg=0.0, b_t_km=25000.0)}
print(f"{'planet':7s} {'altitude':>9s} {'turn':>7s} {'gain':>6s} {'σ(B) day 58 [km]':>17s} {'σ(B) day 59.9':>14s} {'σ sky day 70 [m]':>17s}")
for name, kw in setups.items():
    s = replace(scn, trajectories={"probe": Trajectory(Flyby(planet=name, encounter=days(60), v_inf_kms=5.0, **kw), prior=prior)})
    dd = F.design(s.lowered())
    a = s.amplification()
    b = s.bplane_evolution(grid=hours(12))
    k = lambda day: b.sigma_b[min(np.searchsorted(b.t, day * DAY), len(b.t) - 1)]
    print(f"{name:7s} {dd.periapsis_km - dd.radius_km:8.0f}km {dd.turn_deg:6.1f}° {a.position_gain:6.1f} {k(58):17.3f} {k(59.9):14.3f} {1e3 * sc.knowledge(s.lowered(), 70 * DAY)[1]:17.2f}")
```

```text
planet   altitude    turn   gain  σ(B) day 58 [km]  σ(B) day 59.9  σ sky day 70 [m]
```

```text
venus        800km   81.8°   42.6             0.003          0.003              9.10
```

```text
mars        9988km   13.0°    9.7             0.879          0.502            132.46
```

```text
earth       7329km   65.1°   35.2             0.011          0.002             19.21
```

## 8 · Notes
* **Model.** Patched conic with fixed patch epochs: heliocentric two-body arc, planetocentric two-body hyperbola, heliocentric arc.
  Propagation is by universal variables, differentiated by autodiff; hyperbolic arcs use a starting value from the hyperbolic Kepler equation
  and converge in a few iterations. Independent check: DOP853 integration of the same patched model (`reference.FlybyModel`).
* **B-plane axes:** $S$ = incoming asymptote, $T = S \times \hat k / |S\times\hat k|$ with $\hat k$ ecliptic north, $R = S \times T$.
* **Known limits:** no manoeuvres or random accelerations in a flyby scenario yet; one spacecraft; the Sun's pull inside the planet's sphere of
  influence and the planet's pull outside are ignored (the patched-conic assumption); no oblateness or atmosphere; a planet is a point mass on a Kepler orbit;
  optical pointing, camera biases and image-processing errors are not modelled (the `target_angles` sigma should include them); the RTN axes in the
  heliocentric plots are Sun-centred, also inside the planet's sphere of influence.
* **Reference solver:** the Phase 0 explicit solver supports the flyby dynamics (range, Doppler and `target_angles` events); B-plane maps and the linearity check are engine functions.
