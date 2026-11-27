<!-- generated from asteroid_demo.ipynb by nb2md.py -->
# gogo · example: proximity operations around an asteroid

A spacecraft orbits a small body (all numbers are placeholders, none is a real mission). The body is on a heliocentric Kepler orbit
that is **not well known**; its gravitational parameter GM is known to 50 %; the spacecraft feels the body's point-mass gravity and
cannonball solar radiation pressure whose scale Cr is also uncertain. The question: **how well are the spacecraft's orbit around the body,
GM, Cr and the body's own heliocentric state known after 30 days, with Earth tracking alone and with onboard lidar and optical
navigation added?**

How it is modelled (details in *principles / proximity*): two bodies in the engine, the spacecraft as an arc **relative to the body**
integrated numerically with GM and Cr as estimated parameters, the body as a heliocentric Kepler arc. Earth range/Doppler sees
the sum of the two; lidar range and optical angles to the body centre see only the relative state, so they separate them.

Contents
1. Scenario
2. Knowledge evolution
3. Evolution of the body state, the relative state and GM
4. What each measurement buys
5. How much onboard data, and does the GM prior matter?
6. Notes

## 1 · Scenario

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

from gogo import Scenario, Station, Trajectory, Arc, Proximity, Prior, Pass, SmallBody, Srp, proximity as X, viz
from gogo.core import information as I
from gogo.core.compile import compile_model
from gogo.settings import AU
from gogo.units import days, hours, seconds
DAY = 86400.0
viz.apply_style()

# the body: heliocentric Kepler elements (a [km], e, i, Omega, omega, M [deg]) and an uncertain state at the epoch; GM known to 50 %
small_body = SmallBody(name="asteroid", kepler=(1.1 * AU, 0.2, 5.0, 60.0, 100.0, 210.0), axes="ecliptic", prior_sigma=(100.0, 1e-5),
                       gm_km3s2=5e-9, gm_rel_sigma=0.5)
# the spacecraft: a terminator orbit around the body (normal along the Sun direction, so the radiation pressure does not pump the eccentricity), a = 1.5 km
orbit = Proximity(kepler=X.terminator_elements(small_body, a_km=1.5, e=0.02), axes="ecliptic", small_body=small_body,
                  srp=Srp(cr=1.0, cr_sigma=0.2, area_to_mass_m2kg=0.005))
probe = Trajectory(Arc("orbit", orbit), prior=Prior(position_km=0.05, velocity_kms=1e-6))

station = Station("station_a", lat_deg=40.0, lon_deg=0.0)
ground = Pass.preset("deep_space", name="ground", observable="doppler+range", station="station_a", length=hours(6))        # range 1 m, Doppler 0.1 mm/s, 6 h a day
onboard = Pass(name="onboard", observable="range+angle", between=("probe", "asteroid"), length=hours(6), every=hours(24),     # lidar 0.1 m, optical centroiding 100 urad
               range_sigma_km=1e-4, angle_sigma_rad=1e-4, sample=seconds(600))

scn = Scenario(trajectories={"probe": probe}, stations=(station,), sources=(ground, onboard), start="2030-01-01T00:00:00", duration=days(30))
print(scn.describe())
from gogo.model import initial_state
print("distance to Earth at the epoch: %.2f AU" % (np.linalg.norm(initial_state(scn.lowered())[:3]) / 1.495978707e8))
```

```text
Epoch        2030-01-01T00:00:00 to 2030-01-31T00:00:00 UTC (30 d); Greenwich sidereal angle at the start 100.69 deg
Small body   heliocentric orbit at 1.30 AU from the Sun, 1.75 AU from the Earth (RA 330.4, Dec -15.5 deg); prior 100 km, 0.01 m/s per axis
Spacecraft   1.47 km from the body, relative orbit e = 0.020, period 1.89 d; relative prior 50 m, 1 mm/s per axis
Dynamics     point-mass gravity of the body, GM = 5e-09 km^3/s^2 (prior 50%) + cannonball SRP, Cr = 1 +- 0.2, area/mass 0.005 m^2/kg (estimated: GM, Cr)
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Tracking     station_a: passes of 6 h centred on meridian transit, every sidereal day, 30 passes in 30 d, first transit 15.3 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass
Link         probe -> asteroid: range [km] 0.0001, bearing [rad] 0.0001 per 600 s, 6 h every 24 h, 30 windows
distance to Earth at the epoch: 1.75 AU
```

The nominal relative orbit stays bound for the 30 days (a terminator orbit; an orbit in a plane that contains the Sun direction would have its eccentricity pumped by the radiation pressure within a few weeks):

```python
m, _ = compile_model(scn.lowered())
t = np.arange(0, 30.01, 1.0) * DAY
x = np.asarray(I.nominal_states(m, jnp.asarray(t)))
rel = x[:, :3] - x[:, 6:9]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(t / DAY, np.linalg.norm(rel, axis=1), color=viz.COLORS[0])
ax.set_xlabel("day"); ax.set_ylabel("distance to the body centre [km]"); ax.set_ylim(0, None)
plt.show()
```

![figure 1](../img/ast_01.png)

## 2 · Knowledge evolution

Position knowledge of the spacecraft **relative to the body** (RSS of the three axes), after the data up to each time. Solid, full colour
during passes; lighter between them.

```python
cases = {"Earth tracking only": replace(scn, sources=(ground,)), "+ optical": replace(scn, sources=(ground, replace(onboard, observable="angle", range_sigma_km=None))),
         "+ optical and lidar": scn}
evs = {k: s.evolution(grid=hours(12), covariance=True) for k, s in cases.items()}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
for k, (name, ev) in enumerate(evs.items()):
    col = viz.COLORS[k]
    viz.plot_evolution(ax[0], ev, np.linalg.norm(ev.relative("asteroid", "probe").sigmas()[:, :3], axis=1) * 1e3, col)
    viz.plot_evolution(ax[1], ev, np.linalg.norm(ev.body("asteroid").sigmas()[:, :3], axis=1), col)
    ax[0].plot([], [], color=col, label=name)
for a in ax:
    a.set_yscale("log"); a.set_xlabel("day")
ax[0].set_ylabel("spacecraft relative to the body [m]"); ax[1].set_ylabel("body heliocentric position [km]")
ax[0].legend(); plt.show()
```

![figure 2](../img/ast_02.png)

## 3 · Evolution of the body state, the relative state and GM

Three views of what the data teach, after the data up to each time: the **heliocentric state of the body** (position and velocity RSS,
RTN axes of its orbit), the **state of the spacecraft relative to the body** (the cross-covariance counts), and the **estimated dynamics
parameters**, GM (relative) and the SRP scale Cr. The same three cases as above.

```python
def parameters(s, ev):
    "1-sigma of GM (relative) and Cr at the times of ev, from the parameter covariance after the data up to each time"
    mm, src = compile_model(s.lowered())
    g = mm.registry.slice_of("dynamics").start                          # GM, then Cr
    gm0 = float(mm.trajectory.p_nom[g])
    out = []
    for t in ev.t:
        P = np.asarray(I.physical_covariance(mm, src, float(t)))
        out.append((np.sqrt(P[g, g]) / gm0, np.sqrt(P[g + 1, g + 1])))
    return np.array(out)

par = {k: parameters(s, evs[k]) for k, s in cases.items()}
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), constrained_layout=True)
for k, (name, ev) in enumerate(evs.items()):
    col = viz.COLORS[k]
    b, r = ev.body("asteroid").sigmas(), ev.relative("asteroid", "probe").sigmas()
    viz.plot_evolution(ax[0, 0], ev, np.linalg.norm(b[:, :3], axis=1), col)                  # km
    viz.plot_evolution(ax[1, 0], ev, np.linalg.norm(b[:, 3:], axis=1) * 1e6, col)            # mm/s
    viz.plot_evolution(ax[0, 1], ev, np.linalg.norm(r[:, :3], axis=1) * 1e3, col)            # m
    viz.plot_evolution(ax[1, 1], ev, np.linalg.norm(r[:, 3:], axis=1) * 1e6, col)            # mm/s
    viz.plot_evolution(ax[0, 2], ev, par[name][:, 0], col)
    viz.plot_evolution(ax[1, 2], ev, par[name][:, 1], col)
    ax[0, 0].plot([], [], color=col, label=name)
titles = [["body heliocentric position [km]", "spacecraft relative to the body: position [m]", "GM, relative 1-sigma"],
          ["body heliocentric velocity [mm/s]", "spacecraft relative to the body: velocity [mm/s]", "Cr, 1-sigma (prior 0.2)"]]
for i in range(2):
    for j in range(3):
        ax[i, j].set_yscale("log"); ax[i, j].set_ylabel(titles[i][j]); ax[i, j].set_xlabel("day")
ax[0, 0].legend(); plt.show()
```

![figure 3](../img/ast_03.png)

Reading the figure: the body's heliocentric state is learned from Earth tracking only, so the three cases end up together (the onboard data
add little there). The relative state is where the onboard data act: optical angles alone improve the relative position by more than an order of magnitude, and adding lidar range gives another factor 3 to 4 and, above all, a factor 20 on GM (the range fixes the orbit size). GM is
learned through the orbital period of the spacecraft around the body, so it needs the relative orbit to be tracked well; Cr through the
slow drift of the orbit under the radiation pressure, which accumulates over the 30 days.

## 4 · What each measurement buys

At day 30 (formal 1-sigma, relative position in mm along the ecliptic axes; the numbers follow the placeholder noise values). GM and Cr from the parameter covariance, the relative state from the cross-covariance of the two bodies.

```python
def row(name, s):
    pk = X.parameter_knowledge(s.lowered(), 30 * DAY)
    c = s.covariance(days(30), body="probe", relative_to="asteroid")
    b = s.covariance(days(30), body="asteroid")
    rel = np.sqrt(np.diag(c.P)[:3]) * 1e6
    print(f"{name:34s} {pk['GM_rel']:10.2e} {pk['Cr']:9.1e} {rel[0]:8.1f} {rel[1]:8.1f} {rel[2]:8.1f} {np.sqrt(np.trace(b.P[:3, :3])):12.1f}")

print(f"{'':34s} {'GM rel':>10s} {'Cr':>9s} {'dx [mm]':>8s} {'dy [mm]':>8s} {'dz [mm]':>8s} {'body [km]':>12s}")
for name, s in cases.items():
    row(name, s)
held = replace(small_body, gm_rel_sigma=0.0)
held_orbit = replace(orbit, small_body=held, srp=replace(orbit.srp, cr_sigma=0.0))
row("+ optical and lidar, GM and Cr held", replace(scn, trajectories={"probe": Trajectory(Arc("orbit", held_orbit), prior=probe.prior)}))
```

```text
                                       GM rel        Cr  dx [mm]  dy [mm]  dz [mm]    body [km]
```

```text
Earth tracking only                  5.41e-04   1.1e-03    113.0    820.2    913.6          8.3
```

```text
+ optical                            6.95e-05   6.6e-05      6.1     27.6     23.8          8.2
```

```text
+ optical and lidar                  6.07e-06   5.0e-05      5.8      8.1     13.3          8.2
```

```text
+ optical and lidar, GM and Cr held   0.00e+00   0.0e+00      4.5      7.5      9.6          8.2
```

## 5 · How much onboard data, and does the GM prior matter?

The GM prior hardly matters once the relative orbit is tracked: the posterior is set by the data. What matters is how much onboard data there is (hours of lidar and optical per day):

```python
print(f"{'lidar+optical h/day':>20s} {'GM prior':>9s} {'GM posterior':>13s} {'Cr posterior':>13s} {'rel pos RSS [mm]':>17s}")
for hrs in (0.5, 2.0, 6.0):
    for prior in (0.05, 0.5):
        gm = replace(small_body, gm_rel_sigma=prior)
        s = replace(scn, sources=(ground, replace(onboard, length=hours(hrs))), trajectories={"probe": Trajectory(Arc("orbit", replace(orbit, small_body=gm)), prior=probe.prior)})
        pk = X.parameter_knowledge(s.lowered(), 30 * DAY)
        c = s.covariance(days(30), body="probe", relative_to="asteroid")
        print(f"{hrs:20.1f} {prior:9.0%} {pk['GM_rel']:13.2e} {pk['Cr']:13.1e} {np.sqrt(np.trace(c.P[:3, :3])) * 1e6:17.1f}")
```

```text
 lidar+optical h/day  GM prior  GM posterior  Cr posterior  rel pos RSS [mm]
```

```text
                 0.5        5%      2.07e-05       1.6e-04              56.1
```

```text
                 0.5       50%      2.07e-05       1.6e-04              56.1
```

```text
                 2.0        5%      1.05e-05       8.6e-05              29.0
```

```text
                 2.0       50%      1.05e-05       8.6e-05              29.0
```

```text
                 6.0        5%      6.07e-06       5.0e-05              16.6
```

```text
                 6.0       50%      6.07e-06       5.0e-05              16.6
```

## 6 · Notes
* **Model.** Spacecraft relative to the body: point-mass gravity (GM estimated) and cannonball SRP $a = C_r\,(A/m)\,P_{1\,\mathrm{AU}}\,(1\,\mathrm{AU}/d)^2$
  away from the Sun, integrated once with an order-8 Runge-Kutta together with the sensitivities to the epoch state, GM and Cr, and cached
  (quintic Hermite). The body is a heliocentric Kepler arc; the spacecraft's heliocentric state is body + relative, so ground range and Doppler see
  both and the onboard data only the relative state. Independent check: adaptive DOP853 of the same equations (state and sensitivities).
* **Not modelled (first version):** the solar tide on the relative motion (Sun as third body), irregular gravity, spin and orientation, landmarks,
  manoeuvres and random accelerations in a proximity scenario, light time. The Sun direction of the SRP follows the nominal body orbit.
* **Frames.** The relative state is in axes parallel to the heliocentric ecliptic frame, centred on the body; `Evolution.relative("asteroid", "spacecraft")`
  reports it in the RTN axes of the body's heliocentric orbit.
* **Optical and lidar** are geometric (bearing and range between the two body centres, perfect pointing); the noise values are placeholders.
