<!-- generated from apophis_cubesat_demo.ipynb by nb2md.py -->
# gogo · example: a main spacecraft and a cubesat in a terminator orbit around Apophis

Two spacecraft at the asteroid Apophis (**all numbers are placeholders**, not a mission design). The **main spacecraft** flies the sequence of hyperbolic arcs of the
example *a sequence of hyperbolic arcs around Apophis*: a rectangle 5 km on the Sun side of the body, with diagonal crossings a few km from the surface, 7 arcs and 6 manoeuvres
in 25 days. A **cubesat** is released next to it at the start, flies a 4-day approach arc down to the body and is **inserted into a terminator orbit**: a near-circular orbit
of 1.5 km radius whose plane is normal to the direction of the Sun, so that the radiation pressure pushes across the orbit plane and does not pump the eccentricity
(the usual orbit for a small body; Apophis's GM is about $4\times10^{-9}$ km$^3$/s$^2$, its radius 170 m, so the orbit takes two days at 5 cm/s).

The main spacecraft is tracked from the Earth and carries an optical camera and a lidar; the cubesat is not tracked from the Earth: it has an
**inter-satellite link** to the main spacecraft (range and range rate) and, in one case, its own camera. The questions: **how well is the cubesat known relative to the
asteroid in its orbit, how well is its insertion reconstructed, and what does a cubesat that close add to the knowledge of GM and of the main spacecraft?**

How it is modelled (details in *principles / proximity* and *cached arcs*): every spacecraft is an arc relative to the body integrated numerically by didi (the body's
gravity with GM estimated, the Sun, solar radiation pressure with a Cr per spacecraft estimated); GM and the body's heliocentric state are shared by the two arcs, and the
spacecraft do not act on each other. Manoeuvres are impulsive velocity changes whose execution errors are estimated. The body is on an uncertain heliocentric Kepler arc.

Contents
1. The trajectories: the main spacecraft's arcs, the cubesat's approach and terminator orbit
2. Scenario: Earth tracking, onboard data, the inter-satellite link
3. Knowledge evolution of both spacecraft
4. The cubesat in its orbit: altitude knowledge and the insertion
5. GM and the radiation pressure of each spacecraft
6. Notes

## 1 · The trajectories

Axes centred on the asteroid, at the start: $e_1$ towards the Sun, $e_2$ in the ecliptic normal to the Sun line, $e_3$ completing the set (roughly north). The main spacecraft's
rectangle ($\pm24$ km $\times\pm18$ km, 5 km on the Sun side) is designed by shooting through its corners (`proximity.arc_sequence`), as in the earlier example.

The cubesat starts 500 m from the main spacecraft at corner $A$ and is aimed by the same shooting at the **insertion point**, 1.5 km from the centre in the terminator plane
**of the insertion day** (the Sun line turns by about 1.6° a day here, near perihelion), moved 80 m away from the Sun: the radiation pressure on the cubesat is 5 % of the
gravity at 1.5 km, and a terminator orbit sits a little behind the body, where the pull of the body along the Sun line balances it. The insertion manoeuvre is the difference
between the circular velocity there (normal to the Sun line and to the radius) and the velocity at which the approach arrives.

```python
import sys, pathlib
root = pathlib.Path.cwd()
if not (root / "gogo").exists():
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import jax, jax.numpy as jnp
import matplotlib.pyplot as plt
from dataclasses import replace

import gogo
from gogo import Scenario, Station, Trajectory, Arc, Impulse, Proximity, Prior, Pass, SmallBody, Srp, proximity as X, viz
from gogo import reference as ref
from gogo.core import arc_cache as N
from gogo.settings import AU
from gogo.units import days, hours, seconds
DAY = 86400.0
viz.apply_style()
gogo.enable_cache()                                                   # compiled code on disk: a restarted notebook starts in seconds

# Apophis: its heliocentric orbit (a [km], e, i, Omega, omega, M [deg]; the epoch M is a placeholder) with an uncertain state; GM known to 50 %
small_body = SmallBody(name="asteroid", kepler=(0.9223 * AU, 0.1914, 3.34, 203.9, 126.7, 0.0), axes="ecliptic", prior_sigma=(100.0, 1e-5),
                       gm_km3s2=4.0e-9, gm_rel_sigma=0.5)
GM, RADIUS = small_body.gm_km3s2, 0.17                                # km^3/s^2, km
srp_main = Srp(cr=1.0, cr_sigma=0.2, area_to_mass_m2kg=0.005)         # a large spacecraft
srp_cube = Srp(cr=1.2, cr_sigma=0.3, area_to_mass_m2kg=0.01)          # a cubesat: twice the area for its mass, a less known surface
E = X.sun_frame(small_body)                                           # rows e1 (to the Sun), e2, e3 in ecliptic axes, at the start

# ---- the main spacecraft: the rectangle of the earlier example ----
half_long_km, half_short_km, x_sun_km = 24.0, 18.0, 5.0
points = dict(A=(x_sun_km, -half_long_km, -half_short_km), B=(x_sun_km, +half_long_km, -half_short_km),
              C=(x_sun_km, +half_long_km, +half_short_km), D=(x_sun_km, -half_long_km, +half_short_km))
order, durations_days = "ABCDACBD", (4, 3, 4, 3, 4, 3, 4)
design = X.arc_sequence(small_body, Proximity(small_body=small_body, srp=srp_main), [points[c] for c in order], durations_days, radius_km=RADIUS)
tm, dv = design["man_t"], design["man_dv"]
edges = np.concatenate([[0.0], tm, [design["t_end"]]])
T_END = design["t_end"]

# ---- the cubesat: approach arc to the insertion point, insertion into a terminator orbit ----
R_ORBIT, T_INSERT = 1.5, 4 * DAY                                     # km, s
xa0 = X.small_body_state(small_body)                                  # the body's heliocentric ecliptic state at the start
el = small_body.kepler
def sun_frame_at(t):
    "the Sun frame of the body at time t [s] (two-body motion about the Sun)"
    n = np.sqrt(ref.MU_SUN / el[0] ** 3)
    r = ref.state_from_elements(el[0], el[1], *np.radians(el[2:5]), np.radians(el[5]) + n * t, ref.MU_SUN)[0]
    e1 = -r / np.linalg.norm(r)
    e2 = np.cross([0.0, 0.0, 1.0], e1); e2 /= np.linalg.norm(e2)
    return np.array([e1, e2, np.cross(e1, e2)])
from didi.constants import AU_KM, C_LIGHT_M_S, SOLAR_FLUX_W_M2
a_srp = srp_cube.cr * srp_cube.area_to_mass_m2kg * SOLAR_FLUX_W_M2 / C_LIGHT_M_S * 1e-3 / (np.linalg.norm(xa0[:3]) / AU_KM) ** 2   # km/s^2
offset = a_srp * R_ORBIT ** 3 / GM                                    # the terminator orbit sits this far behind the body's centre
Ei = sun_frame_at(T_INSERT)
p_insert = Ei.T @ np.array([-offset, -R_ORBIT, 0.0])                  # ecliptic axes
release = (x_sun_km, -half_long_km + 0.5, -half_short_km)             # 500 m from corner A
approach = X.arc_sequence(small_body, Proximity(small_body=small_body, srp=srp_cube), [release, tuple(E @ p_insert)], (T_INSERT / DAY,), radius_km=RADIUS)
x_arrive = np.asarray(N.interpolate(approach["traj"], T_INSERT - 1e-6)[0])
v_circ = np.sqrt(GM / R_ORBIT) * Ei[2]                               # circular, normal to the Sun line and to the radius
dv_insert = v_circ - x_arrive[3:]
print(f"main spacecraft: {len(tm)} manoeuvres, {T_END / DAY:.0f} days, integration step {design['h']:.0f} s")
print(f"cubesat: radiation pressure {a_srp / (GM / R_ORBIT ** 2):.1%} of the gravity at {R_ORBIT} km, orbit plane {offset * 1e3:.0f} m behind the centre")
print(f"cubesat: arrives at day {T_INSERT / DAY:.0f} at {np.linalg.norm(x_arrive[3:]) * 1e5:.1f} cm/s; circular speed {np.linalg.norm(v_circ) * 1e5:.2f} cm/s; "
      f"insertion |dv| = {np.linalg.norm(dv_insert) * 1e5:.1f} cm/s; period {2 * np.pi * R_ORBIT / np.linalg.norm(v_circ) / DAY:.2f} d")
```

```text
main spacecraft: 6 manoeuvres, 25 days, integration step 665 s
cubesat: radiation pressure 5.5% of the gravity at 1.5 km, orbit plane 83 m behind the centre
cubesat: arrives at day 4 at 11.0 cm/s; circular speed 5.16 cm/s; insertion |dv| = 9.3 cm/s; period 2.11 d
```

```python
# the two trajectories as interface elements
def main_with(error_kms=1e-6, gain_error=0.01):
    return Trajectory(*design.elements(small_body, srp_main, error_kms=error_kms, gain_error=gain_error), prior=Prior(position_km=0.05, velocity_kms=1e-6))

H_CUBE = 300.0                                                        # s: the integration step of the cubesat's arc (a 2-day orbit at 1.5 km)
def cubesat_with(error_kms=1e-6, gain_error=0.01):
    return Trajectory(
        Arc("approach", Proximity(small_body=small_body, srp=srp_cube, cartesian=approach.cartesian, axes="ecliptic", step=seconds(H_CUBE))),
        Impulse("insertion", at=seconds(T_INSERT), dv_kms=tuple(float(c) for c in dv_insert), error_kms=error_kms, gain_error=gain_error, axes="ecliptic"),
        Arc("terminator", Proximity(small_body=small_body, srp=srp_cube, step=seconds(H_CUBE))),
        prior=Prior(position_km=0.05, velocity_kms=1e-6))                # at release: known from the main spacecraft

# the nominal motion of both, from the compiled model (the cached arcs from didi)
from gogo.core.compile import compile_trajectory
both = Scenario(trajectories={"main": main_with(), "cubesat": cubesat_with()}, stations=(Station("station_a", lat_deg=40.0, lon_deg=0.0),),
                sources=(Pass.preset("deep_space", name="ground", observable="doppler+range", station="station_a", length=hours(6), body="main"),),
                start="2030-01-01T00:00:00", duration=seconds(T_END))
traj = compile_trajectory(both.lowered()).trajectory
ts = np.linspace(0.0, T_END - 1.0, 6001)
xs = np.asarray(jax.vmap(lambda t: traj.state(t, traj.p_nom))(jnp.asarray(ts)))
from gogo.frames import reported_rotation
Rr = reported_rotation(both.lowered())                                # the model is ICRF; the design frame is ecliptic
to_ecl = (lambda y: y) if Rr is None else (lambda y: y @ Rr.T)
rel_main, rel_cube = to_ecl(xs[:, 0:3] - xs[:, 12:15]), to_ecl(xs[:, 6:9] - xs[:, 12:15])
vel_cube = to_ecl(xs[:, 9:12] - xs[:, 15:18])
c_main, c_cube = rel_main @ E.T, rel_cube @ E.T                       # coordinates (e1 sunward, e2, e3) at the start
d_cube = np.linalg.norm(rel_cube, axis=1)
orbit = ts > T_INSERT + 600
# the orbit plane against the Sun line of each day
tilt = []
for t, r_, v_ in zip(ts[orbit][::50], rel_cube[orbit][::50], vel_cube[orbit][::50]):
    h = np.cross(r_, v_); tilt.append(np.degrees(np.arccos(abs(h / np.linalg.norm(h) @ sun_frame_at(t)[0]))))
print(f"cubesat in orbit (day {T_INSERT / DAY:.0f} to {T_END / DAY:.0f}): distance {d_cube[orbit].min():.2f} to {d_cube[orbit].max():.2f} km from the centre "
      f"(altitude {d_cube[orbit].min() - RADIUS:.2f} to {d_cube[orbit].max() - RADIUS:.2f} km); orbit normal within {max(tilt):.0f} deg of the Sun line of the day "
      f"(the Sun line itself turns {np.degrees(np.arccos(sun_frame_at(T_END)[0] @ E[0])):.0f} deg)")
print(f"distance between the two spacecraft: {np.linalg.norm(rel_main - rel_cube, axis=1).min():.2f} to {np.linalg.norm(rel_main - rel_cube, axis=1).max():.1f} km")
```

```text
cubesat in orbit (day 4 to 25): distance 1.16 to 1.86 km from the centre (altitude 0.99 to 1.69 km); orbit normal within 10 deg of the Sun line of the day (the Sun line itself turns 41 deg)
distance between the two spacecraft: 0.28 to 31.6 km
```

```python
fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
names = ["A>B", "B>C", "C>D", "D>A", "A>C", "C>B", "B>D"]
for k in range(7):
    m_ = (ts >= edges[k]) & (ts < edges[k + 1])
    ax[0].plot(c_main[m_, 1], c_main[m_, 2], color=plt.cm.tab10(k), lw=1.4, label=f"main {k + 1}: {names[k]}")
app = ts <= T_INSERT
ax[0].plot(c_cube[app, 1], c_cube[app, 2], color="k", lw=2.2, label="cubesat approach")
ax[0].plot(c_cube[orbit, 1], c_cube[orbit, 2], color="crimson", lw=1.0, label="cubesat orbit")
ax[0].add_patch(plt.Circle((0, 0), RADIUS, color="0.2"))
ax[0].set_aspect("equal"); ax[0].set_xlabel("$e_2$ [km]"); ax[0].set_ylabel("$e_3$ [km]"); ax[0].set_title("seen from the Sun (axes of the start)")
ax[0].legend(fontsize=7, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.2))
# (b) the orbit, close up, seen from the Sun of the insertion day
ci = rel_cube @ Ei.T
ax[1].plot(ci[orbit, 1], ci[orbit, 2], color="crimson", lw=0.7)
ax[1].plot(ci[app, 1], ci[app, 2], color="k", lw=2.0)
ax[1].plot(ci[np.argmin(np.abs(ts - T_INSERT)), 1], ci[np.argmin(np.abs(ts - T_INSERT)), 2], "o", color="k", ms=6, label="insertion")
ax[1].add_patch(plt.Circle((0, 0), RADIUS, color="0.2"))
ax[1].set_xlim(-3, 3); ax[1].set_ylim(-3, 3); ax[1].set_aspect("equal"); ax[1].legend(fontsize=8, loc="upper right")
ax[1].set_xlabel("[km]"); ax[1].set_ylabel("[km]"); ax[1].set_title("the terminator orbit, seen from the Sun of the insertion day")
# (c) distances to the body
ax[2].plot(ts / DAY, np.linalg.norm(rel_main, axis=1) - RADIUS, color=viz.COLORS[0], label="main")
ax[2].plot(ts / DAY, d_cube - RADIUS, color="crimson", label="cubesat")
ax[2].set_yscale("log"); ax[2].set_xlabel("day"); ax[2].set_ylabel("altitude above a 170 m sphere [km]"); ax[2].legend(fontsize=8)
ax[2].set_title("distance to the body")
for t in tm:
    ax[2].axvline(t / DAY, color="0.7", lw=0.8, ls="--")
ax[2].axvline(T_INSERT / DAY, color="crimson", lw=1.0, ls="--")
plt.show()
```

![figure 1](../img/apc_01.png)

Reading: the cubesat leaves corner $A$ at 8 cm/s and arrives at the insertion point on day 4 at 11 cm/s; the insertion (9.3 cm/s) puts it on a 2.1-day orbit.
The radiation pressure makes the orbit breathe: over the 21 days in orbit the distance from the centre varies between 1.16 and 1.86 km (1.0 to 1.7 km above a 170 m
sphere) and the orbit plane **turns with the Sun line**: the orbit normal stays within 10° of the Sun direction of each day while that direction turns by 41°, the
behaviour that makes terminator orbits the usual choice at a small body. The two spacecraft are 0.3 km apart at the start and up to 32 km later.

## 2 · Scenario: Earth tracking, onboard data, the inter-satellite link

The main spacecraft as in the earlier example: one 6 h Earth pass a day (range 1 m, Doppler 0.1 mm/s), an optical camera (100 $\mu$rad, one image every 10 min) and a lidar (0.1 m)
on the body, 6 h a day. The cubesat is not tracked from the Earth; its **inter-satellite link** to the main spacecraft measures range (1 m) and range rate (0.05 mm/s) every
10 min for 6 h a day, half a day after the onboard windows of the main spacecraft; in the last case the cubesat also images the body itself (a smaller camera: 200 $\mu$rad), 6 h a day.
Every manoeuvre has an execution error of 1 mm/s per axis plus 1 % along the burn; the insertion (9.3 cm/s) is therefore known a priori to about 2 mm/s (RSS of the three axes).

Three cases:
* **main alone**: the earlier example (no cubesat);
* **+ cubesat, link**: the cubesat with its inter-satellite link only;
* **+ cubesat camera**: the link and the cubesat's camera.

```python
station = Station("station_a", lat_deg=40.0, lon_deg=0.0)
ground = Pass.preset("deep_space", name="ground", observable="doppler+range", station="station_a", length=hours(6), body="main")
# ---- observation plan: edit the windows here ----
optical = Pass(name="optical", observable="angle", between=("main", "asteroid"), angle_sigma_rad=1e-4, sample=seconds(600), start=hours(0), length=hours(6), every=hours(24))
lidar = Pass(name="lidar", observable="range", between=("main", "asteroid"), range_sigma_km=1e-4, sample=seconds(600), start=hours(0), length=hours(6), every=hours(24))
link = Pass(name="link", observable="range+range_rate", between=("main", "cubesat"), range_sigma_km=1e-3, rate_sigma_kms=5e-8, sample=seconds(600),
            start=hours(12), length=hours(6), every=hours(24))
camera = Pass(name="cubesat camera", observable="angle", between=("cubesat", "asteroid"), angle_sigma_rad=2e-4, sample=seconds(600), start=hours(6),
              length=hours(6), every=hours(24))

common = dict(stations=(station,), start="2030-01-01T00:00:00", duration=seconds(T_END))
cases = {
    "main alone": Scenario(trajectories={"main": main_with()}, sources=(ground, optical, lidar), **common),
    "+ cubesat, link": Scenario(trajectories={"main": main_with(), "cubesat": cubesat_with()}, sources=(ground, optical, lidar, link), **common),
    "+ cubesat camera": Scenario(trajectories={"main": main_with(), "cubesat": cubesat_with()}, sources=(ground, optical, lidar, link, camera), **common),
}
print(cases["+ cubesat camera"].describe())
```

```text
Epoch        2030-01-01T00:00:00 to 2030-01-26T00:00:00 UTC (25 d); Greenwich sidereal angle at the start 100.69 deg
Small body   heliocentric orbit at 0.75 AU from the Sun, 1.57 AU from the Earth (RA 303.6, Dec -18.5 deg); prior 100 km, 0.01 m/s per axis
Spacecraft   main: 30.41 km from the body, hyperbolic with respect to the body, v = 13.9 cm/s; relative prior 50 m, 1 mm/s per axis
Spacecraft   cubesat: 30.02 km from the body, hyperbolic with respect to the body, v = 7.9 cm/s; relative prior 50 m, 1 mm/s per axis
Dynamics     point-mass gravity of the body, GM = 4e-09 km^3/s^2 (prior 50%) + cannonball SRP, main: Cr = 1 +- 0.2, area/mass 0.005 m^2/kg; cubesat: Cr = 1.2 +- 0.3, area/mass 0.01 m^2/kg (estimated: GM, the Cr of each)
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Tracking     station_a: passes of 6 h centred on meridian transit, every sidereal day, 25 passes in 25 d, first transit 13.6 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass
Manoeuvre    main at day 4: dv (5.051e-05, 0.0001279, 0.0001366) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    main at day 7: dv (6.138e-05, 0.0001204, -0.0001376) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    main at day 11: dv (-7.422e-05, -0.0001202, -0.0001375) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    main at day 14: dv (-9.251e-05, -0.0001107, 0.0002413) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    main at day 18: dv (6.272e-05, 0.0001158, -0.0002424) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    main at day 21: dv (4.32e-05, 0.0001258, 0.0002416) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    cubesat at day 4: dv (1.129e-05, 9.182e-05, -9.2e-06) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Link         main -> asteroid: bearing [rad] 0.0001 per 600 s, 6 h every 24 h, 25 windows
Link         main -> asteroid: range [km] 0.0001 per 600 s, 6 h every 24 h, 25 windows
Link         main -> cubesat: range [km] 0.001, rate [km/s] 5e-08 per 600 s, 6 h every 24 h, 25 windows
Link         cubesat -> asteroid: bearing [rad] 0.0002 per 600 s, 6 h every 24 h, 25 windows
```

```python
from gogo.schedule import link_windows
from gogo.scenario import build_passes
L = lambda s: s.lowered()
full = L(cases["+ cubesat camera"])
rows = [("Earth passes (main)", [(p.a, p.b) for p in build_passes(full) if p.observable == "doppler"], "0.45")]
for lk, name, col in zip(full.links, ("optical", "lidar", "link", "cubesat camera"), (viz.COLORS[1], viz.COLORS[2], viz.COLORS[3], "crimson")):
    rows.append((f"{name} ({lk.body_a} - {lk.body_b})", [(a, b) for _, a, b in link_windows(full, lk)], col))

def marks(a, labels=True):
    "dashed: the main spacecraft's manoeuvres; red dashed: the insertion"
    for j, t in enumerate(tm):
        a.axvline(t / DAY, color="0.7", lw=0.8, ls="--", zorder=0)
        if labels:
            a.text(t / DAY, 0.99, f"M{j + 1}", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.35")
    a.axvline(T_INSERT / DAY, color="crimson", lw=1.0, ls="--", zorder=0)
    if labels:
        a.text(T_INSERT / DAY, 0.93, "INS", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="crimson")

fig, ax = plt.subplots(figsize=(13, 2.8), constrained_layout=True)
for i, (name, wins, col) in enumerate(rows):
    for t0, t1 in wins:
        ax.barh(i, (t1 - t0) / DAY, left=t0 / DAY, height=0.6, color=col)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis()
ax.set_xlim(0, T_END / DAY); ax.set_xlabel("day"); marks(ax); ax.set_title("timeline: data, manoeuvres (M1..M6) and the cubesat's insertion (INS)", fontsize=10)
plt.show()
```

![figure 2](../img/apc_02.png)

## 3 · Knowledge evolution of both spacecraft

Position relative to the asteroid after the data up to each time (RSS of the three axes), for the main spacecraft and the cubesat. Dashed lines: the main spacecraft's
manoeuvres; red: the cubesat's insertion. Solid, full colour during passes; lighter between them.

```python
import time
evs = {}
for k, s in cases.items():
    t0 = time.time()
    evs[k] = s.evolution(grid=hours(6), covariance=True)
    print(f"{k:18s} {time.time() - t0:6.1f} s")
CASE_COL = {name: viz.COLORS[k] for k, name in enumerate(cases)}

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
for name, ev in evs.items():
    col = CASE_COL[name]
    r = ev.relative("asteroid", "main").sigmas()
    viz.plot_evolution(ax[0], ev, np.linalg.norm(r[:, :3], axis=1) * 1e3, col)
    if "cubesat" in ev.names:
        c = ev.relative("asteroid", "cubesat").sigmas()
        viz.plot_evolution(ax[1], ev, np.linalg.norm(c[:, :3], axis=1) * 1e3, col)
        viz.plot_evolution(ax[2], ev, np.linalg.norm(c[:, 3:], axis=1) * 1e6, col)
    ax[0].plot([], [], color=col, label=name)
for a, t in zip(ax, ("main spacecraft relative to the body: position [m]", "cubesat relative to the body: position [m]",
                     "cubesat relative to the body: velocity [mm/s]")):
    a.set_yscale("log"); a.set_xlabel("day"); a.set_title(t, fontsize=10); marks(a)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3); plt.show()
```

```text
main alone            3.5 s
```

```text
+ cubesat, link      10.7 s
```

```text
+ cubesat camera     15.6 s
```

![figure 3](../img/apc_03.png)

Reading: the **main spacecraft** is hardly changed by the cubesat (left: the three curves lie on each other; the cubesat helps it only through GM, which the main spacecraft's own
data already determine well at its closest approaches). The **cubesat with the link only** is poorly known on its approach: two spacecraft that are close together and both
far from the body see the body only through the main spacecraft's optical and lidar data, so the cubesat's position relative to the body grows to about 300 m by day 4. Once it
is in orbit the link sees the orbit itself: within three days the cubesat is known to 1 m, and to 0.2 to 0.3 m at the end, its velocity to 0.01 mm/s. **With its own camera**
the approach is already known to a metre, and the orbit to 0.1 m two days after the insertion and 5 cm at the end (velocity 2 $\mu$m/s). Every jump at day 4 is the insertion:
its execution error is three new unknowns.

## 4 · The cubesat in its orbit: altitude knowledge and the insertion

The **altitude** knowledge (the component of the relative position along the line from the body's centre) is the number that matters for safety at 1.3 km; the figure shows it with the data
up to each time (real time). The table gives it at the insertion and at the end, and the knowledge of the insertion manoeuvre: a priori, one day later and with all the data.

```python
from gogo.core.compile import compile_model
from gogo.core import information as I

def radial_sigma(ev, body):
    "1-sigma of the distance of `body` from the asteroid's centre [m], at the times of `ev` (data up to each time)"
    i, j = ev.index("asteroid"), ev.index(body)
    out = []
    for P, x in zip(ev.P, ev.x_nom):
        J = np.zeros((3, P.shape[0])); J[:, 6 * j:6 * j + 3], J[:, 6 * i:6 * i + 3] = np.eye(3), -np.eye(3)
        u = x[6 * j:6 * j + 3] - x[6 * i:6 * i + 3]; u /= np.linalg.norm(u)
        out.append(np.sqrt(u @ J @ P @ J.T @ u))
    return np.array(out) * 1e3

fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
for name in list(cases)[1:]:
    viz.plot_evolution(ax, evs[name], radial_sigma(evs[name], "cubesat"), CASE_COL[name]); ax.plot([], [], color=CASE_COL[name], label=name)
ax.set_yscale("log"); ax.set_xlabel("day"); ax.set_title("cubesat altitude knowledge [m] (real time)", fontsize=10); marks(ax); ax.legend(fontsize=8)
plt.show()

def insertion_knowledge(s, T):
    "RSS 1-sigma of the insertion velocity change [mm/s] with the data up to T"
    m, src = compile_model(L(s))
    sl = m.registry.slice_of("cubesat.manoeuvre[6]")
    P = np.asarray(I.physical_covariance(m, src, float(T)))
    return float(np.sqrt(np.trace(P[sl, sl]))) * 1e6

print(f"{'':18s} {'altitude at insertion':>22s} {'altitude at the end':>20s} {'insertion dv: prior':>20s} {'1 day after':>12s} {'all data':>9s}")
for name in list(cases)[1:]:
    ev = evs[name]
    rs = radial_sigma(ev, "cubesat")
    i_ins, i_end = int(np.argmin(np.abs(ev.t - T_INSERT))), len(ev.t) - 1
    k = [insertion_knowledge(cases[name], T) for T in (0.0, T_INSERT + DAY, T_END)]
    print(f"{name:18s} {rs[i_ins]:19.2f} m {rs[i_end]:17.2f} m {k[0]:15.3f} mm/s {k[1]:7.4f} mm/s {k[2]:9.5f} mm/s")
```

![figure 4](../img/apc_04.png)

```text
                    altitude at insertion  altitude at the end  insertion dv: prior  1 day after  all data
```

```text
+ cubesat, link                  17.64 m              0.12 m           1.966 mm/s  0.7564 mm/s   0.03344 mm/s
```

```text
+ cubesat camera                  1.08 m              0.03 m           1.966 mm/s  0.0344 mm/s   0.00542 mm/s
```

Reading: with the link only, the altitude is known to 18 m at the insertion and to 0.1 m at the end; with the cubesat's camera to 1 m and 3 cm. The **insertion** is
reconstructed from the data after it: a day later to 0.76 mm/s with the link only (the link needs several revolutions to separate the burn from GM and the cubesat's
Cr) and to 34 $\mu$m/s with the camera; with all the data to 33 and 5 $\mu$m/s, against a prior of 2 mm/s.

## 5 · GM and the radiation pressure of each spacecraft

```python
def parameters(s, ev):
    m, src = compile_model(L(s))
    g = m.registry.slice_of("dynamics")
    p0 = np.asarray(m.trajectory.p_nom)[g]
    out = []
    for t in ev.t:
        P = np.asarray(I.physical_covariance(m, src, float(t)))[g, g]
        out.append(np.sqrt(np.diag(P)) / np.concatenate([[p0[0]], np.ones(len(p0) - 1)]))   # GM relative; the Cr absolute
    return np.array(out)                                                                        # columns: GM, Cr main, [Cr cubesat]

par = {k: parameters(cases[k], evs[k]) for k in cases}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
for name, ev in evs.items():
    col = CASE_COL[name]
    viz.plot_evolution(ax[0], ev, par[name][:, 0], col); viz.plot_evolution(ax[1], ev, par[name][:, 1], col)
    if par[name].shape[1] > 2:
        viz.plot_evolution(ax[2], ev, par[name][:, 2], col)
    ax[0].plot([], [], color=col, label=name)
for a, t in zip(ax, ("GM, relative 1-sigma (prior 0.5)", "Cr of the main spacecraft, 1-sigma (prior 0.2)", "Cr of the cubesat, 1-sigma (prior 0.3)")):
    a.set_yscale("log"); a.set_xlabel("day"); a.set_title(t, fontsize=10); marks(a)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3); plt.show()
for name, v in par.items():
    print(f"{name:18s} at the end: GM {v[-1, 0]:.1e} (relative), Cr main {v[-1, 1]:.1e}" + (f", Cr cubesat {v[-1, 2]:.1e}" if v.shape[1] > 2 else ""))
```

![figure 5](../img/apc_05.png)

```text
main alone         at the end: GM 9.8e-05 (relative), Cr main 7.2e-05
+ cubesat, link    at the end: GM 6.8e-05 (relative), Cr main 6.6e-05, Cr cubesat 1.8e-04
+ cubesat camera   at the end: GM 6.5e-05 (relative), Cr main 6.5e-05, Cr cubesat 3.6e-05
```

Reading: with the main spacecraft alone, GM is learned in the first days and then slowly, with steps at its two close crossings (days 16 and 23), to $10^{-4}$ at the end. A
cubesat **in orbit** measures GM directly (the size and the period of a bound orbit: Kepler's third law): GM reaches $2\times10^{-4}$ within three days of the insertion,
two weeks earlier than without the cubesat, and ends at $7\times10^{-5}$. The cubesat's camera adds little to GM (the link already gives the orbit's size and period)
but much to the cubesat's own Cr ($3.6\times10^{-5}$ against $1.8\times10^{-4}$): it separates the radiation pressure, which shifts the orbit away from the Sun, from the
orbit's other errors. The main spacecraft's Cr does not change.

## 6 · Notes

* **Changing the plan.** The windows are set in the *observation plan* cell of section 2; the cubesat's orbit by `R_ORBIT`, `T_INSERT` and `release` in section 1 (the
  insertion must be a multiple of the cubesat's integration step `H_CUBE`), the main spacecraft's arcs as in the earlier example.
* **The orbit is designed by hand**: the insertion point and the circular speed of the insertion day, with the offset of the plane behind the body. It is not a frozen
  orbit, so its eccentricity breathes (1.16 to 1.86 km); a mission would trim it with small manoeuvres, which are `Impulse`s between `Proximity` arcs.
* **Linear analysis.** The knowledge is linear around the nominal arcs. With a 50 % prior on GM the real orbit would differ completely from the nominal; in practice the
  insertion is planned after the approach has measured GM (here already to $10^{-3}$ at day 4), and the analysis holds once the uncertainty is small against the orbit.
* **What is not modelled:** the spacecraft do not attract each other; the body is a point mass (no shape, no spin); light time (roadmap row L); the link is geometric
  (no clocks, no biases unless given: `range_bias_sigma_km`, `rate_bias_sigma_kms`).
* Run time: about three minutes, most of it compiling the two cached arcs and the evolutions; `gogo.enable_cache()` keeps the compiled code for the next run.
