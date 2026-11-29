<!-- generated from apophis_flyby_demo.ipynb by nb2md.py -->
# gogo · example: a sequence of hyperbolic arcs around Apophis

A spacecraft approaching the asteroid Apophis (a RAMSES-style proximity phase; **all numbers are placeholders**, not a mission design) does not
orbit it: Apophis is so small (GM about $4\times10^{-9}$ km$^3$/s$^2$, radius 170 m) that the spacecraft flies **hyperbolic arcs** past it at a few cm/s
to dm/s, on the Sun side, and a small manoeuvre at the end of each arc sends it on the next one. The sequence here is a rectangle of
4 d and 3 d arcs, in a plane 5 km on the Sun side of the body, with diagonal crossings that pass a few km from the surface at the closest approach. The questions: **how well is the position relative to the
asteroid known at each closest approach, in real time and after the fact? How well are the manoeuvres reconstructed? What do GM and the solar
radiation pressure scale become, and what do lidar and optical navigation add to Earth tracking?**

How it is modelled (details in *principles / proximity* and *cached arcs*): the spacecraft is an arc relative to the body integrated numerically by didi (gravity with GM
estimated, solar radiation pressure with Cr estimated); the manoeuvres are impulsive velocity changes at known times whose **execution errors are estimated
parameters** (3 per manoeuvre, exact derivatives in the cache); the body is on an uncertain heliocentric Kepler arc. The arcs are designed by shooting
(`proximity.arc_sequence`): the velocity at the start and every manoeuvre are those that make the arcs pass through the waypoints, here the corners of the rectangle.

Contents
1. The sequence of arcs
2. Scenario: Earth tracking, lidar and optical navigation
3. Knowledge evolution
4. Knowledge at the closest approaches
5. The manoeuvres and the dynamics parameters
6. Does the manoeuvre execution error matter?
7. Notes

## 1 · The sequence of arcs

Axes centred on the asteroid: $e_1$ towards the Sun, $e_2$ along the long side of the rectangle (in the ecliptic, normal to the Sun line), $e_3$ completing
the set (roughly north). The corners $A,B,C,D$ of the rectangle ($\pm24$ km $\times\pm18$ km) lie in a plane normal to the Sun line; the arcs go
$A\to B\to C\to D\to A$ (the four sides, 4 d and 3 d), then the diagonals $A\to C$ and $B\to D$ (4 d) with the side $C\to B$ (3 d) between them: 7 arcs, 25 days, 6 manoeuvres.
The corner plane is 5 km on the Sun side of the body (`x_sun_km`). Gravity bends the slow diagonal arcs, so their closest approach is further out than the straight
chord: the diagonals pass about 6 km from the centre, on the Sun side (radius of the body 0.17 km). The waypoints are written out below; change `x_sun_km`, the
corners or the durations to design another sequence (`arc_sequence` can also solve the height for a wanted closest approach, `closest_km=`).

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

from gogo import Scenario, Station, Trajectory, Arc, Proximity, Prior, Pass, SmallBody, Srp, proximity as X, viz
from gogo import scenario as sc          # `sc` also holds the lower-level functions that read the settings the interface lowers to
from gogo.core import arc_cache as N               # the cached arcs of the proximity design (built by didi)
from gogo.core import information as I
from gogo.core.compile import compile_model
from gogo.settings import AU
from gogo.units import days, hours, seconds
DAY = 86400.0
L = lambda s: s.lowered()                # the scenario as the settings the lower-level functions read
viz.apply_style()

# Apophis: its heliocentric orbit (a [km], e, i, Omega, omega, M [deg]; the epoch M is a placeholder) with an uncertain state; GM known to 50 %
small_body = SmallBody(name="asteroid", kepler=(0.9223 * AU, 0.1914, 3.34, 203.9, 126.7, 0.0), axes="ecliptic", prior_sigma=(100.0, 1e-5),
                       gm_km3s2=4.0e-9, gm_rel_sigma=0.5)
srp = Srp(cr=1.0, cr_sigma=0.2, area_to_mass_m2kg=0.005)
RADIUS = 0.17                                                          # km

# the rectangle: corners in the plane x_sun_km towards the Sun (x towards the Sun, y along the long side, z roughly north), all in km
half_long_km = 24.0
half_short_km = 18.0
x_sun_km = 5.0
points = dict(
    A=(x_sun_km, -half_long_km, -half_short_km),
    B=(x_sun_km, +half_long_km, -half_short_km),
    C=(x_sun_km, +half_long_km, +half_short_km),
    D=(x_sun_km, -half_long_km, +half_short_km),
)
order = "ABCDACBD"                                                     # the four sides, then the diagonals A>C and B>D with a side between
durations_days = (4, 3, 4, 3, 4, 3, 4)
waypoints = [points[c] for c in order]

design = X.arc_sequence(
    small_body=small_body,
    spacecraft=Proximity(small_body=small_body, srp=srp),
    waypoints=waypoints,
    durations_days=durations_days,
    radius_km=RADIUS,
)
tm, dv = design["man_t"], design["man_dv"]
edges = np.concatenate([[0.0], tm, [design["t_end"]]])
print(f"corner plane {x_sun_km * 1e3:.0f} m from the body centre towards the Sun;  integration step {design['h']:.1f} s")
```

```text
corner plane 5000 m from the body centre towards the Sun;  integration step 664.6 s
```

```python
tr, Ef = design["traj"], design["frame"]
names = ["A>B", "B>C", "C>D", "D>A", "A>C", "C>B", "B>D"]
arcs = []
print(f"{'arc':>3s} {'leg':>4s} {'start day':>9s} {'days':>5s} {'closest approach':>17s} {'speed there':>12s} {'|dv| at the end':>16s}")
for k in range(7):
    ts = np.linspace(edges[k], edges[k + 1] - 1e-3, 1200)
    xs = np.asarray(jax.vmap(lambda t: N.interpolate(tr, t)[0])(jnp.asarray(ts)))
    arcs.append((ts, xs[:, :3] @ Ef.T))                                # coordinates (sunward, e2, e3)
    d = np.linalg.norm(xs[:, :3], axis=1); j = int(np.argmin(d))
    end = f"{np.linalg.norm(dv[k]) * 1e5:13.1f} cm/s" if k < 6 else f"{'':>16s}"
    print(f"{k + 1:3d} {names[k]:>4s} {edges[k] / DAY:9.0f} {(edges[k + 1] - edges[k]) / DAY:5.0f} {d[j] - RADIUS:11.2f} km alt {np.linalg.norm(xs[j, 3:]) * 1e5:8.1f} cm/s {end}")
ca = {k: float(arcs[k][0][np.argmin(np.linalg.norm(arcs[k][1], axis=1))]) for k in (4, 6)}        # times of the two diagonal closest approaches
sun_side = [float(arcs[k][1][np.argmin(np.linalg.norm(arcs[k][1], axis=1)), 0]) for k in (4, 6)]
print("sunward coordinate of the two diagonal closest approaches [km]:", ", ".join(f"{s:.2f}" for s in sun_side))
```

```text
arc  leg start day  days  closest approach  speed there  |dv| at the end
```

```text
  1  A>B         0     4       18.81 km alt     13.9 cm/s          19.4 cm/s
  2  B>C         4     3       24.52 km alt     13.9 cm/s          19.3 cm/s
  3  C>D         7     4       18.81 km alt     13.9 cm/s          19.8 cm/s
  4  D>A        11     3       24.35 km alt     13.9 cm/s          28.1 cm/s
  5  A>C        14     4        5.90 km alt     17.6 cm/s          27.6 cm/s
  6  C>B        18     3       24.62 km alt     13.9 cm/s          27.6 cm/s
  7  B>D        21     4        5.83 km alt     17.6 cm/s                 
sunward coordinate of the two diagonal closest approaches [km]: 6.06, 5.99
```

```python
cols = [plt.cm.tab10(i) for i in (0, 1, 2, 3, 4, 5, 6)]
fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
# (a) seen from the Sun
for k, (ts, c) in enumerate(arcs):
    ax[0].plot(c[:, 1], c[:, 2], color=cols[k], lw=1.8, label=f"{k + 1}: {names[k]}")
    j = len(ts) // 2
    ax[0].annotate("", xy=(c[j + 6, 1], c[j + 6, 2]), xytext=(c[j, 1], c[j, 2]), arrowprops=dict(arrowstyle="->", color=cols[k]))
ax[0].add_patch(plt.Circle((0, 0), RADIUS, color="0.2"))
for nm, (a, b) in zip("ABCD", ((-24, -18), (24, -18), (24, 18), (-24, 18))):
    ax[0].annotate(nm, (a, b), textcoords="offset points", xytext=(-14 if a < 0 else 6, -12 if b < 0 else 6), fontsize=11)
ax[0].set_aspect("equal"); ax[0].set_xlabel("$e_2$ [km]"); ax[0].set_ylabel("$e_3$ [km]"); ax[0].set_title("seen from the Sun")
ax[0].legend(fontsize=7, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.18))
# (b) the diagonals near the body, seen from the side (Sun up)
for k in (4, 6):
    ts, c = arcs[k]
    m_ = np.linalg.norm(c, axis=1) < 12
    ax[1].plot(c[m_, 1], c[m_, 0], color=cols[k], lw=2, label=f"arc {k + 1}: {names[k]}")
th = np.linspace(0, 2 * np.pi, 100)
ax[1].fill(RADIUS * np.cos(th), RADIUS * np.sin(th), color="0.2")
ax[1].set_ylim(-0.6, 8.0); ax[1].set_aspect("equal"); ax[1].set_xlabel("$e_2$ [km]"); ax[1].set_ylabel("towards the Sun, $e_1$ [km]"); ax[1].set_title("the two diagonal crossings, side view")
ax[1].legend(fontsize=8, loc="lower right")
# (c) distance to the body
for k, (ts, c) in enumerate(arcs):
    ax[2].plot(ts / DAY, np.linalg.norm(c, axis=1), color=cols[k], lw=1.8)
for t in tm:
    ax[2].axvline(t / DAY, color="0.6", lw=0.8, ls="--")
ax[2].axhline(RADIUS, color="0.2", lw=0.8)
ax[2].set_yscale("log"); ax[2].set_xlabel("day"); ax[2].set_ylabel("distance to the body centre [km]"); ax[2].set_title("dashed: manoeuvres; line: the surface")
plt.show()
```

![figure 1](../img/apo_01.png)

The same arcs in three dimensions in the Sun frame of the asteroid (axes $e_1$ towards the Sun, $e_2$, $e_3$), the body drawn to scale only as a marker because it is 0.17 km in a box of 50 km.

```python
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
fig = plt.figure(figsize=(8.5, 6.5))
ax3 = fig.add_subplot(111, projection="3d")
for k, (ts, c) in enumerate(arcs):
    ax3.plot(c[:, 1], c[:, 2], c[:, 0], color=cols[k], lw=1.8, label=f"{k + 1}: {names[k]}")
ax3.scatter([0], [0], [0], color="0.15", s=40, label="asteroid")
for nm, (a, b) in zip("ABCD", ((-24, -18), (24, -18), (24, 18), (-24, 18))):
    ax3.text(a, b, 0.0, nm, fontsize=10)
ax3.quiver(0, 0, 0, 0, 0, 7.0, color="#e8a317", lw=2, arrow_length_ratio=0.12)
ax3.text(0, 0, 7.4, "to the Sun", color="#b07a00", fontsize=9, ha="center")
ax3.set_zlim(-0.3, 8.0)
ax3.set_xlabel("$e_2$ [km]"); ax3.set_ylabel("$e_3$ [km]"); ax3.set_zlabel("$e_1$, towards the Sun [km]")
ax3.set_title("the sequence of arcs in the Sun frame of the asteroid"); ax3.view_init(elev=22, azim=-58)
ax3.legend(fontsize=7, ncol=2, loc="upper left")
plt.tight_layout(); plt.show()
```

![figure 2](../img/apo_02.png)

The two diagonal arcs (5 and 7) pass over the Sun-facing side at the closest approach, about 6 km above the surface at 17.6 cm/s; the sides stay 19 to 25 km away. The turn at every
corner costs 0.19 to 0.28 m/s because the arcs are fast (14 to 18 cm/s): a slower sequence is cheaper but the arcs are then bent more, and a rectangle that small
no longer has diagonals that cross the Sun side cleanly at that height.

## 2 · Scenario: Earth tracking, lidar and optical navigation

Earth tracking is one 6 h pass a day (range 1 m, Doppler 0.1 mm/s); onboard, an optical camera (100 $\mu$rad centroiding) and a lidar (0.1 m)
observe the body. **When they observe is set in the observation plan below**: every observation has its own windows (`start_hours` after the epoch, `duration_hours` long, repeated every `period_hours`; `sample_s` between samples), and
the timeline figure after it shows them together with the manoeuvres and the closest approaches. The execution error of every manoeuvre is 1 mm/s per axis plus 1 % along the burn.
Three cases, as for the asteroid.

```python
station = Station("station_a", lat_deg=40.0, lon_deg=0.0)
ground = Pass.preset("deep_space", name="ground", observable="doppler+range", station="station_a", length=hours(6))

# ---- observation plan: edit the windows here (the manoeuvres are at the times of the design, see the table below) ----
# optical camera: 6 h every day from the epoch, one image every 10 min.      Examples:  every=hours(12) (twice a day), start=hours(2) (2 h after the epoch)
optical = Pass(name="optical", observable="angle", between=("probe", "asteroid"), angle_sigma_rad=1e-4, sample=seconds(600), start=hours(0), length=hours(6), every=hours(24))
# lidar: same windows.  For a single window around a closest approach (day 16.0, 384 h): start=hours(384 - 6), length=hours(12), every=days(1e6 / 24)
lidar = Pass(name="lidar", observable="range", between=("probe", "asteroid"), range_sigma_km=1e-4, sample=seconds(600), start=hours(0), length=hours(6), every=hours(24))

# the arcs and manoeuvres of the design, each manoeuvre with an execution error of 1 mm/s per axis plus 1 % along the burn
def probe_with(error_kms, gain_error):
    elements = design.elements(small_body, srp, error_kms=error_kms, gain_error=gain_error)
    return Trajectory(*elements, prior=Prior(position_km=0.05, velocity_kms=1e-6))

scn = Scenario(trajectories={"probe": probe_with(1e-6, 0.01)}, stations=(station,), sources=(ground, optical, lidar),
               start="2030-01-01T00:00:00", duration=seconds(design["t_end"]))
print(scn.describe())
from gogo.model import initial_state
print("distance to Earth at the epoch: %.2f AU" % (np.linalg.norm(initial_state(L(scn))[:3]) / 1.495978707e8))
from gogo.scenario import build_passes
inside = [p for p in build_passes(L(scn)) if any(p.a < t < p.b for t in tm)]
print("ground passes that contain a manoeuvre:", len(inside))
```

```text
Epoch        2030-01-01T00:00:00 to 2030-01-26T00:00:00 UTC (25 d); Greenwich sidereal angle at the start 100.69 deg
Small body   heliocentric orbit at 0.75 AU from the Sun, 1.57 AU from the Earth (RA 303.6, Dec -18.5 deg); prior 100 km, 0.01 m/s per axis
Spacecraft   30.41 km from the body, hyperbolic with respect to the body, v = 13.9 cm/s; relative prior 50 m, 1 mm/s per axis
Dynamics     point-mass gravity of the body, GM = 4e-09 km^3/s^2 (prior 50%) + cannonball SRP, Cr = 1 +- 0.2, area/mass 0.005 m^2/kg (estimated: GM, Cr)
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Tracking     station_a: passes of 6 h centred on meridian transit, every sidereal day, 25 passes in 25 d, first transit 13.5 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass
Manoeuvre    probe at day 4: dv (5.021e-05, 0.0001284, 0.0001369) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    probe at day 7: dv (6.102e-05, 0.0001209, -0.000138) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    probe at day 11: dv (-7.436e-05, -0.0001206, -0.0001379) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    probe at day 14: dv (-9.258e-05, -0.0001112, 0.0002414) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    probe at day 18: dv (6.199e-05, 0.0001161, -0.0002426) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Manoeuvre    probe at day 21: dv (4.246e-05, 0.000126, 0.0002417) km/s, execution error 0.1 cm/s per axis + 1.0% gain
Link         probe -> asteroid: bearing [rad] 0.0001 per 600 s, 6 h every 24 h, 25 windows
Link         probe -> asteroid: range [km] 0.0001 per 600 s, 6 h every 24 h, 25 windows
distance to Earth at the epoch: 1.57 AU
ground passes that contain a manoeuvre: 0
```

**Where this happens.** The orbits of Apophis and the Earth in the heliocentric ecliptic frame, seen from the ecliptic north, with both bodies at the start of the
study and 25 days later (the length of the sequence). The spacecraft stays within 30 km of the asteroid, so on this scale it is the asteroid; the arcs themselves are
drawn in the frame of the asteroid in the figures of section 1.

```python
from gogo.model import _earth_orbit
from gogo import reference as ref
eo = _earth_orbit(L(scn))
sb = small_body
a_k, e_k, i_d, n_d, w_d, M0 = sb.kepler
Ms = np.radians(np.linspace(0, 360, 721))
orb = np.array([ref.state_from_elements(a_k, e_k, np.radians(i_d), np.radians(n_d), np.radians(w_d), M, ref.MU_SUN)[0] for M in Ms]) / ref.AU
n_mean = np.sqrt(ref.MU_SUN / a_k ** 3)
pos_a = lambda t: ref.state_from_elements(a_k, e_k, np.radians(i_d), np.radians(n_d), np.radians(w_d), np.radians(M0) + n_mean * t, ref.MU_SUN)[0] / ref.AU
tE = np.linspace(0, 365.25 * DAY, 400)
rE = np.asarray(eo.state(tE)[0]) / ref.AU
t_end = design["t_end"]
fig, ax = plt.subplots(figsize=(6.4, 6.0))
ax.plot(rE[:, 0], rE[:, 1], color=viz.COLORS[0], lw=1.2, label="Earth")
ax.plot(orb[:, 0], orb[:, 1], color=viz.COLORS[1], lw=1.2, label="Apophis")
ax.plot(0, 0, "o", color="#e8a317", ms=9, label="Sun")
for t, mk, lab in ((0.0, "o", "start of the sequence"), (t_end, "s", f"{t_end / DAY:.0f} days later")):
    re_ = np.asarray(eo.state(np.array([t]))[0][0]) / ref.AU
    ax.plot(re_[0], re_[1], mk, color=viz.COLORS[0], ms=6, mfc="none" if mk == "s" else viz.COLORS[0])
    ax.plot(*pos_a(t)[:2], mk, color=viz.COLORS[1], ms=6, mfc="none" if mk == "s" else viz.COLORS[1])
ax.plot([], [], "ko", ms=5, label="positions at the start"); ax.plot([], [], "ks", ms=5, mfc="none", label=f"after {t_end / DAY:.0f} days")
ax.set_aspect("equal"); ax.set_xlabel("x, heliocentric ecliptic [AU]"); ax.set_ylabel("y [AU]"); ax.set_title("Apophis and Earth orbits, seen from the ecliptic north")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.show()
```

![figure 3](../img/apo_03.png)

**The manoeuvres** (nominal velocity changes of the design; the times are the ends of the arcs):

```python
print(f"{'':>3s} {'time':>22s} {'|dv|':>10s}   components along (Sun, e2, e3) [cm/s]")
for j in range(6):
    c = dv[j] @ Ef.T * 1e5
    print(f"M{j + 1:<2d} day {tm[j] / DAY:5.1f} = {tm[j] / 3600:6.1f} h after the epoch {np.linalg.norm(dv[j]) * 1e6:7.0f} mm/s   ({c[0]:+7.1f}, {c[1]:+7.1f}, {c[2]:+7.1f})")
```

```text
                      time       |dv|   components along (Sun, e2, e3) [cm/s]
M1  day   4.0 =   96.0 h after the epoch     194 mm/s   (   +1.3,   -13.7,   +13.8)
M2  day   7.0 =  168.0 h after the epoch     193 mm/s   (   +1.3,   -13.5,   -13.8)
M3  day  11.0 =  264.0 h after the epoch     198 mm/s   (   +1.2,   +14.2,   -13.7)
M4  day  14.0 =  336.0 h after the epoch     281 mm/s   (   +1.5,   +14.2,   +24.2)
M5  day  18.0 =  432.0 h after the epoch     276 mm/s   (   +1.4,   -13.2,   -24.2)
M6  day  21.0 =  504.0 h after the epoch     276 mm/s   (   +1.3,   -13.1,   +24.3)
```

**Timeline** of everything that happens: Earth tracking passes, optical and lidar windows, the manoeuvres (M1 to M6) and the two closest approaches (CA).

```python
from gogo.schedule import link_windows
G = [(p.a, p.b) for p in build_passes(L(scn)) if p.observable == "doppler"]
W_opt = [(a, b) for _, a, b in link_windows(L(scn), L(scn).links[0])]
W_lid = [(a, b) for _, a, b in link_windows(L(scn), L(scn).links[1])]
obs_rows = [("Earth passes (range, Doppler)", G, "0.45"), ("optical (bearing)", W_opt, viz.COLORS[1]), ("lidar (range)", W_lid, viz.COLORS[2])]

def strips(a, height=0.03):
    "thin bars at the bottom of an axes: when the Earth passes, the optical and the lidar windows are"
    for i, (_, wins, col) in enumerate(obs_rows):
        for t0, t1 in wins:
            a.axvspan(t0 / DAY, t1 / DAY, ymin=i * height, ymax=(i + 1) * height, color=col, lw=0, zorder=1)

def marks(a, labels=True):
    "dashed: manoeuvres (M1..M6); dotted: the closest approaches (CA)"
    for j, t in enumerate(tm):
        a.axvline(t / DAY, color="0.7", lw=0.8, ls="--", zorder=0)
        if labels:
            a.text(t / DAY, 0.99, f"M{j + 1}", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.35")
    for t in ca.values():
        a.axvline(t / DAY, color="0.45", lw=1.0, ls=":", zorder=0)
        if labels:
            a.text(t / DAY, 0.93, "CA", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.2")
    strips(a)

fig, ax = plt.subplots(figsize=(13, 2.6), constrained_layout=True)
for i, (name, wins, col) in enumerate(obs_rows):
    for t0, t1 in wins:
        ax.barh(i, (t1 - t0) / DAY, left=t0 / DAY, height=0.6, color=col)
for j, t in enumerate(tm):
    ax.axvline(t / DAY, color="0.5", lw=1.0, ls="--"); ax.text(t / DAY, -0.45, f"M{j + 1}", ha="center", va="center", fontsize=9)
for k, t in ca.items():
    ax.axvline(t / DAY, color="0.3", lw=1.0, ls=":"); ax.text(t / DAY, -0.45, "CA", ha="center", va="center", fontsize=9)
ax.set_yticks(range(3), [r[0] for r in obs_rows]); ax.set_ylim(-0.6, 3.1); ax.invert_yaxis(); ax.set_xlabel("day"); ax.set_xlim(0, design["t_end"] / DAY)
plt.show()
```

![figure 4](../img/apo_04.png)

## 3 · Knowledge evolution

Position and velocity of the spacecraft **relative to the asteroid** after the data up to each time (RSS of the three axes). Dashed lines mark the manoeuvres (M1 to M6), dotted
lines the two closest approaches (CA); the three thin bars at the bottom of every panel show when the data are taken: Earth passes (grey), optical (orange), lidar (green).
Solid, full colour during passes; lighter between them.

```python
cases = {"Earth tracking only": replace(scn, sources=(ground,)), "+ optical": replace(scn, sources=(ground, optical)),
         "+ optical and lidar": scn}
evs = {k: s.evolution(grid=hours(12), covariance=True) for k, s in cases.items()}

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
for k, (name, ev) in enumerate(evs.items()):
    col = viz.COLORS[k]
    r, b = ev.relative("asteroid", "probe").sigmas(), ev.body("asteroid").sigmas()
    viz.plot_evolution(ax[0], ev, np.linalg.norm(r[:, :3], axis=1) * 1e3, col)
    viz.plot_evolution(ax[1], ev, np.linalg.norm(r[:, 3:], axis=1) * 1e6, col)
    viz.plot_evolution(ax[2], ev, np.linalg.norm(b[:, :3], axis=1), col)
    ax[0].plot([], [], color=col, label=name)
for a, t in zip(ax, ("spacecraft relative to the body: position [m]", "spacecraft relative to the body: velocity [mm/s]", "body heliocentric position [km]")):
    a.set_yscale("log"); a.set_xlabel("day"); a.set_title(t, fontsize=10); marks(a)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3); plt.show()
```

![figure 5](../img/apo_05.png)

Reading: the relative position is the difference of two states that Earth sees only through their sum, so with **Earth tracking alone** it is known to hundreds of metres
to over a kilometre, improving only when the geometry of the arcs helps (after the two close crossings, day 16 and 23). **Optical** navigation brings it to metres, and the **lidar** to
metres and then decimetres. Every manoeuvre makes the knowledge jump back up within a day: its execution error (1 mm/s per axis and 1 %) is three new unknowns that only the
data after it can determine; the velocity knowledge shows it clearly, a spike at every manoeuvre and a fall of two orders of magnitude within days. The body's own heliocentric position
(right) is hardly helped by the onboard data: it is ground-limited.

## 4 · Knowledge at the closest approaches

Two numbers for each diagonal crossing: with the data **up to** the closest approach (real time, what the operations know when it happens) and with **all** the data of the 25
days (after the fact). The radial component is the knowledge of the *altitude*, the quantity that matters for safety; the RSS is the whole relative position.

```python
def rel_knowledge(s, t_event, T):
    "sigma of the position relative to the body at t_event with the data up to T: (radial [m], RSS [m])"
    m, src = compile_model(L(s))
    P = np.asarray(I.physical_covariance(m, src, float(T)))
    r, J = (np.asarray(a) for a in m.trajectory.x_and_psi(float(t_event)))
    Jr = (J[:3] - J[6:9])
    u = (r[:3] - r[6:9]) / np.linalg.norm(r[:3] - r[6:9])
    C = Jr @ P @ Jr.T
    return float(np.sqrt(u @ C @ u)) * 1e3, float(np.sqrt(np.trace(C))) * 1e3

rows = []
print(f"{'':22s} " + "   ".join(f"{'arc %d, day %.1f' % (k + 1, ca[k] / DAY):>34s}" for k in ca))
print(f"{'':22s} " + "   ".join(f"{'real time':>16s} {'after the fact':>17s}" for _ in ca) + "      (radial / RSS, m)")
for name, s in cases.items():
    cells_ = []
    for k in ca:
        rt, af = rel_knowledge(s, ca[k], ca[k]), rel_knowledge(s, ca[k], design["t_end"])
        cells_ += [f"{rt[0]:6.2f} / {rt[1]:6.2f}", f"{af[0]:6.2f} / {af[1]:6.2f}"]
        rows.append((name, k, rt, af))
    print(f"{name:22s} " + "   ".join(f"{c:>16s}" for c in cells_))
```

```text
                                          arc 5, day 16.0                      arc 7, day 23.0
                              real time    after the fact          real time    after the fact      (radial / RSS, m)
```

```text
Earth tracking only     341.29 / 512.03     37.79 / 156.21    314.23 / 447.89     36.81 / 198.89
```

```text
+ optical                 1.25 /   2.61      0.23 /   0.27      0.43 /   0.65      0.31 /   0.35
```

```text
+ optical and lidar       0.26 /   0.54      0.02 /   0.08      0.06 /   0.30      0.02 /   0.09
```

Reading: with Earth tracking alone the altitude at the closest approach is known to a few hundred metres in real time and to about 40 m after the fact; with the optical
camera to 1.3 m (first crossing) and 0.4 m (second) in real time and about 0.3 m after the fact; with the lidar as well to 0.26 m (first) and 6 cm (second), and to 2 cm after the fact.
The second crossing is better known in real time because the first has already taught GM and the body state. The difference between real time and after the fact
is the value of the data that follow.

## 5 · The manoeuvres and the dynamics parameters

```python
s = scn
m, src = compile_model(L(s))
def block(T, i0, n):
    P = np.asarray(I.physical_covariance(m, src, float(T)))
    return P[i0:i0 + n, i0:i0 + n]

print(f"{'manoeuvre':>9s} {'day':>5s} {'|dv|':>10s} {'prior 1-sigma':>14s} {'one day after':>14s} {'all data':>10s}      (1-sigma, RSS of 3 axes, um/s)")
for j in range(6):
    i0 = m.registry.slice_of(f"{L(s).spacecraft[0].name}.manoeuvre[{j}]").start
    vals = [np.sqrt(np.trace(block(T, i0, 3))) * 1e9 for T in (0.0, tm[j] + DAY, design["t_end"])]        # km/s -> um/s
    print(f"{j + 1:9d} {tm[j] / DAY:5.0f} {np.linalg.norm(dv[j]) * 1e6:7.0f} mm/s {vals[0]:14.0f} {vals[1]:14.1f} {vals[2]:10.1f}")
```

```text
manoeuvre   day       |dv|  prior 1-sigma  one day after   all data      (1-sigma, RSS of 3 axes, um/s)
        1     4     194 mm/s           2603           47.3        1.4
        2     7     193 mm/s           2596           43.5        1.3
        3    11     198 mm/s           2629           41.8        1.4
        4    14     281 mm/s           3305           42.2        1.4
```

```text
        5    18     276 mm/s           3258           38.2        1.5
        6    21     276 mm/s           3257           39.4        1.7
```

```python
def parameters(s, ev):
    mm, src_ = compile_model(L(s))
    g = mm.registry.slice_of("dynamics").start                          # GM, then Cr
    gm0 = float(mm.trajectory.p_nom[g])
    out = []
    for t in ev.t:
        P = np.asarray(I.physical_covariance(mm, src_, float(t)))
        out.append((np.sqrt(P[g, g]) / gm0, np.sqrt(P[g + 1, g + 1])))
    return np.array(out)

par = {k: parameters(s_, evs[k]) for k, s_ in cases.items()}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
for k, (name, ev) in enumerate(evs.items()):
    viz.plot_evolution(ax[0], ev, par[name][:, 0], viz.COLORS[k]); viz.plot_evolution(ax[1], ev, par[name][:, 1], viz.COLORS[k])
    ax[0].plot([], [], color=viz.COLORS[k], label=name)
for a, t in zip(ax, ("GM, relative 1-sigma (prior 0.5)", "Cr, 1-sigma (prior 0.2)")):
    a.set_yscale("log"); a.set_xlabel("day"); a.set_title(t, fontsize=10); marks(a)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3); plt.show()
print({k: f"GM {v[-1, 0]:.1e} (rel), Cr {v[-1, 1]:.1e}" for k, v in par.items()})
```

![figure 6](../img/apo_06.png)

```text
{'Earth tracking only': 'GM 8.6e-03 (rel), Cr 1.9e-03', '+ optical': 'GM 1.8e-04 (rel), Cr 1.3e-04', '+ optical and lidar': 'GM 9.8e-05 (rel), Cr 7.2e-05'}
```

Reading: the manoeuvres are reconstructed from the data after them: a day later the size of each is known to 38 to 47 $\mu$m/s (against a prior of 2.6 to 3.3 mm/s) and with all the data
to about 1.5 $\mu$m/s. GM is learned in two stages: in the first days (the epoch arc is long and slow) and at the first close crossing on day 16, where the bending of the arc is
large; the data after it bring GM to $10^{-4}$ (optical) or $5\times10^{-5}$ (optical and lidar), from the 50 % prior. Cr follows. A close flyby is the most direct way to measure the mass of a small body.

## 6 · Does the manoeuvre execution error matter?

The execution error of every manoeuvre (isotropic, per axis; no gain error here) from 0.1 to 100 mm/s, with Earth tracking alone, with the optical camera, and with the lidar added. Altitude at the first close crossing
in real time (data up to it), and GM (relative 1-sigma, all data).

```python
print(f"{'execution error':>16s} | " + " | ".join(f"{k:^28s}" for k in cases))
print(f"{'':>16s} | " + " | ".join(f"{'altitude [m]':>14s} {'GM rel.':>13s}" for _ in cases))
for sig in (1e-7, 1e-6, 1e-5, 1e-4):
    cells_ = []
    for name in cases:
        s_ = replace(cases[name], trajectories={"probe": probe_with(sig, 0.0)})
        rt = rel_knowledge(s_, ca[4], ca[4])
        mm, src_ = compile_model(L(s_))
        g = mm.registry.slice_of("dynamics").start
        P = np.asarray(I.physical_covariance(mm, src_, float(design["t_end"])))
        cells_.append(f"{rt[0]:14.2f} {np.sqrt(P[g, g]) / float(mm.trajectory.p_nom[g]):13.1e}")
    print(f"{sig * 1e6:13.1f} mm/s | " + " | ".join(cells_))
```

```text
 execution error |     Earth tracking only      |          + optical           |     + optical and lidar     
                 |   altitude [m]       GM rel. |   altitude [m]       GM rel. |   altitude [m]       GM rel.
```

```text
          0.1 mm/s |         171.65       5.0e-03 |           1.23       1.8e-04 |           0.26       9.8e-05
```

```text
          1.0 mm/s |         326.01       8.1e-03 |           1.25       1.8e-04 |           0.26       9.8e-05
```

```text
         10.0 mm/s |         407.56       1.4e-02 |           1.25       1.8e-04 |           0.26       9.8e-05
```

```text
        100.0 mm/s |         689.36       2.0e-02 |           1.25       1.8e-04 |           0.26       9.8e-05
```

Reading: with the onboard data the execution error does not matter at all (the columns are identical from 0.1 to 100 mm/s), because the data after each manoeuvre reconstruct it within a day
(previous table), so the knowledge is set by the measurements. With Earth tracking alone, which sees the relative motion poorly, it matters a lot: the altitude at the first crossing goes from 170 m to
690 m and GM from 0.5 % to 2 % as the execution error grows from 0.1 to 100 mm/s. A well-executed manoeuvre is worth the most when the data are weak.

## 7 · Notes
* **Changing the plan.** The observation windows are set in the *observation plan* cell of section 2 (start, duration, period and sample interval of the optical and the lidar windows; the Earth passes are the `ground` pass, `length`). The manoeuvre times are the arc lengths of the design
  (`durations_days` in section 1; a manoeuvre is at the end of every arc, and the times must be multiples of the integration step, which the design adjusts); the timeline and the markers follow.
* The arcs are designed with the nominal GM and Cr; the knowledge is linear around that nominal arc (the cached arc from didi gives the exact sensitivities, including to every
  manoeuvre), which is adequate while the uncertainty is small compared with the bending: a 50 % error on GM changes the deflection at a crossing by a large factor, so for
  a non-linear check propagate perturbed designs (`proximity.design_sequence`) and compare.
* The cache has one grid for the whole sequence with the manoeuvres on grid nodes (the step divides every arc). A pass that contained a manoeuvre would see a kink in the
  Doppler; the schedule here has none (checked above).
* Not modelled: irregular gravity of the body, spin and landmarks, thruster misalignment and the real force of every manoeuvre
  (here: an isotropic error plus a gain error), occultation by the body, light time.
* The rectangle is written out explicitly above; `X.arc_sequence(small_body, probe, waypoints, durations_days, closest_km={arc: altitude})` builds a chain of arcs through any waypoints given in the Sun frame
  (x towards the Sun), solves the common height for the asked closest approaches, and warns about an impact, the mirror (far-side) branch and a manoeuvre inside a ground pass.
* The epoch (mean anomaly), the Earth geometry, the noise levels, the size of the rectangle and the 4 d / 3 d / 5 km values are placeholders to be replaced by mission data.
