<!-- generated from earth_orbiter_demo.ipynb by nb2md.py -->
# gogo · example: knowledge evolution of an Earth orbiter

A spacecraft on a highly elliptical Earth orbit: **perigee 6 Earth radii, apogee 17 Earth radii, inclination
15°**, tracked by one ground station with **two 5-minute range + Doppler passes per orbit**. How well is its
position known, **radially, along the track and across the track**, as the passes accumulate, and which passes matter?

This is the same engine as the deep-space notebook (`knowledge_evolution_demo.ipynb`) with the Earth-orbit
dynamics model: a geocentric two-body orbit, the station on the rotating Earth, and a pass schedule that follows
the **orbit phase** instead of the meridian transit. As there, nothing is simulated: the information of the passes
is accumulated and inverted, so the results are formal 1σ values of a covariance analysis.

Contents
1. Setup and scenario
2. Orbit and visibility
3. Knowledge evolution
4. What the data type and the pass length do
5. Which pass matters most?
6. Beyond σ: correlations, axes, velocity and Kepler elements
7. Presets, and how to override them
8. J2 as an option
9. Notes

## 1 · Setup and scenario

```python
import sys, pathlib
root = pathlib.Path.cwd()
if not (root / "gogo").exists():           # running from examples/
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Prior, Pass, AccelNoise
from gogo import scenario as sc          # `sc` also holds the lower-level functions that read the settings the interface lowers to
from gogo import reference as ref
from gogo import viz
from gogo.units import days, hours, minutes, seconds
from gogo.settings import R_EARTH
DAY, HOUR = 86400.0, 3600.0
viz.apply_style()

earth_floor = AccelNoise.preset("earth_orbit")      # floor of dynamic noise: unmodelled acceleration (SRP, drag, residual gravity), 0.1 nm/s^2 per axis,
                                                    # a new independent value every 48 h, estimated together with the orbit

def orbit(keprad=(6.0 * R_EARTH, 17.0 * R_EARTH, 15.0, 0.0, 0.0, 0.0), prior=Prior(position_km=10.0, velocity_kms=1e-3), noise=earth_floor, j2=False):
    "an Earth orbit from its perigee and apogee RADII from the Earth centre [km], then i, Omega, omega, M [deg]; the prior is the a-priori 1-sigma of the epoch state"
    return Trajectory(Arc("orbit", Kepler(central="earth", keprad=keprad, origin="earth", axes="equatorial", j2=j2)), prior=prior, noise=noise)

tracking = Pass.preset(
    "ground_earth_orbit",            # range 5 m, Doppler 1 mm/s per 60 s, range bias 5 m, Doppler bias ~ 0 (section 7)
    name="tracking", observable="doppler+range", station="station_a",
    passes_per_orbit=2,              # evenly spaced in mean anomaly, first one at perigee
    orbit_phase_deg=0.0,
    length=minutes(5),               # 5 minutes
    slide=hours(6),                  # a pass may slide up to 6 h to the best visibility ...
    elevation_mask_deg=10.0,         # ... and must be above 10 deg elevation over its whole length
)
scn = Scenario(trajectories={"probe": orbit()}, stations=(Station("station_a", lat_deg=40.0, lon_deg=0.0),), sources=(tracking,),
               start="2030-01-01T00:00:00", duration=days(14))
low = scn.lowered()                  # the same scenario as the settings the lower-level functions (and the reference solver) read

def tracked(s, **fields):
    "copy of the scenario with fields of its tracking changed"
    return replace(s, sources=(replace(s.source("tracking"), **fields),))

print(scn.describe())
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
Accel noise  probe: 0.1 nm/s^2 per axis, independent every 48 h (from day 0)
```

A few choices worth knowing:

* **Radii are geocentric** (6 and 17 Earth radii from the Earth centre, not altitudes). That gives a semi-major
  axis of 11.5 Earth radii, an eccentricity of 0.48 and a period of 54.9 h, so a 14-day study spans about six
  orbits.
* **The schedule is by orbit phase.** Every orbit has a pass at mean anomaly 0° (perigee) and one at 180° (apogee).
  A 5-minute pass at a fixed phase is only possible when the station can see the spacecraft, which depends on the
  Earth's rotation, so each pass may **slide by up to ±6 h** to the time where the lowest elevation over the pass is
  highest, and a pass that cannot clear the 10° mask is **dropped**. The numbers used by `drop` are the
  nominal slots (1, 2, 3, ...), so they keep their meaning with and without a mask.
* **The prior is a choice, not a fact:** 10 km and 1 m/s per axis. Change it with `prior_sigma`.
* **The noise is that of ground tracking of an Earth orbiter, not of deep space** (the `ground_earth_orbit` and
  `earth_orbit` presets, section 7): range 5 m and Doppler 1 mm/s per 60 s, with a range bias of 5 m in every pass (the Doppler bias is essentially zero by default, 0.1 µm/s, but can be set), and a **floor of dynamic noise**, an unmodelled acceleration
  (solar radiation pressure, drag, residual gravity) of 0.1 nm/s² per axis with a new independent value every 48 h,
  estimated together with the orbit. With these values the semi-major axis ends up known to about 1 m (1σ) after 14 days;
  the levels are placeholders to be replaced by the values of the real station and spacecraft.

## 2 · Orbit and visibility

```python
model = sc.build_model(low)
a_km, e, n_rad, M0 = ref.kepler_elements(model.p_nom[:3], model.p_nom[3:], model.mu)
period = 2 * np.pi / n_rad
nominal = sc.orbit_slots(low, low.tracking[0], model)
wins = sc.numbered_windows(low, low.tracking[0])
kept = {k for k, _, _ in wins}
print(f"period {period / HOUR:.2f} h, {len(nominal)} nominal slots in {low.duration_days:g} d, "
      f"{len(wins)} passes kept, lost to visibility: {[k for k in range(1, len(nominal) + 1) if k not in kept]}")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.5]})
# left: the orbit seen from the north pole, the station direction at the first pass, and where the passes happen
t = np.linspace(0, period, 600)
r, _ = model.spacecraft(t, model.p_nom)
R = ref.R_EARTH
ax0.add_patch(plt.Circle((0, 0), 1, color="#cfd8e3", zorder=1))
ax0.plot(r[:, 0] / R, r[:, 1] / R, color=viz.INK2, lw=1.2, zorder=2)
for k, a, b in wins:
    c = 0.5 * (a + b)
    rc, _ = model.spacecraft(np.array([c]), model.p_nom)
    perigee_side = ((k - 1) % 2 == 0)
    ax0.plot(rc[0, 0] / R, rc[0, 1] / R, "o", ms=5, color=viz.COLORS[0] if perigee_side else viz.COLORS[1], zorder=3)
rp, _ = model.spacecraft(np.array([0.0]), model.p_nom)
ax0.plot(rp[0, 0] / R, rp[0, 1] / R, "k*", ms=9, zorder=4)
ax0.annotate("perigee", (rp[0, 0] / R, rp[0, 1] / R), textcoords="offset points", xytext=(6, 4), fontsize=8)
ax0.set_aspect("equal"); ax0.set_xlabel("x [Earth radii]"); ax0.set_ylabel("y [Earth radii]")
ax0.set_title("Orbit seen from the north pole")
ax0.plot([], [], "o", color=viz.COLORS[0], label="perigee-phase pass (after sliding)")
ax0.plot([], [], "o", color=viz.COLORS[1], label="apogee-phase pass (after sliding)")
ax0.legend(loc="lower left", fontsize=7.5)

# right: distance and elevation over the first 8 days with the passes marked
tt = np.arange(0, 8 * DAY, 120.0)
dist = np.linalg.norm(model.spacecraft(tt, model.p_nom)[0], axis=1) / R
el = sc.elevation_deg(scn, 0, tt, model)
ax1.plot(tt / DAY, dist, color=viz.INK2, lw=1.2, label="distance from the Earth centre [Earth radii]")
ax1.set_xlabel("time [days]"); ax1.set_ylabel("distance [Earth radii]"); ax1.set_xlim(0, 8)
ax1b = ax1.twinx()
ax1b.plot(tt / DAY, el, color=viz.COLORS[2], lw=1.0, alpha=0.7)
ax1b.axhline(10, color=viz.COLORS[2], lw=0.8, ls=":")
ax1b.set_ylabel("elevation at the station [deg]", color=viz.COLORS[2]); ax1b.set_ylim(-90, 90); ax1b.grid(False)
for k, a, b in wins:
    if a < 8 * DAY:
        c = 0.5 * (a + b)
        ax1b.plot(c / DAY, float(sc.elevation_deg(scn, 0, c, model)[0]), "o", ms=5, mfc=viz.SURFACE, mec=viz.INK, mew=1.2, zorder=5)
        ax1b.annotate(str(k), (c / DAY, float(sc.elevation_deg(scn, 0, c, model)[0])), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
ax1.set_title("Distance, station elevation and the passes (numbered by slot)")
plt.tight_layout()
```

```text
period 54.92 h, 13 nominal slots in 14 d, 8 passes kept, lost to visibility: [1, 3, 6, 9, 11]
```

![figure 1](../img/eo_01.png)

The same orbit in three projections of the inertial equatorial frame, with the arcs flown during the passes highlighted (perigee-phase passes
in blue, apogee-phase in orange; the pass arcs are minutes long, so they are drawn thick), and the **ground track** on the rotating Earth with
the parts of the orbit where the station sees the spacecraft above the 10° mask. The dashed circle is the station's 10° visibility footprint for a
spacecraft at the perigee radius; at apogee the footprint is far larger, which is why the apogee passes slide so little.

```python
t = np.linspace(0, period, 800)
r, _ = model.spacecraft(t, model.p_nom)
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9))
for ax, (i, j, lab) in zip(axs, ((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
    ax.add_patch(plt.Circle((0, 0), 1, color="#cfd8e3", zorder=1))
    ax.plot(r[:, i] / R, r[:, j] / R, color=viz.INK2, lw=0.9, alpha=0.6, zorder=2)
    for k, a, b in wins:
        ts = np.linspace(a, b, 20)
        rs, _ = model.spacecraft(ts, model.p_nom)
        col = viz.COLORS[0] if (k - 1) % 2 == 0 else viz.COLORS[1]
        ax.plot(rs[:, i] / R, rs[:, j] / R, color=col, lw=4.0, solid_capstyle="round", zorder=3)
    ax.set_aspect("equal"); ax.set_title(f"projection {lab}")
    ax.set_xlabel(["x", "y"][i if i < 2 else 1] + " [Earth radii]"); ax.set_ylabel(["x", "y", "z"][j] + " [Earth radii]")
axs[0].plot([], [], color=viz.COLORS[0], lw=4, label="perigee-phase passes"); axs[0].plot([], [], color=viz.COLORS[1], lw=4, label="apogee-phase passes")
axs[0].legend(loc="lower left", fontsize=7.5)
plt.tight_layout()

# ground track over the whole study, coloured where the station sees the spacecraft above the mask
st = low.stations[0]
tg = np.arange(0, low.duration_days * DAY, 60.0)
rg, _ = model.spacecraft(tg, model.p_nom)
lon = (np.degrees(np.arctan2(rg[:, 1], rg[:, 0])) - low.gmst_deg - np.degrees(ref.OMEGA_EARTH) * tg + 180.0) % 360.0 - 180.0
lat = np.degrees(np.arcsin(rg[:, 2] / np.linalg.norm(rg, axis=1)))
vis = sc.elevation_deg(low, 0, tg, model) >= low.tracking[0].elevation_mask_deg
fig, ax = plt.subplots(figsize=(11.5, 4.2))
brk = np.where(np.abs(np.diff(lon)) > 180.0)[0] + 1
for seg in np.split(np.arange(len(tg)), brk):
    ax.plot(lon[seg], lat[seg], color=viz.INK2, lw=0.6, alpha=0.5)
for seg in np.split(np.arange(len(tg))[vis], np.where(np.diff(np.arange(len(tg))[vis]) > 1)[0] + 1):
    if len(seg) > 1:
        ax.plot(lon[seg], lat[seg], color=viz.COLORS[2], lw=2.0)
ax.plot(st.lon_deg, st.lat_deg, "k^", ms=9, zorder=5); ax.annotate(st.name, (st.lon_deg, st.lat_deg), textcoords="offset points", xytext=(7, 5), fontsize=8)
rr = float(np.linalg.norm(model.p_nom[:3])) / R                                            # footprint at the perigee radius
el0 = np.radians(low.tracking[0].elevation_mask_deg)
ang = np.degrees(np.arccos(np.cos(el0) / rr) - el0)
th = np.linspace(0, 2 * np.pi, 200)
fl = np.degrees(np.arcsin(np.clip(np.sin(np.radians(st.lat_deg)) * np.cos(np.radians(ang)) + np.cos(np.radians(st.lat_deg)) * np.sin(np.radians(ang)) * np.cos(th), -1, 1)))
fo = st.lon_deg + np.degrees(np.arctan2(np.sin(th) * np.sin(np.radians(ang)) * np.cos(np.radians(st.lat_deg)),
                                       np.cos(np.radians(ang)) - np.sin(np.radians(st.lat_deg)) * np.sin(np.radians(fl))))
fo = (fo + 180.0) % 360.0 - 180.0
o = np.argsort(fo); ax.plot(fo[o], fl[o], "k--", lw=0.8, alpha=0.7)
ax.plot([], [], color=viz.INK2, lw=0.8, label="ground track"); ax.plot([], [], color=viz.COLORS[2], lw=2, label="station sees it above the mask")
ax.plot([], [], "k--", lw=0.8, label="10 deg footprint boundary at the perigee radius (visible above the curve)")
ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xlabel("longitude [deg]"); ax.set_ylabel("latitude [deg]")
ax.set_title("Ground track over 14 days and the visibility from the station"); ax.legend(loc="lower left", fontsize=7.5)
plt.tight_layout()
```

![figure 2](../img/eo_02.png)

![figure 3](../img/eo_03.png)

Left: the orbit and where the passes really happen. Right: distance and the station elevation of the nominal orbit,
with the passes that survive the 10° mask. The station sees the spacecraft over about half of each day, the orbit
period is 2.29 days, and the two do not line up, so only **9 of the 13 nominal slots** can be tracked (slots 3, 5, 9
and 11 never clear the mask within ±6 h). The perigee-phase passes that remain (slots 1, 7 and 13) have slid away
from perigee to 8 to 9 Earth radii, because the 6 Earth-radii perigee itself is rarely visible; the apogee-phase
ones stay near 16 to 17.

## 3 · Knowledge evolution

```python
import time
t0 = time.time(); ev = scn.evolution(grid=hours(1), label="2 passes per orbit"); t1 = time.time() - t0
t0 = time.time(); ev = scn.evolution(grid=hours(1), label="2 passes per orbit"); t2 = time.time() - t0
print(f"{len(ev.t)} epochs: {t1:.1f} s the first time (compilation), {t2 * 1e3:.0f} ms afterwards")

fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), sharex=True, sharey=True)
for ax, q, title, c in ((axs[0], "radial", "Radial 1σ [km]", viz.COLORS[0]),
                        (axs[1], "along", "Along-track 1σ [km]", viz.COLORS[1]),
                        (axs[2], "cross", "Cross-track 1σ [km]", viz.COLORS[2])):
    viz.plot_evolution(ax, ev, q, c)
    ax.set_yscale("log"); ax.set_title(title); ax.set_xlabel("time [days]")
    for k in range(int(low.duration_days * DAY / period) + 1):                # perigee passages
        ax.axvline(k * period / DAY, color=viz.GRID, lw=0.8, zorder=0)
axs[0].text(0.02, 0.04, "grey verticals: perigee passages", transform=axs[0].transAxes, fontsize=7.5, color=viz.INK2)
plt.tight_layout()

print("\n pass  start[d]   radial before/after   along before/after   cross before/after   [km]")
for k, (a, b) in enumerate(ev.windows):
    i0, i1 = np.searchsorted(ev.t, a), np.searchsorted(ev.t, b)
    r0, r1 = ev.sigma_rtn[i0], ev.sigma_rtn[i1]
    print(f"{wins[k][0]:5d}  {a / DAY:8.2f}   {r0[0]:8.4f} {r1[0]:8.4f}   {r0[1]:8.4f} {r1[1]:8.4f}   {r0[2]:8.4f} {r1[2]:8.4f}")
i = np.searchsorted(ev.t, low.t_end)
print(f"\nday 14: radial {ev.sigma_radial[i] * 1e3:.1f} m, along-track {ev.sigma_along[i] * 1e3:.1f} m, cross-track {ev.sigma_cross[i] * 1e3:.1f} m")
```

```text
352 epochs: 12.7 s the first time (compilation), 245 ms afterwards
```

```text

 pass  start[d]   radial before/after   along before/after   cross before/after   [km]
    2      1.22   281.3212   1.4233   411.2338  71.9397    28.2352  27.8713
    4      3.18     7.7087   1.0078    59.6907   6.6308    26.8302  25.9761
    5      4.82     0.4264   0.1809     2.7832   0.2026    12.8949   3.3876
    7      7.03     0.1262   0.0265     0.1154   0.0904     3.4185   0.3704
    8      8.23     0.0263   0.0257     0.2537   0.2008     0.6039   0.5788
   10     10.16     0.0208   0.0206     0.1886   0.1665     0.5527   0.5352
   12     12.33     0.0183   0.0180     0.1618   0.1550     0.5175   0.4807
   13     13.93     0.0388   0.0181     0.1037   0.0515     0.3101   0.2795

day 14: radial 17.4 m, along-track 54.8 m, cross-track 314.2 m
```

![figure 4](../img/eo_04.png)

Each pass is a short, large step down (the circle is the knowledge just before the pass, the dot just after it; the
solid segment is the pass itself, light colour is the time between passes). The components are very different:

* **Radial and along-track** are well determined. Range and Doppler measure the distance and its rate along the line
  of sight and over the orbit that fixes the in-plane position: about 16 m radially and 44 m along-track at day 14.
* **Cross-track is the weak direction:** 301 m at day 14, seven times worse than along-track, and it dominates the total (about 300 m).
  A plausible reason (not tested here) is that a single station senses the out-of-plane position only through the
  Earth's rotation and the changing line of sight, which is a weak signal for a 15° inclination.
* Pass 4 does the largest single step (at day 3.4 the cross-track error drops from 26 km to 1.5 km), the passes after it
  bring it to about 0.3 to 0.6 km, and the random accelerations keep it from going much lower.

Between passes the curves oscillate with the orbit: the error of a state grows and shrinks through the orbital motion
(a velocity error becomes a position error a quarter of an orbit later), and the three axes turn with the spacecraft.

## 4 · What the data type and the pass length do

```python
variants = [
    ("range + Doppler (base)", scn),
    ("range only",             tracked(scn, observable="range")),
    ("Doppler only",           tracked(scn, observable="doppler")),
    ("no range bias",          tracked(scn, range_bias_sigma_km=None)),
    ("Doppler bias 1 mm/s",    tracked(scn, doppler_bias_sigma_kms=1e-6)),
    ("10 min passes",          tracked(scn, length=minutes(10))),
    ("1 h passes",             tracked(scn, length=hours(1))),
]
PAL = viz.COLORS + ["#7a5ac8", "#8a8a8a"]       # colours for the variants
evs = [s.evolution(grid=hours(1), label=n) for n, s in variants]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
for ax, q, title in zip(axs, ("radial", "along", "cross"), ("Radial 1σ [km]", "Along-track 1σ [km]", "Cross-track 1σ [km]")):
    for i, e_ in enumerate(evs):
        viz.plot_evolution(ax, e_, q, PAL[i], lw=1.6, markers=False)
        if q == "radial":
            ax.plot([], [], color=PAL[i], lw=2, label=e_.label)
    ax.set_yscale("log"); ax.set_xlabel("time [days]"); ax.set_title(title)
axs[0].legend(fontsize=7.5, loc="upper right")
plt.tight_layout()

print(f"{'variant':26} {'passes':>6}   day 14: radial  along  cross [m]     total [m]")
for (n, s), e_ in zip(variants, evs):
    r = e_.sigma_rtn[np.searchsorted(e_.t, 14 * DAY)] * 1e3
    print(f"{n:26} {len(e_.windows):6d}   {r[0]:14.1f} {r[1]:6.1f} {r[2]:6.1f}   {np.linalg.norm(r):12.1f}")
```

```text
variant                    passes   day 14: radial  along  cross [m]     total [m]
range + Doppler (base)          8             17.4   54.8  314.2          319.4
range only                      8            152.7  176.2 2860.3         2869.8
Doppler only                    8             77.8  466.0  648.0          801.9
no range bias                   8             14.2   29.9  270.8          272.8
Doppler bias 1 mm/s             8             32.4   65.6  608.2          612.5
10 min passes                   8             14.1   49.3  248.7          253.9
1 h passes                      8              8.2   35.0  125.4          130.5
```

![figure 5](../img/eo_05.png)

* **Range and Doppler both matter, and together far better.** Range only is 4.2 times worse than range + Doppler in total
  (cross-track 1270 m against 301 m), Doppler only is 2.0 times worse (584 m). Doppler is the stronger of the two here;
  a plausible reason (not tested separately) is that the range carries a 5 m bias in every pass and the Doppler none.
* **The bias matters:** without the per-pass range bias the cross-track error falls from 301 m to 241 m, and a 1 mm/s
  Doppler bias in every pass would nearly double it (556 m). Both depend on the bias priors, placeholders like the noise levels.
* **Pass length helps, with diminishing returns.** 10-minute passes bring cross-track from 301 m to 234 m, 1 h passes
  (12 times the station time) to 119 m. Radial and along-track improve by less than a factor 2.3. The 1 h variant has 8 passes rather than 9 because a pass of that length has to stay above the mask
  for the whole hour.

### Perigee passes against apogee passes, and ignoring visibility

```python
rows = [
    ("both (base)",                  scn),
    ("perigee passes only",          tracked(scn, passes_per_orbit=1, orbit_phase_deg=0.0)),
    ("apogee passes only",           tracked(scn, passes_per_orbit=1, orbit_phase_deg=180.0)),
    ("both, visibility ignored",     tracked(scn, slide=seconds(0), elevation_mask_deg=None)),
]
print(f"{'schedule':28} {'passes':>6}   day 14 [m]: radial  along  cross     cross-track at day 7 [km]")
for n, s in rows:
    e_ = s.evolution(grid=hours(1))
    r = e_.sigma_rtn[np.searchsorted(e_.t, 14 * DAY)] * 1e3
    print(f"{n:28} {len(e_.windows):6d}   {r[0]:20.1f} {r[1]:6.1f} {r[2]:6.1f}   {e_.sigma_cross[np.searchsorted(e_.t, 7 * DAY)]:20.2f}")
```

```text
schedule                     passes   day 14 [m]: radial  along  cross     cross-track at day 7 [km]
```

```text
both (base)                       8                   17.4   54.8  314.2                   3.30
```

```text
perigee passes only               3                  341.2  109.4 6833.7                  11.63
```

```text
apogee passes only                5                  106.7  544.9  728.4                   9.36
```

```text
both, visibility ignored         13                   10.4   26.8  124.5                   0.11
```

This comparison is **confounded by the number of passes**: only 3 of the perigee-phase slots survive the
visibility mask, against 6 apogee-phase ones, so "perigee only" is simply a much thinner schedule (and has a
week without data, in which the cross-track uncertainty is still 11.7 km at day 7 and 4.5 km at day 14). Per pass, both kinds matter, as the next
section shows. The last row shows why visibility has to be in the model: ignoring it adds four passes that the
station cannot see and makes the day-14 total look 2.4 times better than it can be.

## 5 · Which pass matters most?

```python
base = np.array(sc.knowledge_rtn(low, low.t_end))
cost = []
for k, a, b in wins:
    lost = np.array(sc.knowledge_rtn(scn.drop("tracking", k).lowered(), low.t_end))
    cost.append(lost / base - 1.0)                                  # (R, T, N) relative increase
cost = np.array(cost)
total = [np.linalg.norm(base * (1 + c)) / np.linalg.norm(base) - 1.0 for c in cost]
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(wins)); w = 0.27
for j, (nm, col) in enumerate((("radial", viz.COLORS[0]), ("along-track", viz.COLORS[1]), ("cross-track", viz.COLORS[2]))):
    ax.bar(x + (j - 1) * w, cost[:, j] * 100, w, color=col, label=nm)
ax.set_xticks(x); ax.set_xticklabels([f"{k}" for k, _, _ in wins])
ax.set_xlabel("lost pass (nominal slot number)"); ax.set_ylabel("increase of σ at day 14 [%]")
ax.set_title("Cost of losing one pass"); ax.legend(fontsize=8)
plt.tight_layout()
print("pass   day    radial  along  cross   total")
for (k, a, b), c, tt in zip(wins, cost, total):
    print(f"{k:4d} {a / DAY:6.2f}  {c[0] * 100:6.1f} {c[1] * 100:6.1f} {c[2] * 100:6.1f}  {tt * 100:6.1f}  %")
```

```text
pass   day    radial  along  cross   total
   2   1.22     5.8    4.3    6.2     6.2  %
   4   3.18     5.5   10.3    5.7     5.8  %
   5   4.82    36.5   23.2   40.1    39.6  %
   7   7.03     1.6   20.5    1.2     1.8  %
   8   8.23    14.9   12.0   18.7    18.5  %
  10  10.16     0.5   10.6    0.2     0.6  %
  12  12.33     8.9    4.8   12.1    11.9  %
  13  13.93   109.0   83.0    8.2    11.6  %
```

![figure 6](../img/eo_06.png)

The value of a pass is not simply "early is better". Losing the last pass (13) costs most in total (26%), then pass 6 (19%), passes 1 and 2 (about 11%) and
pass 7 (10%); losing pass 4, which is the one that cuts the cross-track error from 26 km to
1.5 km when it happens, costs almost nothing at day 14 (0.2%), because passes 6 and 7 do the same job again later. The components
react differently: the along-track error is hit hardest by losing pass 13 (46%), then passes 6, 7 and 8 (18 to 22%), the radial one by
pass 13 (62%), while the total follows the cross-track component, which is the largest. Which combinations matter
is what the missing-pass analysis of Phase 3 will answer in one vectorised call.

## 6 · Beyond σ: correlations, axes, velocity and Kepler elements

The engine has the full 6×6 state covariance all along (position and velocity). `evolution(..., covariance=True)` keeps it
and `ev.covariance()` offers the views of `gogo.metrics`: sigmas and correlations in RTN for position **and velocity**, the
principal axes of the error ellipsoid, and the **Kepler elements** of the orbit with their covariance. The velocity
components are those of the inertial velocity error along the instantaneous R, T, N axes.

```python
from gogo import metrics as mt
evc = scn.evolution(grid=hours(1), covariance=True)
cov = evc.covariance()
s_rtn = cov.sigmas()                                      # (T, 6): R, T, N [km], vR, vT, vN [km/s]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), sharex=True)
for k, (nm, c) in enumerate((("R", viz.COLORS[0]), ("T", viz.COLORS[1]), ("N", viz.COLORS[2]))):
    viz.plot_evolution(axs[0], evc, s_rtn[:, k] * 1e3, c, lw=1.8, markers=False)
    viz.plot_evolution(axs[1], evc, s_rtn[:, 3 + k] * 1e6, c, lw=1.8, markers=False)
    axs[0].plot([], [], color=c, lw=2, label=nm)
    axs[1].plot([], [], color=c, lw=2, label="v" + nm)
for a, ttl, yl in zip(axs, ("Position 1σ [m]", "Velocity 1σ [mm/s]"), ("m", "mm/s")):
    a.set_yscale("log"); a.set_title(ttl); a.set_xlabel("time [days]"); a.legend(fontsize=8, ncol=3)
plt.tight_layout()
i = np.searchsorted(evc.t, low.t_end)
print("day 14, 1-sigma:  " + "   ".join(f"{n} {v:.3g}" for n, v in zip(("R [m]", "T [m]", "N [m]"), s_rtn[i, :3] * 1e3))
      + "   |   " + "   ".join(f"{n} {v:.3g}" for n, v in zip(("vR", "vT", "vN"), s_rtn[i, 3:] * 1e6)) + " mm/s")
```

```text
day 14, 1-sigma:  R [m] 17.4   T [m] 54.8   N [m] 314   |   vR 2.72   vT 1.32   vN 10.3 mm/s
```

![figure 7](../img/eo_07.png)

Velocity is not a by-product of position: the cross-track velocity, like the cross-track position, is the weakest
(9.5 mm/s against 2.2 mm/s radially and 1.1 mm/s along-track at day 14). The next picture shows how the six components are tied together.

```python
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, (day, ttl) in zip(axs, ((3.45, "day 3.45, just after the fourth pass"), (14.0, "day 14"))):
    j = np.searchsorted(evc.t, day * DAY)
    C = cov.correlation()[j]
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
    ax.set_xticks(range(6)); ax.set_xticklabels(mt.STATE_NAMES); ax.set_yticks(range(6)); ax.set_yticklabels(mt.STATE_NAMES)
    for a_ in range(6):
        for b_ in range(6):
            ax.text(b_, a_, f"{C[a_, b_]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(C[a_, b_]) > 0.6 else viz.INK)
    ax.set_title("Correlation in RTN, " + ttl, fontsize=9)
plt.tight_layout()
print(scn.covariance(days(14)).table().split("principal")[0])
```

```text
RTN 1-sigma              R           T           N          vR          vT          vN
                     17.38       54.76       314.2       2.722       1.322       10.32   [m, mm/s]
correlations (RTN):
     R   1.00   0.36   0.95  -0.35  -0.22   0.41
     T   0.36   1.00   0.26  -0.98   0.81  -0.43
     N   0.95   0.26   1.00  -0.26  -0.27   0.45
    vR  -0.35  -0.98  -0.26   1.00  -0.84   0.54
    vT  -0.22   0.81  -0.27  -0.84   1.00  -0.80
    vN   0.41  -0.43   0.45   0.54  -0.80   1.00
```

![figure 8](../img/eo_08.png)

At day 14 the radial position is correlated 0.95 with the cross-track position: the
radial error is almost entirely the projection of the dominant cross-track error (the next section of the output
confirms this with the principal axes). Position and velocity of the same axis are less tied: radially
they are correlated −0.39, along-track 0.71 and cross-track 0.53.

```python
pa = cov.principal_axes()
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), sharex=True)
for k, (nm, c) in enumerate((("major", viz.COLORS[2]), ("middle", viz.COLORS[1]), ("minor", viz.COLORS[0]))):
    viz.plot_evolution(axs[0], evc, pa["sigma"][:, k] * 1e3, c, lw=1.8, markers=False)
    axs[0].plot([], [], color=c, lw=2, label=nm)
axs[0].set_yscale("log"); axs[0].set_title("Principal axes of the position error, 1σ [m]"); axs[0].legend(fontsize=8); axs[0].set_xlabel("time [days]")
for k, (nm, c) in enumerate((("R", viz.COLORS[0]), ("T", viz.COLORS[1]), ("N", viz.COLORS[2]))):
    axs[1].plot(evc.t / DAY, np.abs(pa["axes_rtn"][:, k, 0]), color=c, lw=1.6, label=f"{nm} component of the major axis")
axs[1].set_ylim(0, 1.02); axs[1].set_title("Direction of the major axis in RTN"); axs[1].set_xlabel("time [days]"); axs[1].legend(fontsize=8)
plt.tight_layout()
j = np.searchsorted(evc.t, low.t_end)
print("day 14: principal sigmas [m]", np.round(pa["sigma"][j] * 1e3, 2), "; major axis in RTN", np.round(pa["axes_rtn"][j, :, 0], 2))
for d in (1.0, 3.0, 5.0, 10.0):
    jj = np.searchsorted(evc.t, d * DAY)
    print(f"day {d:4.1f}: major axis in RTN {np.round(np.abs(pa['axes_rtn'][jj, :, 0]), 2)}, sigmas [m] {np.round(pa['sigma'][jj] * 1e3, 2)}")
```

```text
day 14: principal sigmas [m] [315.    52.84   5.27] ; major axis in RTN [0.05 0.05 1.  ]
day  1.0: major axis in RTN [0.55 0.84 0.  ], sigmas [m] [362172.39  48205.98  27987.05]
day  3.0: major axis in RTN [0.21 0.98 0.01], sigmas [m] [51623.91 24763.16  3860.25]
day  5.0: major axis in RTN [0.03 0.06 1.  ], sigmas [m] [2356.03  157.49    8.59]
day 10.0: major axis in RTN [0.03 0.25 0.97], sigmas [m] [545.19 108.1    5.5 ]
```

![figure 9](../img/eo_09.png)

The ellipsoid is **needle-shaped**: one long axis, almost exactly along the cross-track direction for most of the arc, at 302 m at day 14
with the two others at 37 m and 5 m. The long axis turns towards along-track for short spells around the perigee passages
(days 4.5 and 6.8 in the right panel), so a single RTN number is a good summary here only because the axes line up so well.

```python
v, C, sg = cov.elements("classical")
names = mt.NAMES["classical"]
fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.0), sharex=True)
scale = [(1e3, "a [m]"), (1.0, "e"), (180 / np.pi * 3600, "i [arcsec]"), (180 / np.pi * 3600, "Ω [arcsec]"),
         (180 / np.pi * 3600, "ω [arcsec]"), (180 / np.pi * 3600, "M [arcsec]")]
for k, ax in enumerate(axs.ravel()):
    viz.plot_evolution(ax, evc, sg[:, k] * scale[k][0], viz.COLORS[k % 5], lw=1.8, markers=False)
    ax.set_yscale("log"); ax.set_title("1σ of " + scale[k][1], fontsize=9)
for ax in axs[1]:
    ax.set_xlabel("time [days]")
plt.tight_layout()
print(scn.covariance(days(14)).table().split("principal")[1].split("\n", 4)[4])
```

```text
         a =      73348.575  km   1-sigma   0.00128034
         e =     0.47826087       1-sigma  2.07809e-07
         i =             15 deg   1-sigma  0.000303384
     Omega =              0 deg   1-sigma  0.000813999
     omega =  2.3714216e-11 deg   1-sigma  0.000843678
         M =      42.651416 deg   1-sigma  2.52561e-05
```

![figure 10](../img/eo_10.png)

The elements are constant between passes, so their uncertainties are steps, apart from the mean anomaly, which grows between passes because an error in the
mean motion accumulates. Element uncertainties at day 14: the semi-major axis is known to 1.2 m (1σ), the inclination to 1.0″ and the node and the argument of perigee to about 2.6″
(a 1″ error at 11.5 Earth radii is 0.35 km). Note that these are the elements of the *nominal* orbit
at each time: the nominal Ω and ω are both zero here, and the classical set is singular for circular or equatorial orbits
(the equinoctial set, `kind="equinoctial"`, is not). Because the elements are a linear map of the 6×6 state covariance, the
same call works in both directions.

### Kepler elements as an input
The a-priori knowledge of a state is often given as an element covariance (for example from a launcher injection). Here it
is set with `prior_elements_sigma` (a in km, e, angles in degrees) and replaces the per-axis position and velocity sigmas;
internally it becomes a *correlated* 6×6 state prior. A full covariance can also be given with `prior_covariance`.

```python
cases = {
    "10 km, 1 m/s per axis (as before)": scn,
    "elements: a 5 km, e 1e-4, angles 0.01°": replace(scn, trajectories={"probe": orbit(prior=Prior(elements_sigma=(5.0, 1e-4, 0.01, 0.01, 0.01, 0.01)))}),
    "elements, inclination 0.5° (poor), rest as above": replace(scn, trajectories={"probe": orbit(prior=Prior(elements_sigma=(5.0, 1e-4, 0.5, 0.01, 0.01, 0.01)))}),
}
print(f"{'prior':52} {'cross-track σ [km] at:  t = 0':>30} {'day 1.3':>9} {'day 3.3':>9} {'day 14 [m]':>12}")
for name, s_ in cases.items():
    e_ = s_.evolution(grid=hours(1))
    n0 = s_.covariance(seconds(0)).sigmas()[2]
    j1, j2, j3 = (np.searchsorted(e_.t, d * DAY) for d in (1.3, 3.3, 14.0))
    print(f"{name:52} {n0:30.1f} {e_.sigma_cross[j1]:9.1f} {e_.sigma_cross[j2]:9.1f} {e_.sigma_cross[j3] * 1e3:12.1f}")
c0 = cases["elements: a 5 km, e 1e-4, angles 0.01°"].covariance(seconds(0))
print("\nprior in elements, seen in RTN at t = 0 (the correlations are the point of an element prior):")
print(np.round(c0.correlation(), 2))
```

```text
prior                                                 cross-track σ [km] at:  t = 0   day 1.3   day 3.3   day 14 [m]
```

```text
10 km, 1 m/s per axis (as before)                                              10.0      27.4      26.1        314.2
```

```text
elements: a 5 km, e 1e-4, angles 0.01°                                          1.7       5.9       3.8        314.2
```

```text
elements, inclination 0.5° (poor), rest as above                                1.7      47.2       8.1        314.3
```

```text

prior in elements, seen in RTN at t = 0 (the correlations are the point of an element prior):
[[ 1.    0.    0.    0.   -1.   -0.  ]
 [ 0.    1.   -0.27 -0.99  0.    0.  ]
 [ 0.   -0.27  1.    0.37  0.    0.  ]
 [ 0.   -0.99  0.37  1.    0.    0.  ]
 [-1.    0.    0.    0.    1.    0.  ]
 [-0.    0.    0.    0.    0.    1.  ]]
```

The prior only matters early: by day 14 the nine passes have washed it out, and all three cases give the same
about 301 m cross-track. The early arc shows the difference. An element prior is an *orbit-shaped* uncertainty: 5 km in a
and 0.01° in the angles gives a cross-track uncertainty of 1.7 km at t = 0 and 6 km at day 1.3, against 10 km and 28 km
with the default per-axis prior, and an inclination known only to 0.5° puts 27 km of cross-track uncertainty at day 1.3. That is
something a per-axis position and velocity prior cannot express, and it is why the first passes behave
differently in the three cases.

## 7 · Presets, and how to override them

The noise values of the scenario above come from two **presets**, `Pass.preset("ground_earth_orbit", ...)` and
`AccelNoise.preset("earth_orbit")`. A preset is a named bundle of values; the keyword arguments you
add are the rest of the settings (schedule, passes), and **any keyword overrides the preset**. The presets are
placeholders of the right order of magnitude: replace them by the values of your station and spacecraft. They are
listed by `sc.preset_names()` and defined in `sc.TRACKING_PRESETS` and `sc.ACCEL_NOISE_PRESETS`.

```python
for kind, table in sc.preset_names().items():
    for name, text in table.items():
        print(f"{kind:12} {name:20} {text}")
```

```text
tracking     ground_earth_orbit   ground station tracking an Earth orbiter: range 5 m and Doppler 1 mm/s per 60 s, range bias 5 m per pass, Doppler bias essentially zero (0.1 um/s)
tracking     deep_space           deep-space tracking: range 1 m and Doppler 0.1 mm/s per 60 s, no range bias, Doppler bias 0.1 mm/s per pass
accel_noise  earth_orbit          floor of dynamic noise for an Earth orbiter: 0.1 nm/s^2 per axis, a new independent value every 48 h
accel_noise  deep_space           unmodelled acceleration in deep space (SRP, thruster leakage): 1 nm/s^2 per axis, a new value every 48 h
```

Because every setting is a frozen dataclass, a variant is one `vary` or `replace` away. The table below overrides the
values of the preset one at a time (and once replaces the tracking preset by another) and shows the knowledge at day 14.
It is a cheap way to see **which assumption the answer depends on**.

```python
cases = {
    "the presets as they are":                         scn,
    "better station: range 1 m, Doppler 0.1 mm/s":    tracked(scn, range_sigma_km=1e-3, doppler_sigma_kms=1e-7),
    "poorer station: range 20 m, Doppler 5 mm/s":     tracked(scn, range_sigma_km=2e-2, doppler_sigma_kms=5e-6),
    "no range bias":                                   tracked(scn, range_bias_sigma_km=None),
    "Doppler bias 1 mm/s per pass":                    tracked(scn, doppler_bias_sigma_kms=1e-6),
    "no dynamic noise":                                replace(scn, trajectories={"probe": orbit(noise=())}),
    "dynamic noise 10 times larger (1 nm/s²)":        replace(scn, trajectories={"probe": orbit(noise=replace(earth_floor, sigma_kms2=1e-12))}),
    "dynamic noise renewed every 12 h":               replace(scn, trajectories={"probe": orbit(noise=replace(earth_floor, interval=hours(12)))}),
    "deep-space tracking preset instead":              replace(scn, sources=(Pass.preset("deep_space", name="tracking", observable="doppler+range", station="station_a", passes_per_orbit=2, length=minutes(5), slide=hours(6), elevation_mask_deg=10.0),)),
}
print(f"{'case (day 14, 1σ)':50} {'a [m]':>8} {'radial':>8} {'along':>8} {'cross [m]':>10}")
for name, s_ in cases.items():
    e_ = s_.evolution(grid=hours(6), covariance=True)
    j = min(np.searchsorted(e_.t, 14 * DAY), len(e_.t) - 1)
    sa = e_.covariance().elements("classical")[2][j, 0] * 1e3
    r = e_.sigma_rtn[j] * 1e3
    print(f"{name:50} {sa:8.2f} {r[0]:8.1f} {r[1]:8.1f} {r[2]:10.1f}")
```

```text
case (day 14, 1σ)                                     a [m]   radial    along  cross [m]
```

```text
the presets as they are                                1.28     17.4     54.8      314.2
```

```text
better station: range 1 m, Doppler 0.1 mm/s            0.95      5.8     28.9       61.8
```

```text
poorer station: range 20 m, Doppler 5 mm/s             1.56     63.9    120.4     1193.5
```

```text
no range bias                                          1.12     14.2     29.9      270.8
```

```text
Doppler bias 1 mm/s per pass                           1.33     32.4     65.6      608.2
```

```text
no dynamic noise                                       0.37     16.7     49.3      294.9
```

```text
dynamic noise 10 times larger (1 nm/s²)                6.98     25.5     98.1      485.3
```

```text
dynamic noise renewed every 12 h                       0.84     16.8     50.9      299.3
```

```text
deep-space tracking preset instead                     0.86      4.5     12.0       89.5
```

* **The semi-major axis follows the dynamic noise, not the tracking quality.** Better or poorer tracking changes it by
  only +-25 % (1.05 m and 1.50 m against 1.19 m), whereas without dynamic noise it falls to 0.26 m and with ten times more
  it rises to 7.4 m. Once the orbit is well tracked, what limits the semi-major axis is the acceleration that nobody
  models, and with it the choice of the floor is the most important number of the scenario.
* **The position is the opposite:** the cross-track error, which is geometry and bias limited, follows the tracking
  quality (53 m for the better station, 1070 m for the poorer one) and hardly the dynamic noise (294 to 412 m).
* **Biases:** removing the 5 m range bias gives 241 m cross-track, a 1 mm/s Doppler bias in every pass 556 m.
* **The renewal interval of the dynamic noise** matters little here (0.82 m with 12 h, 1.19 m with 48 h) at equal
  acceleration; the total amount of acceleration noise per day changes with it, so compare like with like.
* The last row replaces the tracking preset by `"deep_space"`. It shows what the old defaults would have said for an
  Earth orbiter: 4 m radial, 11 m along-track and 79 m cross-track, too optimistic for ground tracking.

## 8 · J2 as an option

`Kepler(central="earth", j2=True)` adds the Earth's J2 to the two-body motion as its **first-order secular drift**: the node and
the argument of perigee turn, and the mean anomaly runs at a slightly different rate. It is closed form (a rotation of the
Kepler orbit), so the speed is that of the Kepler propagation, and the state transition matrix contains the dependence of the
drift on the orbit size, eccentricity and inclination. `describe` prints the rates.

How much does it change the **knowledge**, and is the secular model good enough? The answer comes from comparing it with the
complete J2 acceleration integrated numerically with its variational equations (`ref.GeoModel(j2_mode="full")`, DOP853 at
rtol 1e-13), with the same passes. The tracking is that of the scenario above; the dynamic-noise floor is left out, because the reference solver has none.
Two orbits: the one of this notebook for 14 days, and a GEO-like one (6.6 x 6.7 Earth radii, 5° inclination) for 60 days.

```python
no_floor = replace(scn, trajectories={"probe": orbit(noise=())})
cases = {
    "6 x 17 Earth radii, i = 15°, 14 days": no_floor,
    "6.6 x 6.7 Earth radii (GEO-like), i = 5°, 60 days": replace(no_floor, duration=days(60), trajectories={"probe": orbit(keprad=(6.6 * R_EARTH, 6.7 * R_EARTH, 5.0, 0.0, 0.0, 0.0), noise=())}),
}
for name, base in cases.items():
    s_2b = base.lowered()
    s_j2 = replace(base, trajectories={"probe": orbit(keprad=base.trajectories["probe"].elements[0].dynamics.keprad, noise=(), j2=True)}).lowered()
    print(f"== {name}")
    print("   " + [l for l in sc.describe(s_j2).splitlines() if l.startswith("Dynamics")][0])
    m = sc.build_model(s_j2)
    full = ref.GeoModel(**{**m.__dict__, "j2_mode": "full", "_dense": None})        # the complete J2 acceleration, numerical
    passes = sc.build_passes(s_j2)
    print(f"   {'day':>5}  {'full J2 R/T/N [m]':>26}   secular J2 / full   two-body / full")
    for d in (base.duration.days / 4, base.duration.days / 2, base.duration.days):
        t = d * DAY
        f = np.array(ref.rtn_from_covariance(full, ref.covariance(full, sc.clip_passes(passes, t)), t))
        a = np.array(sc.knowledge_rtn(s_j2, t)) / f
        b = np.array(sc.knowledge_rtn(s_2b, t)) / f
        print(f"   {d:5.1f}  {f[0] * 1e3:8.1f} {f[1] * 1e3:8.1f} {f[2] * 1e3:8.1f}   " + " ".join(f"{x:5.3f}" for x in a) + "   " + " ".join(f"{x:5.3f}" for x in b))
```

```text
== 6 x 17 Earth radii, i = 15°, 14 days
```

```text
   Dynamics     + secular J2 (J2 = 0.0010826): node -0.0031 deg/d, perigee +0.0060 deg/d, anomalistic period 54.915 h
     day           full J2 R/T/N [m]   secular J2 / full   two-body / full
```

```text
     3.5    1088.5   7882.6  25341.3   1.000 1.000 1.000   1.000 1.000 1.000
     7.0     154.7    100.3   3305.0   1.002 0.999 0.999   1.000 0.998 0.996
```

```text
    14.0      16.7     49.2    296.1   0.999 1.002 0.997   0.999 1.003 0.996
== 6.6 x 6.7 Earth radii (GEO-like), i = 5°, 60 days
```

```text
   Dynamics     + secular J2 (J2 = 0.0010826): node -0.0131 deg/d, perigee +0.0260 deg/d, anomalistic period 24.147 h
```

```text
     day           full J2 R/T/N [m]   secular J2 / full   two-body / full
```

```text
    15.0   32635.5 4907925.5  11212.3   1.003 1.000 1.000   1.008 1.000 1.003
```

```text
    30.0   91057.2 9773874.0  13148.6   1.004 1.000 1.000   1.008 1.000 1.004
```

```text
    60.0  161667.0 19330825.6  12372.1   1.003 1.000 1.000   0.007 0.000 0.985
```

* **J2 changes the formal knowledge little here.** On the 6 x 17 orbit the two-body model is within about 1 % of the full J2
  result, and on the GEO-like orbit it is off by up to 14 % (at day 30). The reason is that the knowledge depends on the *sensitivities* and not on the
  path: J2 turns the orbit slowly, which the passes see as a drift to be estimated.
* **The secular model follows the full result to about 0.1 %** on both orbits, also where two-body does not, so it is the right
  option for high orbits at no cost in speed.
* **It is not a LEO model:** the short-period J2 terms, missing from the secular theory, are as large as the secular drift in
  a low orbit (a test with a 1.12 Earth-radii orbit gives errors of 10 % to a factor 2), and the same holds for the two-body model.
* The nominal trajectory of the model is the mean-element one: started from an osculating state it differs from the full J2
  path by hundreds of km after two weeks. That is irrelevant for the covariance, but not for comparison with an ephemeris.

## 9 · Notes

* **Dynamics:** two-body motion, optionally with the secular J2 (section 8). The short-period J2 terms, the Moon and the Sun
  (which matter for a 6 to 17 Earth-radii orbit), solar radiation pressure, drag and the Earth's orientation beyond a spherical,
  uniformly rotating Earth with its pole along the z axis are not modelled; the random acceleration stands in for them as a floor
  of dynamic noise. Treat the numbers as a way to compare schedules, not as a prediction: the noise levels (5 m, 1 mm/s, the range
  bias, 0.1 nm/s²) are placeholders.
* **Frames:** radial R = r/|r|, cross-track N along the orbit normal r × v, along-track T = N × R (the direction
  of motion, perpendicular to R, not exactly along the velocity on an eccentric orbit), all of the nominal orbit at the
  evaluation time; position only, no velocity components yet. The Earth-to-spacecraft line of sight and the
  plane of sky of the deep-space notebooks are also available (`ev.sigma_los`, `ev.sigma_sky`).
* **Reference check:** the engine agrees with the explicit reference solver (an independent integration of the
  orbit with its state transition matrix) to better than 1e-3 in σ and with a 50-digit solution to 2e-5, in
  `tests/test_orbiter.py`.
* **Scheduling:** the "best visibility" slide is a simple rule, not an operations planner.
