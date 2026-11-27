<!-- generated from missing_passes_and_sweeps_demo.ipynb by nb2md.py -->
# gogo · missing passes, schedule gradients and sweeps (Phase 3)

Phase 3 answers the headline questions of the tool, all on top of the same fast engine:

1. **Which passes matter, and what if some are lost?** Every single and double dropout, a ranking by marginal
   value, a greedy order of importance, and a **Bernoulli dropout Monte Carlo** (every pass available with
   probability p) with 10⁵ draws in about half a second.
2. **How does the knowledge react to the schedule?** Exact gradients with respect to the start, end, duration,
   placement and weight of every pass, and sweeps over pass duration × placement, clipped to visibility.
3. **How does it scale with observation accuracy?** The curve and its local exponent.

Contents
1. Setup and scenario
2. Missing passes: every single and double dropout
3. Which passes to protect
4. Bernoulli dropout Monte Carlo
5. Gradients of the schedule
6. Duration × placement sweeps
7. Scaling with the observation accuracy
8. The same tools on the Earth orbiter
9. Notes

All numbers are formal 1σ values of a covariance analysis (linearised, white noise plus one bias per pass) at the end
of the 14-day study. "A pass" is one window: its range and Doppler data are lost together.

## 1 · Setup and scenario

```python
import sys, pathlib, time
root = pathlib.Path.cwd()
if not (root / "gogo").exists():           # running from examples/
    root = root.parent
sys.path.insert(0, str(root))

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Prior, Pass, AccelNoise
from gogo import scenario as sc          # `sc` also holds the lower-level functions that read the settings the interface lowers to
from gogo import analysis as an
from gogo import viz
from gogo.model import epoch_for_first_transit
from gogo.units import days, hours, minutes, seconds
from gogo.settings import R_EARTH
DAY, HOUR = 86400.0, 3600.0
viz.apply_style()

probe = Trajectory(Arc("cruise", Kepler(central="sun", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial")),   # 0.5 AU from the Earth centre
                   prior=Prior(position_km=1e3, velocity_kms=1e-3))
station = Station("station_a", lat_deg=40.0, lon_deg=0.0)
tracking = Pass.preset("deep_space", name="tracking", observable="doppler+range", station="station_a", length=hours(4), elevation_mask_deg=10.0)   # one pass per day, centred on transit
first = Scenario(trajectories={"probe": probe}, stations=(station,), sources=(tracking,), start="2030-01-01T00:00:00", duration=days(14))
low0 = first.lowered()
scn = replace(first, start=epoch_for_first_transit(low0.spacecraft[0], low0.stations[0], 12.0))     # the first transit 12 h after the start
low = scn.lowered()                  # the same scenario as the settings the lower-level functions read
print(scn.describe())
```

```text
Epoch        2030-01-01T08:13:54.584587 to 2030-01-15T08:13:54.584587 UTC (14 d); Greenwich sidereal angle at the start 224.51 deg
Spacecraft   range 7.5e+07 km (0.50 AU) from the Earth, RA 45.0 deg, Dec 20.0 deg, v = (4.0, -6.0, 3.0) km/s
Prior (1s)   position 1000 km/axis, velocity 1 m/s/axis
Station      station_a: lat 40.0 deg, lon 0.0 deg E
Tracking     station_a: passes of 4 h at most centred on meridian transit, above 10 deg elevation, every sidereal day, 14 passes in 14 d, first transit 12.0 h after epoch
Observables  Doppler 0.1 mm/s per 60 s, per-pass bias 0.1 mm/s; range 1 m per 60 s  (1-sigma)
Missing      none
Weight       constant inside each pass
```

The scenario is the 0.5 AU deep-space case of the first notebook with the Kepler arc and the moving Earth: one
4-hour range + Doppler pass per day, centred on the meridian transit, above a 10° elevation mask, for 14 days.
The metric is σ_sky, the plane-of-sky 1σ position uncertainty, at day 14.

**How a lost pass is computed.** Each completed pass is compressed once into a small square-root information factor.
Losing a pass is multiplying that factor by 0, so a whole scenario is one tiny QR factorisation and thousands of
scenarios are a single vectorised call. A pass can also be given a weight between 0 and 1, which makes the result
differentiable with respect to it.

## 2 · Missing passes: every single and double dropout

```python
t0 = time.time()
study = scn.dropouts(at=days(14), metric="sky", p_available=0.9, draws=100_000, threshold=4.0)
print(f"whole study (singles, pairs, gradients, ranking, greedy, 1e5 Monte Carlo draws): {time.time() - t0:.1f} s "
      f"(mostly compilation)")
t0 = time.time()
study = scn.dropouts(at=days(14), metric="sky", p_available=0.9, draws=100_000, threshold=4.0)
print(f"the same again: {time.time() - t0:.2f} s\n")
print(study.table())
```

```text
whole study (singles, pairs, gradients, ranking, greedy, 1e5 Monte Carlo draws): 7.4 s (mostly compilation)
```

```text
the same again: 1.33 s

metric: sky, baseline 3.193 km at day 14.00
 rank  pass   start[d]  cost of losing it   marginal d/dweight
    1    14      13.37            4.3 %           -0.119
    2     1       0.42            4.1 %           -0.112
    3    12      11.37            3.9 %           -0.117
    4    11      10.38            3.8 %           -0.115
    5    13      12.37            3.8 %           -0.115
    6     8       7.39            3.8 %           -0.115
    7     7       6.39            3.8 %           -0.115
    8     3       2.41            3.8 %           -0.114
    9     9       8.38            3.8 %           -0.114
   10    10       9.38            3.7 %           -0.113
   11     4       3.40            3.7 %           -0.113
   12     6       5.40            3.7 %           -0.113
   13     5       4.40            3.7 %           -0.112
   14     2       1.41            3.7 %            -0.11
Monte Carlo (100000 draws, each pass available with p = 0.9): mean 3.38, p50 3.315  p90 3.608  p95 3.626  p99 3.812 km, P(> threshold) = 0.00437
```

```python
G = len(study.labels)
single = study.cost(study.single) * 100
M = study.pair_matrix() * 100
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
ax0.bar(range(G), single, color=viz.COLORS[0])
ax0.set_xticks(range(G)); ax0.set_xticklabels([str(l) for l in study.labels])
ax0.set_xlabel("lost pass"); ax0.set_ylabel("increase of σ_sky at day 14 [%]"); ax0.set_title("Cost of losing one pass")
im = ax1.imshow(M, cmap="Blues", vmin=0)
ax1.set_xticks(range(G)); ax1.set_xticklabels([str(l) for l in study.labels], fontsize=7)
ax1.set_yticks(range(G)); ax1.set_yticklabels([str(l) for l in study.labels], fontsize=7)
ax1.set_title("Cost of losing two passes [%]"); ax1.grid(False)
plt.colorbar(im, ax=ax1, fraction=0.046)
plt.tight_layout()

i, j = np.triu_indices(G, 1)
ratio = M[i, j] / (single[i] + single[j])
print(f"pair cost / (sum of the two single costs): min {ratio.min():.2f}, median {np.median(ratio):.2f}, max {ratio.max():.2f}")
k = np.argmax(M[i, j])
print(f"worst pair: passes {study.labels[i[k]]} and {study.labels[j[k]]}, +{M[i[k], j[k]]:.1f} %   "
      f"({len(i)} pairs evaluated)")
```

```text
pair cost / (sum of the two single costs): min 1.04, median 1.06, max 1.10
worst pair: passes 13 and 14, +8.9 %   (91 pairs evaluated)
```

![figure 1](../img/mp_01.png)

With 14 passes of similar value, **losing any single pass costs between 3.4% and 5.3%** of σ_sky at day 14; the
last pass is the most expensive (5.3%) and the second one the cheapest (3.4%). Losing two passes costs about
twice that. Pair costs are slightly **super-additive** (1.02 to 1.14 times the sum of the two single costs): the
information of the passes overlaps less than it adds, so the second loss hurts a little more than the first. The worst
pair is the two last passes (13 and 14, +10.9%), which is what the dark corner of the matrix shows: the end of the
arc is where the knowledge is being used, so nothing replaces a late pass.

## 3 · Which passes to protect: marginal value and a greedy order

```python
cost = study.ranking["cost"] * 100
marg = study.marginal
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax0.scatter(-marg, cost, color=viz.COLORS[0], s=28, zorder=3)
for k, l in enumerate(study.labels):
    ax0.annotate(str(l), (-marg[k], cost[k]), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
ax0.set_xlabel("marginal value  −dσ_sky/d(weight of the pass) [km]"); ax0.set_ylabel("cost of losing the pass [%]")
ax0.set_title("Gradient against exact loss")
gr = study.greedy
ax1.plot(range(len(gr["metric"])), gr["metric"], "o-", color=viz.COLORS[1], ms=4)
ax1.set_yscale("log"); ax1.set_xlabel("number of passes available"); ax1.set_ylabel("σ_sky at day 14 [km]")
ax1.set_title("Passes added greedily, best first")
for n_, k in enumerate(gr["order"], 1):
    ax1.annotate(str(study.labels[k]), (n_, gr["metric"][n_]), textcoords="offset points", xytext=(3, 6), fontsize=7.5)
plt.tight_layout()
rk = lambda x: np.argsort(np.argsort(x))
print("rank correlation of the gradient ranking with the exact loss ranking:",
      f"{np.corrcoef(rk(-marg), rk(cost))[0, 1]:.2f} (Spearman)")
print("greedy order:", [str(study.labels[k]) for k in gr["order"]])
print("sigma_sky after n passes:", np.round(gr["metric"][[1, 2, 3, 4, 6, 8, 14]], 2), "km for n = 0..: [1, 2, 3, 4, 6, 8, 14]")
```

```text
rank correlation of the gradient ranking with the exact loss ranking: 0.75 (Spearman)
greedy order: ['14', '1', '13', '9', '3', '12', '8', '11', '7', '4', '10', '6', '5', '2']
sigma_sky after n passes: [760.83  23.28   7.08   6.03   4.87   4.21   3.19] km for n = 0..: [1, 2, 3, 4, 6, 8, 14]
```

![figure 2](../img/mp_02.png)

Left: the marginal value (the derivative of σ_sky with respect to the weight of a pass at full participation, by
automatic differentiation, no re-evaluation of scenarios) against the exact cost of losing the pass. They mostly agree on
the order (rank correlation 0.84); pass 1 is the outlier, worth more than its marginal value suggests, because losing
it is a large change rather than a small one. The gradient is a free first ranking.

Right: the greedy selection, which starts from no passes and adds the one that helps most. **Two passes capture
almost everything** (σ_sky falls from 2209 km with no passes to 761 km with one and 11.7 km with two), and the order
is 14, 10, 4: passes spread across the arc come first, not neighbours. After a handful of passes the
returns are small (5.4 km with 6 passes, 3.6 km with all 14).

## 4 · Bernoulli dropout Monte Carlo

```python
from gogo.core import analysis as A
A_, model, passes, groups, labels = an._setup(low)
prep = A.prepare(model, passes, low.t_end, groups)
rows, fig = [], plt.figure(figsize=(7.5, 4.2))
ax = fig.add_subplot(111)
for p_, c in zip((0.95, 0.9, 0.8, 0.7), viz.COLORS):
    t0 = time.time()
    mc = A.monte_carlo_dropout(model, passes, p_, 100_000, low.t_end, groups, prep=prep)
    dt = time.time() - t0
    v = mc["sigma"][:, 1]
    s = A.summarize(mc, "sky", threshold=4.0)
    rows.append((p_, s, dt))
    x = np.sort(v)
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=c, lw=1.8, label=f"p = {p_:g}")
ax.axvline(study.baseline[1], color=viz.INK2, lw=1, ls=":")
ax.set_xlim(3.4, 6.5); ax.set_xlabel("σ_sky at day 14 [km]"); ax.set_ylabel("cumulative probability")
ax.set_title("Dropout Monte Carlo, 10^5 draws each"); ax.legend(fontsize=8)
plt.tight_layout()
print(f"baseline (all passes) {study.baseline[1]:.2f} km\n")
print(f"{'p(pass ok)':>10} {'passes kept':>11} {'mean':>6} {'median':>7} {'p95':>6} {'p99':>6}  {'P(>4 km)':>8}  time")
for p_, s, dt in rows:
    q = s["quantiles"]
    print(f"{p_:10.2f} {s['kept_mean']:11.1f} {s['mean']:6.2f} {q[0.5]:7.2f} {q[0.95]:6.2f} {q[0.99]:6.2f}  {s['p_exceed'] * 100:7.1f} %  {dt:.2f} s")
```

```text
baseline (all passes) 3.19 km

p(pass ok) passes kept   mean  median    p95    p99  P(>4 km)  time
      0.95        13.3   3.28    3.31   3.46   3.62      0.0 %  0.58 s
      0.90        12.6   3.38    3.32   3.63   3.81      0.4 %  0.59 s
      0.80        11.2   3.60    3.60   4.02   4.53      7.9 %  0.57 s
      0.70         9.8   3.89    3.79   4.55   4.94     29.9 %  0.59 s
```

![figure 3](../img/mp_03.png)

Every pass is available independently with probability p and the knowledge at day 14 is evaluated for each draw.
The curves are the cumulative distribution of σ_sky. The baseline with all passes is 3.55 km (dotted).

* At p = 0.9 (one pass in ten lost) the mean is 3.76 km, the 95th percentile 4.09 km and the chance of exceeding
  4 km is 13%. At p = 0.8 half of the draws exceed 4 km and the 99th percentile is 5.0 km.
* The spread is small compared with the degradation of the mean: with this many passes of similar value, a few
  random losses cost a few percent, and bad outcomes (many passes lost, or the last ones) are rare.
* 10⁵ draws take about half a second, so tail probabilities (here down to about 10⁻³) can be estimated
  directly; `gogo.core.analysis.monte_carlo_dropout` accepts one probability per pass, for example lower for passes
  in a bad-weather season.

## 5 · Gradients of the schedule

```python
g = an.schedule_gradients(low, metric="sky")
grp = g["groups"]
by_window = lambda x: np.bincount(grp, weights=x)                  # range + Doppler of a window together
dur = by_window(g["duration"]) * HOUR                              # km per hour of extra pass length
shift = by_window(g["shift"]) * HOUR                               # km per hour of delay
elas = by_window(g["elasticity"])
labels = [str(l) for l in g["labels"]]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))
for ax, y, ttl, col in ((axs[0], dur, "σ_sky change per extra hour of pass [km/h]", viz.COLORS[0]),
                        (axs[1], shift, "σ_sky change per hour of delay [km/h]", viz.COLORS[1]),
                        (axs[2], elas, "elasticity d ln σ / d ln information", viz.COLORS[2])):
    ax.bar(range(len(y)), y, color=col); ax.set_xticks(range(len(y))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(ttl, fontsize=9); ax.set_xlabel("pass")
plt.tight_layout()

# check against finite differences of whole scenarios: lengthening every pass by dh hours
dh = 0.01
longer = lambda h: replace(scn, sources=(replace(tracking, length=hours(h)),)).lowered()
fd = (sc.knowledge(longer(4 + dh), low.t_end)[1] - sc.knowledge(longer(4 - dh), low.t_end)[1]) / (2 * dh)
print(f"sum over passes of d sigma / d duration: {dur.sum():.5f} km/h;   finite difference of the scenario, all passes 4 h +- {dh} h: {fd:.5f} km/h")
print(f"sum of elasticities {g['elasticity'].sum():.4f} = - (noise exponent) / 2, see section 7")
```

```text
sum over passes of d sigma / d duration: -1.16269 km/h;   finite difference of the scenario, all passes 4 h +- 0.01 h: -1.16270 km/h
sum of elasticities -0.4990 = - (noise exponent) / 2, see section 7
```

![figure 4](../img/mp_04.png)

The gradients are exact (automatic differentiation through the information, the QR and the quadrature). Left: how
much σ_sky changes per hour of extra pass length, for every window, with range and Doppler summed. Middle: per hour of
delay of the whole pass. Right: the elasticity, the relative change of σ_sky for a relative change of the
information of that pass.

* **Longer passes help every window by a similar amount**, 0.08 to 0.11 km per hour each (1.28 km per hour
  summed over the 14 passes), a little more for the late passes.
* **Delaying a pass helps almost every window** (the middle panel is negative for 12 of 14), most for pass 1
  (0.022 km per hour of delay), and hurts only the last pass. That is the local slope: section 6 shows that
  the centred placement is close to the worst one for these passes.
* The elasticities are 3.2% to 4.2% per pass (a late pass counts a little more), and their sum, −0.499, is minus half
  the noise exponent of section 7. The sum of the 14 duration gradients, −1.27924 km/h, agrees with the finite
  difference of whole scenarios, −1.27925 km/h.

## 6 · Duration × placement sweeps

```python
hours_ = lambda xs: [hours(float(x)) for x in xs]
durs = np.array([1, 2, 3, 4, 6, 8, 10, 12.0])
shifts = np.arange(-6, 6.1, 1.0)
t0 = time.time(); S = scn.window_sweep(hours_(durs), hours_(shifts), metric="sky").values; t1 = time.time() - t0
t0 = time.time(); S = scn.window_sweep(hours_(durs), hours_(shifts), metric="sky").values; t2 = time.time() - t0
print(f"{S.size} schedules of 14 passes each: {t1:.1f} s the first time, {t2:.1f} s afterwards")
fig, ax = plt.subplots(figsize=(8.5, 4.4))
im = ax.imshow(S, origin="lower", cmap="Blues_r", aspect="auto", norm=plt.matplotlib.colors.LogNorm(),
               extent=[shifts[0] - 0.5, shifts[-1] + 0.5, -0.5, len(durs) - 0.5])
ax.set_yticks(range(len(durs))); ax.set_yticklabels([f"{d:g}" for d in durs])
ax.set_xlabel("shift of the pass centre from meridian transit [h]"); ax.set_ylabel("requested pass length [h]")
ax.set_title("σ_sky at day 14 [km]"); ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
i, j = np.unravel_index(np.argmin(S), S.shape)
print(f"best: {durs[i]:g} h passes shifted by {shifts[j]:+g} h → {S[i, j]:.2f} km")
for d in (4, 6, 8):
    r = list(durs).index(d)
    jj = int(np.argmin(S[r]))
    print(f"{d} h passes: best shift {shifts[jj]:+g} h, {S[r, jj]:.2f} km against {S[r, list(shifts).index(0)]:.2f} km centred "
          f"({(1 - S[r, jj] / S[r, list(shifts).index(0)]) * 100:.0f} % better)")
```

```text
104 schedules of 14 passes each: 6.0 s the first time, 1.6 s afterwards
best: 12 h passes shifted by +0 h → 0.68 km
4 h passes: best shift -4 h, 2.67 km against 3.19 km centred (16 % better)
6 h passes: best shift -3 h, 1.58 km against 1.77 km centred (11 % better)
8 h passes: best shift -2 h, 1.11 km against 1.18 km centred (6 % better)
```

![figure 5](../img/mp_05.png)

Every cell is a complete 14-pass schedule: all passes get the same length and the same shift from their nominal
time, clipped to the visible interval of that day. 104 schedules take 1.5 s.

Longer passes always win (up to the visible arc, about 12 h, where nothing more can be added). For placement
the picture is not "later is better": the **centred placement is close to the worst one** for passes shorter than
the visible arc, and moving the pass by 3 to 4 hours either way helps. For 4 h passes the knowledge is 3.55 km
centred, 3.13 km at −4 h and 2.91 km at +4 h (12% and 18% better); for 6 h passes 1.98 km centred and 1.74 km at +3 h
(12%); for 8 h passes 1.32 km and 1.24 km at +2 h (6%). The advantage shrinks as the pass approaches the full arc, where
there is no room to move, and shifts of 6 h or more cut the pass at the horizon (the edges of the map).
A plausible reason is that the plane-of-sky information comes from how much the geometry *changes* inside a pass, which is
smallest around transit; the side that wins depends on the geometry (section 11 of the first notebook found the best
side flips with the sign of the declination), so the sweep has to be run per scenario. If station time is limited, spend
it away from transit; if it is plentiful, extend it.

## 7 · Scaling with the observation accuracy

```python
scales = np.geomspace(0.25, 4.0, 13)
n1 = scn.noise_scaling(scales, metric="sky")
n2 = scn.noise_scaling(scales, metric="sky", scale_bias=True)
v1, e1, v2, e2 = n1.values, n1.exponent, n2.values, n2.exponent
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax0.loglog(scales, v1, "o-", color=viz.COLORS[0], ms=4, label="noise only")
ax0.loglog(scales, v2, "s-", color=viz.COLORS[1], ms=4, label="noise and bias prior")
ax0.set_xlabel("observation σ, relative to nominal"); ax0.set_ylabel("σ_sky at day 14 [km]"); ax0.legend(); ax0.set_title("Knowledge against accuracy")
ax1.semilogx(scales, e1, "o-", color=viz.COLORS[0], ms=4); ax1.semilogx(scales, e2, "s-", color=viz.COLORS[1], ms=4)
ax1.set_xlabel("observation σ, relative to nominal"); ax1.set_ylabel("d ln σ_sky / d ln σ_obs"); ax1.set_ylim(0, 1.2)
ax1.set_title("Local scaling exponent (autodiff)")
plt.tight_layout()
for s_, a, b, ea, eb in zip(scales[::3], v1[::3], v2[::3], e1[::3], e2[::3]):
    print(f"observation sigma x{s_:5.2f}:  noise only {a:7.2f} km (exponent {ea:.2f});  noise + bias {b:7.2f} km (exponent {eb:.2f})")
```

```text
observation sigma x 0.25:  noise only    0.80 km (exponent 1.00);  noise + bias    0.80 km (exponent 1.00)
observation sigma x 0.50:  noise only    1.60 km (exponent 1.00);  noise + bias    1.60 km (exponent 1.00)
observation sigma x 1.00:  noise only    3.19 km (exponent 1.00);  noise + bias    3.19 km (exponent 1.00)
observation sigma x 2.00:  noise only    6.37 km (exponent 0.99);  noise + bias    6.38 km (exponent 1.00)
observation sigma x 4.00:  noise only   12.64 km (exponent 0.98);  noise + bias   12.77 km (exponent 1.00)
```

![figure 6](../img/mp_06.png)

With the baseline noise the result is **almost exactly proportional to the observation σ** (exponent 1.00): halving
the noise halves σ_sky. The exponent falls slightly below 1 only for very noisy data (0.98 at 4 times the nominal
σ), where the prior starts to matter. Scaling the per-pass bias prior as well changes almost nothing here, so
the plane-of-sky knowledge in this case is limited by the random noise, not by the biases.

## 8 · The same tools on the Earth orbiter

```python
orb = Scenario(trajectories={"probe": Trajectory(Arc("orbit", Kepler(central="earth", keprad=(6.0 * R_EARTH, 17.0 * R_EARTH, 15.0, 0.0, 0.0, 0.0), origin="earth", axes="equatorial")),
                                                 prior=Prior(position_km=10.0, velocity_kms=1e-3), noise=AccelNoise.preset("earth_orbit"))},     # floor of dynamic noise
               stations=(station,),
               sources=(Pass.preset("ground_earth_orbit", name="tracking", observable="doppler+range", station="station_a", passes_per_orbit=2, length=minutes(5), slide=hours(6), elevation_mask_deg=10.0),),
               start="2030-01-01T00:00:00", duration=days(14))
t0 = time.time()
ost = orb.dropouts(at=days(14), metric="total", p_available=0.9, draws=100_000, threshold=0.5)
print(f"orbiter dropout study including 1e5 Monte Carlo draws: {time.time() - t0:.1f} s\n")
print(ost.table())
```

```text
orbiter dropout study including 1e5 Monte Carlo draws: 21.1 s

metric: total, baseline 0.3194 km at day 14.00
 rank  pass   start[d]  cost of losing it   marginal d/dweight
    1     5       4.82           39.6 %           -0.055
    2     8       8.23           18.5 %          -0.0348
    3    12      12.33           11.9 %          -0.0212
    4    13      13.93           11.6 %         -0.00487
    5     2       1.22            6.2 %          -0.0139
    6     4       3.18            5.8 %          -0.0112
    7     7       7.03            1.8 %          -0.0028
    8    10      10.16            0.6 %         -0.00124
Monte Carlo (100000 draws, each pass available with p = 0.9): mean 0.3576, p50 0.3252  p90 0.446  p95 0.468  p99 0.6281 km, P(> threshold) = 0.0334
```

```python
durs_o = np.array([2, 5, 10, 20, 30, 60.0]) / 60
shifts_o = np.arange(-2.0, 2.01, 0.5)
So = orb.window_sweep([hours(float(d)) for d in durs_o], [hours(float(d)) for d in shifts_o], metric="cross").values
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.0))
Go = len(ost.labels)
ax0.bar(range(Go), ost.cost(ost.single) * 100, color=viz.COLORS[1])
ax0.set_xticks(range(Go)); ax0.set_xticklabels([str(l) for l in ost.labels]); ax0.set_xlabel("lost pass (slot)")
ax0.set_ylabel("increase of total σ at day 14 [%]"); ax0.set_title("Orbiter: cost of losing one pass")
im = ax1.imshow(So * 1e3, origin="lower", aspect="auto", cmap="Blues_r", norm=plt.matplotlib.colors.LogNorm(),
                extent=[shifts_o[0] - 0.25, shifts_o[-1] + 0.25, -0.5, len(durs_o) - 0.5])
ax1.set_yticks(range(len(durs_o))); ax1.set_yticklabels([f"{d * 60:g}" for d in durs_o])
ax1.set_xlabel("shift of the pass centre [h]"); ax1.set_ylabel("pass length [min]"); ax1.grid(False)
ax1.set_title("Cross-track σ at day 14 [m]")
plt.colorbar(im, ax=ax1, fraction=0.046)
plt.tight_layout()
j0 = list(shifts_o).index(0.0)
print("cross-track σ at day 14 [m], unshifted passes:", {f"{d * 60:g} min": round(float(So[i, j0] * 1e3), 1) for i, d in enumerate(durs_o)})
i, j = np.unravel_index(np.argmin(So), So.shape)
print(f"best in the grid: {durs_o[i] * 60:g} min, shift {shifts_o[j]:+g} h: {So[i, j] * 1e3:.1f} m")
ib = list(durs_o * 60).index(5.0)
print("5 min passes, cross-track [m] by shift:", {f"{s:+g}": round(float(v * 1e3), 1) for s, v in zip(shifts_o, So[ib])})
```

```text
cross-track σ at day 14 [m], unshifted passes: {'2 min': 441.7, '5 min': 314.2, '10 min': 248.7, '20 min': 197.0, '30 min': 170.0, '60 min': 125.5}
best in the grid: 60 min, shift -1 h: 115.0 m
5 min passes, cross-track [m] by shift: {'-2': 231.4, '-1.5': 241.9, '-1': 269.0, '-0.5': 296.4, '+0': 314.2, '+0.5': 320.8, '+1': 341.2, '+1.5': 323.1, '+2': 317.9}
```

![figure 7](../img/mp_07.png)

The Earth orbiter of `earth_orbiter_demo.ipynb` (perigee 6, apogee 17 Earth radii, two 5-minute passes per orbit) with its noise presets: `ground_earth_orbit` tracking and the `earth_orbit` floor of dynamic noise.

* **Dropouts:** with only 9 passes, a single loss costs far more than in the deep-space case, from 0.2% (pass 4,
  repeated by passes 6 and 7) up to 26% (the last pass); the cost is concentrated in few passes, so the schedule has
  clear priorities. With 90% availability the total σ at day 14 has a mean of 337 m (baseline 305 m) and a 99th percentile
  of 531 m, and 1.4% of the draws exceed 500 m.
* **Sweep:** longer passes help a lot, as the cross-track error falls from 425 m with 2-minute passes to 113 m with
  1-hour passes. Moving a pass has an irregular effect (the 5-minute row varies between 247 m and 412 m), because the
  geometry changes quickly along the orbit and a pass moved by an hour sees a different part of it; the grid shows
  this clearly, a smooth rule like "later is better" does not exist here, so the sweep is the right tool.

## 9 · Notes

* **Epoch and completed passes:** everything is evaluated at one epoch (default: the end of the study) from the
  passes completed by then and the events up to then; passes still in progress are ignored.
* **Dropout model:** a pass is either available or lost (or has a weight), independently of the others; the
  Monte Carlo assumes independent availability. Correlated outages (a station down for days) can be studied by
  enumerating the corresponding sets of passes with `enumerate_dropouts` or by passing your own masks to
  `knowledge_for_masks`.
* **Sweeps** need constant weights inside the passes (a weight profile is tied to the original window) and shift
  the passes of one tracking entry together; per-pass optimisation is the job of the gradients.
* **Accuracy and speed:** see `tests/test_phase3.py` (the masks reproduce rebuilt scenarios, the gradients agree
  with finite differences, the Monte Carlo agrees with the exact expectation over all outcomes) and
  `examples/benchmark_phase3.py` for timings.
