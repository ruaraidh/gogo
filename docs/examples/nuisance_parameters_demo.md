<!-- generated from nuisance_parameters_demo.ipynb by nb2md.py -->
# gogo · example: nuisance parameters — per-pass and shared biases, and why short passes are worth little

A measurement bias that stays constant during a pass can be absorbed by the estimate: only the *variation* of the
signal inside the pass carries information. This notebook shows two consequences.

1. A bias that is **shared** by many passes (a station delay, a calibration error) cannot be averaged down by tracking more,
   so it sets a floor under the line-of-sight knowledge; a bias that **drifts** (independent every few days) is in between.
2. With a free per-pass bias, the information a pass gives about the plane of sky grows as the **third power of its length**
   for short passes (against the first power without the bias), so doubling a short pass is worth eight times as much.

Contents
1. Shared, drifting and per-pass biases
2. How well is the shared bias itself known?
3. The pass-length law
4. Notes

## 1 · Shared, drifting and per-pass biases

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

from gogo import Scenario, Station, Trajectory, Arc, Kepler, Prior, Pass, viz
from gogo.core import information as I, observables as O
from gogo.core.compile import compile_model
from gogo.units import days, hours, seconds
DAY, HOUR = 86400.0, 3600.0
viz.apply_style()

probe = Trajectory(Arc("cruise", Kepler(central="sun", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial")),
                   prior=Prior(position_km=1e3, velocity_kms=1e-3))
tracking = Pass(name="tracking", observable="doppler+range", station="station_a", length=hours(4), doppler_sigma_kms=1e-7, range_sigma_km=1e-3, sample=seconds(60),
                doppler_bias_sigma_kms=None)
scn = Scenario(trajectories={"probe": probe}, stations=(Station("station_a", lat_deg=40.0, lon_deg=0.0),), sources=(tracking,),
               start="2030-01-01T00:00:00", duration=days(30))

def with_tracking(s, **fields):
    return replace(s, sources=(replace(s.source("tracking"), **fields),))

cases = {
    "no range bias":                          scn,
    "10 m per-pass bias (independent)":       with_tracking(scn, range_bias_sigma_km=1e-2),
    "10 m shared by all passes":             with_tracking(scn, shared_range_bias_sigma_km=1e-2),
    "10 m shared, new value every 7 days":   with_tracking(scn, shared_range_bias_sigma_km=1e-2, shared_bias_every=days(7)),
}
evs = {k: s.evolution(grid=hours(6)) for k, s in cases.items()}
print(f"{'':38s} {'los [m]':>9s} {'sky [m]':>9s}   R / T / N [m]")
for k, ev in evs.items():
    print(f"{k:38s} {ev.sigma_los[-1] * 1e3:9.1f} {ev.sigma_sky[-1] * 1e3:9.1f}   " + " / ".join(f"{x * 1e3:6.1f}" for x in ev.sigma_rtn[-1]))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
for k, (name, ev) in enumerate(evs.items()):
    viz.plot_evolution(ax[0], ev, "los", viz.COLORS[k], markers=False)
    viz.plot_evolution(ax[1], ev, "sky", viz.COLORS[k], markers=False)
    ax[1].plot([], [], color=viz.COLORS[k], label=name)
for a, t in zip(ax, ("line of sight", "plane of sky")):
    a.set_yscale("log"); a.set_xlabel("days"); a.set_title(t); a.grid(alpha=0.3); a.set_xlim(2, 30)
ax[0].set_ylabel("1-sigma position knowledge, km"); ax[1].legend(fontsize=8)
ax[0].set_ylim(3e-5, 3e-2); ax[1].set_ylim(1.0, 30);
```

```text
                                         los [m]   sky [m]   R / T / N [m]
no range bias                                0.1    1028.1    463.1 /  567.2 /  721.6
10 m per-pass bias (independent)             3.8    1885.4    740.2 /  903.2 / 1480.2
10 m shared by all passes                   10.0    1028.1    463.2 /  567.2 /  721.6
10 m shared, new value every 7 days          4.5    1208.9    486.5 /  647.1 /  897.8
```

![figure 1](../img/nu_01.png)

Reading: the line of sight is where the three bias models differ. A bias shared by all passes is never averaged down: the
line-of-sight knowledge stops at the bias itself (10 m) however much is tracked. A bias that is independent from week to week
is averaged over the weeks and reaches 4.5 m at day 30, and independent per-pass biases over all 30 passes (3.5 m). All of
them are far above the 0.07 m reached without a range bias.

The plane of sky reacts differently: one shared bias costs it nothing (1.32 km, the same as without), a weekly one 5 %, but
an independent bias in every pass **doubles** the error (2.58 km). A free range bias in each pass throws away the mean range
of that pass, and with it the part of the plane-of-sky information that the range measurements carry.

## 2 · How well is the shared bias itself known?

The tracking data are range and Doppler, and a constant range offset looks almost like a displacement of the spacecraft along the
line of sight. Doppler cannot tell them apart (a constant has no rate), and range can only do so through the geometry that changes
during the arc: the Earth rotates, the Earth and the spacecraft move, and the line of sight turns by about 18 degrees in 30 days.
That gives a little separation, **not none**. Below, the same 30 days with the shared bias given different prior sigmas.

```python
import jax

def stats(s, times):
    "posterior sigma of the shared range bias, line-of-sight position sigma and their correlation, after the data up to each time"
    m, src = compile_model(s.lowered())
    b = m.bias_base
    out = []
    for T in times:
        P = np.asarray(I.physical_covariance(m, src, float(T)))
        x, J = (np.asarray(a) for a in m.trajectory.x_and_psi(float(T)))
        d = x[:3] - np.asarray(m.geometry.earth_centre(float(T))[0])
        v = (d / np.linalg.norm(d)) @ J[:3]
        sb, sl = np.sqrt(P[b, b]), np.sqrt(v @ P @ v)
        out.append((sb, sl, (P[b] @ v) / (sb * sl)))
    return np.array(out)

T30 = 30 * DAY
print(f"{'prior of the bias':>18s} {'posterior bias':>15s} {'learned':>8s} {'LOS position':>13s} {'corr(bias, LOS)':>16s}")
for sb in (1e-3, 1e-2, 1e-1, 1.0, 100.0):                     # km
    sb_post, sl, rho = stats(with_tracking(scn, shared_range_bias_sigma_km=sb), [T30])[0]
    print(f"{sb * 1e3:15.0f} m {sb_post * 1e3:12.1f} m {100 * (1 - sb_post / sb):7.2f}% {sl * 1e3:11.1f} m {rho:16.4f}")
```

```text
 prior of the bias  posterior bias  learned  LOS position  corr(bias, LOS)
```

```text
              1 m          1.0 m    0.00%         1.0 m          -0.9983
```

```text
             10 m         10.0 m    0.00%        10.0 m          -1.0000
```

```text
            100 m         99.7 m    0.26%        99.7 m          -1.0000
```

```text
           1000 m        809.0 m   19.10%       809.0 m          -1.0000
```

```text
         100000 m       1376.1 m   98.62%      1376.1 m          -1.0000
```

Reading: a prior of 10 m or better is not improved by the data (the bias stays at its prior and, being known, it does not hurt the line
of sight). A looser prior is learned, but only down to about **450 m**: that is how well the geometry of 30 days separates a constant
range offset from the line-of-sight position, and it is the floor of what the data alone can say about the bias. At that point
the line-of-sight position error is almost entirely the bias, with the opposite sign (correlation $-1.00$ in the table): the sum of the two is
measured, the two separately are not.
Tracking longer or turning the line of sight more lowers the floor.

The evolution of the same two numbers, for a 10 m prior and a 1 km prior:

```python
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
for k, sb in enumerate((1e-2, 1.0)):
    s = with_tracking(scn, shared_range_bias_sigma_km=sb)
    ev = s.evolution(grid=hours(6))
    st = stats(s, ev.t)
    lab = f"prior {sb * 1e3:.0f} m"
    viz.plot_evolution(ax[0], ev, st[:, 0] * 1e3, viz.COLORS[k], markers=False)
    viz.plot_evolution(ax[1], ev, st[:, 1] * 1e3, viz.COLORS[k], markers=False)
    viz.plot_evolution(ax[2], ev, st[:, 2], viz.COLORS[k], markers=False)
    ax[0].axhline(sb * 1e3, color=viz.COLORS[k], lw=0.8, ls=":")
    ax[2].plot([], [], color=viz.COLORS[k], label=lab)
for a, t in zip(ax, ("posterior sigma of the shared range bias [m]", "line-of-sight position sigma [m]", "correlation of the bias with the line-of-sight position")):
    a.set_title(t, fontsize=10); a.set_xlabel("days"); a.grid(alpha=0.3)
ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[2].legend();
```

![figure 2](../img/nu_02.png)

Reading: with the 1 km prior the bias falls to the geometric floor over the first weeks as the line of sight turns and then flattens;
its correlation with the line-of-sight position is close to $-1$ from the first passes on (a range that is too long can be explained by a bias or by a position that is too far). With the 10 m prior nothing is learned
(dotted lines are the priors), and the line-of-sight error is the bias itself.

## 3 · The pass-length law

**What is "the pass information"?** Every pass adds a matrix $\Lambda_\text{pass}$ to the information about the parameters: the
posterior covariance after all passes is $P_q=(I+\sum_\text{passes}\Lambda_\text{pass})^{-1}$ in the parameters $q$ normalised by their prior
(so the prior information is the identity, and $\Lambda$ is measured in units of it). For a pass with measurement weight $w_i$ at the nodes $t_i$
and sensitivities $g_i=\partial h/\partial q$,

$$
\Lambda_\text{pass}=\sum_i W_i\,(g_i-\bar g)^\top(g_i-\bar g)\;+\;\frac{W}{1+W\sigma_b^2}\,\bar g^\top\bar g ,
\qquad W=\sum_i W_i,\quad \bar g=\frac{1}{W}\sum_i W_i g_i ,
$$

the first term being what the signal *varies* by during the pass and the second the part carried by its mean, which a bias of prior sigma $\sigma_b$ can absorb
($\sigma_b=0$: no bias, $\sigma_b\to\infty$: a free bias, the second term vanishes). The **trace** of $\Lambda_\text{pass}$ is the sum of its eigenvalues, the total
information of the pass summed over all directions of parameter space; the largest eigenvalue is the information along the best-determined direction.
The **exponent** is the slope of the information against the pass length on a log-log plot: $\Lambda\propto\Delta t^{\,n}$.
Below, Doppler with $\sigma=0.1$ mm/s per 60 s, one pass centred in a 5-day arc, absolute units (multiples of the prior information).

```python
scn = replace(scn, duration=days(5))
m, _ = compile_model(scn.lowered())
arcs = m.trajectory.arcs()
dop = O.index("doppler")
c = 2.5 * DAY
durations = np.geomspace(120.0, 6 * HOUR, 14)
w = 1.0 / (1e-7 ** 2 * 60.0)                          # 1 / (sigma^2 dt_ref), sigma = 0.1 mm/s, dt_ref = 60 s

def info(dt, sb2):
    A = np.asarray(I._pass_rows(m, arcs, 0, 0, 0, 0, -1, dop, c - dt / 2, c + dt / 2, c + dt / 2, w, sb2, jnp.ones(2), 12))
    return A.T @ A

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
res = {}
for k, (name, sb2) in enumerate((("free per-pass bias", 1e12), ("no bias", 0.0))):
    tr = np.array([np.trace(info(d, sb2)) for d in durations])
    res[name] = tr
    ax[0].loglog(durations / 60, tr, "o-", color=viz.COLORS[k], label=name)
    n_loc = np.gradient(np.log(tr), np.log(durations))
    ax[1].semilogx(durations / 60, n_loc, "o-", color=viz.COLORS[k], label=name)
    slope = np.polyfit(np.log(durations[:4]), np.log(tr[:4]), 1)[0]
    print(f"{name:20s}: information ~ duration^{slope:.2f} for the four shortest passes (2 - 4.5 min), trace at 6 h = {tr[-1]:.3g}")
for p_, col in ((1, "0.6"), (3, "0.6")):                 # guides through the first point of the free-bias curve
    ax[0].loglog(durations / 60, res["free per-pass bias"][0] * (durations / durations[0]) ** p_, color=col, lw=0.8, ls=":")
ax[0].text(durations[3] / 60, res["free per-pass bias"][0] * (durations[3] / durations[0]) ** 3 * 1.5, "$\\propto \\Delta t^{3}$", color="0.4")
ax[0].text(durations[5] / 60, res["free per-pass bias"][0] * (durations[5] / durations[0]) * 0.4, "$\\propto \\Delta t$", color="0.4")
ax[0].set_xlabel("pass length [min]"); ax[0].set_ylabel("trace of the pass information (units of the prior information)")
ax[1].set_xlabel("pass length [min]"); ax[1].set_ylabel("local exponent  d ln(information) / d ln(length)")
ax[1].axhline(3, color="0.6", lw=0.8, ls=":"); ax[1].axhline(1, color="0.6", lw=0.8, ls=":")
for a in ax:
    a.legend(); a.grid(alpha=0.3, which="both")
print("\ninformation ratio free bias / no bias:", ", ".join(f"{d / 60:.0f} min: {a / b:.1e}" for d, a, b in list(zip(durations, res["free per-pass bias"], res["no bias"]))[::3]))
```

```text
free per-pass bias  : information ~ duration^3.00 for the four shortest passes (2 - 4.5 min), trace at 6 h = 1.58e+05
```

```text
no bias             : information ~ duration^1.00 for the four shortest passes (2 - 4.5 min), trace at 6 h = 3.63e+10

information ratio free bias / no bias: 2 min: 1.4e-10, 7 min: 1.6e-09, 22 min: 1.7e-08, 73 min: 1.9e-07, 241 min: 2.0e-06
```

![figure 3](../img/nu_03.png)

Reading: with a free bias the information of a pass grows as the **cube** of its length (exponent 3, left panel; the local exponent on the
right stays at 3 up to the 6 h passes of this geometry), without a bias as the length (exponent 1). The two curves are not comparable in
height. In absolute units a 6 h Doppler pass carries $4\times10^{10}$ units of the prior information without a bias and only $10^5$
with a free one: the constant part of the Doppler signal, which the bias absorbs, is by far the most informative part. The cube law is
a statement about how steeply the information **changes with the length** when the bias is free: a 2 min pass is worth $10^{-10}$ of the
same pass without the bias, a 6 h pass $10^{-6}$ of it, so lengthening a pass pays back far more, relative to what it already gives,
when a bias has to be estimated. It does not mean that a free bias gives better knowledge.

## 4 · Notes
* Shared biases are extra parameters with the bias as prior sigma; the passes of one group see the same constant, per
  component of the observable. They are set per tracking entry (`shared_range_bias_sigma_km`,
  `shared_doppler_bias_sigma_kms`, `shared_bias_every_days`) and are independent of the per-pass bias.
* Passes stay additive blocks of information in the extended parameter space, so the dropout, gradient and optimisation
  tools of Phases 3 and 4 work unchanged with shared biases.
* Shared biases for inter-body links, events, and colored (correlated) measurement noise are not included; colored noise is
  planned with the media model of Phase 7.
