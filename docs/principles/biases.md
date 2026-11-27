# Biases and nuisance parameters

Real tracking data contain errors that are *not* white: a range calibration offset, a Doppler bias from
the transponder. If they are ignored the knowledge is too optimistic. gogo models them as constant offsets
in the measurements with a Gaussian prior, and **eliminates** them analytically.

## One bias per pass

With `range_bias_sigma_km` or `doppler_bias_sigma_kms` set, every pass has its own constant bias with
that prior sigma (a component per observable component, for vector observables). It is a nuisance parameter:
it is estimated along with the state and then marginalised.

**Defaults:** `doppler_bias_sigma_kms` is 1e-10 km/s (0.1 µm/s), so the Doppler bias is essentially zero but the parameter exists and can be raised (1e-7 is 0.1 mm/s); `range_bias_sigma_km` is `None` (no range bias). Either can be `None`.

Adding a bias $b$ to the model means $h \to h + b$, so the sensitivity of a pass becomes $[\,g(t)\;\;1\,]$. The
information about $q$ after marginalising $b$ is a Schur complement. Using the weighted average
$\bar g = \sum W_i g_i / W$ with $W_i = w f(t_i)\,\omega_i$ (quadrature weights) and $W=\sum W_i$, it has the closed form

$$
\Lambda_\text{pass} \;=\; \sum_i W_i\,(g_i-\bar g)(g_i-\bar g)^\top \;+\; \frac{W}{1+W\sigma_b^2}\;\bar g\,\bar g^\top .
$$

The first term is the **within-pass variation** of the geometry: all the plane-of-sky information, because
a constant bias cannot mimic a change. The second is the pass-average, reduced by the bias: with
$\sigma_b\to\infty$ it vanishes and with $\sigma_b = 0$ it becomes $W\,\bar g\bar g^\top$. Only one extra row per pass is
needed in the square-root form.

## The short-pass law

For a pass of duration $\Delta t$ much shorter than the time scale of the geometry,

$$
\Lambda_\text{pass} \;\approx\; \frac{w\,\Delta t^3}{12}\; g'\,g'^\top \quad(\text{free bias}),
$$

versus $w\,\Delta t\,g\,g^\top$ without a bias. So with a free per-pass bias the information grows as the **cube** of the
pass length (the pass has to be long enough to see the geometry change), against linearly without. The long-pass
limit is $w\,\Delta t\,\mathrm{Cov}(g)$. This is why pass duration is such a strong lever in the
[window sweeps](../guide/analysis.md), and why the "two ends of the pass matter most" result holds.

## Shared biases

A calibration offset that is the same for many passes (a station delay) cannot be averaged away by repeating
passes. `shared_range_bias_sigma_km`, `shared_doppler_bias_sigma_kms` and `shared_bias_every_days` add
**extra parameters**: one bias per group of passes (per tracking entry, or independent in each chunk of
`shared_bias_every_days` days). They live in the parameter vector after the body states and manoeuvres
(`p = [bodies (6N), manoeuvre dv (3M), shared-bias slots]`) so they are estimated jointly and their correlation
with the state is exact.

Findings (notebook [Shared biases](../examples/nuisance_parameters_demo.md)):

| Case | Result |
|---|---|
| Shared range bias | line-of-sight floor of 10 m, plane of sky unchanged |
| Independent per-pass bias of the same size | doubles the plane-of-sky error (2.58 vs 1.32 km) |
| Weekly shared bias | LOS 4.5 m, sky +5% |

Intuition: a bias shared by all passes is observable as a constant offset along the line of sight, so it
limits line-of-sight knowledge (a floor at its own sigma) but is *not* absorbed by the plane of sky, which
depends on time variation. A bias different in every pass is absorbed per pass and costs the within-pass variation.

## Other nuisance-like parameters

[Estimated manoeuvres and random accelerations](../guide/phase5.md) enter the same way: extra
parameters (manoeuvre velocity changes) or process-noise-like extra parameters (random accelerations as lumped
velocity impulses), all in the single information matrix.
