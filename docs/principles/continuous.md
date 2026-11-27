# Continuous models and passes

## Why continuous

A tracking pass is not a handful of measurements: it is thousands of samples at a cadence of seconds to a minute.
Simulating them (or even stacking them as rows) would make the cost proportional to the data rate, would make the
result depend on an arbitrary sampling, and would make the pass start and end non-differentiable (an integer
number of samples cannot be differentiated).

gogo treats a pass as a **continuous-time information source**. If samples of variance $\sigma^2$ arrive every
$\Delta t_\text{s}$ seconds, then in the limit of fast sampling the information they contain over a short interval
$dt$ is

$$
d\Lambda = \frac{1}{\sigma^2\,\Delta t_\text{s}}\; g(t)^\top g(t)\; dt \;=\; w\, g^\top g\, dt .
$$

The factor $w = 1/(\sigma^2 \Delta t_\text{s})$ is the **information rate** (units: 1 / (measurement unit² · s)). It has a
convenient property: *a measurement of $\sigma$ at cadence $\Delta t_\text{s}$ is the same as a measurement of
$\sigma/\sqrt{k}$ at cadence $k\,\Delta t_\text{s}$*, so only the product matters, which is exactly what one expects for white noise.
The settings therefore take `range_sigma_km` and `sample_s` as the sigma *per sample at the reference cadence*
(default 60 s). Changing `sample_s` to 30 s with the same sigma doubles the information.

Start, end and duration of a pass are continuous parameters, so the schedule is differentiable and can be
optimised by gradient methods.

## Quadrature per pass

The integral over a pass is evaluated by Gauss–Legendre quadrature on the pass window, with `nq` nodes per
segment (default 12). A pass with a constant weight is one segment; a weight profile with $m$ knots has $m-1$ segments, so
the integrand is smooth in every panel and the quadrature is accurate. The sensitivity matrix $g$ at the nodes
is computed once per node by forward-mode autodiff of the dynamics (see [Dynamics](dynamics.md)).

The accuracy is ~1e-6 relative with 3 nodes per segment and ~4e-5 with 2: that is why the optimiser and the Monte Carlo
use `nq=3` or `nq=2`, while validation uses 12 (see [Performance](../performance.md)).

!!! tip "Continuous vs discrete"
    Within a pass the model is continuous. **Events** (delta-DOR sessions, an image) are discrete point masses
    $w_k\, g(t_k)^\top g(t_k)$, because they are single measurements. The two can be mixed freely.

## Completed and active passes

A pass that has ended contributes a fixed information matrix, so it is compressed once into an
$n\times n$ square-root factor. When the evolution is evaluated at many epochs, only the passes in progress
(typically one or two) are recomputed per epoch; the rest are re-used. This makes a 194-epoch evolution cost a few
milliseconds. The result equals the epoch-by-epoch calculation to about 1e-11 (plane of sky), and is differentiable.

## Truncated passes

At an epoch $t$ inside a pass, the pass contributes the data up to $t$: the window is clipped to $[a, \min(b, t)]$ and
the weight profile of the full window is kept. The same bias applies to the whole pass (it is one nuisance
parameter), so the information from a half-finished pass is not that of a shorter pass.
