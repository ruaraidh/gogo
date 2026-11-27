# Analysis tools

`gogo.analysis` answers the planning questions of Phase 3 for a scenario. All of them work on the compressed
per-pass factors (see [Continuous models](../principles/continuous.md)), so the expensive part runs once.
All take a `metric` and an epoch `t` (default: the end of the scenario). Metrics: `"los"`, `"sky"`, `"radial"`,
`"along"`, `"cross"`, `"total"` ($\sqrt{R^2+T^2+N^2}$, the default).

!!! note
    The scenario-level functions and the reference solver are single-body: they report body 0 (a multi-body study uses
    `evolution(..., covariance=True)` and `Evolution.body / relative`).

## Missing passes: `dropout_study(scn, t, metric, p_available=0.9, mc_n=100_000)`

Returns a `DropoutStudy` with

- `single`: knowledge with each pass lost; `pair_matrix()` / `pair_sigma`: every double loss;
- `ranking` and `greedy`: the most valuable passes, and the order in which passes should be protected (greedy);
- `marginal`: derivative of the metric with respect to the weight of each pass;
- `mc`, `mc_summary`: a Bernoulli Monte Carlo (each pass is available independently with `p_available`): quantiles
  (50, 90, 95, 99%) and the probability of staying under a `threshold`. 10^5 draws take about half a second;
- `cost(sigma)`: relative increase over the baseline.

A lost pass is simulated by scaling its compressed factor by $\sqrt{\text{mask}}$; there is no recomputation.

## Gradients: `schedule_gradients(scn, t, metric)`

Exact derivatives of the knowledge with respect to the **start, end, duration, shift and weight** of every pass, plus
the elasticity with respect to its information. `labels` and `groups` let you sum the range and Doppler of a window.
Use it to see where moving a pass or lengthening it helps most.

## Noise scaling: `noise_scaling(scn, scales)`

Knowledge for observation sigmas multiplied by each scale, and the exponent $d\ln\text{metric}/d\ln s$:
1.00 means linear in the measurement noise (deep space, the prior is negligible); less than 1 means the prior or the
bias is partly in control. With `scale_bias=True` the bias priors scale too.

## Window sweeps: `window_sweep(scn, durations_h, shifts_h)`

The metric on a grid of pass **duration x placement** (shift of the pass centre from the nominal time), for all passes at once, clipped to
visibility. Needs constant weights (no profile, no elevation weighting). The cubic law of short passes with a bias
shows up here.

## Engine layer

`gogo.core.analysis` has the same tools on engine objects (`prepare`, `enumerate_dropouts`, `marginal_values`,
`rank_passes`, `greedy_selection`, `monte_carlo_dropout`, `summarize`, `noise_scaling`, `schedule_gradients`):
use it when you work with the `Model` and `Sources` of `gogo.core.compile.compile_model` yourself.

Examples: [Missing passes and sweeps](../examples/missing_passes_and_sweeps_demo.md).
