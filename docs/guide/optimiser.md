# Schedule optimisation

`gogo.optimize.optimize_schedule(scn, t=None, metric="total", budget_hours=None, candidates=None, max_hours_per_arc=None, nq=3)`
chooses, for every **candidate arc** (the visible arc of each station and day), how long to track and where
inside it, to minimise the knowledge at the target epoch under a total-hours budget.

- **Variables:** per arc, a length $\ell_k\in[0, L_k]$ hours and a start fraction $s_k\in[0,1]$; the window starts at
  $lo_k + s_k(L_k-\ell_k)$ and lasts $\ell_k$, so it stays inside the arc $[lo_k, lo_k+L_k]$.
- **Constraint:** $\sum \ell_k \le$ budget (default: the total of the nominal passes).
- **Objective:** log of the metric at epoch `t`; exact gradients by autodiff; SLSQP.
- All passes (range and Doppler) of an arc share its window.
- `candidate_scenario(scn, max_hours)` builds the candidate arcs from a nominal scenario; pass your own
  `candidates` to restrict them.

The result `ScheduleOptimum` has `windows`, `length_h`, `start_fraction`, and the knowledge `sigma` with the optimum next to
`sigma_reference` (equal shares, centred), `sigma_all` (track the whole of every arc) and `sigma_nominal`. `.passes(candidates)`
returns the engine passes; `x` can warm-start `x0`.

Finding (example): the optimum is **26% better** than the same budget spread evenly, by moving time to the passes and
parts of passes where the geometry changes most.

!!! warning "Limits"
    The optimum is local (SLSQP). Weight profiles and elevation weighting are rejected (they refer to the whole window). `nq=3`
    gives ~1e-6 relative accuracy, `nq=2` ~4e-5.

Example: [Schedule optimisation](../examples/schedule_optimization_demo.md).
