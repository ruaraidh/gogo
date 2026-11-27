# Several bodies

`Scenario.trajectories` is a dictionary: list several spacecraft (same dynamics kind, each under a unique name), in the order given.
The estimated vector is $6N$ (body $i$ at `[6i : 6i+6]`) and the information is $6N\times 6N$.
The bodies are independent arcs coupled **only** through measurements and the prior.

## Tracking and links

- `Pass(station=..., body=...)` selects the tracked body **by name** (its key in `trajectories`); ground tracking of each body is independent.
- `Pass(between=(a, b), observable="range" | "range_rate" | "angle"..., length, every, start, missing, ...)` adds **inter-body** range, range rate and bearing windows; `a` and `b` are body names. Windows are specified: light time and occultation are not modelled.

## Results

`scn.covariance(at, body=name)` gives the absolute knowledge of a body and `scn.covariance(at, body=j, relative_to=i)`
the knowledge of $x_j - x_i$ (RTN axes of body $i$); the evolution of every body is `ev = sc.evolution(scn.lowered(), covariance=True)` with `ev.body(name)` and `ev.relative(i, j)`. The cross-covariance matters: ground tracking of both bodies leaves their
errors partly common; an inter-satellite link measures the relative state directly, so relative knowledge can be
orders of magnitude better than absolute.

## Limits

No prior correlation between bodies. Mixed dynamics kinds are not supported. A body without tracking stays at its propagated prior.
Reference solver and `gogo.analysis` report body 0.

Example: [Two spacecraft and an inter-satellite link](../examples/formation_demo.md).
