# Quick start

```python
from gogo import Scenario, Station, Trajectory, Arc, Cruise, Prior, Pass
from gogo.units import days, hours

scn = Scenario(
    trajectories={"probe": Trajectory(Arc("cruise", Cruise(cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0), origin="earth", axes="equatorial")),
                                      prior=Prior(position_km=1e3, velocity_kms=1e-3))},
    stations=(Station("madrid", lat_deg=40.4, lon_deg=-4.25),),
    sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),),   # a noise preset; any field can be overridden
    start="2030-01-01T00:00:00", duration=days(14),
)
print(scn.describe())              # a text summary of every setting: check it before computing

ev = scn.evolution()               # knowledge sampled at the start and end of every pass + a regular grid
print(ev.table())                  # and ev.plot() draws it
print(scn.covariance(days(14)).sigmas())     # the covariance at one epoch, without the evolution
```

`ev.sigma_los[-1]` and `ev.sigma_sky[-1]` are the line-of-sight and plane-of-sky position knowledge [km, 1-sigma] at the end: after 14 daily
4-hour passes of one station the line of sight is known to about 0.13 m and the plane of sky to about 4.5 km, from a prior of 1000 km per axis.

For an Earth orbiter use `Pass.preset("ground_earth_orbit", ...)` and a floor of dynamic noise
(`Trajectory(..., noise=AccelNoise.preset("earth_orbit"))`); see [Noise presets](guide/presets.md). Next: [Building a scenario](guide/building.md),
[Recipes](guide/recipes.md) and the [interface reference](guide/interface-reference.md).

## Keep the compiled computations between sessions

The first study of a session spends several seconds compiling. `gogo.enable_cache()` keeps the compiled code on disk, so the next session starts fast
([Performance](performance.md)).

## What to look at next

| You want | Call |
|---|---|
| Knowledge at one epoch | `scn.covariance(at, body=None, relative_to=None)` |
| Evolution through time | `scn.evolution(grid=hours(2))`, then `.sigma_rtn`, `.table()`, `.plot()` |
| Value of each missing pass, Monte Carlo | `scn.dropouts(at, metric, p_available)` |
| Gradients w.r.t. pass start / end / weight | `scn.gradient(at, metric)` |
| Best allocation of hours | `scn.optimise(budget, at, metric)` |
| Noise scaling, pass-length sweeps | `scn.noise_scaling(scales)`, `scn.window_sweep(durations, shifts)` |
| A flyby's B-plane | `scn.bplane(at)`, `scn.bplane_evolution()`, `scn.amplification()`, `scn.linearity_check()` |

Every duration carries its unit (`days(14)`, `hours(4)`), and the studies take times the same way (a duration after the start or an epoch string). Distances are in km, velocities in km/s,
angles in degrees in the interface and radians inside the engine.
