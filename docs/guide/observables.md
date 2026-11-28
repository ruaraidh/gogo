# Observables and events

## Built-in observables

| Index | Name | Dimension | Units | Stations | Notes |
|---|---|---|---|---|---|
| 0 | `range` | 1 | km | 1 | continuous passes |
| 1 | `doppler` | 1 | km/s | 1 | continuous passes |
| 2 | `delta_dor` | 1 | s | 2 | geometric delay difference only; events |
| 3 | `angles` | 2 | rad | 1 | longitude·cos(latitude) and latitude of the topocentric direction; events |
| 4 | `isl_range` | 1 | km | pair of bodies | inter-body link |
| 5 | `isl_rate` | 1 | km/s | pair of bodies | inter-body link |
| 6 | `isl_angles` | 2 | rad | pair of bodies | bearing from body a to body b |
| 7 | `target_angles` | 2 | rad | none (onboard) | direction from the spacecraft to the flyby planet; events with `stations=()`; needs a flyby |

A vector observable counts every component as an independent measurement with the same sigma and its own bias.
Sensitivities are zero-padded to the largest registered dimension.

## Events

An `Event` is a discrete set of measurements: `observable` (name), `stations`, and epochs given as an
explicit list (`times`), a regular series (`first`, `every`) or relative to a station
transit (`transit_offset`, to keep a baseline visible at both stations). `visibility_mask_deg` drops events
where any station sees the spacecraft below the mask. `sigma` is the sigma of one event (defaults: delta-DOR 0.05 ns,
angles 1 µrad per component: placeholders, override them). An event at exactly the epoch $t$ counts in the
filter view.

Evolution plots sample each event and one second before it and draw a diamond with the jump.

## Writing your own observable

```python
import jax.numpy as jnp
from gogo.core import observables as O

def h(ctx, x):                  # ctx: station position/velocity at t; x: spacecraft [r, v] (6,)
    r = x[:3] - ctx.rs1
    return jnp.array([jnp.linalg.norm(r), jnp.dot(r, x[3:] - ctx.vs1) / jnp.linalg.norm(r)])

idx = O.register(O.Observable("range_and_rate", h, dim=2, n_stations=1, units="km, km/s"))
```

`register` returns the index and **clears JAX caches** (the registry is part of every trace): register at
start-up. Pair observables use `h(ctx, x_a, x_b)` with `pair=True`. The engine takes `jax.jacfwd(h)` and chains
it with the state transition matrix; nothing else needs touching. `tests/test_observables.py` registers a
3-component observable from the test file and checks it against a brute-force calculation: that is the extension
contract.

!!! info "Not modelled"
    Delta-DOR has no quasar-position error, station clock or media calibration terms; angles are topocentric in the
    model axes (ground astrometry): right ascension and declination in ICRF axes, except in proximity scenarios, whose model axes are still
    heliocentric ecliptic (longitude and latitude). Heliocentric and flyby scenarios measured ecliptic longitude and latitude before the engine
    moved them to ICRF; both components have one sigma, so the knowledge is the same. Onboard optical navigation against the flyby planet is `target_angles` ([Flybys](flybys.md)); it has no pointing or camera-bias model.
