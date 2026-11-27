# Knowledge and metrics

## Scalar knowledge

`sc.knowledge(scn, t)` returns `(sigma_los, sigma_sky)` in km at epoch `t`, and `sc.knowledge_rtn(scn, t)` the
radial / along-track / cross-track sigmas. `engine="reference"` calls the slow reference solver.

## Full state covariance and `StateCovariance`

`sc.state_covariance(scn, t, body=None, relative_to=None)` returns a `metrics.StateCovariance`, and
`sc.evolution(scn, covariance=True)` gives the same for a whole evolution via `ev.covariance()`,
`ev.body(name)` and `ev.relative(name_i, name_j)`. A `StateCovariance` offers:

| Method | Meaning |
|---|---|
| `.P`, `.x` | covariance (km, km/s) in the model frame and the nominal state |
| `.rtn()`, `.sigmas()` | covariance and 1-sigma in the radial–transverse–normal frame of the nominal orbit |
| `.correlation()` | correlation matrix (RTN by default) |
| `.principal_axes()` | eigen-decomposition of the position (or velocity) block: size and direction of the error ellipsoid |
| `.elements(kind)` | Kepler-element values, covariance and sigmas (`"classical"`, `"equinoctial"`) |
| `.table()` | printed summary of one epoch |

Cruise has no gravitational parameter, so `.elements()` raises for it.

## Elements as input and output

As **input**: `Prior(elements_sigma=..., elements_kind=...)` or `Prior(covariance=...)`
(`metrics.state_covariance_from_elements` converts). As **output**: `StateCovariance.elements()`: the covariance
of the elements of the nominal orbit from $J P J^\top$ with the elements Jacobian (`metrics.elements_jacobian`).

## Relative knowledge

For several bodies the joint covariance has cross-terms. `ev.relative(name_i, name_j)` gives the covariance of $x_j - x_i$
in the RTN axes of body $i$: common errors cancel, so the relative knowledge can be far better than either
body's absolute knowledge (see [Several bodies](multibody.md)).
