# Golden cases

`cases.py` is the registry: one small named scenario per family of the engine, written explicitly. `outputs.py` says what is recorded
(state covariance, line-of-sight, sky-plane and RTN sigmas, dropout/ranking/noise-scaling analyses, B-plane for the flyby) and defines the
the engine, `CoreEngine` (`gogo/core`). `compare.py` compares two records in a
scale-free way (covariances in correlation scale). `data/` holds the record made by the previous engine (`gogo.fast`, removed in phase 8), `manifest.json` the versions and the array shapes.

| Family | Tolerance (core against record) | Why |
|---|---|---|
| closed form (cruise, Kepler, geo, J2, manoeuvres, formation, flyby) | 1e-9 relative | analytic propagators, the same maths |
| numeric (proximity) | 1e-6 relative | cached RK8 arcs, the tolerance of the numeric tests |
| flyby | 1e-8 relative | the recorded hyperbolic Newton iteration is converged to about 1e-9 and the encounter amplifies it |

Sigmas derived from a covariance (`*.sigma_*`) are held to 1e-6 whatever the family: in a direction 1e-4 of the largest the cancellation costs digits, in the legacy engine too.

```bash
export PYTHONPATH=.:tests
python3 -m pytest -q tests/test_golden.py                       # the core against the record
python3 tools/make_golden.py [case ...]                         # re-record (on purpose, one case at a time)
```

Adding a family: add a case to `cases.py` (and to `FAMILY`, `EXTRAS`), run `tools/make_golden.py <case>`, commit the npz and the manifest.
