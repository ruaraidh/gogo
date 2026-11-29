# Scenario

A `Scenario` is a tree of frozen dataclasses (`gogo.spec`, re-exported from `gogo`): `trajectories` (a `Trajectory` per spacecraft), `stations`,
`sources` (`Pass` and `Event`), a `start` and a `duration`. Everything the engine needs is built from it; `scn.describe()` prints a summary, and
`dataclasses.replace(scn, ...)`, `scn.drop(...)` and `scn.degrade(...)` make modified copies (the objects are immutable).

Every field of every table, with type, default and units, is in the [interface reference](interface-reference.md) (generated from the code, so
complete). How to put a scenario together is in [Building a scenario](building.md), everyday edits are in the [recipes](recipes.md), the
axes are in [Frames and conventions](frames.md) and the reason each thing sits where it does is in [Where things live](where.md).

Stations, bodies and sources are referred to **by name**: a `Pass` has its `station` and `body`, a link its `between=(a, b)`, an `Event` its `stations`.

## Trajectory

- Elements in time order: `Arc`s with `Impulse`s (and `Patch`es) between them, or a designed `Flyby` with its impulses.
- The motion of an arc is `Cruise`, `Kepler(central="sun" | "earth" | "moon", j2=...)`, `Proximity(small_body=..., srp=...)` or `Planetocentric` ([Dynamics](../principles/dynamics.md)).
- The state of the first arc, exactly one of `cartesian=(x, y, z, vx, vy, vz)`, `kepler=(a, e, i, Omega, omega, M)`, `keprad=(r_perigee, r_apogee, i, Omega, omega, M)`
  (km, km/s, degrees; radii from the centre of the origin body), with `origin` (`"earth"` | `"sun"` | `"moon"`) and `axes` (`"equatorial"` | `"ecliptic"`);
  see the [frame definitions](frames.md).
- `prior=Prior(...)`, exactly one of three forms: `position_km` with `velocity_kms` (per axis); `elements_sigma` (Kepler-element sigmas, `elements_kind`
  `"classical"` or `"equinoctial"`); or the full `covariance` (6x6, km and km/s).
- `noise=AccelNoise(...)`: random accelerations (inertial, or `axes="rtn"` with one sigma or `(R, T, N)`); an `Impulse` may have a `time_error`; `j2` on a `Kepler` Earth orbit adds the secular drift of the node, the perigee and the mean anomaly ([Dynamics](../principles/dynamics.md); not for LEO).
- A second body next to the first: `scn.with_companion(name, dr_km=..., dv_kms=...)`.

## Pass

| Group | Fields |
|---|---|
| Who | `station` or `between=(a, b)`, `body`, `observable` (`"doppler"`, `"range"`, `"doppler+range"`; for links `"range"`, `"range_rate"`, `"angle"` joined by `+`) |
| Schedule | `length` (`None`: the whole visible arc), `offset`, `elevation_mask_deg`, `missing` (1-based); for links `every`, `start` |
| Orbit-phase schedule (Earth orbiter) | `passes_per_orbit`, `orbit_phase_deg`, `slide` |
| Noise | `range_sigma_km`, `doppler_sigma_kms`, `rate_sigma_kms`, `angle_sigma_rad`, `sample` |
| Per-pass biases | `range_bias_sigma_km`, `doppler_bias_sigma_kms` |
| Shared biases | `shared_range_bias_sigma_km`, `shared_doppler_bias_sigma_kms`, `shared_bias_every` |
| Weight shaping | `weight_profile`, `pass_profiles`, `elevation_weighting` |
| Arrival | `latency=Latency(delay, mode)` |

Details: [Weights](../principles/weights.md), [Biases](../principles/biases.md), [Visibility and schedule](schedule.md).

**Noise values: use a preset.** `Pass.preset("ground_earth_orbit" | "deep_space", **fields)` and `AccelNoise.preset("earth_orbit" | "deep_space", **overrides)`
set the noise and the biases for the kind of mission, and any keyword overrides them: see [Noise presets](presets.md).

## Landmarks (lunar orbiters)

- `Scenario(landmarks=(Landmark(name, lat_deg=, lon_deg=, radius_km=, sigma_km=),), moon_orientation=MoonOrientation(w0_sigma_deg, ra0_sigma_deg, dec0_sigma_deg))`:
  points fixed in the Moon's body-fixed axes and, optionally, the Moon's orientation estimated (rotation phase, pole).
- `Event(name, observable="landmark", landmark=name, stations=(), sigma=, first=, every= | times=, visibility_mask_deg=)`: the direction from the spacecraft
  to the landmark [rad], at the times asked for when the spacecraft is above the landmark's horizon by the mask (default 30 deg).
- Example: [Recipes](recipes.md#a-lunar-orbiter-with-landmarks).

## Typical use

```python
longer = replace(base, sources=(replace(base.source("mad"), length=hours(6)),))     # change a field of a source
lost = base.drop("mad", 3)                                                          # lose pass 3 of the source "mad"
noisy = base.degrade("mad", 2.0)                                                    # twice the noise
```
