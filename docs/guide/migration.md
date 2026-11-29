# Migrating from the earlier interface

!!! note "From the settings to the interface"
    A scenario is now written with `gogo.Scenario`, `Trajectory`, `Station`, `Pass`, `Event` (the [interface](interface.md)). The earlier constructors
    (`SpacecraftSettings`, `TrackingSettings`, `LinkSettings`, ...) still work for one more release, because the interface lowers to them, but they are internal:
    `from_legacy(scn)` writes a scenario built with them in the interface, and the table below says where each field went.

| Settings (earlier) | Interface |
|---|---|
| `SpacecraftSettings(cartesian=..., prior_sigma=(p, v))` | `Trajectory(Arc(name, Cruise/Kepler(cartesian=...)), prior=Prior(position_km=p, velocity_kms=v))` |
| `SpacecraftSettings.manoeuvres`, `ManoeuvreSettings(time_days, dv_kms, error, frame)` | `Impulse(name, at=days(...), dv_kms, error_kms, gain_error, axes)` between two arcs |
| `SpacecraftSettings.accel_noise`, `AccelerationNoiseSettings(interval_hours, ...)` | `Trajectory(..., noise=AccelNoise(interval=hours(...), ...))` |
| `TrackingSettings(station, body, pass_hours, ...)` | `Pass(name, observable, station, body, length=hours(...), ...)`; `Pass.preset(...)` for the noise presets |
| `LinkSettings(body_a, body_b, ...)` | `Pass(name, observable, between=(a, b), length, every, ...)` |
| `EventSettings(times_days, first_day, every_days, ...)` | `Event(name, times=(days(..),), first=days(..), every=days(..), ...)` |
| `FlybySettings`, `SmallBodySettings`, `SrpSettings` | `Flyby` (a trajectory element), `SmallBody`, `Srp` |
| `Scenario.vary(i, ...)`, `drop_passes(i, ...)`, `degrade(i, f)` | `replace(scn, sources=...)`, `scn.drop(name, ...)`, `scn.degrade(name, f)` |
| `sc.evolution(scn, grid_hours=)`, `sc.state_covariance(scn, t)` | `scn.evolution(grid=hours(..))`, `scn.covariance(at)` |

Earlier changes, from the first reorganisation of the settings:

The interface was reorganised so that nothing is implied and everything is addressed by name. Old scripts fail with errors that say what to give;
this table lists the changes.


| Before | Now |
|---|---|
| `Scenario(spacecraft=sp, ...)` | `Scenario(spacecraft=(sp,), ...)` |
| `Scenario(..., bodies=(b2,))` | `Scenario(spacecraft=(sp, b2), ...)` |
| `replace(scn, spacecraft=replace(scn.spacecraft, x=...))` | `scn.with_spacecraft(x=...)` |
| `scn.spacecraft.manoeuvres` | `scn.spacecraft[0].manoeuvres` (or `scn.manoeuvres` for all) |
| `range_km`, `ra_deg`, `dec_deg`, `velocity_kms`, `offset_*`, `OrbitSettings` | `cartesian=` / `kepler=` / `keprad=` with `origin` and `axes` |
| `gmst_epoch_deg` | `start_epoch` (Earth rotation and planet positions follow from the date) |
| `EarthSettings(a_au=, e=, varpi_deg=, lam0_deg=)`, `FlybySettings.lam0_deg`, `Planetocentric(lam0_deg=)` | removed: the Earth and the planets are DE440's |
| indices for stations and bodies | names |
| `AsteroidSettings`, `proximity.make_scenario` | `SmallBodySettings`, `SrpSettings`, `Scenario(small_body=..., spacecraft=(proximity spacecraft,))` |
| `proximity.arc_sequence(ast, ...)` returning a dict | `arc_sequence(small_body, spacecraft, ...)` returning a `Design` (still a dict) with `.state`, `.manoeuvres(execution_error=)` |
| `ManoeuvreSettings(sigma_kms=..., sigma_gain=...)` | `ManoeuvreSettings(error=ExecutionError(sigma_kms=, sigma_gain=))` |
| `analysis.dropout_study(scn)`, `schedule_gradients`, `noise_scaling`, `window_sweep`, `optimize.optimize_schedule` | `scn.dropouts()`, `scn.gradient()`, `scn.noise_scaling()`, `scn.window_sweep()`, `scn.optimise()` on the interface's `Scenario` (results with `.table()` and `.plot()`) |
| `engine="fast"` | removed: the engine is `gogo.core`; `engine="reference"` selects the slow reference solver |

Epochs: `start_epoch` (UTC) replaces the Greenwich angle at the start; the Earth's position, the planets and the Earth's rotation are the scenario
environment's (didi's DE440 and Earth rotation, at the TDB of the date), so the geometry of a scenario changes with its start epoch (pass times of old scripts move; pin `start_epoch` or use `epoch_for_first_transit` to place
the first pass). The obliquity is the J2000 value 84381.448 arcsec (23.43929111 deg) everywhere, and fixed.

The repository also has `AGENTS.md`, a one-page guide for coding agents with the same rules.

## Retired names

`gogo.scenario.SpacecraftSettings`, `Scenario` and the other settings constructors now raise a `DeprecationWarning` and are served from `gogo.settings` (internal). Build studies with `gogo.Scenario`; for old code, `gogo.spec.from_legacy(old)` converts a settings scenario.
