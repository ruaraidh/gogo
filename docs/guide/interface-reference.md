# Reference: the interface and its results

Generated from the signatures and docstrings by `tools/gen_interface_reference.py`; the guide is [The interface](interface.md).

## Constructors

### `Scenario`

A study: `trajectories` ({name: Trajectory}, one per spacecraft), `stations`, `sources` (`Pass` and `Event`), from `start` (UTC epoch, ISO string or datetime) for `duration` (or until `end`). `earth`: the Earth's obliquity (J2000 mean). For a lunar orbiter, `landmarks` (`Landmark`, points on the Moon seen by an onboard camera) and `moon_orientation` (`MoonOrientation`, the Moon's orientation estimated).

| field | default |
|---|---|
| `trajectories` | |
| `stations` | |
| `sources` | `()` |
| `start` | |
| `duration` | `None` |
| `end` | `None` |
| `earth` | `EarthSettings(obliquity_deg=23.439291111111114)` |
| `landmarks` | `()` |
| `moon_orientation` | `None` |

### `Station`

A ground station: its `name` (what passes and events refer to), geodetic latitude and east longitude [deg].

| field | default |
|---|---|
| `name` | |
| `lat_deg` | |
| `lon_deg` | |
| `radius_km` | `6378.137` |

### `Trajectory`

What a spacecraft does: its `elements` in time order, the `prior` knowledge of its state at the start and the random accelerations `noise` it suffers.

| field | default |
|---|---|
| `elements` | |
| `prior` | |
| `noise` | |

### `Arc`

A stretch of motion: `dynamics` (`Cruise`, `Kepler` or `Proximity`) from the previous boundary to the next one (the start, an `Impulse`, the end of the scenario). The first arc carries the state; the others continue it.

| field | default |
|---|---|
| `name` | |
| `dynamics` | |

### `Cruise`

Constant velocity relative to a fixed Earth. The state is measured from `origin` ('earth' | 'sun').

| field | default |
|---|---|
| `cartesian` | `None` |
| `kepler` | `None` |
| `keprad` | `None` |
| `axes` | `None` |
| `origin` | `None` |

### `Kepler`

Two-body motion about `central` ('sun': a heliocentric arc; 'earth': an Earth orbiter, with `j2=True` for the secular drift of the node, the perigee and the mean anomaly; 'moon': a lunar orbiter, tracked from the Earth, the Moon's motion from the scenario environment). The state is measured from `origin` ('earth' | 'sun' | 'moon'; default: `central`).

| field | default |
|---|---|
| `cartesian` | `None` |
| `kepler` | `None` |
| `keprad` | `None` |
| `axes` | `None` |
| `central` | |
| `origin` | `None` |
| `j2` | `False` |

### `Proximity`

Motion relative to a small body: point-mass gravity of `small_body` and cannonball solar radiation pressure (`srp`). The state is relative to the small body (its name is the origin). `step`: fixed integration step (default: from the orbital rate at closest approach, `step_factor` radians of orbital motion per step).

| field | default |
|---|---|
| `cartesian` | `None` |
| `kepler` | `None` |
| `keprad` | `None` |
| `axes` | `None` |
| `small_body` | |
| `srp` | |
| `step` | `None` |
| `step_factor` | `0.02` |

### `Flyby`

A gravity-assist flyby of `planet` ('venus' | 'mars' | 'earth') as a patched conic, DESIGNED from the encounter: the periapsis at the time `encounter`, the incoming excess speed `v_inf_kms`, its direction (`approach_az_deg` in the planet's orbit plane from its heliocentric velocity, towards its outward radial direction; `approach_el_deg` out of that plane) and the B-plane aim (`b_t_km`, `b_r_km`). The planetocentric arc runs between the two points `patch_radius_km` from the planet (default: its sphere of influence). The state at the start follows from the design, so a flyby trajectory has no state of its own. The planet's motion is DE440's (the scenario environment).

| field | default |
|---|---|
| `planet` | |
| `encounter` | |
| `v_inf_kms` | |
| `b_t_km` | |
| `b_r_km` | `0.0` |
| `approach_az_deg` | `0.0` |
| `approach_el_deg` | `0.0` |
| `patch_radius_km` | `None` |

### `Planetocentric`

Two-body motion about the planet `planet` ('venus' | 'mars' | 'earth') on its heliocentric orbit: the arc of a flyby between two patches. It has no state of its own (it continues the arc before the patch). The planet's motion is DE440's (the scenario environment).

| field | default |
|---|---|
| `cartesian` | `None` |
| `kepler` | `None` |
| `keprad` | `None` |
| `axes` | `None` |
| `planet` | |

### `Patch`

The change of the central body between two arcs, at the time `at`: from a heliocentric `Kepler(central="sun")` arc to a `Planetocentric` one (entering the sphere of influence) or back. The position and velocity are continuous: the planet's heliocentric state is added or removed. The time of the patch is fixed (the nominal one); the spacecraft must be on a hyperbola about the planet at an entry patch.

| field | default |
|---|---|
| `name` | |
| `at` | |

### `Impulse`

An impulsive velocity change `dv_kms` [km/s] in `axes` ('equatorial' | 'ecliptic'), at the time `at`, whose execution error is ESTIMATED: the data after it must recover `error_kms` per axis [km/s] and `gain_error` (a fraction of |dv|) along the burn, and with `time_error` (a `Duration`, 1-sigma) the error of the time at which it happens (the burn early or late).

| field | default |
|---|---|
| `name` | |
| `at` | |
| `dv_kms` | |
| `error_kms` | |
| `axes` | |
| `gain_error` | `0.0` |
| `time_error` | `None` |

### `AccelNoise`

Unmodelled acceleration (solar radiation pressure, outgassing, leakage) as a random acceleration per axis, independent in every interval of length `interval`, estimated as a velocity change at the middle of the interval. `sigma_kms2`: 1-sigma per axis [km/s^2]. `axes`: 'inertial' (default: the same sigma on every inertial axis) or 'rtn' (the radial, along-track and cross-track axes of the spacecraft's nominal orbit about the centre of its motion, at the middle of each interval); with 'rtn', `sigma_kms2` may be three values (R, T, N). `correlation`: correlation time of a first-order Gauss-Markov process (default: independent intervals; per axis). `start`, `end`: the span (default: the whole scenario). Every interval adds 3 parameters: keep their number moderate. `AccelNoise.preset("deep_space", ...)` starts from a named preset.

| field | default |
|---|---|
| `sigma_kms2` | |
| `interval` | |
| `correlation` | `None` |
| `start` | `None` |
| `end` | `None` |
| `axes` | `'inertial'` |

### `Prior`

What is known about the state at the start epoch, in ONE of three forms: `position_km` and `velocity_kms` (1-sigma per axis); `elements_sigma` (1-sigma of the Kepler elements, in the order of `elements_kind`: 'classical' or 'equinoctial'); or the full 6 x 6 `covariance` [km, km/s].

| field | default |
|---|---|
| `position_km` | `None` |
| `velocity_kms` | `None` |
| `elements_sigma` | `None` |
| `elements_kind` | `'classical'` |
| `covariance` | `None` |

### `Pass`

Measurements over windows: the passes of a ground `station` (`observable` 'doppler', 'range' or 'doppler+range'; one pass per meridian transit of the body) or, with `between=(a, b)`, the windows of a link between two bodies (`observable` joins 'range', 'range_rate', 'angle'; a window of `length` every `every` from `start`). `body`: the body measured from the station (default: the only trajectory).

| field | default |
|---|---|
| `name` | |
| `observable` | |
| `station` | `None` |
| `between` | `None` |
| `body` | `None` |
| `length` | `None` |
| `offset` | `0 s` |
| `every` | `None` |
| `start` | `0 s` |
| `end` | `None` |
| `elevation_mask_deg` | `None` |
| `passes_per_orbit` | `None` |
| `orbit_phase_deg` | `0.0` |
| `slide` | `0 s` |
| `missing` | `()` |
| `doppler_sigma_kms` | `None` |
| `range_sigma_km` | `None` |
| `rate_sigma_kms` | `None` |
| `angle_sigma_rad` | `None` |
| `sample` | `None` |
| `doppler_bias_sigma_kms` | `1e-10` |
| `range_bias_sigma_km` | `None` |
| `rate_bias_sigma_kms` | `None` |
| `angle_bias_sigma_rad` | `None` |
| `shared_doppler_bias_sigma_kms` | `None` |
| `shared_range_bias_sigma_km` | `None` |
| `shared_bias_every` | `None` |
| `weight_profile` | `None` |
| `pass_profiles` | `()` |
| `elevation_weighting` | `False` |
| `latency` | `Latency(delay=0 s, mode='streaming')` |

### `Event`

Discrete measurements (delta-DOR sessions, optical images): `observable` ('delta_dor', 'angles', ...) by the `stations` of the measurement (two for delta-DOR; none for an onboard measurement) of `body` (default: the only trajectory), with 1-sigma `sigma` per component in observable units (delta-DOR: seconds; angles: radians). When: explicit `times`, or a series `first`, `first + every`, ...; with `transit_offset` the event of day k is that long after the k-th transit of `stations[0]`. `visibility_mask_deg`: every station must see the body above it. Observable 'landmark' (lunar orbiters): the direction from the spacecraft to `landmark` (the name of one of `Scenario.landmarks`), `stations=()`; an observation is kept when the spacecraft is `visibility_mask_deg` (default 30) above its horizon.

| field | default |
|---|---|
| `name` | |
| `observable` | |
| `stations` | |
| `sigma` | |
| `body` | `None` |
| `times` | `()` |
| `first` | `None` |
| `every` | `None` |
| `transit_offset` | `None` |
| `visibility_mask_deg` | `None` |
| `latency` | `Latency(delay=0 s, mode='streaming')` |
| `landmark` | `None` |

### `Latency`

How late the data arrive: `delay` after the measurement. `mode`: 'streaming' (data arrive as taken, `delay` late) or 'batch' (the whole pass arrives at once, `delay` after its end; for an event there is no difference).

| field | default |
|---|---|
| `delay` | `0 s` |
| `mode` | `'streaming'` |

### `Earth`

The Earth's ecliptic axes. The Earth's orbit and rotation come from the scenario environment (didi's DE440 and Earth rotation, `gogo.backends.environment`), not from settings.

| field | default |
|---|---|
| `obliquity_deg` | `23.439291111111114` |

### `SmallBody`

A small body (asteroid) in the heliocentric frame, the centre of a proximity scenario (`SpacecraftSettings.dynamics = 'proximity'`).

| field | default |
|---|---|
| `name` | `'asteroid'` |
| `cartesian` | `None` |
| `kepler` | `None` |
| `keprad` | `None` |
| `origin` | `'sun'` |
| `axes` | `None` |
| `prior_sigma` | `None` |
| `prior_elements_sigma` | `None` |
| `prior_covariance` | `None` |
| `gm_km3s2` | |
| `gm_rel_sigma` | |

### `Srp`

Cannonball solar radiation pressure on a spacecraft (proximity dynamics): acceleration Cr * area_to_mass * 4.56e-6 N/m^2 * (1 AU / d)^2 away from the Sun. `cr` is the reflectivity coefficient with its 1-sigma knowledge `cr_sigma` (0: held fixed; Cr is estimated otherwise) and `area_to_mass_m2kg` the area-to-mass ratio [m^2/kg]. All three are required.

| field | default |
|---|---|
| `cr` | |
| `cr_sigma` | |
| `area_to_mass_m2kg` | |

## Studies of a `Scenario`

| method | what it does |
|---|---|
| `evolution(grid: 'Duration' = 2 h, label: 'str' = '', covariance: 'bool' = False, data_until=None)` | The knowledge of the state through the scenario, sampled every `grid` and at the start and end of every pass. `covariance=True` keeps the full covariance of every sample (`ev.body(name)`, `ev.relative(a, b)`, `ev.P`). `data_until` (a duration or an epoch): no data after that time, the knowledge then only degrades (see `cutoff` for the comparison with the full data). |
| `covariance(at, body: 'str | None' = None, relative_to: 'str | None' = None)` | The covariance of the state of `body` at the time `at` given the data that have arrived by then: a `StateCovariance` (`.P` the 6 x 6 matrix [km, km/s], `.sigmas()` the 1-sigmas in RTN). With `relative_to` (a spacecraft name) it is the covariance of the relative state, in the RTN axes of that spacecraft. |
| `dropouts(at=None, metric: 'str' = 'total', p_available: 'float | None' = 0.9, draws: 'int' = 100000, seed: 'int' = 0, threshold: 'float | None' = None)` | Missing-pass study at `at` (default: the end): every single and double loss, the ranking and marginal value of the passes, a greedy order of importance and, with `p_available`, a Monte Carlo in which each pass is available with that probability. A `DropoutStudy`. `metric`: "los", "sky", "radial", "along", "cross" or "total". |
| `gradient(at=None, metric: 'str' = 'total')` | Gradients of the knowledge metric with respect to the start, end, duration, placement and weight of every pass, by autodiff: `Gradients`. |
| `noise_scaling(scales=(0.5, 1.0, 2.0, 4.0), at=None, metric: 'str' = 'total', scale_bias: 'bool' = False)` | The metric when every observation sigma is multiplied by each factor of `scales`, and its exponent d ln metric / d ln factor: `NoiseScaling`. |
| `window_sweep(durations, shifts, at=None, metric: 'str' = 'total')` | The metric on a grid of pass duration x placement, for every pass at once and clipped to visibility; `durations` and `shifts` are sequences of durations (`hours(...)`), the shift moves the centre of the pass from its nominal time. Passes with a weight profile are not supported. A `WindowSweep`. |
| `optimise(budget: 'Duration | None' = None, at=None, metric: 'str' = 'total', candidates: "'Scenario | None'" = None, max_per_arc: 'Duration | None' = None, **options)` | Choose the tracking windows inside the candidate arcs (default: the whole visible arc of every pass) that minimise the metric at `at` under a tracking-time `budget` (default: the total length of the passes): a `ScheduleOptimum`. `options`: `nq`, `maxiter`, `x0`, `ftol`. |
| `bplane(at=None)` | The covariance of the B-plane coordinates and the time of periapsis of the flyby given the data up to `at`: a `BPlaneKnowledge`. |
| `bplane_evolution(grid: 'Duration' = 6 h)` | The B-plane knowledge on a time grid (every `grid` and at the start and end of every pass): a `BPlaneKnowledge`. |
| `amplification()` | How the flyby maps an error at the entry patch into the exit patch: an `Amplification`. |
| `linearity_check(at=None, output: 'str' = 'bplane', after=None, samples: 'int' = 4000, seed: 'int' = 0, tolerance: 'float' = 0.1)` | Compare the linear covariance at `at` with a Monte Carlo of the non-linear map to the B-plane (`output="bplane"`) or to the state at `after` (`output="state"`): a `Linearity`. |
| `drop(source: 'str', *numbers: 'int') -> "'Scenario'"` | Copy in which passes number `numbers` (1-based, in time order) of the pass `source` are lost. |
| `degrade(source: 'str', factor: 'float') -> "'Scenario'"` | Copy in which the noise of `source` is `factor` times larger (Doppler and range of a ground pass; every sigma of a link; `sigma` of an event). |
| `source(name: 'str')` | |
| `describe() -> 'str'` | |

## Results

Every result has `.table()` (text) and `.plot()` (a matplotlib figure).

### `Evolution`

Evolution(t: 'np.ndarray', sigma_los: 'np.ndarray', sigma_sky: 'np.ndarray', windows: 'list', label: 'str' = '', events: 'list' = <factory>, sigma_rtn: 'np.ndarray' = None, P: 'np.ndarray' = None, x_nom: 'np.ndarray' = None, mu: 'float | None' = None, names: 'tuple' = ('spacecraft',))

| field | default |
|---|---|
| `t` | |
| `sigma_los` | |
| `sigma_sky` | |
| `windows` | |
| `label` | `''` |
| `events` | `[]` |
| `sigma_rtn` | `None` |
| `P` | `None` |
| `x_nom` | `None` |
| `mu` | `None` |
| `names` | `('spacecraft',)` |

### `DropoutStudy`

DropoutStudy(labels: 'list', t: 'float', metric: 'str', baseline: 'np.ndarray', single: 'np.ndarray', pairs: 'np.ndarray', pair_sigma: 'np.ndarray', marginal: 'np.ndarray', ranking: 'dict', greedy: 'dict', mc: 'dict | None' = None, mc_summary: 'dict | None' = None, p_available: 'float | None' = None)

| field | default |
|---|---|
| `labels` | |
| `t` | |
| `metric` | |
| `baseline` | |
| `single` | |
| `pairs` | |
| `pair_sigma` | |
| `marginal` | |
| `ranking` | |
| `greedy` | |
| `mc` | `None` |
| `mc_summary` | `None` |
| `p_available` | `None` |

### `Gradients`

Gradients of a knowledge metric at the epoch `at` [s] with respect to the pass table, by autodiff, for every engine pass (a window that carries range and Doppler is two engine passes: `groups[k]` is the index in `labels` of the window of engine pass k).

| field | default |
|---|---|
| `metric` | |
| `at` | |
| `value` | |
| `labels` | |
| `groups` | |
| `start` | |
| `end` | |
| `duration` | |
| `shift` | |
| `weight` | |
| `elasticity` | |
| `event_weight` | `None` |
| `event_time` | `None` |

### `NoiseScaling`

The metric when the observation sigmas are multiplied by each factor of `scales`; `exponent` is d ln metric / d ln scale at each factor (about 1 where the knowledge is limited by the noise, less where a prior or a bias limits it).

| field | default |
|---|---|
| `metric` | |
| `at` | |
| `scales` | |
| `values` | |
| `exponent` | |

### `WindowSweep`

The metric on a grid of pass duration [h] x placement [h] (shift of the pass centre from its nominal time), for every pass at once and clipped to visibility: `values[i, j]` at `durations_h[i]`, `shifts_h[j]`.

| field | default |
|---|---|
| `metric` | |
| `at` | |
| `durations_h` | |
| `shifts_h` | |
| `values` | |

### `ScheduleOptimum`

ScheduleOptimum(labels: 'list', arcs: 'np.ndarray', length_h: 'np.ndarray', start_fraction: 'np.ndarray', windows: 'np.ndarray', budget_h: 'float', t: 'float', metric: 'str', sigma: 'np.ndarray', sigma_reference: 'np.ndarray', sigma_all: 'np.ndarray', sigma_nominal: 'np.ndarray', success: 'bool', iterations: 'int', message: 'str' = '', stations: 'list' = <factory>, x: 'np.ndarray' = None, gid: 'np.ndarray' = None)

| field | default |
|---|---|
| `labels` | |
| `arcs` | |
| `length_h` | |
| `start_fraction` | |
| `windows` | |
| `budget_h` | |
| `t` | |
| `metric` | |
| `sigma` | |
| `sigma_reference` | |
| `sigma_all` | |
| `sigma_nominal` | |
| `success` | |
| `iterations` | |
| `message` | `''` |
| `stations` | `[]` |
| `x` | `None` |
| `gid` | `None` |

### `BPlaneKnowledge`

BPlaneKnowledge(t: 'np.ndarray', nominal: 'np.ndarray', cov: 'np.ndarray', S: 'np.ndarray', T: 'np.ndarray', R: 'np.ndarray')

| field | default |
|---|---|
| `t` | |
| `nominal` | |
| `cov` | |
| `S` | |
| `T` | |
| `R` | |

### `Amplification`

Amplification(phi: 'np.ndarray', position_gain: 'float', velocity_gain: 'float', coupling: 'float', singular_values: 'np.ndarray')

| field | default |
|---|---|
| `phi` | |
| `position_gain` | |
| `velocity_gain` | |
| `coupling` | |
| `singular_values` | |

### `Linearity`

Linearity(output: 'str', t: 'float', n: 'int', sigma_lin: 'np.ndarray', sigma_mc: 'np.ndarray', bias: 'np.ndarray', index: 'float', impact_fraction: 'float', linear: 'bool', ok: 'bool')

| field | default |
|---|---|
| `output` | |
| `t` | |
| `n` | |
| `sigma_lin` | |
| `sigma_mc` | |
| `bias` | |
| `index` | |
| `impact_fraction` | |
| `linear` | |
| `ok` | |
