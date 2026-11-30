# Settings tables (internal)

!!! note "Internal"
    A scenario is written with the [interface](interface.md) (the fields are in the [interface reference](interface-reference.md)). These are the tables it lowers to, which the engine reads and the earlier constructors still build; they are kept for one more release.

Every field of every settings table: its type, default, units and frame, and what it applies to. Generated from the code (`gogo/settings_docs.py`), so it cannot drift: a test fails when a field has no description. Tables link to each other where one holds or names another; see also [Frames and conventions](frames.md) and [Building a scenario](building.md).

```text
Scenario
├─ spacecraft : SpacecraftSettings   (state: cartesian | kepler | keprad, with origin and axes)
│                    ├─ manoeuvres : ManoeuvreSettings, ...
│                    └─ accel_noise : AccelerationNoiseSettings, ...
├─ stations : StationSettings, ...
├─ tracking : TrackingSettings, ...   (station = a station NAME, body = a body NAME)
├─ links : LinkSettings, ...          (body_a, body_b = body NAMES)
├─ events : EventSettings, ...        (stations = station NAMES)
├─ earth : EarthSettings
├─ flyby : FlybySettings | None
└─ small_body : SmallBodySettings | None   (proximity: the spacecraft have dynamics 'proximity', origin = its name)
```

Stations and bodies are referred to by **name** everywhere; a wrong or missing name raises an error that lists the valid ones.

## Scenario

The whole study: the spacecraft, the ground stations, what is measured (tracking passes, links, events) and for how long. Everything that is referred to by name (stations, bodies) is resolved here.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="scenario-spacecraft"></a>`spacecraft` | [`SpacecraftSettings`](#spacecraftsettings) | required | Tuple of [`SpacecraftSettings`](#spacecraftsettings), each with its own unique `name` (same dynamics for all); independent arcs coupled by links and by tracking. |
| <a id="scenario-stations"></a>`stations` | tuple of [`StationSettings`](#stationsettings) | required | Tuple of [`StationSettings`](#stationsettings). |
| <a id="scenario-tracking"></a>`tracking` | tuple of [`TrackingSettings`](#trackingsettings) | required | Tuple of [`TrackingSettings`](#trackingsettings): the passes. |
| <a id="scenario-start-epoch"></a>`start_epoch` | str | required | Start of the study and epoch of the estimated state (t = 0), UTC: an ISO string such as '2030-01-01T00:00:00' or a datetime. The Earth rotation angle (Greenwich sidereal time) and the Earth's position on its orbit follow from it. |
| <a id="scenario-end-epoch"></a>`end_epoch` | str or None | `None` | End of the study, UTC. INPUT: give this or `duration_days`, not both; it is None afterwards and the end is `scn.end`. `scn.with_end_epoch(...)` changes it. |
| <a id="scenario-duration-days"></a>`duration_days` | float or None | `None` | Length of the study [days] from the start epoch; give this or `end_epoch` (14 days if neither: a placeholder). `scn.with_duration(...)` changes it. |
| <a id="scenario-earth"></a>`earth` | [`EarthSettings`](#earthsettings) | `EarthSettings()` | [`EarthSettings`](#earthsettings). |
| <a id="scenario-events"></a>`events` | tuple of [`EventSettings`](#eventsettings) | `()` | Tuple of [`EventSettings`](#eventsettings). |
| <a id="scenario-links"></a>`links` | tuple of [`LinkSettings`](#linksettings) | `()` | Tuple of [`LinkSettings`](#linksettings) between bodies. |
| <a id="scenario-flyby"></a>`flyby` | [`FlybySettings`](#flybysettings) | `None` | [`FlybySettings`](#flybysettings): patched-conic flyby (dynamics 'kepler'). |
| <a id="scenario-small-body"></a>`small_body` | [`SmallBodySettings`](#smallbodysettings) | `None` | [`SmallBodySettings`](#smallbodysettings): the centre of a proximity scenario (all spacecraft then have dynamics 'proximity', each on its own arc about it; GM and the body's state shared, a Cr per spacecraft). |
| <a id="scenario-chain"></a>`chain` | object | `None` | Internal, set by the interface (`gogo.spec`): the patches of a trajectory that changes its central body (heliocentric arcs and planetocentric hyperbolas); None for every other scenario. |
| <a id="scenario-landmarks"></a>`landmarks` | tuple | `()` | Tuple of [`LandmarkSettings`](#landmarksettings): points on the Moon seen by an onboard camera (lunar orbiters only). |
| <a id="scenario-moon-orientation"></a>`moon_orientation` | MoonOrientationSettings or None | `None` | [`MoonOrientationSettings`](#moonorientationsettings): the Moon's orientation estimated (lunar orbiters with landmarks); None: known. |

## SpacecraftSettings

One body: where it starts, what it does (dynamics), how well its epoch state is known beforehand, and the estimated manoeuvres and random accelerations that act on it. Spacecraft are listed in [`Scenario.spacecraft`](#scenario) and addressed by `name`; none is special.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="spacecraftsettings-dynamics"></a>`dynamics` | str | `'cruise'` | 'cruise': straight line at constant velocity, Earth fixed; 'kepler': heliocentric two-body arc with the Earth on its own orbit; 'geo': Earth orbiter (geocentric two-body orbit); 'proximity': around [`Scenario.small_body`](#scenario), the state relative to it. |
| <a id="spacecraftsettings-cartesian"></a>`cartesian` | tuple or None | `None` | State at the start epoch as (x, y, z, vx, vy, vz) [km, km/s]; give ONE of `cartesian`, `kepler`, `keprad`, with `origin` and `axes`. None until the state is designed. |
| <a id="spacecraftsettings-kepler"></a>`kepler` | tuple or None | `None` | State as Kepler elements (a [km], e, i, Omega, omega, M [deg]) about the `origin` body; radii from its centre. |
| <a id="spacecraftsettings-keprad"></a>`keprad` | tuple or None | `None` | State as (r_perigee [km], r_apogee [km], i, Omega, omega, M [deg]) about the `origin` body: perigee and apogee RADII from its centre (not altitudes). |
| <a id="spacecraftsettings-origin"></a>`origin` | str or None | `None` | The body the state is measured from: 'earth' or 'sun' (see the frame definitions); for dynamics 'proximity' the NAME of the small body. Required with a state. |
| <a id="spacecraftsettings-axes"></a>`axes` | str or None | `None` | The axes of the state: 'equatorial' or 'ecliptic' (J2000 mean; see the frame definitions). Required with a state. |
| <a id="spacecraftsettings-prior-sigma"></a>`prior_sigma` | tuple or None | `None` | Prior form 1 of 3 (give exactly one): (position [km], velocity [km/s]) 1-sigma per axis, isotropic, so the axes do not matter. |
| <a id="spacecraftsettings-prior-elements-sigma"></a>`prior_elements_sigma` | tuple or None | `None` | Prior form 2 of 3: a-priori 1-sigma of the Kepler elements of the epoch state, ordered as `prior_elements_kind`; gives a correlated state prior. Elliptic orbits, dynamics 'geo' or 'kepler'. |
| <a id="spacecraftsettings-prior-elements-kind"></a>`prior_elements_kind` | str | `'classical'` | 'classical' (a [km], e, i, Omega, omega, M [deg]) or 'equinoctial' (a [km], k, h, p, q, lambda [deg]). |
| <a id="spacecraftsettings-prior-covariance"></a>`prior_covariance` | tuple or None | `None` | Prior form 3 of 3: the full 6x6 a-priori covariance of the epoch state [km, km/s], as a tuple of rows, in the axes of the model state: equatorial geocentric for 'cruise' and 'geo', heliocentric ecliptic for 'kepler'. |
| <a id="spacecraftsettings-j2"></a>`j2` | bool | `False` | Earth orbiter: add the Earth's J2 as first-order secular drift of node, perigee and mean anomaly (short-period terms not modelled). |
| <a id="spacecraftsettings-name"></a>`name` | str | `'spacecraft'` | Name of this body, unique in the scenario: how tracking entries, links and results refer to it. |
| <a id="spacecraftsettings-manoeuvres"></a>`manoeuvres` | tuple of [`ManoeuvreSettings`](#manoeuvresettings) | `()` | Tuple of [`ManoeuvreSettings`](#manoeuvresettings) of this body. |
| <a id="spacecraftsettings-accel-noise"></a>`accel_noise` | tuple of [`AccelerationNoiseSettings`](#accelerationnoisesettings) | `()` | Tuple of [`AccelerationNoiseSettings`](#accelerationnoisesettings) of this body. |
| <a id="spacecraftsettings-srp"></a>`srp` | [`SrpSettings`](#srpsettings) | `None` | Proximity: [`SrpSettings`](#srpsettings) (required there). |
| <a id="spacecraftsettings-step-s"></a>`step_s` | float or None | `None` | Proximity: fixed numerical integration step [s] (a designed sequence supplies it); None: from the orbital rate and `step_factor`. |
| <a id="spacecraftsettings-step-factor"></a>`step_factor` | float | `0.02` | Proximity: integration step = orbital rate at closest approach x this [rad], when `step_s` is None. |

## EarthSettings

The Earth's heliocentric orbit and orientation, used for `dynamics = 'kepler'` and for proximity scenarios.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="earthsettings-obliquity-deg"></a>`obliquity_deg` | float | `23.4393` | Obliquity of the ecliptic [deg]: the rotation between the equatorial and the ecliptic axes. Fixed at the J2000 mean obliquity, 84381.448 arcsec (any other value is refused): it defines the ecliptic axes that gogo and its back-ends share. |

## StationSettings

A ground station on the rotating Earth. Referred to by its `name` in tracking entries and events.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="stationsettings-name"></a>`name` | str | required | Name of the station, unique in the scenario: tracking entries and events refer to it. |
| <a id="stationsettings-lat-deg"></a>`lat_deg` | float | required | Geodetic latitude [deg]. |
| <a id="stationsettings-lon-deg"></a>`lon_deg` | float | required | East longitude [deg] (geographic, fixed in BODY:EARTH: the Earth rotation of the scenario environment). |
| <a id="stationsettings-radius-km"></a>`radius_km` | float | `6378.14` | Distance from the Earth centre [km]. |

## TrackingSettings

A schedule of tracking passes of one station on one body (Doppler and/or range), with their noise. One entry makes a pass per day (or per orbit); several entries combine stations, bodies or noise levels.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="trackingsettings-station"></a>`station` | name (of a [`StationSettings`](#stationsettings)) | required | NAME of the station ([`StationSettings.name`](#stationsettings)). Required. |
| <a id="trackingsettings-body"></a>`body` | name (of a [`SpacecraftSettings`](#spacecraftsettings)) | required | NAME of the body tracked ([`SpacecraftSettings.name`](#spacecraftsettings)). Required. |
| <a id="trackingsettings-pass-hours"></a>`pass_hours` | float or None | required | Required. Pass duration [h], centred on the meridian transit (+ `offset_hours`); with an elevation mask the maximum length; None: the whole visible arc. |
| <a id="trackingsettings-offset-hours"></a>`offset_hours` | float | `0` | Shift of the pass centre from the meridian transit [h]. |
| <a id="trackingsettings-elevation-mask-deg"></a>`elevation_mask_deg` | float or None | `None` | Minimum elevation of the nominal body above the horizon [deg]; None: no visibility limit. |
| <a id="trackingsettings-passes-per-orbit"></a>`passes_per_orbit` | int or None | `None` | Earth orbiter: passes scheduled by orbit phase instead of meridian transit: this many per revolution, evenly spaced in mean anomaly. |
| <a id="trackingsettings-orbit-phase-deg"></a>`orbit_phase_deg` | float | `0` | Mean anomaly of the first pass of every orbit [deg] (0 = perigee, 180 = apogee). |
| <a id="trackingsettings-slide-hours"></a>`slide_hours` | float | `0` | A pass may slide by up to this many hours from its nominal time to the best visibility; passes that never clear the mask are dropped. |
| <a id="trackingsettings-missing-passes"></a>`missing_passes` | tuple | `()` | 1-based numbers of passes that are lost (see `Scenario.drop_passes`). |
| <a id="trackingsettings-track-doppler"></a>`track_doppler` | bool | `True` | Make Doppler (range-rate) measurements. |
| <a id="trackingsettings-track-range"></a>`track_range` | bool | `True` | Make range measurements. |
| <a id="trackingsettings-doppler-sigma-kms"></a>`doppler_sigma_kms` | float | required | Required (or a preset). Doppler 1-sigma per sample [km/s] at the reference cadence `sample_s`. |
| <a id="trackingsettings-range-sigma-km"></a>`range_sigma_km` | float | required | Required (or a preset). Range 1-sigma per sample [km] at the reference cadence. |
| <a id="trackingsettings-sample-s"></a>`sample_s` | float | required | Required (or a preset). Reference cadence [s]: the information rate is 1/(sigma^2 sample_s), so halving the cadence at the same sigma halves the information. |
| <a id="trackingsettings-doppler-bias-sigma-kms"></a>`doppler_bias_sigma_kms` | float or None | `1e-10` | 1-sigma of a constant Doppler bias in every pass [km/s], estimated; None: none. |
| <a id="trackingsettings-range-bias-sigma-km"></a>`range_bias_sigma_km` | float or None | `None` | 1-sigma of a constant range bias in every pass [km], estimated; None: none. |
| <a id="trackingsettings-shared-doppler-bias-sigma-kms"></a>`shared_doppler_bias_sigma_kms` | float or None | `None` | 1-sigma of one Doppler bias common to ALL passes of this entry (a station or calibration bias) [km/s], estimated; None: none. |
| <a id="trackingsettings-shared-range-bias-sigma-km"></a>`shared_range_bias_sigma_km` | float or None | `None` | The same for the range [km]. |
| <a id="trackingsettings-shared-bias-every-days"></a>`shared_bias_every_days` | float or None | `None` | The shared biases are independent in every chunk of this many days (a drifting bias); None: one for the whole arc. |
| <a id="trackingsettings-weight-profile"></a>`weight_profile` | tuple or None | `None` | Weight factor inside every pass: values at uniformly spaced knots over the pass, linear in between, e.g. (1, 1, 0, 0, 1, 1) = a dropout. |
| <a id="trackingsettings-pass-profiles"></a>`pass_profiles` | tuple | `()` | ((pass number, profile), ...): overrides `weight_profile` for those passes (1-based). |
| <a id="trackingsettings-elevation-weighting"></a>`elevation_weighting` | bool | `False` | Also scale the weight by sin^2(elevation) of the nominal geometry (noise ~ 1/sin(el)), normalised to 1 at the pass maximum. |
| <a id="trackingsettings-latency-s"></a>`latency_s` | float | `0` | Delay [s] between a measurement and its availability to the orbit determination. Knowledge at time t uses what has arrived by t. Evaluated by the engine; the reference solver (`engine='reference'`) refuses it. |
| <a id="trackingsettings-arrival"></a>`arrival` | str | `'streaming'` | 'streaming': the data of a pass arrive as they are taken, `latency_s` late; 'batch': the whole pass arrives at once, `latency_s` after its end. |
| <a id="trackingsettings-start-days"></a>`start_days` | float | `0` | First day of the tracking range; passes are clipped to [start_days, end_days] (numbers keep counting from the scenario start). |
| <a id="trackingsettings-end-days"></a>`end_days` | float or None | `None` | Last day of the tracking range (None: the scenario end). |

## LinkSettings

Measurements between two bodies (range, range rate, bearing): windows of a given length at a given period.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="linksettings-body-a"></a>`body_a` | name (of a [`SpacecraftSettings`](#spacecraftsettings)) | required | NAME of the first body ([`SpacecraftSettings.name`](#spacecraftsettings)). Required. |
| <a id="linksettings-body-b"></a>`body_b` | name (of a [`SpacecraftSettings`](#spacecraftsettings)) | required | NAME of the second body. Required. |
| <a id="linksettings-period-hours"></a>`period_hours` | float | required | Windows start every this many hours. |
| <a id="linksettings-duration-hours"></a>`duration_hours` | float | required | Window length [h]; >= `period_hours` means continuous. |
| <a id="linksettings-range-sigma-km"></a>`range_sigma_km` | float or None | `None` | Range 1-sigma per sample [km]; None switches the observable off. At least one of the three sigmas is required. |
| <a id="linksettings-rate-sigma-kms"></a>`rate_sigma_kms` | float or None | `None` | Range-rate 1-sigma per sample [km/s]; None: off. |
| <a id="linksettings-angle-sigma-rad"></a>`angle_sigma_rad` | float or None | `None` | Bearing from body_a to body_b, 1-sigma per component per sample [rad]; None: off. |
| <a id="linksettings-range-bias-sigma-km"></a>`range_bias_sigma_km` | float or None | `None` | Constant range bias per window [km], estimated; None: none. |
| <a id="linksettings-rate-bias-sigma-kms"></a>`rate_bias_sigma_kms` | float or None | `None` | Constant range-rate bias per window [km/s], estimated; None: none. |
| <a id="linksettings-angle-bias-sigma-rad"></a>`angle_bias_sigma_rad` | float or None | `None` | Constant bearing bias per window [rad], estimated; None: none. |
| <a id="linksettings-sample-s"></a>`sample_s` | float | `60` | Reference cadence [s] of the sigmas above. |
| <a id="linksettings-start-hours"></a>`start_hours` | float | `0` | Start of the first window, hours after the epoch. |
| <a id="linksettings-missing-passes"></a>`missing_passes` | tuple | `()` | 1-based numbers of windows that are lost. |
| <a id="linksettings-latency-s"></a>`latency_s` | float | `0` | Delay [s] between a measurement and its availability. Evaluated by the engine; the reference solver (`engine='reference'`) refuses it. |
| <a id="linksettings-arrival"></a>`arrival` | str | `'streaming'` | 'streaming' or 'batch' (the whole window arrives `latency_s` after its end), as for [`TrackingSettings`](#trackingsettings). |

## EventSettings

Discrete measurements at points in time (delta-DOR, optical images): not passes. One entry makes a series of them.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="eventsettings-observable"></a>`observable` | str | required | Required. Name of the observable ('delta_dor', 'angles', 'target_angles', or a registered one). |
| <a id="eventsettings-stations"></a>`stations` | names (of [`StationSettings`](#stationsettings)) | required | Required. NAMES of the stations of the measurement (delta-DOR: two); () for an onboard measurement. |
| <a id="eventsettings-body"></a>`body` | str | required | Required. NAME of the body observed ([`SpacecraftSettings.name`](#spacecraftsettings)). |
| <a id="eventsettings-sigma"></a>`sigma` | float | required | Required. 1-sigma of every component in observable units (delta-DOR: seconds; angles: radians). |
| <a id="eventsettings-times-days"></a>`times_days` | tuple | `()` | Explicit epochs, days after the epoch. Give either this or `first_day` with `every_days`. |
| <a id="eventsettings-first-day"></a>`first_day` | float or None | `None` | First day of a regular series. |
| <a id="eventsettings-every-days"></a>`every_days` | float or None | `None` | Spacing of the regular series [days]. |
| <a id="eventsettings-transit-offset-hours"></a>`transit_offset_hours` | float or None | `None` | The event of day k is this many hours after the k-th meridian transit of the first station. |
| <a id="eventsettings-latency-s"></a>`latency_s` | float | `0` | Delay [s] between the event and its availability. Evaluated by the engine; the reference solver (`engine='reference'`) refuses it. |
| <a id="eventsettings-visibility-mask-deg"></a>`visibility_mask_deg` | float or None | `None` | All stations must see the spacecraft above this elevation [deg]: a series moves to the time of best common elevation and is dropped on days without. For observable 'landmark': the minimum elevation of the spacecraft above the landmark's horizon (default 30). |
| <a id="eventsettings-landmark"></a>`landmark` | str or None | `None` | Observable 'landmark': NAME of the landmark seen by the onboard camera ([`Scenario.landmarks`](#scenario)); `stations=()`. |

## ManoeuvreSettings

An impulsive velocity change of a body whose execution error is estimated. Belongs to [`SpacecraftSettings.manoeuvres`](#spacecraftsettings).

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="manoeuvresettings-time-days"></a>`time_days` | float | required | Time of the manoeuvre, days after the epoch (impulsive). |
| <a id="manoeuvresettings-dv-kms"></a>`dv_kms` | tuple | required | Nominal velocity change [km/s] in the axes of `frame`. |
| <a id="manoeuvresettings-error"></a>`error` | [`ExecutionError`](#executionerror) | required | The execution error, an [`ExecutionError`](#executionerror). |
| <a id="manoeuvresettings-frame"></a>`frame` | str | required | Axes of `dv_kms`: 'equatorial' or 'ecliptic' (J2000 mean axes, see the frame definitions; the proximity and flyby designs give ecliptic). |

## ExecutionError

How well a manoeuvre is executed: an isotropic error per axis plus a gain error along the burn. Used by [`ManoeuvreSettings.error`](#manoeuvresettings) and the design helpers.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="executionerror-sigma-kms"></a>`sigma_kms` | float | required | Execution error per axis [km/s] (1e-5 km/s = 1 cm/s). |
| <a id="executionerror-sigma-gain"></a>`sigma_gain` | float | required | Gain error: fraction of \|dv\| along the burn direction (0.0: none). |
| <a id="executionerror-sigma-time-s"></a>`sigma_time_s` | float | `0` | 1-sigma of the execution time [s]: the burn happens early or late, and the change of the state after it is estimated (DBE-P section 12, rule 7). 0: at its time. Evaluated by the engine (in proximity operations too: the impulse is inside didi's cached arc); the reference solver refuses it. |

## AccelerationNoiseSettings

Unmodelled acceleration (solar pressure, outgassing, thruster leakage) as independent piecewise-constant values, estimated. Belongs to [`SpacecraftSettings.accel_noise`](#spacecraftsettings).

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="accelerationnoisesettings-sigma-kms2"></a>`sigma_kms2` | float or tuple | required | Required (or a preset). 1-sigma per axis [km/s^2] (1e-12 km/s^2 = 1 nm/s^2; see the presets); with axes='rtn' one value or three, (R, T, N). |
| <a id="accelerationnoisesettings-interval-hours"></a>`interval_hours` | float | required | Required (or a preset). A new independent value every this many hours. |
| <a id="accelerationnoisesettings-start-days"></a>`start_days` | float | `0` | First interval starts at this day. |
| <a id="accelerationnoisesettings-end-days"></a>`end_days` | float or None | `None` | Last interval ends at this day; None: the scenario end. |
| <a id="accelerationnoisesettings-correlation-hours"></a>`correlation_hours` | float or None | `None` | Correlation time [h] of the acceleration, a first-order Gauss-Markov process: the values of two intervals correlate as exp(-\|dt\|/tau). None: independent intervals. Evaluated by the engine; the reference solver (`engine='reference'`) refuses it. |
| <a id="accelerationnoisesettings-axes"></a>`axes` | str | `'inertial'` | 'inertial' (one sigma on every inertial axis) or 'rtn' (radial, along-track, cross-track of the body's nominal orbit about the centre of its motion, at the middle of each interval; the correlation is per RTN axis). Evaluated by the engine; the reference solver refuses 'rtn'. |

## FlybySettings

A patched-conic planetary flyby of the spacecraft (`dynamics = 'kepler'`): designs the nominal trajectory from the encounter.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="flybysettings-planet"></a>`planet` | str | `'venus'` | 'venus', 'earth' or 'mars'. |
| <a id="flybysettings-encounter-day"></a>`encounter_day` | float | `60` | Day of the closest approach, days after the epoch. |
| <a id="flybysettings-v-inf-kms"></a>`v_inf_kms` | float | `5` | Hyperbolic excess speed [km/s]. |
| <a id="flybysettings-approach-az-deg"></a>`approach_az_deg` | float | `0` | Azimuth of the incoming excess velocity in the planet's orbit plane from the planet's heliocentric velocity [deg] (towards its outward radial direction). |
| <a id="flybysettings-approach-el-deg"></a>`approach_el_deg` | float | `0` | Elevation of the incoming excess velocity out of that plane [deg]. |
| <a id="flybysettings-b-t-km"></a>`b_t_km` | float | `15000` | B-plane aim, T component [km] (T = S x ecliptic north). |
| <a id="flybysettings-b-r-km"></a>`b_r_km` | float | `0` | B-plane aim, R component [km] (R = S x T). |
| <a id="flybysettings-patch-radius-km"></a>`patch_radius_km` | float or None | `None` | Distance from the planet at which the planetocentric arc starts and ends [km]; None: its sphere of influence. |

## SmallBodySettings

A small body (asteroid) with its heliocentric state and uncertainty and its gravity: the centre of a proximity scenario. Referred to by its `name` (as `origin` of the spacecraft state, in links and results).

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="smallbodysettings-name"></a>`name` | str | `'asteroid'` | How links, results and the `origin` of the spacecraft state refer to the body. |
| <a id="smallbodysettings-cartesian"></a>`cartesian` | tuple or None | `None` | Heliocentric state (x, y, z, vx, vy, vz) [km, km/s] at the start epoch; give ONE of `cartesian`, `kepler`, `keprad`, with `axes`. |
| <a id="smallbodysettings-kepler"></a>`kepler` | tuple or None | `None` | Heliocentric Kepler elements (a [km], e, i, Omega, omega, M [deg]). |
| <a id="smallbodysettings-keprad"></a>`keprad` | tuple or None | `None` | Heliocentric (r_perihelion [km], r_aphelion [km], i, Omega, omega, M [deg]): radii from the Sun's centre. |
| <a id="smallbodysettings-origin"></a>`origin` | str | `'sun'` | 'sun' (the only one). |
| <a id="smallbodysettings-axes"></a>`axes` | str or None | `None` | Required: 'ecliptic' or 'equatorial' (J2000 mean). |
| <a id="smallbodysettings-prior-sigma"></a>`prior_sigma` | tuple or None | `None` | (position [km], velocity [km/s]) 1-sigma per axis of the state at the epoch; give ONE of the prior forms. |
| <a id="smallbodysettings-prior-elements-sigma"></a>`prior_elements_sigma` | tuple or None | `None` | 1-sigma of the classical elements (a [km], e, i, Omega, omega, M [deg]); ecliptic axes. |
| <a id="smallbodysettings-prior-covariance"></a>`prior_covariance` | tuple or None | `None` | Full 6x6 covariance of the state [km, km/s]; ecliptic axes. |
| <a id="smallbodysettings-gm-km3s2"></a>`gm_km3s2` | float | required | Required. Gravitational parameter of the body [km^3/s^2], estimated. |
| <a id="smallbodysettings-gm-rel-sigma"></a>`gm_rel_sigma` | float | required | Required. Prior 1-sigma of GM as a fraction of GM; 0 holds it. |

## SrpSettings

Cannonball solar radiation pressure on a proximity spacecraft: reflectivity Cr with its uncertainty, and area-to-mass ratio.

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="srpsettings-cr"></a>`cr` | float | required | Required. Solar-pressure scale factor Cr (cannonball), estimated unless `cr_sigma` is 0. |
| <a id="srpsettings-cr-sigma"></a>`cr_sigma` | float | required | Required. Prior 1-sigma of Cr; 0 holds it. |
| <a id="srpsettings-area-to-mass-m2kg"></a>`area_to_mass_m2kg` | float | required | Required. Area-to-mass ratio of the spacecraft [m^2/kg]. |

## LandmarkSettings

A landmark on the Moon: a point fixed in the Moon's body-fixed axes, seen by an onboard camera (events with observable 'landmark'); its position may be estimated. Belongs to [`Scenario.landmarks`](#scenario).

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="landmarksettings-name"></a>`name` | str | required | Name of the landmark, unique in the scenario: events refer to it. |
| <a id="landmarksettings-lat-deg"></a>`lat_deg` | float | required | Latitude [deg] in the Moon's body-fixed axes (BODY:MOON, the IAU mean-Earth frame). |
| <a id="landmarksettings-lon-deg"></a>`lon_deg` | float | required | East longitude [deg] in the Moon's body-fixed axes. |
| <a id="landmarksettings-radius-km"></a>`radius_km` | float | `1737.4` | Distance from the Moon's centre [km]. |
| <a id="landmarksettings-sigma-km"></a>`sigma_km` | float | `0` | 1-sigma per body-fixed axis of the landmark's position [km], estimated; 0: known. |

## MoonOrientationSettings

The Moon's orientation estimated from landmark data: the 1-sigma of the rotation phase and of the pole direction about their nominal values. [`Scenario.moon_orientation`](#scenario).

| Field | Type | Default | Description |
|---|---|---|---|
| <a id="moonorientationsettings-w0-sigma-deg"></a>`w0_sigma_deg` | float | `0` | 1-sigma [deg] of the constant term of the Moon's prime meridian (its rotation phase, orient:MOON:W0); 0: known. |
| <a id="moonorientationsettings-ra0-sigma-deg"></a>`ra0_sigma_deg` | float | `0` | 1-sigma [deg] of the constant term of the right ascension of the Moon's pole (orient:MOON:ra0); 0: known. |
| <a id="moonorientationsettings-dec0-sigma-deg"></a>`dec0_sigma_deg` | float | `0` | 1-sigma [deg] of the constant term of the declination of the Moon's pole (orient:MOON:dec0); 0: known. |

