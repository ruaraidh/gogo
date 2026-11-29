"""The interface: a scenario written as trajectories, sources and stations (phase 8a).

    from gogo import Scenario, Station, Trajectory, Arc, Kepler, Impulse, AccelNoise, Prior, Pass, Event, Latency
    from gogo.units import days, hours

A scenario names what flies (a `Trajectory` per spacecraft: arcs of dynamics, with the impulses between them), who listens (`Station`) and
what is measured (`Pass`, `Event`). Everything has a name and the names are what the studies refer to. Times and lengths of time are
durations with a unit (`gogo.units`).

How it works today: the scenario is **lowered** to the settings of `gogo.settings` (`Scenario.lowered()`), which the engine, the schedule
code and the analyses read, so the numbers are those of the established engine to the last digit. `from_legacy` goes the other way.
What the settings cannot say (an explicit chain with patches, passes taken from the trajectory itself) arrives in phase 8b.
"""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import datetime
from functools import cached_property
from types import MappingProxyType

from . import epoch as _epoch
from . import settings as S
from .units import DAY, HOUR, Duration, as_duration, check_time, days, hours, resolve_time, seconds

SmallBody = S.SmallBodySettings        # the centre of a proximity trajectory
Srp = S.SrpSettings                    # cannonball solar radiation pressure of a proximity trajectory
Earth = S.EarthSettings
Landmark = S.LandmarkSettings                 # a point on the Moon seen by an onboard camera (G5): name, lat_deg, lon_deg, radius_km, sigma_km
MoonOrientation = S.MoonOrientationSettings   # the Moon's orientation estimated: w0_sigma_deg, ra0_sigma_deg, dec0_sigma_deg

STATION_OBSERVABLES = ("doppler", "range")
LINK_OBSERVABLES = ("range", "range_rate", "angle")


def _parts(observable: str, allowed: tuple, who: str) -> tuple:
    parts = tuple(observable.split("+"))
    bad = [p for p in parts if p not in allowed]
    if bad or len(set(parts)) != len(parts):
        raise ValueError(f"{who}: observable {observable!r} must join distinct names of {list(allowed)} with '+' (e.g. {'+'.join(allowed[:2])!r})")
    return parts


# ---------------------------------------------------------------------------------------------------------------- stations
@dataclass(frozen=True)
class Station:
    """A ground station: its `name` (what passes and events refer to), geodetic latitude and east longitude [deg]."""
    name: str
    lat_deg: float
    lon_deg: float
    radius_km: float = 6378.137

    def lower(self) -> S.StationSettings:
        return S.StationSettings(self.name, self.lat_deg, self.lon_deg, self.radius_km)


# ---------------------------------------------------------------------------------------------------------------- the prior
@dataclass(frozen=True, kw_only=True)
class Prior:
    """What is known about the state at the start epoch, in ONE of three forms: `position_km` and `velocity_kms` (1-sigma per axis);
    `elements_sigma` (1-sigma of the Kepler elements, in the order of `elements_kind`: 'classical' or 'equinoctial'); or the full
    6 x 6 `covariance` [km, km/s]."""
    position_km: float | None = None
    velocity_kms: float | None = None
    elements_sigma: tuple | None = None
    elements_kind: str = "classical"
    covariance: tuple | None = None

    def __post_init__(self):
        isotropic = self.position_km is not None or self.velocity_kms is not None
        if isotropic and (self.position_km is None or self.velocity_kms is None):
            raise ValueError("an isotropic prior needs both `position_km` and `velocity_kms`")
        forms = [isotropic, self.elements_sigma is not None, self.covariance is not None]
        if sum(forms) != 1:
            raise ValueError("give exactly one form of the prior: `position_km` with `velocity_kms`, or `elements_sigma`, or `covariance`")

    def lower(self) -> dict:
        if self.elements_sigma is not None:
            return dict(prior_elements_sigma=self.elements_sigma, prior_elements_kind=self.elements_kind)
        if self.covariance is not None:
            return dict(prior_covariance=self.covariance)
        return dict(prior_sigma=(self.position_km, self.velocity_kms))


# ---------------------------------------------------------------------------------------------------------------- dynamics
@dataclass(frozen=True, kw_only=True)
class _Dynamics:
    """The state at the start (the first arc only): ONE of `cartesian` (x, y, z, vx, vy, vz [km, km/s]), `kepler` (a [km], e, i, Omega, omega,
    M [deg]) or `keprad` (r_perigee, r_apogee [km], i, Omega, omega, M [deg]), in the `axes` ('equatorial' | 'ecliptic', J2000 mean)."""
    cartesian: tuple | None = None
    kepler: tuple | None = None
    keprad: tuple | None = None
    axes: str | None = None

    def state_fields(self) -> dict:
        return {k: getattr(self, k) for k in S.STATE_FORMS if getattr(self, k) is not None}

    @property
    def has_state(self) -> bool:
        return bool(self.state_fields())

    def __post_init__(self):
        given = self.state_fields()
        if len(given) > 1:
            raise ValueError(f"give one state form, not {' and '.join(given)}")
        for k, v in given.items():
            if len(v) != 6:
                raise ValueError(f"`{k}` needs 6 numbers: {S.STATE_FORM_DOCS[k]}")

    def same_motion(self, other) -> bool:
        return type(self) is type(other)


@dataclass(frozen=True, kw_only=True)
class Cruise(_Dynamics):
    """Constant velocity relative to a fixed Earth. The state is measured from `origin` ('earth' | 'sun')."""
    origin: str | None = None


@dataclass(frozen=True, kw_only=True)
class Kepler(_Dynamics):
    """Two-body motion about `central` ('sun': a heliocentric arc; 'earth': an Earth orbiter, with `j2=True` for the secular drift of the
    node, the perigee and the mean anomaly; 'moon': a lunar orbiter, tracked from the Earth, the Moon's motion from the scenario environment).
    The state is measured from `origin` ('earth' | 'sun' | 'moon'; default: `central`)."""
    central: str
    origin: str | None = None
    j2: bool = False

    def __post_init__(self):
        _Dynamics.__post_init__(self)
        if self.central not in ("sun", "earth", "moon"):
            raise ValueError(f"unknown central body {self.central!r}; available: 'sun', 'earth', 'moon'")
        if self.j2 and self.central != "earth":
            raise ValueError("`j2` is an option of an Earth orbiter (central='earth')")

    def same_motion(self, other) -> bool:
        return isinstance(other, Kepler) and (self.central, self.j2) == (other.central, other.j2)


@dataclass(frozen=True, kw_only=True)
class Planetocentric(_Dynamics):
    """Two-body motion about the planet `planet` ('venus' | 'mars' | 'earth') on its heliocentric orbit: the arc of a flyby between two patches. It has
    no state of its own (it continues the arc before the patch). The planet's motion is DE440's (the scenario environment)."""
    planet: str

    def __post_init__(self):
        _Dynamics.__post_init__(self)
        if self.has_state:
            raise ValueError("a Planetocentric arc continues the motion of the arc before the patch: it has no state")
        if self.planet not in S.PLANETS:
            raise ValueError(f"unknown planet {self.planet!r}; available: {', '.join(S.PLANETS)}")

    def same_motion(self, other) -> bool:
        return isinstance(other, Planetocentric) and self.planet == other.planet


@dataclass(frozen=True, kw_only=True)
class Proximity(_Dynamics):
    """Motion relative to a small body: point-mass gravity of `small_body` and cannonball solar radiation pressure (`srp`). The state is
    relative to the small body (its name is the origin). `step`: fixed integration step (default: from the orbital rate at closest approach,
    `step_factor` radians of orbital motion per step)."""
    small_body: SmallBody
    srp: Srp
    step: Duration | None = None
    step_factor: float = 0.02

    def __post_init__(self):
        _Dynamics.__post_init__(self)
        if self.step is not None:
            as_duration(self.step, "`step`")

    def same_motion(self, other) -> bool:
        return isinstance(other, Proximity) and (self.small_body, self.srp, self.step, self.step_factor) == (other.small_body, other.srp, other.step, other.step_factor)


# ---------------------------------------------------------------------------------------------------------------- the elements of a trajectory
@dataclass(frozen=True)
class Arc:
    """A stretch of motion: `dynamics` (`Cruise`, `Kepler` or `Proximity`) from the previous boundary to the next one (the start, an
    `Impulse`, the end of the scenario). The first arc carries the state; the others continue it."""
    name: str
    dynamics: object

    def __post_init__(self):
        if not isinstance(self.dynamics, (Cruise, Kepler, Proximity, Planetocentric)):
            raise ValueError(f"arc {self.name!r}: the dynamics is Cruise(...), Kepler(...), Proximity(...) or Planetocentric(...), not {self.dynamics!r}")


@dataclass(frozen=True)
class Impulse:
    """An impulsive velocity change `dv_kms` [km/s] in `axes` ('equatorial' | 'ecliptic'), at the time `at`, whose execution error is
    ESTIMATED: the data after it must recover `error_kms` per axis [km/s] and `gain_error` (a fraction of |dv|) along the burn, and with
    `time_error` (a `Duration`, 1-sigma) the error of the time at which it happens (the burn early or late)."""
    name: str
    _: KW_ONLY
    at: object
    dv_kms: tuple
    error_kms: float
    axes: str
    gain_error: float = 0.0
    time_error: Duration | None = None

    def __post_init__(self):
        check_time(self.at, f"impulse {self.name!r}: `at`")
        if self.time_error is not None:
            as_duration(self.time_error, f"impulse {self.name!r}: `time_error`")
        if len(self.dv_kms) != 3:
            raise ValueError(f"impulse {self.name!r}: `dv_kms` is (x, y, z) [km/s]")
        if self.axes not in ("equatorial", "ecliptic"):
            raise ValueError(f"impulse {self.name!r}: `axes` is 'equatorial' or 'ecliptic', not {self.axes!r}")


@dataclass(frozen=True)
class Patch:
    """The change of the central body between two arcs, at the time `at`: from a heliocentric `Kepler(central="sun")` arc to a `Planetocentric` one
    (entering the sphere of influence) or back. The position and velocity are continuous: the planet's heliocentric state is added or removed.
    The time of the patch is fixed (the nominal one); the spacecraft must be on a hyperbola about the planet at an entry patch."""
    name: str
    _: KW_ONLY
    at: object

    def __post_init__(self):
        check_time(self.at, f"patch {self.name!r}: `at`")


@dataclass(frozen=True, kw_only=True)
class Flyby:
    """A gravity-assist flyby of `planet` ('venus' | 'mars' | 'earth') as a patched conic, DESIGNED from the encounter: the periapsis at the
    time `encounter`, the incoming excess speed `v_inf_kms`, its direction (`approach_az_deg` in the planet's orbit plane from its heliocentric
    velocity, towards its outward radial direction; `approach_el_deg` out of that plane) and the B-plane aim (`b_t_km`, `b_r_km`). The planetocentric arc
    runs between the two points `patch_radius_km` from the planet (default: its sphere of influence). The state at the start
    follows from the design, so a flyby trajectory has no state of its own. The planet's motion is DE440's (the scenario environment)."""
    planet: str
    encounter: object
    v_inf_kms: float
    b_t_km: float
    b_r_km: float = 0.0
    approach_az_deg: float = 0.0
    approach_el_deg: float = 0.0
    patch_radius_km: float | None = None

    def __post_init__(self):
        check_time(self.encounter, "`encounter`")
        if self.planet not in S.PLANETS:
            raise ValueError(f"unknown planet {self.planet!r}; available: {', '.join(S.PLANETS)}")


@dataclass(frozen=True, kw_only=True)
class AccelNoise:
    """Unmodelled acceleration (solar radiation pressure, outgassing, leakage) as a random acceleration per axis, independent in every
    interval of length `interval`, estimated as a velocity change at the middle of the interval. `sigma_kms2`: 1-sigma per axis [km/s^2].
    `axes`: 'inertial' (default: the same sigma on every inertial axis) or 'rtn' (the radial, along-track and cross-track axes of the
    spacecraft's nominal orbit about the centre of its motion, at the middle of each interval); with 'rtn', `sigma_kms2` may be three values
    (R, T, N). `correlation`: correlation time of a first-order Gauss-Markov process (default: independent intervals; per axis). `start`, `end`:
    the span (default: the whole scenario). Every interval adds 3 parameters: keep their number moderate. `AccelNoise.preset("deep_space", ...)`
    starts from a named preset."""
    sigma_kms2: float | tuple
    interval: Duration
    correlation: Duration | None = None
    start: object = None
    end: object = None
    axes: str = "inertial"

    def __post_init__(self):
        as_duration(self.interval, "`interval`")
        if self.correlation is not None:
            if as_duration(self.correlation, "`correlation`").s <= 0:
                raise ValueError("`correlation` must be positive (None: independent intervals)")
        for k in ("start", "end"):
            if getattr(self, k) is not None:
                check_time(getattr(self, k), f"`{k}`")

    @classmethod
    def preset(cls, name: str, **overrides) -> "AccelNoise":
        """Acceleration noise from a named preset (`gogo.settings.ACCEL_NOISE_PRESETS`), with any field overridden."""
        f = S._preset_fields(S.ACCEL_NOISE_PRESETS, "accel_noise", name)
        return cls(**{**dict(sigma_kms2=f["sigma_kms2"], interval=hours(f["interval_hours"])), **overrides})


@dataclass(frozen=True, init=False)
class Trajectory:
    """What a spacecraft does: its `elements` in time order, the `prior` knowledge of its state at the start and the random accelerations
    `noise` it suffers.

    Either arcs with the impulses between them, `Trajectory(Arc(...), Impulse(...), Arc(...), prior=...)`, or a designed flyby with its
    manoeuvres, `Trajectory(Flyby(...), Impulse(...), prior=...)`. Every arc and impulse has a name, unique in the trajectory."""
    elements: tuple
    prior: Prior
    noise: tuple

    def __init__(self, *elements, prior: Prior | None = None, noise=()):
        if not isinstance(prior, Prior):
            raise ValueError("`prior=Prior(...)` is required: what is known of the state at the start")
        if isinstance(noise, AccelNoise):
            noise = (noise,)
        if not all(isinstance(n, AccelNoise) for n in noise):
            raise ValueError("`noise` is an AccelNoise or a tuple of them")
        els = tuple(elements)
        if not els:
            raise ValueError("a trajectory needs elements: Trajectory(Arc(...), ...) or Trajectory(Flyby(...), ...)")
        names = [e.name for e in els if isinstance(e, (Arc, Impulse, Patch))]
        if len(set(names)) != len(names):
            raise ValueError(f"names of arcs and impulses must be unique, got {names}")
        if isinstance(els[0], Flyby):
            bad = [e for e in els[1:] if not isinstance(e, Impulse)]
            if bad:
                raise ValueError("after a Flyby only Impulse elements follow (the flyby is the whole motion)")
        else:
            kinds = ["arc" if isinstance(e, Arc) else "impulse" if isinstance(e, Impulse) else "patch" if isinstance(e, Patch) else type(e).__name__ for e in els]
            expected = ["arc" if k % 2 == 0 else "boundary" for k in range(len(els))]
            if [("boundary" if k in ("impulse", "patch") else k) for k in kinds] != expected or kinds[-1] != "arc":
                raise ValueError("a trajectory is arcs with impulses or patches between them, starting and ending with an Arc: Arc, Impulse, Arc, ...; "
                                 f"got {', '.join(kinds)}")
            first = els[0].dynamics
            if not first.has_state or isinstance(first, Planetocentric):
                raise ValueError(f"the first arc {els[0].name!r} carries the state: give `cartesian`, `kepler` or `keprad` with `axes` "
                                 "(a Planetocentric arc continues one that came before)")
            for k in range(2, len(els), 2):
                a, before = els[k], els[k - 2]
                if a.dynamics.has_state:
                    raise ValueError(f"arc {a.name!r} continues the motion: its state follows from the arc before (remove the state)")
                b = els[k - 1]
                if isinstance(b, Impulse):
                    if not before.dynamics.same_motion(a.dynamics):
                        raise ValueError(f"impulse {b.name!r} lies between arcs of different motion ({before.name!r} and {a.name!r}): an impulse changes the velocity, "
                                         "the central body changes at a Patch")
                else:
                    sun = [isinstance(x.dynamics, Kepler) and x.dynamics.central == "sun" and x.dynamics.origin in (None, "sun") for x in (before, a)]
                    planetary = [isinstance(x.dynamics, Planetocentric) for x in (before, a)]
                    arrival = sun[0] and isinstance(a.dynamics, Proximity)
                    if not ((sun[0] and planetary[1]) or (planetary[0] and sun[1]) or arrival):
                        raise ValueError(f"patch {b.name!r} joins a heliocentric arc, Kepler(central='sun'), and a Planetocentric one (either way), "
                                         f"or arrives at a small body (a Proximity arc after the heliocentric one); got {before.name!r} and {a.name!r}")
            if any(isinstance(e, Patch) for e in els) and not (isinstance(first, Kepler) and first.central == "sun"):
                raise ValueError("a trajectory with patches starts on a heliocentric arc: Kepler(central='sun', ...)")
            arrivals = [e for k, e in enumerate(els) if isinstance(e, Patch) and isinstance(els[k + 1].dynamics, Proximity)]
            if arrivals:
                if len(arrivals) > 1 or sum(isinstance(e, Patch) for e in els) > 1:
                    raise ValueError(f"a trajectory arrives at a small body once, with one Patch: {arrivals[0].name!r}; a flyby and an arrival cannot be combined yet")
                if any(isinstance(e, Arc) and isinstance(e.dynamics, Kepler) and e.dynamics.central != "sun" for e in els):
                    raise ValueError("the cruise before an arrival at a small body is heliocentric: Kepler(central='sun')")
            if not any(isinstance(e, Patch) for e in els):
                for a in els[2::2]:
                    if not first.same_motion(a.dynamics):
                        raise ValueError(f"arc {a.name!r} changes the dynamics: the change of motion is a Patch (heliocentric <-> Planetocentric)")
        object.__setattr__(self, "elements", els)
        object.__setattr__(self, "prior", prior)
        object.__setattr__(self, "noise", tuple(noise))

    @property
    def arcs(self) -> tuple:
        """Names of the arcs, in order (a flyby: the three arcs of the patched conic)."""
        if isinstance(self.elements[0], Flyby):
            return ("heliocentric_in", "planetocentric", "heliocentric_out")
        return tuple(e.name for e in self.elements if isinstance(e, Arc))

    @property
    def impulses(self) -> tuple:
        return tuple(e for e in self.elements if isinstance(e, Impulse))

    @property
    def patches(self) -> tuple:
        return tuple(e for e in self.elements if isinstance(e, Patch))

    @property
    def flyby(self) -> "Flyby | None":
        return self.elements[0] if isinstance(self.elements[0], Flyby) else None


# ---------------------------------------------------------------------------------------------------------------- sources
@dataclass(frozen=True)
class Latency:
    """How late the data arrive: `delay` after the measurement. `mode`: 'streaming' (data arrive as taken, `delay` late) or 'batch' (the
    whole pass arrives at once, `delay` after its end; for an event there is no difference)."""
    delay: Duration = seconds(0.0)
    mode: str = "streaming"

    def __post_init__(self):
        as_duration(self.delay, "`delay`")
        if self.delay.s < 0:
            raise ValueError("a latency cannot be negative")
        if self.mode not in S.ARRIVALS:
            raise ValueError(f"mode must be one of {S.ARRIVALS}, not {self.mode!r}")


@dataclass(frozen=True, kw_only=True)
class Pass:
    """Measurements over windows: the passes of a ground `station` (`observable` 'doppler', 'range' or 'doppler+range'; one pass per meridian
    transit of the body) or, with `between=(a, b)`, the windows of a link between two bodies (`observable` joins 'range', 'range_rate',
    'angle'; a window of `length` every `every` from `start`). `body`: the body measured from the station (default: the only trajectory).

    A station pass is a pass of `length` (None: the whole visible arc) at `offset` from the transit, or `passes_per_orbit` per revolution of an Earth orbiter
    (`orbit_phase_deg`), each allowed to `slide` to the best visibility, within the `elevation_mask_deg`. Noise: per-sample 1-sigma at the
    cadence `sample` (`doppler_sigma_kms`, `range_sigma_km`; `rate_sigma_kms`, `angle_sigma_rad` of a link), biases per pass
    (`*_bias_*`) or shared by all the passes (`shared_*`, independent in chunks of `shared_bias_every`). `missing`: 1-based numbers of lost passes.
    `weight_profile`, `pass_profiles`, `elevation_weighting`: weight shaping inside the pass. Start from a preset with `Pass.preset("deep_space", ...)`."""
    name: str
    observable: str
    station: str | None = None
    between: tuple | None = None
    body: str | None = None
    length: Duration | None = None
    offset: Duration = seconds(0.0)
    every: Duration | None = None
    start: Duration | str | datetime = seconds(0.0)
    end: Duration | str | datetime | None = None
    elevation_mask_deg: float | None = None
    passes_per_orbit: int | None = None
    orbit_phase_deg: float = 0.0
    slide: Duration = seconds(0.0)
    missing: tuple = ()
    doppler_sigma_kms: float | None = None
    range_sigma_km: float | None = None
    rate_sigma_kms: float | None = None
    angle_sigma_rad: float | None = None
    sample: Duration | None = None
    doppler_bias_sigma_kms: float | None = 1e-10
    range_bias_sigma_km: float | None = None
    rate_bias_sigma_kms: float | None = None
    angle_bias_sigma_rad: float | None = None
    shared_doppler_bias_sigma_kms: float | None = None
    shared_range_bias_sigma_km: float | None = None
    shared_bias_every: Duration | None = None
    weight_profile: tuple | None = None
    pass_profiles: tuple = ()
    elevation_weighting: bool = False
    latency: Latency = Latency()

    def __post_init__(self):
        if (self.station is None) == (self.between is None):
            raise ValueError(f"pass {self.name!r}: give the `station` of a ground pass or `between=(a, b)` for a link, not both and not neither")
        for k in ("length", "every", "sample", "shared_bias_every"):
            if getattr(self, k) is not None:
                as_duration(getattr(self, k), f"pass {self.name!r}: `{k}`")
        for k in ("offset", "slide"):
            as_duration(getattr(self, k), f"pass {self.name!r}: `{k}`")
        check_time(self.start, f"pass {self.name!r}: `start`")
        if self.end is not None:
            check_time(self.end, f"pass {self.name!r}: `end`")
        if self.station is not None:
            parts = _parts(self.observable, STATION_OBSERVABLES, f"pass {self.name!r}")
            if self.sample is None:
                raise ValueError(f"pass {self.name!r}: `sample` (the cadence of the noise values) is required; a preset supplies it")
            for p, f in (("doppler", "doppler_sigma_kms"), ("range", "range_sigma_km")):
                if p in parts and getattr(self, f) is None:
                    raise ValueError(f"pass {self.name!r}: measuring {p} needs `{f}`; a preset supplies it")
            if self.every is not None:
                raise ValueError(f"pass {self.name!r}: a ground pass follows the transits of the body, `every` is for links (`between=`)")
        else:
            parts = _parts(self.observable, LINK_OBSERVABLES, f"pass {self.name!r}")
            if len(self.between) != 2:
                raise ValueError(f"pass {self.name!r}: `between` is the names of two bodies")
            if self.every is None or self.length is None:
                raise ValueError(f"pass {self.name!r}: a link needs `every` (the period of its windows) and `length`")
            for p, f in (("range", "range_sigma_km"), ("range_rate", "rate_sigma_kms"), ("angle", "angle_sigma_rad")):
                if p in parts and getattr(self, f) is None:
                    raise ValueError(f"pass {self.name!r}: measuring {p} needs `{f}`")
        if not isinstance(self.latency, Latency):
            raise ValueError(f"pass {self.name!r}: `latency` is Latency(delay, mode)")

    @classmethod
    def preset(cls, preset: str, **fields) -> "Pass":
        """A ground pass with the noise of a named preset (`gogo.settings.TRACKING_PRESETS`: 'ground_earth_orbit', 'deep_space'), any field overridden."""
        f = S._preset_fields(S.TRACKING_PRESETS, "tracking", preset)
        base = dict(doppler_sigma_kms=f["doppler_sigma_kms"], range_sigma_km=f["range_sigma_km"], sample=seconds(f["sample_s"]),
                    doppler_bias_sigma_kms=f["doppler_bias_sigma_kms"], range_bias_sigma_km=f["range_bias_sigma_km"])
        return cls(**{**base, **fields})


@dataclass(frozen=True, kw_only=True)
class Event:
    """Discrete measurements (delta-DOR sessions, optical images): `observable` ('delta_dor', 'angles', ...) by the `stations` of the
    measurement (two for delta-DOR; none for an onboard measurement) of `body` (default: the only trajectory), with 1-sigma `sigma` per component
    in observable units (delta-DOR: seconds; angles: radians). When: explicit `times`, or a series `first`, `first + every`, ...; with
    `transit_offset` the event of day k is that long after the k-th transit of `stations[0]`. `visibility_mask_deg`: every station must
    see the body above it. Observable 'landmark' (lunar orbiters): the direction from the spacecraft to `landmark` (the name of one of
    `Scenario.landmarks`), `stations=()`; an observation is kept when the spacecraft is `visibility_mask_deg` (default 30) above its horizon."""
    name: str
    observable: str
    stations: tuple
    sigma: float
    body: str | None = None
    times: tuple = ()
    first: Duration | None = None
    every: Duration | None = None
    transit_offset: Duration | None = None
    visibility_mask_deg: float | None = None
    latency: Latency = Latency()
    landmark: str | None = None

    def __post_init__(self):
        for t in self.times:
            check_time(t, f"event {self.name!r}: a time of `times`")
        for k in ("first", "every", "transit_offset"):
            if getattr(self, k) is not None:
                as_duration(getattr(self, k), f"event {self.name!r}: `{k}`")
        if bool(self.times) == (self.first is not None):
            raise ValueError(f"event {self.name!r}: give the time of the events: either `times=(...)` or `first=` with `every=` (not both)")
        if self.first is not None and self.every is None:
            raise ValueError(f"event {self.name!r}: `first` needs `every` (the spacing of the series)")
        if self.latency.mode != "streaming":
            raise ValueError(f"event {self.name!r}: an event is a point in time, its latency has no 'batch' mode")


# ---------------------------------------------------------------------------------------------------------------- the scenario
def _lower_trajectory(name: str, traj: Trajectory, start: str, t_end: float):
    """(SpacecraftSettings, SmallBodySettings | None, FlybySettings | None, Patches | None) of one trajectory."""
    imps = traj.impulses
    times = [resolve_time(i.at, start, f"impulse {i.name!r}") for i in imps]
    flyby = traj.flyby
    if flyby is None:
        bounds = [e for e in traj.elements if isinstance(e, (Impulse, Patch))]
        bt = [resolve_time(e.at, start, f"{type(e).__name__.lower()} {e.name!r}") for e in bounds]
        for k in range(1, len(bt)):
            if not bt[k] > bt[k - 1]:
                raise ValueError(f"{bounds[k].name!r} must come after {bounds[k - 1].name!r}: the elements of a trajectory are in time order")
    for pt in traj.patches:
        t = resolve_time(pt.at, start, f"patch {pt.name!r}")
        if not 0.0 < t < t_end:
            raise ValueError(f"patch {pt.name!r} of {name!r} is outside the scenario (0 to {t_end / DAY:g} days after the start)")
    for i, t in zip(imps, times):
        if not 0.0 < t < t_end:
            raise ValueError(f"impulse {i.name!r} of {name!r} is outside the scenario (0 to {t_end / DAY:g} days after the start)")
    man = tuple(S.ManoeuvreSettings(time_days=t / DAY, dv_kms=tuple(i.dv_kms), frame=i.axes,
                                    error=S.ExecutionError(i.error_kms, i.gain_error, 0.0 if i.time_error is None else i.time_error.s))
                for i, t in zip(imps, times))
    noise = tuple(S.AccelerationNoiseSettings(
        sigma_kms2=n.sigma_kms2, interval_hours=n.interval.hours,
        start_days=0.0 if n.start is None else resolve_time(n.start, start, "noise `start`") / DAY,
        end_days=None if n.end is None else resolve_time(n.end, start, "noise `end`") / DAY,
        correlation_hours=None if n.correlation is None else n.correlation.hours, axes=n.axes) for n in traj.noise)
    kw = dict(name=name, manoeuvres=man, accel_noise=noise, **traj.prior.lower())
    if flyby is not None:
        fl = S.FlybySettings(planet=flyby.planet, encounter_day=resolve_time(flyby.encounter, start, "`encounter`") / DAY, v_inf_kms=flyby.v_inf_kms,
                             approach_az_deg=flyby.approach_az_deg, approach_el_deg=flyby.approach_el_deg, b_t_km=flyby.b_t_km, b_r_km=flyby.b_r_km,
                             patch_radius_km=flyby.patch_radius_km)
        return S.SpacecraftSettings(dynamics="kepler", **kw), None, fl, None
    dyn = traj.elements[0].dynamics
    kw.update(dyn.state_fields(), axes=dyn.axes)
    small = None
    if isinstance(dyn, Cruise):
        kw.update(dynamics="cruise", origin=dyn.origin)
    elif isinstance(dyn, Kepler):
        kw.update(dynamics={"sun": "kepler", "earth": "geo", "moon": "lunar"}[dyn.central], origin=dyn.origin or dyn.central, j2=dyn.j2)
    else:
        kw.update(dynamics="proximity", origin=dyn.small_body.name, srp=dyn.srp, step_s=None if dyn.step is None else dyn.step.s, step_factor=dyn.step_factor)
        small = dyn.small_body
    chain = None
    arrival = [k for k, e in enumerate(traj.elements) if isinstance(e, Patch) and isinstance(traj.elements[k + 1].dynamics, Proximity)]
    if arrival:                                                      # the arrival at a small body: a heliocentric cruise, then proximity operations
        from .core.compile import Handover
        prox = traj.elements[arrival[0] + 1].dynamics
        kw.update(srp=prox.srp, step_s=None if prox.step is None else prox.step.s, step_factor=prox.step_factor)
        small = prox.small_body
        chain = Handover(resolve_time(traj.elements[arrival[0]].at, start, f"patch {traj.elements[arrival[0]].name!r}"))
    elif traj.patches:
        from .core.compile import Patches
        els = traj.elements
        pn, pt, pl, into = [], [], [], []
        for k in range(1, len(els), 2):
            if isinstance(els[k], Patch):
                before, after = els[k - 1].dynamics, els[k + 1].dynamics
                ent = isinstance(after, Planetocentric)
                planetary = after if ent else before
                pn.append(els[k].name)
                pt.append(resolve_time(els[k].at, start, f"patch {els[k].name!r}"))
                pl.append(planetary.planet)
                into.append(ent)
        chain = Patches(tuple(pn), tuple(pt), tuple(pl), tuple(into))
    return S.SpacecraftSettings(**kw), small, None, chain


def _lower_pass(p: Pass, body: str | None, start_epoch: str, duration_s: float):
    a = resolve_time(p.start, start_epoch, f"pass {p.name!r}: `start`")
    b = None if p.end is None else resolve_time(p.end, start_epoch, f"pass {p.name!r}: `end`")
    if a < 0 or (b is not None and b <= a) or a >= duration_s or (b is not None and b > duration_s + 1e-6):
        raise ValueError(f"pass {p.name!r}: the range start={a / DAY:g} d, end={'scenario end' if b is None else format(b / DAY, 'g') + ' d'} must lie inside the scenario (0 to {duration_s / DAY:g} d) with start < end")
    if p.station is not None:
        parts = p.observable.split("+")
        return S.TrackingSettings(
            station=p.station, body=body, pass_hours=None if p.length is None else p.length.hours, offset_hours=p.offset.hours,
            elevation_mask_deg=p.elevation_mask_deg, passes_per_orbit=p.passes_per_orbit, orbit_phase_deg=p.orbit_phase_deg, slide_hours=p.slide.hours,
            start_days=a / DAY, end_days=None if b is None else b / DAY,
            missing_passes=tuple(p.missing), track_doppler="doppler" in parts, track_range="range" in parts,
            doppler_sigma_kms=1.0 if p.doppler_sigma_kms is None else p.doppler_sigma_kms,      # an unmeasured part carries a placeholder sigma
            range_sigma_km=1.0 if p.range_sigma_km is None else p.range_sigma_km, sample_s=p.sample.s,
            doppler_bias_sigma_kms=p.doppler_bias_sigma_kms, range_bias_sigma_km=p.range_bias_sigma_km,
            shared_doppler_bias_sigma_kms=p.shared_doppler_bias_sigma_kms, shared_range_bias_sigma_km=p.shared_range_bias_sigma_km,
            shared_bias_every_days=None if p.shared_bias_every is None else p.shared_bias_every.days,
            weight_profile=p.weight_profile, pass_profiles=tuple(p.pass_profiles), elevation_weighting=p.elevation_weighting,
            latency_s=p.latency.delay.s, arrival=p.latency.mode)
    parts = p.observable.split("+")
    return S.LinkSettings(
        p.between[0], p.between[1], period_hours=p.every.hours, duration_hours=p.length.hours,
        range_sigma_km=p.range_sigma_km if "range" in parts else None, rate_sigma_kms=p.rate_sigma_kms if "range_rate" in parts else None,
        angle_sigma_rad=p.angle_sigma_rad if "angle" in parts else None, range_bias_sigma_km=p.range_bias_sigma_km,
        rate_bias_sigma_kms=p.rate_bias_sigma_kms, angle_bias_sigma_rad=p.angle_bias_sigma_rad,
        sample_s=60.0 if p.sample is None else p.sample.s, start_hours=a / HOUR, missing_passes=tuple(p.missing),
        latency_s=p.latency.delay.s, arrival=p.latency.mode)


def _lower_event(e: Event, body: str, start: str):
    return S.EventSettings(
        observable=e.observable, stations=tuple(e.stations), body=body, sigma=e.sigma,
        times_days=tuple(resolve_time(t, start, f"event {e.name!r}: time") / DAY for t in e.times),
        first_day=None if e.first is None else e.first.days, every_days=None if e.every is None else e.every.days,
        transit_offset_hours=None if e.transit_offset is None else e.transit_offset.hours, latency_s=e.latency.delay.s,
        visibility_mask_deg=e.visibility_mask_deg, landmark=e.landmark)


@dataclass(frozen=True, kw_only=True)
class Scenario:
    """A study: `trajectories` ({name: Trajectory}, one per spacecraft), `stations`, `sources` (`Pass` and `Event`), from `start` (UTC epoch,
    ISO string or datetime) for `duration` (or until `end`). `earth`: the Earth's obliquity (J2000 mean). For a lunar orbiter, `landmarks`
    (`Landmark`, points on the Moon seen by an onboard camera) and `moon_orientation` (`MoonOrientation`, the Moon's orientation estimated).

    The scenario is immutable: `dataclasses.replace(scn, ...)` and the methods `drop` and `degrade` make modified copies. Everything is named:
    a source refers to its station and body by name, and the studies refer to a source by its name."""
    trajectories: dict
    stations: tuple
    sources: tuple = ()
    start: object
    duration: Duration | None = None
    end: object = None
    earth: S.EarthSettings = field(default_factory=S.EarthSettings)
    landmarks: tuple = ()
    moon_orientation: S.MoonOrientationSettings | None = None

    def __post_init__(self):
        tr = dict(self.trajectories)
        if not tr or not all(isinstance(k, str) and isinstance(v, Trajectory) for k, v in tr.items()):
            raise ValueError("`trajectories` is {name: Trajectory(...)}, one per spacecraft, e.g. trajectories={'probe': traj}")
        start = _epoch.format_epoch(self.start)
        if self.duration is not None:
            as_duration(self.duration, "`duration`")
        if self.end is not None and self.duration is not None:
            if abs(_epoch.days_between(start, self.end) - self.duration.days) > 1e-6:
                raise ValueError(f"`end` ({self.end}) and `duration` ({self.duration!r}) disagree: give only one of them")
        if self.end is not None:
            dur = days(_epoch.days_between(start, self.end))
        elif self.duration is None:
            raise ValueError("the length of the scenario is missing: give `duration=` (e.g. days(70)) or `end=`")
        else:
            dur = self.duration
        if not dur.s > 0:
            raise ValueError(f"the scenario must end after it starts (start {start}, length {dur!r})")
        object.__setattr__(self, "trajectories", MappingProxyType(tr))
        object.__setattr__(self, "stations", tuple(self.stations))
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "duration", dur)
        object.__setattr__(self, "end", None)
        self._check_names()
        self.lowered()                                   # the settings are checked at construction

    @property
    def end_epoch(self) -> str:
        return _epoch.add_days(self.start, self.duration.days)

    def _check_names(self):
        bodies, stations = list(self.trajectories), [s.name for s in self.stations]
        small = sorted({e.dynamics.small_body.name for t in self.trajectories.values() for e in t.elements
                        if isinstance(e, Arc) and isinstance(e.dynamics, Proximity)})
        if len(set(stations)) != len(stations):
            raise ValueError(f"station names must be unique, got {stations}")
        names = [s.name for s in self.sources]
        if len(set(names)) != len(names):
            raise ValueError(f"source names must be unique, got {names}")
        for s in self.sources:
            who = f"{type(s).__name__.lower()} {s.name!r}"
            if isinstance(s, Pass) and s.between is not None:
                for b in s.between:
                    if b not in bodies + small:
                        raise ValueError(f"{who}: unknown body {b!r}; the bodies are {bodies + small}")
                continue
            for st in ((s.station,) if isinstance(s, Pass) else s.stations):
                if st not in stations:
                    raise ValueError(f"{who}: unknown station {st!r}; the stations are {stations}")
            if s.body is None and len(bodies) != 1:
                raise ValueError(f"{who}: name the body (`body=`); the trajectories are {bodies}")
            if s.body is not None and s.body not in bodies:
                raise ValueError(f"{who}: unknown body {s.body!r}; the trajectories are {bodies}")

    def _body_of(self, s) -> str:
        return s.body if s.body is not None else next(iter(self.trajectories))

    @cached_property
    def _lowered(self) -> S.Scenario:
        t_end = self.duration.s
        craft, small, fly, chain = [], None, None, None
        for name, tr in self.trajectories.items():
            sp, sb, fl, ch = _lower_trajectory(name, tr, self.start, t_end)
            craft.append(sp)
            chain = ch if ch is not None else chain
            small = sb if sb is not None else small
            fly = fl if fl is not None else fly
        return S.Scenario(
            spacecraft=tuple(craft), stations=tuple(st.lower() for st in self.stations),
            tracking=tuple(_lower_pass(s, self._body_of(s), self.start, self.duration.s) for s in self.sources if isinstance(s, Pass) and s.station is not None),
            links=tuple(_lower_pass(s, None, self.start, self.duration.s) for s in self.sources if isinstance(s, Pass) and s.between is not None),
            events=tuple(_lower_event(s, self._body_of(s), self.start) for s in self.sources if isinstance(s, Event)),
            flyby=fly, small_body=small, chain=chain, earth=self.earth, start_epoch=self.start, duration_days=self.duration.days,
            landmarks=tuple(self.landmarks), moon_orientation=self.moon_orientation)

    def lowered(self) -> S.Scenario:
        """The scenario as the settings of `gogo.settings` (what the engine reads)."""
        return self._lowered

    # --- edits: each returns a modified copy --------------------------------------------------------------------------
    def source(self, name: str):
        for s in self.sources:
            if s.name == name:
                return s
        raise ValueError(f"no source named {name!r}; the sources are {[s.name for s in self.sources]}")

    def _with_source(self, name: str, new):
        self.source(name)
        return replace(self, sources=tuple(new if s.name == name else s for s in self.sources))

    def with_companion(self, name: str, dr_km=(0.0, 0.0, 0.0), dv_kms=(0.0, 0.0, 0.0), of: str | None = None, axes: str = "equatorial") -> "Scenario":
        """Copy with a second spacecraft `name` flying `dr_km`, `dv_kms` (in `axes`) from the spacecraft `of` (default: the first one), with the same
        dynamics and prior, as one arc; the sources that did not name their body now name `of`. It is the starting point of a formation: link the two with a `Pass(between=(of, name), ...)`."""
        from .model import companion as _companion
        of = next(iter(self.trajectories)) if of is None else of
        if name in self.trajectories:
            raise ValueError(f"there is already a spacecraft named {name!r}")
        base = self.trajectories[of]
        arcs = [e for e in base.elements if isinstance(e, Arc)]
        if len(arcs) != 1 or not isinstance(arcs[0].dynamics, Kepler):
            raise ValueError(f"a companion needs a spacecraft of a single Kepler arc ({of!r} has {[type(e).__name__ for e in base.elements]})")
        low = self.lowered()
        i = list(self.trajectories).index(of)
        sc = _companion(replace(low, spacecraft=(low.spacecraft[i],)), name, dr_km=dr_km, dv_kms=dv_kms, axes=axes)
        k = arcs[0].dynamics
        dyn = replace(k, origin=sc.origin or k.central, axes=axes, cartesian=sc.cartesian, kepler=None, keprad=None)
        named = tuple(replace(x, body=of) if getattr(x, "body", 1) is None and not (isinstance(x, Pass) and x.between is not None) else x for x in self.sources)
        return replace(self, sources=named, trajectories={**self.trajectories, name: Trajectory(Arc("arc1", dyn), prior=base.prior, noise=base.noise)})

    def drop(self, source: str, *numbers: int) -> "Scenario":
        """Copy in which passes number `numbers` (1-based, in time order) of the pass `source` are lost."""
        p = self.source(source)
        if not isinstance(p, Pass):
            raise ValueError(f"{source!r} is an event: events are not numbered passes (give the `times` you keep)")
        return self._with_source(source, replace(p, missing=tuple(sorted(set(p.missing) | set(numbers)))))

    def degrade(self, source: str, factor: float) -> "Scenario":
        """Copy in which the noise of `source` is `factor` times larger (Doppler and range of a ground pass; every sigma of a link; `sigma` of an event)."""
        s = self.source(source)
        if isinstance(s, Event):
            return self._with_source(source, replace(s, sigma=s.sigma * factor))
        ch = {k: getattr(s, k) * factor for k in ("doppler_sigma_kms", "range_sigma_km", "rate_sigma_kms", "angle_sigma_rad") if getattr(s, k) is not None}
        return self._with_source(source, replace(s, **ch))

    # --- what the engine computes ---------------------------------------------------------------------------------------
    def describe(self) -> str:
        from . import scenario as sc
        return sc.describe(self.lowered())

    def _cut_time(self, at, what: str) -> float:
        t0 = resolve_time(at, self.start, what)
        if not 0.0 < t0 < self.duration.s:
            raise ValueError(f"{what} must lie inside the scenario (0 to {self.duration.days:g} days), got {t0 / DAY:g} days")
        return t0

    def evolution(self, grid: Duration = hours(2), label: str = "", covariance: bool = False, data_until=None):
        """The knowledge of the state through the scenario, sampled every `grid` and at the start and end of every pass. `covariance=True` keeps the full
        covariance of every sample (`ev.body(name)`, `ev.relative(a, b)`, `ev.P`). `data_until` (a duration or an epoch): no data after that time,
        the knowledge then only degrades (see `cutoff` for the comparison with the full data)."""
        from . import scenario as sc
        g = as_duration(grid, "`grid`").hours
        if data_until is None:
            return sc.evolution(self.lowered(), grid_hours=g, label=label, covariance=covariance)
        from .core.evolution import evolutions
        return evolutions(self.lowered(), g, (self._cut_time(data_until, "`data_until`"),), (label, label), covariance)[1]

    def cutoff(self, at, grid: Duration = hours(2), label: str = ""):
        """The effect of losing all the data at `at` (a duration or an epoch): a `DataCutoff` with the evolution with all the data and the one
        where nothing is measured after `at` (random accelerations and manoeuvre errors keep acting). `.table()`, `.plot()`, `.loss(t)`.
        One compilation serves both curves."""
        from .core.evolution import evolutions
        from .results import DataCutoff
        t0 = self._cut_time(at, "`at`")
        full, cut = evolutions(self.lowered(), as_duration(grid, "`grid`").hours, (t0,), (label or "with data", "data stop at day %g" % (t0 / DAY)))
        return DataCutoff(t0, full, cut)

    def covariance(self, at, body: str | None = None, relative_to: str | None = None):
        """The covariance of the state of `body` at the time `at` given the data that have arrived by then: a `StateCovariance` (`.P` the 6 x 6
        matrix [km, km/s], `.sigmas()` the 1-sigmas in RTN). With `relative_to` (a spacecraft name) it is the covariance of the relative state, in the RTN axes of that spacecraft."""
        from . import scenario as sc
        return sc.state_covariance(self.lowered(), resolve_time(at, self.start, "`at`"), body, relative_to)

    # --- the studies: each returns a named result (`gogo.results`, `.table()` and `.plot()`) ------------------------------
    def _at(self, at) -> float | None:
        """Seconds after the start of the time `at`; None (the default of every study) is the end of the scenario."""
        return None if at is None else resolve_time(at, self.start, "`at`")

    def dropouts(self, at=None, metric: str = "total", p_available: float | None = 0.9, draws: int = 100_000, seed: int = 0, threshold: float | None = None):
        """Missing-pass study at `at` (default: the end): every single and double loss, the ranking and marginal value of the passes, a greedy order of
        importance and, with `p_available`, a Monte Carlo in which each pass is available with that probability. A `DropoutStudy`.
        `metric`: "los", "sky", "radial", "along", "cross" or "total"."""
        from . import analysis as an
        return an.dropout_study(self.lowered(), self._at(at), metric, p_available, draws, seed, threshold)

    def gradient(self, at=None, metric: str = "total"):
        """Gradients of the knowledge metric with respect to the start, end, duration, placement and weight of every pass, by autodiff: `Gradients`."""
        from . import analysis as an
        from .results import Gradients
        t = self._at(at)
        t = self.duration.s if t is None else t
        return Gradients.from_study(an.schedule_gradients(self.lowered(), t, metric), metric, t)

    def noise_scaling(self, scales=(0.5, 1.0, 2.0, 4.0), at=None, metric: str = "total", scale_bias: bool = False):
        """The metric when every observation sigma is multiplied by each factor of `scales`, and its exponent d ln metric / d ln factor: `NoiseScaling`."""
        from . import analysis as an
        from .results import NoiseScaling
        t = self._at(at)
        t = self.duration.s if t is None else t
        return NoiseScaling.from_study(an.noise_scaling(self.lowered(), scales, t, metric, scale_bias), scales, metric, t)

    def window_sweep(self, durations, shifts, at=None, metric: str = "total"):
        """The metric on a grid of pass duration x placement, for every pass at once and clipped to visibility; `durations` and `shifts` are
        sequences of durations (`hours(...)`), the shift moves the centre of the pass from its nominal time. Passes with a weight profile are not
        supported. A `WindowSweep`."""
        from . import analysis as an
        from .results import WindowSweep
        dh = [as_duration(d, "a duration of the sweep").hours for d in durations]
        sh = [as_duration(d, "a shift of the sweep").hours for d in shifts]
        t = self._at(at)
        t = self.duration.s if t is None else t
        return WindowSweep.from_study(an.window_sweep(self.lowered(), dh, sh, t, metric), dh, sh, metric, t)

    def optimise(self, budget: Duration | None = None, at=None, metric: str = "total", candidates: "Scenario | None" = None, max_per_arc: Duration | None = None, **options):
        """Choose the tracking windows inside the candidate arcs (default: the whole visible arc of every pass) that minimise the metric at `at` under a
        tracking-time `budget` (default: the total length of the passes): a `ScheduleOptimum`. `options`: `nq`, `maxiter`, `x0`, `ftol`."""
        from . import optimize as op
        return op.optimize_schedule(self.lowered(), self._at(at), metric, None if budget is None else as_duration(budget, "`budget`").hours,
                                    None if candidates is None else candidates.lowered(),
                                    None if max_per_arc is None else as_duration(max_per_arc, "`max_per_arc`").hours, **options)

    def bplane(self, at=None):
        """The covariance of the B-plane coordinates and the time of periapsis of the flyby given the data up to `at`: a `BPlaneKnowledge`."""
        from . import flyby as F
        return F.bplane_knowledge(self.lowered(), self._at(at))

    def bplane_evolution(self, grid: Duration = hours(6)):
        """The B-plane knowledge on a time grid (every `grid` and at the start and end of every pass): a `BPlaneKnowledge`."""
        from . import flyby as F
        return F.bplane_evolution(self.lowered(), None, as_duration(grid, "`grid`").hours)

    def amplification(self):
        """How the flyby maps an error at the entry patch into the exit patch: an `Amplification`."""
        from . import flyby as F
        return F.amplification(self.lowered())

    def linearity_check(self, at=None, output: str = "bplane", after=None, samples: int = 4000, seed: int = 0, tolerance: float = 0.1):
        """Compare the linear covariance at `at` with a Monte Carlo of the non-linear map to the B-plane (`output="bplane"`) or to the state at `after`
        (`output="state"`): a `Linearity`."""
        from . import flyby as F
        return F.linearity_check(self.lowered(), self._at(at), output, self._at(after), samples, seed, tolerance)


# ---------------------------------------------------------------------------------------------------------------- from the settings
def _dynamics_from(sp: S.SpacecraftSettings, scn: S.Scenario):
    state = {k: getattr(sp, k) for k in S.STATE_FORMS if getattr(sp, k) is not None}
    if sp.dynamics == "cruise":
        return Cruise(origin=sp.origin, axes=sp.axes, **state)
    if sp.dynamics == "kepler":
        return Kepler(central="sun", origin=sp.origin, axes=sp.axes, **state)
    if sp.dynamics == "geo":
        return Kepler(central="earth", origin=sp.origin, axes=sp.axes, j2=sp.j2, **state)
    if sp.dynamics == "lunar":
        return Kepler(central="moon", origin=sp.origin, axes=sp.axes, **state)
    return Proximity(small_body=scn.small_body, srp=sp.srp, axes=sp.axes, step=None if sp.step_s is None else seconds(sp.step_s),
                      step_factor=sp.step_factor, **state)


def _prior_from(sp: S.SpacecraftSettings) -> Prior:
    if sp.prior_covariance is not None:
        return Prior(covariance=sp.prior_covariance)
    if sp.prior_elements_sigma is not None:
        return Prior(elements_sigma=sp.prior_elements_sigma, elements_kind=sp.prior_elements_kind)
    return Prior(position_km=sp.prior_sigma[0], velocity_kms=sp.prior_sigma[1])


def _trajectory_from(sp: S.SpacecraftSettings, scn: S.Scenario) -> Trajectory:
    imps = tuple(Impulse(f"manoeuvre{k + 1}", at=days(m.time_days), dv_kms=tuple(m.dv_kms), error_kms=m.error.sigma_kms, axes=m.frame,
                         gain_error=m.error.sigma_gain, time_error=seconds(m.error.sigma_time_s) if m.error.sigma_time_s else None)
                 for k, m in enumerate(sorted(sp.manoeuvres, key=lambda m: m.time_days)))
    noise = tuple(AccelNoise(sigma_kms2=a.sigma_kms2, interval=hours(a.interval_hours), start=days(a.start_days),
                             end=None if a.end_days is None else days(a.end_days),
                             correlation=None if a.correlation_hours is None else hours(a.correlation_hours), axes=a.axes) for a in sp.accel_noise)
    prior = _prior_from(sp)
    if scn.flyby is not None:
        f = scn.flyby
        fl = Flyby(planet=f.planet, encounter=days(f.encounter_day), v_inf_kms=f.v_inf_kms, b_t_km=f.b_t_km, b_r_km=f.b_r_km,
                   approach_az_deg=f.approach_az_deg, approach_el_deg=f.approach_el_deg, patch_radius_km=f.patch_radius_km)
        return Trajectory(fl, *imps, prior=prior, noise=noise)
    dyn = _dynamics_from(sp, scn)
    follow = replace(dyn, cartesian=None, kepler=None, keprad=None, axes=None, **({"origin": None} if hasattr(dyn, "origin") else {}))
    els = [Arc("arc1", dyn)]
    for k, i in enumerate(imps):
        els += [i, Arc(f"arc{k + 2}", follow)]
    return Trajectory(*els, prior=prior, noise=noise)


def _pass_from_tracking(t: S.TrackingSettings, name: str) -> Pass:
    obs = "+".join(p for p, on in (("doppler", t.track_doppler), ("range", t.track_range)) if on)
    if not obs:
        raise ValueError(f"{name}: a tracking entry that measures neither Doppler nor range")
    return Pass(
        name=name, observable=obs, station=t.station, body=t.body, length=None if t.pass_hours is None else hours(t.pass_hours), offset=hours(t.offset_hours),
        elevation_mask_deg=t.elevation_mask_deg, passes_per_orbit=t.passes_per_orbit, orbit_phase_deg=t.orbit_phase_deg, slide=hours(t.slide_hours),
        start=days(t.start_days), end=None if t.end_days is None else days(t.end_days),
        missing=tuple(t.missing_passes), doppler_sigma_kms=t.doppler_sigma_kms, range_sigma_km=t.range_sigma_km, sample=seconds(t.sample_s),
        doppler_bias_sigma_kms=t.doppler_bias_sigma_kms, range_bias_sigma_km=t.range_bias_sigma_km,
        shared_doppler_bias_sigma_kms=t.shared_doppler_bias_sigma_kms, shared_range_bias_sigma_km=t.shared_range_bias_sigma_km,
        shared_bias_every=None if t.shared_bias_every_days is None else days(t.shared_bias_every_days), weight_profile=t.weight_profile,
        pass_profiles=tuple(t.pass_profiles), elevation_weighting=t.elevation_weighting,
        latency=Latency(seconds(t.latency_s), t.arrival))


def _pass_from_link(lk: S.LinkSettings, name: str) -> Pass:
    obs = "+".join(p for p, v in (("range", lk.range_sigma_km), ("range_rate", lk.rate_sigma_kms), ("angle", lk.angle_sigma_rad)) if v is not None)
    return Pass(
        name=name, observable=obs, between=(lk.body_a, lk.body_b), every=hours(lk.period_hours), length=hours(lk.duration_hours), start=hours(lk.start_hours),
        range_sigma_km=lk.range_sigma_km, rate_sigma_kms=lk.rate_sigma_kms, angle_sigma_rad=lk.angle_sigma_rad, range_bias_sigma_km=lk.range_bias_sigma_km,
        rate_bias_sigma_kms=lk.rate_bias_sigma_kms, angle_bias_sigma_rad=lk.angle_bias_sigma_rad, sample=seconds(lk.sample_s),
        missing=tuple(lk.missing_passes), latency=Latency(seconds(lk.latency_s), lk.arrival))


def _event_from(e: S.EventSettings, name: str) -> Event:
    return Event(name=name, observable=e.observable, stations=tuple(e.stations), body=e.body, sigma=e.sigma, times=tuple(days(t) for t in e.times_days),
                 first=None if e.first_day is None else days(e.first_day), every=None if e.every_days is None else days(e.every_days),
                 transit_offset=None if e.transit_offset_hours is None else hours(e.transit_offset_hours),
                 visibility_mask_deg=e.visibility_mask_deg, latency=Latency(seconds(e.latency_s)), landmark=e.landmark)


def from_legacy(scn: S.Scenario) -> Scenario:
    """A scenario of the settings of `gogo.settings` written in this interface; `from_legacy(scn).lowered()` gives `scn` back (the way to bring an
    existing study over). Passes, links and events are named `tracking1`, `link1`, `event1`, ...; arcs `arc1`, ...; impulses `manoeuvre1`, ..."""
    sources = (tuple(_pass_from_tracking(t, f"tracking{k + 1}") for k, t in enumerate(scn.tracking))
               + tuple(_pass_from_link(lk, f"link{k + 1}") for k, lk in enumerate(scn.links))
               + tuple(_event_from(e, f"event{k + 1}") for k, e in enumerate(scn.events)))
    return Scenario(trajectories={sp.name: _trajectory_from(sp, scn) for sp in scn.spacecraft},
                    stations=tuple(Station(s.name, s.lat_deg, s.lon_deg, s.radius_km) for s in scn.stations), sources=sources,
                    start=scn.start_epoch, duration=days(scn.duration_days), earth=scn.earth, landmarks=scn.landmarks,
                    moon_orientation=scn.moon_orientation)
