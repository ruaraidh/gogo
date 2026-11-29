"""Scenario settings: the frozen dataclasses the engine reads (spacecraft, stations, tracking, links, events). INTERNAL.

A study is written with the interface (`gogo.Scenario`, `Trajectory`, `Pass`, ...; `gogo.spec`), which lowers to these tables
(`Scenario.lowered()`); `gogo.from_legacy` goes back. The tables stay importable, as `gogo.scenario` re-exports them, for one more release; new code should
not build them. Time is seconds since the epoch t = 0 (the epoch of the estimated state).
"""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field, replace

import numpy as np

from . import reference as ref
from . import epoch as _epoch
from . import frames as _frames

SIDEREAL_DAY = 86164.0905  # s
HOUR = 3600.0
DAY = 86400.0
AU = ref.AU                 # astronomical unit [km]
R_EARTH = ref.R_EARTH       # Earth equatorial radius [km] (for radii given in Earth radii)
TWO_PI = 2.0 * np.pi


STATE_FORMS = ("cartesian", "kepler", "keprad")
STATE_FORM_DOCS = {
    "cartesian": "(x, y, z, vx, vy, vz) [km, km/s]",
    "kepler": "(a [km], e, i, Omega, omega, M [deg]): semi-major axis, eccentricity, inclination, ascending node, argument of perigee, mean anomaly",
    "keprad": "(r_perigee [km], r_apogee [km], i, Omega, omega, M [deg]): as `kepler`, with the perigee and apogee RADII (from the centre of the origin body)",
}
ORIGINS = ("earth", "sun", "moon")
PRIOR_FORMS = ("prior_sigma", "prior_elements_sigma", "prior_covariance")
PRIOR_FORM_DOCS = {
    "prior_sigma": "(position [km], velocity [km/s]) 1-sigma per axis",
    "prior_elements_sigma": "1-sigma of the Kepler elements of the state, in the order of `prior_elements_kind`",
    "prior_covariance": "the full 6x6 covariance of the state [km, km/s]",
}


@dataclass(frozen=True, kw_only=True)
class SrpSettings:
    """Cannonball solar radiation pressure on a spacecraft (proximity dynamics): acceleration  Cr * area_to_mass * 4.56e-6 N/m^2 *
    (1 AU / d)^2  away from the Sun. `cr` is the reflectivity coefficient with its 1-sigma knowledge `cr_sigma` (0: held fixed; Cr is
    estimated otherwise) and `area_to_mass_m2kg` the area-to-mass ratio [m^2/kg]. All three are required."""
    cr: float
    cr_sigma: float
    area_to_mass_m2kg: float


@dataclass(frozen=True, kw_only=True)
class SmallBodySettings:
    """A small body (asteroid) in the heliocentric frame, the centre of a proximity scenario (`SpacecraftSettings.dynamics = 'proximity'`).

    State at the start epoch: exactly ONE of `cartesian`, `kepler`, `keprad` (see `STATE_FORM_DOCS`; elements and radii about the Sun),
    with `origin` ('sun') and `axes` ('ecliptic' | 'equatorial'). Prior: exactly one of `prior_sigma`, `prior_elements_sigma`
    (classical elements), `prior_covariance` (see `PRIOR_FORM_DOCS`); the prior must be given in ecliptic axes unless it is `prior_sigma`.
    Gravity: `gm_km3s2` and its relative 1-sigma `gm_rel_sigma` (estimated; 0 holds it). The spacecraft around it are addressed by
    `name` of the body (e.g. as `origin` of their state, in links)."""
    name: str = "asteroid"
    cartesian: tuple | None = None
    kepler: tuple | None = None
    keprad: tuple | None = None
    origin: str = "sun"
    axes: str | None = None
    prior_sigma: tuple | None = None
    prior_elements_sigma: tuple | None = None
    prior_covariance: tuple | None = None
    gm_km3s2: float
    gm_rel_sigma: float

    def __post_init__(self):
        if self.origin != "sun":
            raise ValueError("a small body's state is heliocentric: `origin='sun'`")
        if self.state_form is None:
            raise ValueError("a small body needs its state: give `cartesian=`, `kepler=` or `keprad=` (with `axes=`): " +
                             "; ".join(f"{k}: {v}" for k, v in STATE_FORM_DOCS.items()))
        self.as_spacecraft()                          # same checks as a spacecraft state and prior

    @property
    def state_form(self) -> str | None:
        return next((f for f in STATE_FORMS if getattr(self, f) is not None), None)

    def as_spacecraft(self) -> "SpacecraftSettings":
        """The same state and prior as a heliocentric `SpacecraftSettings` (used for conversions)."""
        return SpacecraftSettings(name=self.name, dynamics="kepler", cartesian=self.cartesian, kepler=self.kepler, keprad=self.keprad,
                                  origin=self.origin, axes=self.axes, prior_sigma=self.prior_sigma,
                                  prior_elements_sigma=self.prior_elements_sigma, prior_covariance=self.prior_covariance)


@dataclass(frozen=True)
class SpacecraftSettings:
    """A spacecraft: dynamics, state at the start epoch, prior, and what acts on it (manoeuvres, random accelerations).

    State: give exactly ONE of `cartesian`, `kepler`, `keprad` (see `STATE_FORM_DOCS`), always together with the `origin` it is
    measured from ('earth' | 'sun' | 'moon') and the `axes` ('equatorial' | 'ecliptic', J2000 mean); see the frame definitions in the guide
    (`gogo.frames.describe()`). The state may be left out (None) while it is being designed (`proximity.arc_sequence`), but a `Scenario` needs one
    (a flyby scenario computes it). Radii and elements are measured from the centre of the origin body, not as altitudes."""
    dynamics: str = "cruise"                # 'cruise' (constant velocity, fixed Earth) | 'kepler' (heliocentric arc, moving Earth)
                                            # | 'geo' (Earth orbiter: geocentric two-body orbit) | 'lunar' (lunar orbiter: two-body orbit about
                                            # the Moon, origin 'moon') | 'proximity' (around `Scenario.small_body`; the state is relative to it:
                                            # `origin` = its name)
    cartesian: tuple | None = None
    kepler: tuple | None = None
    keprad: tuple | None = None
    origin: str | None = None               # 'earth' | 'sun': the body the state is measured from (required with a state)
    axes: str | None = None                 # 'equatorial' | 'ecliptic' (required with a state)
    prior_sigma: tuple | None = None        # a-priori knowledge of the epoch state, ONE of three forms: (position, velocity) 1-sigma per axis
                                            # [km, km/s] (isotropic); or the Kepler elements of the state:
    prior_elements_sigma: tuple | None = None   # instead: a-priori 1-sigma of the Kepler elements of the epoch state, in the order
                                            # of `prior_elements_kind` ('classical': a [km], e, i, Omega, omega, M [deg];
                                            # 'equinoctial': a [km], k, h, p, q, lambda [deg]); elliptic orbits, dynamics
                                            # 'geo' or 'kepler'. The resulting state prior is correlated.
    prior_elements_kind: str = "classical"
    prior_covariance: tuple | None = None   # instead: the full 6x6 a-priori covariance of the epoch state [km, km/s], rows as tuples
    j2: bool = False                        # Earth orbiter ('geo'): add the Earth's J2 as the first-order SECULAR drift of the node, the
                                            # argument of perigee and the mean anomaly (closed form, same speed; short-period terms
                                            # not modelled). The state p of the epoch is then the state of that model.
    name: str = "spacecraft"                # how links, tracking entries and results refer to this body (unique in the scenario)
    manoeuvres: tuple = ()                  # ManoeuvreSettings of this body (estimated impulsive velocity changes)
    accel_noise: tuple = ()                 # AccelerationNoiseSettings of this body (estimated random accelerations)
    srp: "SrpSettings | None" = None        # proximity dynamics: cannonball solar radiation pressure (required there)
    step_s: float | None = None             # proximity dynamics: fixed numerical integration step [s] (default: from the orbital rate)
    step_factor: float = 0.02               # proximity dynamics: orbital rate at closest approach x step [rad], when `step_s` is not given

    def __post_init__(self):
        given = [f for f in STATE_FORMS if getattr(self, f) is not None]
        if len(given) > 1:
            raise ValueError(f"give exactly one state form, not {' and '.join(given)}: " + "; ".join(f"{k}={v}" for k, v in STATE_FORM_DOCS.items()))
        for f in given:
            if len(getattr(self, f)) != 6:
                raise ValueError(f"`{f}` needs 6 numbers: {STATE_FORM_DOCS[f]}")
        if given:
            from . import frames as _frames
            if self.origin is None or self.axes is None:
                raise ValueError(f"a state needs its `origin` ({' | '.join(map(repr, ORIGINS))}) and `axes` ({' | '.join(map(repr, _frames.AXES))})")
        priors = [f for f in PRIOR_FORMS if getattr(self, f) is not None]
        if len(priors) != 1:
            raise ValueError(("give exactly one prior form, not " + " and ".join(priors) + " (to switch, use `with_prior(...)`)" if priors else "the prior is missing: give one of ")
                             + ("" if priors else " or ".join(f"`{k}`" for k in PRIOR_FORMS)) + " (" + "; ".join(f"{k}: {v}" for k, v in PRIOR_FORM_DOCS.items()) + ")")
        if self.prior_sigma is not None and len(self.prior_sigma) != 2:
            raise ValueError("`prior_sigma` is (position sigma [km], velocity sigma [km/s]) per axis")
        if self.dynamics == "proximity" and given and self.origin in ORIGINS:
            raise ValueError("with dynamics='proximity' the state is relative to the small body: `origin` is the NAME of the small body")
        if self.origin is not None and self.origin not in ORIGINS and self.dynamics != "proximity":
            raise ValueError(f"unknown origin {self.origin!r}; available: {', '.join(ORIGINS)}")
        if self.axes is not None:
            from . import frames as _frames
            _frames.check_axes(self.axes)

    def with_prior(self, **form) -> "SpacecraftSettings":
        """A copy with another prior: `sp.with_prior(prior_elements_sigma=(...), prior_elements_kind="equinoctial")`. Exactly one of
        `prior_sigma`, `prior_elements_sigma`, `prior_covariance` is given; the other forms are cleared (a plain `replace` would
        keep the old form next to the new one, which is refused)."""
        given = [k for k in PRIOR_FORMS if form.get(k) is not None]
        if len(given) != 1:
            raise ValueError(f"`with_prior` takes exactly one of {', '.join(PRIOR_FORMS)} (and optionally `prior_elements_kind`)")
        return replace(self, **{**{k: None for k in PRIOR_FORMS}, **form})

    @property
    def state_form(self) -> str | None:
        """Which of `cartesian`, `kepler`, `keprad` is given (None: no state yet)."""
        return next((f for f in STATE_FORMS if getattr(self, f) is not None), None)


@dataclass(frozen=True)
class EarthSettings:
    """The Earth's ecliptic axes. The Earth's orbit and rotation come from the scenario environment (didi's DE440 and Earth rotation,
    `gogo.backends.environment`), not from settings."""
    obliquity_deg: float = _frames.OBLIQUITY_J2000_DEG      # J2000 mean obliquity, fixed: it defines the ecliptic axes (DBE-P ECLIPJ2000)

    def __post_init__(self):
        if abs(float(self.obliquity_deg) - _frames.OBLIQUITY_J2000_DEG) > 1e-12:
            raise ValueError(f"obliquity_deg is fixed at the J2000 mean obliquity, {_frames.OBLIQUITY_J2000_DEG!r} deg (84381.448 arcsec): it defines "
                             f"gogo's ecliptic axes, which the back-ends share (DBE-P ECLIPJ2000); {self.obliquity_deg!r} is not allowed")


@dataclass(frozen=True)
class StationSettings:
    """A ground station: `name` (how tracking entries and events refer to it), geodetic `lat_deg`, east `lon_deg` [deg], all required."""
    name: str
    lat_deg: float
    lon_deg: float                          # geographic east longitude
    radius_km: float = 6378.137


# --- presets: bundles of noise values, to start from and override ------------------------------------------------------
# A preset is a dict of the fields it sets plus a one-line description. `TrackingSettings.preset(name, **overrides)` and
# `AccelerationNoiseSettings.preset(name, **overrides)` build the settings from it; every override wins over the preset.
# The values are PLACEHOLDERS of the right order of magnitude, to be replaced by those of the real station / spacecraft.
TRACKING_PRESETS = {
    "ground_earth_orbit": (
        dict(range_sigma_km=5e-3, doppler_sigma_kms=1e-6, sample_s=60.0, range_bias_sigma_km=5e-3, doppler_bias_sigma_kms=1e-10),
        "ground station tracking an Earth orbiter: range 5 m and Doppler 1 mm/s per 60 s, range bias 5 m per pass, "
        "Doppler bias essentially zero (0.1 um/s)"),
    "deep_space": (
        dict(range_sigma_km=1e-3, doppler_sigma_kms=1e-7, sample_s=60.0, range_bias_sigma_km=None, doppler_bias_sigma_kms=1e-7),
        "deep-space tracking: range 1 m and Doppler 0.1 mm/s per 60 s, no range bias, Doppler bias 0.1 mm/s per pass"),
}

ACCEL_NOISE_PRESETS = {
    "earth_orbit": (
        dict(sigma_kms2=1e-13, interval_hours=48.0),
        "floor of dynamic noise for an Earth orbiter: 0.1 nm/s^2 per axis, a new independent value every 48 h"),
    "deep_space": (
        dict(sigma_kms2=1e-12, interval_hours=48.0),
        "unmodelled acceleration in deep space (SRP, thruster leakage): 1 nm/s^2 per axis, a new value every 48 h"),
}


def _preset_fields(table: dict, kind: str, name: str) -> dict:
    if name not in table:
        raise ValueError(f"unknown {kind} preset {name!r}; available: {', '.join(table)}")
    return dict(table[name][0])


def preset_names() -> dict:
    """The available presets: {'tracking': {name: description}, 'accel_noise': {name: description}}."""
    return {"tracking": {k: v[1] for k, v in TRACKING_PRESETS.items()},
            "accel_noise": {k: v[1] for k, v in ACCEL_NOISE_PRESETS.items()}}


ARRIVALS = ("streaming", "batch")


def _check_arrival(arrival, latency_s):
    if arrival not in ARRIVALS:
        raise ValueError(f"arrival must be one of {ARRIVALS}, not {arrival!r}")
    if latency_s < 0:
        raise ValueError("latency_s cannot be negative")


@dataclass(frozen=True, kw_only=True)
class TrackingSettings:
    """Tracking passes of ONE station on ONE body. Required: `station`, `body` (names), `pass_hours`, `doppler_sigma_kms`,
    `range_sigma_km`, `sample_s` (a noise preset supplies the last three: `TrackingSettings.preset(...)`)."""
    station: str                            # NAME of the station (`StationSettings.name`)
    body: str                               # NAME of the body tracked (`SpacecraftSettings.name`)
    pass_hours: float | None                # pass duration, centred on meridian transit (+ offset_hours); with an
                                            # elevation mask it is the MAXIMUM length; None: the whole visible arc
    offset_hours: float = 0.0               # placement: pass centre relative to the meridian transit
    elevation_mask_deg: float | None = None # minimum elevation of the nominal spacecraft (None: no visibility limit)
    passes_per_orbit: int | None = None     # Earth orbiter: passes scheduled by orbit phase instead of meridian transit:
                                            # this many per revolution, evenly spaced in mean anomaly
    orbit_phase_deg: float = 0.0            # mean anomaly of the first pass of every orbit (0 = perigee, 180 = apogee)
    slide_hours: float = 0.0                # a pass may slide by up to this much from its nominal time to the best
                                            # visibility (the highest minimum elevation over the pass); with a mask or
                                            # a slide, passes that never clear the mask are dropped
    missing_passes: tuple = ()              # 1-based numbers of passes that are lost
    track_doppler: bool = True
    track_range: bool = True
    doppler_sigma_kms: float                # 1-sigma per sample at the reference cadence
    range_sigma_km: float
    sample_s: float                         # reference cadence: information rate = 1/(sigma^2 sample_s)
    doppler_bias_sigma_kms: float | None = 1e-10  # per-pass constant Doppler bias: 0.1 um/s by default (essentially none, but kept
                                                  # as a parameter); set it to e.g. 1e-7 (0.1 mm/s) to study a bias, None to drop it
    range_bias_sigma_km: float | None = None      # per-pass constant range bias (None: none)
    shared_doppler_bias_sigma_kms: float | None = None   # a Doppler bias common to ALL passes of this entry (a station or
                                            # calibration bias), estimated; independent of the per-pass bias above
    shared_range_bias_sigma_km: float | None = None      # the same for the range
    shared_bias_every_days: float | None = None          # the shared bias is independent in every chunk of this many days
                                            # (a slowly drifting bias); None: one for the whole arc
    weight_profile: tuple | None = None     # weight factor inside every pass: values at uniformly spaced knots over
                                            # the pass (linear in between), e.g. (1, 1, 0, 0, 1, 1) = dropout
    pass_profiles: tuple = ()               # ((pass_number, profile), ...) overrides weight_profile for those passes
                                            # (1-based, same numbering as missing_passes), e.g. weather on pass 5
    elevation_weighting: bool = False       # also scale the weight by sin^2(elevation) of the nominal geometry
                                            # (noise ~ 1/sin(el)), normalised to 1 at the pass maximum
    latency_s: float = 0.0                  # delay between a measurement and its availability to the orbit determination [s]
    arrival: str = "streaming"              # 'streaming': data arrive as taken (delayed by latency_s); 'batch': the whole pass arrives
                                            # at once, latency_s after its end
    start_days: float = 0.0                 # only passes inside [start_days, end_days] (clipped to it); numbers keep counting from the
    end_days: float | None = None           # scenario start. None: the scenario end
    station_index: int = field(default=0, repr=False)   # set by Scenario from `station` (internal)
    body_index: int = field(default=0, repr=False)      # set by Scenario from `body` (internal)

    def __post_init__(self):
        _check_arrival(self.arrival, self.latency_s)

    @classmethod
    def preset(cls, name: str, **overrides) -> "TrackingSettings":
        """Tracking settings from a named noise preset (`TRACKING_PRESETS`), with any field overridden:
        `TrackingSettings.preset("ground_earth_orbit", pass_hours=5 / 60, range_sigma_km=1e-3)`."""
        return cls(**{**_preset_fields(TRACKING_PRESETS, "tracking", name), **overrides})


@dataclass(frozen=True)
class LinkSettings:
    """Inter-body measurements (inter-satellite link, optical bearing, relay): windows between body `body_a` and `body_b`
    (names of bodies, `SpacecraftSettings.name`). Windows of `duration_hours` every `period_hours` from `start_hours`
    (duration >= period: continuous). Range, range rate and bearing are separate passes with their own 1-sigma
    per sample at `sample_s` and optional per-pass bias; None switches an observable off. Geometric
    observables: light time, occultation and clock errors are not modelled."""
    body_a: str                             # NAME of the first body (`SpacecraftSettings.name`)
    body_b: str                             # NAME of the second body
    _: KW_ONLY
    period_hours: float                     # a window every this many hours ...
    duration_hours: float                   # ... lasting this long
    range_sigma_km: float | None = None     # at least one of the three sigmas is required
    rate_sigma_kms: float | None = None
    angle_sigma_rad: float | None = None    # bearing from body_a to body_b (both components)
    range_bias_sigma_km: float | None = None
    rate_bias_sigma_kms: float | None = None
    angle_bias_sigma_rad: float | None = None
    sample_s: float = 60.0
    start_hours: float = 0.0
    missing_passes: tuple = ()              # 1-based window numbers that are lost
    latency_s: float = 0.0                  # delay between a measurement and its availability [s]
    arrival: str = "streaming"              # 'streaming' or 'batch' (see `TrackingSettings`)
    body_a_index: int = field(default=0, repr=False)    # set by Scenario (internal)
    body_b_index: int = field(default=1, repr=False)

    def __post_init__(self):
        if self.range_sigma_km is None and self.rate_sigma_kms is None and self.angle_sigma_rad is None:
            raise ValueError("a link measures something: give at least one of `range_sigma_km`, `rate_sigma_kms`, `angle_sigma_rad`")
        _check_arrival(self.arrival, self.latency_s)


@dataclass(frozen=True)
class ExecutionError:
    """How well a manoeuvre is executed: the error of the velocity change that the data after it must recover. Isotropic `sigma_kms`
    per axis [km/s] plus a gain error `sigma_gain` (a fraction of the size |dv|) along the burn direction; give `sigma_gain=0.0`
    for none. `sigma_time_s`: 1-sigma of the execution time [s] (the burn happens early or late; 0: at its time). One table serves
    `ManoeuvreSettings.error` and `ExecutionError` arguments of the design helpers."""
    sigma_kms: float
    sigma_gain: float
    sigma_time_s: float = 0.0

    def __post_init__(self):
        if self.sigma_time_s < 0:
            raise ValueError(f"sigma_time_s must not be negative: {self.sigma_time_s!r}")


@dataclass(frozen=True)
class ManoeuvreSettings:
    """An impulsive manoeuvre whose size is estimated: the data after it must recover the execution error.

    Belongs to a body: `SpacecraftSettings.manoeuvres`. `dv_kms` is the nominal velocity change [km/s] in the axes given by
    `frame`: 'equatorial' or 'ecliptic' (the axes of the geocentric or heliocentric frames of the frame definitions; the
    proximity and flyby designs use 'ecliptic'). `error` is an `ExecutionError`. Limit: pass windows (visibility, transits)
    follow the trajectory WITHOUT manoeuvres."""
    time_days: float                        # days after the epoch
    dv_kms: tuple                           # nominal velocity change (x, y, z) [km/s] in the axes of `frame`
    error: ExecutionError                   # execution error: 1e-5 km/s = 1 cm/s per axis, plus an optional gain error
    frame: str                              # axes of dv_kms: 'equatorial' | 'ecliptic'
    body_index: int = field(default=0, repr=False)      # set by Scenario (internal)


@dataclass(frozen=True)
class AccelerationNoiseSettings:
    """Unmodelled acceleration (solar radiation pressure, outgassing, thruster leakage) as a piecewise-constant random
    acceleration per axis, independent in every interval, estimated as a velocity change at the middle of the interval
    (exact for the position at the end of the interval). Every interval adds 3 parameters: keep their number moderate.

    `axes`: 'inertial' (the same 1-sigma on every inertial axis) or 'rtn' (the radial, along-track and cross-track axes of the body's nominal
    orbit about the centre of its motion at the middle of each interval; `sigma_kms2` one value or three, (R, T, N))."""
    sigma_kms2: float | tuple               # 1-sigma per axis [km/s^2] (1e-12 km/s^2 = 1e-9 m/s^2); with axes='rtn' also (R, T, N); required, or a preset
    interval_hours: float                   # a new independent value every this many hours; required
    start_days: float = 0.0
    end_days: float | None = None           # None: the scenario end
    correlation_hours: float | None = None  # correlation time of the acceleration (first-order Gauss-Markov): the values of two intervals
                                            # correlate as exp(-|dt| / tau); None: independent intervals
    axes: str = "inertial"                  # 'inertial' | 'rtn'
    body_index: int = field(default=0, repr=False)      # set by Scenario (internal)

    def __post_init__(self):
        if self.correlation_hours is not None and self.correlation_hours <= 0:
            raise ValueError("correlation_hours must be positive (None: independent intervals)")
        if self.axes not in ("inertial", "rtn"):
            raise ValueError(f"axes of an acceleration noise is 'inertial' or 'rtn', not {self.axes!r}")
        sig = np.atleast_1d(np.asarray(self.sigma_kms2, float))
        if sig.shape not in ((1,), (3,)):
            raise ValueError(f"sigma_kms2 is one value or three (R, T, N), not {self.sigma_kms2!r}")
        if sig.shape == (3,) and self.axes != "rtn":
            raise ValueError("three sigmas (R, T, N) need axes='rtn'; the inertial axes take one sigma for all three")
        if (sig < 0).any():
            raise ValueError(f"sigma_kms2 must not be negative: {self.sigma_kms2!r}")
        if sig.shape == (3,):
            object.__setattr__(self, "sigma_kms2", tuple(float(x) for x in sig))

    @property
    def sigmas_kms2(self) -> np.ndarray:
        """(3,) 1-sigma per axis [km/s^2], in the axes of `axes`."""
        return np.broadcast_to(np.asarray(self.sigma_kms2, float), (3,)).copy()

    @classmethod
    def preset(cls, name: str, **overrides) -> "AccelerationNoiseSettings":
        """Acceleration noise from a named preset (`ACCEL_NOISE_PRESETS`), with any field overridden."""
        return cls(**{**_preset_fields(ACCEL_NOISE_PRESETS, "accel_noise", name), **overrides})


@dataclass(frozen=True)
class LandmarkSettings:
    """A landmark on the Moon (G5): a point fixed in the Moon's body-fixed axes (BODY:MOON of the scenario environment, the IAU mean-Earth frame) at
    `lat_deg`, `lon_deg` (east) and `radius_km` from its centre, seen by an onboard camera (events with `observable='landmark'`). `sigma_km`:
    1-sigma per body-fixed axis of its position, estimated (0: known)."""
    name: str
    lat_deg: float
    lon_deg: float
    radius_km: float = 1737.4
    sigma_km: float = 0.0

    def __post_init__(self):
        if self.sigma_km < 0:
            raise ValueError(f"landmark {self.name!r}: sigma_km must not be negative")
        if not -90.0 <= self.lat_deg <= 90.0:
            raise ValueError(f"landmark {self.name!r}: lat_deg is between -90 and 90")


@dataclass(frozen=True)
class MoonOrientationSettings:
    """The Moon's orientation estimated with landmark data: 1-sigma [deg] of the constant terms of the prime meridian (`w0_sigma_deg`, the
    rotation phase) and of the pole's right ascension and declination (`ra0_sigma_deg`, `dec0_sigma_deg`), the parameters orient:MOON:W0, ra0,
    dec0 of the scenario environment (didi's IAU Moon), about their nominal values. 0: known."""
    w0_sigma_deg: float = 0.0
    ra0_sigma_deg: float = 0.0
    dec0_sigma_deg: float = 0.0

    @property
    def sigmas_rad(self) -> np.ndarray:
        return np.radians([self.w0_sigma_deg, self.ra0_sigma_deg, self.dec0_sigma_deg])


@dataclass(frozen=True, kw_only=True)
class EventSettings:
    """Discrete measurements (delta-DOR sessions, optical images): point masses in time, not passes.

    Epochs: either `times_days` (explicit, days after epoch) or a regular series `first_day`, `first_day +
    every_days`, ...; with `transit_offset_hours` the event of day k happens that many hours after the k-th
    meridian transit of `stations[0]` (use it to place baseline observations while the spacecraft is visible
    at both stations). `sigma` is the 1-sigma of every component in observable units (delta-DOR: seconds;
    angles: radians), defaults are placeholders, see ROADMAP open question 2.
    """
    observable: str                         # required: 'delta_dor', 'angles', ... (see `reference.OBSERVABLE_INFO`)
    stations: tuple                         # required: NAMES of the stations of the measurement (delta-DOR: two); () for an onboard measurement
    body: str                               # required: NAME of the body observed
    sigma: float                            # required: 1-sigma of every component [observable units]
    times_days: tuple = ()
    first_day: float | None = None
    every_days: float | None = None
    transit_offset_hours: float | None = None
    latency_s: float = 0.0                  # delay between the event and its availability [s]
    visibility_mask_deg: float | None = None  # all stations of the event must see the spacecraft above this elevation:
                                            # a regular series is moved to the time of best common elevation (the
                                            # highest minimum elevation over the stations) around the transit of
                                            # stations[0] and dropped on days without common visibility; explicit
                                            # `times_days` are only filtered
    landmark: str | None = None             # observable 'landmark': NAME of the landmark seen (`Scenario.landmarks`); with
                                            # `visibility_mask_deg` (default 30) the minimum elevation of the spacecraft above its horizon
    station_indices: tuple = field(default=(), repr=False)   # set by Scenario (internal)
    body_index: int = field(default=0, repr=False)           # set by Scenario (internal)
    landmark_index: int = field(default=-1, repr=False)      # set by Scenario (internal)

    def __post_init__(self):
        if bool(self.times_days) == (self.first_day is not None):
            raise ValueError("give the time of the events: either `times_days=(...)` or `first_day=` with `every_days=` (not both)")
        if self.first_day is not None and not self.every_days:
            raise ValueError("`first_day` needs `every_days` (the spacing of the series)")
        _check_arrival("streaming", self.latency_s)


# Planets for flybys: the DBE-P name of the planet in the scenario environment (its heliocentric motion is DE440's; for Mars the kernel has the
# Mars system barycentre), gravitational parameter [km^3/s^2], radius and sphere-of-influence radius [km].
PLANETS = {
    "venus": dict(frame="VENUS", mu=324858.592, radius_km=6051.8, soi_km=616000.0),
    "earth": dict(frame="EARTH", mu=398600.4418, radius_km=6378.137, soi_km=925000.0),
    "mars": dict(frame="BARY:MARS", mu=42828.375, radius_km=3396.19, soi_km=577000.0),
}


@dataclass(frozen=True)
class FlybySettings:
    """A gravity-assist flyby of a planet (patched conic), for `SpacecraftSettings.dynamics = "kepler"`. The nominal trajectory is
    DESIGNED from the encounter: the planetocentric hyperbola is set by the incoming excess velocity and the B-plane aim, and the
    heliocentric state at the epoch t = 0 follows by backward propagation (so the state of `SpacecraftSettings` is not
    used and may be left out). The planetocentric arc runs between two fixed epochs, where the spacecraft is `patch_radius_km` from the planet
    (default: its sphere of influence), at both sides of the periapsis.

    approach_az_deg, approach_el_deg: direction of the incoming excess velocity v_inf (the way the spacecraft moves relative to the
    planet) measured from the heliocentric velocity of the planet: azimuth in the planet's orbit plane, towards its outward radial
    direction (0: along its motion, 180: against it), elevation out of that plane.
    b_t_km, b_r_km: aim point in the B-plane (T = S x ecliptic north, R = S x T, S the incoming asymptote direction).
    The planet's motion is DE440's (the scenario environment)."""
    planet: str = "venus"
    encounter_day: float = 60.0
    v_inf_kms: float = 5.0
    approach_az_deg: float = 0.0
    approach_el_deg: float = 0.0
    b_t_km: float = 15000.0
    b_r_km: float = 0.0
    patch_radius_km: float | None = None


@dataclass(frozen=True)
class Scenario:
    """A study: one or more spacecraft, ground stations, what is measured and when.

    Stations and bodies are referred to **by name** everywhere (`TrackingSettings.station` / `.body`, `LinkSettings.body_a` / `.body_b`,
    `EventSettings.stations`): the names are those of `StationSettings.name` and `SpacecraftSettings.name`, unique within the
    scenario, and a wrong name raises an error that lists the valid ones. Estimated manoeuvres and random accelerations
    belong to the body they act on (`SpacecraftSettings.manoeuvres`, `.accel_noise`)."""
    spacecraft: tuple                       # required: tuple of SpacecraftSettings, each with its own unique `name`
    stations: tuple                         # required: StationSettings entries (the ground stations)
    tracking: tuple                         # required: TrackingSettings entries
    _: KW_ONLY
    start_epoch: str                        # required: UTC ISO string or datetime; the epoch of the estimated state (t = 0). Earth rotation and Earth position follow from it
    end_epoch: str | None = None            # UTC end: INPUT, give this or `duration_days`, not both; afterwards None (read `scn.end`)
    duration_days: float | None = None      # length [days] from the start: give this or `end_epoch`
    earth: EarthSettings = field(default_factory=EarthSettings)
    events: tuple = ()                      # EventSettings entries
    links: tuple = ()                       # LinkSettings entries (inter-body measurements)
    flyby: FlybySettings | None = None      # patched-conic flyby of a planet (dynamics 'kepler'); see FlybySettings
    small_body: SmallBodySettings | None = None   # the centre of a proximity scenario (`dynamics='proximity'`); one spacecraft is supported
    chain: object = None                    # internal: set by the interface (`gogo.spec`) for a trajectory with explicit patches (a hashable callable of the core)
    landmarks: tuple = ()                   # LandmarkSettings: points on the Moon seen by an onboard camera (lunar orbiters)
    moon_orientation: MoonOrientationSettings | None = None   # the Moon's orientation estimated (lunar orbiters with landmarks); None: known

    def __post_init__(self):
        """Resolve the epochs (start, end, duration), the names of stations and bodies (errors list the valid names) and store their
        positions in the entries (`station_index`, `body_index`, ...), which the engine uses. The entries of the scenario are copies."""
        if isinstance(self.spacecraft, SpacecraftSettings):
            raise ValueError("`spacecraft` is a tuple of spacecraft: write `spacecraft=(my_spacecraft,)`")
        if not self.spacecraft or not all(isinstance(b, SpacecraftSettings) for b in self.spacecraft):
            raise ValueError("`spacecraft` needs at least one `SpacecraftSettings`")
        prox = [b.name for b in self.spacecraft if b.dynamics == "proximity"]
        handover = bool(getattr(self.chain, "handover", False))
        if handover:                                  # a heliocentric cruise that arrives at the small body (`core.compile.Handover`)
            b = self.spacecraft[0]
            if self.small_body is None or len(self.spacecraft) != 1 or b.dynamics != "kepler" or self.flyby is not None:
                raise ValueError("an arrival at a small body is for one heliocentric Kepler spacecraft with a `small_body`, without a flyby")
            if b.srp is None:
                raise ValueError(f"spacecraft {b.name!r} needs `srp=SrpSettings(cr=, cr_sigma=, area_to_mass_m2kg=)` (it arrives at a small body)")
            if b.accel_noise:
                raise ValueError("random accelerations cannot be combined with an arrival at a small body yet")
        elif prox or self.small_body is not None:
            if self.small_body is None:
                raise ValueError("dynamics='proximity' needs the small body it is relative to: `small_body=SmallBodySettings(...)`")
            if len(prox) != len(self.spacecraft):
                raise ValueError("a `small_body` needs spacecraft with dynamics='proximity'")
            if len(self.spacecraft) > 1:
                raise ValueError("proximity scenarios with more than one spacecraft are not supported yet: give one spacecraft")
            b = self.spacecraft[0]
            if self.flyby is not None:
                raise ValueError("a flyby cannot be combined with a small body")
            if b.origin != self.small_body.name:
                raise ValueError(f"the state of a proximity spacecraft is relative to the small body: set `origin={self.small_body.name!r}` "
                                 f"on spacecraft {b.name!r} (got {b.origin!r})")
            if b.srp is None:
                raise ValueError(f"spacecraft {b.name!r} needs `srp=SrpSettings(cr=, cr_sigma=, area_to_mass_m2kg=)` (proximity dynamics)")
            if b.accel_noise:
                raise ValueError("random accelerations cannot be combined with proximity dynamics yet")
        if len({b.dynamics for b in self.spacecraft}) > 1:
            raise ValueError("all spacecraft of a scenario need the same dynamics, got " + ", ".join(f"{b.name!r}: {b.dynamics!r}" for b in self.spacecraft))
        if self.flyby is not None and len(self.spacecraft) != 1:
            raise ValueError("a flyby scenario has one spacecraft")
        if self.chain is not None and not handover and (self.flyby is not None or self.small_body is not None or len(self.spacecraft) != 1):
            raise ValueError("a chain with explicit patches is for one spacecraft, without `flyby` or `small_body`")
        object.__setattr__(self, "spacecraft", tuple(self.spacecraft))
        start = _epoch.format_epoch(self.start_epoch)
        if self.end_epoch is not None and self.duration_days is not None:
            if abs(_epoch.days_between(start, self.end_epoch) - self.duration_days) > 1e-6:
                raise ValueError(f"`end_epoch` ({self.end_epoch}) and `duration_days` ({self.duration_days}) disagree: give only one of them "
                                 "(to change the length of an existing scenario use `scn.with_duration(days)` or `scn.with_end_epoch(epoch)`)")
        if self.end_epoch is not None:
            days = _epoch.days_between(start, self.end_epoch)
        elif self.duration_days is None:
            raise ValueError("the length of the scenario is missing: give `duration_days=` or `end_epoch=` (the start is `start_epoch`)")
        else:
            days = float(self.duration_days)
        if not days > 0:
            raise ValueError(f"the scenario must end after it starts (start {start}, length {days:g} d)")
        object.__setattr__(self, "start_epoch", start)
        object.__setattr__(self, "duration_days", days)
        object.__setattr__(self, "end_epoch", None)            # input only: the length is stored as `duration_days`, the end is `scn.end`
        self._check_inside()
        if self.flyby is None:
            for b in self.spacecraft:
                if b.state_form is None:
                    raise ValueError(f"spacecraft {b.name!r} has no state: give `cartesian=`, `kepler=` or `keprad=` with `origin=` and `axes=` "
                                     "(a state may only be left out while it is being designed, see `proximity.arc_sequence`)")
        st, bd = self.station_names, self.body_names
        for names, what in ((st, "station"), (bd, "body")):
            if len(set(names)) != len(names):
                raise ValueError(f"{what} names must be unique, got {list(names)}"
                                 + (": give every body its own `name`" if what == "body" else ""))

        def station(name, who):
            if name not in st:
                raise ValueError(f"{who}: unknown station {name!r}; the stations are {list(st)}")
            return st.index(name)

        def body(name, who):
            if name not in bd:
                raise ValueError(f"{who}: unknown body {name!r}; the bodies are {list(bd)}")
            return bd.index(name)

        trk = tuple(replace(t, station_index=station(t.station, f"tracking[{k}]"), body_index=body(t.body, f"tracking[{k}]"))
                    for k, t in enumerate(self.tracking))
        lks = tuple(replace(lk, body_a_index=body(lk.body_a, f"links[{k}]"), body_b_index=body(lk.body_b, f"links[{k}]"))
                    for k, lk in enumerate(self.links))
        lm = [x.name for x in self.landmarks]
        if len(set(lm)) != len(lm):
            raise ValueError(f"landmark names must be unique, got {lm}")
        if (self.landmarks or self.moon_orientation is not None) and any(b.dynamics != "lunar" for b in self.spacecraft):
            raise ValueError("landmarks and the Moon's orientation are for lunar orbiters (`Kepler(central='moon')`, dynamics 'lunar')")

        def landmark(ev, who):
            if ev.observable != "landmark":
                if ev.landmark is not None:
                    raise ValueError(f"{who}: `landmark` is for observable 'landmark', not {ev.observable!r}")
                return -1
            if ev.landmark not in lm:
                raise ValueError(f"{who}: observable 'landmark' needs `landmark`, the name of one of the landmarks {lm}")
            if ev.stations:
                raise ValueError(f"{who}: a landmark is seen onboard: `stations=()`")
            return lm.index(ev.landmark)

        evs = tuple(replace(ev, station_indices=tuple(station(n, f"events[{k}]") for n in ev.stations), body_index=body(ev.body, f"events[{k}]"),
                            landmark_index=landmark(ev, f"events[{k}]"))
                    for k, ev in enumerate(self.events))
        object.__setattr__(self, "tracking", trk)
        object.__setattr__(self, "links", lks)
        object.__setattr__(self, "events", evs)

    def _check_inside(self):
        """Entries with explicit times must fall inside the scenario (a manoeuvre after the end would be silently lost)."""
        end = self.duration_days
        for b in self.spacecraft:
            for m in b.manoeuvres:
                if not 0.0 < m.time_days < end:
                    raise ValueError(f"manoeuvre of {b.name!r} at day {m.time_days:g} is outside the scenario (0 to {end:g} days, "
                                     f"{self.start_epoch} to {self.end})")
            for a in b.accel_noise:
                if a.end_days is not None and a.end_days > end + 1e-9:
                    raise ValueError(f"random accelerations of {b.name!r} end at day {a.end_days:g}, after the scenario ({end:g} days)")
        for k, ev in enumerate(self.events):
            late = [t for t in ev.times_days if not 0.0 < t <= end + 1e-9]
            if late:
                raise ValueError(f"events[{k}] has times {late} days outside the scenario (0 to {end:g} days)")
            if ev.first_day is not None and ev.first_day > end:
                raise ValueError(f"events[{k}]: `first_day` {ev.first_day:g} is after the end of the scenario ({end:g} days)")

    def with_duration(self, days: float) -> "Scenario":
        """Copy with another length (the end epoch follows)."""
        return replace(self, duration_days=days)

    def with_end_epoch(self, end_epoch) -> "Scenario":
        """Copy with another end epoch (the length follows)."""
        return replace(self, end_epoch=end_epoch, duration_days=None)

    @property
    def end(self) -> str:
        """End of the scenario: ISO UTC string (`start_epoch` + `duration_days`)."""
        return _epoch.add_days(self.start_epoch, self.duration_days)

    @property
    def gmst_deg(self) -> float:
        """Greenwich mean sidereal time at the start epoch [deg]: the Earth's rotation angle at t = 0."""
        return _epoch.gmst_deg(self.start_epoch)

    @property
    def station_names(self) -> tuple:
        return tuple(s.name for s in self.stations)

    @property
    def body_names(self) -> tuple:
        """Names of the bodies in the order of their numbers: the spacecraft, then (proximity) the small body."""
        return tuple(b.name for b in self.spacecraft) + ((self.small_body.name,) if self.small_body is not None else ())

    @property
    def manoeuvres(self) -> tuple:
        """All manoeuvres of all bodies, each with its `body_index` set (read-only; they are set on `SpacecraftSettings.manoeuvres`)."""
        return tuple(replace(m, body_index=i) for i, b in enumerate(self.spacecraft) for m in b.manoeuvres)

    @property
    def accel_noise(self) -> tuple:
        """All random-acceleration entries of all bodies, each with its `body_index` set (read-only)."""
        return tuple(replace(a, body_index=i) for i, b in enumerate(self.spacecraft) for a in b.accel_noise)

    def vary(self, index: int = 0, **changes) -> "Scenario":
        """Copy with some TrackingSettings fields of tracking[index] replaced."""
        trk = list(self.tracking)
        trk[index] = replace(trk[index], **changes)
        return replace(self, tracking=tuple(trk))

    # --- edits of a scenario: each returns a modified copy ------------------------------------------------------------
    def drop_passes(self, index: int = 0, *numbers: int) -> "Scenario":
        """Copy in which passes number `numbers` (1-based, as in `TrackingSettings.missing_passes`) of tracking[index] are lost."""
        t = self.tracking[index]
        return self.vary(index, missing_passes=tuple(sorted(set(t.missing_passes) | set(numbers))))

    def degrade(self, index: int = 0, factor: float = 2.0) -> "Scenario":
        """Copy in which the Doppler and range noise (`doppler_sigma_kms`, `range_sigma_km`) of tracking[index] is `factor` times larger."""
        t = self.tracking[index]
        return self.vary(index, doppler_sigma_kms=t.doppler_sigma_kms * factor, range_sigma_km=t.range_sigma_km * factor)

    def vary_link(self, index: int = 0, **changes) -> "Scenario":
        """Copy with some LinkSettings fields of links[index] replaced."""
        links = list(self.links)
        links[index] = replace(links[index], **changes)
        return replace(self, links=tuple(links))

    def vary_event(self, index: int = 0, **changes) -> "Scenario":
        """Copy with some EventSettings fields of events[index] replaced."""
        events = list(self.events)
        events[index] = replace(events[index], **changes)
        return replace(self, events=tuple(events))

    def degrade_event(self, index: int = 0, factor: float = 2.0) -> "Scenario":
        """Copy in which the noise `sigma` of events[index] is `factor` times larger."""
        return self.vary_event(index, sigma=self.events[index].sigma * factor)

    def add_station(self, station: "StationSettings", **tracking) -> "Scenario":
        """Copy with a further station. With `tracking` fields (e.g. `pass_hours=4.0`) a tracking entry for it is added too, copying the
        first tracking entry of the scenario and overriding those fields."""
        out = replace(self, stations=tuple(self.stations) + (station,))
        if tracking:
            out = out.add_tracking(replace(self.tracking[0], station=station.name, **tracking))
        return out

    def add_tracking(self, tracking: "TrackingSettings") -> "Scenario":
        """Copy with a further tracking entry."""
        return replace(self, tracking=tuple(self.tracking) + (tracking,))

    def add_link(self, link: "LinkSettings") -> "Scenario":
        """Copy with a further inter-body link."""
        return replace(self, links=tuple(self.links) + (link,))

    def add_event(self, event: "EventSettings") -> "Scenario":
        """Copy with a further discrete observation (event)."""
        return replace(self, events=tuple(self.events) + (event,))

    def with_spacecraft(self, body: str | None = None, **changes) -> "Scenario":
        """Copy with fields of one spacecraft changed, e.g. `scn.with_spacecraft(dynamics="kepler")` or
        `scn.with_spacecraft("beta", j2=True)`; name the spacecraft when there is more than one."""
        return self._edit_body(body, **changes)

    def with_manoeuvres(self, *manoeuvres: "ManoeuvreSettings", body: str | None = None) -> "Scenario":
        """Copy in which the body `body` (a name; None: the spacecraft) has exactly these manoeuvres."""
        return self._edit_body(body, manoeuvres=tuple(manoeuvres))

    def with_accel_noise(self, *noise: "AccelerationNoiseSettings", body: str | None = None) -> "Scenario":
        """Copy in which the body `body` (a name; None: the spacecraft) has exactly these random-acceleration entries."""
        return self._edit_body(body, accel_noise=tuple(noise))

    def _edit_body(self, body, **changes) -> "Scenario":
        if body is None and len(self.spacecraft) != 1:
            raise ValueError(f"name the spacecraft (`body=...`); the scenario has {list(self.body_names)}")
        if body is not None and body not in (names := [b.name for b in self.spacecraft]):
            raise ValueError(f"no spacecraft named {body!r}; the scenario has {names}")
        return replace(self, spacecraft=tuple(replace(b, **changes) if body is None or b.name == body else b for b in self.spacecraft))

    @property
    def proximity(self) -> bool:
        """True for a scenario whose spacecraft moves relative to the small body from the start. False when there is no small body, and when the
        spacecraft only arrives at it after a heliocentric cruise (`chain` is a `core.compile.Handover`)."""
        return self.small_body is not None and not getattr(self.chain, "handover", False)

    @property
    def t_end(self) -> float:
        return self.duration_days * DAY

    @property
    def n_bodies(self) -> int:
        return len(self.body_names)


def body_scenario(scn: Scenario, i: int) -> Scenario:
    """Single-body scenario of body i (0 = `spacecraft`): the geometry (transits, visibility) of that body. In a proximity scenario the body after
    the spacecraft is the small body, a heliocentric Kepler body at its own state; the spacecraft itself stays as it is (its nominal motion
    is taken from the core's trajectory, relative to the small body)."""
    nb = len(scn.spacecraft)
    if scn.small_body is not None and i == nb:
        from .proximity import small_body_state
        sb, sp = scn.small_body, scn.spacecraft[0]
        x = small_body_state(sb)
        kw = dict(name=sb.name, dynamics="kepler", cartesian=tuple(float(c) for c in x), kepler=None, keprad=None, origin="sun", axes="ecliptic",
                  prior_sigma=(1.0, 1e-6), prior_elements_sigma=None, prior_covariance=None, srp=None, manoeuvres=(), accel_noise=())
        return replace(scn, small_body=None, spacecraft=(replace(sp, **kw),), links=(),
                       tracking=tuple(replace(t, body=sb.name) for t in scn.tracking), events=tuple(replace(e, body=sb.name) for e in scn.events))
    if i == 0 and nb == 1:
        return scn
    if not 0 <= i < nb:
        raise ValueError(f"body {i} does not exist: the scenario has {scn.n_bodies} bodies")
    sc_ = scn.spacecraft[i]
    return replace(scn, spacecraft=(replace(sc_, manoeuvres=(), accel_noise=()),), links=(),
                   tracking=tuple(replace(t, body=sc_.name) for t in scn.tracking), events=tuple(replace(e, body=sc_.name) for e in scn.events))
