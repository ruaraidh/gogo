"""Scenario facade and knowledge-evolution evaluation.

The settings live in `settings`, model construction in `model`, pass scheduling in `schedule`; this module re-exports
them all (so `gogo.scenario.X` keeps working) and adds the reference-solver passes and events, the `Evolution`
container and the evaluation and description functions.

A `Scenario` bundles everything that defines a study: the spacecraft cruise geometry, the
ground stations, and the tracking schedule/accuracy. Everything is a frozen dataclass, so a
variant is one `replace(...)` away (see `Scenario.vary`).

Conventions
-----------
* Time is seconds since the epoch t = 0 (the epoch of the estimated state).
* Passes are centred on the spacecraft's meridian transit at the station and repeat every
  sidereal day. Windows are clipped to [0, duration].
* Knowledge-evolution curves are *always* sampled on a regular grid AND at the start and end of
  every pass; the value at a pass start is the knowledge just before it, at a pass end just
  after it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import reference as ref
from .settings import *   # noqa: F401,F403
from .model import *      # noqa: F401,F403
from .schedule import *   # noqa: F401,F403
from .settings import (SIDEREAL_DAY, HOUR, DAY, TWO_PI, SpacecraftSettings, EarthSettings, StationSettings,
                       TrackingSettings, LinkSettings, EventSettings, Scenario, body_scenario,
                       ManoeuvreSettings, AccelerationNoiseSettings)
_LEGACY = ("SpacecraftSettings", "EarthSettings", "StationSettings", "TrackingSettings", "LinkSettings", "EventSettings",
           "ManoeuvreSettings", "AccelerationNoiseSettings", "FlybySettings", "SmallBodySettings", "SrpSettings", "Scenario")
_legacy = {n: globals().pop(n) for n in _LEGACY if n in globals()}   # annotations only; see __getattr__ below
from .model import _earth_orbit, _prior_factor, build_model, epoch_for_first_transit, initial_state, companion
from .schedule import (build_model as _nominal_model, _orbit_centres, _orbit_windows, ELEVATION_KNOTS, all_windows, best_common_time, elevation_deg,
                       elevation_factor, first_transit, link_windows, numbered_windows, orbit_slots, pass_geometry,
                       pass_profile, pass_windows, sin_elevation, transit_times, visible_around, visible_interval)


def _shared_group(trk, ti, obs, a, table):
    """(group id, sigma) of the shared bias of a pass, or (-1, None): one group per (tracking entry, observable, chunk)."""
    sig = trk.shared_doppler_bias_sigma_kms if obs == "doppler" else trk.shared_range_bias_sigma_km
    if sig is None:
        return -1, None
    chunk = 0 if trk.shared_bias_every_days is None else int(a // (trk.shared_bias_every_days * DAY))
    return table.setdefault((ti, obs, chunk), len(table)), sig


def build_passes(scn: Scenario):
    """Reference-solver passes (range and/or Doppler per window, then the inter-body links). Passes that share a
    bias carry the same `group` (engine only)."""
    ps, models, table = [], {}, {}
    for ti, trk in enumerate(scn.tracking):
        sub = body_scenario(scn, trk.body_index)
        if trk.elevation_weighting and trk.body_index not in models:
            models[trk.body_index] = _nominal_model(sub)
        for number, a, b in numbered_windows(sub, trk):
            prof = pass_profile(sub, trk, number, a, b, models.get(trk.body_index))
            if trk.track_doppler:
                g, gs = _shared_group(trk, ti, "doppler", a, table)
                ps.append(ref.Pass(trk.station_index, "doppler", a, b, trk.doppler_sigma_kms,
                                   trk.sample_s, trk.doppler_bias_sigma_kms, profile=prof, body=trk.body_index, group=g, group_sigma=gs,
                                   latency=trk.latency_s, batch=trk.arrival == "batch"))
            if trk.track_range:
                g, gs = _shared_group(trk, ti, "range", a, table)
                ps.append(ref.Pass(trk.station_index, "range", a, b, trk.range_sigma_km,
                                   trk.sample_s, trk.range_bias_sigma_km, profile=prof, body=trk.body_index, group=g, group_sigma=gs,
                                   latency=trk.latency_s, batch=trk.arrival == "batch"))
    for lk in scn.links:
        if lk.body_a_index == lk.body_b_index:
            raise ValueError(f"link between {lk.body_a!r} and {lk.body_b!r}: need two different bodies of {scn.body_names}")
        for _, a, b in link_windows(scn, lk):
            for name, sig, bias in (("isl_range", lk.range_sigma_km, lk.range_bias_sigma_km),
                                    ("isl_rate", lk.rate_sigma_kms, lk.rate_bias_sigma_kms),
                                    ("isl_angles", lk.angle_sigma_rad, lk.angle_bias_sigma_rad)):
                if sig is not None:
                    ps.append(ref.Pass(0, name, a, b, sig, lk.sample_s, bias, body=lk.body_a_index, body2=lk.body_b_index,
                                   latency=lk.latency_s, batch=lk.arrival == "batch"))
    return ps


def event_times(scn: Scenario, ev: EventSettings) -> np.ndarray:
    """Epochs [s] of one EventSettings entry, inside (0, duration]."""
    ev = replace(scn, events=(ev,)).events[0]          # resolves the station names of an entry that is not in the scenario
    if ev.observable == "landmark":
        return _landmark_times(scn, ev)
    model = _nominal_model(scn) if (ev.visibility_mask_deg is not None or scn.spacecraft[0].dynamics in ("kepler", "proximity")) else None
    if ev.times_days:
        t = np.asarray(ev.times_days, float) * DAY
        if ev.visibility_mask_deg is not None:
            s0 = np.sin(np.radians(ev.visibility_mask_deg))
            t = np.array([x for x in t if all(sin_elevation(model, st, x)[0] >= s0 for st in ev.station_indices)])
    elif ev.every_days:
        days = ev.first_day + ev.every_days * np.arange(int(scn.duration_days / ev.every_days) + 1)
        days = days[days <= scn.duration_days]
        tc = transit_times(scn, ev.station_indices[0], model) if ev.station_indices else None
        centre = lambda d: tc[min(int(round(d)), len(tc) - 1)]
        if ev.visibility_mask_deg is not None:
            t = np.array([x for x in (best_common_time(model, ev.station_indices, centre(d), ev.visibility_mask_deg)
                                      for d in days) if x is not None])
        elif ev.transit_offset_hours is not None and ev.station_indices:
            t = np.array([centre(d) for d in days]) + ev.transit_offset_hours * HOUR
        else:
            t = days * DAY
    else:
        t = np.zeros(0)
    t = np.asarray(t, float)
    return np.sort(t[(t > 0) & (t <= scn.t_end)])


LANDMARK_MASK_DEG = 30.0


def landmark_elevation_deg(scn: Scenario, k: int, t) -> np.ndarray:
    """(n,) elevation [deg] of the nominal spacecraft above the horizon of landmark `k` (a sphere about the Moon's centre: the local vertical
    is the landmark's direction), at the times `t` [s]."""
    from .ephemeris import moon_point
    from .epoch import seconds_past_j2000
    lmk = scn.landmarks[k]
    t = np.atleast_1d(np.asarray(t, float))
    pos = moon_point(np.radians(lmk.lat_deg), np.radians(lmk.lon_deg), lmk.radius_km, seconds_past_j2000(scn.start_epoch), t)
    r, _ = _nominal_model(scn).spacecraft(t)
    d = r - pos
    up = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    return np.degrees(np.arcsin(np.einsum("ij,ij->i", d, up) / np.linalg.norm(d, axis=1)))


def _landmark_times(scn: Scenario, ev: EventSettings) -> np.ndarray:
    """Epochs [s] of the observations of a landmark: the times asked for (`times_days`, or the series `first_day` + k `every_days`) at which the
    spacecraft is above the landmark's horizon by at least `visibility_mask_deg` (default 30 deg); the others are dropped."""
    if ev.times_days:
        t = np.asarray(ev.times_days, float) * DAY
    elif ev.every_days:
        days = ev.first_day + ev.every_days * np.arange(int(scn.duration_days / ev.every_days) + 1)
        t = days[days <= scn.duration_days] * DAY
    else:
        t = np.zeros(0)
    t = t[(t > 0) & (t <= scn.t_end)]
    if len(t) == 0:
        return t
    mask = LANDMARK_MASK_DEG if ev.visibility_mask_deg is None else ev.visibility_mask_deg
    return np.sort(t[landmark_elevation_deg(scn, ev.landmark_index, t) >= mask])


def build_events(scn: Scenario):
    """Reference-solver events (`reference.Event`), time-sorted."""
    out = []
    for ev in scn.events:
        nst = ref.OBSERVABLE_INFO[ev.observable][1]
        if len(ev.station_indices) != nst:
            raise ValueError(f"{ev.observable!r} needs {nst} station(s), got {tuple(ev.stations or ())}")
        slots = (ev.landmark_index,) if ev.observable == "landmark" else tuple(ev.station_indices)    # a landmark takes the station slot
        out += [ref.Event(ev.observable, slots, float(t), ev.sigma, ev.body_index, ev.latency_s) for t in event_times(scn, ev)]
    return sorted(out, key=lambda e: e.t)


# ---------------------------------------------------------------------------- knowledge
def clip_passes(passes, t):
    """Passes (truncated) containing only the data available at time t."""
    return [ref.Pass(p.station, p.observable, p.a, min(p.b, t), p.sigma, p.dt_ref, p.sigma_bias,
                     p.profile, p.b if p.b_full is None else p.b_full, p.station2, p.body, p.body2, p.group, p.group_sigma)
            for p in passes if p.a < t]


def knowledge_at(model: ref.CruiseModel, passes, t: float, dt: float = 60.0, events=()):
    """1-sigma position knowledge at time t using data up to t: (line of sight, plane of sky RSS) [km]."""
    ev = [e for e in events if e.t <= t]
    return ref.knowledge_from_covariance(model, ref.covariance(model, clip_passes(passes, t), dt=dt, events=ev), t)


def sample_times(windows, t_end: float, grid_s: float = 2 * HOUR, events=()):
    """Evaluation times: a regular grid UNION the start and end of every pass UNION every event epoch
    (and one second before it, so that the jump of the point mass is resolved). `events` are epochs [s]."""
    edges = np.array([x for w in windows for x in w], float)
    ev = np.array([x for e in events for x in (e - 1.0, e)], float)
    t = np.unique(np.concatenate([np.arange(grid_s, t_end + 1e-9, grid_s), edges, ev]))
    return t[(t > 0) & (t <= t_end + 1e-9)]


@dataclass
class Evolution:
    t: np.ndarray            # s
    sigma_los: np.ndarray    # km
    sigma_sky: np.ndarray    # km
    windows: list            # [(start, end)] passes
    label: str = ""
    events: list = field(default_factory=list)   # epochs [s] of discrete events (drawn as markers)
    sigma_rtn: np.ndarray = None  # (T, 3) radial, along-track, cross-track 1-sigma [km]
    P: np.ndarray = None          # (T, 6, 6) full state covariance [km, km/s] (only with `evolution(..., covariance=True)`);
                                  # (T, 6 N, 6 N) for N bodies (body i at [6 i : 6 i + 6])
    x_nom: np.ndarray = None      # (T, 6) nominal state at the sample times ((T, 6 N) for N bodies)
    mu: float | None = None       # gravitational parameter of the dynamics (None for cruise)
    names: tuple = ("spacecraft",)  # body names, in the order of the blocks of `P` (the scenario's `body_names`)

    def table(self) -> str:
        """The knowledge at the end of every pass (sigma of the plane of the sky and of the line of sight [km])."""
        lines = [f"{self.label or 'knowledge'}: {len(self.windows)} passes", " pass   start[d]     end[d]   sky at end [km]   los at end [km]"]
        for k, (a, b) in enumerate(self.windows, 1):
            i = min(int(np.searchsorted(self.t, b)), len(self.t) - 1)
            lines.append(f"{k:5d}   {a / DAY:8.2f}   {b / DAY:8.2f}   {self.sigma_sky[i]:15.4g}   {self.sigma_los[i]:15.4g}")
        return "\n".join(lines)

    def plot(self, title: str | None = None):
        """The figure of the knowledge through time (plane of the sky and line of sight), drawn with the plot conventions: sampled at the start and end of
        every pass, solid in full colour during passes and lighter, solid, between them. Returns the matplotlib figure."""
        from . import viz
        viz.apply_style()
        return viz.evolution_figure([self], title or self.label or "Knowledge evolution")

    def index(self, body: str) -> int:
        """Position of a body (by name) in the covariance blocks."""
        if body not in self.names:
            raise ValueError(f"no body named {body!r}; the scenario has {list(self.names)}")
        return self.names.index(body)

    def covariance(self):
        """`metrics.StateCovariance` of the whole evolution (RTN sigmas, correlations, principal axes, elements)."""
        if self.P is None:
            raise ValueError("this evolution was computed without the full covariance: use evolution(..., covariance=True)")
        return self.body()

    @property
    def n_bodies(self) -> int:
        return 1 if self.P is None else self.P.shape[-1] // 6

    def body(self, body: str | None = None):
        """`metrics.StateCovariance` of a body (by name; None = the spacecraft), its own knowledge."""
        if self.P is None:
            raise ValueError("this evolution was computed without the full covariance: use evolution(..., covariance=True)")
        from .metrics import StateCovariance, body_block
        i = 0 if body is None else self.index(body)
        return StateCovariance(body_block(self.P, i), self.x_nom[..., 6 * i:6 * i + 6], self.mu, self.t)

    def relative(self, body_i: str, body_j: str):
        """`metrics.StateCovariance` of the relative state x_j - x_i of two bodies (by name), with the RTN axes of body i: the
        knowledge of where j is with respect to i (the cross-covariance counts: common errors cancel)."""
        if self.P is None:
            raise ValueError("this evolution was computed without the full covariance: use evolution(..., covariance=True)")
        from .metrics import StateCovariance, relative_covariance
        i, j = self.index(body_i), self.index(body_j)
        return StateCovariance(relative_covariance(self.P, i, j), self.x_nom[..., 6 * i:6 * i + 6], self.mu, self.t, relative=True)

    @property
    def sigma_radial(self):
        return self.sigma_rtn[:, 0]

    @property
    def sigma_along(self):
        return self.sigma_rtn[:, 1]

    @property
    def sigma_cross(self):
        return self.sigma_rtn[:, 2]

    def at(self, t):
        i = int(np.argmin(np.abs(self.t - t)))
        return self.sigma_los[i], self.sigma_sky[i]

    def pass_table(self):
        """Per pass: knowledge just before the start and just after the end."""
        rows = []
        for k, (a, b) in enumerate(self.windows, 1):
            i0, i1 = int(np.searchsorted(self.t, a)), int(np.searchsorted(self.t, b))
            rows.append((k, a / DAY, b / DAY, self.sigma_sky[i0], self.sigma_sky[i1],
                         self.sigma_los[i0], self.sigma_los[i1]))
        return rows


def _core_sigma(scn: Scenario, t: float):
    """(5,) sigmas of the redesigned engine at time t (los, sky, R, T, N)."""
    from .core.analysis import sigma_at
    from .core.compile import compile_model
    model, src = compile_model(scn)
    return np.asarray(sigma_at(model, src, t))


def knowledge_rtn(scn: Scenario, t: float, engine: str = "core"):
    """(sigma_R, sigma_T, sigma_N) [km] at time t with the data available up to t: radial, along-track and
    cross-track position knowledge relative to the nominal trajectory (R = r/|r|, N = r x v/|r x v|, T = N x R)."""
    if engine == "core":
        return tuple(float(x) for x in _core_sigma(scn, t)[2:])
    model = build_model(scn)
    ev = [e for e in build_events(scn) if e.t <= t]
    return ref.rtn_from_covariance(model, ref.covariance(model, clip_passes(build_passes(scn), t), events=ev), t)


def knowledge(scn: Scenario, t: float, engine: str = "core"):
    """(sigma_los, sigma_sky) [km] at time t with the data available up to t."""
    if engine == "core":
        los, sky = _core_sigma(scn, t)[:2]
        return float(los), float(sky)
    return knowledge_at(build_model(scn), build_passes(scn), t, events=build_events(scn))


def model_mu(scn: Scenario):
    """Gravitational parameter of the dynamics (None for the cruise model)."""
    dyn = scn.spacecraft[0].dynamics
    return None if dyn == "cruise" else (ref.MU_SUN if dyn in ("kepler", "proximity") else ref.MU_MOON if dyn == "lunar" else ref.MU_EARTH)


def state_covariance(scn: Scenario, t: float, body: str | None = None, relative_to: str | None = None):
    """`metrics.StateCovariance` at time t with the data available up to t: of `body` (a name; None = the spacecraft) or, with
    `relative_to` = a body name, of the relative state of `body` with respect to that body (RTN axes of that body)."""
    from .metrics import StateCovariance, body_block, relative_covariance
    from .core import information as I
    from .core.compile import compile_model
    m, src = compile_model(scn)
    P = np.asarray(I.state_covariance(m, src, t))
    x = np.asarray(m.trajectory.x_and_psi(t)[0])
    names = scn.body_names
    for nm in (body, relative_to):
        if nm is not None and nm not in names:
            raise ValueError(f"no body named {nm!r}; the scenario has {list(names)}")
    body = 0 if body is None else names.index(body)
    if relative_to is None:
        return StateCovariance(body_block(P, body), x[6 * body:6 * body + 6], model_mu(scn), t)
    i = names.index(relative_to)
    return StateCovariance(relative_covariance(P, i, body), x[6 * i:6 * i + 6], model_mu(scn), t, relative=True)


def _reference_limits(scn: Scenario) -> None:
    if any(a.correlation_hours is not None for a in scn.accel_noise):
        raise NotImplementedError("the reference solver models independent accelerations only: correlated accelerations (correlation_hours) are evaluated by the core engine")
    if any(m.error.sigma_time_s for m in scn.manoeuvres):
        raise NotImplementedError("the reference solver models manoeuvres at fixed times: manoeuvre time errors (sigma_time_s) are evaluated by the core engine")
    if any(a.axes == "rtn" for a in scn.accel_noise):
        raise NotImplementedError("the reference solver models inertial accelerations only: accelerations in RTN axes (axes='rtn') are evaluated by the core engine")


def evolution(scn: Scenario, grid_hours: float = 2.0, label: str = "", engine: str = "core", covariance: bool = False) -> Evolution:
    """Knowledge evolution sampled on a grid and at every pass edge.

    engine 'core' (default): the engine of `gogo.core` (trajectory chain, arrival rule, accumulator): accurate to ~1e-6 or better at every
    epoch, evaluates data latency (`latency_s`, `arrival` of the tracking, link and event settings), manoeuvres and random accelerations
    in a flyby, correlated accelerations.
    engine 'reference': the slow float64 Phase 0 solver (loses accuracy, ~1e-2, where the normal
    matrix is extremely ill-conditioned, e.g. right after the first pass)."""
    if engine == "core":
        from .core.evolution import evolution as core_evolution
        return core_evolution(scn, grid_hours, label, covariance)
    _reference_limits(scn)
    wins = all_windows(scn)
    evs = build_events(scn)
    ev_t = [e.t for e in evs]
    t = sample_times(wins, scn.t_end, grid_hours * HOUR, ev_t)
    model, passes = build_model(scn), build_passes(scn)
    if any(p.latency or p.batch for p in passes) or any(e.latency for e in evs):
        raise NotImplementedError("latency and batch arrival are evaluated by the core engine: `engine='core'`")
    P = [ref.covariance(model, clip_passes(passes, x), events=[e for e in evs if e.t <= x]) for x in t]
    k = np.array([ref.knowledge_from_covariance(model, p, x) for p, x in zip(P, t)])
    rtn = np.array([ref.rtn_from_covariance(model, p, x) for p, x in zip(P, t)])
    out = Evolution(t, k[:, 0], k[:, 1], wins, label, ev_t, rtn)
    if covariance:
        out.P = np.array([ref.state_covariance(model, p, x) for p, x in zip(P, t)])
        out.x_nom = np.array([np.concatenate([a[0] for a in model.spacecraft(np.array([x]), model.p_nom)]) for x in t])
        out.mu = model_mu(scn)
    return out


def _prior_text(sp: SpacecraftSettings) -> str:
    if sp.prior_sigma is not None:
        return f"position {sp.prior_sigma[0]:g} km/axis, velocity {sp.prior_sigma[1] * 1e3:g} m/s/axis"
    if sp.prior_elements_sigma is not None:
        return f"Kepler elements ({sp.prior_elements_kind}) {tuple(sp.prior_elements_sigma)}, a correlated state prior"
    return "full 6 x 6 covariance of the state"


def describe(scn: Scenario) -> str:
    """Human-readable summary of a scenario's settings."""
    sc_ = scn.spacecraft[0]
    lines = [f"Epoch        {scn.start_epoch} to {scn.end} UTC ({scn.duration_days:g} d); Greenwich sidereal angle at the start {scn.gmst_deg:.2f} deg"]
    if sc_.dynamics == "geo":
        m = build_model(scn)
        a, e, n, _ = ref.kepler_elements(m.p_nom[:3], m.p_nom[3:], m.mu)
        h = np.cross(m.p_nom[:3], m.p_nom[3:])
        inc = np.degrees(np.arccos(h[2] / np.linalg.norm(h)))
        lines.append(f"Spacecraft   Earth orbit, perigee {a * (1 - e) / ref.R_EARTH:g} / apogee {a * (1 + e) / ref.R_EARTH:g} Earth radii "
                     f"(geocentric), inclination {inc:g} deg (equator), period {2 * np.pi / n / HOUR:.2f} h, e = {e:.3f}")
        if m.j2:
            od, wd, Md = ref.secular_j2_rates(m.p_nom[:3], m.p_nom[3:], m.mu, m.j2, m.req)
            lines.append(f"Dynamics     + secular J2 (J2 = {m.j2:.5g}): node {np.degrees(od) * DAY:+.4f} deg/d, perigee {np.degrees(wd) * DAY:+.4f} deg/d, "
                         f"anomalistic period {2 * np.pi / Md / HOUR:.3f} h")
    elif sc_.dynamics == "lunar":
        x = initial_state(scn, origin="moon")
        a, e, n, _ = ref.kepler_elements(x[:3], x[3:], ref.MU_MOON)
        h = np.cross(x[:3], x[3:])
        inc = np.degrees(np.arccos(h[2] / np.linalg.norm(h)))
        lines.append(f"Spacecraft   lunar orbit, periapsis {a * (1 - e) - ref.R_MOON:.1f} / apoapsis {a * (1 + e) - ref.R_MOON:.1f} km altitude, "
                     f"inclination {inc:g} deg (Earth's equator), period {2 * np.pi / n / HOUR:.2f} h, e = {e:.3f}; two-body about the Moon")
    elif scn.proximity:
        from . import proximity
        a = proximity.asteroid_view(scn.small_body, sc_)
        x0 = initial_state(scn)
        rng0 = float(np.linalg.norm(x0[:3]))
        ra0, dec0 = float(np.degrees(np.arctan2(x0[1], x0[0])) % 360.0), float(np.degrees(np.arcsin(x0[2] / rng0)))
        xa, xr = proximity.body_state(a), proximity.relative_state(a)
        with np.errstate(invalid="ignore"):                        # a hyperbolic relative orbit has no period
            _, e_r, n_r, _ = ref.kepler_elements(xr[:3], xr[3:], a.gm_km3s2)
        energy = 0.5 * xr[3:] @ xr[3:] - a.gm_km3s2 / np.linalg.norm(xr[:3])
        orbit = (f"relative orbit e = {e_r:.3f}, period {2 * np.pi / n_r / DAY:.2f} d" if energy < 0
                 else f"hyperbolic with respect to the body, v = {np.linalg.norm(xr[3:]) * 1e5:.1f} cm/s")
        lines.append(f"Small body   heliocentric orbit at {np.linalg.norm(xa[:3]) / 1.495978707e8:.2f} AU from the Sun, {rng0 / 1.495978707e8:.2f} AU from the "
                     f"Earth (RA {ra0:.1f}, Dec {dec0:.1f} deg); prior {a.position_sigma_km:g} km, {a.velocity_sigma_kms * 1e3:g} m/s per axis"
                     if a.covariance is None and a.elements_sigma is None else
                     f"Small body   heliocentric orbit at {np.linalg.norm(xa[:3]) / 1.495978707e8:.2f} AU from the Sun, {rng0 / 1.495978707e8:.2f} AU from the "
                     f"Earth (RA {ra0:.1f}, Dec {dec0:.1f} deg); prior in elements/covariance")
        several = len(scn.spacecraft) > 1
        for sp_ in scn.spacecraft:                                   # several spacecraft: one line each, on their own arcs about the body
            a = proximity.asteroid_view(scn.small_body, sp_)
            xr = proximity.relative_state(a)
            with np.errstate(invalid="ignore"):
                _, e_r, n_r, _ = ref.kepler_elements(xr[:3], xr[3:], a.gm_km3s2)
            energy = 0.5 * xr[3:] @ xr[3:] - a.gm_km3s2 / np.linalg.norm(xr[:3])
            orbit = (f"relative orbit e = {e_r:.3f}, period {2 * np.pi / n_r / DAY:.2f} d" if energy < 0
                     else f"hyperbolic with respect to the body, v = {np.linalg.norm(xr[3:]) * 1e5:.1f} cm/s")
            lines.append(f"Spacecraft   {sp_.name + ': ' if several else ''}{np.linalg.norm(xr[:3]):.2f} km from the body, {orbit}; "
                         f"relative prior {a.rel_position_sigma_km * 1e3:g} m, {a.rel_velocity_sigma_kms * 1e6:g} mm/s per axis")
        srp_ = "; ".join(f"{sp_.name}: Cr = {sp_.srp.cr:g} +- {sp_.srp.cr_sigma:g}, area/mass {sp_.srp.area_to_mass_m2kg:g} m^2/kg" for sp_ in scn.spacecraft)
        lines.append(f"Dynamics     point-mass gravity of the body, GM = {a.gm_km3s2:.3g} km^3/s^2 (prior {a.gm_rel_sigma:.0%}) + cannonball SRP, "
                     + (f"{srp_} (estimated: GM, the Cr of each)" if several else
                        f"Cr = {a.cr:g} +- {a.cr_sigma:g}, area/mass {a.area_to_mass_m2kg:g} m^2/kg (estimated: GM, Cr)"))
    elif scn.flyby is not None:
        from . import flyby
        d, fl = flyby.design(scn), scn.flyby
        lines.append(f"Spacecraft   heliocentric arc to a {fl.planet} flyby: periapsis at day {fl.encounter_day:g}, v_inf {fl.v_inf_kms:g} km/s, "
                     f"B = ({fl.b_t_km:g}, {fl.b_r_km:g}) km (B.T, B.R), periapsis radius {d.periapsis_km:.0f} km "
                     f"({d.periapsis_km - d.radius_km:.0f} km altitude), turn {d.turn_deg:.1f} deg")
        lines.append(f"Patched conic  planetocentric arc from day {d.t_in / DAY:.2f} to day {d.t_out / DAY:.2f}; state at the epoch "
                     f"{np.linalg.norm(d.p0[:3]) / 1.495978707e8:.2f} AU from the Sun")
    else:
      x0 = initial_state(scn)
      rng0 = float(np.linalg.norm(x0[:3]))
      lines.append(f"Spacecraft   range {rng0:.3g} km ({rng0 / 1.495978707e8:.2f} AU) from the Earth, "
                   f"RA {np.degrees(np.arctan2(x0[1], x0[0])) % 360.0:.1f} deg, Dec {np.degrees(np.arcsin(x0[2] / rng0)):.1f} deg, v = {tuple(float(f'{c:.4g}') for c in x0[3:])} km/s")
    if not scn.proximity:
        lines.append(f"Prior (1s)   {_prior_text(sc_)}")
    for s in scn.stations:
        lines.append(f"Station      {s.name}: lat {s.lat_deg:.1f} deg, lon {s.lon_deg:.1f} deg E")
    for trk in scn.tracking:
        st = scn.stations[trk.station_index].name + (f" (body {scn.body_names[trk.body_index]})" if trk.body_index else "")
        w = pass_windows(scn, trk)
        length = "whole visible arc" if trk.pass_hours is None else (
            f"{trk.pass_hours:g} h" + (" at most" if trk.elevation_mask_deg is not None else ""))
        where = "centred on meridian transit" + (f" {trk.offset_hours:+g} h" if trk.offset_hours else "")
        mask = "" if trk.elevation_mask_deg is None else f", above {trk.elevation_mask_deg:g} deg elevation"
        if trk.passes_per_orbit:
            slide = f", sliding up to +-{trk.slide_hours:g} h to the best visibility" if trk.slide_hours else ""
            lines.append(f"Tracking     {st}: {trk.passes_per_orbit} passes per orbit of {length}, first at mean anomaly "
                         f"{trk.orbit_phase_deg:g} deg{slide}{mask}, {len(w)} passes in {scn.duration_days:g} d")
        else:
          lines.append(f"Tracking     {st}: passes of {length} {where}{mask}, "
                       f"every sidereal day, {len(w)} passes in {scn.duration_days:g} d, "
                       f"first transit {first_transit(body_scenario(scn, trk.body_index), trk.station_index) / HOUR:.1f} h after epoch")
        obs = []
        if trk.track_doppler:
            b = "" if trk.doppler_bias_sigma_kms is None else f", per-pass bias {trk.doppler_bias_sigma_kms * 1e6:g} mm/s"
            obs.append(f"Doppler {trk.doppler_sigma_kms * 1e6:g} mm/s per {trk.sample_s:g} s{b}")
        if trk.track_range:
            b = "" if trk.range_bias_sigma_km is None else f", per-pass bias {trk.range_bias_sigma_km * 1e3:g} m"
            obs.append(f"range {trk.range_sigma_km * 1e3:g} m per {trk.sample_s:g} s{b}")
        lines.append("Observables  " + "; ".join(obs) + "  (1-sigma)")
        lines.append(f"Missing      {list(trk.missing_passes) if trk.missing_passes else 'none'}")
        wp = []
        if trk.weight_profile is not None:
            wp.append(f"profile {tuple(trk.weight_profile)} on every pass")
        wp += [f"pass {k}: {tuple(pr)}" for k, pr in trk.pass_profiles]
        if trk.elevation_weighting:
            wp.append("sin^2(elevation)")
        lines.append(f"Weight       {'; '.join(wp) if wp else 'constant inside each pass'}")
    for i, b in enumerate(scn.spacecraft[1:], 1):
        if scn.proximity:
            break
        dx = initial_state(scn, b) - initial_state(scn)
        lines.append(f"Body {i}       {b.name}: offset {tuple(float(f'{c:.4g}') for c in dx[:3])} km, {tuple(float(f'{c:.4g}') for c in dx[3:])} km/s from the spacecraft; prior "
                     f"{_prior_text(b)}")
    for mn in scn.manoeuvres:
        g = (f" + {mn.error.sigma_gain:.1%} gain" if mn.error.sigma_gain else "") + (f", time {mn.error.sigma_time_s:g} s" if mn.error.sigma_time_s else "")
        lines.append(f"Manoeuvre    {scn.body_names[mn.body_index]} at day {mn.time_days:g}: dv ({', '.join(f'{c:.4g}' for c in mn.dv_kms)}) km/s, execution error "
                     f"{mn.error.sigma_kms * 1e5:g} cm/s per axis{g}")
    for an in scn.accel_noise:
        size = (f"{an.sigma_kms2 * 1e12:g} nm/s^2 per axis" if np.ndim(an.sigma_kms2) == 0 else
                "(" + ", ".join(f"{x * 1e12:g}" for x in an.sigma_kms2) + ") nm/s^2") + (" (R, T, N)" if an.axes == "rtn" else "")
        lines.append(f"Accel noise  {scn.body_names[an.body_index]}: {size}, independent every {an.interval_hours:g} h"
                     f" (from day {an.start_days:g}" + ("" if an.end_days is None else f" to {an.end_days:g}") + ")")
    for lk in scn.links:
        obs = [f"{n} {s:g}" for n, s in (("range [km]", lk.range_sigma_km), ("rate [km/s]", lk.rate_sigma_kms),
                                         ("bearing [rad]", lk.angle_sigma_rad)) if s is not None]
        lines.append(f"Link         {lk.body_a} -> {lk.body_b}: {', '.join(obs)} per {lk.sample_s:g} s, "
                     f"{lk.duration_hours:g} h every {lk.period_hours:g} h, {len(link_windows(scn, lk))} windows")
    for ev in scn.events:
        t = event_times(scn, ev)
        names = " - ".join(scn.stations[i].name for i in ev.station_indices) if ev.station_indices else "(onboard)"
        lines.append(f"Events       {ev.observable} {names}: {len(t)} events, sigma {ev.sigma:g} per component"
                     + (f", first at day {t[0] / DAY:.2f}" if len(t) else "")
                     + ("" if ev.visibility_mask_deg is None else f", common elevation > {ev.visibility_mask_deg:g} deg"))
    return "\n".join(lines)


def __getattr__(name):
    """Legacy settings constructors are retired from this namespace: warn and serve them from `gogo.settings`."""
    if name in _legacy:
        import warnings
        warnings.warn(f"gogo.scenario.{name} is deprecated: build studies with gogo.Scenario (gogo.spec) or, for old "
                      f"code, gogo.spec.from_legacy(...); the legacy class lives on as gogo.settings.{name}",
                      DeprecationWarning, stacklevel=2)
        return _legacy[name]
    raise AttributeError(f"module 'gogo.scenario' has no attribute {name!r}")
