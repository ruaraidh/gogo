"""Pass scheduling: meridian transits, orbit-phase slots, visibility intervals, pass windows and weight profiles."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from . import reference as ref
from .settings import *   # noqa: F401,F403
from .settings import SIDEREAL_DAY, HOUR, DAY, TWO_PI, Scenario, TrackingSettings, LinkSettings, body_scenario
from .model import right_ascension_deg


def build_model(scn: Scenario, body: int = 0):
    """The nominal geometry of body `body` of `scn` for scheduling: the core's own trajectory (`gogo.core.nominal`), for every kind of motion."""
    from .core.nominal import nominal_model
    return nominal_model(scn, body)


def transit_times(scn: Scenario, station_index: int, model=None) -> np.ndarray:
    """Meridian-transit times [s] of the nominal spacecraft at a station, from just before t = 0 to the end.

    A transit is when the spacecraft's geocentric right ascension equals that of the station's zenith (the station turns with the Earth of the
    scenario environment, BODY:EARTH; both in ICRF axes: with the pole of date 0.2 deg from the ICRF pole this is the meridian to about 0.2 deg,
    under a minute of time). The spacecraft's right ascension is fixed ('cruise') or drifts ('kepler': the Earth and the spacecraft move). Every
    transit is solved by fixed-point iteration t <- t + wrap(RA(t) - zenith(t)) / Omega (RA changes by degrees per day, the zenith by 360 deg per day)."""
    from .ephemeris import Station
    from .epoch import seconds_past_j2000
    st = scn.stations[station_index]
    meridian = Station(np.radians(st.lat_deg), np.radians(st.lon_deg), st.radius_km, seconds_past_j2000(scn.start_epoch)).right_ascension
    model = None if scn.spacecraft[0].dynamics == "cruise" else (build_model(scn) if model is None else model)
    ra0 = np.radians(right_ascension_deg(scn)) if model is None else float(model.right_ascension(np.array([0.0]))[0])   # a flyby designs its state
    ra = (lambda t: np.full_like(t, ra0)) if model is None else model.right_ascension
    t0 = float(((ra0 - meridian(np.array([0.0]))[0]) % TWO_PI) / ref.OMEGA_EARTH)
    n = int(np.ceil(scn.t_end / SIDEREAL_DAY)) + 2
    t = t0 + SIDEREAL_DAY * np.arange(n)
    for _ in range(8):
        d = ra(t) - meridian(t)
        t = t + ((d + np.pi) % TWO_PI - np.pi) / ref.OMEGA_EARTH
    return t


def first_transit(scn: Scenario, station_index: int) -> float:
    """Time [s] of the first meridian transit of the spacecraft at a station (in [0, sidereal day))."""
    return float(transit_times(scn, station_index)[0])


def pass_windows(scn: Scenario, trk: TrackingSettings):
    """List of (start, end) [s] for every pass of one tracking entry, missing ones removed.
    Windows are clipped to [0, scenario duration]."""
    return [(a, b) for _, a, b in numbered_windows(body_scenario(scn, trk.body_index), trk)]


def link_windows(scn: Scenario, lk: LinkSettings):
    """[(number, start, end)] [s] of the windows of one inter-body link, missing ones removed."""
    out, k, t = [], 1, lk.start_hours * HOUR
    while t < scn.t_end:
        if k not in lk.missing_passes:
            out.append((k, t, min(t + lk.duration_hours * HOUR, scn.t_end)))
        k, t = k + 1, t + lk.period_hours * HOUR
    return out


def visible_interval(model, station: int, tc: float, mask_deg: float):
    """(rise, set) [s] of the nominal spacecraft above `mask_deg` elevation around the transit `tc`, or None when
    it does not clear the mask at transit (elevation peaks at transit). Spherical Earth, local vertical, no
    refraction. If it never sets within half a sidereal day the interval is cut there (circumpolar case)."""
    s0 = np.sin(np.radians(mask_deg))
    f = lambda t: float(sin_elevation(model, station, t)[0]) - s0
    if f(tc) < 0.0:
        return None
    lo, hi = tc - SIDEREAL_DAY / 2, tc + SIDEREAL_DAY / 2
    rise = lo if f(lo) >= 0.0 else brentq(f, lo, tc, xtol=1e-7)
    set_ = hi if f(hi) >= 0.0 else brentq(f, tc, hi, xtol=1e-7)
    return rise, set_


def orbit_slots(scn: Scenario, trk: TrackingSettings, model=None):
    """Nominal pass times [s] of an orbit-phase schedule (Earth orbiter): `passes_per_orbit` per revolution at mean
    anomalies orbit_phase_deg + k * 360 / passes_per_orbit, from the epoch to the end of the scenario."""
    model = build_model(scn) if model is None else model
    _, _, n, M0 = ref.kepler_elements(model.p_nom[:3], model.p_nom[3:], model.mu)
    if getattr(model, "j2", 0.0):                      # the mean anomaly advances at the J2-corrected rate
        n = ref.secular_j2_rates(model.p_nom[:3], model.p_nom[3:], model.mu, model.j2, model.req)[2]
    P, k = TWO_PI / n, trk.passes_per_orbit
    ph = np.radians(trk.orbit_phase_deg) + TWO_PI * np.arange(k) / k
    t = np.concatenate([((ph - M0) % TWO_PI) / n + P * j for j in range(int(np.ceil(scn.t_end / P)) + 1)])
    return np.sort(t[t <= scn.t_end])


def _orbit_centres(scn: Scenario, trk: TrackingSettings):
    """[(slot number, centre)] of the orbit-phase passes after sliding to the best visibility; passes that cannot
    clear the mask (or the horizon, when sliding) and missing ones are left out."""
    model = build_model(scn)
    h = 0.5 * (trk.pass_hours or 0.0) * HOUR
    s0 = np.sin(np.radians(trk.elevation_mask_deg)) if trk.elevation_mask_deg is not None else (
        0.0 if trk.slide_hours > 0 else -np.inf)
    out = []
    for k, c in enumerate(orbit_slots(scn, trk, model), 1):
        if k in trk.missing_passes:
            continue
        if trk.slide_hours > 0 or np.isfinite(s0):
            cand = c + np.arange(-trk.slide_hours * HOUR, trk.slide_hours * HOUR + 1e-9, 30.0) if trk.slide_hours > 0 else np.array([c])
            sc_ = np.min([sin_elevation(model, trk.station_index, cand + d) for d in (-h, 0.0, h)], axis=0)
            i = int(np.argmax(sc_))
            if sc_[i] < s0:
                continue
            c = float(cand[i])
        out.append((k, c))
    return out


def _range(scn: Scenario, trk: TrackingSettings):
    """[lo, hi] [s] of the tracking range of `trk`, inside the scenario."""
    return max(trk.start_days * DAY, 0.0), scn.t_end if trk.end_days is None else min(trk.end_days * DAY, scn.t_end)


def _orbit_windows(scn: Scenario, trk: TrackingSettings):
    """Orbit-phase passes: length pass_hours centred on the slot (slid to the best visibility), [(number, a, b)]."""
    h = 0.5 * (trk.pass_hours or 0.0) * HOUR
    lo, hi = _range(scn, trk)
    return [(k, max(c - h, lo), min(c + h, hi)) for k, c in _orbit_centres(scn, trk)
            if min(c + h, hi) > max(c - h, lo)]


_WINDOWS: dict = {}


def numbered_windows(scn: Scenario, trk: TrackingSettings):
    """`_numbered_windows`, remembered per (scenario, tracking entry): the windows depend on the settings only, and a study evaluates the same
    scenario many times (the geometry behind them, the environment's stations on dense time grids, is the cost of a warm evolution)."""
    try:
        key = (scn, trk)
        hash(key)
    except TypeError:                                    # an array in the settings: no cache
        return _numbered_windows(scn, trk)
    if key not in _WINDOWS:
        if len(_WINDOWS) > 256:
            _WINDOWS.clear()
        _WINDOWS[key] = tuple(_occultation_split(scn, trk, _numbered_windows(scn, trk)))
    return list(_WINDOWS[key])


OCCULTATION_STEP_S = 60.0          # s: the sampling of the line of sight when a window is cut where the Moon hides the spacecraft


def line_of_sight_clearance(model, station: int, t) -> np.ndarray:
    """(n,) how far [km] the straight line from the station to the spacecraft passes above the Moon's surface (negative: the Moon is in
    the way), for a lunar orbiter (the model frame is Moon-centred). The closest point of the segment to the Moon's centre, so a spacecraft
    on the near side is always clear."""
    t = np.atleast_1d(np.asarray(t, float))
    r, _ = model.spacecraft(t, model.p_nom)
    rs, _ = model.observer(station, t)
    d = r - rs
    s = np.clip(-np.einsum("ij,ij->i", rs, d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
    return np.linalg.norm(rs + s[:, None] * d, axis=1) - ref.R_MOON


def _occultation_split(scn: Scenario, trk: TrackingSettings, windows):
    """A lunar orbiter is hidden by the Moon for part of every orbit: every window is cut into the arcs where the station sees it (edges found to
    1e-3 s), each keeping the pass number. The per-pass bias then applies to each visible arc. Other dynamics: the windows unchanged."""
    if scn.spacecraft[trk.body_index if len(scn.spacecraft) > 1 else 0].dynamics != "lunar" or not windows:
        return windows
    model = build_model(scn)
    f = lambda t: float(line_of_sight_clearance(model, trk.station_index, t)[0])
    out = []
    for number, a, b in windows:
        ts = np.append(np.arange(a, b, OCCULTATION_STEP_S), b)
        vis = line_of_sight_clearance(model, trk.station_index, ts) > 0.0
        start = a if vis[0] else None
        for i in range(1, len(ts)):
            if vis[i] and not vis[i - 1]:
                start = brentq(f, ts[i - 1], ts[i], xtol=1e-3)
            elif vis[i - 1] and not vis[i]:
                end = brentq(f, ts[i - 1], ts[i], xtol=1e-3)
                if end > start:
                    out.append((number, start, end))
                start = None
        if start is not None and b > start:
            out.append((number, start, b))
    return out


def _numbered_windows(scn: Scenario, trk: TrackingSettings):
    """[(pass_number, start, end)] with the 1-based number of the transit each window belongs to.

    Window = requested interval (centre = transit + offset_hours, length pass_hours) intersected with the
    visible interval when an elevation mask is set (pass_hours None: the whole visible arc, mask 0 if unset),
    clipped to [0, duration]. A day on which the spacecraft does not clear the mask has no pass; pass numbers
    keep counting transits, so `missing_passes` means the same with and without a mask.

    With `passes_per_orbit` (Earth orbiter) the passes follow the orbit phase instead of the transits."""
    if trk.passes_per_orbit:
        return _orbit_windows(scn, trk)
    half = np.inf if trk.pass_hours is None else 0.5 * trk.pass_hours * HOUR
    mask = (0.0 if trk.pass_hours is None else None) if trk.elevation_mask_deg is None else trk.elevation_mask_deg
    model = build_model(scn) if (mask is not None or scn.spacecraft[0].dynamics == "kepler") else None
    out = []
    for k, tc in enumerate(transit_times(scn, trk.station_index, model)):
        if (k + 1) in trk.missing_passes:
            continue
        c = tc + trk.offset_hours * HOUR
        a0, b0 = c - half, c + half
        if mask is not None:
            vis = visible_interval(model, trk.station_index, tc, mask)
            if vis is None:
                continue
            a0, b0 = max(a0, vis[0]), min(b0, vis[1])
        lo, hi = _range(scn, trk)
        a, b = max(a0, lo), min(b0, hi)
        if b > a:
            out.append((k + 1, a, b))
    return out


def visible_around(model, station: int, c: float, mask_deg: float, limit: float = 12 * HOUR, step: float = 60.0):
    """(rise, set) [s] of the continuous interval above `mask_deg` elevation that contains the time `c`, searched
    outward in steps of `step` up to `limit` (None if `c` itself is below the mask)."""
    s0 = np.sin(np.radians(mask_deg))
    f = lambda t: float(sin_elevation(model, station, t)[0]) - s0
    if f(c) < 0.0:
        return None
    out = []
    for sgn in (-1.0, 1.0):
        t_in, t_out = c, None
        for k in range(1, int(limit / step) + 1):
            t = c + sgn * k * step
            if f(t) < 0.0:
                t_out = t
                break
            t_in = t
        out.append(t_in + sgn * limit if t_out is None else brentq(f, *sorted((t_in, t_out)), xtol=1e-7))
    return out[0], out[1]


def pass_geometry(scn: Scenario, trk: TrackingSettings):
    """[(number, centre, lo, hi)] of every pass of one tracking entry: the nominal centre [s] (transit + offset, or
    the orbit slot after sliding) and the interval [lo, hi] that the pass must stay inside (visibility and the
    span of the study). Used by the window sweeps; missing passes and days without visibility are left out."""
    model = build_model(scn)
    out = []
    if trk.passes_per_orbit:
        h = 0.5 * (trk.pass_hours or 0.0) * HOUR
        for number, c in _orbit_centres(scn, trk):
            mask = trk.elevation_mask_deg if trk.elevation_mask_deg is not None else (0.0 if trk.slide_hours > 0 else None)
            vis = (-np.inf, np.inf) if mask is None else visible_around(model, trk.station_index, c, mask)
            lo, hi = _range(scn, trk)
            if max(vis[0], lo) < min(vis[1], hi):
                out.append((number, c, max(vis[0], lo), min(vis[1], hi)))
        return out
    mask = (0.0 if trk.pass_hours is None else None) if trk.elevation_mask_deg is None else trk.elevation_mask_deg
    for k, tc in enumerate(transit_times(scn, trk.station_index, model)):
        if (k + 1) in trk.missing_passes:
            continue
        vis = (-np.inf, np.inf) if mask is None else visible_interval(model, trk.station_index, tc, mask)
        if vis is None:
            continue
        r0, r1 = _range(scn, trk)
        lo, hi = max(vis[0], r0), min(vis[1], r1)
        if hi > lo:
            out.append((k + 1, tc + trk.offset_hours * HOUR, lo, hi))
    return out


def best_common_time(model, stations, tc: float, mask_deg: float, step: float = 60.0):
    """Time [s] within half a sidereal day of `tc` at which the LOWEST elevation over `stations` is highest, or
    None if that lowest elevation is below the mask (no common visibility)."""
    t = tc - SIDEREAL_DAY / 2 + step * np.arange(int(SIDEREAL_DAY / step))
    low = np.min([sin_elevation(model, st, t) for st in stations], axis=0)
    i = int(np.argmax(low))
    t = np.linspace(t[i] - step, t[i] + step, 121)                      # refine to 1 s
    low = np.min([sin_elevation(model, st, t) for st in stations], axis=0)
    i = int(np.argmax(low))
    return float(t[i]) if low[i] >= np.sin(np.radians(mask_deg)) else None


ELEVATION_KNOTS = 9


def sin_elevation(model, station: int, t) -> np.ndarray:
    """sin(elevation) of the nominal spacecraft at times t, against the local vertical of the station."""
    t = np.atleast_1d(np.asarray(t, float))
    r, _ = model.spacecraft(t, model.p_nom)
    rs, _ = model.observer(station, t)
    centre = model.earth.state(t)[0] if getattr(model, "earth", None) is not None else 0.0
    up = rs - centre
    d = r - rs
    return np.einsum("ij,ij->i", d, up) / (np.linalg.norm(d, axis=1) * np.linalg.norm(up, axis=1))


def elevation_deg(scn: Scenario, station: int, t, model=None) -> np.ndarray:
    """Elevation [deg] of the nominal spacecraft at a station (e.g. to check that a baseline event is visible
    from both stations)."""
    return np.degrees(np.arcsin(sin_elevation(build_model(scn) if model is None else model, station, t)))


def elevation_factor(model, station: int, a: float, b: float, m: int = ELEVATION_KNOTS) -> np.ndarray:
    """sin^2(elevation) of the nominal spacecraft at m uniformly spaced knots over [a, b], peak-normalised
    (0 below the horizon). Elevation is measured against the local vertical of the station."""
    f = np.clip(sin_elevation(model, station, np.linspace(a, b, m)), 0.0, None) ** 2
    return f / f.max()


def pass_profile(scn: Scenario, trk: TrackingSettings, number: int, a: float, b: float, model=None):
    """Weight profile (knot factors) of one pass, or None for a constant weight."""
    prof = dict(trk.pass_profiles).get(number, trk.weight_profile)
    if prof is None and not trk.elevation_weighting:
        return None
    m = max(len(prof) if prof is not None else 2, ELEVATION_KNOTS if trk.elevation_weighting else 2)
    kn = np.linspace(0.0, 1.0, m)
    f = np.ones(m) if prof is None else np.interp(kn, np.linspace(0.0, 1.0, len(prof)), np.asarray(prof, float))
    if trk.elevation_weighting:
        el = elevation_factor(build_model(scn) if model is None else model, trk.station_index, a, b, m)
        f = f * el
    return tuple(float(x) for x in f)


def all_windows(scn: Scenario):
    return sorted([w for trk in scn.tracking for w in pass_windows(scn, trk)]
                  + [(a, b) for lk in scn.links for _, a, b in link_windows(scn, lk)])


