"""Sources of data: passes and events, each with an arrival rule.

A pass is a window [a, b] of continuous measurements; an event is a measurement at one instant. Every source says *when its data become
available* to the orbit determination:

    streaming, latency L:  the data taken up to time s arrive at s + L, so at time t the pass has contributed [a, clip(t - L, a, b)]
    batch, latency L:      the whole pass arrives at b + L: nothing before, everything after
    event at t_k:          arrives at t_k + L

The knowledge at time t is computed from what has arrived by t. The *cutoff* (what is available) and the *evaluation epoch* (where the
state covariance is mapped) are independent: knowledge of the state at t_eval, from data that arrived by t_avail, is a later study.
With L = 0 and streaming, the rule is the classical "data up to t".

The tables are arrays (pytrees), so schedules, weights, biases and latencies can be differentiated and vmapped.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import jax.numpy as jnp

from . import observables as O


class PassTable(NamedTuple):
    station: jnp.ndarray   # (K,) int
    station2: jnp.ndarray  # (K,) int, second station of a baseline observable (= station otherwise)
    body: jnp.ndarray      # (K,) int, body measured (first body of an inter-body observable)
    body2: jnp.ndarray     # (K,) int, second body of an inter-body observable (= body otherwise)
    obs: jnp.ndarray       # (K,) int, registry index
    a: jnp.ndarray         # (K,) start [s]
    b: jnp.ndarray         # (K,) end [s]
    w: jnp.ndarray         # (K,) information rate 1/(sigma^2 dt_ref)
    sb2: jnp.ndarray       # (K,) squared per-pass bias prior sigma (0: none)
    prof: jnp.ndarray      # (K, m) weight factors at m uniformly spaced knots over [a, b]
    grp: jnp.ndarray       # (K,) int, shared-bias group (-1: none)
    latency: jnp.ndarray   # (K,) s
    batch: jnp.ndarray     # (K,) bool, True: the whole pass arrives at b + latency


class EventTable(NamedTuple):
    station: jnp.ndarray
    station2: jnp.ndarray
    body: jnp.ndarray
    body2: jnp.ndarray
    obs: jnp.ndarray
    t: jnp.ndarray         # (E,) time of the measurement [s]
    w: jnp.ndarray         # (E,) weight 1/sigma^2 of every component
    latency: jnp.ndarray   # (E,) s


class Sources(NamedTuple):
    passes: PassTable
    events: EventTable | None = None


# ------------------------------------------------------------------------------------------------------------------ arrival rule
def available_end(p: PassTable, t):
    """(K,) end of the part of every pass that has arrived by time t: a (nothing) ... b (all). The one place that defines the rule."""
    stream = jnp.clip(t - p.latency, p.a, p.b)
    batch = jnp.where(t >= p.b + p.latency, p.b, p.a)
    return jnp.where(p.batch, batch, stream)


def complete_time(p: PassTable):
    """(K,) the time from which the whole of every pass has arrived: `available_end(p, t) >= p.b` exactly when `t >= complete_time(p)`
    (streaming: the last sample, b, arrives at b + latency; batch: the pass arrives at b + latency)."""
    return p.b + p.latency


def arrived(e: EventTable, t):
    """(E,) 1.0 for the events that have arrived by time t, else 0.0."""
    return (e.t + e.latency <= t).astype(float)


def max_concurrent(p: PassTable) -> int:
    """Largest number of passes that can be in progress at once, when their arrival is taken into account (concrete arrays only)."""
    a, b = np.asarray(p.a) + np.asarray(p.latency), np.asarray(p.b) + np.asarray(p.latency)
    on = ~np.asarray(p.batch) & (b > a)
    if not on.any():
        return 1
    a, b = a[on], b[on]
    live = (a[:, None] <= a[None, :]) & (a[None, :] < b[:, None])
    return max(int(live.sum(0).max()), 1)


# ------------------------------------------------------------------------------------------------------------------ from a scenario
def _profiles(passes):
    if not any(p.profile is not None for p in passes):
        return np.ones((len(passes), 2))
    m = max(len(p.profile) for p in passes if p.profile is not None)
    return np.array([np.ones(m) if p.profile is None else
                     np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(p.profile)), p.profile) for p in passes])


def compile_sources(scn, events=None):
    """(Sources, shared-bias sigmas): passes and events of a scenario with their arrival rules (the schedule comes from `gogo.schedule`, as for
    the legacy engine), and the 1-sigma of every shared-bias group in the order of the group numbers. `events`: the reference events when
    the caller has them already (`scenario.build_events`)."""
    from ..scenario import build_events, build_passes
    ps, evs = build_passes(scn), build_events(scn) if events is None else events
    return sources_from_reference(ps, evs)


def sources_from_reference(ps, evs=()):
    """(Sources, shared-bias sigmas) of a list of reference passes (`gogo.reference.Pass`) and events (`gogo.reference.Event`)."""
    groups = {p.group: p.group_sigma for p in ps if p.group >= 0}
    st2 = [p.stations[-1] for p in ps]
    bd2 = [p.body if p.body2 is None else p.body2 for p in ps]
    table = PassTable(
        station=jnp.asarray([p.station for p in ps], jnp.int32), station2=jnp.asarray(st2, jnp.int32),
        body=jnp.asarray([p.body for p in ps], jnp.int32), body2=jnp.asarray(bd2, jnp.int32),
        obs=jnp.asarray([O.index(p.observable) for p in ps], jnp.int32),
        a=jnp.asarray([p.a for p in ps], float), b=jnp.asarray([p.b for p in ps], float), w=jnp.asarray([p.w for p in ps], float),
        sb2=jnp.asarray([0.0 if p.sigma_bias is None else p.sigma_bias ** 2 for p in ps], float),
        prof=jnp.asarray(_profiles(ps), float), grp=jnp.asarray([p.group for p in ps], jnp.int32),
        latency=jnp.asarray([p.latency for p in ps], float), batch=jnp.asarray([p.batch for p in ps], bool))
    ev = None
    if evs:
        s = [e.stations[0] if e.stations else 0 for e in evs]
        ev = EventTable(station=jnp.asarray(s, jnp.int32), station2=jnp.asarray([e.stations[-1] if e.stations else 0 for e in evs], jnp.int32),
                        body=jnp.asarray([e.body for e in evs], jnp.int32), body2=jnp.asarray([e.body for e in evs], jnp.int32),
                        obs=jnp.asarray([O.index(e.observable) for e in evs], jnp.int32), t=jnp.asarray([e.t for e in evs], float),
                        w=jnp.asarray([1.0 / e.sigma ** 2 for e in evs], float), latency=jnp.asarray([e.latency for e in evs], float))
    return Sources(table, ev), tuple(groups[g] for g in range(len(groups)))
