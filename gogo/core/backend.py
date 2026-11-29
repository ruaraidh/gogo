"""The core's side of DBE-P (design/dbep-migration.md, step G1): the chain takes the motion of its arcs from DBE-P back-ends.

The core imports `dbep` only. Back-ends are made by a factory that the `gogo` package registers when it is imported (`gogo/__init__.py`
registers `gogo.backends`), so the core never imports `gogo.backends` or `didi`. Each distinct segment gets one back-end, checked with
`dbep.check` against `REQUIRES` when it is first used (when a model is built and traced), so a back-end that cannot serve the chain is
refused before anything is computed.

What the chain asks of a back-end, per arc: the state at `t_start + dt` from the state at `t_start`, and `J["z"]`, the transition matrix.
Impulses stay boundary rules of the chain (DBE-P section 12, rule 1), so the back-end's own `dv` control is not used here; it must still be
ICRF, which is how gogo's impulses are given. Times are TDB seconds past J2000: the chain adds its epoch (`Trajectory.t_epoch`).
The other blocks of the step (`dv`, `t`, `dt`) are computed by the back-end and discarded; under jit they cost nothing (measured: warm
evolution 0.8 to 1.0 times the time of the direct transition, results identical)."""
from __future__ import annotations

import functools

import dbep

REQUIRES = dbep.Requires("orbital/1", level=2, roles=("position", "velocity"), dense=True, controls=("dv",),
                         control_frames=(("dv", "ICRF"),))

_factory = None


def register(factory) -> None:
    """Set the function segment -> DBE-P back-end in the segment's native coordinates. Clears the back-ends made so far."""
    global _factory
    _factory = factory
    for_segment.cache_clear()


@functools.lru_cache(maxsize=None)
def for_segment(segment):
    """The back-end of a segment (segments are frozen dataclasses: equal segments share a back-end, so compiled code is reused)."""
    if _factory is None:
        raise RuntimeError("no DBE-P back-end factory is registered: import gogo (it registers gogo.backends)")
    b = _factory(segment)
    dbep.check(REQUIRES, b.describe())
    return b


def arc_transition(segment, x, t_start, dt):
    """(state at t_start + dt, J["z"]) of the segment's back-end, from the state x at t_start [TDB s past J2000]."""
    res = for_segment(segment).step(x, {}, t_start, dt, {})
    return res.z, res.J["z"]


def arc_transition_epochs(segment, x, t_start, dt):
    """(state, J["z"], J["t"], J["dt"]) of the segment's back-end: also the derivatives with respect to the step's start epoch and length, which
    the chain composes for an impulse whose time is a parameter (DBE-P section 12, rule 7)."""
    res = for_segment(segment).step(x, {}, t_start, dt, {})
    return res.z, res.J["z"], res.J["t"], res.J["dt"]


# ------------------------------------------------------------------------------------------------- the environment (DBE-P 0.9, section 8.7)
_env_factory = None


def register_environment(factory) -> None:
    """Set the function () -> DBE-P environment of the models the geometry uses (the Earth's orbit and rotation, the planets), the same models as
    the back-ends'. The core holds no ephemeris or orientation model of its own."""
    global _env_factory
    _env_factory = factory


def environment():
    """The scenario environment (the registered factory's; gogo registers didi's DE440 and Earth rotation, `gogo/__init__.py`)."""
    if _env_factory is None:
        raise RuntimeError("no DBE-P environment factory is registered: import gogo (it registers gogo.backends)")
    return _env_factory()


# ------------------------------------------------------------------------------------------------- proximity operations (step G2)
_proximity_factory = None


def register_proximity(factory) -> None:
    """Set the function that builds the cached relative arc of proximity operations from a DBE-P back-end (gogo registers didi's,
    `gogo.backends.didi_proximity.proximity_cache`). The core has no integrator: proximity operations need one."""
    global _proximity_factory
    _proximity_factory = factory


def proximity_cache():
    """The registered proximity cache builder, or None."""
    return _proximity_factory
