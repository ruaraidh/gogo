"""gogo: fast, differentiable covariance analysis for deep-space OD knowledge.

The interface (see `gogo.spec` and `gogo.units`):

    from gogo import Scenario, Station, Trajectory, Arc, Kepler, Impulse, AccelNoise, Prior, Pass, Event, Latency
    from gogo.units import days, hours

`gogo.enable_cache()` keeps the compiled computations between sessions (see `gogo.cache`).
"""
from .spec import (AccelNoise, Arc, Cruise, Earth, Event, Flyby, Impulse, Kepler, Latency, Pass, Patch, Planetocentric, Prior, Proximity, Scenario, SmallBody, Srp, Station,
                   Trajectory, from_legacy)
from .cache import enable_cache
from .units import Duration, days, hours, minutes, seconds

__all__ = ["AccelNoise", "Arc", "Cruise", "Earth", "Event", "Flyby", "Impulse", "Kepler", "Latency", "Pass", "Patch", "Planetocentric", "Prior", "Proximity", "Scenario", "SmallBody",
           "Srp", "Station", "Trajectory", "from_legacy", "enable_cache", "Duration", "days", "hours", "minutes", "seconds"]


# DBE-P (design/dbep-migration.md): the core takes the motion of its arcs from back-ends made by a registered factory, so that it imports
# `dbep` only. gogo's own analytic segments are the back-ends until didi takes the numerical ones (step G2).
def _register_backends():
    from .backends import SegmentBackend
    from .core import backend
    backend.register(lambda segment: SegmentBackend(segment, "NATIVE"))     # the arc's own centre and axes: the chain works in them (step G1a)


_register_backends()
