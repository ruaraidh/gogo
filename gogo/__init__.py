"""gogo: fast, differentiable covariance analysis for deep-space OD knowledge.

The interface (see `gogo.spec` and `gogo.units`):

    from gogo import Scenario, Station, Trajectory, Arc, Kepler, Impulse, AccelNoise, Prior, Pass, Event, Latency
    from gogo.units import days, hours

`gogo.enable_cache()` keeps the compiled computations between sessions (see `gogo.cache`).
"""
from .spec import (AccelNoise, Arc, Cruise, Earth, Event, Flyby, Impulse, Kepler, Landmark, Latency, MoonOrientation, Pass, Patch, Planetocentric, Prior,
                   Proximity, Scenario, SmallBody, Srp, Station,
                   Trajectory, from_legacy)
from .cache import enable_cache
from .units import Duration, days, hours, minutes, seconds

__all__ = ["AccelNoise", "Arc", "Cruise", "Earth", "Event", "Flyby", "Impulse", "Kepler", "Landmark", "Latency", "MoonOrientation", "Pass", "Patch", "Planetocentric", "Prior", "Proximity", "Scenario", "SmallBody",
           "Srp", "Station", "Trajectory", "from_legacy", "enable_cache", "Duration", "days", "hours", "minutes", "seconds"]


# DBE-P (design/dbep-migration.md): the core takes the motion of its arcs from back-ends made by a registered factory, so that it imports
# `dbep` only. gogo's own analytic segments are the back-ends until didi takes the numerical ones (step G2).
def _register_backends():
    from .backends import chain_backend, environment
    from .core import backend
    backend.register(chain_backend)          # heliocentric ICRF for every arc of a chain; planetocentric arcs converted by dbep (step G1b)
    backend.register_environment(environment)            # didi's DE440 and Earth rotation: the models of the geometry and of the back-ends (DBE-P 0.9, one environment)
    from .backends.didi_proximity import proximity_cache
    backend.register_proximity(proximity_cache)          # proximity operations on didi's BodyAdapter (step G2)


_register_backends()
