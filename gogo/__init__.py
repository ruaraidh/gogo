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
