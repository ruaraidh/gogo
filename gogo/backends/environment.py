"""The scenario environment (DBE-P 0.9, section 8.7): didi's DE440 and its Earth rotation (`didi.dbep_environment.DidiEnvironment`), one instance
for every scenario. Registered as the core's environment factory (`gogo/__init__.py`): the core's geometry, the back-ends' conversions and the
code outside the core (`gogo.ephemeris`) all read it, so there is one model of the planets and of the Earth's rotation in gogo, and it is the
one didi integrates with.

Names (DBE-P section 8.6): EARTH, SUN, VENUS, BARY:MARS (the shipped kernel has the Mars system barycentre, not Mars), ...; axes ICRF,
ECLIPJ2000, BODY:EARTH (the mean equator and Greenwich meridian of date: rotation angle with UT1 = UTC, IAU 1976 precession).
"""
from __future__ import annotations

import functools


@functools.lru_cache(maxsize=1)
def environment():
    from didi.dbep_environment import DidiEnvironment
    return DidiEnvironment()
