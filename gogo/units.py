"""Durations and times of the interface.

Every length of time in the interface is a `Duration`, built with a unit: `days(59)`, `hours(6)`, `minutes(30)`, `seconds(1.5)`;
durations add, subtract and scale (`days(59) + hours(6)`, `3 * hours(4)`). A bare number is refused, so the unit is always written.

A **time** (an impulse, the encounter of a flyby, an event) is a `Duration` after the start of the scenario or an absolute epoch (an ISO
string such as `"2030-03-01T12:00:00"` in UTC, or a `datetime`): `Impulse("tcm", at=days(59), ...)` or `at="2030-03-01"`.

Quantities that are not times keep their unit in the name (`sigma_kms2`, `lat_deg`), as everywhere in gogo.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math

from . import epoch as _epoch

SECOND, MINUTE, HOUR, DAY = 1.0, 60.0, 3600.0, 86400.0


@dataclass(frozen=True, order=True)
class Duration:
    """A length of time, stored in seconds. Build it with `days`, `hours`, `minutes` or `seconds`."""
    s: float

    def __post_init__(self):
        if isinstance(self.s, bool) or not isinstance(self.s, (int, float)) or not math.isfinite(self.s):
            raise ValueError(f"a duration is a finite number of seconds, not {self.s!r}")
        object.__setattr__(self, "s", float(self.s))

    # arithmetic: durations add and subtract, scale by numbers, and divide into a number (the ratio)
    def __add__(self, other):
        return Duration(self.s + other.s) if isinstance(other, Duration) else NotImplemented

    def __radd__(self, other):
        return self if other == 0 else NotImplemented          # so that `sum(durations)` works

    def __sub__(self, other):
        return Duration(self.s - other.s) if isinstance(other, Duration) else NotImplemented

    def __neg__(self):
        return Duration(-self.s)

    def __mul__(self, k):
        return Duration(self.s * k) if isinstance(k, (int, float)) and not isinstance(k, bool) else NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Duration):
            return self.s / other.s
        return Duration(self.s / other) if isinstance(other, (int, float)) and not isinstance(other, bool) else NotImplemented

    @property
    def seconds(self) -> float:
        return self.s

    @property
    def minutes(self) -> float:
        return self.s / MINUTE

    @property
    def hours(self) -> float:
        return self.s / HOUR

    @property
    def days(self) -> float:
        return self.s / DAY

    def __repr__(self):
        for unit, name in ((DAY, "d"), (HOUR, "h"), (MINUTE, "min")):
            if abs(self.s) >= unit:
                return f"{self.s / unit:g} {name}"
        return f"{self.s:g} s"


def seconds(x: float) -> Duration:
    return Duration(x * SECOND)


def minutes(x: float) -> Duration:
    return Duration(x * MINUTE)


def hours(x: float) -> Duration:
    return Duration(x * HOUR)


def days(x: float) -> Duration:
    return Duration(x * DAY)


def as_duration(x, what: str) -> Duration:
    """`x` as a Duration, or a message that says how to write one (a bare number is refused: it has no unit)."""
    if isinstance(x, Duration):
        return x
    raise ValueError(f"{what} is a duration with a unit, e.g. hours(6) or days(1.5), not {x!r}")


def check_time(t, what: str):
    """`t` is a time: a Duration after the start of the scenario, or an absolute epoch (ISO string or datetime)."""
    if isinstance(t, (Duration, str, datetime)):
        if isinstance(t, (str, datetime)):
            _epoch.parse_epoch(t)                                  # a readable epoch, or a message that says what is expected
        return t
    raise ValueError(f"{what} is a time: a duration after the start such as days(59), or an epoch such as '2030-03-01T12:00:00'; got {t!r}")


def resolve_time(t, start_epoch: str, what: str = "time") -> float:
    """Seconds after `start_epoch` of the time `t` (a Duration after the start, or an absolute epoch)."""
    check_time(t, what)
    if isinstance(t, Duration):
        return t.s
    return _epoch.days_between(start_epoch, t) * DAY
