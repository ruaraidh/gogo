"""Epochs and the simple Earth models that depend on them.

A scenario starts at `start_epoch` (UTC) and ends at `end_epoch`; time inside the code is seconds since the start. Two things follow
from the date and nothing else:

* the **Earth rotation angle** (Greenwich mean sidereal time), from the IAU 1982 formula with UTC taken as UT1 (|UT1 - UTC| < 0.9 s,
  i.e. at most 0.4 km at the Earth's surface; no precession, nutation or polar motion);
* the **mean longitude** of the Earth (and of the planets of a flyby) on their heliocentric orbits, from the mean longitude at J2000 and
  its linear rate (Standish's approximate elements, valid 1800-2050; UTC taken as TDB, which moves the Earth by about 2000 km).

Epochs are given as ISO strings (`"2030-01-01T00:00:00"`) or `datetime`; a time zone is converted to UTC, none means UTC.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

J2000_JD = 2451545.0
SIDEREAL_RATE_DEG_PER_DAY = 360.98564736629           # Earth rotation relative to the inertial frame [deg per solar day]

# Mean longitude at J2000 and its rate [deg, deg per Julian century] (Standish, approximate positions of the planets; Earth: Earth-Moon barycentre)
MEAN_LONGITUDE = {"venus": (181.97909950, 58517.81538729), "earth": (100.46457166, 35999.37244981), "mars": (355.44656795, 19140.30268499)}


def parse_epoch(epoch) -> datetime:
    """A naive UTC `datetime` from an ISO string or a `datetime` (an aware one is converted to UTC)."""
    if isinstance(epoch, datetime):
        dt = epoch
    elif isinstance(epoch, str):
        try:
            dt = datetime.fromisoformat(epoch)
        except ValueError:
            raise ValueError(f"cannot read the epoch {epoch!r}: use an ISO string such as '2030-01-01T00:00:00' (UTC) or a datetime") from None
    else:
        raise ValueError(f"an epoch is an ISO string such as '2030-01-01T00:00:00' (UTC) or a datetime, not {type(epoch).__name__}")
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def format_epoch(epoch) -> str:
    """ISO string `YYYY-MM-DDTHH:MM:SS` (UTC, fractions of a second kept when present)."""
    return parse_epoch(epoch).isoformat(timespec="seconds" if parse_epoch(epoch).microsecond == 0 else "microseconds")


def add_days(epoch, days: float) -> str:
    """The epoch `days` after `epoch`, as an ISO string."""
    return format_epoch(parse_epoch(epoch) + timedelta(days=float(days)))


def days_between(start, end) -> float:
    """Days from `start` to `end` (negative if `end` is earlier)."""
    return (parse_epoch(end) - parse_epoch(start)).total_seconds() / 86400.0


def seconds_past_j2000(epoch) -> float:
    """Seconds of `epoch` past J2000 (JD 2451545.0), the time of the DBE-P back-ends. gogo takes UTC as TDB (see the module docstring), so this is
    UTC seconds past J2000 until the time scales are separated (design/dbep-migration.md, step G3)."""
    return (julian_date(epoch) - J2000_JD) * 86400.0


def julian_date(epoch) -> float:
    """Julian date of an epoch (UTC)."""
    dt = parse_epoch(epoch)
    a = (14 - dt.month) // 12
    y, m = dt.year + 4800 - a, dt.month + 12 * a - 3
    jdn = dt.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return jdn - 0.5 + (dt.hour + (dt.minute + (dt.second + dt.microsecond * 1e-6) / 60.0) / 60.0) / 24.0


def centuries_since_j2000(epoch) -> float:
    return (julian_date(epoch) - J2000_JD) / 36525.0


def gmst_deg(epoch) -> float:
    """Greenwich mean sidereal time at `epoch` [deg, 0 to 360): the angle from the vernal equinox to the Greenwich meridian (IAU 1982, UT1 = UTC)."""
    d = julian_date(epoch) - J2000_JD
    T = d / 36525.0
    return (280.46061837 + SIDEREAL_RATE_DEG_PER_DAY * d + 0.000387933 * T ** 2 - T ** 3 / 38710000.0) % 360.0


def mean_longitude_deg(body: str, epoch) -> float:
    """Mean longitude [deg, 0 to 360) of 'venus', 'earth' or 'mars' on its heliocentric orbit at `epoch`."""
    if body not in MEAN_LONGITUDE:
        raise ValueError(f"no mean-longitude model for {body!r}; known: {list(MEAN_LONGITUDE)}")
    l0, rate = MEAN_LONGITUDE[body]
    return (l0 + rate * centuries_since_j2000(epoch)) % 360.0
