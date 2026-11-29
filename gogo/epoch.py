"""Epochs and time scales.

A scenario starts at `start_epoch` (UTC) and ends at `end_epoch`; time inside the code is seconds since the start. The back-ends and the
scenario's environment (DE440, the Earth's rotation) take TDB seconds past J2000: `seconds_past_j2000` converts the start epoch, with the
IERS leap seconds (TAI - UTC, held at 37 s after 2017), TT = TAI + 32.184 s and the two largest periodic terms of TDB - TT (about 30 us).
The same constants are in didi (`didi.timescales`, which turns TDB back into UT1 = UTC for the Earth's rotation); `tests/test_epoch.py`
checks that the two agree. `gmst_deg` (IAU 1982, UT1 = UTC) is for the description of a scenario and the start-epoch helper only: the
geometry takes the Earth's rotation from the environment (`BODY:EARTH`).

Epochs are given as ISO strings (`"2030-01-01T00:00:00"`) or `datetime`; a time zone is converted to UTC, none means UTC.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

J2000_JD = 2451545.0
SIDEREAL_RATE_DEG_PER_DAY = 360.98564736629           # Earth rotation relative to the inertial frame [deg per solar day]

TT_MINUS_TAI_S = 32.184
# (UTC date of the step, TAI - UTC from that date on [s]): IERS Bulletin C, the same table as didi.timescales.LEAP_SECONDS
LEAP_SECONDS = (
    ((1972, 1, 1), 10), ((1972, 7, 1), 11), ((1973, 1, 1), 12), ((1974, 1, 1), 13), ((1975, 1, 1), 14), ((1976, 1, 1), 15), ((1977, 1, 1), 16),
    ((1978, 1, 1), 17), ((1979, 1, 1), 18), ((1980, 1, 1), 19), ((1981, 7, 1), 20), ((1982, 7, 1), 21), ((1983, 7, 1), 22), ((1985, 7, 1), 23),
    ((1988, 1, 1), 24), ((1990, 1, 1), 25), ((1991, 1, 1), 26), ((1992, 7, 1), 27), ((1993, 7, 1), 28), ((1994, 7, 1), 29), ((1996, 1, 1), 30),
    ((1997, 7, 1), 31), ((1999, 1, 1), 32), ((2006, 1, 1), 33), ((2009, 1, 1), 34), ((2012, 7, 1), 35), ((2015, 7, 1), 36), ((2017, 1, 1), 37))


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


def tai_minus_utc(epoch) -> float:
    """TAI - UTC [s] at a UTC epoch (IERS leap seconds; the last value after 2017). Epochs before 1972 are refused (UTC had no whole-second steps)."""
    dt = parse_epoch(epoch)
    if dt < datetime(1972, 1, 1):
        raise ValueError(f"epoch {format_epoch(epoch)} is before 1972: gogo's time scales start with the leap-second table (1972-01-01)")
    return float(next(v for d, v in reversed(LEAP_SECONDS) if dt >= datetime(*d)))


def tdb_minus_tt(tt_seconds: float) -> float:
    """TDB - TT [s] at TT seconds past J2000: the two largest periodic terms (1.657 ms and 14 us, of the Earth's orbit)."""
    g = math.radians(357.53 + 0.98560028 * tt_seconds / 86400.0)
    return 0.001657 * math.sin(g) + 0.000014 * math.sin(2.0 * g)


def utc_seconds_past_j2000(epoch) -> float:
    """UTC seconds of `epoch` past 2000-01-01 12:00 UTC, 86400 s per day."""
    return (julian_date(epoch) - J2000_JD) * 86400.0


def seconds_past_j2000(epoch) -> float:
    """TDB seconds of the UTC `epoch` past J2000: the time of the DBE-P back-ends and of the scenario's environment."""
    tt = utc_seconds_past_j2000(epoch) + tai_minus_utc(epoch) + TT_MINUS_TAI_S
    return tt + tdb_minus_tt(tt)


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
