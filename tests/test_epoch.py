"""Epochs: parsing, Julian date and Earth rotation against known values, the start/end/duration rules, entries inside the scenario, first transit."""
import numpy as np
import pytest
from datetime import datetime, timezone, timedelta

from gogo import epoch as E, scenario as sc
from states import Scenario, an_event, man, sky

SC = sc.SpacecraftSettings(**sky())


def test_julian_date_and_gmst_known_values():
    assert E.julian_date("2000-01-01T12:00:00") == 2451545.0
    assert E.julian_date("2030-01-01T00:00:00") == 2462502.5
    assert abs(E.gmst_deg("2000-01-01T12:00:00") - 280.46061837) < 1e-9                         # the formula's constant at J2000
    assert abs(E.gmst_deg("1994-06-16T18:00:00") - 174.77) < 0.01                               # Meeus, Astronomical Algorithms, example 12.b (UT 1994-06-16 18h)
    d = E.gmst_deg("2030-03-05T06:00:00") - E.gmst_deg("2030-03-05T05:00:00")
    assert abs(d % 360.0 - 15.04107) < 1e-4                                                     # one hour of sidereal rotation


def test_tdb_is_utc_plus_the_leap_seconds_and_32184_ms():
    """seconds_past_j2000 is TDB: UTC + (TAI - UTC) + 32.184 s + (TDB - TT, under 1.7 ms)."""
    for ep, dat in (("2000-01-01T12:00:00", 32), ("2016-12-31T23:59:59", 36), ("2017-01-01T00:00:00", 37), ("2030-01-01T00:00:00", 37),
                    ("1990-06-01T00:00:00", 25)):
        d = E.seconds_past_j2000(ep) - E.utc_seconds_past_j2000(ep)
        assert abs(d - (32.184 + dat)) < 1.7e-3, ep
    with pytest.raises(ValueError, match="1972"):
        E.seconds_past_j2000("1969-07-20T20:17:00")


def test_the_time_scales_agree_with_didis():
    """gogo converts the start epoch (UTC to TDB), didi converts TDB back to UT1 = UTC for the Earth's rotation: the same leap seconds and the
    same TDB - TT, so the round trip is exact to rounding."""
    from didi.timescales import LEAP_SECONDS, ut1_seconds
    assert E.LEAP_SECONDS == LEAP_SECONDS
    for ep in ("2000-01-01T12:00:00", "2012-06-30T23:59:59", "2012-07-01T00:00:01", "2031-07-04T05:06:07"):
        assert abs(float(ut1_seconds(E.seconds_past_j2000(ep))) - E.utc_seconds_past_j2000(ep)) < 1e-6, ep


def test_parsing_accepts_strings_and_datetimes_and_rejects_nonsense():
    a = E.parse_epoch("2030-01-01T12:00:00")
    assert a == datetime(2030, 1, 1, 12)
    assert E.parse_epoch(datetime(2030, 1, 1, 13, tzinfo=timezone(timedelta(hours=1)))) == a       # an aware datetime is converted to UTC
    assert E.format_epoch(a) == "2030-01-01T12:00:00" and E.add_days(a, 1.5) == "2030-01-03T00:00:00"
    with pytest.raises(ValueError, match="ISO"):
        E.parse_epoch("next tuesday")
    with pytest.raises(ValueError, match="ISO"):
        E.parse_epoch(2030)


def test_start_end_duration_rules():
    a = Scenario(spacecraft=(SC,), start_epoch="2030-05-01T06:00:00", duration_days=10.0)
    assert a.duration_days == 10.0 and a.end == "2030-05-11T06:00:00" and a.end_epoch is None
    b = Scenario(spacecraft=(SC,), start_epoch="2030-05-01T06:00:00", end_epoch="2030-05-11T06:00:00")
    assert b.duration_days == 10.0 and b.t_end == 10.0 * 86400
    Scenario(spacecraft=(SC,), start_epoch="2030-05-01T06:00:00", end_epoch="2030-05-11T06:00:00", duration_days=10.0)        # consistent: accepted
    with pytest.raises(ValueError, match="disagree"):
        Scenario(spacecraft=(SC,), start_epoch="2030-05-01T06:00:00", end_epoch="2030-05-11T06:00:00", duration_days=5.0)
    with pytest.raises(ValueError, match="end after it starts"):
        Scenario(spacecraft=(SC,), start_epoch="2030-05-01", end_epoch="2030-04-01")
    assert sc.replace(a, duration_days=3.0).end == "2030-05-04T06:00:00"                                       # the natural edit works
    assert a.with_end_epoch("2030-06-01T06:00:00").duration_days == 31.0 and a.with_duration(2.0).duration_days == 2.0
    with pytest.raises(ValueError, match="with_end_epoch"):
        sc.replace(a, end_epoch="2030-06-01T06:00:00")                                                         # and the error says what to use instead


def test_entries_outside_the_scenario_are_refused_with_a_clear_message():
    burn = man(time_days=20.0)
    with pytest.raises(ValueError, match="outside the scenario"):
        Scenario(spacecraft=(sc.SpacecraftSettings(**sky(), manoeuvres=(burn,)),), duration_days=10.0)
    with pytest.raises(ValueError, match="outside the scenario"):
        Scenario(spacecraft=(SC,), events=(an_event(observable="angles", stations=("Station A",), times_days=(3.0, 30.0)),), duration_days=10.0)
    with pytest.raises(ValueError, match="after the end"):
        Scenario(spacecraft=(SC,), events=(an_event(observable="angles", stations=("Station A",), first_day=30.0, every_days=1.0),), duration_days=10.0)
    Scenario(spacecraft=(sc.SpacecraftSettings(**sky(), manoeuvres=(burn,)),), duration_days=30.0)                       # inside: fine


def test_the_earth_follows_the_date():
    """The Earth of a scenario is the environment's (DE440) at the start epoch: about 0.9856 deg of heliocentric longitude per day."""
    from gogo.model import _earth_orbit
    a, b = Scenario(spacecraft=(SC,), start_epoch="2030-01-01T00:00:00"), Scenario(spacecraft=(SC,), start_epoch="2030-04-01T00:00:00")
    la, lb = (np.degrees(np.arctan2(r[0, 1], r[0, 0])) for r, _ in (_earth_orbit(a).state(0.0), _earth_orbit(b).state(0.0)))
    assert abs((lb - la) % 360.0 - 89.0) < 2.0
    assert abs(a.gmst_deg - E.gmst_deg("2030-01-01T00:00:00")) < 1e-12


def test_first_transit_helper_places_the_first_pass():
    s = Scenario(spacecraft=(SC,), duration_days=4.0)
    for hours in (3.0, 12.0):
        st = sc.replace(s, start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], hours, "2031-07-04"))
        assert st.start_epoch.startswith("2031-07-04")
        first = sc.transit_times(st, 0)[0]
        assert abs(first / 3600.0 - hours) < 0.05, (hours, first / 3600.0)


def test_describe_shows_the_epochs():
    txt = sc.describe(Scenario(spacecraft=(SC,), start_epoch="2030-05-01T06:00:00", duration_days=10.0))
    assert txt.splitlines()[0].startswith("Epoch        2030-05-01T06:00:00 to 2030-05-11T06:00:00 UTC (10 d)")
