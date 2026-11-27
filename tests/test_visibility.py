"""Phase 3.0: elevation mask, rise/set windows, placement offset, common-visibility events."""
import numpy as np
import pytest

from gogo import scenario as sc
from core_api import eng
from states import Scenario, an_event, sky, a_station, a_tracking

DAY, HOUR = sc.DAY, sc.HOUR
STB = a_station(name="Station B", lat_deg=-31.0, lon_deg=116.0)


def make(dynamics="cruise", days=5.0, two=False, **vary):
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=days, stations=(a_station(), STB) if two else (a_station(),), tracking=(a_tracking(station="Station A"),))
    s = sc.replace(s.with_spacecraft(dynamics=dynamics),
                   start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))
    return s.vary(**vary) if vary else s


def interior(s):
    """Windows not clipped by t = 0 or the end of the scenario."""
    return [(a, b) for a, b in sc.all_windows(s) if a > 0 and b < s.t_end]


def test_defaults_unchanged_without_mask():
    s = make()
    t0 = sc.transit_times(s, 0)
    for (a, b), tc in zip(sc.all_windows(s)[1:], t0[1:]):
        assert (a, b) == pytest.approx((tc - 2 * HOUR, tc + 2 * HOUR))


@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
def test_window_edges_sit_on_the_mask_and_the_inside_is_above(dynamics):
    s = make(dynamics, pass_hours=None, elevation_mask_deg=30.0)
    m = sc.build_model(s)
    for a, b in interior(s):
        assert sc.elevation_deg(s, 0, a, m)[0] == pytest.approx(30.0, abs=1e-6)
        assert sc.elevation_deg(s, 0, b, m)[0] == pytest.approx(30.0, abs=1e-6)
        inside = sc.elevation_deg(s, 0, np.linspace(a, b, 200), m)
        assert inside.min() >= 30.0 - 1e-6
        assert sc.elevation_deg(s, 0, a - 60.0, m)[0] < 30.0 and sc.elevation_deg(s, 0, b + 60.0, m)[0] < 30.0


@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
def test_pass_hours_is_a_maximum_and_a_higher_mask_shortens(dynamics):
    base = make(dynamics, pass_hours=8.0, elevation_mask_deg=10.0)
    assert all(b - a == pytest.approx(8 * HOUR) for a, b in interior(base))             # 8 h fits above 10 deg
    high = make(dynamics, pass_hours=8.0, elevation_mask_deg=50.0)
    assert all(b - a < 8 * HOUR for a, b in interior(high))
    longer = make(dynamics, pass_hours=None, elevation_mask_deg=10.0)
    assert all(b - a > 8 * HOUR for a, b in interior(longer))                           # unset: the whole arc


def test_offset_moves_the_pass_and_the_horizon_cuts_it():
    s0 = make(pass_hours=4.0, offset_hours=0.0, elevation_mask_deg=10.0)
    c0 = np.array([0.5 * (a + b) for a, b in interior(s0)])
    last = None
    for off in (0.0, 2.0, 4.0, 6.0, 8.0):
        s = make(pass_hours=4.0, offset_hours=off, elevation_mask_deg=10.0)
        w = interior(s)
        assert len(w) == len(c0)
        centre = np.array([0.5 * (a + b) for a, b in w])
        dur = np.array([b - a for a, b in w])
        if off <= 4.0:
            assert np.allclose(dur, 4 * HOUR) and np.allclose(centre - c0, off * HOUR, atol=1.0)
        else:
            assert np.all(dur < 4 * HOUR)                       # cut by the set time
        if last is not None:
            assert np.all(dur <= last + 1e-6)                   # monotone in the offset
        last = dur
    assert interior(make(pass_hours=4.0, offset_hours=12.0, elevation_mask_deg=10.0)) == []   # entirely below


def test_no_visibility_means_no_pass_and_numbers_keep_counting():
    assert sc.all_windows(make(elevation_mask_deg=85.0)) == []
    s = make(pass_hours=4.0, elevation_mask_deg=10.0)
    nums = [n for n, _, _ in sc.numbered_windows(s, s.tracking[0])]
    assert nums == list(range(1, len(nums) + 1))
    lost = make(pass_hours=4.0, elevation_mask_deg=10.0, missing_passes=(3,))
    assert [n for n, _, _ in sc.numbered_windows(lost, lost.tracking[0])] == [n for n in nums if n != 3]


def test_mask_costs_knowledge_and_the_engine_matches_the_reference():
    free = make(days=6.0, pass_hours=8.0)
    masked = make(days=6.0, pass_hours=8.0, elevation_mask_deg=40.0)
    t = masked.t_end
    assert sc.knowledge(masked, t)[1] > sc.knowledge(free, t)[1]                          # shorter passes, less info
    rm, rp = sc.build_model(masked), sc.build_passes(masked)
    assert np.allclose(sc.knowledge(masked, t), sc.knowledge_at(rm, rp, t, dt=10.0), rtol=2e-5)


def test_describe_mentions_mask_and_offset():
    txt = sc.describe(make(pass_hours=6.0, offset_hours=1.5, elevation_mask_deg=15.0))
    assert "15 deg elevation" in txt and "+1.5 h" in txt and "at most" in txt
    assert "whole visible arc" in sc.describe(make(pass_hours=None))


# ------------------------------------------------------------------- common-visibility events
@pytest.mark.parametrize("dynamics", ["cruise", "kepler"])
def test_events_are_placed_at_the_best_common_elevation(dynamics):
    ev = an_event(first_day=1.0, every_days=2.0, visibility_mask_deg=10.0)
    s = sc.replace(make(dynamics, days=8.0, two=True), events=(ev,))
    m = sc.build_model(s)
    times = sc.event_times(s, ev)
    assert len(times) == 4
    for t in times:
        e = [sc.elevation_deg(s, i, t, m)[0] for i in (0, 1)]
        assert min(e) > 10.0
        for dt in (-600.0, 600.0, -3 * HOUR, 3 * HOUR):                      # no better common elevation nearby
            assert min(sc.elevation_deg(s, i, t + dt, m)[0] for i in (0, 1)) <= min(e) + 1e-6


def test_events_dropped_or_filtered_without_common_visibility():
    s = make(days=8.0, two=True)
    none = an_event(first_day=1.0, every_days=2.0, visibility_mask_deg=40.0)      # B never gets that high
    assert len(sc.event_times(s, none)) == 0
    explicit = an_event(times_days=(1.29, 1.0), visibility_mask_deg=10.0)          # 1.29 d is visible, 1.0 d not
    t = sc.event_times(s, explicit)
    assert len(t) == 1 and t[0] == pytest.approx(1.29 * DAY)


def test_better_than_the_hand_picked_offset():
    """The Phase 2 notebook used transit - 3.9 h (about 38 and 13 deg); the helper balances the two stations."""
    s = make(days=8.0, two=True)
    hand = an_event(first_day=3.0, every_days=2.0, transit_offset_hours=-3.9)
    auto = an_event(first_day=3.0, every_days=2.0, visibility_mask_deg=5.0)
    low = lambda ev: min(min(sc.elevation_deg(s, i, t)[0] for i in (0, 1)) for t in sc.event_times(s, ev))
    assert low(auto) > low(hand) + 5.0


def test_engine_runs_with_masked_passes_and_visible_events():
    ev = an_event(first_day=2.0, every_days=2.0, visibility_mask_deg=10.0)
    s = sc.replace(make("kepler", days=6.0, two=True, pass_hours=None, elevation_mask_deg=15.0), events=(ev,))
    los, sky = sc.knowledge(s, s.t_end)
    assert np.isfinite(sky) and sky < sc.knowledge(sc.replace(s, events=()), s.t_end)[1]
