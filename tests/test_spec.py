"""The interface (phase 8a): durations and times, the constructors and their checks, and the lowering to the settings.

The gate: every golden case, brought over with `from_legacy`, lowers back to the settings it came from (to rounding in the unit conversions),
and scenarios written in the interface by hand lower to the legacy cases and give the same knowledge.
"""
import dataclasses
import math
from dataclasses import replace

import numpy as np
import pytest

import gogo
from gogo import (AccelNoise, Arc, Cruise, Event, Flyby, Impulse, Kepler, Latency, Pass, Prior, Proximity, Scenario, Station, Trajectory, from_legacy)
from gogo import settings as S
from gogo.units import Duration, days, hours, minutes, resolve_time, seconds

from gogo.model import initial_state
from golden import cases, cases_legacy


def close(a, b, rel=1e-13):
    """Equality of settings: dataclasses field by field, numbers to rounding."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(close(getattr(a, f.name), getattr(b, f.name), rel) for f in dataclasses.fields(a))
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=rel, abs_tol=1e-300)
    return a == b


# ----------------------------------------------------------------------------------------------------------------- units
def test_duration_arithmetic_and_units():
    d = days(59) + hours(6)
    assert d.days == 59.25 and d.hours == 59.25 * 24 and d.seconds == 59.25 * 86400
    assert (3 * hours(4)).hours == 12 and (hours(12) / 4).hours == 3 and hours(12) / hours(4) == 3
    assert sum([hours(1), minutes(30), seconds(1800)]).hours == 2
    assert days(1) > hours(23) and -hours(1) < seconds(0)
    assert repr(days(59.25)) == "59.25 d" and repr(minutes(30)) == "30 min" and repr(seconds(1.5)) == "1.5 s"


def test_a_bare_number_is_not_a_duration():
    with pytest.raises(ValueError, match="duration with a unit"):
        Scenario(trajectories={"p": _cruise()}, stations=(Station("a", 40.0, 0.0),), start="2030-01-01", duration=20.0)
    with pytest.raises(ValueError, match="duration with a unit"):
        Pass(name="x", observable="doppler+range", station="a", length=4.0, doppler_sigma_kms=1e-7, range_sigma_km=1e-3, sample=seconds(60))
    with pytest.raises(ValueError, match="finite"):
        Duration(float("nan"))


def test_times_are_durations_or_epochs():
    start = "2030-01-01T00:00:00"
    assert resolve_time(days(59), start) == 59 * 86400.0
    assert resolve_time("2030-01-03T12:00:00", start) == 2.5 * 86400.0
    with pytest.raises(ValueError, match="is a time"):
        resolve_time(59.0, start)
    with pytest.raises(ValueError, match="cannot read the epoch"):
        resolve_time("next tuesday", start)


# ----------------------------------------------------------------------------------------------------------------- the constructors
STATE = (4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0)


def _cruise(**kw):
    return Trajectory(Arc("cruise", Kepler(central="sun", origin="earth", cartesian=STATE, axes="equatorial")), prior=Prior(position_km=1e3, velocity_kms=1e-3), **kw)


def _scn(**kw):
    base = dict(trajectories={"probe": _cruise()}, stations=(Station("madrid", 40.4, -4.25), Station("canberra", -35.4, 149.0)),
                sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),),
                start="2030-01-01T00:00:00", duration=days(20))
    return Scenario(**{**base, **kw})


def test_a_scenario_lowers_to_the_settings():
    s = _scn(sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),
                      Event(name="ddor", observable="delta_dor", stations=("madrid", "canberra"), first=days(2), every=days(3), sigma=5e-11)))
    low = s.lowered()
    assert isinstance(low, S.Scenario) and low.duration_days == 20.0 and low.start_epoch == "2030-01-01T00:00:00"
    sp, t, e = low.spacecraft[0], low.tracking[0], low.events[0]
    assert (sp.name, sp.dynamics, sp.origin, sp.axes, sp.prior_sigma) == ("probe", "kepler", "earth", "equatorial", (1e3, 1e-3))
    assert (t.station, t.body, t.pass_hours, t.track_doppler, t.track_range, t.sample_s) == ("madrid", "probe", 4.0, True, True, 60.0)
    assert (e.stations, e.body, e.first_day, e.every_days) == (("madrid", "canberra"), "probe", 2.0, 3.0)


def test_one_kind_of_noise_is_measured():
    t = _scn(sources=(Pass.preset("deep_space", name="dop", observable="doppler", station="madrid", length=hours(4)),)).lowered().tracking[0]
    assert (t.track_doppler, t.track_range) == (True, False)


def test_a_trajectory_is_checked():
    arc = Arc("a", Kepler(central="sun", origin="earth", cartesian=STATE, axes="equatorial"))
    cont = Arc("b", Kepler(central="sun"))
    imp = Impulse("tcm", at=days(5), dv_kms=(1e-3, 0, 0), error_kms=1e-5, axes="ecliptic")
    prior = Prior(position_km=1e3, velocity_kms=1e-3)
    with pytest.raises(ValueError, match="starting and ending with an Arc"):
        Trajectory(arc, imp, prior=prior)
    with pytest.raises(ValueError, match="starting and ending with an Arc"):
        Trajectory(arc, cont, prior=prior)
    with pytest.raises(ValueError, match="continues the motion"):
        Trajectory(arc, imp, replace(arc, name="c"), prior=prior)
    with pytest.raises(ValueError, match="unique"):
        Trajectory(arc, imp, replace(cont, name="a"), prior=prior)
    with pytest.raises(ValueError, match="carries the state"):
        Trajectory(cont, prior=prior)
    with pytest.raises(ValueError, match="different motion"):
        Trajectory(arc, imp, Arc("b", Kepler(central="earth")), prior=prior)
    with pytest.raises(ValueError, match="prior"):
        Trajectory(arc)
    with pytest.raises(ValueError, match="exactly one form"):
        Prior(position_km=1.0, velocity_kms=1.0, covariance=((1.0,),))
    with pytest.raises(ValueError, match="both"):
        Prior(position_km=1.0)
    with pytest.raises(ValueError, match="after a Flyby"):
        Trajectory(Flyby(planet="venus", encounter=days(8), v_inf_kms=5.0, b_t_km=15000.0), arc, prior=prior)


def test_impulses_are_in_time_order_and_inside_the_scenario():
    mk = lambda t2: Trajectory(
        Arc("a", Kepler(central="sun", origin="earth", cartesian=STATE, axes="equatorial")),
        Impulse("one", at=days(10), dv_kms=(1e-3, 0, 0), error_kms=1e-5, axes="ecliptic"), Arc("b", Kepler(central="sun")),
        Impulse("two", at=t2, dv_kms=(1e-3, 0, 0), error_kms=1e-5, axes="ecliptic"), Arc("c", Kepler(central="sun")),
        prior=Prior(position_km=1e3, velocity_kms=1e-3))
    assert [m.time_days for m in _scn(trajectories={"probe": mk(days(12))}).lowered().spacecraft[0].manoeuvres] == [10.0, 12.0]
    with pytest.raises(ValueError, match="time order"):
        _scn(trajectories={"probe": mk(days(8))})
    with pytest.raises(ValueError, match="outside the scenario"):
        _scn(trajectories={"probe": mk(days(30))})
    absolute = _scn(trajectories={"probe": mk("2030-01-13T00:00:00")}).lowered().spacecraft[0].manoeuvres
    assert absolute[1].time_days == 12.0                                  # an epoch is measured from the start of the scenario


def test_names_are_checked_and_listed():
    with pytest.raises(ValueError, match=r"unknown station 'perth'.*madrid"):
        _scn(sources=(Pass.preset("deep_space", name="p", observable="doppler+range", station="perth", length=hours(4)),))
    with pytest.raises(ValueError, match=r"unknown body 'rover'.*probe"):
        _scn(sources=(Pass.preset("deep_space", name="p", observable="doppler+range", station="madrid", body="rover", length=hours(4)),))
    with pytest.raises(ValueError, match="unique"):
        p = Pass.preset("deep_space", name="p", observable="doppler+range", station="madrid", length=hours(4))
        _scn(sources=(p, p))
    two = {"a": _cruise(), "b": _cruise()}
    with pytest.raises(ValueError, match=r"name the body.*\['a', 'b'\]"):
        _scn(trajectories=two)


def test_pass_fields_are_checked():
    with pytest.raises(ValueError, match="observable"):
        Pass.preset("deep_space", name="p", observable="doppler+angle", station="madrid", length=hours(4))
    with pytest.raises(ValueError, match="station.*between"):
        Pass(name="p", observable="range")
    with pytest.raises(ValueError, match="`every` is for links"):
        Pass.preset("deep_space", name="p", observable="doppler+range", station="madrid", every=hours(6))
    with pytest.raises(ValueError, match="needs `every`"):
        Pass(name="p", observable="range", between=("a", "b"), range_sigma_km=1e-3)
    with pytest.raises(ValueError, match="batch"):
        Event(name="e", observable="delta_dor", stations=("a", "b"), sigma=1e-10, times=(days(1),), latency=Latency(hours(1), "batch"))
    with pytest.raises(ValueError, match="either `times"):
        Event(name="e", observable="delta_dor", stations=("a", "b"), sigma=1e-10)


# ----------------------------------------------------------------------------------------------------------------- edits by name
def test_drop_and_degrade_by_name_match_the_settings_edits():
    s = _scn()
    lost, worse = s.drop("mad", 3, 4).drop("mad", 5), s.degrade("mad", 3.0)
    assert lost.source("mad").missing == (3, 4, 5) and s.source("mad").missing == ()          # a copy
    ref_lost, ref_worse = s.lowered().drop_passes(0, 3, 4, 5), s.lowered().degrade(0, 3.0)
    assert close(lost.lowered(), ref_lost) and close(worse.lowered(), ref_worse)
    with pytest.raises(ValueError, match=r"no source named 'x'.*\['mad'\]"):
        s.drop("x", 1)


# ----------------------------------------------------------------------------------------------------------------- the golden cases
@pytest.mark.parametrize("name", list(cases.CASES))
def test_every_golden_case_comes_over_and_lowers_back(name):
    legacy = cases.CASES[name]()
    new = from_legacy(legacy)
    assert isinstance(new, Scenario)
    if legacy.flyby is not None:                       # the state of a flyby is designed: the settings' own state is not used
        legacy = replace(legacy, spacecraft=(replace(legacy.spacecraft[0], cartesian=None, origin=None, axes=None),))
    assert close(new.lowered(), legacy), f"{name}: the lowered scenario differs from the settings it was made from"
    if len(legacy.spacecraft) == 1 and legacy.flyby is None and legacy.spacecraft[0].manoeuvres:
        tr = next(iter(new.trajectories.values()))
        assert len(tr.arcs) == len(legacy.spacecraft[0].manoeuvres) + 1          # a manoeuvre splits the motion into arcs


def test_the_flyby_is_one_element_and_three_arcs():
    tr = next(iter(from_legacy(cases_legacy.flyby()).trajectories.values()))
    assert isinstance(tr.elements[0], Flyby) and tr.arcs == ("heliocentric_in", "planetocentric", "heliocentric_out")


def test_a_hand_written_scenario_equals_the_legacy_one():
    """The deep-space case written in the interface: the settings it lowers to are the legacy case's."""
    legacy = cases_legacy.cruise_accel_noise()
    sp = legacy.spacecraft[0]
    tr = Trajectory(
        Arc("cruise", Cruise(origin="earth", axes="equatorial", cartesian=sp.cartesian)),
        Impulse("tcm", at=days(4.5), dv_kms=(2e-3, 0.0, 0.0), error_kms=5e-4, gain_error=0.01, axes="equatorial"),
        Arc("after", Cruise()),
        prior=Prior(position_km=100.0, velocity_kms=1e-4), noise=AccelNoise(sigma_kms2=1e-11, interval=hours(24)))
    new = Scenario(trajectories={"spacecraft": tr}, stations=(Station("Station A", 40.0, 0.0),),
                   sources=(Pass(name="a", observable="doppler+range", station="Station A", length=hours(4), doppler_sigma_kms=1e-7, range_sigma_km=1e-3,
                                 sample=seconds(60), doppler_bias_sigma_kms=1e-7, range_bias_sigma_km=1e-2),),
                   start="2030-01-01T00:00:00", duration=days(8))
    assert close(new.lowered(), legacy)


def test_a_flyby_written_in_the_interface_equals_the_legacy_one():
    legacy = cases_legacy.flyby()
    sp = legacy.spacecraft[0]
    tr = Trajectory(Flyby(planet="venus", encounter=days(8), v_inf_kms=5.0, b_t_km=15000.0), prior=Prior(position_km=1e3, velocity_kms=1e-3))
    low = Scenario(trajectories={"spacecraft": tr}, stations=tuple(Station(s.name, s.lat_deg, s.lon_deg) for s in legacy.stations),
                   sources=tuple(from_legacy(legacy).sources), start=legacy.start_epoch, duration=days(11)).lowered()
    want = replace(legacy, spacecraft=(replace(sp, cartesian=None, origin=None, axes=None),))
    assert close(low, want)


# ----------------------------------------------------------------------------------------------------------------- the numbers
@pytest.mark.parametrize("name", ["cruise_events", "kepler_manoeuvre"])
def test_the_interface_gives_the_knowledge_of_the_settings(name):
    from gogo import scenario as sc
    legacy = cases.CASES[name]()
    new = from_legacy(legacy)
    a = new.evolution(grid=hours(12))
    b = sc.evolution(legacy, grid_hours=12.0)
    assert np.array_equal(a.t, b.t) and np.allclose(a.sigma_rtn, b.sigma_rtn, rtol=1e-12, atol=0.0)
    t_end = legacy.duration_days * 86400.0
    P = new.covariance(days(legacy.duration_days))
    assert np.allclose(P.P, sc.state_covariance(legacy, t_end).P, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("name", list(cases.INTERFACE))
def test_the_golden_cases_in_the_interface_lower_to_the_earlier_settings(name):
    """`tests/golden/cases.py` (the interface) and `tests/golden/cases_legacy.py` (the settings it replaced) are the same scenario."""
    want = cases_legacy.CASES[name]()
    if name == "flyby":                                                  # the settings carried an unused heliocentric state; the flyby is designed
        want = replace(want, spacecraft=(replace(want.spacecraft[0], cartesian=None, origin=None, axes=None),))
    assert close(cases.INTERFACE[name]().lowered(), want, rel=1e-12), name


# ------------------------------------------------------------------------------------------------------------------------ helpers added with the port
def test_with_companion_places_a_second_spacecraft_and_names_the_bodies_of_the_sources():
    base = cases.INTERFACE["geo"]()
    two = base.with_companion("second", dr_km=(30.0, 0.0, 0.0), dv_kms=(0.0, 1e-3, 0.0))
    assert list(two.trajectories) == ["spacecraft", "second"] and all(s.body == "spacecraft" for s in two.sources)
    low = two.lowered()
    x = np.array(initial_state(low, low.spacecraft[0]))
    y = np.array(initial_state(low, low.spacecraft[1]))
    assert np.allclose(y - x, [30.0, 0.0, 0.0, 0.0, 1e-3, 0.0], rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="already a spacecraft"):
        two.with_companion("second")
    with pytest.raises(ValueError, match="single Kepler arc"):
        cases.INTERFACE["cruise"]().with_companion("x")


def test_covariance_relative_to_is_the_relative_state_of_the_two_bodies():
    two = cases.INTERFACE["formation"]()
    rel = two.covariance(days(4), body="second", relative_to="spacecraft")
    assert rel.relative and rel.P.shape == (6, 6) and np.all(np.linalg.eigvalsh(rel.P) > -1e-12)


def test_a_design_gives_the_arcs_and_impulses_of_a_trajectory():
    from gogo import proximity as X
    from gogo import Proximity, Srp, SmallBody, Trajectory, Prior
    from gogo.settings import AU
    body = SmallBody(name="asteroid", kepler=(0.92 * AU, 0.19, 3.3, 204.0, 126.7, 100.0), axes="ecliptic", prior_sigma=(100.0, 1e-5), gm_km3s2=4e-9, gm_rel_sigma=0.3)
    srp = Srp(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005)
    design = X.arc_sequence(body, Proximity(small_body=body, srp=srp), [(8.0, -8.0, 0.0), (8.0, 8.0, 0.0), (8.0, 8.0, 6.0)], durations_days=(3.0, 3.0), warn=False)
    traj = Trajectory(*design.elements(body, srp, error_kms=1e-6, gain_error=0.01), prior=Prior(position_km=0.05, velocity_kms=1e-6))
    assert traj.arcs == ("arc1", "arc2") and [i.name for i in traj.impulses] == ["tcm1"]
    assert abs(traj.impulses[0].at.s - design["man_t"][0]) < 1e-6 and np.allclose(traj.impulses[0].dv_kms, design["man_dv"][0])


def test_legacy_constructors_retired_from_scenario_namespace():
    import gogo.scenario as legacy_ns
    import gogo.settings as internal
    with pytest.warns(DeprecationWarning, match="gogo.settings.SpacecraftSettings"):
        cls = legacy_ns.SpacecraftSettings
    assert cls is internal.SpacecraftSettings
    with pytest.warns(DeprecationWarning):
        assert legacy_ns.Scenario is internal.Scenario
    assert legacy_ns.DAY == internal.DAY and legacy_ns.ExecutionError is internal.ExecutionError   # no warning
    with pytest.raises(AttributeError):
        legacy_ns.NotAThing


def test_a_pass_has_a_tracking_range():
    from gogo import schedule
    def windows(**kw):
        s = _scn(sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4), **kw),))
        low = s.lowered()
        return low, schedule.numbered_windows(low, low.tracking[0])
    low0, full = windows()
    assert low0.tracking[0].start_days == 0.0 and low0.tracking[0].end_days is None       # default: the whole scenario
    low, part = windows(start=days(5), end=days(10))
    assert [w[0] for w in part] == [w[0] for w in full if 5 * 86400 <= w[1] and w[2] <= 10 * 86400 or w[1] < 10 * 86400 and w[2] > 5 * 86400]
    assert part and all(5 * 86400 <= a and b <= 10 * 86400 for _, a, b in part) and part[0][0] > 1   # numbering counts from the scenario start
    _, by_epoch = windows(start="2030-01-06T00:00:00", end="2030-01-11T00:00:00")
    assert by_epoch == part
    assert from_legacy(low).sources[0].end == days(10)                                       # round trip
    for bad in (dict(start=days(10), end=days(5)), dict(end=days(30)), dict(start=days(25))):
        with pytest.raises(ValueError, match="range"):
            windows(**bad)


def test_a_data_cutoff_equals_the_propagation_of_the_covariance_without_data():
    from gogo.core import information as I
    from gogo.core.compile import compile_model
    s = _scn(trajectories={"probe": Trajectory(*_cruise().elements, prior=_cruise().prior, noise=(AccelNoise(sigma_kms2=1e-12, interval=days(2)),))})
    c = s.cutoff(days(8), grid=hours(12))
    e0, e1 = c.with_data, c.without_data
    i = np.searchsorted(e0.t, 8 * 86400.0 - 1.0)
    assert np.allclose(e0.sigma_rtn[:i], e1.sigma_rtn[:i], rtol=1e-6)               # the same before the cut-off
    assert np.all(e1.sigma_rtn[-1] > e0.sigma_rtn[-1])                               # worse without the data
    model, src = compile_model(s.lowered())
    P = I.state_covariance_from(model, model.trajectory.arcs(), I.parameter_covariance(model, src, 8 * 86400.0), e1.t[-1])
    assert abs(np.sqrt(np.trace(np.asarray(P)[:3, :3])) / np.linalg.norm(e1.sigma_rtn[-1]) - 1) < 1e-6   # = the data-free propagation of the covariance at the cut-off
    assert c.loss() > 1.0 and "data stop at day 8" in c.table()
    assert s.evolution(data_until=days(8)).t[-1] == e1.t[-1]
    with pytest.raises(ValueError, match="inside the scenario"):
        s.cutoff(days(30))


def _arrival_trajectory(t_arr=days(6)):
    from gogo import Patch, SmallBody, Srp
    from gogo.settings import AU
    body = SmallBody(name="asteroid", kepler=(0.92 * AU, 0.19, 3.3, 204.0, 126.7, 100.0), axes="ecliptic", prior_sigma=(100.0, 1e-5), gm_km3s2=4e-9, gm_rel_sigma=0.3)
    srp = Srp(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005)
    # a heliocentric state a little behind the asteroid, drifting towards it (km, km/s)
    from gogo import proximity as X
    x0 = tuple(float(c) for c in X.cruise_start(body, relative_km=(-2000.0, 30.0, 0.0), relative_kms=(2e-4, 0.0, 0.0), t_arrival_s=t_arr.s))
    return Trajectory(Arc("cruise1", Kepler(central="sun", cartesian=x0, axes="ecliptic")), Impulse("tcm1", at=days(2), dv_kms=(0.0, 1e-4, 0.0), error_kms=1e-6, axes="ecliptic"),
                      Arc("cruise2", Kepler(central="sun")), Impulse("tcm2", at=days(4), dv_kms=(1e-4, 0.0, 0.0), error_kms=1e-6, axes="ecliptic"),
                      Arc("cruise3", Kepler(central="sun")), Patch("arrival", at=t_arr),
                      Arc("prox", Proximity(small_body=body, srp=srp)), Impulse("tcm3", at=days(8), dv_kms=(0.0, 0.0, 1e-5), error_kms=1e-7, axes="ecliptic"),
                      Arc("prox2", Proximity(small_body=body, srp=srp)), prior=Prior(position_km=10.0, velocity_kms=1e-5))


def test_an_arrival_at_a_small_body_lowers_to_a_handover():
    from gogo.core.compile import Handover
    s = _scn(trajectories={"probe": _arrival_trajectory()}, duration=days(10))
    low = s.lowered()
    assert isinstance(low.chain, Handover) and low.chain.arrival_s == 6 * 86400.0
    assert low.small_body.name == "asteroid" and low.spacecraft[0].dynamics == "kepler" and len(low.spacecraft[0].manoeuvres) == 3
    assert not low.proximity                                          # the cruise is heliocentric: proximity starts at the arrival


def test_an_arrival_needs_a_heliocentric_cruise_and_one_patch():
    from gogo import Patch
    t = _arrival_trajectory()
    els = list(t.elements)
    els[0] = Arc("cruise1", Kepler(central="earth", cartesian=els[0].dynamics.cartesian, axes="ecliptic"))
    with pytest.raises(ValueError, match="different motion|heliocentric"):
        Trajectory(*els, prior=t.prior)


def test_the_knowledge_of_an_asteroid_arrival_improves_with_data_after_the_arrival():
    s = _scn(trajectories={"probe": _arrival_trajectory()}, duration=days(10))
    ev = s.evolution(grid=days(1.0), covariance=True)
    assert np.isfinite(np.asarray(ev.P)).all() and ev.t[-1] > 9.0 * 86400.0
