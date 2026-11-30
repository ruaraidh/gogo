# The interface: trajectories, sources, stations

!!! note "The interface"
    This is the way to write a scenario. It lowers to the settings of the earlier pages (`Scenario.lowered()`), which the engine reads; the
    earlier constructors keep working as aliases and `from_legacy` brings a study written with them over. The studies are methods of the
    scenario and return named results with `.table()` and `.plot()`. The code blocks on this page are run by the test suite, in order.

A scenario says **what flies** (a `Trajectory` per spacecraft), **who listens** (`Station`) and **what is measured** (`Pass`, `Event`).
Everything has a name, and names are how the studies refer to things. Lengths of time are durations with a unit.

```python
from dataclasses import replace
import numpy as np
from gogo import Scenario, Station, Trajectory, Arc, Kepler, Impulse, AccelNoise, Prior, Pass, Event, Latency, Flyby, Patch, Planetocentric, from_legacy
from gogo.units import days, hours, minutes, seconds

MAD = Station("madrid", lat_deg=40.4, lon_deg=-4.25)
CAN = Station("canberra", lat_deg=-35.4, lon_deg=149.0)
```

## Durations and times

`days(59)`, `hours(6)`, `minutes(30)`, `seconds(1.5)` build a `Duration`; durations add, subtract and scale. A bare number is refused, so the unit is
always written. A **time** is a duration after the start of the scenario (`days(59)`) or an absolute epoch (`"2030-03-01T12:00:00"`, UTC).

```python
d = days(59) + hours(6)
assert d.days == 59.25 and (3 * hours(4)).hours == 12
try:
    Pass(name="x", observable="doppler+range", station="madrid", length=4.0, doppler_sigma_kms=1e-7, range_sigma_km=1e-3, sample=seconds(60))
except ValueError as err:
    assert "duration with a unit" in str(err)
```

Quantities that are not times keep their unit in the name: `lat_deg`, `sigma_kms2`, `error_kms`.

## A trajectory

A trajectory is **arcs with impulses between them**, and the prior knowledge of the state at the start. The first arc carries the state; the others
continue it. An impulse is an estimated manoeuvre: its nominal size is known, its execution error is what the data after it must recover.

```python
probe = Trajectory(
    Arc("cruise", Kepler(central="sun", origin="earth", axes="equatorial", cartesian=(4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0))),
    Impulse("tcm", at=days(10), dv_kms=(0.0, 0.0, 2e-3), error_kms=1e-5, axes="ecliptic"),
    Arc("after_tcm", Kepler(central="sun")),
    prior=Prior(position_km=1e3, velocity_kms=1e-3),
    noise=AccelNoise.preset("deep_space", interval=hours(48)),
)
assert probe.arcs == ("cruise", "after_tcm") and [i.name for i in probe.impulses] == ["tcm"]
```

`Kepler(central="earth", j2=True)` is an Earth orbiter, `Kepler(central="moon")` a lunar orbiter (its state relative to the Moon, `origin="moon"`;
landmarks on the Moon: [Recipes](recipes.md#a-lunar-orbiter-with-landmarks)), `Cruise(...)` constant velocity, `Proximity(small_body=..., srp=...)`
motion around a small body. The state is `cartesian`, `kepler` or `keprad`; the prior is `position_km` with `velocity_kms`, or `elements_sigma`,
or a `covariance`. `noise` is the unmodelled acceleration, independent per interval or, with `correlation=hours(...)`, a Gauss-Markov process;
`axes="rtn"` gives its 1-sigma on the radial, along-track and cross-track axes (one value or three). An `Impulse` may also have a `time_error`
(a `Duration`, 1-sigma): the burn happens early or late, and the data after it estimate by how much.

A flyby is **designed** from the encounter, and is one element of the trajectory; its manoeuvres follow it (they may fall inside the hyperbola):

```python
venus = Trajectory(Flyby(planet="venus", encounter=days(60), v_inf_kms=5.0, b_t_km=15000.0),
                   Impulse("tcm_a", at=days(59), dv_kms=(0.0, 0.0, 1e-3), error_kms=1e-5, axes="ecliptic"),
                   prior=Prior(position_km=1e3, velocity_kms=1e-3))
assert venus.arcs == ("heliocentric_in", "planetocentric", "heliocentric_out")
```

### Patches: changing the central body yourself

A designed flyby is one element; a **patch** lets you write the chain out, for geometry the design does not make (a sequence of planets, an
impulse in each frame). A `Patch` joins a heliocentric `Kepler(central="sun")` arc and a `Planetocentric` one (either way); the position and
velocity are continuous (the planet's heliocentric state is added or removed). The time of a patch is fixed, and the spacecraft must be on a
hyperbola about the planet at an entry patch, or the compile says so with the numbers.

```python
two_planets = Trajectory(
    Arc("cruise", Kepler(central="sun", origin="sun", axes="ecliptic", cartesian=(-9.5259e6, 1.08040e8, 2.0259e6, -39.55, -2.0, 0.5))),
    Patch("enter_venus", at=days(6.7)),
    Arc("venus", Planetocentric(planet="venus")),
    Impulse("inside", at=days(7.4), dv_kms=(1e-4, 0.0, 0.0), error_kms=2e-5, axes="ecliptic"),
    Arc("venus_after_burn", Planetocentric(planet="venus")),
    Patch("leave_venus", at=days(9.3)),
    Arc("cruise_on", Kepler(central="sun")),
    prior=Prior(position_km=1e3, velocity_kms=1e-3),
)
assert two_planets.arcs == ("cruise", "venus", "venus_after_burn", "cruise_on") and [p.name for p in two_planets.patches] == ["enter_venus", "leave_venus"]
```

An impulse lies between arcs of the same motion; the central body changes at a `Patch`. Elements are in time order. Explicit chains compile in the
engine (the reference solver refuses them), and `gogo.core.bplane` reads the B-plane of the first encounter. The same flyby written
this way gives the covariance of the designed one to 1e-10, and manoeuvres and random accelerations in either frame are checked against an independent integration.

### Arriving at an asteroid

Kepler from Earth, a manoeuvre, Kepler, a manoeuvre, then proximity operations: a `Patch` from a heliocentric `Kepler(central="sun")` arc to a
`Proximity` arc hands the heliocentric state over to a state relative to the small body at the time of the patch. The manoeuvres before the patch
reach the arrival state (their errors are known better once the proximity data come); those after it are ordinary proximity manoeuvres. Only one
arrival, no flyby in the same trajectory yet. `proximity.cruise_start(body, relative_km, relative_kms, t_arrival_s)` gives the heliocentric
start state of a cruise that, without manoeuvres, arrives with the wanted relative state.

```python
from gogo import Arc, Impulse, Kepler, Patch, Prior, Proximity, SmallBody, Srp, Trajectory, days, proximity
from gogo.settings import AU

body = SmallBody(name="asteroid", kepler=(0.92 * AU, 0.19, 3.3, 204.0, 126.7, 100.0), axes="ecliptic", prior_sigma=(100.0, 1e-5),
                 gm_km3s2=4e-9, gm_rel_sigma=0.3)
srp = Srp(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005)
x0 = proximity.cruise_start(body, relative_km=(-2000.0, 30.0, 0.0), relative_kms=(2e-4, 0.0, 0.0), t_arrival_s=days(6).s)
mission = Trajectory(
    Arc("cruise1", Kepler(central="sun", cartesian=tuple(x0), axes="ecliptic")),
    Impulse("tcm1", at=days(2), dv_kms=(0.0, 1e-4, 0.0), error_kms=1e-6, axes="ecliptic"),
    Arc("cruise2", Kepler(central="sun")),
    Impulse("tcm2", at=days(4), dv_kms=(1e-4, 0.0, 0.0), error_kms=1e-6, axes="ecliptic"),
    Arc("cruise3", Kepler(central="sun")),
    Patch("arrival", at=days(6)),
    Arc("proximity", Proximity(small_body=body, srp=srp)),
    prior=Prior(position_km=10.0, velocity_kms=1e-5),
)
```

## Sources

A `Pass` is a station's passes (`station=`, one per transit of the body) or the windows of a link (`between=`). The observable says what is
measured: `"doppler+range"`, `"doppler"`, `"range"` for a station; `"range"`, `"range_rate"`, `"angle"` joined by `+` for a link.
`Pass.preset("deep_space", ...)` starts from a named noise preset; any field overrides it. An `Event` is a discrete measurement (delta-DOR).
`Latency(delay, mode)` is how late the data arrive; `mode` is `"streaming"` or `"batch"`.

```python
scn = Scenario(
    trajectories={"probe": probe},
    stations=(MAD, CAN),
    sources=(
        Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4), latency=Latency(hours(6), "batch")),
        Event(name="ddor", observable="delta_dor", stations=("madrid", "canberra"), first=days(2), every=days(3), sigma=5e-11),
    ),
    start="2030-01-01T00:00:00", duration=days(20),
)
assert scn.lowered().tracking[0].latency_s == 6 * 3600.0
```

A source refers to its station and its body **by name**; a wrong name lists the valid ones. With a single trajectory the `body` may be left out.

## Studies and edits

Edits make copies and take names: pass numbers belong to a source.

```python
lost = scn.drop("mad", 3, 4, 5)
noisy = scn.degrade("mad", 3.0)
assert lost.source("mad").missing == (3, 4, 5) and scn.source("mad").missing == ()

end = lambda s: float(np.linalg.norm(s.evolution(grid=hours(12)).sigma_rtn[-1]))
assert end(lost) > end(scn) and end(noisy) > end(scn)
```

`scn.evolution(grid=hours(12))` samples the knowledge every `grid` and at the start and end of every pass; `scn.covariance(at=days(20))` is the state covariance
at one time (`at` is a time); `scn.describe()` prints the design. `replace(scn, ...)` changes anything else.

## The studies

Every study is a method of the scenario. `at` is a time (a duration after the start or an epoch; the default is the end of the scenario) and every
other duration carries its unit. Each returns a named result that holds the numbers, prints a `.table()` and draws a `.plot()`:

| Method | Result | What it answers |
|---|---|---|
| `scn.evolution(grid=hours(2))` | `Evolution` | the knowledge through time, sampled at the start and end of every pass |
| `scn.dropouts(at, metric, p_available, draws)` | `DropoutStudy` | the cost of losing each pass or pair, the ranking, a greedy order and a Monte Carlo |
| `scn.gradient(at, metric)` | `Gradients` | d metric / d (start, end, duration, placement, weight) of every pass, by autodiff |
| `scn.noise_scaling(scales, at, metric)` | `NoiseScaling` | the metric against a factor on the observation sigmas, and its exponent |
| `scn.window_sweep(durations, shifts, at, metric)` | `WindowSweep` | the metric on a grid of pass duration and placement |
| `scn.optimise(budget, at, metric)` | `ScheduleOptimum` | the tracking windows that minimise the metric under a time budget |
| `scn.bplane(at)`, `scn.bplane_evolution(grid)` | `BPlaneKnowledge` | the B-plane covariance of a flyby |
| `scn.amplification()`, `scn.linearity_check(at, samples)` | `Amplification`, `Linearity` | how the flyby maps an entry error; linear covariance against a Monte Carlo |

`metric` is `"los"`, `"sky"`, `"radial"`, `"along"`, `"cross"` or `"total"`.

```python
g = scn.gradient(at=days(20))
assert g.value > 0 and len(g.labels) >= 1 and g.table().startswith("metric: total")
assert (g.per_window("elasticity") <= 1e-12).all()                              # more weight never hurts

study = scn.dropouts(at=days(20), p_available=None)
assert len(study.ranking["order"]) == len(study.labels)
n = scn.noise_scaling((1.0, 2.0))
assert n.values[1] > n.values[0] and "exponent" in n.table()
```

## Bringing an existing study over

`from_legacy(settings_scenario)` writes a scenario of the earlier settings in this interface (sources are named `tracking1`, `link1`, `event1`;
arcs `arc1`, ...; impulses `manoeuvre1`, ...), and `.lowered()` gives the settings back. That is how every golden case of the test suite is checked.

```python
from gogo import scenario as sc
legacy = scn.lowered()
again = from_legacy(legacy)
assert again.lowered().tracking[0].pass_hours == 4.0 and list(again.trajectories) == ["probe"]
assert np.allclose(again.covariance(days(20)).P, scn.covariance(days(20)).P, rtol=1e-12, atol=0.0)
```

## What is not there yet

- **Ground passes** follow the transits of the body; a regular `every` is for links.
