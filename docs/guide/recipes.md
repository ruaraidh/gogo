# Recipes

Everyday edits of a scenario, each a few lines. A scenario is immutable, so every recipe returns a copy; `drop`, `degrade` and `with_companion` are methods
of `Scenario` and anything else is a `dataclasses.replace`. Sources are found by their name (`scn.source("mad")`). The code blocks on this page are run by
the test suite, in order, in one namespace.

```python
from dataclasses import replace
import numpy as np
from gogo import Scenario, Station, Trajectory, Arc, Kepler, Impulse, AccelNoise, Prior, Pass, Event, Latency
from gogo.model import epoch_for_first_transit
from gogo.units import days, hours, seconds

MAD = Station("madrid", lat_deg=40.4, lon_deg=-4.25)
CAN = Station("canberra", lat_deg=-35.4, lon_deg=149.0)
DEEP = (4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0)
base = Scenario(
    trajectories={"probe": Trajectory(Arc("cruise", Kepler(central="sun", cartesian=DEEP, origin="earth", axes="equatorial")), prior=Prior(position_km=1e3, velocity_kms=1e-3))},
    stations=(MAD, CAN),
    sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),
             Event(name="ddor", observable="delta_dor", stations=("madrid", "canberra"), first=days(2), every=days(3), sigma=5e-11)),
    start="2030-01-01T00:00:00", duration=days(20))

def total(scn):
    """RSS of the position knowledge at the end [km]."""
    return float(np.linalg.norm(scn.evolution(grid=hours(12)).sigma_rtn[-1]))

ref_total = total(base)
```

## Delay the data (latency)

Real orbit determination works on data that arrive late. Every source has a `latency=Latency(delay, mode)`: `"streaming"` (the data of a pass arrive as
they are taken, `delay` late) or `"batch"` (the whole pass arrives at once, `delay` after its end). The knowledge at time $t$ is computed from what has
arrived by $t$. Only the engine evaluates latency; the reference solver (`engine="reference"`) refuses it with a message.

```python
late = replace(base, sources=tuple(replace(s, latency=Latency(hours(6), "streaming")) for s in base.sources))
assert total(late) >= ref_total * (1 - 1e-9)           # data that arrive later are never worth more
```

A study of the cost of a delay in the ground orbit determination is one call: the state covariance at one epoch for a list of extra delays
that apply to every source.

```python
from gogo.core import information as info
from gogo.core.compile import compile_model

model, sources = compile_model(base.lowered())
delays_h = np.array([0.0, 6.0, 24.0, 72.0])
P = np.asarray(info.delay_sweep(model, sources, base.duration.s, delays_h * 3600.0))        # (4, 6, 6)
position_sigma = np.sqrt(np.trace(P[:, :3, :3], axis1=1, axis2=2))                          # RSS position [km] per delay
assert np.all(np.diff(position_sigma) >= -1e-9 * position_sigma[:-1])
```

## Drop passes (prune the schedule)

Passes are numbered from 1 in time order, within their source. `drop(source, *numbers)` loses them; a lost pass is simply not measured.

```python
lost = base.drop("mad", 3, 4, 5)
assert lost.source("mad").missing == (3, 4, 5)
assert total(lost) > ref_total
```

To keep only some passes, drop the others: `base.drop("mad", *[k for k in range(1, 21) if k % 2 == 0])` keeps every other pass.
To remove a whole source, take it out of the tuple: `replace(scn, sources=scn.sources[1:])`.

## Track in time ranges

A pass covers the whole scenario unless it has a range: `start` and `end` are durations after the scenario start or epoch strings (default: the scenario start and end).
Several entries with different names, settings and ranges give a schedule in phases; numbers (`missing`, `drop`) keep counting from the scenario start.

```python
phased = replace(base, sources=(
    Pass.preset("deep_space", name="early", observable="doppler+range", station="madrid", length=hours(8), end=days(5)),
    Pass.preset("deep_space", name="late", observable="doppler+range", station="madrid", length=hours(2), start="2030-01-11T00:00:00"),
    base.source("ddor")))
assert phased.lowered().tracking[0].end_days == 5.0 and phased.lowered().tracking[1].start_days == 10.0
assert total(phased) > 0
```

## Lose the data (a cut-off)

`cutoff(at)` shows what happens when all the data stop at `at` (a duration or an epoch): the knowledge with all the data next to the knowledge when
nothing is measured after `at`. The state keeps being propagated, and its random accelerations and manoeuvre errors keep acting, so the knowledge degrades.
`evolution(data_until=at)` gives the second curve alone.

```python
probe = base.trajectories["probe"]
noisy = replace(base, trajectories={"probe": Trajectory(*probe.elements, prior=probe.prior, noise=(AccelNoise(sigma_kms2=1e-12, interval=days(2)),))})
cut = noisy.cutoff(days(8), grid=hours(12))
assert cut.loss() > 1.0                       # worse at the end than with the data
print(cut.table())                            # cut.plot() draws both curves with a line at the cut-off
```

## Random accelerations in RTN axes

An unmodelled acceleration often has a direction: solar pressure pushes away from the Sun, a leak along a body axis. `AccelNoise(..., axes="rtn")`
gives its 1-sigma on the radial, along-track and cross-track axes of the nominal orbit (about the Earth or the Sun, the centre of the motion), one value
or three, `(R, T, N)`. A new value every `interval`, as a velocity change at the middle of the interval; `correlation=` correlates them per axis.

```python
rtn = replace(base, trajectories={"probe": Trajectory(*probe.elements, prior=probe.prior,
                                                      noise=(AccelNoise(sigma_kms2=(0.5e-12, 2e-12, 0.5e-12), interval=days(1), axes="rtn"),))})
assert total(rtn) >= ref_total                # noise only adds uncertainty
```

## Degrade passes

`degrade(source, factor)` multiplies the noise of a source. Weather on a single pass is a weight profile for that pass: weights at evenly spaced
knots, 0 = no data (the profile is linear in between).

```python
noisy = base.degrade("mad", 3.0)
rainy = replace(base, sources=(replace(base.source("mad"), pass_profiles=((5, (1, 1, 0, 0, 1, 1)),)), base.source("ddor")))     # pass 5 loses its middle
assert total(noisy) > ref_total and total(rainy) >= ref_total
```

Any field of a source is changed the same way: `replace(base.source("mad"), length=hours(6), elevation_mask_deg=15.0)`.

## Drop or degrade events

Events (delta-DOR, optical images) are a series per source. Thin a series by changing its spacing, or worsen it:

```python
sparse = replace(base, sources=(base.source("mad"), replace(base.source("ddor"), every=days(6))))     # every sixth day instead of every third
worse = base.degrade("ddor", 4.0)                                                                     # four times the noise
none = replace(base, sources=(base.source("mad"),))                                                   # no delta-DOR at all
assert total(none) >= ref_total
```

## Change the properties of a link

```python
two = base.with_companion("companion", dr_km=(30.0, 0.0, 0.0), dv_kms=(0.0, 1e-3, 0.0))
two = replace(two, sources=(two.source("mad"), Pass(name="link", observable="range", between=("probe", "companion"), length=hours(1), every=hours(12),
                                                            range_sigma_km=1e-3, sample=seconds(60))))
better = replace(two, sources=(two.source("mad"), replace(two.source("link"), range_sigma_km=1e-4, rate_sigma_kms=1e-7, length=hours(2))))     # better lidar, longer windows
fewer = two.drop("link", 2, 4)                                                                                                                  # two windows lost
assert better.source("link").rate_sigma_kms == 1e-7 and fewer.source("link").missing == (2, 4)
```

## Start from a preset and override

```python
sloppy = replace(base, sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", doppler_sigma_kms=1e-6, length=hours(2)),))
assert sloppy.source("mad").doppler_sigma_kms == 1e-6
```

The available presets are listed by `gogo.settings.preset_names()` ([Noise presets](presets.md)).

## Add a station

```python
goldstone = Station("goldstone", lat_deg=35.4, lon_deg=-116.9)
more = replace(base, stations=(*base.stations, goldstone),
               sources=(*base.sources, replace(base.source("mad"), name="gold", station="goldstone")))
assert [s.name for s in more.stations] == ["madrid", "canberra", "goldstone"] and len(more.sources) == 3
```

A new station with the passes of an existing source is a copy of that source under a new name and station.

## Shift the first transit away from t = 0

The Earth rotation follows from `start`; this picks a start epoch (on the given date) so that the first transit at a station is `hours` after it.

```python
low = base.lowered()
shifted = replace(base, start=epoch_for_first_transit(low.spacecraft[0], low.stations[0], 6.0))
print(shifted.describe().splitlines()[3])
```

## Move or change a manoeuvre

```python
def with_burn(at=days(10), error_kms=1e-5, gain_error=0.0, time_error=None):
    arcs = base.trajectories["probe"]
    return replace(base, trajectories={"probe": Trajectory(arcs.elements[0], Impulse("tcm", at=at, dv_kms=(0.0, 2e-3, 0.0), error_kms=error_kms, gain_error=gain_error,
                                                                                     time_error=time_error, axes="equatorial"),
                                                           Arc("after", Kepler(central="sun")), prior=arcs.prior)})

planned, later, sloppy_burn = with_burn(), with_burn(at=days(14)), with_burn(error_kms=1e-4, gain_error=0.02)
late_or_early = with_burn(time_error=seconds(60))        # the time of the burn is uncertain by a minute (1-sigma)
assert [i.name for i in planned.trajectories["probe"].impulses] == ["tcm"] and later.trajectories["probe"].impulses[0].at == days(14)
```

The impulses of a spacecraft are `scn.trajectories[name].impulses`; a trajectory is immutable, so a change is a new `Trajectory` with the same arcs.
`time_error` makes the time of the burn uncertain: one more estimated parameter (the delay, nominal zero), which the data after the burn must
recover; a later burn leaves the old velocity on for longer, so it moves the state after it by about |dv| per second of delay.

## Random accelerations

```python
def with_noise(scn, noise):
    t = scn.trajectories["probe"]
    return replace(scn, trajectories={"probe": Trajectory(*t.elements, prior=t.prior, noise=noise)})

floor = with_noise(base, AccelNoise.preset("deep_space"))
assert floor.trajectories["probe"].noise[0].interval == hours(48)
```

Real unmodelled accelerations (solar pressure, outgassing) are not independent from one interval to the next. `correlation` makes the
intervals a first-order Gauss-Markov process, the values of two intervals correlating as $e^{-|\Delta t|/\tau}$. The engine evaluates it; the
reference solver refuses it with a message.

```python
correlated = with_noise(base, AccelNoise.preset("deep_space", correlation=hours(96)))
k_ind = np.linalg.norm(floor.evolution(grid=hours(12)).sigma_rtn[-1])
k_cor = np.linalg.norm(correlated.evolution(grid=hours(12)).sigma_rtn[-1])
assert k_ind > 0 and k_cor > 0 and k_ind != k_cor
```

## A lunar orbiter with landmarks

`Kepler(central="moon")` is a lunar orbiter (two-body about the Moon, its state relative to the Moon, `origin="moon"`), tracked from the Earth; a
ground pass is cut where the Moon hides the spacecraft. `Landmark`s are points on the Moon (in its body-fixed axes) that an onboard camera sees:
an `Event` with `observable="landmark"` measures the direction from the spacecraft to one, at the times asked for when the spacecraft is above the
landmark's horizon by `visibility_mask_deg` (default 30). A landmark's position (`sigma_km`) and the Moon's orientation (`MoonOrientation`, the
rotation phase and the pole) can be estimated.

```python
from gogo import Landmark, MoonOrientation, Event
from gogo.units import minutes

orbiter = Trajectory(Arc("orbit", Kepler(central="moon", kepler=(1837.4, 0.01, 90.0, 30.0, 0.0, 0.0), origin="moon", axes="equatorial")),
                     prior=Prior(position_km=1.0, velocity_kms=1e-3))
crater = Landmark("crater", lat_deg=45.0, lon_deg=-40.0, sigma_km=0.1)
lunar = Scenario(trajectories={"lo": orbiter}, stations=(Station("madrid", lat_deg=40.4, lon_deg=-4.25),),
                 sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(6)),
                          Event(name="camera", observable="landmark", stations=(), landmark="crater", sigma=1e-4, first=minutes(1), every=minutes(1),
                                visibility_mask_deg=10.0)),
                 start="2030-01-01T00:00:00", duration=days(3), landmarks=(crater,), moon_orientation=MoonOrientation(0.01, 0.01, 0.01))
print(lunar.describe())
```

## The methods and where the rest is

| Method | Does |
|---|---|
| `drop(source, *numbers)` | lose passes of a source |
| `degrade(source, factor)` | noise of a source times `factor` |
| `with_companion(name, dr_km, dv_kms, of=None)` | a second spacecraft flying relative to the first |
| `source(name)` | the source of that name |
| `replace(scn, ...)` | anything else: stations, sources, trajectories, start, duration |

Sources, stations and bodies are all named; the studies ([interface](interface.md)) take the same names.
