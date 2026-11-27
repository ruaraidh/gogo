# Building a scenario

Eight short steps from the simplest scenario to a proximity-operations one, written in the [interface](interface.md). Every code block on this
page is run by the test suite (`tests/test_guide_code.py`), in order, in one namespace: what you see works. Every field is described in the
[interface reference](interface-reference.md); the axes and units are in [Frames and conventions](frames.md).

The rules that keep a scenario readable:

* **Everything has a name.** A trajectory is a name in `trajectories`, a station has a `name`, a source has a `name`; sources refer to stations and bodies by
  those names, and the studies refer to a source by its name. A wrong name raises an error that lists the valid ones.
* **What belongs to a spacecraft is in its trajectory**: its arcs, its impulses (manoeuvres), its prior and its random accelerations.
* **Scenarios are immutable**: a variant is a copy (`dataclasses.replace`, or the methods `scn.drop`, `scn.degrade`, `scn.with_companion` and those in the [recipes](recipes.md)).
* **Times carry their unit**: `days(14)`, `hours(4)`, never a bare number.

```python
from dataclasses import replace
import numpy as np
from gogo import Scenario, Station, Trajectory, Arc, Cruise, Kepler, Proximity, Flyby, Impulse, AccelNoise, Prior, Pass, SmallBody, Srp
from gogo.units import days, hours, minutes, seconds
from gogo.settings import AU, R_EARTH

MAD = Station("madrid", lat_deg=40.4, lon_deg=-4.25)
CAN = Station("canberra", lat_deg=-35.4, lon_deg=149.0)
DEEP = (4.98347268e7, 4.98347268e7, 2.56515107e7, 4.0, -6.0, 3.0)         # geocentric, equatorial axes: about 0.5 AU away at RA 45 deg, Dec 20 deg
```

## 1 · A cruise to Mars-like distance

One spacecraft at constant velocity, one station, one 4 h Doppler and range pass a day. The noise values come from a [preset](presets.md).

```python
cruise = Scenario(
    trajectories={"probe": Trajectory(Arc("cruise", Cruise(cartesian=DEEP, origin="earth", axes="equatorial")), prior=Prior(position_km=1e3, velocity_kms=1e-3))},
    stations=(MAD,),
    sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),),
    start="2030-01-01T00:00:00", duration=days(14))
print(cruise.describe())
ev = cruise.evolution(grid=hours(12))
assert ev.sigma_sky[-1] < ev.sigma_sky[0]
```

`describe` lists what the engine will see: station, passes, observables and noise. `evolution` gives the knowledge of the state after the
data up to each time (`sigma_los`, `sigma_sky`, `sigma_rtn`; see [Knowledge and metrics](metrics.md)); `.table()` and `.plot()` show it.

## 2 · The same spacecraft on a heliocentric arc

`Kepler(central="sun")` follows the Sun's gravity with the Earth on its own orbit: the stations move and the geometry changes over weeks.
Position and velocity at the epoch are still given relative to the Earth centre, in equatorial axes.

```python
prior = Prior(position_km=1e3, velocity_kms=1e-3)
kepler = replace(cruise, trajectories={"probe": Trajectory(Arc("cruise", Kepler(central="sun", cartesian=DEEP, origin="earth", axes="equatorial")), prior=prior)},
                 duration=days(30))
print(kepler.describe())
```

## 3 · An Earth orbiter

`Kepler(central="earth")` takes the orbit as `kepler` or `keprad` elements about the Earth (**radii from the Earth centre**, not altitudes; `R_EARTH` converts
Earth radii). Passes can be scheduled by orbit phase, and the random accelerations belong to the trajectory (`noise=`).

```python
orbiter = Scenario(
    trajectories={"probe": Trajectory(Arc("orbit", Kepler(central="earth", keprad=(6.0 * R_EARTH, 17.0 * R_EARTH, 15.0, 0.0, 0.0, 0.0), origin="earth", axes="equatorial")),
                                      prior=Prior(position_km=10.0, velocity_kms=1e-3), noise=AccelNoise.preset("earth_orbit"))},
    stations=(MAD,),
    sources=(Pass.preset("ground_earth_orbit", name="mad", observable="doppler+range", station="madrid", passes_per_orbit=2, length=minutes(5),
                         slide=hours(6), elevation_mask_deg=10.0),),
    start="2030-01-01T00:00:00", duration=days(6))
print(orbiter.describe())
```

## 4 · Several stations

Add stations and one source per station; each source names its station.

```python
net = replace(kepler, stations=(MAD, CAN),
              sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(4)),
                       Pass.preset("deep_space", name="can", observable="doppler+range", station="canberra", length=hours(4))))
print(net.describe())
```

A wrong name is refused with the list of valid ones:

```python
try:
    replace(net, sources=(Pass.preset("deep_space", name="per", observable="doppler+range", station="perth", length=hours(4)),))
except ValueError as err:
    print(err)
```

## 5 · A second body and a link between the two

A second body is another trajectory with its own name; a `Pass` with `between=(a, b)` measures between two bodies, and a station pass with `body=` tracks one
of them from the ground. Once there are two bodies every source names its `body`.

```python
pair = orbiter.with_companion("companion", dr_km=(30.0, 0.0, 0.0), dv_kms=(0.0, 1e-3, 0.0), of="probe")
pair = replace(pair, sources=(replace(pair.source("mad"), body="probe"),
                              Pass(name="link", observable="range", between=("probe", "companion"), length=hours(1), every=hours(6),
                                   range_sigma_km=1e-3, sample=seconds(60))))
print(pair.describe())
rel = pair.covariance(days(6), body="companion", relative_to="probe")
print(rel.sigmas()[:3])
```

`with_companion` copies the first body's dynamics and prior and shifts its state by `dr_km`, `dv_kms` (in the given `axes`, equatorial by default; see [Frames](frames.md)).

## 6 · Manoeuvres

An estimated impulsive velocity change is an `Impulse` between two arcs of the trajectory that makes it. `axes` says in which axes `dv_kms` is given.

```python
tcm = Trajectory(Arc("before", Kepler(central="sun", cartesian=DEEP, origin="earth", axes="equatorial")),
                 Impulse("tcm", at=days(10), dv_kms=(0.0, 2e-3, 5e-4), error_kms=1e-5, gain_error=0.01, axes="equatorial"),
                 Arc("after", Kepler(central="sun")), prior=prior)
with_burn = replace(net, trajectories={"probe": tcm})
print(with_burn.describe())
```

## 7 · A planetary flyby

`Flyby` designs the nominal trajectory from the encounter geometry (the spacecraft's range, direction and velocity are then not given). Its manoeuvres follow it.

```python
flyby = replace(net, trajectories={"probe": Trajectory(Flyby(planet="venus", encounter=days(60), v_inf_kms=5.0, b_t_km=15000.0), prior=prior)}, duration=days(70))
print(flyby.describe())
```

## 8 · Proximity operations around a small body

A proximity scenario has a **small body** (`SmallBody`: heliocentric state and prior, GM) and a spacecraft whose arcs are `Proximity(small_body=..., srp=...)`;
the state is **relative to the body** and the solar pressure is `Srp`. The scenario then has two bodies, `"probe"` and the small body (by its name); lidar and
optical measurements are links between them. Manoeuvres are impulses between arcs, as everywhere.
(`gogo.proximity.arc_sequence` designs a sequence of arcs from waypoints; see [Proximity](../principles/proximity.md).)

```python
asteroid = SmallBody(name="asteroid", kepler=(0.92 * AU, 0.19, 3.3, 204.0, 126.7, 100.0), axes="ecliptic", prior_sigma=(100.0, 1e-5), gm_km3s2=4.0e-9, gm_rel_sigma=0.3)
near = Proximity(small_body=asteroid, srp=Srp(cr=1.2, cr_sigma=0.1, area_to_mass_m2kg=0.005))
first = Proximity(cartesian=(8.0, -8.0, 0.0, 0.0, 2e-5, 0.0), axes="ecliptic", small_body=asteroid, srp=near.srp)
prox = Scenario(
    trajectories={"probe": Trajectory(Arc("approach", first),
                                      Impulse("burn", at=days(3), dv_kms=(1e-5, -2e-5, 5e-6), error_kms=1e-6, gain_error=0.01, axes="ecliptic"),
                                      Arc("hover", near), prior=Prior(position_km=0.05, velocity_kms=1e-6))},
    stations=(MAD,),
    sources=(Pass.preset("deep_space", name="mad", observable="doppler+range", station="madrid", length=hours(6)),
             Pass(name="lidar", observable="range", between=("probe", "asteroid"), length=hours(6), every=days(1), range_sigma_km=1e-4, sample=seconds(60)),
             Pass(name="optical", observable="angle", between=("probe", "asteroid"), length=hours(6), every=days(1), angle_sigma_rad=1e-4, sample=seconds(60))),
    start="2030-01-01T00:00:00", duration=days(6))
print(prox.describe())
```

Where to go next: the [recipes](recipes.md) for everyday edits of a scenario, the [interface reference](interface-reference.md) for every field, and
[Where things live](where.md) for which table owns what.
