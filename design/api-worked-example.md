# API worked example (draft, not implemented)

**As built in phase 8a** (runnable: `docs/guide/interface.md`; the sketches below are the draft and differ in these points):

- Times are `at=days(59)` (a `Duration` after the start) or an absolute epoch string; there is no `day=`. Every length of time is a `Duration`.
- `Arc` has no `until`: an arc runs to the next impulse (or the end), so there is one place for each time. `Impulse` needs `axes=`.
- Random accelerations belong to the trajectory, `Trajectory(..., noise=AccelNoise(...))`, with an optional span; the grid of intervals is that of the whole span, as before.
- `Trajectory.flyby(...)` is the element `Flyby(...)`: `Trajectory(Flyby(...), Impulse(...), prior=...)`.
- `Prior` is given to the trajectory (`prior=Prior(position_km=..., velocity_kms=...)`); spacecraft are `trajectories={name: Trajectory}`.
- A ground `Pass` follows the transits of the body, so it has `length`/`offset`, not `every` (`every` is for links, `between=`). Noise comes from `Pass.preset(...)`.
- The dynamics say where the state is measured from: `Kepler(central="sun", origin="earth", ...)`.
- `Patch` and `Planetocentric` as elements (explicit chains) are built in phase 8b-2 (heliocentric Kepler <-> planetocentric, `Patch(name, at=...)`, `Planetocentric(planet=...)`); other changes of dynamics between arcs and the named results are phase 8c.

Status of the draft: a draft of what a gogo script looks like when decisions 1A–4A are all taken (explicit trajectory, one `Source` family,
named result objects, handover declared in the trajectory). Nothing here runs yet. Every construct is mapped to what the core
already does in section 3, so that the draft is a statement of intent about the surface, not a new model.

Principles carried over: explicit configuration, names only (stations, arcs, impulses and sources are referred to by name, a wrong name
lists the valid ones), units in field names (`_km`, `_kms`, `_s`, `_days`), immutable settings, one way to say each thing.

## 1. The script: a Venus flyby with a manoeuvre, tracking and delta-DOR

```python
import numpy as np
from gogo import Scenario, Station, Trajectory, Arc, Kepler, Planetocentric, Impulse, Patch, AccelNoise
from gogo import Pass, Event, Latency, Prior
from gogo.units import DAY, HOUR

MAD = Station("madrid", lat_deg=40.4, lon_deg=-4.25)
CAN = Station("canberra", lat_deg=-35.4, lon_deg=149.0)

# --- the trajectory: what is written is what is computed ----------------------------------------------------------------
# Heliocentric cruise, a Venus hyperbola, heliocentric cruise. The two patches are frame changes at the sphere of influence.
traj = Trajectory(
    Arc("cruise_in",  Kepler(central="sun", cartesian=(...), axes="ecliptic"), until_day=55.0,
        noise=AccelNoise.preset("srp_cruise", interval_hours=12.0)),
    Patch("soi_in", to="venus"),                                         # sun -> venus at the nominal epoch, parameter-free
    Arc("venus",      Planetocentric("venus"), until_day=65.0),
    Impulse("tcm_a",  day=59.0, dv_kms=(0.0, 0.0, 2e-3), error_kms=1e-5),   # estimated manoeuvre inside the hyperbola
    Patch("soi_out",  to="sun"),
    Arc("cruise_out", Kepler(central="sun"), until_day=70.0,
        noise=AccelNoise.preset("srp_cruise", interval_hours=12.0)),
)
```

The state of each arc after the first is not given: it follows by continuity through the boundary in front of it. The first arc carries the
estimated state; `Prior(position_km=1e3, velocity_kms=1e-3)` goes on the trajectory (`Trajectory(..., prior=Prior(...))`).

A flyby that is *designed* from an encounter (the present `FlybySettings`) is a constructor that returns exactly such a trajectory, so that
it can be inspected and edited:

```python
traj = Trajectory.flyby(
    planet="venus", encounter_day=60.0, v_inf_kms=5.0, approach_az_deg=0.0, approach_el_deg=0.0,
    b_t_km=15000.0, b_r_km=0.0,
    manoeuvres=(Impulse("tcm_a", day=59.0, dv_kms=(0.0, 0.0, 2e-3), error_kms=1e-5),),
    noise=AccelNoise.preset("srp_cruise", interval_hours=12.0),
    prior=Prior(position_km=1e3, velocity_kms=1e-3),
)
print(traj)          # the six elements above, with their epochs: Arc cruise_in, Patch soi_in, Arc venus, ...
traj.arcs            # ("cruise_in", "venus", "cruise_out")
traj.design          # periapsis radius, eccentricity, turn angle, B-plane axes
```

```python
# --- the measurements: one family ---------------------------------------------------------------------------------------
scn = Scenario(
    trajectory=traj,
    stations=(MAD, CAN),
    sources=(
        Pass("mad_dd", observable="doppler+range", station="madrid", every_days=1.0, hours=4.0,
             latency=Latency(seconds=6 * 3600, mode="batch")),
        Pass("can_dd", observable="doppler+range", station="canberra", every_days=1.0, hours=4.0, offset_hours=12.0),
        Event("ddor",  observable="delta_dor", stations=("madrid", "canberra"), first_day=2.0, every_days=3.0, sigma_s=5e-11),
    ),
    start="2030-01-01T00:00:00", duration_days=70.0,
)
```

`Pass(...)` and `Event(...)` replace `TrackingSettings`, `LinkSettings` and `EventSettings`. The observable decides the rest: a link between two
spacecraft is `Pass("isl", observable="range", between=("probe", "mothership"), ...)`. All sources have the same `latency=`.

```python
# --- results: named objects ---------------------------------------------------------------------------------------------
ev = scn.evolution(grid_hours=12)
ev.t_days, ev.position_sigma_km, ev.velocity_sigma_kms        # arrays with the unit in the name
ev.rtn_km                                                      # (n, 3) per-axis position sigma
ev.passes                                                      # the pass windows, named: ev.passes["mad_dd"][3] is the 4th Madrid pass
ev.plot()                                                      # solid in passes, lighter solid between, sampled at every pass start and end

bp = scn.bplane(at_day=np.arange(40, 71))                      # knowledge of (B.T, B.R, T_p) vs time
bp.sigma_bt_km, bp.sigma_br_km, bp.sigma_tp_s, bp.covariance   # covariance has .labels == ("B.T", "B.R", "T_p")
bp.plot()

amp = scn.amplification()                                      # the error growth across arc "venus"
chk = scn.linearity_check(n=2000, at_day=60.0)                 # Monte Carlo against the linear covariance
```

```python
# --- the studies --------------------------------------------------------------------------------------------------------
lat = scn.delay_sweep(delays_hours=[0, 6, 24, 72])            # one result, labelled axes
lat.position_sigma_km                                         # (4,)
lat.covariance                                                # (4, 6, 6), lat.labels the state names
lat.plot()

lost = scn.drop("mad_dd", 3, 4, 5)                             # pass numbers of a source, by the source's name
worse = scn.degrade("can_dd", factor=3.0)
ev_lost = lost.evolution(grid_hours=12)
ev_lost.plot(against=ev)                                       # overlay, same style rules

rank = scn.rank_passes(at_day=70.0)                            # marginal value of every pass, autodiff w.r.t. a mask
rank.table()                                                   # (source, number, value) sorted; rank.best(5)
plan = scn.greedy(budget=10, at_day=70.0)                      # chosen passes in order, with the knowledge after each
mc = scn.monte_carlo(n=1000, drop_probability=0.1, at_day=70.0, key=0)
grad = scn.gradient(of="position_sigma_km", at_day=70.0, wrt=("noise:can_dd", "sigma:ddor"))
opt = scn.optimise(free=("mad_dd.every_days", "ddor.every_days"), objective="bplane_sigma_km", at_day=60.0)
```

## 2. The five things that change for the reader

1. **One place says what flies.** `Trajectory` is the only description of the motion; `dynamics="kepler"`/`"proximity"`, `FlybySettings`,
   `SpacecraftSettings.manoeuvres` and `.accel_noise` and the `bodies=` idea disappear. A cruise is one arc; the asteroid campaign is
   seven arcs and six impulses; a flyby is three arcs and two patches.
2. **Everything has a name.** Arcs, impulses, patches, sources and stations. Pass numbers belong to a source: `("mad_dd", 3)`. Errors
   list the valid names.
3. **Sources are one family.** The observable chooses the model; latency and arrival are one object.
4. **Results carry their axes.** No bare `(4, 6, 6)`: every result has labelled fields, the unit is in the name, and `.plot()` follows the
   project's plot rules (the knowledge-evolution rule is the default for every evolution plot).
5. **Studies are methods of the scenario.** The `core.information` functions stay as the layer underneath for those who need arrays.

## 3. Map to what the core has today

| New | Core (exists) | Work |
|---|---|---|
| `Trajectory`, `Arc`, `Kepler`, `Planetocentric`, `Impulse`, `Patch` | `core.trajectory.Chain`, `Kepler`, `Planetocentric`, `Chain.bounds` | rename and validate; give every element a name; expose `.arcs`, `__repr__` |
| `Trajectory.flyby(...)` | `compile._flyby`, `flyby.design` | return the chain instead of a hidden compile step |
| `Arc(noise=AccelNoise)` | acceleration-noise block in `core.sources`/`compile` | attach to an arc instead of a body |
| `Pass`, `Event`, `Latency` | `core.sources` (one arrival rule for passes and events) | merge the three settings classes; observable table |
| `scn.evolution()`, `.bplane()` … | `scenario.evolution`, `core.bplane`, `core.analysis` | result dataclasses over the existing arrays |
| `scn.drop`, `.degrade` | `Scenario.drop_passes`, `.degrade` | take names |
| no `geometry_scenario` | the hook rewrites the scenario for proximity and flyby geometry | passes are built from the trajectory's own state, so the rewrite goes |

## 4. Migration and checks

- The golden record is the gate: every case in `tests/golden` is re-expressed in the new constructors and must reproduce the same numbers at the
  same tolerances. That makes the port mechanical and checkable.
- The old classes stay for one release as thin constructors that build the new objects and warn once; the notebooks and `docs/` move first.
- The settings reference (`tools/gen_settings_reference.py`) is generated from the new classes, so its check keeps the docs honest.
- `gogo.fast` stays as the oracle; it consumes a scenario by lowering the new one to its old form (a test helper, not public).

## 5. Open points for you

1. **Epoch form.** `day=` (days after the start, as today) or absolute `at="2030-03-01"` as well? The draft uses days; absolute epochs could
   be allowed on both.
2. **Where the prior lives.** On the trajectory (draft) or on the first arc's state. A formation or two-spacecraft case needs one prior per body.
3. **Several spacecraft.** A `Scenario` takes `trajectories={"probe": traj, "mothership": traj2}` (named), with sources referring to them by name.
4. **Naming of studies.** `rank_passes`, `greedy` and `monte_carlo` keep their present names; `optimise` becomes a method.
