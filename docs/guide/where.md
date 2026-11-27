# Where things live

"Why is this there?" A setting sits with the thing it describes.

| It describes | Lives in | Examples |
|---|---|---|
| the whole study | [`Scenario`](interface-reference.md) | `start`, `duration` or `end`, `earth`, and the collections below |
| one spacecraft | `Trajectory` (one per name in `trajectories`) | arcs, the state, `prior`, **`Impulse`s**, **`noise`** |
| a manoeuvre or a random acceleration | `Impulse` between arcs, `AccelNoise` in `noise=` of the trajectory | `dv_kms`, `axes`, `error_kms`, `sigma_kms2` |
| a ground station | `Station` | `name`, latitude, longitude |
| passes from a station, windows between bodies | `Pass` | `station` or `between`, `body`, schedule, noise, biases, `latency` |
| discrete measurements | `Event` | `stations`, times, `sigma` |
| the Earth | `Earth` | orbit and obliquity |
| a flyby / a small body | `Flyby`, `SmallBody`, `Srp` | encounter geometry; body state, GM; Cr |

**Why are manoeuvres and random accelerations in the trajectory?** They are things *the body* does or suffers; a scenario with two
bodies has separate ones for each, and a trajectory that is copied takes its impulses with it. An impulse sits between the two arcs it separates, in time order,
so the order of the elements is the order of events.

**Why names?** Passes, links and events say *which* station and *which* body, and the studies say *which* source. Names read like what they mean, survive adding a station
in the middle of a list, and a mistake produces an error that lists the valid names. `scn.stations`, `scn.trajectories` and `scn.sources` give the lists.

**Derived, read-only views.** `scn.lowered()` is the scenario as the `gogo.settings` tables the engine reads (they are an implementation detail now; see the [migration notes](migration.md)).
