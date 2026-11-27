

## Explicit chains (phase 8b-2)

The interface writes a chain out: `Arc(Kepler(central="sun"))`, `Patch`, `Arc(Planetocentric(planet=...))`, `Patch`, and so on, with impulses inside any arc.
The lowering gives the legacy settings a `chain`, a hashable `core.compile.Patches` (patch epochs, planets, direction); `compile._bodies` calls it and builds the
same `Chain` the designed flyby builds (`_flyby`): the epoch state, the impulses of the manoeuvres and random accelerations, items sorted by epoch (entry patch,
impulse, exit patch on a tie), `bounds` and `segments`. The planet orbits come from `flyby.planet_orbit(scn, planet, lam0)`. An entry patch is checked to be
hyperbolic, with the numbers in the message. The geometry takes its planet from the first `Planetocentric` segment, and the B-plane (`core/bplane.py`,
`_encounter`) from the conic at the entry of the first encounter. The nominal schedule needs nothing new: it reads the same chain (8b-1). The previous engine refuses a chain.
The defining test is the one of phase 5, now for chains the design cannot make: the sensitivities equal an independent DOP853 integration, for impulses and random
accelerations before, inside and after a hyperbola and for a sequence of two planets (`tests/test_core_chain.py`).
