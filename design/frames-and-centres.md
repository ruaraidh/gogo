# Frames and centres in gogo

Status: proposal, 2026-11-28, for decision by the user. It replaces the "parameters stay ecliptic" arrangement of step G1b (`design/dbep-migration.md`) and
the separate "stage 2" for proximity.

## The problem

DBE-P states are ICRF only, and decision 3 of the migration plan keeps it so. Step G1b moved heliocentric models to ICRF and left everything else
where it was: the parameters of those models stay in ecliptic axes and the chain rotates them, results are rotated back for reporting, and proximity is still
ecliptic. The result is that the core knows about two sets of axes. Today the ecliptic and its obliquity appear in seven core modules:

| Where | What it does with the ecliptic |
|---|---|
| `core/compile.py` | `model_axes` ('icrf' or 'ecliptic'), `icrf_from_ecliptic`, `reported_rotation`, `_chain_axes`, the manoeuvre-frame rotations, the ecliptic epoch state of a flyby, `Planetocentric.axes` |
| `core/trajectory.py` | `Chain.axes` (rotates the epoch state), `Planetocentric.axes` (rotates the planet's ecliptic orbit) |
| `core/evolution.py` | rotates covariances and states back to ecliptic for reporting |
| `core/nominal.py` | `_to_ecl` and two obliquity rotations |
| `core/geometry.py` | `axes='icrf'|'ecliptic'`, `_from_ecliptic` for the Earth and the flyby planet |
| `core/bplane.py` | `_to_ecliptic` for reported B-plane vectors, and the pole taken from `seg.axes` |
| `core/dynamics.py` | the Earth and planet models return ecliptic states (Standish elements are ecliptic), plus `ecliptic_from_equatorial` |

Outside the core, `backends/analytic.py` rotates the planet model inside `GogoEphemeris`, `proximity.py` is ecliptic throughout, and `flyby.py` and
`metrics.py` compute in ecliptic.

Each of these rotations is right and is tested, but together they mean a new feature has to ask "which axes am I in?" in every module. That question is what makes the code feel messy.

## Decision (proposed)

**One computing frame, two boundaries.**

1. **Inside `gogo/core` everything is ICRF**, for every family, including proximity. The core has no `axes` fields, no obliquity and no
   word "ecliptic". gogo's `equatorial` axes are taken as ICRF, as before (the frame bias, about 0.1 µrad, is below every other approximation).
2. **Input boundary: one conversion, when the scenario is lowered.** `gogo/frames.py` converts everything the user gives, once:
   - initial states (`cartesian`, `kepler`, `keprad`, any origin and axes);
   - priors (a covariance is rotated, `R P Rᵀ`; an element prior is mapped to Cartesian and then rotated);
   - impulse axes;
   - the small body's state.

   After this, the core receives ICRF numbers only.
3. **Output boundary: one conversion, when results are reported.** A result is reported in the axes the user gave the trajectory in (the first arc's
   `axes`), so existing studies and golden numbers read the same as before. A result method may also take `axes=` to ask for other axes. The rotation is one function in
   `gogo/frames.py`, called from `gogo/results.py`, and nowhere else.
4. **The ecliptic as data, not as a frame.** gogo's planet and Earth models are given as ecliptic elements, which is a fact about the data.
   Each model is wrapped once to return ICRF states, so `GogoEphemeris` and the geometry use the same function and nothing else rotates it.
5. **Definitions that use the ecliptic stay as definitions.** The B-plane's T axis is defined with the ecliptic north pole: in ICRF that pole is a
   constant vector, and the B-plane code takes the vector rather than a frame. Kepler elements reported in ecliptic axes are computed from a state rotated
   at the output boundary.
6. **Centres.** One requested centre per trajectory (the Sun for heliocentric and flyby studies, the Earth for Earth orbiters, the small body
   for proximity once it runs on didi). A change of central body is an arc boundary, which gogo's chain already has (DBE-P 0.8, section 8.2
   rule 10). The back-end of that arc is built for the common centre (`chain_backend` already does this for the flyby arc through
   `dbep.Converted`), so the core never translates a state and never sees which body a back-end integrates about. gogo needs no new
   machinery for this. didi's `arc_backends` is the same idea for didi's arcs and stays an optional helper.

## What changes

- **Core:** delete `model_axes`, `icrf_from_ecliptic`, `reported_rotation`, `_chain_axes`, `Chain.axes`, `Planetocentric.axes`, the `axes`
  argument of the geometry, the ecliptic branches of `nominal.py`, `evolution.py` and `bplane.py`, and the manoeuvre-frame rotation pair, which
  becomes one rotation done at the input boundary.
- **`gogo/frames.py`:** gains `to_model(...)` (states, covariances, element priors, impulse axes) and `to_reported(...)` (states,
  covariances, B-plane vectors).
- **`gogo/core/dynamics.py`:** the Earth and planet models return ICRF states. Their ecliptic elements stay as they are.
- **Proximity:** its force (point-mass gravity of the body, SRP along the Sun line, the body on a Kepler orbit) does not depend on the axes, so the
  legacy proximity path moves to ICRF by converting its inputs at the boundary. No separate "stage 2" is needed. G2 later replaces the path with didi in the
  same frame.
- **Angle observables** were already right ascension and declination after G1b. The knowledge is unchanged.

The golden numbers should not move. Every rotation added at one boundary is removed somewhere in the core, and the outputs are reported in the same axes
as before. Parity is to rounding (the existing family tolerances). A golden case that moves points to a bug, not to a re-recording.

## Alternatives considered

- **Keep things as they are and do stage 2.** This moves proximity, but the core keeps the "which axes" question in every module. Rejected:
  this arrangement is the source of the mess.
- **Ecliptic J2000 as a second DBE-P axes value** (`Converted` rotates by the fixed obliquity, as it translates centres). The back-ends would
  stop rotating and gogo could stay ecliptic inside. Rejected: it spreads the second frame into the protocol and into didi, and every
  external tool (DE440, SPICE, didi) is ICRF anyway. It would also undo G1b.
- **Report in ICRF.** This is simpler still, but every heliocentric study and golden number would change its axes. Rejected for now. With rule 3 it is
  only a matter of changing the default.

## A question for you: the obliquity setting

`Scenario(earth=EarthSettings(obliquity_deg=...))` lets a user change the obliquity. With the rules above, "ecliptic" would then be a
user-defined frame, applied at both boundaries and to the planet data, while every external tool uses the fixed J2000 value. I propose fixing it at the J2000 mean
obliquity (23.4392911°) and refusing any other value with an error that says why. The alternative is to keep it as an input-and-output
setting only, never in the core.

## Order of work and acceptance

One gogo PR, in this order, with the golden tests run after each:

1. `frames.to_model` and `frames.to_reported`, with tests: round trips, covariance rotation, and element priors against a finite-difference Jacobian.
2. Heliocentric Kepler and flyby on the boundaries. Delete `Chain.axes`, `reported_rotation` and the ecliptic branches they need.
3. Proximity on the boundaries. Delete `model_axes` and the `axes` argument of the geometry.
4. The planet and Earth models return ICRF, and the B-plane takes the pole vector.

*Done when:*
- `grep -ri ecliptic gogo/core` finds only comments that point to `frames.py`;
- every golden case passes at its existing tolerance;
- `tests/test_dbep_consumer.py` and `tests/test_backends.py` pass;
- `docs/guide/frames.md` describes the two boundaries;
- the warm run time is no worse than today's.
