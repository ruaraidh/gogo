# Flybys (patched conic)

A flyby is a gravity assist of a planet (Venus, Mars or the Earth) by a heliocentric spacecraft. gogo models it as a
**patched conic with fixed patch epochs** and reports the knowledge of the spacecraft state and of the **B-plane**
through the encounter, the amplification of an error by the flyby, and a **linearity check** that says when the linear
covariance can not be trusted.

## Describing a flyby: `Flyby`

```python
from gogo import Scenario, Trajectory, Flyby, Impulse, Prior
from gogo.units import days

probe = Trajectory(Flyby(planet="venus", encounter=days(60), v_inf_kms=5.0, approach_az_deg=0.0, approach_el_deg=0.0, b_t_km=15000.0, b_r_km=0.0),
                   prior=Prior(position_km=1e3, velocity_kms=1e-3))
scn = Scenario(trajectories={"probe": probe}, stations=..., sources=..., start="2030-01-01T00:00:00", duration=days(70))
```

| Field | Meaning |
|---|---|
| `planet` | `"venus"`, `"mars"` or `"earth"` (`gogo.settings.PLANETS`: J2000 elements, gravitational parameter, radius, sphere of influence) |
| `encounter` | time of the periapsis (a duration after the start, or an epoch) |
| `v_inf_kms` | incoming hyperbolic excess speed |
| `approach_az_deg`, `approach_el_deg` | direction of the incoming excess velocity, measured from the heliocentric velocity of the planet: azimuth in the planet's orbit plane towards its outward radial direction (0: along its motion, 180: against it), elevation out of the plane |
| `b_t_km`, `b_r_km` | aim point in the B-plane |
| `patch_radius_km` | distance from the planet at which the planetocentric arc starts and ends (default: its sphere of influence) |
| `lam0_deg` | mean longitude of the planet at the start (default: from the date; the Earth is the Earth of the scenario) |

**The nominal trajectory is designed, not given.** The incoming excess velocity and the B-plane aim define the planetocentric
hyperbola; the two patch epochs are where it reaches `patch_radius_km`; the heliocentric state at the epoch (the estimated
state) follows by backward propagation. The trajectory therefore has no state of its own.
The mission is generic: the epoch and the Earth's longitude are arbitrary, choose `Earth(lam0_deg=...)` if you want the
Earth where the spacecraft is.

`scn.describe()` prints the design (heliocentric state at the epoch, patch epochs, periapsis radius, eccentricity, turn
angle, asymptote and the B-plane axes). A design that would start the planetocentric arc before
the epoch is rejected.

!!! warning "Choose the approach direction so that the heliocentric orbit is bound"
    Arriving at Mars along its motion at 5 km/s gives a hyperbolic heliocentric orbit. From Earth, a spacecraft arrives at Venus
    faster than Venus (azimuth 0°) and at Mars slower than Mars (azimuth 180°). Check `FlybyDesign.p0`.

## The model

| Interval | Motion |
|---|---|
| epoch to `t_in` | heliocentric two-body arc (universal variables) |
| `t_in` to `t_out` | planetocentric two-body hyperbola; the planet is on its own Kepler orbit |
| after `t_out` | heliocentric two-body arc |

The state is continuous at the patches (a translation by the planet's state), so the state transition matrix is the chain of the
three two-body matrices; the engine differentiates the composed map by forward-mode autodiff. The estimated parameters are still the
heliocentric state at the epoch (6 per spacecraft), and everything else (passes, events, dropout and gradient tools, optimiser) works as before.

Hyperbolic arcs use a starting value for the Newton iteration from the hyperbolic Kepler equation (`kepler_propagate(...,
hyperbolic=True)`); they converge in a few iterations over arcs of days. Independent check: DOP853 integration of the same patched
model, `reference.FlybyModel`.

## B-plane knowledge

The B-plane is perpendicular to the incoming asymptote **S**, through the planet's centre; **T = S × k / |S × k|** (k: ecliptic north),
**R = S × T**. The B-vector's coordinates `(B·T, B·R)` fix the periapsis radius, the orientation of the hyperbola and so the turn; the
time of periapsis passage `T_p` is the linearised time of flight.

| Function (`gogo.flyby`) | Returns |
|---|---|
| `bplane(x, mu, t)` | `(B·T, B·R, T_p)` of a planetocentric state; differentiable |
| `bplane_knowledge(scn, t)` | `BPlaneKnowledge`: the 3×3 covariance of `(B·T, B·R, T_p)` given the data up to `t` |
| `bplane_evolution(scn, t_grid=None, grid_hours=6)` | the same on a grid (default: every 6 h, the edges of the passes and the events) |
| `BPlaneKnowledge.sigma_bt`, `.sigma_br`, `.sigma_b`, `.sigma_tof`, `.ellipse(i)` | 1σ values, the RSS `σ_B` and the error ellipse |
| `BPlaneKnowledge.as_evolution(scn, "b")` | an `Evolution` to plot with `viz.plot_evolution` (the usual conventions) |
| `viz.plot_bplane(ax, design, ellipses)` | the planet's impact cross-section, the aim point and ellipses |

The covariance is `J P_q Jᵀ`, with `J` the Jacobian of the map *parameters → heliocentric arc → patch → hyperbola elements → B-plane*. The B-plane
knowledge at an epoch inside or after the encounter is the retrodiction of where the encounter was.

## Amplification

`flyby.amplification(scn)` returns the 6×6 state transition matrix across the planetocentric arc (from `t_in` to `t_out`), the spectral norm
of its position block (the **position gain**), its velocity block, the position-from-velocity coupling, and its singular values. The
matrix is symplectic: its determinant is 1.

## Linearity check

A linear covariance is only right if the map is nearly linear over the size of the uncertainty. `flyby.linearity_check(scn, t, output="bplane" | "state", ...)`
draws samples from the parameter covariance at epoch `t`, maps each through the full non-linear propagation (to the B-plane, or to the state at `t_after`)
and compares with the linear prediction. It returns the linear and Monte Carlo sigmas, the mean shift, the **nonlinearity index** (rms of the difference over the rms of the
linear deviation: 0 means linear) and the **impact fraction** (samples whose periapsis radius is below the planet's radius). `linear` is true when the index is below `tol` (default 0.1) and `ok`
when in addition nothing hits the planet. The map to the B-plane is nearly linear even for large uncertainties; the map to the **state after the flyby**
is not: the index is large while the knowledge is still poor, and the tool then says that the linear covariance of the post-flyby state is unreliable.
A close aim with a large B-plane uncertainty is flagged by the impact fraction.

## Optical navigation: `target_angles`

Observable 7, **`target_angles`**: the direction from the spacecraft to the flyby planet in the model (ecliptic) frame,
(longitude·cos(latitude), latitude) in radians, two components per image, an onboard measurement of the planet whose ephemeris is known.
Use it as an event without stations:

```python
images = Event(name="images", observable="target_angles", stations=(), times=tuple(days(d) for d in range(52, 59)), sigma=1e-5)
scn = replace(scn, sources=(*scn.sources, images))
```

The sigma is per component and should include pointing and image-processing errors (these are not modelled separately). The reference solver has
analytic partials for it. Needs a flyby scenario.

## Limits

- One spacecraft; no manoeuvres or random accelerations in a flyby scenario (they raise an error); no `bodies`.
- The Sun's pull inside the planet's sphere of influence and the planet's pull outside are ignored (the patched-conic assumption).
  The planet is a point mass on a Kepler orbit (no oblateness, atmosphere or moons).
- The RTN axes of the heliocentric knowledge are Sun-centred, also inside the planet's sphere of influence; use the B-plane there.
- `target_angles` has no camera pointing or bias model; the schedule of pass windows follows the nominal trajectory.
- The B-plane covariance is evaluated by linearisation: look at the linearity check.

Example: [A planetary flyby](../examples/flyby_demo.md).
