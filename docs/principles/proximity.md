# Proximity operations around a small body

A spacecraft orbiting an asteroid: the body is on a heliocentric Kepler orbit that is not well known, its GM is uncertain,
the spacecraft feels the body's gravity and solar radiation pressure whose scale is uncertain too. This is built on the
[cached arcs from a numerical back-end](numeric.md) (didi) and on the multi-body machinery.

## Model

Two bodies in the engine, state $[x_{sc}, x_{ast}]$ heliocentric ecliptic (12), the bodies are named `"spacecraft"` and `"asteroid"`.

$$x_{ast}(t)=\text{Kepler}(x_{ast,0}, t),\qquad x_{sc}(t)=x_{ast}(t)+x_{rel}(t)$$

$$\ddot r_{rel}= -\,GM\,\frac{r}{|r|^3} \;+\; C_r\,\frac{A}{m}\,P_{1\,\mathrm{AU}}\Big(\frac{1\,\mathrm{AU}}{d}\Big)^2\hat u_{\odot\to sc}$$

The relative arc is integrated once (RK8, sensitivities to its epoch state, GM and Cr, quintic Hermite) and cached; the
body arc is the closed-form Kepler propagation with autodiff STM. $d$ and $\hat u$ come from the nominal body orbit plus
the relative position. Parameters:

$$p=[x_{rel,0}\ (6),\ GM,\ C_r,\ x_{ast,0}\ (6),\ \text{shared-bias slots}]$$

| Measurement | Sees | Setup |
|---|---|---|
| Earth range / Doppler (of the spacecraft) | body state + relative state | `Pass(station=...)` as usual |
| Lidar range | relative state only | `Pass(between=("probe", "asteroid"), observable="range", range_sigma_km=...)` |
| Optical angles to the body centre | relative state only | `Pass(between=("probe", "asteroid"), observable="angle", angle_sigma_rad=...)` |
| Range rate | relative state only | `Pass(between=("probe", "asteroid"), observable="range_rate", rate_sigma_kms=...)` |

The onboard data separate the two states that ground tracking only sees as a sum. Everything else is unchanged: relative
knowledge (`scn.covariance(at, body="probe", relative_to="asteroid")`, the cross-covariance counts), correlations, dropout analysis, shared biases.

## Settings

```python
from dataclasses import replace
from gogo import proximity as X
from gogo import Scenario, Trajectory, Arc, Proximity, SmallBody, Srp, Prior, Pass
from gogo.settings import AU
from gogo.units import days, hours, seconds

asteroid = SmallBody(name="asteroid", kepler=(1.1 * AU, 0.2, 5.0, 60.0, 100.0, 210.0), axes="ecliptic",   # or cartesian / keprad
                     prior_sigma=(100.0, 1e-5), gm_km3s2=5e-9, gm_rel_sigma=0.5)                           # or prior_elements_sigma / prior_covariance
orbit = Proximity(kepler=X.terminator_elements(asteroid, a_km=1.5), origin="asteroid", axes="ecliptic", small_body=asteroid,
                  srp=Srp(cr=1.0, cr_sigma=0.2, area_to_mass_m2kg=0.005))
scn = Scenario(trajectories={"probe": Trajectory(Arc("orbit", orbit), prior=Prior(position_km=0.05, velocity_kms=1e-6))}, stations=..., 
               sources=(Pass(name="lidar", observable="range+angle", between=("probe", "asteroid"), length=hours(6), every=days(1),
                             range_sigma_km=1e-4, angle_sigma_rad=1e-4, sample=seconds(60)), ...),
               start="2030-01-01T00:00:00", duration=days(30))
```

The spacecraft state is relative to the body (`origin` = the name of the small body, axes parallel to the ecliptic or equatorial frame);
elements use the nominal GM. Both states accept Cartesian, Kepler or radius forms, and a diagonal, element-sigma or full-covariance prior
(the same forms as for any spacecraft; element and covariance priors in ecliptic axes). A sigma of 0 for GM or Cr holds it. `terminator_elements` puts the orbit normal along the Sun
direction: the radiation pressure then acts across the plane and does not pump the eccentricity (in a plane containing the
Sun direction a 1.5 km orbit is lost within weeks at this area-to-mass ratio). Several spacecraft can share the body: each is on its own cached arc relative to it
(its own state, `Srp` and manoeuvres), GM and the body's heliocentric state are shared, and each has its own Cr (registry `dynamics` = GM, then
the Cr of every spacecraft in order). The spacecraft do not attract each other or the body. Data between them are links (`Pass(between=(a, b))`).

## Acceptance (tests/test_proximity.py)

* The relative state and its sensitivities (epoch state, GM, Cr) agree with an independent adaptive DOP853 integration of
  the same equations, with the body's own heliocentric motion integrated alongside (state 1e-9 km after 11 d,
  sensitivities to 1e-5, finite-difference limited).
* Heliocentric state = Kepler body + relative state; the Jacobian has the expected structure (the body state moves both
  bodies, the body does not depend on the relative arc).
* SRP magnitude, direction (away from the Sun) and linearity in Cr; the terminator orbit normal points to the Sun.
* The onboard links reduce the relative knowledge and the GM and Cr uncertainty; holding GM and Cr removes them; all prior forms agree.

## Sequences of arcs and manoeuvres (flyby sequences)

`Impulse`s between the arcs of the trajectory (the Sun-frame designs give `axes="ecliptic"`) are accepted: the relative arc is then a **sequence of arcs** from didi
(impulses as its `dv` control), the execution error of every manoeuvre (isotropic `sigma_kms` per axis plus `sigma_gain` along the burn) is three estimated parameters, and the
parameter vector becomes

$$
p = [\ x_{rel,0}\ (6),\ GM,\ C_r,\ \Delta v_1\dots\Delta v_M\ (3M),\ x_{ast,0}\ (6),\ \text{shared biases}\ ].
$$

The manoeuvre times must be multiples of the integration step (the model finds a step that divides every arc; `Proximity(step=...)` fixes it; a design supplies it). Pass windows follow the trajectory
without manoeuvres, so a ground pass should not contain one (the Doppler would have a jump inside the pass): check the schedule, as the example does.
`parameter_knowledge` returns the body block at the shifted position.

**Designing the sequence.** `proximity.design_sequence(small_body, spacecraft, waypoints, durations_days)` chains arcs through relative waypoints under the full force model: the velocity at the
start and the manoeuvre at every waypoint are found by Newton's method on the position conditions, with the exact Jacobian from the sensitivities of the cache, a continuation in GM
(0 to 1 times the nominal value) and backtracking, because a slow arc is strongly bent by the body (at 4e-9 km$^3$/s$^2$ and a few cm/s the deflection at a 2 km flyby is of the order of a radian).
The Apophis example writes its rectangle out explicitly as waypoints (corners in the plane normal to the Sun line, sides then diagonals) and passes them to `arc_sequence`. `design.elements(asteroid, srp, error_kms=..., gain_error=...)` turns the design into the arcs and the `Impulse`s (axes `ecliptic`, those of the design) of a trajectory: `Trajectory(*design.elements(...), prior=...)`. The design is nominal (GM, Cr at their nominal values); the knowledge is linear around it.
Example: [Apophis flyby sequence](../examples/apophis_flyby_demo.md); with a second spacecraft, a cubesat in a terminator orbit: [Apophis with a cubesat](../examples/apophis_cubesat_demo.md).

## Not modelled (first version)

The solar tide on the relative motion (Sun as third body), irregular gravity, spin and orientation, landmarks, random accelerations
in the same scenario, light time. The Sun direction of the SRP follows the nominal body orbit. The
parameter vector keeps the structure needed to add orientation and spin later.
