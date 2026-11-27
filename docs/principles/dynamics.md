# Dynamics and sensitivities

The sensitivity $g(t) = \partial h / \partial q$ of an observable to the parameters is the product

$$
g(t) \;=\; \frac{\partial h}{\partial x}\Big|_{x(t)}\; \Phi(t)\; S ,
$$

where $h$ is the observable as a function of the spacecraft state $x$ (and the station), $\Phi$ the state
transition matrix from the epoch, $S$ the prior square root. gogo computes $\partial h/\partial x$ and $\Phi$
by **forward-mode automatic differentiation** (`jax.jacfwd`) of closed-form code: there is no numerical integration
and no table of $\Phi$. That is the heart of the speed and of the differentiability. The reference solver
(`gogo.reference`) instead integrates the variational equations with DOP853 at rtol 1e-13, independently, as a
check.

## Dynamics models

| Motion of the arc | State frame | Motion | Earth |
|---|---|---|---|
| `Cruise` | inertial, equatorial | constant velocity | fixed at the origin, rotating stations |
| `Kepler(central="sun")` | heliocentric ecliptic arc | two-body about the Sun, universal variables | on its own Kepler orbit (`Earth`), obliquity |
| `Kepler(central="earth")` | geocentric equatorial | two-body about the Earth (`MU_EARTH`) | at the origin, rotating stations |
| `Kepler(central="earth", j2=True)` | geocentric equatorial | two-body plus the secular drift of the Earth's J2 | as `geo` |
| `Flyby` (or `Patch`es) | heliocentric ecliptic | heliocentric arc, planetocentric hyperbola between two fixed patch epochs, heliocentric arc | as `kepler`; the flyby planet on its own Kepler orbit |

The frame column is the frame of the parameters and of the results. Inside the engine, heliocentric and flyby arcs are integrated in ICRF axes
(gogo's J2000 mean equator): the chain rotates the epoch state and the manoeuvres from ecliptic axes once, and results are rotated back. Every arc
reaches the engine as a DBE-P back-end (`gogo/backends/`), and a planetocentric arc is requested heliocentric through `dbep.Converted`
([design/dbep-migration.md](https://github.com/ruaraidh/gogo/blob/main/design/dbep-migration.md), step G1b). Proximity scenarios stay in
heliocentric ecliptic axes for now.

**Universal-variable Kepler propagation.** The Kepler arc uses universal variables with Stumpff functions and a
**fixed number of Newton iterations** (8 up to 20 days of arc, more for longer; 16/24/32 for `geo` arcs up to
3/8/longer days since a multi-revolution arc needs more). A static iteration count keeps the function a pure array
program that can be differentiated without a custom rule: the STM matches the variational one to 1e-9.
Hyperbolic arcs (flybys) use the same code with a starting value from the hyperbolic Kepler equation and the exact Newton derivative $dF/d\chi = r$; see [Flybys](../guide/flybys.md).

**Secular J2 (Earth orbiter, `Kepler(j2=True)`).** The first-order secular theory of the Earth's oblateness: the
semi-major axis, eccentricity and inclination stay constant, and with $p = a(1-e^2)$, $\eta=\sqrt{1-e^2}$, $k = J_2 (R/p)^2$

$$
\dot\Omega = -\tfrac32\, n k \cos i,\qquad
\dot\omega = \tfrac34\, n k\,(5\cos^2 i-1),\qquad
\dot M = n\Big[1+\tfrac34 k\,\eta\,(3\cos^2 i-1)\Big].
$$

It is written as **rotations of a Kepler orbit**, not through the elements: the Kepler solution is evaluated at the time
$t\,\dot M/n$, then the position and the velocity are rotated about the orbit normal by $\dot\omega t$ and about the pole
(z) by $\dot\Omega t$. The map is exactly the element form, but it has no singularity at $e=0$ or $i=0$
(GEO-like orbits), costs a few more operations than the Kepler propagation, and its autodiff gives the
state transition matrix **including the dependence of the drift rates on $a, e, i$**, which is what makes J2 matter for
the knowledge (an error in $a$ turns into a growing error of the node and perigee). The epoch state is the state of this
model ($\Phi(0)=I$).

Limits, measured against the full J2 acceleration integrated with DOP853 (`GeoModel(j2_mode="full")`, 14 to 60 days,
tracking as in the [Earth orbiter](../examples/earth_orbiter_demo.md) example):

| Orbit | knowledge, secular J2 / full J2 | knowledge, two-body / full J2 |
|---|---|---|
| 6 x 17 Earth radii, i = 15° | 0.999 to 1.001 (within 1 % up to 60 days) | within 1 % |
| 6.6 x 6.7 (GEO-like), i = 5° | 1.000 (within 0.1 % up to 60 days) | 0.86 to 1.09 (up to 14 %) |
| 4 x 4.2 (MEO), i = 55° | within 2 % | within 2.5 % |
| LEO (1.12 x 1.13), i = 51.6° | 10 % to 2 times, not usable | similar |

So J2 changes the **formal knowledge** little for high orbits and over two weeks, and the secular model is enough where it does.
It is not a LEO model: the short-period terms, which are the same order as J2 itself, are missing. The **nominal
trajectory** of the model is the mean-element one: started from an osculating state it differs from the full J2 path
by hundreds of km after two weeks on the 6 x 17 orbit (the position is not the point of a covariance analysis, but do not
compare it with an ephemeris). `Kepler(j2=True)` applies to all bodies of the scenario.

**Line of sight.** The line-of-sight direction is the Earth–spacecraft direction *at the evaluation epoch*, so the
spacecraft motion does not leak plane-of-sky error into the line of sight (cruise LOS at day 14: ~0.2 km
with the epoch direction, ~1e-4 km with the current one). "Plane of sky" is the plane orthogonal to this
direction, "sky" error is the quadrature sum of the two perpendicular components.

**Manoeuvres.** An estimated manoeuvre restarts the arc with a velocity change $\Delta v$ as extra parameter
(see [Phase 5](../guide/phase5.md)). Only the arc containing $t$ is propagated (gathered, not all arcs).

**Flyby.** A patched conic: the heliocentric arc up to a fixed epoch $t_\text{in}$, a planetocentric hyperbola to $t_\text{out}$, the heliocentric arc again. The state is continuous (a translation by the planet's state), so $\Phi$ is the chain of the three two-body matrices, obtained by differentiating the composed map.

**Several bodies.** $N$ bodies are $N$ independent arcs coupled only through the measurements (inter-body links)
and the prior: the state vector is $6N$ and the information is $6N\times 6N$.

## Observables

Observables are plugins evaluated by `h(link, x)`; the engine builds a `lax.switch` over the registry,
takes `jacfwd(h)` and chains it with $\Phi$. Nothing else knows about specific observables. See
[Observables and events](../guide/observables.md).

!!! info "What is not modelled"
    No light-time iteration (the measurement is of the state at the epoch), no occultation of inter-body links, no
    perturbing forces on the Earth orbiter except the secular J2 (no short-period J2, Moon, Sun, SRP, drag), a spherical rotating Earth with the pole
    along z. Link windows and pass windows are specified by the user or by the visibility model. A full-fidelity
    trajectory (e.g. an OEM) is not yet an input; the discussion of how it could be used is in
    [Limits and roadmap](../limits.md).
