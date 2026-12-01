# Architecture and code map

This page is for someone who has to **review or maintain** gogo and wants to understand it before reading the code. It says what
the package computes, what each module is for, how a call flows from a `Scenario` to a number, which algorithms are used (with the
equations and references), and where each one lives. The companion page [Worked example: one pass](walkthrough.md) traces a
single tracking pass through the same code with real numbers.

!!! note "About the code links"
    Links point to the GitLab repository, branch `main`, with a line range for the definition (for example `#L347-362`).
    Line numbers move when code moves: `tools/check_doc_links.py` verifies that every link on this page and on the walkthrough still
    starts at a definition of the named symbol, and prints the new location when it does not. The symbol name is the stable part.

---

## 1. What gogo computes

gogo computes the **formal covariance** of an orbit determination, that is the covariance a weighted least-squares fit *would*
return, without simulating or processing any measurement. For a linearised problem it depends only on **where** and **how well** the
spacecraft is observed, never on the measured values.

With parameters \(q\) normalised by their prior (so that the prior information is the identity), sensitivities
\(g(t)=\partial h/\partial q\) of every observable \(h\), and a *step-like information rate* \(w\) that says when and how well
the observations are made, the information after time \(T\) is

\[
\Lambda(T) \;=\; I \;+\; \sum_{\text{passes}} \int_{a_k}^{b_k} w_k f_k(t)\; g(t)^\top g(t)\,dt \;+\; \sum_{\text{events}} w_e\, g(t_e)^\top g(t_e),
\qquad P_q = \Lambda^{-1},
\]

and the knowledge of the spacecraft state at epoch \(t\) is \(P_x(t)=J(t)\,S\,P_q\,S^\top J(t)^\top\). The package computes this
quickly (milliseconds per scenario), accurately (the matrix has condition numbers up to \(10^{14}\)), and **differentiably**, so that
the sensitivity of the knowledge to pass start, end, weight, placement, accuracy and dropouts is one gradient away.
[Information form](principles/information.md) has the derivation, [Continuous models](principles/continuous.md) the reason a
pass is an integral and not a list of samples.

---

## 2. The package at a glance

There are two worlds. **Inside `gogo/core/`** everything is a pure JAX function of float64 arrays (jit-able, vmap-able,
differentiable). **Outside it** the code is ordinary numpy and Python: settings, scheduling, plotting, the slow reference solver.

| | Module | Role |
|---|---|---|
| **core** | [`gogo/core/information.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py) | The core. Pytrees `Model`, `PassTable`, `EventTable`, `Sources`; sensitivities by autodiff; per-pass information by quadrature with the bias eliminated; square-root information; knowledge at an epoch and over time; gradients. |
| | [`gogo/core/dynamics.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py) | Differentiable closed-form dynamics: universal-variable Kepler (elliptic and hyperbolic), secular J2, Earth and planet ephemerides, frame rotations. |
| | [`gogo/core/observables.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py) | The observable registry: `h(link, x)` plus its dimension. Range, Doppler, delta-DOR, angles, onboard target angles, inter-body range, rate and angles. |
| | [`gogo/core/analysis.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py) | What-if analysis on compressed passes: dropouts (exact enumeration and Monte Carlo), marginal values, greedy order, schedule gradients, noise scaling, window sweeps. |
| | [`gogo/proximity.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/proximity.py) | Proximity operations around a small body: `SmallBodySettings` and proximity spacecraft (`geometry_scenario`, `asteroid_view`), relative-motion force (gravity + SRP), the 12-state proximity model, GM and Cr knowledge, manoeuvre sequences and their design (`design_sequence`, `arc_sequence`; the `Design` result hands over `state` and `manoeuvres`). |
| | [`gogo/core/`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/__init__.py) | The core engine, the default since the redesign (`design/`): `params.py` (parameter registry), `trajectory.py` (segments, impulses, the chain and its sensitivity), `compile.py` (Scenario to model and sources; manoeuvres and accelerations as impulses; proximity operations and handover on cached numeric arcs), `geometry.py` (stations, Earth and flyby planet from the scenario's DBE-P environment, `backend.environment`), `observables.py`, `sources.py` (passes and events with the arrival rule), `information.py` (rows, QR, knowledge, evolution, delay sweep), `evolution.py` (`engine="core"`), `analysis.py` (dropouts, ranking, Monte Carlo, gradients, sweeps), `bplane.py` (flyby metrics on the chain: the flyby is a chain with patches, with impulses inside the hyperbola). See [The redesigned core](principles/core.md). |
| | `gogo/core/backend.py` | The core's side of DBE-P (migration step G1): the factory of back-ends (registered by `gogo/__init__.py`), `dbep.check` of each, and `arc_transition`, the state and transition matrix of an arc that `trajectory.py` composes. The core imports `dbep`, never `gogo.backends`. |
| | `gogo/backends/` | DBE-P back-ends that live in gogo (migration step G0, `design/dbep-migration.md`), and `didi_proximity.py`, the cache of proximity operations built from didi's `BodyAdapter` (step G2): `SegmentBackend` makes any analytic segment of `core/trajectory.py` a back-end (impulse, every Jacobian block, exact dense output), `environment.py` is the scenario environment (didi's DE440 and Earth rotation, step G3), which `dbep.Converted` and the core's geometry use, `analytic_backend` returns the one that honours a `StateRequest`. Used by the core through `core/backend.py` (step G1). |
| **outside** | [`gogo/spec.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/spec.py), [`gogo/units.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/units.py) | The interface (phase 8a): a scenario as trajectories (arcs, impulses, a designed flyby), stations and named sources, with durations that carry a unit. It is lowered to the settings below (`Scenario.lowered()`); `from_legacy` goes the other way. See [The interface](guide/interface.md). |
| **outside** | [`gogo/settings.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/settings.py) | Frozen dataclasses that define a study: `Scenario`, `SpacecraftSettings`, `TrackingSettings`, `EventSettings`, `FlybySettings`, noise presets. |
| | `gogo/ephemeris.py` | The scenario environment (didi's DE440 and Earth rotation, step G3) in numpy for the code outside the core: `Body` (a planet or the Earth relative to the Sun, ecliptic axes) and `Station` (a point fixed in BODY:EARTH), used by the flyby design, the reference solver, the schedule and the frames of the user's inputs. |
| | [`gogo/model.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/model.py) | `build_model`: the reference-solver model (nominal state, prior factor, stations, Earth orbit) of a scenario. |
| | [`gogo/schedule.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py) | From settings to time windows: meridian transits, elevation-mask rise and set, placement offsets, orbit-phase slots, weight profiles. |
| | [`gogo/scenario.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py) | Facade and evaluation: builds reference passes and events, the `Evolution` container, `knowledge`, `evolution`, `describe`. |
| | [`gogo/analysis.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/analysis.py) | Scenario-level wrapper of `core/analysis.py`: knows that range and Doppler of one window are lost together. |
| | [`gogo/metrics.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/metrics.py) | Views of a 6x6 covariance: RTN, correlations, principal axes, Kepler-element covariance (and element priors). |
| | [`gogo/optimize.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/optimize.py) | Schedule optimisation under a tracking-time budget (autodiff gradients and SLSQP). |
| | [`gogo/flyby.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py) | Patched-conic flyby design, B-plane knowledge, amplification, Monte Carlo linearity check. |
| | [`gogo/viz.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/viz.py) | Plot helpers (the plot conventions are in [Plot conventions](guide/plots.md)). |
| | [`gogo/reference.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py) | The **independent slow baseline**: explicit numpy model, DOP853 variational equations, analytic partials, a 50-digit `covariance_mp`. Everything fast is validated against it. |

Two facts that are easy to miss:

- `core/` is independent of `reference.py` **in computation**, not in **construction**: [`compile_model`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/compile.py#L482-512) calls
  `build_model` (numpy, reference classes) and converts the result with [`sources_from_reference`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L106-126). The sensitivities,
  quadrature and linear algebra never touch the reference.
- `scenario.py` re-exports everything in `settings.py` and `schedule.py`, so `gogo.scenario.X` and `gogo.settings.X` are the same object.

---

## 3. How a call flows

```
 settings.Scenario                         (frozen dataclasses: what the study is)
      |
      |  schedule.numbered_windows / pass_profile / transit_times / visible_interval     (when, numpy)
      v
 scenario.build_passes, build_events       (reference.Pass / reference.Event lists: station, observable, a, b, sigma, dt_ref, bias, profile)
 model.build_model                         (reference.CruiseModel | KeplerModel | GeoModel | FlybyModel)
      |
      |  core.compile.compile_model     (Scenario -> Model pytree + Sources: PassTable, EventTable)
      v
 core.Model (pytree)   core.PassTable (K arrays)   core.EventTable (E arrays)
      |
      |  information.sensitivity       g(t) = dh/dx * Phi(t) * S         (autodiff, per quadrature node)
      |  information.pass_rows         rows A_k with A_k^T A_k = Lambda_k  (centred quadrature + Schur bias)
      |  information.stacked_rows      [ I ; A_1 ; ... ; A_K ; events ]
      |  information.parameter_covariance   QR of the stack, P_q = R^-1 R^-T
      |  information.state_covariance_from  P_x = (J S) P_q (J S)^T
      v
 (sigma_los, sigma_sky, sigma_R, sigma_T, sigma_N), or the full 6x6 P(t)
      |
      v
 scenario.Evolution  ->  viz.plot_evolution / metrics.* / analysis.* / optimize.* / flyby.*
```

The reference solver runs the same pipeline with explicit loops (`reference.information`, `reference.covariance`) and is
selected with `engine="reference"` in [`evolution`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L332-359).

---

## 4. The data objects

**Settings** (internal; the interface of `gogo/spec.py` lowers to them: [`Scenario`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/settings.py#L493-758)) are what the engine reads. They contain no arrays and no behaviour, only values, and a variant
of a study is one `dataclasses.replace` away (`Scenario.drop`, `Scenario.degrade`).

**Reference objects.** [`Pass`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L530-564) is one tracking window of one observable: `station, observable, a, b, sigma, dt_ref, sigma_bias,
profile, body, group`. Its information rate is \(w = 1/(\sigma^2\,\Delta t_\text{ref})\). [`Event`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L621-630) is a single discrete
measurement. A model ([`CruiseModel`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L33-63), [`KeplerModel`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L217-279), [`GeoModel`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L348-410), [`FlybyModel`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L306-345)) holds the nominal epoch
state, the prior factor and the stations.

**Engine pytrees.**

- [`Model`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L49-82): dynamics and station geometry. Array fields are traced; `kind`, `n_iter`, `n_bodies`, manoeuvre bodies,
  bias layout and the flyby / J2 / numeric switches are **static** (they change the program, not just the numbers).
- [`PassTable`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L26-39): K passes as arrays `station, obs, a, b, w, sb2, prof, ...`, where `obs` is an index into the observable
  registry, `sb2` the *variance* of the per-pass bias prior (0: no bias) and `prof` a `(K, m)` weight profile.
- [`EventTable`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L42-50): the same for E point measurements.
- [`Evolution`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L182-268): the result of an evolution over time (times, sigmas, pass windows, optionally the full covariance).

**The parameter vector.** The normalised parameters \(q\) map to the physical ones by \(p = p_\text{nom} + S q\),
\(S S^\top = P_0\) ([`_prior_factor`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/model.py#L50-64)). Their layout is

\[
p = \big[\;\underbrace{x_1,\dots,x_N}_{6N\ \text{epoch states}},\;\underbrace{\Delta v_1,\dots,\Delta v_M}_{3M\ \text{manoeuvres and random accelerations}},\;\underbrace{b_1,\dots}_{\text{shared-bias slots}}\;\big]
\]

and `n = len(p)`. In proximity operations the layout is `[relative state (6), GM, C_r, small body's state (6), impulses (3 each), shared-bias slots]`. This
layout is built in [`compile_model`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/compile.py#L482-512); the dimension `n` is the width of every row block in the engine.

---

## 5. Suggested reading order for a reviewer

1. [Worked example: one pass](walkthrough.md): the central computation on a case small enough to print.
2. [`gogo/settings.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/settings.py) (the vocabulary), then [`build_passes`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L51-81) (how settings become passes).
3. [`Model`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L49-82), [`PassTable`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L26-39) and the module docstring of [`gogo/core/information.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py).
4. [`sensitivity`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L92-112), then [`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159) and [`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159) (the matrix form and the
   square-root form of the same quantity), then [`parameter_covariance`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L196-200).
5. [`_evolution_cov`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L247-251) (why `evolution` is much faster than calling `knowledge_at` repeatedly).
6. [`Observable`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L38-44) and [`h_doppler`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L98-100) (the extension point), then [`kepler_propagate`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L71-101).
7. [`gogo/core/analysis.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py) ([`_one`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L120-133) is the whole idea of dropouts in a dozen lines), then the scenario-level layers
   [`gogo/analysis.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/analysis.py), [`gogo/optimize.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/optimize.py), [`gogo/flyby.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py).
8. [`gogo/reference.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py) last: it is the independent check, so read it as a reviewer of the engine, not as part of it.

---

## 6. The algorithms

### 6.1 Prior normalisation

The epoch state is parametrised as \(p = p_\text{nom} + S q\) with \(q\sim\mathcal N(0,I)\) and \(S S^\top = P_0\) (a diagonal of
per-axis sigmas, or a Cholesky factor when the prior is a full covariance or given in Kepler elements, see
[`state_covariance_from_elements`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/metrics.py#L139-146)). In \(q\) the prior information is the identity and all numbers have a natural size, which
is what keeps the conditioning of the stacked system manageable. Code: [`_prior_factor`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/model.py#L50-64), and `scaled` in the engine multiplies
Jacobians by \(S\).

### 6.2 Sensitivities by automatic differentiation

The sensitivity of an observable to the parameters is

\[
g(t) \;=\; \frac{\partial h}{\partial x}\Big|_{x_\text{nom}(t)}\;\Phi(t)\;S ,\qquad \Phi(t)=\frac{\partial x(t)}{\partial p}\Big|_{p_\text{nom}},
\]

evaluated by forward-mode autodiff ([`sensitivity`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L92-112)): `jax.jacfwd` of the propagator gives \(\Phi\) and `jax.jacfwd` of the
observable gives \(\partial h/\partial x\). Since the DBE-P migration \(\Phi\) is composed from the back-ends' Jacobians (`J["z"]`, the parameter and
control blocks, and for an uncertain manoeuvre time the epoch blocks `J["t"]`, `J["dt"]` by DBE-P section 12, rule 7): gogo's analytic arcs give
them by autodiff, didi's cached arcs from its variational equations. For a landmark the target of the observation depends on parameters too (its
offset and the Moon's orientation), and the row gains \(\partial h/\partial r_t\,\partial r_t/\partial p\,S\) (`observables.target_jacobian`,
`Geometry.landmark_position`). There is no table of \(\Phi\) for the analytic arcs; that is why a
scenario costs milliseconds. The observable is selected from the registry by index with `lax.switch`, so adding an observable does not touch
the engine ([`register`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L50-61)).

Observables (all in [`gogo/core/observables.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py)): range \(\rho=\|r-r_s\|\) ([`h_range`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L94-95)), Doppler
\(\dot\rho = (r-r_s)\cdot(v-v_s)/\rho\) ([`h_doppler`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L98-100)), delta-DOR \((\rho_2-\rho_1)/c\) ([`h_delta_dor`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L103-107)), topocentric angles
([`h_angles`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L110-117)), onboard direction to a flyby planet ([`h_target_angles`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L120-127)).

**Dynamics.** [`kepler_propagate`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L71-101) solves the Kepler problem with *universal variables* and Stumpff functions
([`stumpff`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L30-40)), with a **fixed number** of Newton iterations (a static model property, [`kepler_iterations`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L43-46)). A fixed count makes the
function a pure array program, so plain forward-mode autodiff gives the state transition matrix; after convergence the derivative of the
unrolled iteration equals the implicit-function derivative (the tests compare it with the variational STM to 1e-9). The same routine
handles hyperbolic arcs (flybys) with a different starting value. Secular J2 ([`kepler_j2_propagate`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L117-142)) is written as rotations of a Kepler orbit,
so its autodiff STM includes the dependence of the drift rates on \(a,e,i\). Details and limits: [Dynamics](principles/dynamics.md).

*References.* Universal variables: Battin (1999), Vallado (2013). State transition matrix and variational equations: Montenbruck & Gill
(2000). Automatic differentiation: Griewank & Walther (2008); Baydin et al. (2018); the JAX documentation for `jacfwd`.

### 6.3 Information of a continuous pass: quadrature

A pass of white noise \(\sigma\) at cadence \(\Delta t_\text{ref}\) contributes \(d\Lambda = w\,g^\top g\,dt\) with
\(w = 1/(\sigma^2\Delta t_\text{ref})\) (only the product matters, [Continuous models](principles/continuous.md)). With a weight profile
\(f(t)\) the pass integral is evaluated by **Gauss-Legendre quadrature** on the pass window:

\[
\int_a^b w f(t)\, g^\top g\,dt \;\approx\; \sum_i W_i\, g_i^\top g_i ,\qquad W_i = w\, f(t_i)\,\omega_i,\quad t_i = a + \tfrac{1+x_i}{2}(b-a),\quad \omega_i=\tfrac{b-a}{2}\,\lambda_i ,
\]

with \(x_i,\lambda_i\) the Gauss-Legendre nodes and weights on \([-1,1]\). The window is **split at the knots of the weight profile**, so no kink
of the piecewise-linear profile lies inside a panel ([`pass_nodes`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L121-132)); a constant weight is one segment, a profile with
\(m\) knots has \(m-1\) segments of `nq` nodes each (`NQ` = [`NQ`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L32) = 12 by default). A truncated pass (data up to \(t<b\)) integrates
\([a,\min(b,t)]\) with the profile of the full window.

!!! warning "How many nodes?"
    The within-pass variation of \(g\) is what carries the plane-of-sky information, and one pass with `nq` nodes has at most `nq`
    independent information rows, so a *lone* pass needs `nq` of at least the number of state directions it should constrain. The
    [worked example](walkthrough.md#how-many-nodes-per-pass) measures this: one 4 h pass at `nq=3` has a plane-of-sky error of 59 %,
    while 14 passes at `nq=3` are within 2e-5 and at `nq=2` within 4e-3. The values 2 and 3 used by the optimiser and the dropout Monte
    Carlo ([Performance](performance.md)) are for full schedules; check any new use with few passes against `nq=12`.

*References.* Davis & Rabinowitz (1984) for Gauss-Legendre quadrature.

### 6.4 Eliminating a per-pass bias: the Schur complement

A real pass has a constant offset that does not average away (a transponder delay, a calibration error). With a Gaussian prior
\(b=\sigma_b\,q_b\), \(q_b\sim\mathcal N(0,1)\), the sensitivity row becomes \([\,g\;\;1\,]\) and the pass information in \((q,q_b)\) is

\[
\Lambda_{(q,q_b)}=\begin{bmatrix}\sum_i W_i g_i^\top g_i & \sigma_b\sum_i W_i g_i^\top\\ \sigma_b\sum_i W_i g_i & 1+\sigma_b^2 W\end{bmatrix},\qquad W=\sum_i W_i .
\]

Marginalising \(q_b\) is the Schur complement \(\Lambda_{qq}-\Lambda_{qb}\Lambda_{bb}^{-1}\Lambda_{bq}\). Writing
\(\bar g=\sum_i W_i g_i/W\) and using \(\sum W_i g_i^\top g_i=\sum W_i(g_i-\bar g)^\top(g_i-\bar g)+W\bar g^\top\bar g\) gives the **centred closed form**

\[
\boxed{\;\Lambda_\text{pass}=\sum_i W_i\,(g_i-\bar g)^\top(g_i-\bar g)\;+\;\frac{W}{1+W\sigma_b^2}\;\bar g^\top\bar g\;}
\]

The first term is the within-pass variation of the geometry, which a constant bias cannot mimic; the second is the pass-average
information, shrunk by the bias (for \(\sigma_b\to\infty\) it vanishes, for \(\sigma_b=0\) it is \(W\bar g^\top\bar g\)). Every component of a vector
observable has its own bias and the same weights. Code: [`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159) (the matrix) and
[`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159) (the same thing as rows). The reference implements the same algebra independently in
[`_component_information`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L595-605) and, as a *check without any Schur algebra*, by an explicit augmented system with one bias parameter per pass
component in [`covariance_augmented`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L649-668). Consequences (the \(\Delta t^3\) law of short passes, shared biases) are in [Biases](principles/biases.md).

Why *centred*: the within-pass term is about \(10^{-13}\) of \(\bar g^\top\bar g\) for a deep-space pass, so any formula that forms the
uncentred sum and subtracts a mean-squared term loses it in float64. This is also why the first design (cumulative integrals
\(M(t)=\int w g^\top g\) differenced to get any window) was dropped ([Accuracy](principles/accuracy.md)).

*References.* Schur complement and marginalisation of a Gaussian: Golub & Van Loan (2013) for the block algebra, any text on least squares
with nuisance parameters, for example Tapley, Schutz & Born (2004).

### 6.5 Square-root information and QR

gogo never inverts \(\Lambda\). Each pass, each event and the prior contribute **rows** \(A_k\) with \(A_k^\top A_k=\Lambda_k\): for a pass
the rows \(\sqrt{W_i}\,(g_i-\bar g)\) plus one bias row \(\sqrt{W/(1+W\sigma_b^2)}\,\bar g\); for an event \(\sqrt{w_e}\,g_e\); for the prior the identity.
Stack them and take one QR factorisation:

\[
\mathcal A=\begin{bmatrix}I\\A_1\\ \vdots\\ A_K\\A_\text{events}\end{bmatrix}=Q R,\qquad
\Lambda=\mathcal A^\top\mathcal A=R^\top R,\qquad P_q=R^{-1}R^{-\top}.
\]

Squaring the information would square the condition number; the QR works with \(\mathcal A\), whose condition number is \(\sqrt{\operatorname{cond}\Lambda}\).
Right after one pass \(\operatorname{cond}\Lambda\approx2\times10^{14}\) in the demo scenarios, where inverting the normal matrix is off by
about \(10^{-3}\) and the QR is good to \(10^{-6}\) or better (the [worked example](walkthrough.md#why-a-qr-and-not-the-normal-equations) reproduces this). Code:
[`stacked_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L173-180) builds the stack, [`parameter_covariance`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L196-200) does `qr` and `solve_triangular`. [`_safe_sqrt`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L135-138) gives
the square root a finite derivative at zero weight, which is why the gradient with respect to the end of a pass of *exactly* zero length is reported as
zero (a documented corner).

*References.* Golub & Van Loan (2013) for QR least squares; Bierman (1977) for square-root information methods in estimation;
Tapley, Schutz & Born (2004) for their use in orbit determination.

### 6.6 From parameters to knowledge at an epoch

Knowledge at time \(t\) uses the data up to \(t\): each pass is truncated at \(b_\text{eff}=\operatorname{clip}(t,a,b)\) and each event with \(t_e\le t\) counts.
The state covariance maps the parameter covariance through the state Jacobian,

\[
P_x(t)=(J S)\,P_q\,(J S)^\top,\qquad J=\frac{\partial x(t)}{\partial p}\Big|_{p_\text{nom}}\quad(\texttt{state\_covariance\_from}),
\]

and the reported metrics are, with \(P\) the \(3\times3\) position block, \(u\) the unit Earth-to-spacecraft direction **at the epoch \(t\)** and
\(A\) the rows of the radial, along-track and cross-track unit vectors of the nominal trajectory ([`rtn_axes`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L343-349)):

\[
\sigma_\text{los}=\sqrt{u^\top P u},\qquad \sigma_\text{sky}=\sqrt{\operatorname{tr}P-\sigma_\text{los}^2},\qquad \sigma_{R,T,N}=\sqrt{\operatorname{diag}(A P A^\top)} .
\]

Code: [`state_covariance_from`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L190-193), [`sigmas`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L352-359), [`knowledge_at`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L167-170), [`sigma_at`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L79-81). The filter view (data up
to \(t\)) is the default; the smoother is the same formula with all data, the predictor is the end-of-tracking covariance mapped
forward by \(\Phi\) ([Information form](principles/information.md)). More views of the full \(6\times6\) matrix (correlations, principal axes,
velocity, Kepler elements, \(C_E=E\,P\,E^\top\) with \(E\) the element Jacobian) are in [`gogo/metrics.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/metrics.py), for example
[`element_covariance`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/metrics.py#L133-136).

### 6.7 Evolution over time: one pass forward in time

Evaluating `knowledge_at` at every epoch would re-integrate every completed pass again and again. Above `STACK_MAX_N` (24) parameters [`_evolution_cov`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L247-251) instead computes the rows of every
**full** pass once and walks forward in time (one `lax.scan`) over the passes, the events and the evaluation times, sorted by when they take effect:
a pass whose data have all arrived ([`complete_time`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L66-69), the time from which `available_end` reaches its end) and an event that has arrived are
folded once into a running square-root information factor \(R\) (\(n\times n\), starting from the identity of the prior: \(R \leftarrow \operatorname{qr}([R; A_k])\));
at an evaluation time the fresh rows of the (few) passes in progress are added to a copy of \(R\) and one QR gives the covariance. At equal times a pass or an event comes
before an evaluation time, which is the arrival rule (in at \(t \ge\) its time). The work is (passes + events + evaluation times) \(\times\, n^3\) and the memory \(n^2\);
stacking the factors of all completed passes at every epoch, as before, cost passes \(\times\, n^3\) per epoch, which random accelerations (3 parameters per
interval) made unaffordable. Up to `STACK_MAX_N` parameters that stacking is kept (`_evolution_stacked`, in parallel over the epochs), because it is faster for a few parameters. `max_active` is the largest number of overlapping passes ([`max_concurrent`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L77-85)); under `jit` the schedule is traced, so pass it explicitly or
every pass is treated as possibly active (correct, slower). The result equals the knowledge computed at each time on its own (`state_covariance`) to rounding
(`tests/test_fast_noise.py`, both evaluations, with latency, events, manoeuvres and random accelerations, at the exact arrival of passes). Gradients go through the single-epoch
path (`parameter_covariance`), not through the evolution.
Evaluation times are a regular grid **plus the start and end of every pass** ([`sample_times`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L173-179)), which is the plot convention.

The chain of a body ([`_own_arcs`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/trajectory.py#L215-241)) is one `lax.scan` over its boundaries (impulses, patches), with a `lax.switch` for the segment of each arc, so the compiled program does
not grow with the number of impulses: a random acceleration adds an impulse every interval.

### 6.8 Gradients

Everything is a JAX function, so [`schedule_gradients`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L220-241) is `jax.grad` of the knowledge with respect to every pass start, end, weight, bias prior,
profile knot, and event time and weight. For orientation, for a pass with a constant weight and no bias

\[
\frac{\partial\Lambda}{\partial b_k}=+w_k\,g(b_k)^\top g(b_k),\quad \frac{\partial\Lambda}{\partial a_k}=-w_k\,g(a_k)^\top g(a_k),\quad
\frac{\partial\Lambda}{\partial w_k}=\frac{\Lambda_k}{w_k},\quad \partial P_q=-P_q\,(\partial\Lambda)\,P_q ,
\]

but the code does not implement these formulas: it differentiates the implementation (through the quadrature nodes, which depend on \(a\) and \(b\)),
and the tests compare the result with finite differences. Scenario-level wrappers: [`schedule_gradients`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L220-241) and [`schedule_gradients`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/analysis.py#L137-144)
(derivatives with respect to start, end, duration at fixed centre, shift and weight, and the elasticity \(d\ln K/d\ln w\)).
Gradients with respect to the mask angle or the placement offset are finite differences at scenario level, because rise and set are solved in numpy.

### 6.9 Lost passes and Monte Carlo

Passes are independent blocks of information, so *dropping* pass \(k\) is *scaling its compressed factor* \(R_k\) by \(\sqrt{m_k}\) with \(m_k\in[0,1]\)
and redoing one small QR. [`_prepare`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L101-110) computes the expensive, mask-independent pieces once (factors, event rows, the Jacobian to the position at \(t\), the line of sight
and RTN axes); [`_one`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L120-133) is the per-mask function; `vmap` runs thousands of masks. A fractional mask is a weight, so the derivative with respect to
it is the **marginal value** of the pass ([`marginal_values`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L164-168)). Related: [`enumerate_dropouts`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L151-156) (every single and double loss),
[`greedy_selection`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L178-192) (which passes to protect first), [`monte_carlo_dropout`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L207-216) (Bernoulli availability, \(10^5\) draws in about half a second).
Range and Doppler of one window are lost together (`groups`, set in [`pass_groups`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/analysis.py#L35-46)).

### 6.10 Schedule: transits, visibility, placement

The pass windows come from geometry, in numpy ([`gogo/schedule.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py)). The meridian transit of the *moving* line of sight is solved per day by fixed-point iteration,
\(t\leftarrow t+\operatorname{wrap}(\text{RA}(t)-\text{LST}(t))/\Omega_\oplus\) ([`transit_times`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py#L19-39)); an elevation mask gives rise and set as the roots of
\(\sin e(t)-\sin e_\text{mask}\) around the transit by Brent's method ([`visible_interval`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py#L63-74)); `offset_hours` shifts the placement and the window is the requested interval
intersected with the visible one ([`numbered_windows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py#L128-140)); [`best_common_time`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py#L264-273) places baseline events where both stations see the spacecraft. The elevation
weight profile is \(\sin^2 e\) of the nominal geometry, peak-normalised ([`elevation_factor`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/schedule.py#L296-300)). Spherical Earth, local vertical, no refraction. The
transit is when the spacecraft's right ascension equals that of the station's zenith, which turns with the Earth of the scenario environment
(BODY:EARTH). For a lunar orbiter every window is cut where the Moon hides the spacecraft (`schedule._occultation_split`: the line of sight sampled
every 60 s, edges to 1e-3 s; each visible arc keeps its pass number).

### 6.11 Several bodies, manoeuvres, random accelerations

\(N\) bodies are \(N\) independent arcs, coupled only by the measurements (links to the ground and between bodies) and the prior, so the state is \(6N\) and the information
\(6N\times6N\); a pair observable takes two body states and fills the two \(6\)-blocks of \(\partial h/\partial x\) ([`sensitivity`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L92-112), [`h_isl_range`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L135-137)). An **estimated manoeuvre** is an impulsive
\(\Delta v\) at a known time, appended to \(p\) with the prior of its execution error; after it the arc restarts from the state at that time ([`Trajectory.at`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/trajectory.py#L284-306)).
Random accelerations are lumped into velocity impulses on a grid ([`compile_model`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/compile.py#L482-512)). Their 1-sigma may be given in the RTN axes of the
nominal orbit: the prior factor of each interval is rotated into ICRF from the nominal state at its middle (`compile._rtn_noise`), so a correlated process is
correlated per RTN axis. A manoeuvre's **execution time** may be a parameter too (its delay, nominal zero): moving the boundary of two arcs composes by
DBE-P section 12, rule 7 (`J["dt"]` of the arc that ends at the burn, `J["t"] - J["dt"]` of the arc that starts there; inside didi's cached arcs the same at
the fixed epochs of the nodes). **Shared biases** (one per group of passes) are further parameters
\(p[\text{bias\_base}+\text{group}\cdot\text{bias\_dim}+\text{component}]\), so repeating passes cannot average them away. Guide: [Phase 5](guide/phase5.md).

### 6.12 Flybys: patched conic and the B-plane

The state is continuous through the encounter: heliocentric arc to a fixed patch epoch \(t_\text{in}\), planetocentric hyperbola to \(t_\text{out}\), heliocentric arc again ([`Trajectory.at`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/trajectory.py#L284-306)); \(\Phi\) is
the chain of the three two-body maps, obtained by differentiating the composed function. The **B-plane** coordinates \((B\cdot T,\,B\cdot R)\) and the time of periapsis of the planetocentric
hyperbola are a differentiable function of the parameters ([`bplane`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py#L68-78)), so their covariance is \(P_B=J_B P_q J_B^\top\) ([`bplane_knowledge`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py#L223-227)). The amplification of the planetocentric arc
is its \(6\times6\) map ([`amplification`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py#L251-255)), and [`linearity_check`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py#L279-289) pushes a Monte Carlo through the non-linear map and compares with the linear covariance (nonlinearity index, impact fraction).
Mission design from \(v_\infty\), approach direction and B-plane aim: [`design`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/flyby.py#L103-112). Guide: [Flybys](guide/flybys.md).

*References.* The B-plane: Kizner (1961). Patched conics: Battin (1999).

### 6.13 Cached arcs from a numerical back-end

Where no closed form exists (a small body's gravity with solar radiation pressure and the Sun's tide) the arc comes from a numerical DBE-P back-end,
didi's integrated-body back-end, and is **cached**: `gogo/backends/didi_proximity.py` chains didi's `step` Jacobians across blocks and impulses and
reads the nodes from `dense(partials=True)`, so gogo composes what the back-end returns and never differentiates through its integrator (gogo's own
integrator was removed in migration step G3). The value and the first two time derivatives are stored at every node, so the state at any time is a
**quintic Hermite** interpolant ([`core/arc_cache.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/arc_cache.py)). The engine then
evaluates \(x(t)=x_\text{nom}(t)+\Psi(t)\,(p-p_\text{nom})\), linear in the parameters with the exact derivative, which is what covariance analysis needs. The cache does not depend on
the schedule, so every layout, observable and what-if reuses it. Details: [Cached arcs](principles/numeric.md).

### 6.13b Proximity operations around a small body

For a spacecraft around an asteroid the engine carries **two bodies**, the spacecraft and the small body, with the 12-state $[x_{sc},x_{ast}]$ heliocentric
(`Model.proximity`, built by [`model_from_asteroid`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/proximity.py)). The body is a closed-form Kepler arc with an uncertain epoch state;
the spacecraft is an arc *relative* to the body from didi (point-mass gravity with GM estimated, the Sun's tide, cannonball solar radiation pressure with the scale
$C_r$ estimated), so $x_{sc}=x_{ast}+x_{rel}$. Ground range and Doppler see the sum of the two states; lidar range, range rate and
optical angles to the body centre are ordinary inter-body links (`Pass(between=("probe", "asteroid"), ...)`) and see only the relative state, which is how the two are separated.
Manoeuvres of the spacecraft are supported: the relative arc becomes a sequence of arcs (impulses as didi's `dv` control), the execution error of each manoeuvre adds three columns to the cache and three parameters after $C_r$, and `design_sequence` shoot a chain of arcs through given waypoints. Details: [Proximity operations](principles/proximity.md); example: [Apophis flyby sequence](examples/apophis_flyby_demo.md). Several spacecraft at one small body each have their own relative chain and cache (`Chain(base=n, cache=i)`, the small body being body n after the n spacecraft); the registry holds their epoch states, then `dynamics` = (GM, the Cr of each spacecraft), then the body's state, and each cache's columns are its own state, GM, its own Cr, its own impulses and the body's state: [Apophis with a cubesat](examples/apophis_cubesat_demo.md).

### 6.13c Lunar orbiters and landmarks

A lunar orbiter (`Kepler(central="moon")`) is two-body motion about the Moon with its state Moon-centred in ICRF axes; the geometry's Earth and stations
are offset by the Earth's position relative to the Moon from the scenario environment (`Geometry` kind `"lunar"`), and the ground passes are cut at
the Moon's occultations (6.10). A **landmark** is a point fixed in BODY:MOON; the onboard observation is the direction from the spacecraft to it in
inertial axes, the same function as the flyby target angles with the landmark's position as the target. Its position depends on its own offset and
on the Moon's orientation offsets (orient:MOON:W0, ra0, dec0 of the environment, differentiable through the pose), so the sensitivity row gains
those columns (6.2). Events are kept at the times asked for when the spacecraft is above the landmark's horizon by a mask. Step notes: G5a, G5b in
`design/dbep-migration.md`.

### 6.14 Schedule optimisation

For every candidate arc (the visible arc of a station and day) choose a length \(\ell_k\in[0,L_k]\) and a start fraction \(s_k\in[0,1]\); the window is
\([\,lo_k+s_k(L_k-\ell_k),\ \text{that}+\ell_k\,]\), always inside the visible arc, subject to \(\sum_k\ell_k\le\) budget. The objective is the log of a knowledge metric at a target epoch, its gradient
comes from autodiff, and the constrained problem is solved with SLSQP ([`optimize_schedule`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/optimize.py#L137-209), objective in [`_objective`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/optimize.py#L42-53)). The optimum is local.

*References.* Nocedal & Wright (2006); Kraft (1988) for SLSQP.

---

## 7. How correctness is established

Every fast result is checked against an **independent slow** one ([Validation](validation.md)):

| Check | Where |
|---|---|
| autodiff partials against analytic partials of the reference | `tests/test_fast.py`, `tests/test_kepler.py`, `tests/test_observables.py` |
| engine against the reference solver (explicit numpy augmented system, DOP853 variational equations) | `tests/test_fast.py`, `tests/test_kepler.py`, `tests/test_orbiter.py`, `tests/test_flyby.py` |
| against 50-digit arithmetic where the problem is ill-conditioned ([`covariance_mp`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L675-716)) | `tests/test_fast.py`, `tests/test_kepler.py`, `tests/test_profile.py`, `tests/test_observables.py`, `tests/test_orbiter.py` |
| the reference itself: textbook behaviour and finite-difference checks of its partials | `tests/test_reference.py` |
| gradients against finite differences | `tests/test_fast.py`, `tests/test_phase3.py`, `tests/test_profile.py`, `tests/test_nuisance.py`, `tests/test_observables.py`, `tests/test_flyby.py` (and others) |
| short-pass and long-pass limits, positivity | `tests/test_nuisance.py` |
| a user observable registered from a test (the extension contract) | `tests/test_observables.py` |
| the cached-arc reader (Hermite, arcs, grid step) | `tests/test_arc_cache.py` |
| proximity model against an independent DOP853 integration, observables and priors | `tests/test_proximity.py` |
| arcs joined by manoeuvres: state and manoeuvre-size sensitivities against an independent DOP853, chain-of-arcs design, arbitrary Sun-frame waypoint sequences, parameter layout | `tests/test_proximity_arcs.py` |
| settings reference complete and current; guide code blocks run | `tests/test_settings_docs.py`, `tests/test_guide_code.py` |

The roadmap asks to run the suite file by file: one process with every file aborted in JAX compilation.

---

## 8. Things that look odd and are on purpose

- **Fixed Newton iterations** in the Kepler solver: a static count, so the function is differentiable without a custom rule. Long arcs need more ([`kepler_iterations`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L43-46), [`geo_iterations`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/dynamics.py#L49-52)).
- **`register()` clears the JAX compilation caches**, because the registry is part of every trace. Register observables once, at start-up.
- **Zero-padded sensitivities**: every observable's \(g\) is padded to the largest registered dimension ([`max_dim`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L84-85)) so that one `lax.switch` serves them all.
- **One bias per pass whatever the profile does**: a mid-pass dropout is not two shorter passes (it keeps more information).
- **The line of sight is the direction at the evaluation epoch**, not at the epoch of the state, so spacecraft motion does not leak plane-of-sky error into the line of sight.
- **`dt` in the reference is a sampling step**, in the engine `nq` is a node count; the two agree only to the accuracy of each (see the checks in the walkthrough).
- **No cumulative-integral cache** (\(M(t),C(t)\)): the within-pass variation would be differenced away in float64.

---

## 9. References

The titles are given from memory: check editions and details before citing them in a formal document.

- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., Siskind, J. M. (2018). *Automatic differentiation in machine learning: a survey.* Journal of Machine Learning Research 18.
- Battin, R. H. (1999). *An Introduction to the Mathematics and Methods of Astrodynamics* (revised ed.). AIAA.
- Bierman, G. J. (1977). *Factorization Methods for Discrete Sequential Estimation.* Academic Press.
- Bradbury, J. et al. (2018). *JAX: composable transformations of Python+NumPy programs.* https://github.com/jax-ml/jax
- Davis, P. J., Rabinowitz, P. (1984). *Methods of Numerical Integration* (2nd ed.). Academic Press.
- Golub, G. H., Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins University Press.
- Griewank, A., Walther, A. (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation* (2nd ed.). SIAM.
- Hairer, E., Nørsett, S. P., Wanner, G. (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems* (2nd ed.). Springer.
- Kizner, W. (1961). A method of describing miss distances for lunar and interplanetary trajectories. *Planetary and Space Science* 7.
- Kraft, D. (1988). *A software package for sequential quadratic programming.* DFVLR-FB 88-28.
- Montenbruck, O., Gill, E. (2000). *Satellite Orbits: Models, Methods and Applications.* Springer.
- Nocedal, J., Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer.
- Tapley, B. D., Schutz, B. E., Born, G. H. (2004). *Statistical Orbit Determination.* Elsevier.
- Thornton, C. L., Border, J. S. (2000). *Radiometric Tracking Techniques for Deep-Space Navigation.* Wiley / JPL (Deep Space Communications and Navigation Series).
- Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications* (4th ed.). Microcosm Press.
