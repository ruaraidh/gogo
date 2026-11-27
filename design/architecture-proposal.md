# gogo core redesign: requirements and architecture (draft)

Status: draft for discussion. The user-facing API (`Scenario`, names only, explicit configuration) stays as it is. What changes is the core underneath it. The current engine and the DOP853 reference solver stay in the repository as the acceptance oracle until the new core matches them.

## 1. Why

The mathematics is settled: batch information form, continuous-time measurement quadrature, prior-normalised parameters, QR square-root covariance (see `gogo_executive_summary.md`). The limits we keep hitting are structural:

- A flyby cannot be combined with manoeuvres or random accelerations. Each is special-cased in `_flyby_state` and `_body_state`.
- Proximity operations reach the engine through a `geometry_scenario` shim, and the model is converted several times (Scenario, reference model, engine model).
- "Which data count at time t" is spread over `b_eff`, the `done` flag and the event mask. Latency would touch all of them.
- Two propagation back-ends (autodiff of closed-form code, numeric RK8) treat impulses differently.

## 2. Requirements

**R1. Composition.** Any trajectory feature must combine with any measurement and any analysis. The cases that must work together, with no special casing:

| Case | Trajectory | Measurements | Analysis |
|---|---|---|---|
| Earth orbiter | geocentric Kepler, secular J2 | ground range/Doppler, events | evolution, dropouts |
| Deep space cruise | heliocentric Kepler | range/Doppler, delta-DOR | evolution, schedule optimisation |
| Flyby | helio, planetocentric, helio | same, plus onboard angles | B-plane, Monte Carlo |
| **Flyby + manoeuvres + random accelerations** | the above with impulses in any segment | same | same |
| Proximity (small body) | relative arcs, SRP, hyperbolic | ground, lidar, optical | design, dropouts |
| Formation | several bodies | ground, inter-body | relative knowledge |
| **Latency** | any | any, each with its own delay | sweep over the delay |
| Schedule optimisation | any | any | gradients with respect to pass times |
| Onboard GNSS (future, 6.1) | numeric Earth orbit | GNSS pseudorange, phase | availability Monte Carlo, satellite ranking |
| Low thrust (future, 6.2) | impulse chain or powered segment | any | thrust-error studies |

**R2. Differentiable and fast.** Everything from settings to the knowledge metric is a pure JAX function in float64, with static shapes, so `jit`, `vmap` and `grad` apply. Knowledge at one epoch costs milliseconds.

**R3. One mechanism per concept.** One way to say what is estimated, one way to say how data become available, one definition per observable.

**R4. Unchanged user API.** `Scenario` with explicit configuration, names only. New features appear as new settings fields (for example `latency_s`), not as new entry points.

**R5. Independent oracle.** The DOP853 reference solver stays outside the core and checks every model, including every new composition.

**R6. Readable for agents and people.** Results carry parameter names and units. Errors name the setting that is wrong.

## 3. Architecture

```mermaid
flowchart TD
    S["Settings<br/>frozen dataclasses, names only<br/>Scenario, SpacecraftSettings, TrackingSettings, LinkSettings"]
    S -->|compile| M

    subgraph M["Model - pytree with static structure"]
        P["Parameter registry<br/>name, nominal, prior, where it enters"]
        T["Trajectory<br/>chain of segments and boundary rules"]
        O["Observables<br/>each defined once on a state accessor"]
        SRC["Sources<br/>window, weight profile, bias prior, group, latency"]
        P -->|"S and slices of q"| T
        T -->|"state of body at t"| O
        O --> SRC
    end

    SRC -->|"available_end = clip of t minus latency to a, b"| ACC
    T -->|"J = dx/dq by jacfwd"| ACC

    subgraph ACC["Information accumulator"]
        R["rows A of every source<br/>per-pass bias eliminated"]
        Q["stack prior, rows and events, then QR<br/>gives P_q"]
        K["knowledge at t<br/>J P_q J^T"]
        R --> Q --> K
    end

    K --> AN

    subgraph AN["Analysis on the accumulator only"]
        EV["evolution"]
        DR["dropouts, ranking, greedy, Monte Carlo"]
        SW["sweeps, noise scaling, latency study"]
        GR["gradients and schedule optimisation"]
    end

    ORA["Oracle: DOP853 variational solver, outside the core"] -.->|"checks every model and the result"| M
```

### 3.1 Trajectory: a chain of segments

A trajectory is an ordered list of segments, each with its own dynamics, joined by boundary rules:

- **Segment:** (start epoch, end epoch, dynamics kind, central body or frame). Kinds: cruise, Kepler (universal variables), Kepler + secular J2, hyperbola, numeric relative motion with SRP.
- **Boundary rule** between two segments: an *impulse* (velocity change, in a stated frame), a *patch* (change of central body at a fixed epoch, with the frame transformation), or *none*.
- The segment sequence (kinds and count) is static, so it is compiled. Epochs, impulse values and parameters are traced values.

Everything else is built from this:

| Feature | In the chain |
|---|---|
| Manoeuvre | an impulse boundary that splits a segment |
| Random acceleration | a set of impulse boundaries at regular intervals, each with its own estimated dv |
| Flyby | heliocentric segment, patch, planetocentric hyperbola, patch, heliocentric segment |
| Flyby + manoeuvre | an impulse boundary inside the hyperbola or either heliocentric segment (this is what the current engine cannot do) |
| Proximity | numeric relative segments with impulse boundaries |
| Formation | one chain per body, evaluated together |

Example, a flyby with two manoeuvres and random accelerations inside the hyperbola (the case the current engine rejects):

```mermaid
flowchart LR
    A["Heliocentric Kepler"] -->|"impulse: manoeuvre M1"| B["Heliocentric Kepler"]
    B -->|"patch at t_in: to planetocentric"| C["Planetocentric hyperbola"]
    C -->|"impulse: random acceleration"| D["Planetocentric hyperbola"]
    D -->|"patch at t_out: to heliocentric"| E["Heliocentric Kepler"]
    E -->|"impulse: manoeuvre M2"| F["Heliocentric Kepler"]
```

State at time t: find the segment containing t, apply the chain of boundaries before it, propagate. Every segment, whatever its dynamics, exposes the same interface: the nominal state `x_nom(t)` and its sensitivity `Psi(t)` to the start state and to its own parameters. Closed-form segments get `Psi` by `jax.jacfwd` of the propagator, numeric segments from the cached variational equations (as today, computed once). The chain rule across a boundary is one generic matrix product, `Psi_total = Psi_segment · d(x_start)/dp`, written once and used by every kind of boundary (impulse, patch, frame change).

### 3.2 Parameter registry

One list built at compile time. Each entry says: name, size, nominal value, prior (sigma, or a full covariance block), and where it enters (epoch state of a body, a dynamical constant, an impulse of a boundary, a measurement bias). From it come the prior square root S, the slices of the normalised vector q, and the names on every result ("GM", "dv M3", "bias station A pass 4"). Adding a parameter type means adding an entry type, not editing the engine.

### 3.3 Observables

Each observable is defined once, as a function of a state accessor `state(body, t)` and the station geometry. Ground range, Doppler, delta-DOR, bearing, inter-body range, onboard angles all use the same signature. Its derivative with respect to the trajectory comes from autodiff, and parameters reach it only through states (plus explicit bias columns). Biases are of two kinds: per pass (eliminated inside the pass, analytic) and shared (extra parameters in the registry).

### 3.4 Information accumulator

A *source* is one data stream: observable, window or point times, weight profile, bias prior, group, and an *arrival rule*: when each observation reaches the ground. One function decides what part of a source is available when asked at time t. An observation measured at time tau arrives at `arrival(tau)`, and it is usable at t if `arrival(tau) <= t`. For the usual cases:

```
streaming with delay L:   arrival(tau) = tau + L          available_end(t) = clip(t - L, a, b)
batch per pass:           arrival(tau) = b + L            all of the pass at t >= b + L, nothing before
events (delta-DOR, image):  arrival(t_k) = t_k + L_k      usable if t_k + L_k <= t
```

Completion, real time (L = 0), after-the-fact (L = infinity), a ground delay, and a downlink schedule are all cases of the same rule. The result is the *knowable knowledge as a function of time*: at every t, the covariance from exactly the observations that have arrived. The accumulator turns every source into rows `A` (with `AᵀA` equal to the information, bias already eliminated), stacks them with the prior rows, and factorises by QR. The knowledge at time t is `J(t) P_q J(t)ᵀ`, with the cutoff and the evaluation time independent of each other. That is what a latency study needs.

### 3.5 Analysis

Written only on top of the accumulator, with no private access to engine internals:

- **Evolution:** knowledge against time, from the uncompressed rows.
- **Dropouts, ranking, greedy, Monte Carlo:** each source compressed once to an n×n factor at a given cutoff, then masked and re-stacked per scenario. Compressing at the cutoff removes today's limit that a partial pass cannot be dropped.
- **Sweeps and gradients:** window sweeps, noise scaling, gradients with respect to pass times and noise levels.
- **Optimisation and design:** the schedule optimiser uses the gradients. `arc_sequence` builds trajectories from the same chain.

## 4. Verification

- **Parity with the old engine:** every scenario family in the current 253 tests gives the same covariance to about 1e-9 relative before the old path is retired.
- **Independent oracle:** the DOP853 variational solver checks every segment kind and every new composition: an impulse inside the hyperbola, a flyby with accel noise, latency against a direct recomputation with truncated data.
- **Composition tests:** a generated matrix of (trajectory feature) × (measurement) × (analysis) that has to run and agree with the oracle.

## 5. Migration

Build the new core beside the old one and port a family at a time, comparing numbers at every step. Order: Kepler cruise, geocentric and J2, manoeuvres and random accelerations, proximity (numeric segments), flyby (as a chain, which gives flyby + manoeuvres for free), formations, analysis, optimisation. Latency is added once, in the accumulator. The user API and examples keep working throughout.

## 6. Future additions the design must not block

### 6.1 Onboard GNSS receivers (Earth orbiters)

Goal: knowledge and its variability against which GNSS satellites are tracked. Suitable for the architecture, and it is a good test of two decisions (ephemeris bodies and per-node nuisances).

```mermaid
flowchart LR
    C["Constellation presets<br/>or almanac and SP3 data"] --> E["Ephemeris bodies<br/>known orbits, no parameters"]
    E --> V["Visibility provider<br/>occlusion, antenna mask, channel limit, health"]
    V --> SRC["One source per satellite window<br/>weight profile from C/N0 geometry"]
    SRC --> OBS["GNSS observable<br/>pseudorange, carrier phase, Doppler"]
    OBS --> CLK["Receiver clock<br/>eliminated per node across visible satellites"]
    CLK --> ACC["Accumulator"]
    ACC --> AN["Availability Monte Carlo<br/>constellation choice, satellite ranking"]
```

What maps onto existing concepts:
- carrier-phase ambiguities and broadcast orbit/clock errors are per-pass biases (eliminated analytically, with a large prior for the ambiguity);
- each satellite window is a source, so dropouts, ranking and Monte Carlo already answer "which satellites matter";
- a signal strength that depends on geometry is a weight profile.

What the core must provide:
1. **Ephemeris bodies:** bodies with a known trajectory (Kepler elements, almanac, SP3 table) that carry no parameters, optionally an error parameter. Without them 30 satellites add 180 parameters.
2. **Per-node nuisance:** the receiver clock is shared by all satellites visible at one instant. It is eliminated at each node by subtracting the weighted mean of the sensitivities over the visible satellites, the same algebra as the per-pass bias but across sources at one node. The alternative, a parametric clock (bias and drift per segment), needs no new concept but makes the parameter count grow with the arc.
3. **Visibility provider:** windows per satellite from Earth occlusion, antenna mask or boresight, a channel limit and satellite health, computed on the nominal trajectory (the analogue of `schedule.py` for ground stations).
4. **Dynamics fidelity:** secular J2 is too coarse for GNSS orbit determination. This needs the numeric segment with a gravity field, drag and SRP, and empirical accelerations (the random-acceleration impulses).

Considerations:
- **Scale.** About 100 satellites over many orbits is thousands of sources, and empirical accelerations every 15 minutes bring n to hundreds. Compressing each source to n×n then gets heavy. Plan: compress per satellite per orbit, and exploit that the rows at time t depend only on impulses before t (a banded structure).
- **Real data.** Almanacs cannot be downloaded in the sandbox, so presets are generic elements unless files are supplied.
- **Reduced-dynamic or kinematic POD** differ only in how many empirical accelerations are estimated, which is a setting.

### 6.2 Low thrust

Goal: knowledge during and after long thrust arcs, including how thrust errors (magnitude, pointing, noise) degrade it and how fast tracking recovers it.

```mermaid
flowchart LR
    TP["Thrust profile<br/>acceleration table from the designer"] --> A
    TP --> B
    subgraph A["Option A: Sims-Flanagan chain"]
        A1["Kepler segments joined by<br/>many small impulse boundaries"]
    end
    subgraph B["Option B: powered segment"]
        B1["Numeric segment with thrust acceleration<br/>and variational sensitivities"]
    end
    A --> PAR["Shared thrust parameters<br/>scale factor, pointing, correlated noise"]
    B --> PAR
    PAR --> ACC["Accumulator and analysis<br/>unchanged"]
```

- **Option A (first, cheap).** Approximate each thrust arc by many impulse boundaries (the Sims-Flanagan idea) between closed-form Kepler segments. This composes with the chain directly, stays fast and differentiable, and covers heliocentric transfers and flybys.
- **Option B (later, higher fidelity).** A powered numeric segment with the nominal acceleration from a table, for spirals and strongly perturbed arcs. Variational sensitivities, mass flow included in the nominal profile.
- **What it needs from the core:**
  - *Parameters shared across boundaries:* a thrust scale factor k with dv_i = k·dv_i,nominal, and common pointing angles, entering many impulses at once. The registry entry must say which boundaries a parameter touches.
  - *Correlated prior blocks:* time-correlated thrust error as a full covariance block over the per-interval accelerations (an exponentially correlated, Gauss-Markov-like prior), instead of independent impulses. This is decision 3 below.
  - *Differentiable boundary times,* so the gradient of knowledge with respect to thrust and tracking timing exists (thrust arcs usually cost tracking).
- **Scale.** A months-long arc with an acceleration per day is hundreds of parameters, the same banded-structure consideration as GNSS.
- **Interaction with latency:** how fast thrust errors are seen depends on the data delay, which the single cutoff rule already handles.

## 7. Decisions needed

1. **Numeric segments.** Decided: keep the cached variational sensitivities and chain them with the generic matrix product above (fast, computed once). A `jax.custom_jvp` rule for the numeric segment is a possible future addition, only if we want gradients of knowledge with respect to the design itself (manoeuvre values, waypoints, a low-thrust profile); it is not needed for flyby + manoeuvres, latency or GNSS.
2. **Patch epochs.** Decided: fixed at their nominal values, as today (simple, and the sphere-of-influence crossing is a model convention, not a physical event). Revisit only if a case with a very large encounter-time uncertainty shows a significant difference.
3. **Process noise.** Decided: keep independent discrete impulses (today's `accel_noise`) and build the registry so that a group of parameters can carry a full covariance block. The first use is a first-order Gauss-Markov (exponentially correlated random variable, ECRV) acceleration: one value per interval with prior covariance sigma^2 exp(-|t_i - t_j| / tau). A short tau gives today's independent impulses, a long tau a constant bias; the interval should be short compared with tau. Needed for low thrust and drag. Continuous noise with a spectral density as a segment property stays out until a case needs it.
4. **Where it lives.** Decided: the same repository, a new subpackage `gogo/core` with one module per concept (`trajectory`, `params`, `observables`, `sources`, `information`), then `analysis/`, `design/` and `reference/` (the oracle, never imported by the core). Dependencies point one way only. The legacy engine stays until parity holds and is then removed. API changes (an explicit trajectory in the settings, one source type, named result objects) are not decided and are taken separately.
5. **Latency semantics.** Decided: every source carries an arrival rule (default: streaming with `latency_s = 0`), set per tracking setting, link setting and event setting, and the knowledge at time t uses the observations that have arrived by t. The study function can add a common extra delay d on top (`latency_sweep`). An OD delivery cycle (a solution every N hours with a processing time, giving a stale sawtooth) is a possible later addition, as one more cutoff rule.
