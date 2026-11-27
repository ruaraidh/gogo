# gogo

**gogo** is a fast, differentiable tool (JAX, float64) for **covariance analysis of orbit determination
knowledge**. You describe a tracking schedule (passes of range and Doppler, discrete events such as delta-DOR
sessions) and the tool returns how the knowledge of the spacecraft state evolves, and how sensitive it is to the
schedule, the measurement accuracy and missing passes.

It does not process measurements. It answers planning questions:

- What position knowledge (radial / along-track / cross-track, line of sight / plane of sky) will we have at day 14?
- What do we lose if pass 7 is missed? Which pass is the most valuable? What is the chance of staying under a threshold if every pass is available with probability 0.9?
- Where should a pass be placed, how long should it be, and how should a fixed number of tracking hours be allocated?
- What is the effect of a manoeuvre, of unmodelled accelerations, of a range bias shared by all passes?

Because the whole computation is differentiable, gradients of the knowledge with respect to every pass start, end,
weight and bias prior come out exactly and cheaply, and the schedule optimiser uses them.

## What is in it

| Layer | Module | Role |
|---|---|---|
| Interface | `gogo.spec`, `gogo.units`, `gogo.results` | `Scenario`, `Trajectory`, `Pass`, ... with the studies as methods and named results |
| Scenario | `gogo.settings` (internal), `gogo.scenario`, `gogo.schedule`, `gogo.model` | the tables the interface lowers to, visibility, pass windows, knowledge evolution |
| Engine | `gogo.core` | JAX: sensitivities, per-pass information, square-root solve, gradients |
| Observables | `gogo.core.observables` | plugin registry: range, Doppler, delta-DOR, angles, inter-body link observables |
| Metrics | `gogo.metrics` | RTN, correlations, principal axes, Kepler-element covariance (input and output) |
| Analysis | `gogo.analysis` | dropouts, Monte Carlo, schedule gradients, noise scaling, window sweeps |
| Optimisation | `gogo.optimize` | tracking-time allocation under an hours budget |
| Reference | `gogo.reference` | slow, explicit solver and 50-digit arithmetic used only to validate the engine |
| Plots | `gogo.viz` | evolution figures with the project conventions |

## Where to start

1. [Quick start](quickstart.md): a scenario and its knowledge evolution in 20 lines.
2. [Core principles](principles/information.md): **read this before trusting any number**. It explains the
   continuous information model, the meaning of the weights, how per-pass biases are handled, and why the
   solution is computed in square-root form.
3. [Examples](examples/index.md): the eight notebooks with their figures, in reading order.

## Status

Delivered: cruise, heliocentric Kepler and geocentric Earth-orbit dynamics; range, Doppler, delta-DOR, angles and
inter-body observables; visibility and schedule models; dropout, gradient, sweep and optimisation tools;
several bodies; estimated manoeuvres, random accelerations and shared biases; patched-conic flybys of Venus, Earth and Mars with B-plane knowledge, amplification, a linearity check and onboard optical angles. 195 tests pass. The Earth orbiter has an optional secular J2. Noise presets (`Pass.preset`, `AccelNoise.preset`) give ground Earth-orbit and deep-space values to start from and override.
Not yet: proximity operations dynamics, coloured noise, light time and occultation.
See [Limits and roadmap](limits.md).
