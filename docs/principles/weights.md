# Weights

The **weight** $w$ of a measurement is its information rate: $w = 1/(\sigma^2\,\Delta t_\text{s})$. Everything that
changes how much a pass is worth is a change of weight. gogo has four layers, which multiply.

## 1. Base weight from the settings

`Pass` entries give a sigma per sample and a reference cadence:

| Setting | Meaning | Default |
|---|---|---|
| `range_sigma_km` | 1-sigma of one range sample | 1e-3 km (1 m) |
| `doppler_sigma_kms` | 1-sigma of one Doppler sample | 1e-7 km/s (0.1 mm/s) |
| `sample_s` | reference cadence | 60 s |

so $w_\text{range} = 1/(10^{-6}\,\text{km}^2 \cdot 60\,\text{s})$ and likewise for Doppler. The same weight applies to every pass of the entry unless a
profile or a missing-pass entry changes it.

## 2. Profile inside a pass (weight varying with time)

The amount and quality of data change during a pass: low elevation, weather, a ground-station handover. A pass
therefore carries a **profile** $f(t)$ given at $m$ uniformly spaced knots over its window, linear in between, and the
information rate is $w\,f(t)$.

- `weight_profile=(f_1, ..., f_m)` applies to all passes of the entry.
- `pass_profiles=((k, (f_1, ..., f_m)), ...)` overrides for pass number $k$ (1-based), e.g. a rainy pass.
- A constant weight is $f \equiv 1$, the default and the fastest case.
- The quadrature is split at the knots (12 nodes per segment), so kinks do not hurt accuracy; a hard step
  (weather) is a ramp between two knots: place knots where the step is, or use more knots.

!!! warning "A profile is still one pass"
    A dropout in the middle of a pass (profile goes to zero) is **not** the same as two shorter passes. There is
    still one bias for the whole pass, and the information is the one of the weight profile times the geometry.
    The test suite confirms the middle dropout keeps more information than splitting.

## 3. Elevation weighting

`elevation_weighting=True` multiplies the weight by $\sin^2(\text{elevation})$ of the nominal geometry,
normalised to a peak of 1 over the pass. It is a simple stand-in for a noise that grows at low elevation
(troposphere, multipath). It does not move the pass start or end (that is the job of `elevation_mask_deg`, see
[Visibility](../guide/schedule.md)).

## 4. Event weights

A discrete event has its own sigma (`Event.sigma`): $w_k = 1/\sigma^2$, with no cadence, because it is
one measurement. See [Observables](../guide/observables.md).

## What the weights mean physically

The notebook [Knowledge evolution](../examples/knowledge_evolution_demo.md) section 9 quantifies it for the
cruise case:

- The plane-of-sky information of a pass is carried by the **two ends**: it comes from the *change* of the
  geometry during the pass. The middle is 10 to 30 times less valuable. A dropout in the middle costs 2 to 3% right
  afterwards; losing the whole pass costs 14 to 27%.
- A $\sin^2(\text{el})$ roll-off costs ~15%, because it down-weights the ends.
- The noise exponent of the knowledge, $d\ln\sigma / d\ln\text{(sigma of measurements)}$, is 1.00 in the deep-space case: knowledge
  scales linearly with the measurement sigma, as it must when the prior is negligible.

## Gradients with respect to weights

`schedule_gradients` returns, for every pass, the derivative of the knowledge with respect to its weight and the
**elasticity** ($d\ln\sigma / d\ln w$), so you can say "a 10% better range sigma in pass 4 improves
the sky knowledge by x%". `sensitivities(..., )["prof"]` gives the gradient with respect to every profile knot: the value of weight at every point of
every pass.
