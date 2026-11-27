# Manoeuvres, process noise, shared biases

All three add **parameters** to the same information problem. The parameter vector is
`p = [bodies (6N), manoeuvre dv (3M), shared-bias slots]`.

## Estimated manoeuvres: `Impulse`

Manoeuvres and random accelerations belong to the spacecraft: the `Impulse` elements between the arcs of its `Trajectory`, and `Trajectory(..., noise=...)`.

An impulsive manoeuvre `Impulse(name, at=days(10), dv_kms=..., axes=...)` (`axes`: equatorial or ecliptic) with an execution error: isotropic
`error_kms` per axis plus a gain error `gain_error` along the burn direction. The arc restarts with the velocity
change; the data after the burn must recover the error. A burn makes the knowledge jump up and then come back.

Example (cruise): before the burn 213 m, peak 1.2 km, back within 25% after 8 days, +13% at day 60.
Limit: pass windows follow the trajectory *without* manoeuvres.

## Random accelerations: `AccelNoise`

Unmodelled acceleration (SRP, outgassing, thruster leakage) as a piecewise-constant random acceleration per axis,
independent in each interval (`interval`, from `start` to `end`). Each interval is lumped into a velocity
change at the middle of the interval (exact for position at the end of the interval) and estimated: **three parameters per interval**, so keep
their number moderate (e.g. 1 nm/s² every 4 days: 660 m versus 175 m at day 60).

## Shared biases

`shared_range_bias_sigma_km`, `shared_doppler_bias_sigma_kms`, `shared_bias_every` on a `Pass`: see
[Biases](../principles/biases.md). The mode with extra parameters: range bias shared by all passes puts a floor of 10 m on the line of sight and
leaves the sky unchanged; a weekly shared bias gives LOS 4.5 m and sky +5%.

## Cost

One evolution, 3 stations, 60 days, 362 passes: see [Performance](../performance.md). Extra parameters cost little: with 51 parameters 22 ms, with 96 parameters 36 ms.

Examples: [Manoeuvres and process noise](../examples/manoeuvre_and_process_noise_demo.md), [Shared biases](../examples/nuisance_parameters_demo.md).
