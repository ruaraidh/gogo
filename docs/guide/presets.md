# Noise presets

The noise of a scenario (measurement accuracy, biases, dynamic noise) is the part of a study that depends most on
the real station and the real spacecraft, and the part that is easiest to get wrong by leaving a default in place.
A **preset** is a named bundle of these values. You start from it and override what you know better.

```python
from gogo import Scenario, Trajectory, Pass, AccelNoise
from gogo.units import hours, minutes

trk = Pass.preset("ground_earth_orbit", name="tracking", observable="doppler+range", station="madrid",   # the noise values of the preset ...
                  passes_per_orbit=2, length=minutes(5), slide=hours(6), elevation_mask_deg=10.0)        # ... plus what the preset does not decide
floor = AccelNoise.preset("earth_orbit")                                                                # a floor of dynamic noise
# Trajectory(..., noise=floor) and Scenario(..., sources=(trk,)): the noise of a spacecraft belongs to its trajectory
```

**Every keyword overrides the preset**, for tracking and for dynamic noise alike:

```python
who = dict(name="tracking", observable="doppler+range", station="madrid", length=minutes(5))        # what no preset decides
better = Pass.preset("ground_earth_orbit", **who, range_sigma_km=1e-3, doppler_sigma_kms=1e-7)
no_bias = Pass.preset("ground_earth_orbit", **who, range_bias_sigma_km=None)                         # None drops a bias
rough = AccelNoise.preset("earth_orbit", sigma_kms2=1e-12, interval=hours(24))
```

`gogo.settings.preset_names()` lists the presets with their descriptions; `TRACKING_PRESETS` and `ACCEL_NOISE_PRESETS` hold
the values (a dictionary of the fields, and the description). An unknown name raises an error that lists the names.

## The presets

**Tracking** (`Pass.preset`)

| Preset | Range | Doppler | Range bias | Doppler bias | For |
|---|---|---|---|---|---|
| `ground_earth_orbit` | 5 m per 60 s | 1 mm/s per 60 s | 5 m per pass | 0.1 µm/s (essentially none) | a ground station tracking an Earth orbiter |
| `deep_space` | 1 m per 60 s | 0.1 mm/s per 60 s | none | 0.1 mm/s per pass | deep-space tracking (heliocentric cruise, flybys) |

**Dynamic noise** (`AccelNoise.preset`): a random acceleration per axis, independent in every interval and
estimated together with the orbit. It stands for everything the model does not contain (solar radiation pressure, drag,
residual gravity, thruster leakage) and sets a floor under the knowledge that no amount of tracking removes.

| Preset | Acceleration (per axis) | Renewed every | For |
|---|---|---|---|
| `earth_orbit` | 0.1 nm/s² (`1e-13` km/s²) | 48 h | Earth orbiters |
| `deep_space` | 1 nm/s² (`1e-12` km/s²) | 48 h | heliocentric arcs |

!!! warning "Placeholders"
    The values are of the right order of magnitude, not measurements. Replace them by those of your station and
    spacecraft before drawing conclusions. A new preset is one entry in the dictionaries of `gogo/settings.py`.

## Required values and presets

The noise of a tracking entry (`range_sigma_km`, `doppler_sigma_kms`, `sample_s`) and of a random acceleration (`sigma_kms2`,
`interval_hours`) has no default: give the values or take them from a preset. What a preset does not decide (`station`, `body`,
`pass_hours`) is still required. The bias options keep plain defaults: **no range bias and a Doppler bias of 0.1 µm/s** (very
small, but the parameter exists, so it can be raised, or removed with `None`). A scenario has **no** dynamic noise unless you
add it (`Trajectory(..., noise=...)`). Use a preset whenever the kind of mission is known.

## What the answer depends on: overriding one value at a time

The Earth-orbiter example ([Earth orbiter](../examples/earth_orbiter_demo.md), section 7) overrides one value of the
presets at a time. Knowledge at day 14 (1σ; perigee 6 and apogee 17 Earth radii, nine 5-minute passes):

| Case | a [m] | radial [m] | along [m] | cross [m] |
|---|---|---|---|---|
| the presets as they are | 1.19 | 16.4 | 43.5 | 301 |
| better station: range 1 m, Doppler 0.1 mm/s | 1.05 | 4.0 | 14.1 | 53 |
| poorer station: range 20 m, Doppler 5 mm/s | 1.50 | 58.8 | 92.0 | 1067 |
| no range bias | 1.01 | 13.3 | 24.0 | 241 |
| Doppler bias 1 mm/s per pass | 1.24 | 30.8 | 50.4 | 556 |
| no dynamic noise | 0.26 | 15.8 | 42.1 | 294 |
| dynamic noise 10 times larger (1 nm/s²) | 7.41 | 21.4 | 62.4 | 412 |
| dynamic noise renewed every 12 h | 0.82 | 16.0 | 42.5 | 296 |
| `deep_space` tracking preset instead | 0.80 | 4.0 | 10.7 | 79 |

Two things to read from it. The **semi-major axis follows the dynamic noise**, hardly the tracking quality
(0.26 m without it, 7.4 m with ten times more, 1.05 to 1.50 m for much better or worse tracking). The **cross-track
position follows the tracking quality** (53 m to 1067 m) and hardly the dynamic noise. So which number matters depends
on the question, which is the reason to look at the overrides and not only at the preset.

The same overrides work in every example: for instance the flyby notebook replaces the Doppler sigma and bias of the
`deep_space` preset to study a weak radio link:

```python
poor = Pass.preset("deep_space", name="tracking", observable="doppler", station="madrid", length=hours(2),
                   doppler_sigma_kms=1e-6, doppler_bias_sigma_kms=1e-6)
```
