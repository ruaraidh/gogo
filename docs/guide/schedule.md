# Visibility and schedule

## Passes

By default a pass is centred on the **meridian transit** of the nominal spacecraft at the station, repeated every
(sidereal) day. For a moving line of sight (Kepler) each transit is solved by fixed-point iteration, so the spacing is
23.90 h rather than the sidereal day.

- `pass_hours`: duration; `None` takes the whole visible arc above the mask.
- `offset_hours`: shift of the pass centre from the transit.
- `elevation_mask_deg`: the pass window is `requested ∩ visible`; if the spacecraft never clears the mask the pass
  is dropped. Numbering is by **nominal slot**, so `missing_passes=(5,)` always refers to the same pass whether or not
  others are invisible.
- `missing_passes`: lost passes (1-based).

## Earth orbiters

With `passes_per_orbit` the schedule follows the orbit phase instead of the transit: `orbit_phase_deg` is the mean
anomaly of the first pass of every orbit (0 = perigee, 180 = apogee), `slide_hours` lets a pass slide by up to that
much to the best visibility. With a mask, invisible passes are dropped. The slide rule is not a scheduler.

## Helpers

| Function (`gogo.schedule`, also via `gogo.scenario`) | Use |
|---|---|
| `transit_times`, `first_transit` | meridian transits of the nominal spacecraft |
| `pass_windows(scn, trk)` | list of (start, end) seconds |
| `link_windows(scn, lk)` | windows of an inter-body link |
| `visible_interval`, `visible_around` | rise/set above a mask |
| `elevation_deg(scn, station, t)` | elevation of the nominal spacecraft: check that an event or baseline is visible |
| `best_common_time(model, stations, tc, mask_deg)` | time near `tc` when the lowest elevation over the stations is highest: place baseline events |
| `all_windows` | every window of the scenario for plots and analysis |
| `epoch_for_first_transit(spacecraft, station, hours)` | choose the start epoch that puts the first transit at a given time |

The elevation model is a spherical Earth with local vertical and no refraction.
