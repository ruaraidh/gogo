# Plot conventions

`gogo.viz` implements the project conventions for knowledge-evolution plots:

- sampled at the **start and end of every pass** (plus a regular grid, `grid_hours`, default 2 h);
- **solid, full colour during passes**, and the *same colour, lighter, solid* (not dashed) between passes;
- events drawn as diamonds with the jump in full colour; missing passes can be shaded.

| Function | Output |
|---|---|
| `viz.apply_style()` | the figure style |
| `viz.plot_evolution(ax, ev, "sky"/"los"/..., color)` | one quantity of an `Evolution` |
| `viz.evolution_figure([ev1, ev2], title, ylim_sky, shade_missing)` | LOS and sky panels for several scenarios |
| `viz.geometry_figure(scn, trk_index, show_days)` | elevation and pass geometry |
