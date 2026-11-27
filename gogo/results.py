"""Named results of the studies: the numbers of a study with their labelled axes, a text `.table()` and a `.plot()` that returns the figure.

    scn.gradient()       -> Gradients      d metric / d (start, end, duration, shift, weight) of every pass, and its elasticity
    scn.noise_scaling()  -> NoiseScaling   the metric against a factor on the observation sigmas
    scn.window_sweep()   -> WindowSweep    the metric on a grid of pass duration x placement
    scn.cutoff(at)       -> DataCutoff     the knowledge evolution with all the data and with none after `at`

The classes only hold and show numbers: they are built from the arrays of `gogo.analysis` and equal them exactly (`tests/test_results.py`).
`gogo.analysis.DropoutStudy`, `gogo.optimize.ScheduleOptimum`, `gogo.scenario.Evolution` and the flyby results have the same two methods."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAY = 86400.0


def _figure(nrows: int = 1, ncols: int = 1, **kw):
    import matplotlib.pyplot as plt
    from . import viz
    viz.apply_style()
    return plt.subplots(nrows, ncols, constrained_layout=True, **kw)


def _sum_by(values, groups, n):
    out = np.zeros(n)
    np.add.at(out, np.asarray(groups, int), np.asarray(values, float))
    return out


@dataclass(frozen=True)
class Gradients:
    """Gradients of a knowledge metric at the epoch `at` [s] with respect to the pass table, by autodiff, for every engine pass (a window that
    carries range and Doppler is two engine passes: `groups[k]` is the index in `labels` of the window of engine pass k).

    `start`, `end`, `duration`, `shift` [metric unit per second], `weight` [per unit of weight] and `elasticity` (d ln metric / d ln weight, the
    share of the information of the pass); `event_weight` and `event_time` the same for the discrete events, or None."""
    metric: str
    at: float
    value: float
    labels: tuple
    groups: np.ndarray
    start: np.ndarray
    end: np.ndarray
    duration: np.ndarray
    shift: np.ndarray
    weight: np.ndarray
    elasticity: np.ndarray
    event_weight: np.ndarray | None = None
    event_time: np.ndarray | None = None

    @classmethod
    def from_study(cls, d: dict, metric: str, at: float) -> "Gradients":
        """From the dictionary of `gogo.analysis.schedule_gradients`."""
        return cls(metric, float(at), float(d["value"]), tuple(d["labels"]), np.asarray(d["groups"], int),
                   *(np.asarray(d[k], float) for k in ("start", "end", "duration", "shift", "weight", "elasticity")),
                   d.get("event_weight"), d.get("event_time"))

    def per_window(self, name: str = "elasticity") -> np.ndarray:
        """A field summed over the engine passes of each window (range and Doppler together), in the order of `labels`."""
        return _sum_by(getattr(self, name), self.groups, len(self.labels))

    def table(self) -> str:
        e, w, d, s = (self.per_window(k) for k in ("elasticity", "weight", "duration", "shift"))
        lines = [f"metric: {self.metric} = {self.value:.4g} km at day {self.at / DAY:.2f}",
                 " pass   start[d]   elasticity   d/dweight [km]   d/dduration [km/h]   d/dshift [km/h]"]
        for k, lab in enumerate(self.labels):
            lines.append(f"{str(lab):>5}   {getattr(lab, 'a', 0.0) / DAY:8.2f}   {e[k]:10.3f}   {w[k]:14.3g}   {d[k] * 3600:18.3g}   {s[k] * 3600:15.3g}")
        return "\n".join(lines)

    def plot(self):
        """Bars: the elasticity of the metric to the weight of every window (negative: more data lowers the metric) and its gradient with
        respect to the duration."""
        from . import viz
        fig, ax = _figure(1, 2, figsize=(11, 4))
        x = np.arange(len(self.labels))
        names = [str(lab) for lab in self.labels]
        for a, y, ttl, yl in ((ax[0], self.per_window("elasticity"), "Elasticity to the weight of each pass", "d ln metric / d ln weight"),
                               (ax[1], self.per_window("duration") * 3600.0, "Gradient with respect to the duration", f"d {self.metric} / d duration [km/h]")):
            a.bar(x, y, color=viz.COLORS[0])
            a.set_xticks(x, names, rotation=90)
            a.set_title(ttl)
            a.set_ylabel(yl)
            a.axhline(0, color=viz.INK2, lw=0.8)
        return fig


@dataclass(frozen=True)
class NoiseScaling:
    """The metric when the observation sigmas are multiplied by each factor of `scales`; `exponent` is d ln metric / d ln scale at each factor
    (about 1 where the knowledge is limited by the noise, less where a prior or a bias limits it)."""
    metric: str
    at: float
    scales: np.ndarray
    values: np.ndarray
    exponent: np.ndarray

    @classmethod
    def from_study(cls, out, scales, metric: str, at: float) -> "NoiseScaling":
        """From the `(values, exponent)` of `gogo.analysis.noise_scaling`."""
        v, g = out
        return cls(metric, float(at), np.asarray(scales, float), np.asarray(v, float), np.asarray(g, float))

    def table(self) -> str:
        lines = [f"metric: {self.metric} at day {self.at / DAY:.2f}", " scale   metric [km]   exponent"]
        lines += [f"{s:6.3g}   {v:11.4g}   {g:8.3f}" for s, v, g in zip(self.scales, self.values, self.exponent)]
        return "\n".join(lines)

    def plot(self):
        from . import viz
        fig, ax = _figure(figsize=(6, 4))
        ax.plot(self.scales, self.values, "o-", color=viz.COLORS[0], lw=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("factor on the observation sigmas")
        ax.set_ylabel(f"{self.metric} [km]")
        ax.set_title("Knowledge against the observation accuracy")
        return fig


@dataclass(frozen=True)
class WindowSweep:
    """The metric on a grid of pass duration [h] x placement [h] (shift of the pass centre from its nominal time), for every pass at once and
    clipped to visibility: `values[i, j]` at `durations_h[i]`, `shifts_h[j]`."""
    metric: str
    at: float
    durations_h: np.ndarray
    shifts_h: np.ndarray
    values: np.ndarray

    @classmethod
    def from_study(cls, values, durations_h, shifts_h, metric: str, at: float) -> "WindowSweep":
        return cls(metric, float(at), np.asarray(durations_h, float), np.asarray(shifts_h, float), np.asarray(values, float))

    def best(self) -> tuple:
        """(duration [h], shift [h], metric) of the best cell of the grid."""
        i, j = np.unravel_index(int(np.nanargmin(self.values)), self.values.shape)
        return float(self.durations_h[i]), float(self.shifts_h[j]), float(self.values[i, j])

    def table(self) -> str:
        head = "duration[h] \\ shift[h]  " + "".join(f"{s:9.3g}" for s in self.shifts_h)
        lines = [f"metric: {self.metric} [km] at day {self.at / DAY:.2f}", head]
        lines += [f"{d:21.3g}  " + "".join(f"{v:9.4g}" for v in row) for d, row in zip(self.durations_h, self.values)]
        d, s, v = self.best()
        lines.append(f"best: duration {d:g} h, shift {s:g} h, {v:.4g} km")
        return "\n".join(lines)

    def plot(self):
        fig, ax = _figure(figsize=(7, 4.5))
        im = ax.pcolormesh(self.shifts_h, self.durations_h, self.values, shading="nearest", cmap="viridis_r")
        fig.colorbar(im, ax=ax, label=f"{self.metric} [km]")
        d, s, _ = self.best()
        ax.plot([s], [d], "o", ms=7, mfc="none", mec="white", mew=1.6)
        ax.set_xlabel("placement: shift of the pass centre [h]")
        ax.set_ylabel("pass duration [h]")
        ax.set_title("Knowledge against duration and placement")
        ax.grid(False)
        return fig


@dataclass(frozen=True)
class DataCutoff:
    """The knowledge evolution with all the data (`with_data`) next to the evolution when the data stop at `at` [s] (`without_data`; the state
    keeps being propagated, with its random accelerations and manoeuvre errors, but nothing is measured). Both are `Evolution` objects on the
    same scenario; before `at` they are the same curve."""
    at: float
    with_data: object
    without_data: object

    def loss(self, t=None):
        """Ratio of the position knowledge without and with the data (total RSS of the radial, along and cross-track sigmas) at the times `t` [s]
        (default: the end of the scenario): the factor by which the cut-off degrades the knowledge."""
        t = self.with_data.t[-1] if t is None else t
        a, b = (np.linalg.norm(e.sigma_rtn, axis=1) for e in (self.with_data, self.without_data))
        return np.interp(t, self.without_data.t, b) / np.interp(t, self.with_data.t, a)

    def table(self) -> str:
        e0, e1 = self.with_data, self.without_data
        days = np.unique(np.round(np.linspace(self.at / DAY, e0.t[-1] / DAY, 6), 2))
        lines = [f"data stop at day {self.at / DAY:g}", " day     with data [km]   without data [km]   ratio   (total position RSS)"]
        for d in days:
            a, b = (float(np.interp(d * DAY, e.t, np.linalg.norm(e.sigma_rtn, axis=1))) for e in (e0, e1))
            lines.append(f"{d:5.2f}   {a:14.4g}   {b:17.4g}   {b / a:6.2f}")
        return "\n".join(lines)

    def plot(self, title: str | None = None):
        """Both curves (plane of the sky and line of sight) with a vertical line at the cut-off; the curve without data keeps the plot conventions
        (solid, light where there are no passes)."""
        from . import viz
        viz.apply_style()
        return viz.evolution_figure([self.with_data, self.without_data], title or "Knowledge evolution: effect of a data cut-off", cutoff=self.at)
