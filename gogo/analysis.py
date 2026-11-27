"""Scenario-level Phase 3 analysis: lost-pass studies, schedule gradients, noise scaling and window sweeps.

Thin layer over `gogo.core.analysis` that knows which engine passes belong to which scenario pass (range and
Doppler of one window are lost together)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import scenario as sc
from .core import analysis as A
from .scenario import DAY, HOUR


@dataclass
class PassLabel:
    trk: int            # index into Scenario.tracking
    number: int         # pass (slot) number, as in `missing_passes`
    a: float            # start [s]
    b: float            # end [s]

    def __str__(self):
        return f"{self.number}" if self.trk == 0 else f"{self.trk}.{self.number}"


def pass_labels(scn: sc.Scenario):
    """One label per scenario pass, in the order of the engine passes (`passes_from_scenario`)."""
    labs = [PassLabel(i, k, a, b) for i, trk in enumerate(scn.tracking)
            for k, a, b in sc.numbered_windows(sc.body_scenario(scn, trk.body_index), trk)]
    n = len(scn.tracking)
    return labs + [PassLabel(n + i, k, a, b) for i, lk in enumerate(scn.links) for k, a, b in sc.link_windows(scn, lk)]


def pass_groups(scn: sc.Scenario):
    """(K,) group index of every engine pass: the passes of one window (range and/or Doppler) share a group."""
    groups = []
    n = len(scn.tracking)
    for g, lab in enumerate(pass_labels(scn)):
        if lab.trk < n:
            trk = scn.tracking[lab.trk]
            groups += [g] * (int(trk.track_doppler) + int(trk.track_range))
        else:
            lk = scn.links[lab.trk - n]
            groups += [g] * sum(x is not None for x in (lk.range_sigma_km, lk.rate_sigma_kms, lk.angle_sigma_rad))
    return np.array(groups, int)


def _setup(scn):
    """(analysis module, model, `Sources`, groups, labels)."""
    from .core.compile import compile_model
    model, src = compile_model(scn)
    return A, model, src, pass_groups(scn), pass_labels(scn)


@dataclass
class DropoutStudy:
    labels: list
    t: float
    metric: str
    baseline: np.ndarray                  # (5,) los, sky, R, T, N
    single: np.ndarray                    # (G, 5) with pass k lost
    pairs: np.ndarray                     # (C, 2) pass indices
    pair_sigma: np.ndarray                # (C, 5)
    marginal: np.ndarray                  # (G,) d metric / d weight of pass k
    ranking: dict                         # order, cost, baseline of `rank_passes`
    greedy: dict
    mc: dict | None = None                # Bernoulli Monte Carlo samples
    mc_summary: dict | None = None
    p_available: float | None = None

    def cost(self, sigma):
        """Relative increase of the metric of `sigma` (..., 5) over the baseline."""
        return np.asarray(A.metric_value(np.asarray(sigma), self.metric)) / float(A.metric_value(self.baseline, self.metric)) - 1.0

    def pair_matrix(self):
        """(G, G) cost of losing both passes i and j (the diagonal: losing one)."""
        G = len(self.labels)
        M = np.zeros((G, G))
        M[np.arange(G), np.arange(G)] = self.cost(self.single)
        c = self.cost(self.pair_sigma)
        for (i, j), v in zip(self.pairs, c):
            M[i, j] = M[j, i] = v
        return M

    def plot(self):
        """Two panels: the cost of losing each pass (in the order of the ranking) and the cost of losing each pair."""
        import matplotlib.pyplot as plt
        from . import viz
        viz.apply_style()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        order = list(self.ranking["order"])
        ax[0].bar(range(len(order)), [100 * self.ranking["cost"][k] for k in order], color=viz.COLORS[0])
        ax[0].set_xticks(range(len(order)), [str(self.labels[k]) for k in order], rotation=90)
        ax[0].set_ylabel(f"increase of {self.metric} if lost [%]")
        ax[0].set_title("Cost of losing one pass")
        im = ax[1].imshow(100 * self.pair_matrix(), cmap="viridis_r", origin="lower")
        fig.colorbar(im, ax=ax[1], label="increase [%]")
        ax[1].set_title("Cost of losing two passes (diagonal: one)")
        ax[1].set_xlabel("pass")
        ax[1].grid(False)
        return fig

    def table(self):
        lines = [f"metric: {self.metric}, baseline {float(A.metric_value(self.baseline, self.metric)):.4g} km at day {self.t / DAY:.2f}",
                 " rank  pass   start[d]  cost of losing it   marginal d/dweight"]
        for r, k in enumerate(self.ranking["order"], 1):
            lines.append(f"{r:5d}  {str(self.labels[k]):>4}   {self.labels[k].a / DAY:8.2f}   {self.ranking['cost'][k] * 100:12.1f} %   {self.marginal[k]:14.3g}")
        if self.mc_summary:
            s = self.mc_summary
            q = "  ".join(f"p{int(round(k * 100))} {v:.4g}" for k, v in s["quantiles"].items())
            lines.append(f"Monte Carlo ({s['n']} draws, each pass available with p = {self.p_available:g}): mean {s['mean']:.4g}, {q} km"
                         + (f", P(> threshold) = {s['p_exceed']:.3g}" if "p_exceed" in s else ""))
        return "\n".join(lines)


def dropout_study(scn: sc.Scenario, t: float | None = None, metric: str = "total", p_available: float | None = 0.9,
                  mc_n: int = 100_000, seed: int = 0, threshold: float | None = None) -> DropoutStudy:
    """Missing-pass analysis at time `t` (default: the end of the scenario): every single and double dropout, the
    ranking and marginal value of the passes, a greedy order of importance and (with `p_available`) a Bernoulli
    Monte Carlo in which every pass is available independently with that probability. Data latency and the arrival rule are part of "available at t"."""
    A, model, passes, groups, labels = _setup(scn)
    t = scn.t_end if t is None else t
    prep = A.prepare(model, passes, t, groups)                      # the expensive part, once
    _, single, base = A.enumerate_dropouts(model, passes, 1, t, groups, prep=prep)
    pairs, psig, _ = A.enumerate_dropouts(model, passes, 2, t, groups, prep=prep)
    study = DropoutStudy(labels, t, metric, base, single, pairs, psig, A.marginal_values(model, passes, t, groups, metric, prep=prep),
                         A.rank_passes(model, passes, t, groups, metric, prep=prep),
                         A.greedy_selection(model, passes, t, groups, metric, prep=prep))
    if p_available is not None and mc_n:
        study.mc = A.monte_carlo_dropout(model, passes, p_available, mc_n, t, groups, seed, prep=prep)
        study.mc_summary = A.summarize(study.mc, metric, threshold=threshold)
        study.p_available = p_available
    return study


def schedule_gradients(scn: sc.Scenario, t: float | None = None, metric: str = "total"):
    """Gradients of the knowledge at t with respect to every pass's start, end, duration, shift and weight (per
    engine pass) and the elasticity to its information; see `core.analysis.schedule_gradients`. Adds `labels`
    and `groups` so that range and Doppler of a window can be summed."""
    A, model, passes, groups, labels = _setup(scn)
    out = A.schedule_gradients(model, passes, scn.t_end if t is None else t, metric)
    out.update(labels=labels, groups=groups)
    return out


def noise_scaling(scn: sc.Scenario, scales, t: float | None = None, metric: str = "total", scale_bias: bool = False):
    """(metric, exponent) for observation sigmas multiplied by each s in `scales`; exponent = d ln metric / d ln s."""
    A, model, passes, _, _ = _setup(scn)
    return A.noise_scaling(model, passes, scales, scn.t_end if t is None else t, metric, scale_bias)


def window_sweep(scn: sc.Scenario, durations_h, shifts_h, t: float | None = None, metric: str = "total"):
    """Knowledge metric on a grid of pass duration x placement (shift of the pass centre from its nominal time, hours),
    for every pass of the scenario at once, clipped to visibility. Returns an array (len(durations), len(shifts)).
    Needs constant weights inside the passes (no weight profile or elevation weighting)."""
    A, model, passes, _, _ = _setup(scn)
    c, lo, hi = [], [], []
    for trk in scn.tracking:
        reps = int(trk.track_doppler) + int(trk.track_range)
        geo = {k: (cc, l, h) for k, cc, l, h in sc.pass_geometry(scn, trk)}
        for number, a, b in sc.numbered_windows(scn, trk):          # same passes, same order as the engine's
            cc, l, h = geo.get(number, (0.5 * (a + b), a, b))
            c += [cc] * reps
            lo += [l] * reps
            hi += [h] * reps
    return A.window_sweep(model, passes, c, lo, hi, np.asarray(durations_h) * HOUR, np.asarray(shifts_h) * HOUR,
                          scn.t_end if t is None else t, metric)
