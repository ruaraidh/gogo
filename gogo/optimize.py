"""Phase 4: schedule optimisation under a tracking-time budget.

Given candidate arcs (every pass the stations could track: the visible arc of each station and day) and a total
tracking time, choose how long to track in each arc and where inside it, to minimise the position knowledge at a
target epoch. The objective is the exact formal covariance of the engine and its gradient comes from autodiff, so
the problem is solved with a gradient-based constrained optimiser (SLSQP):

    variables  length_k in [0, L_k] [h] and start fraction s_k in [0, 1] of every candidate arc k (length L_k)
    window_k = [lo_k + s_k (L_k - length_k), that + length_k]        (always inside the visible arc)
    constraint sum_k length_k <= budget
    objective  log of the chosen knowledge metric at the target epoch

All the passes of an arc (range and Doppler) share its window. Pass weights and weight profiles stay as built by the
scenario (profiles are not supported: they refer to the whole window, which changes).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from . import analysis as an
from . import scenario as sc
from .core import analysis as A
from .scenario import DAY, HOUR


def candidate_scenario(scn: sc.Scenario, max_hours: float | None = None) -> sc.Scenario:
    """The scenario whose passes are the whole visible arcs (or `max_hours` around the transit at most): the candidates of the
    optimisation. Needs an elevation mask or a geometry that limits the arcs; without one every pass is the whole day."""
    return replace(scn, tracking=tuple(replace(t, pass_hours=max_hours) for t in scn.tracking))


def _sigma_function(model, passes, t, nq):
    """(a (K,), b (K,)) -> (5,) sigmas at t for the passes moved to the windows [a, b]."""
    return lambda a, b: A.sigma_at(model, A.with_windows(passes, a, b), t, nq)


def _objective(sigma_at, gid, lo, L, metric):
    G = lo.shape[0]

    def sigma_vec(x):
        length, s = x[:G] * HOUR, x[G:]
        a = lo + s * (L - length)
        return sigma_at(a[gid], (a + length)[gid])

    def f(x):
        return jnp.log(A.metric_value(sigma_vec(x), metric))

    return jax.jit(jax.value_and_grad(f)), jax.jit(sigma_vec)


@dataclass
class ScheduleOptimum:
    labels: list                  # PassLabel of every candidate arc (a, b: the arc)
    arcs: np.ndarray              # (G, 2) candidate arcs [s]
    length_h: np.ndarray          # (G,) optimised tracking time per arc [h]
    start_fraction: np.ndarray    # (G,)
    windows: np.ndarray           # (G, 2) optimised windows [s] (length 0: not tracked)
    budget_h: float
    t: float
    metric: str
    sigma: np.ndarray             # (5,) los, sky, R, T, N at the target epoch with the optimised schedule
    sigma_reference: np.ndarray   # (5,) with the reference allocation (equal share, centred)
    sigma_all: np.ndarray         # (5,) tracking the whole of every arc (no budget)
    sigma_nominal: np.ndarray     # (5,) with the nominal scenario's own passes
    success: bool
    iterations: int
    message: str = ""
    stations: list = field(default_factory=list)   # station index of every arc
    x: np.ndarray = None          # (2 G,) optimisation variables (lengths [h], start fractions): warm start for `x0`
    gid: np.ndarray = None        # (K,) arc of every engine pass of the candidate scenario

    def passes(self, candidates: sc.Scenario):
        """The `Sources` of the optimised schedule (the passes of `candidates`, with the optimised windows)."""
        g = jnp.asarray(self.gid)
        a, b = jnp.asarray(self.windows[:, 0])[g], jnp.asarray(self.windows[:, 1])[g]
        from .core.sources import compile_sources
        return A.with_windows(compile_sources(candidates)[0], a, b)

    @property
    def objective(self):
        return float(A.metric_value(self.sigma, self.metric))

    @property
    def objective_nominal(self):
        return float(A.metric_value(self.sigma_nominal, self.metric))

    @property
    def objective_reference(self):
        return float(A.metric_value(self.sigma_reference, self.metric))

    def hours_by_station(self):
        out = {}
        for st, h in zip(self.stations, self.length_h):
            out[st] = out.get(st, 0.0) + float(h)
        return out

    def table(self) -> str:
        """The optimised tracking time of every candidate arc."""
        lines = [self.summary(), " arc  station   arc start[d]   arc end[d]   tracked[h]   window start[d]"]
        for k, lab in enumerate(self.labels):
            w = self.windows[k]
            st = self.stations[k] if self.stations else ""
            lines.append(f"{k + 1:4d}  {str(st):>7}   {self.arcs[k, 0] / DAY:12.2f}   {self.arcs[k, 1] / DAY:10.2f}   {self.length_h[k]:10.2f}   "
                         + (f"{w[0] / DAY:15.2f}" if w[1] > w[0] else "      not tracked"))
        return "\n".join(lines)

    def plot(self):
        """The tracked fraction of every candidate arc, with the arcs and the optimised windows on the time axis."""
        import matplotlib.pyplot as plt
        from . import viz
        viz.apply_style()
        fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
        for k in range(len(self.labels)):
            a, b = self.arcs[k]
            ax.plot([a / DAY, b / DAY], [0, 0], color=viz.INK2, alpha=0.28, lw=6, solid_capstyle="butt")
            if self.windows[k, 1] > self.windows[k, 0]:
                ax.plot(self.windows[k] / DAY, [0, 0], color=viz.COLORS[0], lw=6, solid_capstyle="butt")
        ax.set_yticks([])
        ax.set_xlabel("days since epoch")
        ax.set_title("Optimised tracking windows (blue) inside the candidate arcs (grey)")
        return fig

    def summary(self) -> str:
        used = self.length_h.sum()
        return (f"{self.metric} at day {self.t / DAY:.1f}: optimised {self.objective:.4g} km, nominal schedule "
                f"{self.objective_nominal:.4g} km ({self.objective / self.objective_nominal - 1:+.1%}), equal share of the arcs "
                f"{self.objective_reference:.4g} km; budget {used:.1f} of "
                f"{self.budget_h:.1f} h over {int((self.length_h > 1e-3).sum())} of {int((self.arcs[:, 1] > self.arcs[:, 0]).sum())} arcs; by station "
                + ", ".join(f"{k}: {v:.1f} h" for k, v in sorted(self.hours_by_station().items())))


def optimize_schedule(scn: sc.Scenario, t: float | None = None, metric: str = "total", budget_hours: float | None = None,
                      candidates: sc.Scenario | None = None, max_hours_per_arc: float | None = None, nq: int = 3,
                      maxiter: int = 200, x0: np.ndarray | None = None, ftol: float = 1e-9) -> ScheduleOptimum:
    """Choose the tracking windows inside the candidate arcs that minimise the knowledge `metric` at epoch `t`.

    `scn` is the nominal scenario: its passes give the default budget (their total length) and the reference. The
    candidate arcs come from `candidates` (default `candidate_scenario(scn)`: the whole visible arc of every
    nominal pass). `max_hours_per_arc` caps the length in one arc. `nq`: quadrature nodes per segment (3 gives
    ~1e-6 relative accuracy, 2 ~4e-5; the default engine value 12 is only needed for validation). Data latency, manoeuvres and accelerations are part of the objective."""
    t = scn.t_end if t is None else t
    cand = candidate_scenario(scn) if candidates is None else candidates
    CA, model, passes, _, _ = an._setup(cand)
    if CA.has_profile(passes):
        raise ValueError("weight profiles and elevation weighting are not supported: they refer to the whole window")
    labels, gid = an.pass_labels(cand), an.pass_groups(cand)
    arcs = np.array([[lb.a, lb.b] for lb in labels], float)
    G = len(labels)
    keep = arcs[:, 0] < t
    arcs[:, 1] = np.maximum(arcs[:, 0], np.minimum(arcs[:, 1], t))      # arcs after the target epoch have length 0
    lo, L = jnp.asarray(arcs[:, 0]), jnp.asarray(arcs[:, 1] - arcs[:, 0])
    Lh = np.asarray(L) / HOUR
    if budget_hours is None:
        budget_hours = sum((b - a) for trk in scn.tracking for _, a, b in sc.numbered_windows(sc.body_scenario(scn, trk.body_index), trk)
                           if a < t) / HOUR
    cap = Lh * keep if max_hours_per_arc is None else np.minimum(Lh, max_hours_per_arc) * keep
    f, sig = _objective(_sigma_function(model, passes, t, nq), jnp.asarray(gid), lo, L, metric)

    def split(x):
        return np.asarray(x[:G]), np.asarray(x[G:])

    def feasible_length(budget):
        # equal share of the budget, capped by the arcs (water filling)
        share = np.zeros(G)
        free = cap > 0
        left = budget
        for _ in range(G):
            n = free.sum()
            if n == 0 or left <= 1e-12:
                break
            q = left / n
            give = np.minimum(q, cap - share) * free
            share += give
            left -= give.sum()
            free = free & (share < cap - 1e-12)
        return share

    ref_len = feasible_length(budget_hours)
    x_ref = np.concatenate([ref_len, np.full(G, 0.5)])
    x_start = x_ref if x0 is None else np.asarray(x0, float)

    calls = {"n": 0}

    def fun(x):
        v, g = f(jnp.asarray(x))
        calls["n"] += 1
        return float(v), np.asarray(g, float)

    cons = [{"type": "ineq", "fun": lambda x: budget_hours - x[:G].sum(),
             "jac": lambda x: np.concatenate([-np.ones(G), np.zeros(G)])}]
    bounds = [(0.0, c) for c in cap] + [(0.0, 1.0)] * G
    res = minimize(fun, x_start, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                   options=dict(maxiter=maxiter, ftol=ftol))
    x = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
    length, s = split(x)
    a = np.asarray(lo) + s * (np.asarray(L) - length * HOUR)
    windows = np.stack([a, a + length * HOUR], axis=1)
    x_all = np.concatenate([cap, np.full(G, 0.5)])
    _, nom_m, nom_p, _, _ = an._setup(scn)
    sig_nom = np.asarray(_sigma_function(nom_m, nom_p, t, nq)(nom_p.passes.a, nom_p.passes.b))
    st = [cand.tracking[lb.trk].station_index if lb.trk < len(cand.tracking) else -1 for lb in labels]
    return ScheduleOptimum(labels, arcs, length, s, windows, float(budget_hours), float(t), metric,
                           np.asarray(sig(jnp.asarray(x))), np.asarray(sig(jnp.asarray(x_ref))),
                           np.asarray(sig(jnp.asarray(x_all))), sig_nom, bool(res.success), int(res.nit), str(res.message), st, x, np.asarray(gid))
