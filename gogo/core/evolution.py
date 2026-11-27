"""Knowledge evolution of a scenario with the core engine: `gogo.scenario.evolution(scn, engine="core")` calls this."""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from .compile import compile_model
from .information import evolution as _evolution
from .sources import Sources, max_concurrent


def sample_times(src, windows, event_epochs, t_end: float, grid_hours: float):
    """Evaluation times: the regular grid, the start and end of every pass, every event epoch (and one second before it), and, when data
    arrive late, the arrival times too (the knowledge only changes when something arrives)."""
    from ..scenario import sample_times as _sample
    p, ev = src.passes, src.events
    late = np.asarray(p.latency) != 0
    wins = list(windows) + [(float(a + L), float(b + L)) for a, b, L in
                            zip(np.asarray(p.a)[late], np.asarray(p.b)[late], np.asarray(p.latency)[late])]
    ev_t = list(event_epochs)
    if ev is not None:
        ev_t += [float(t + L) for t, L in zip(np.asarray(ev.t), np.asarray(ev.latency)) if L]
    return _sample(wins, t_end, grid_hours * 3600.0, ev_t)


def reported(model, P, x):
    """Covariances (..., 6 N, 6 N) and states (..., 6 N) in the axes results are reported in. A heliocentric model in ICRF axes (step G1b) reports
    in heliocentric ecliptic axes, as before the move; other models report in their own axes."""
    g = model.geometry
    if g.kind != "kepler" or g.axes != "icrf":
        return P, x
    import numpy as np
    from .dynamics import ecliptic_from_equatorial
    M = np.asarray(ecliptic_from_equatorial(g.eps))                         # r_ecl = M r_icrf
    B = np.kron(np.eye(np.shape(x)[-1] // 3), M)
    return B @ np.asarray(P) @ B.T, np.asarray(x) @ B.T


def evolution(scn, grid_hours: float = 2.0, label: str = "", covariance: bool = False):
    """`gogo.scenario.Evolution` computed by the core: the same container as the legacy engine, the same sampling (grid, pass edges,
    events) plus the arrival times of delayed data."""
    from ..scenario import Evolution, all_windows, build_events, model_mu
    wins, evs = all_windows(scn), build_events(scn)
    model, src = compile_model(scn, evs)
    ev_t = [e.t for e in evs]
    k = _evolution(model, src, sample_times(src, wins, ev_t, scn.t_end, grid_hours))
    out = Evolution(k.t, k.sigma_los, k.sigma_sky, wins, label, ev_t, k.sigma_rtn)
    if covariance:
        out.P, out.x_nom = reported(model, k.P, k.x_nom)
        out.mu, out.names = model_mu(scn), scn.body_names
    return out


def cut_sources(src, t0: float):
    """The sources with no measurement after `t0`: passes are clipped to t0 and those after it get zero weight (zero length), events after it get
    zero weight. The tables keep their sizes, so a cut-off reuses the compiled computation of the full data."""
    p = src.passes
    live = p.a < t0
    p2 = p._replace(b=jnp.maximum(jnp.minimum(p.b, t0), p.a), w=jnp.where(live, p.w, 0.0))
    ev = src.events
    if ev is not None:
        ev = ev._replace(w=jnp.where(ev.t <= t0, ev.w, 0.0))
    return Sources(p2, ev)


def evolutions(scn, grid_hours: float = 2.0, cuts=(), labels=None, covariance: bool = False):
    """[`Evolution` with all the data] + [one `Evolution` per time of `cuts` [s], with no data after it], from ONE compilation: the model, the
    sampling times and the sizes of the tables are shared (the cut-off times are added to the sampling times), so the cut-offs cost the
    arithmetic and not another compilation of the computation. `labels`: one per curve."""
    from ..scenario import Evolution, all_windows, build_events, model_mu
    wins, evs = all_windows(scn), build_events(scn)
    model, src = compile_model(scn, evs)
    ev_t = [e.t for e in evs]
    t = np.sort(np.concatenate([sample_times(src, wins, ev_t, scn.t_end, grid_hours), np.asarray(list(cuts), float)]))
    active = max_concurrent(src.passes)
    out = []
    for k, t0 in enumerate([None, *cuts]):
        k_ = _evolution(model, src if t0 is None else cut_sources(src, t0), t, max_active=active)
        w = wins if t0 is None else [(a, min(b, t0)) for a, b in wins if a < t0]
        e = ev_t if t0 is None else [x for x in ev_t if x <= t0]
        label = "" if labels is None else labels[k]
        o = Evolution(k_.t, k_.sigma_los, k_.sigma_sky, w, label, e, k_.sigma_rtn)
        if covariance:
            o.P, o.x_nom = reported(model, k_.P, k_.x_nom)
            o.mu, o.names = model_mu(scn), scn.body_names
        out.append(o)
    return out
