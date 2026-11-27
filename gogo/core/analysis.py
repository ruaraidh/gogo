"""What-if analyses on the core engine: lost passes, ranking, greedy selection, Monte Carlo, schedule gradients, noise scaling, window sweeps.

Everything is evaluated at one epoch `t` from the data that have arrived by then (the arrival rule of `core/sources.py`, latency included).
A pass that has fully arrived is an independent block of information, compressed once into an (n, n) square-root factor `R_k`; a pass is
dropped by scaling its factor by sqrt(mask), and a scenario is one QR of a small stack. Thousands of them are one `vmap`. A mask can be
fractional: a weight in [0, 1] on the pass, so the knowledge is differentiable with respect to it.

"Pass" here means a *group* of engine passes: range and Doppler of one window are two engine passes that are lost together (`groups` maps
every engine pass to its group). The functions take the model and the `Sources` of the core.
"""
from __future__ import annotations

from functools import partial
from itertools import combinations
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from .information import (NQ, _covariance_from_rows, _events_masked, _safe_sqrt, event_rows, nominal_states, pass_rows, rtn_axes, sigmas,
                          state_covariance)
from .sources import Sources, available_end


METRICS = ("los", "sky", "radial", "along", "cross", "total")


def metric_value(sig, metric: str):
    """Scalar knowledge from the last axis (5,) = (los, sky, R, T, N): 'total' is sqrt(R^2 + T^2 + N^2)."""
    if metric == "total":
        return jnp.sqrt(sig[..., 2] ** 2 + sig[..., 3] ** 2 + sig[..., 4] ** 2)
    return sig[..., METRICS.index(metric)]


def _groups(passes, groups):
    g = np.arange(passes.a.shape[0]) if groups is None else np.asarray(groups, int)
    return jnp.asarray(g), int(g.max()) + 1


class Prep(NamedTuple):
    """The expensive, mask-independent pieces at one epoch: compressed factors of every pass, event rows, the map from
    the parameters to the position at t and the line-of-sight and RTN axes."""
    R: jnp.ndarray        # (K, n, n) square-root factor of every pass (data up to its end)
    done: jnp.ndarray     # (K,) 1 if the pass is complete by t
    ev: jnp.ndarray       # (E M, n) rows of the events up to t
    J: jnp.ndarray        # (3, n) position at t per normalised parameter
    u: jnp.ndarray        # (3,) line of sight
    A: jnp.ndarray        # (3, 3) rows R, T, N
    groups: jnp.ndarray   # (K,) group of every engine pass


def dropout_combinations(G: int, order: int):
    """(C, order) index array of every set of `order` lost passes out of G."""
    return np.array(list(combinations(range(G), order)), int).reshape(-1, order)


def masks_from_combinations(G: int, combos):
    m = np.ones((len(combos), G))
    for i, c in enumerate(combos):
        m[i, list(c)] = 0.0
    return m


def summarize(mc, metric: str = "total", quantiles=(0.5, 0.9, 0.95, 0.99), threshold=None):
    """Statistics of a Monte Carlo result for one metric: mean, std, quantiles, P(metric > threshold)."""
    v = np.asarray(metric_value(jnp.asarray(mc["sigma"]), metric))
    out = {"mean": float(v.mean()), "std": float(v.std()), "n": len(v),
           "quantiles": {q: float(np.quantile(v, q)) for q in quantiles}, "kept_mean": float(mc["kept"].mean())}
    if threshold is not None:
        out["p_exceed"] = float((v > threshold).mean())
    return out

__all__ = ["METRICS", "metric_value", "summarize", "prepare", "knowledge_for_masks", "enumerate_dropouts", "marginal_values", "rank_passes",
           "greedy_selection", "monte_carlo_dropout", "schedule_gradients", "noise_scaling", "window_sweep", "sigma_at", "with_windows",
           "has_profile", "dropout_combinations", "masks_from_combinations"]


def sigma_at(model, src: Sources, t, nq: int = NQ):
    """(5,) = (sigma_los, sigma_sky, sigma_R, sigma_T, sigma_N) [km] of the first body at time t from the data that have arrived by t."""
    return _sigma_at(model, src, jnp.asarray(t, float), nq)


@partial(jax.jit, static_argnames=("nq",))
def _sigma_at(model, src, t, nq):
    P = state_covariance(model, src, t, nq)
    x = model.trajectory.at(model.trajectory.arcs(), t)[0]
    return jnp.stack(sigmas(model, P[:3, :3], x, t))


def with_windows(src: Sources, a, b) -> Sources:
    """The sources with the passes moved to the windows [a, b] (K,)."""
    return src._replace(passes=src.passes._replace(a=a, b=b))


def has_profile(src: Sources) -> bool:
    """True when some pass has a weight profile (elevation weighting): its profile refers to the original window."""
    return bool(np.any(np.asarray(src.passes.prof) != 1.0))


@partial(jax.jit, static_argnames=("nq",))
def _prepare(model, src, t, groups, nq):
    n, tr = model.n, model.trajectory
    arcs = tr.arcs()
    p = src.passes
    R = jax.vmap(lambda A: jnp.linalg.qr(A, mode="reduced")[1])(pass_rows(model, arcs, p, p.b, nq))
    ev = jnp.zeros((0, n)) if src.events is None else _events_masked(event_rows(model, arcs, src.events), src.events, t)
    x, G = tr.sensitivity(arcs, t)
    d = x[:3] - model.geometry.earth_centre(t)[0]
    return Prep(R, (available_end(p, t) >= p.b).astype(float), ev, G[:3], d / jnp.linalg.norm(d), rtn_axes(x), groups)


def prepare(model, src: Sources, t=None, groups=None, nq: int = NQ) -> Prep:
    """The mask-independent pieces at epoch t (default: the end of the last pass): compressed factors of every pass, the event rows, the map
    from the parameters to the position at t and the line-of-sight and RTN axes. Pass the result as `prep=` to run many studies."""
    g, _ = _groups(src.passes, groups)
    return _prepare(model, src, jnp.max(src.passes.b) if t is None else t, g, nq)


def _one(prep: Prep):
    """Closure mask (G,) -> (los, sky, R, T, N) at t."""
    n = prep.J.shape[1]
    eye = jnp.eye(n)

    def one(mask):
        w = _safe_sqrt(mask[prep.groups]) * prep.done
        rows = jnp.concatenate([eye, (w[:, None, None] * prep.R).reshape(-1, n), prep.ev], axis=0)
        P = prep.J @ _covariance_from_rows(rows) @ prep.J.T
        los2 = prep.u @ P @ prep.u
        rtn = jnp.sqrt(jnp.maximum(jnp.einsum("ij,jk,ik->i", prep.A, P, prep.A), 0.0))
        return jnp.stack([jnp.sqrt(los2), jnp.sqrt(jnp.maximum(jnp.trace(P) - los2, 0.0)), rtn[0], rtn[1], rtn[2]])

    return one


@partial(jax.jit, static_argnames=("chunk",))
def _knowledge_masks(prep, masks, chunk):
    S, G = masks.shape
    pad = (-S) % chunk
    m = jnp.concatenate([masks, jnp.ones((pad, G))], axis=0).reshape(-1, chunk, G)
    return jax.lax.map(jax.vmap(_one(prep)), m).reshape(-1, 5)[:S]


def knowledge_for_masks(model, src, masks, t=None, groups=None, nq: int = NQ, chunk: int = 4096, prep=None):
    """(S, 5) sigmas at time t for every row of `masks` (S, G): 1 = pass kept, 0 = lost, in between = weight."""
    prep = prepare(model, src, t, groups, nq) if prep is None else prep
    masks = jnp.asarray(masks, float)
    return _knowledge_masks(prep, masks, min(chunk, max(masks.shape[0], 1)))


def enumerate_dropouts(model, src, order: int = 1, t=None, groups=None, nq: int = NQ, prep=None):
    """Every way of losing `order` passes: (combos (C, order), sigma (C, 5)) and the baseline (5,)."""
    _, G = _groups(src.passes, groups)
    combos = dropout_combinations(G, order)
    sig = knowledge_for_masks(model, src, np.vstack([np.ones((1, G)), masks_from_combinations(G, combos)]), t, groups, nq, prep=prep)
    return combos, np.asarray(sig[1:]), np.asarray(sig[0])


@partial(jax.jit, static_argnames=("metric",))
def _marginal(prep, m, metric):
    return jax.grad(lambda x: metric_value(_one(prep)(x), metric))(m)


def marginal_values(model, src, t=None, groups=None, metric: str = "total", nq: int = NQ, prep=None):
    """d metric / d mask_k at full participation: negative numbers, more negative = more valuable (autodiff through the factors)."""
    _, G = _groups(src.passes, groups)
    prep = prepare(model, src, t, groups, nq) if prep is None else prep
    return np.asarray(_marginal(prep, jnp.ones(G), metric))


def rank_passes(model, src, t=None, groups=None, metric: str = "total", nq: int = NQ, prep=None):
    """Passes from most to least valuable by the cost of losing each one: dict `order`, `cost` (relative increase) and `baseline`."""
    combos, sig, base = enumerate_dropouts(model, src, 1, t, groups, nq, prep)
    cost = np.asarray(metric_value(sig, metric)) / float(metric_value(base, metric)) - 1.0
    return {"order": np.argsort(-cost), "cost": cost, "baseline": float(metric_value(base, metric))}


def greedy_selection(model, src, t=None, groups=None, metric: str = "total", nq: int = NQ, prep=None):
    """Forward selection from the prior alone: dict `order` (passes in the order chosen) and `metric` (the value after each addition)."""
    _, G = _groups(src.passes, groups)
    prep = prepare(model, src, t, groups, nq) if prep is None else prep
    chosen, hist = [], [float(metric_value(knowledge_for_masks(model, src, np.zeros((1, G)), prep=prep)[0], metric))]
    for _ in range(G):
        m = np.zeros((G, G))
        m[:, chosen] = 1.0
        m[np.arange(G), np.arange(G)] = 1.0
        v = np.array(metric_value(knowledge_for_masks(model, src, m, prep=prep), metric))
        v[chosen] = np.inf
        i = int(np.argmin(v))
        chosen.append(i)
        hist.append(float(v[i]))
    return {"order": np.array(chosen), "metric": np.array(hist)}


@partial(jax.jit, static_argnames=("chunk", "n_chunks"))
def _mc(prep, key, p, chunk, n_chunks):
    one = _one(prep)

    def block(k):
        m = (jax.random.uniform(k, (chunk, p.shape[0])) < p).astype(float)
        return jax.vmap(one)(m), m.sum(1)

    sig, kept = jax.lax.map(block, jax.random.split(key, n_chunks))
    return sig.reshape(-1, 5), kept.reshape(-1)


def monte_carlo_dropout(model, src, p_available=0.9, n: int = 100_000, t=None, groups=None, seed: int = 0, nq: int = NQ, chunk: int = 5000,
                        prep=None):
    """Bernoulli dropout Monte Carlo: every pass (group) is available independently with probability `p_available`. Dict `sigma` (n, 5)
    and `kept` (n,); see `summarize`."""
    _, G = _groups(src.passes, groups)
    prep = prepare(model, src, t, groups, nq) if prep is None else prep
    p = jnp.broadcast_to(jnp.asarray(p_available, float), (G,))
    chunk = min(chunk, n)
    sig, kept = _mc(prep, jax.random.PRNGKey(seed), p, chunk, -(-n // chunk))
    return {"sigma": np.asarray(sig), "kept": np.asarray(kept)}


# --------------------------------------------------------------------------- schedule gradients
def schedule_gradients(model, src, t=None, metric: str = "total", nq: int = NQ):
    """Gradients of the knowledge metric at t with respect to the start, end, duration, shift and weight of every engine pass, and the
    elasticity d ln metric / d ln w (exact, by autodiff). With discrete events: `event_weight` (d metric / d w) and `event_time` (d metric / d t)
    of every event."""
    p = src.passes
    t = jnp.max(p.b) if t is None else t
    ev = src.events

    def f(a, b, w, ew, et):
        s = src._replace(passes=p._replace(a=a, b=b, w=w))
        if ev is not None:
            s = s._replace(events=ev._replace(w=ew, t=et))
        return metric_value(_sigma_at(model, s, t, nq), metric)

    ew, et = (ev.w, ev.t) if ev is not None else (jnp.zeros(0), jnp.zeros(0))
    val = float(f(p.a, p.b, p.w, ew, et))
    da, db, dw, dew, det = (np.asarray(x) for x in jax.grad(f, argnums=(0, 1, 2, 3, 4))(p.a, p.b, p.w, ew, et))
    out = {"value": val, "start": da, "end": db, "duration": 0.5 * (db - da), "shift": da + db, "weight": dw,
           "elasticity": np.asarray(p.w) * dw / val}
    if ev is not None:
        out.update(event_weight=dew, event_time=det)
    return out


def noise_scaling(model, src, scales, t=None, metric: str = "total", scale_bias: bool = False, nq: int = NQ):
    """Metric when every observation sigma is multiplied by s (w / s^2; with `scale_bias` the per-pass bias sigma too), and the local exponent
    d ln metric / d ln s, for each s of `scales`."""
    t = jnp.max(src.passes.b) if t is None else t
    val, ex = _noise(model, src, jnp.log(jnp.asarray(scales, float)), t, nq, metric, scale_bias)
    return np.asarray(val), np.asarray(ex)


@partial(jax.jit, static_argnames=("nq", "metric", "scale_bias"))
def _noise(model, src, ls, t, nq, metric, scale_bias):
    def f(l):
        s2 = jnp.exp(2.0 * l)
        p = src.passes._replace(w=src.passes.w / s2, sb2=src.passes.sb2 * s2 if scale_bias else src.passes.sb2)
        return metric_value(_sigma_at(model, src._replace(passes=p), t, nq), metric)

    val = jax.vmap(f)(ls)
    return val, jax.vmap(jax.grad(f))(ls) / val


# --------------------------------------------------------------------------- window sweeps
def window_sweep(model, src, centres, lo, hi, durations, shifts, t=None, metric: str = "total", nq: int = NQ, chunk: int = 32):
    """Knowledge metric on a grid of pass durations x placements: every engine pass gets [c + s - d/2, c + s + d/2] clipped to [lo, hi].
    Returns (len(durations), len(shifts)). Needs passes without a weight profile."""
    if has_profile(src):
        raise ValueError("window_sweep needs passes without a weight profile")
    t = jnp.max(src.passes.b) if t is None else t
    c, lo, hi = (jnp.asarray(x, float) for x in (centres, lo, hi))
    D, S = jnp.meshgrid(jnp.asarray(durations, float), jnp.asarray(shifts, float), indexing="ij")
    flat = jnp.stack([D.ravel(), S.ravel()], axis=1)
    n = flat.shape[0]
    chunk = min(chunk, n)
    pad = (-n) % chunk
    fl = jnp.concatenate([flat, jnp.tile(flat[:1], (pad, 1))], axis=0).reshape(-1, chunk, 2)
    out = _sweep(model, src, c, lo, hi, fl, t, nq, metric).reshape(-1)[:n]
    return np.asarray(out).reshape(D.shape)


@partial(jax.jit, static_argnames=("nq", "metric"))
def _sweep(model, src, c, lo, hi, fl, t, nq, metric):
    def f(ds):
        a = jnp.clip(c + ds[1] - 0.5 * ds[0], lo, hi)
        b = jnp.clip(c + ds[1] + 0.5 * ds[0], lo, hi)
        return metric_value(_sigma_at(model, with_windows(src, a, jnp.maximum(a, b)), t, nq), metric)

    return jax.lax.map(jax.vmap(f), fl)
