"""Comparison of two recorded outputs with a tolerance that means the same for every quantity."""
from __future__ import annotations

import numpy as np

# A sigma taken from a covariance in a direction much smaller than the largest one (the line of sight of a well-tracked arc is 1e-4 of the
# plane of sky) loses digits to cancellation: the legacy engine agrees with its own covariance only to 1e-8 .. 1e-7 there. The
# covariances themselves are compared at the family tolerance; the sigmas derived from them at no better than this.
SIGMA_RTOL = 1e-6
# The same holds for the sigmas of the dropout study; a cost is (sigma with a pass lost / baseline - 1), a difference of two nearly equal numbers
# (cost 1e-3: one digit of the ratio is lost per decade), so it is held to 1e-5.
SIGMA_KEYS = (".sigma", "dropout.baseline", "dropout.single", "noise_scaling.metric")
COST_RTOL = 1e-5


def error(key, got, want):
    """Largest error of `got` against `want`, relative and independent of the units.

    Covariances (`...P`, `...cov`) are compared in correlation scale, |dP_ij| / sqrt(P_ii P_jj); everything else elementwise relative to
    the larger of the value and 1e-12 of the largest value of the array (so that exact zeros compare equal)."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    if got.shape != want.shape:
        return np.inf
    if want.size == 0:
        return 0.0
    if key.endswith(".P") or key.endswith(".cov"):
        d = np.sqrt(np.abs(np.einsum("...ii->...i", want)))
        scale = d[..., :, None] * d[..., None, :]
        return float(np.max(np.abs(got - want) / np.maximum(scale, 1e-300)))
    if key.endswith(".nominal"):                                    # B-plane (B.T, B.R) [km] and T_p [s]: mixed units, and a component that is zero
        return float(np.max(np.abs(got - want)) * 1e-3)             # is known to rounding only: absolute, 1e-5 km or s at a tolerance of 1e-8
    scale = np.maximum(np.abs(want), 1e-12 * np.max(np.abs(want)))
    return float(np.max(np.abs(got - want) / np.maximum(scale, 1e-300)))


def compare(got, want, rtol, key_rtol=None):
    """List of (key, error) for every recorded quantity that differs by more than `rtol` (empty list: equal) or is missing. `key_rtol`
    {key: tolerance} replaces the tolerance of the named keys (a case's `cases.KEY_RTOL`, each with its reason)."""
    bad = []
    for k in sorted(set(want) | set(got)):
        if k not in got or k not in want:
            bad.append((k, np.inf))
            continue
        e = error(k, got[k], want[k])
        tol = max(rtol, SIGMA_RTOL) if any(x in k for x in SIGMA_KEYS) else max(rtol, COST_RTOL) if k.endswith("rank_cost") else rtol
        tol = (key_rtol or {}).get(k, tol)
        if not e <= tol:
            bad.append((k, e))
    return bad
