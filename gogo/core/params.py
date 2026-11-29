"""The parameter registry: one list that says what is estimated, its nominal value, its prior and its name.

The engine works with prior-normalised parameters q: p = p_nom + S q with q ~ N(0, I), S a square root of the prior covariance
(S S^T = P_prior). The registry builds p_nom and S from the entries, so adding a kind of parameter (an impulse, a bias, a thrust scale
factor) is adding an entry and not editing the engine.

An entry (`Param`) is a block of consecutive parameters: its `factor` is either the vector of per-axis sigmas (diagonal prior) or the
square-root matrix of a full covariance block (a prior given as a covariance or in Kepler elements, or later a correlated process-noise
block). Blocks are independent of each other.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from scipy.linalg import block_diag

STATE_LABELS = ("x", "y", "z", "vx", "vy", "vz")
KINDS = ("state", "dynamic", "impulse", "epoch", "bias", "landmark", "orientation")


class Param:
    """A block of parameters: name, kind, nominal values, prior factor and the label of every component."""

    def __init__(self, name: str, nominal, factor, kind: str = "state", labels=None, body: str | None = None):
        if kind not in KINDS:
            raise ValueError(f"parameter kind {kind!r}: one of {KINDS}")
        self.name, self.kind, self.body = name, kind, body
        self.nominal = np.asarray(nominal, float).ravel()
        n = self.nominal.size
        self.factor = np.asarray(factor, float)
        if self.factor.shape not in ((n,), (n, n)):
            raise ValueError(f"parameter {name!r}: the prior factor must be {n} sigmas or a {n} x {n} square-root matrix, got shape {self.factor.shape}")
        if self.factor.ndim == 1 and (self.factor < 0).any():
            raise ValueError(f"parameter {name!r}: negative sigma")
        self.labels = tuple(labels) if labels is not None else tuple(f"{name}[{i}]" for i in range(n))
        if len(self.labels) != n:
            raise ValueError(f"parameter {name!r}: {len(self.labels)} labels for {n} values")

    @property
    def size(self) -> int:
        return self.nominal.size

    @property
    def diagonal(self) -> bool:
        return self.factor.ndim == 1

    def dense_factor(self) -> np.ndarray:
        return np.diag(self.factor) if self.diagonal else self.factor


class Registry:
    """Ordered list of `Param` blocks. The order is the layout of the parameter vector."""

    def __init__(self, params=()):
        self._params: list[Param] = []
        for p in params:
            self.add(p)

    def add(self, param: Param) -> slice:
        if any(p.name == param.name for p in self._params):
            raise ValueError(f"two parameters named {param.name!r}")
        i0 = self.n
        self._params.append(param)
        return slice(i0, i0 + param.size)

    def __iter__(self):
        return iter(self._params)

    def __len__(self):
        return len(self._params)

    @property
    def n(self) -> int:
        return sum(p.size for p in self._params)

    def slice_of(self, name: str) -> slice:
        i0 = 0
        for p in self._params:
            if p.name == name:
                return slice(i0, i0 + p.size)
            i0 += p.size
        raise KeyError(f"no parameter named {name!r}; the registry has {[p.name for p in self._params]}")

    @property
    def slices(self) -> dict:
        return {p.name: self.slice_of(p.name) for p in self._params}

    @property
    def names(self) -> tuple:
        """One label per component of the parameter vector."""
        return tuple(lab for p in self._params for lab in p.labels)

    @property
    def p_nom(self) -> np.ndarray:
        return np.concatenate([p.nominal for p in self._params]) if self._params else np.zeros(0)

    @property
    def S(self) -> np.ndarray:
        """Dense (n, n) prior square root: S S^T is the prior covariance (block diagonal)."""
        return block_diag(*[p.dense_factor() for p in self._params]) if self._params else np.zeros((0, 0))

    @property
    def scale(self) -> np.ndarray:
        """The prior factor in the form the engine uses: the vector of sigmas when every block is diagonal, else the dense matrix."""
        if all(p.diagonal for p in self._params):
            return np.concatenate([p.factor for p in self._params]) if self._params else np.zeros(0)
        return self.S

    @property
    def prior_covariance(self) -> np.ndarray:
        S = self.S
        return S @ S.T

    def physical(self, q):
        """Parameters p = p_nom + S q from the normalised vector q."""
        return jnp.asarray(self.p_nom) + jnp.asarray(self.S) @ q

    def normalised(self, p):
        """q = S^-1 (p - p_nom); needs a regular prior."""
        return jnp.linalg.solve(jnp.asarray(self.S), jnp.asarray(p) - jnp.asarray(self.p_nom))

    def describe(self) -> str:
        rows = []
        for p in self._params:
            sig = np.sqrt(np.diag(p.dense_factor() @ p.dense_factor().T))
            rows.append(f"{p.name:24s} {p.kind:8s} n={p.size:<3d} nominal {np.array2string(p.nominal, precision=4, threshold=6)}  prior sigma {np.array2string(sig, precision=3, threshold=6)}")
        return "\n".join(rows)
