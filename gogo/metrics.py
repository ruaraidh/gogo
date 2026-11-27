"""Views of the full state covariance: correlations, principal axes, RTN position and velocity, Kepler elements.

Every function accepts a single covariance P (6, 6) with its nominal state x (6,) [km, km/s] or a batch (..., 6, 6),
(..., 6) (for example a whole knowledge evolution), and returns numpy arrays with the same leading shape.

Frames
------
* The *model frame* is that of the dynamics: Earth-centred equatorial for cruise and Earth orbiters, heliocentric
  ecliptic for the Kepler arc.
* RTN: R = r / |r|, N = r x v / |r x v|, T = N x R (T lies along the velocity only on a circular orbit); r and v are the
  nominal state relative to the origin of the model frame. The covariance in RTN is the model-frame covariance
  rotated by the same matrix for position and for velocity: the velocity components are those of the inertial velocity
  error along the instantaneous R, T, N axes (not rates of the axes).
* Kepler elements (`classical`: a [km], e, i, Omega, omega, M [rad]; `equinoctial`: a, k = e cos(Omega + omega),
  h = e sin(Omega + omega), p = tan(i/2) cos Omega, q = tan(i/2) sin Omega, lambda = M + omega + Omega [rad]) are those of
  the nominal state at that time in the model frame, with the gravitational parameter of the model. The classical set
  is singular for circular (omega) and equatorial (Omega) orbits, the equinoctial one is not (e < 1, i != 180 deg).
  The element covariance is the linear map  E P E^T  with E = d(elements)/d(state), by automatic differentiation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

KINDS = ("classical", "equinoctial")
NAMES = {"classical": ("a", "e", "i", "Omega", "omega", "M"), "equinoctial": ("a", "k", "h", "p", "q", "lambda")}
UNITS = {"classical": ("km", "", "rad", "rad", "rad", "rad"), "equinoctial": ("km", "", "", "", "", "rad")}
STATE_NAMES = ("R", "T", "N", "vR", "vT", "vN")


# ------------------------------------------------------------------------- RTN, correlations, axes
def rtn_rotation(x):
    """Rows (R, T, N) of the RTN axes in the model frame for nominal states x (..., 6): (..., 3, 3)."""
    x = np.asarray(x, float)
    r, v = x[..., :3], x[..., 3:]
    R = r / np.linalg.norm(r, axis=-1, keepdims=True)
    N = np.cross(r, v)
    N = N / np.linalg.norm(N, axis=-1, keepdims=True)
    return np.stack([R, np.cross(N, R), N], axis=-2)


def to_rtn(P, x):
    """6x6 covariance rotated into RTN (position and velocity both along R, T, N), see the module notes."""
    Q = rtn_rotation(x)
    B = np.zeros(Q.shape[:-2] + (6, 6))
    B[..., :3, :3] = Q
    B[..., 3:, 3:] = Q
    return B @ np.asarray(P, float) @ np.swapaxes(B, -1, -2)


def sigmas(P):
    """1-sigma of every component: sqrt of the diagonal (..., n)."""
    return np.sqrt(np.maximum(np.diagonal(np.asarray(P, float), axis1=-2, axis2=-1), 0.0))


def correlation(P):
    """Correlation matrix (..., n, n) of a covariance (unit diagonal)."""
    s = sigmas(P)
    return np.asarray(P, float) / (s[..., :, None] * s[..., None, :])


def principal_axes(P, x=None, block: str = "position"):
    """Principal axes of the position (or velocity) error ellipsoid.

    Returns a dict: `sigma` (..., 3) 1-sigma along the axes, largest first, and `axes` (..., 3, 3) whose COLUMNS are the
    unit axes in the model frame. With the nominal state `x`, also `axes_rtn` (columns in the RTN axes: the components
    along R, T, N) and `dominant` (..., 3) the RTN letter index (0, 1, 2) with the largest component of each axis.
    The sign of an axis is arbitrary."""
    P = np.asarray(P, float)
    B = P[..., :3, :3] if block == "position" else P[..., 3:, 3:]
    w, V = np.linalg.eigh(B)
    w, V = w[..., ::-1], V[..., ::-1]
    out = {"sigma": np.sqrt(np.maximum(w, 0.0)), "axes": V}
    if x is not None:
        out["axes_rtn"] = rtn_rotation(x) @ V
        out["dominant"] = np.argmax(np.abs(out["axes_rtn"]), axis=-2)
    return out


# ------------------------------------------------------------------------- Kepler elements
def _classical(x, mu):
    r, v = x[:3], x[3:]
    rn = jnp.sqrt(r @ r)
    h = jnp.cross(r, v)
    hn = jnp.sqrt(h @ h)
    a = 1.0 / (2.0 / rn - (v @ v) / mu)
    ev = jnp.cross(v, h) / mu - r / rn
    e = jnp.sqrt(ev @ ev)
    inc = jnp.arctan2(jnp.sqrt(h[0] ** 2 + h[1] ** 2), h[2])
    node = jnp.array([-h[1], h[0], 0.0])
    nn = jnp.sqrt(node @ node)
    Om = jnp.arctan2(h[0], -h[1])
    # argument of perigee: angle from the node to the eccentricity vector in the orbit plane (atan2: no arccos singularity)
    nh = node / nn
    om = jnp.arctan2(ev @ jnp.cross(h / hn, nh), ev @ nh)
    E = jnp.arctan2((r @ v) / jnp.sqrt(mu * a), 1.0 - rn / a)
    M = E - e * jnp.sin(E)
    return jnp.stack([a, e, inc, jnp.mod(Om, 2 * jnp.pi), jnp.mod(om, 2 * jnp.pi), jnp.mod(M, 2 * jnp.pi)])


def _equinoctial(x, mu):
    a, e, i, Om, om, M = _classical(x, mu)
    t = jnp.tan(0.5 * i)
    return jnp.stack([a, e * jnp.cos(Om + om), e * jnp.sin(Om + om), t * jnp.cos(Om), t * jnp.sin(Om), M + om + Om])


def _fn(kind):
    if kind not in KINDS:
        raise ValueError(f"unknown element set {kind!r}, use one of {KINDS}")
    return _classical if kind == "classical" else _equinoctial


def elements(x, mu: float, kind: str = "classical"):
    """Kepler elements (..., 6) of nominal states x (..., 6) (elliptic orbits)."""
    f = _fn(kind)
    x = jnp.asarray(x, float)
    return np.asarray(f(x, mu) if x.ndim == 1 else jax.vmap(lambda s: f(s, mu))(x.reshape(-1, 6)).reshape(x.shape))


def elements_jacobian(x, mu: float, kind: str = "classical"):
    """d(elements)/d(state) (..., 6, 6) by automatic differentiation."""
    f = _fn(kind)
    x = jnp.asarray(x, float)
    J = jax.jacfwd(lambda s: f(s, mu))
    return np.asarray(J(x) if x.ndim == 1 else jax.vmap(J)(x.reshape(-1, 6)).reshape(x.shape[:-1] + (6, 6)))


def element_covariance(P, x, mu: float, kind: str = "classical"):
    """(elements (..., 6), covariance of the elements (..., 6, 6)) for state covariance P (..., 6, 6) at nominal x."""
    E = elements_jacobian(x, mu, kind)
    return elements(x, mu, kind), E @ np.asarray(P, float) @ np.swapaxes(E, -1, -2)


def state_covariance_from_elements(x, mu: float, sigma=None, covariance=None, kind: str = "classical"):
    """State covariance (6, 6) [km, km/s] at nominal state x that corresponds to an element covariance: either the
    1-sigma of every element (`sigma`, uncorrelated) or a full 6x6 `covariance` in the units of the set (angles in rad).
    P = E^-1 C E^-T."""
    C = np.diag(np.asarray(sigma, float) ** 2) if covariance is None else np.asarray(covariance, float)
    Ei = np.linalg.inv(elements_jacobian(np.asarray(x, float), mu, kind))
    P = Ei @ C @ Ei.T
    return 0.5 * (P + P.T)


# ------------------------------------------------------------------------- a covariance with its context
def body_block(P, i: int):
    """The 6x6 covariance of body i from the (..., 6 N, 6 N) covariance of N stacked bodies."""
    return P[..., 6 * i:6 * i + 6, 6 * i:6 * i + 6]


def relative_covariance(P, i: int, j: int):
    """Covariance of the relative state x_j - x_i of two bodies from the (..., 6 N, 6 N) covariance of the stack:
    P_ii + P_jj - P_ij - P_ji. Position and velocity, in the model frame. Using it with `to_rtn` and the nominal state
    of body i gives the RTN axes of body i (the usual reference for formations)."""
    P = np.asarray(P)
    si, sj = slice(6 * i, 6 * i + 6), slice(6 * j, 6 * j + 6)
    return P[..., si, si] + P[..., sj, sj] - P[..., si, sj] - P[..., sj, si]


@dataclass
class StateCovariance:
    """State covariance at one time or a batch of times, with what is needed to view it in other frames."""
    P: np.ndarray                       # (..., 6, 6) model frame [km, km/s]
    x: np.ndarray                       # (..., 6) nominal state
    mu: float | None = None             # gravitational parameter of the model (None: cruise, no elements)
    t: np.ndarray | None = None         # time(s) [s]
    relative: bool = False              # covariance of a RELATIVE state x_j - x_i: x is the reference body i, no elements

    def sigmas(self, frame: str = "rtn"):
        """(..., 6) 1-sigma [km, km/s] in RTN (R, T, N, vR, vT, vN) or in the model frame."""
        return sigmas(self.rtn() if frame == "rtn" else self.P)

    def rtn(self):
        return to_rtn(self.P, self.x)

    def correlation(self, frame: str = "rtn"):
        return correlation(self.rtn() if frame == "rtn" else self.P)

    def principal_axes(self, block: str = "position"):
        return principal_axes(self.P, self.x, block)

    def elements(self, kind: str = "classical"):
        """(elements, covariance, sigma) of the Kepler elements of the nominal orbit at this time."""
        if self.relative:
            raise ValueError("a relative state has no Kepler elements: take the elements of one body")
        if self.mu is None:
            raise ValueError("Kepler elements need a gravitational parameter: use dynamics 'geo' or 'kepler'")
        v, C = element_covariance(self.P, self.x, self.mu, kind)
        return v, C, np.sqrt(np.maximum(np.diagonal(C, axis1=-2, axis2=-1), 0.0))

    def table(self, kind: str = "classical", angles_deg: bool = True):
        """Text summary of one covariance (not a batch): RTN sigmas, correlations, principal axes and element sigmas."""
        if self.P.ndim != 2:
            raise ValueError("table() summarises a single epoch")
        s, C = self.sigmas(), self.correlation()
        pa = self.principal_axes()
        L = ["RTN 1-sigma     " + "  ".join(f"{n:>10}" for n in STATE_NAMES),
             "                " + "  ".join(f"{v * (1e3 if i < 3 else 1e6):10.4g}" for i, v in enumerate(s)) + "   [m, mm/s]",
             "correlations (RTN):"]
        L += ["   " + f"{STATE_NAMES[i]:>3} " + " ".join(f"{C[i, j]:6.2f}" for j in range(6)) for i in range(6)]
        names = "RTN"
        L.append("principal axes of the position error (largest first):")
        for k in range(3):
            comp = pa["axes_rtn"][:, k]
            L.append(f"   {pa['sigma'][k] * 1e3:10.4g} m   along R,T,N = ({comp[0]:+.2f}, {comp[1]:+.2f}, {comp[2]:+.2f})"
                     f"   mostly {names[pa['dominant'][k]]}")
        if self.mu is not None:
            v, _, sg = self.elements(kind)
            f = (180 / np.pi) if angles_deg else 1.0
            for n, u, a, b in zip(NAMES[kind], UNITS[kind], v, sg):
                ang = u == "rad" and angles_deg
                if ang and n in ("Omega", "omega", "M", "lambda"):
                    a = np.mod(np.round(a, 12), 2 * np.pi)
                L.append(f"   {n:>7} = {a * (f if ang else 1):14.8g} {('deg' if ang else u):>3}   1-sigma {b * (f if ang else 1):12.6g}")
        return "\n".join(L)
