"""Reference solver (numpy/scipy, slow, explicit): the baseline the JAX engine is validated against.

Two dynamics models share one interface:
* `CruiseModel` (Phase 0): constant-velocity cruise, Earth centre fixed at the origin.
* `KeplerModel` (Phase 1b): heliocentric Kepler arc propagated with scipy's DOP853 together with its
  state transition matrix (variational equations), Earth on a Kepler orbit with obliquity.
In both, ground stations sit on a rotating Earth and discrete samples are accumulated into normal
equations (float64, or mpmath for ill-conditioned epochs).

Units: km, s.  Parameters p = [r0 (3), v0 (3)] at t = 0, normalised as p = p_nom + S q with
S = diag(prior sigma), so the prior information in q-space is the identity.

Weights are information *rates*: a pass with per-sample sigma `sigma` at reference cadence
`dt_ref` has w = 1 / (sigma^2 dt_ref); a discrete sample spaced dt apart carries weight w*dt.
Results are therefore independent of the sampling interval used by the reference solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

OMEGA_EARTH = 7.2921159e-5  # rad/s


@dataclass
class Station:
    lat: float          # rad
    lon0: float = 0.0   # rad, east longitude at t = 0
    radius: float = 6378.137  # km

    def state(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        ang = OMEGA_EARTH * t + self.lon0
        c, s = np.cos(ang), np.sin(ang)
        cl, sl = np.cos(self.lat), np.sin(self.lat)
        r = self.radius * np.stack([cl * c, cl * s, sl * np.ones_like(t)], axis=-1)
        v = self.radius * OMEGA_EARTH * np.stack([-cl * s, cl * c, np.zeros_like(t)], axis=-1)
        return r, v


def prior_matrix(model):
    """Factor S of the prior covariance of the epoch state, p = p_nom + S q with q ~ N(0, I): `prior_sigma` is either
    a vector of per-axis sigmas (S diagonal) or a (6, 6) matrix (S S^T is the full prior covariance)."""
    s = np.asarray(model.prior_sigma, float)
    return np.diag(s) if s.ndim == 1 else s


@dataclass
class CruiseModel:
    p_nom: np.ndarray                 # (6,) km, km/s
    prior_sigma: np.ndarray           # (6,) km, km/s per axis, or a (6, 6) factor S of the prior covariance (S S^T)
    stations: list = field(default_factory=list)

    def spacecraft(self, t, p):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        r = p[:3] + t[:, None] * p[3:]
        v = np.broadcast_to(p[3:], r.shape)
        return r, v

    def p_from_q(self, q):
        return self.p_nom + prior_matrix(self) @ q

    # interface shared with KeplerModel ---------------------------------------------------
    def observer(self, st, t):
        """Station position/velocity in the model frame (here: Earth-centred equatorial)."""
        return self.stations[st].state(t)

    def state_jacobian(self, t):
        """dx(t)/dp (N, 6, 6) at the nominal state, physical units."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        J = np.broadcast_to(np.eye(6), (len(t), 6, 6)).copy()
        J[:, :3, 3:] = t[:, None, None] * np.eye(3)
        return J

    def los_direction(self, t):
        """Unit vectors (N, 3) from the Earth centre to the nominal spacecraft."""
        r, _ = self.spacecraft(t, self.p_nom)
        return r / np.linalg.norm(r, axis=-1, keepdims=True)


MU_SUN = 1.32712440018e11   # km^3/s^2
MU_EARTH = 398600.4418      # km^3/s^2
R_EARTH = 6378.137          # km
J2_EARTH = 1.08262668e-3    # Earth's zonal harmonic J2 (EGM2008), dimensionless, for the reference radius R_EARTH
AU = 1.495978707e8          # km


def state_from_elements(a, e, inc, raan, argp, mean_anomaly, mu=MU_EARTH):
    """Position and velocity [km, km/s] (inertial frame of the node/inclination angles) from Kepler elements; angles in rad."""
    M = np.mod(mean_anomaly, 2 * np.pi)
    E = M if e < 0.8 else np.pi
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    q = np.sqrt(1 - e * e)
    n = np.sqrt(mu / a ** 3)
    r_pf = np.array([a * (np.cos(E) - e), a * q * np.sin(E), 0.0])
    v_pf = (a * n / (1 - e * np.cos(E))) * np.array([-np.sin(E), q * np.cos(E), 0.0])
    def rot(ax, ang):
        c, s_ = np.cos(ang), np.sin(ang)
        return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) if ax == "z" else np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    R = rot("z", raan) @ rot("x", inc) @ rot("z", argp)
    return R @ r_pf, R @ v_pf


def kepler_elements(r, v, mu=MU_EARTH):
    """(a, e, mean motion n [rad/s], mean anomaly [rad]) of a two-body state."""
    rn = np.linalg.norm(r)
    a = 1.0 / (2.0 / rn - (v @ v) / mu)
    ev = ((v @ v - mu / rn) * r - (r @ v) * v) / mu
    e = np.linalg.norm(ev)
    E = np.arctan2((r @ v) / np.sqrt(mu * a), 1.0 - rn / a)
    return a, e, np.sqrt(mu / a ** 3), float(np.mod(E - e * np.sin(E), 2 * np.pi))



# ---------------------------------------------------------------- J2: full acceleration and secular (mean) model
def j2_acceleration(r, mu, j2, req):
    """Acceleration of the J2 term of a zonal Earth potential (pole along z), r (3,) [km]."""
    rn = np.linalg.norm(r)
    k = -1.5 * j2 * mu * req ** 2
    s, w, q = rn ** -5, rn ** -7, r[2] ** 2
    return k * np.array([r[0] * (s - 5 * q * w), r[1] * (s - 5 * q * w), r[2] * (3 * s - 5 * q * w)])


def j2_gradient(r, mu, j2, req):
    """d(acceleration)/dr of the J2 term, (3, 3)."""
    x, y, z = r
    rn = np.linalg.norm(r)
    k = -1.5 * j2 * mu * req ** 2
    s, w, w9, q = rn ** -5, rn ** -7, rn ** -9, z * z
    f, g = s - 5 * q * w, 3 * s - 5 * q * w
    fx, fy, fz = (-5 * w + 35 * q * w9) * x, (-5 * w + 35 * q * w9) * y, (-15 * w + 35 * q * w9) * z
    gx, gy, gz = (-15 * w + 35 * q * w9) * x, (-15 * w + 35 * q * w9) * y, (-25 * w + 35 * q * w9) * z
    return k * np.array([[f + x * fx, x * fy, x * fz],
                         [y * fx, f + y * fy, y * fz],
                         [z * gx, z * gy, g + z * gz]])


def _geo_rhs(t, y, mu, j2, req):
    """State + state transition matrix of two-body motion plus the J2 acceleration (variational equations)."""
    r, v = y[:3], y[3:6]
    rn = np.linalg.norm(r)
    acc = -mu * r / rn ** 3 + j2_acceleration(r, mu, j2, req)
    G = mu * (3.0 * np.outer(r, r) / rn ** 5 - np.eye(3) / rn ** 3) + j2_gradient(r, mu, j2, req)
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    A[3:, :3] = G
    return np.concatenate([v, acc, (A @ y[6:].reshape(6, 6)).ravel()])


def secular_j2_rates(r, v, mu=MU_EARTH, j2=J2_EARTH, req=R_EARTH):
    """(raan_dot, argp_dot, mean_anomaly_dot) [rad/s] of the first-order secular J2 theory for the orbit of the state (r, v)."""
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    p = hn * hn / mu
    alpha = 2.0 / np.linalg.norm(r) - (v @ v) / mu
    n = np.sqrt(mu * alpha ** 3)
    eta = np.sqrt(min(p * alpha, 1.0))                 # sqrt(1 - e^2)
    ci = h[2] / hn
    k = j2 * (req / p) ** 2
    return (-1.5 * n * k * ci, 0.75 * n * k * (5 * ci ** 2 - 1), n * (1 + 0.75 * k * eta * (3 * ci ** 2 - 1)))


def classical_elements(r, v, mu=MU_EARTH):
    """(a, e, i, raan, argp, M) [km, -, rad...] of a state with e > 0 and i > 0 (classical set: singular otherwise)."""
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    ev = ((v @ v - mu / rn) * r - (r @ v) * v) / mu
    e = np.linalg.norm(ev)
    a = 1.0 / (2.0 / rn - (v @ v) / mu)
    i = np.arccos(h[2] / hn)
    nvec = np.array([-h[1], h[0], 0.0])
    raan = np.arctan2(nvec[1], nvec[0])
    nh = nvec / np.linalg.norm(nvec)
    argp = np.arctan2(np.cross(nh, ev) @ (h / hn), nh @ ev)
    nu = np.arctan2((np.cross(ev, r) @ (h / hn)), ev @ r)
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return a, e, i, raan, argp, np.mod(E - e * np.sin(E), 2 * np.pi)


def states_from_elements(a, e, inc, raan, argp, M, mu=MU_EARTH):
    """Vectorised `state_from_elements`: raan, argp, M may be arrays (n,); returns r, v (n, 3)."""
    raan, argp, M = np.broadcast_arrays(np.atleast_1d(raan), np.atleast_1d(argp), np.atleast_1d(M))
    M = np.mod(M, 2 * np.pi)
    E = np.where(e < 0.8, M, np.pi)
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    q = np.sqrt(1 - e * e)
    n = np.sqrt(mu / a ** 3)
    r_pf = np.stack([a * (np.cos(E) - e), a * q * np.sin(E), 0 * E], -1)
    v_pf = (a * n / (1 - e * np.cos(E)))[:, None] * np.stack([-np.sin(E), q * np.cos(E), 0 * E], -1)
    cO, sO, cw, sw, ci, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.cos(inc), np.sin(inc)
    R = np.empty(raan.shape + (3, 3))
    R[:, 0] = np.stack([cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si], -1)
    R[:, 1] = np.stack([sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si], -1)
    R[:, 2] = np.stack([sw * si, cw * si, 0 * cw + ci], -1)
    return np.einsum("nij,nj->ni", R, r_pf), np.einsum("nij,nj->ni", R, v_pf)


def secular_j2_states(p, t, mu=MU_EARTH, j2=J2_EARTH, req=R_EARTH):
    """States (n, 6) at times t of the secular J2 model started from the state p: the classical elements of p, the node, the
    argument of perigee and the mean anomaly advance with the secular rates, a, e and i stay constant. The epoch state is p."""
    t = np.atleast_1d(np.asarray(t, float))
    a, e, i, raan, argp, M = classical_elements(p[:3], p[3:], mu)
    od, wd, Md = secular_j2_rates(p[:3], p[3:], mu, j2, req)
    r, v = states_from_elements(a, e, i, raan + od * t, argp + wd * t, M + Md * t, mu)
    return np.concatenate([r, v], axis=1)


@dataclass
class EarthOrbit:
    """Earth on a Kepler orbit in the ecliptic plane (simple model, heliocentric ecliptic frame)."""
    a: float = AU
    e: float = 0.0167
    varpi: float = np.radians(102.9)     # longitude of perihelion [rad]
    lam0: float = 0.0                    # mean longitude at the epoch t = 0 [rad]
    mu: float = MU_SUN

    def state(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        n = np.sqrt(self.mu / self.a ** 3)
        M = np.mod(self.lam0 - self.varpi + n * t, 2 * np.pi)
        E = M.copy()
        for _ in range(60):
            E = E - (E - self.e * np.sin(E) - M) / (1 - self.e * np.cos(E))
        c, s_ = np.cos(E), np.sin(E)
        q = np.sqrt(1 - self.e ** 2)
        fac = self.a * n / (1 - self.e * c)
        xo, yo = self.a * (c - self.e), self.a * q * s_
        vxo, vyo = -fac * s_, fac * q * c
        cw, sw = np.cos(self.varpi), np.sin(self.varpi)
        r = np.stack([cw * xo - sw * yo, sw * xo + cw * yo, np.zeros_like(xo)], axis=-1)
        v = np.stack([cw * vxo - sw * vyo, sw * vxo + cw * vyo, np.zeros_like(xo)], axis=-1)
        return r, v


@dataclass
class PlanetOrbit:
    """A planet on a Kepler orbit about the Sun (heliocentric ecliptic frame, with inclination and node)."""
    a: float
    e: float
    inc: float = 0.0
    node: float = 0.0
    varpi: float = 0.0                   # longitude of perihelion = node + argument of perihelion [rad]
    lam0: float = 0.0                    # mean longitude at the epoch t = 0 [rad]
    mu: float = MU_SUN

    def state(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        n = np.sqrt(self.mu / self.a ** 3)
        M = np.mod(self.lam0 - self.varpi + n * t, 2 * np.pi)
        E = M.copy()
        for _ in range(60):
            E = E - (E - self.e * np.sin(E) - M) / (1 - self.e * np.cos(E))
        c, s_ = np.cos(E), np.sin(E)
        q = np.sqrt(1 - self.e ** 2)
        fac = self.a * n / (1 - self.e * c)
        po = np.stack([self.a * (c - self.e), self.a * q * s_, np.zeros_like(E)], axis=-1)
        vo = np.stack([-fac * s_, fac * q * c, np.zeros_like(E)], axis=-1)
        w = self.varpi - self.node
        Rz = lambda x: np.array([[np.cos(x), -np.sin(x), 0], [np.sin(x), np.cos(x), 0], [0, 0, 1.0]])
        Rx = np.array([[1.0, 0, 0], [0, np.cos(self.inc), -np.sin(self.inc)], [0, np.sin(self.inc), np.cos(self.inc)]])
        Q = Rz(self.node) @ Rx @ Rz(w)
        return po @ Q.T, vo @ Q.T


def ecliptic_from_equatorial(eps):
    """Matrix M with r_ecliptic = M r_equatorial (rotation about the common x axis by the obliquity)."""
    c, s = np.cos(eps), np.sin(eps)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def _kepler_rhs(t, y, mu):
    """State + state transition matrix, two-body problem (variational equations)."""
    r, v = y[:3], y[3:6]
    rn = np.linalg.norm(r)
    acc = -mu * r / rn ** 3
    Phi = y[6:].reshape(6, 6)
    G = mu * (3.0 * np.outer(r, r) / rn ** 5 - np.eye(3) / rn ** 3)
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    A[3:, :3] = G
    return np.concatenate([v, acc, (A @ Phi).ravel()])


@dataclass
class KeplerModel:
    """Heliocentric Kepler arc (epoch state p, ecliptic frame) with Earth on a Kepler orbit.

    The arc and its STM come from scipy's DOP853 (rtol 1e-13): independent of the JAX universal-variable
    solver it validates. Stations rotate with the Earth about the equatorial pole, which is tilted from
    the ecliptic by `obliquity`; their inertial longitude at epoch (`Station.lon0`) is measured from the
    common x axis (vernal equinox).
    """
    p_nom: np.ndarray                 # (6,) heliocentric ecliptic state at t = 0 [km, km/s]
    prior_sigma: np.ndarray           # (6,)
    stations: list = field(default_factory=list)
    earth: EarthOrbit = field(default_factory=EarthOrbit)
    obliquity: float = np.radians(84381.448 / 3600.0)      # the J2000 mean obliquity (gogo.frames.OBLIQUITY_J2000_DEG)
    mu: float = MU_SUN
    t_max: float = 15 * 86400.0
    _dense: object = field(default=None, repr=False)
    _dense_tmax: float = field(default=0.0, repr=False)

    def _integrate(self, p, t_max, with_stm):
        from scipy.integrate import solve_ivp
        y0 = np.concatenate([p, np.eye(6).ravel()]) if with_stm else np.asarray(p, float)
        fun = (lambda t, y: _kepler_rhs(t, y, self.mu)) if with_stm else \
              (lambda t, y: np.concatenate([y[3:6], -self.mu * y[:3] / np.linalg.norm(y[:3]) ** 3]))
        return solve_ivp(fun, (0.0, t_max), y0, method="DOP853", rtol=1e-13, atol=1e-12, dense_output=True)

    def _nominal(self, t_needed):
        if self._dense is None or t_needed > self._dense_tmax:
            self._dense_tmax = max(self.t_max, 1.05 * t_needed)
            self._dense = self._integrate(self.p_nom, self._dense_tmax, True)
        return self._dense

    def spacecraft(self, t, p):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if np.array_equal(np.asarray(p, float), self.p_nom):
            y = self._nominal(t.max()).sol(t).T
        else:
            y = self._integrate(p, max(t.max(), 1.0), False).sol(t).T
        return y[:, :3], y[:, 3:6]

    def state_jacobian(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        y = self._nominal(t.max()).sol(t).T
        return y[:, 6:].reshape(len(t), 6, 6)

    def observer(self, st, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        re, ve = self.earth.state(t)
        rs, vs = self.stations[st].state(t)
        M = ecliptic_from_equatorial(self.obliquity)
        return re + rs @ M.T, ve + vs @ M.T

    def los_direction(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        r, _ = self.spacecraft(t, self.p_nom)
        d = r - self.earth.state(t)[0]
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def right_ascension(self, t):
        """Geocentric equatorial right ascension [rad] of the nominal spacecraft."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        r, _ = self.spacecraft(t, self.p_nom)
        d = (r - self.earth.state(t)[0]) @ ecliptic_from_equatorial(self.obliquity)   # ecl -> eq: M^T applied as d @ M
        return np.arctan2(d[:, 1], d[:, 0])


class _Chain:
    """Piecewise dense solution: `sol(t)` returns the rows of the segment that contains each t (heliocentric state first)."""

    def __init__(self, segs):
        self.segs = segs                  # [(t0, t1, dense solution, offset(t) -> (n, 6) or None)]

    def sol(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = None
        for k, (t0, t1, sol, off) in enumerate(self.segs):
            first, last = k == 0, k == len(self.segs) - 1
            m = ((t >= t0) | first) & ((t < t1) | last)          # the first and the last segment also extrapolate
            if not m.any():
                continue
            y = sol(t[m])
            if out is None:
                out = np.zeros((y.shape[0], len(t)))
            if off is not None:
                y = y.copy()
                y[:6] += off(t[m]).T
            out[:, m] = y
        return out


@dataclass
class FlybyModel(KeplerModel):
    """Heliocentric Kepler arc with a patched-conic flyby of a planet: the heliocentric two-body arc up to the fixed epoch `t_in`,
    a planetocentric two-body hyperbola (planet of gravitational parameter `mu_planet`, on the Kepler orbit `planet`) from
    `t_in` to `t_out`, and the heliocentric arc again after `t_out`. The state is continuous across the patches (a
    translation by the planet state), so the state transition matrix is the chain of the three two-body ones. DOP853,
    independent of the JAX universal-variable solver."""
    planet: PlanetOrbit = None
    mu_planet: float = 0.0
    t_in: float = 0.0
    t_out: float = 0.0

    def _integrate(self, p, t_max, with_stm):
        from scipy.integrate import solve_ivp
        pl = self.planet
        y = np.concatenate([p, np.eye(6).ravel()]) if with_stm else np.asarray(p, float)

        def run(y0, t0, t1, mu):
            fun = (lambda t, yy: _kepler_rhs(t, yy, mu)) if with_stm else \
                  (lambda t, yy: np.concatenate([yy[3:6], -mu * yy[:3] / np.linalg.norm(yy[:3]) ** 3]))
            r = solve_ivp(fun, (t0, t1), y0, method="DOP853", rtol=1e-13, atol=1e-12, dense_output=True)
            return r.sol, r.y[:, -1]

        shift = lambda t: np.concatenate(pl.state(t), axis=-1)
        segs, t0 = [], 0.0
        # segment bounds: [0, t_in], [t_in, t_out], [t_out, t_max]; each segment starts from the previous end state
        bounds = [(0.0, min(self.t_in, t_max), self.mu, None), (self.t_in, min(self.t_out, t_max), self.mu_planet, shift),
                  (self.t_out, t_max, self.mu, None)]
        for k, (a, b, mu, off) in enumerate(bounds):
            if b <= a:
                continue
            if k == 1:
                y = y.copy()
                y[:6] -= shift(np.array([a]))[0]
            if k == 2:
                y = y.copy()
                y[:6] += shift(np.array([a]))[0]
            sol, y = run(y, a, b, mu)
            segs.append((a, b, sol, off))
        return _Chain(segs)


@dataclass
class GeoModel(KeplerModel):
    """Earth orbiter: geocentric equatorial Kepler orbit (epoch state p, two-body, mu of the Earth), the stations
    rotate with the Earth in the same frame, the Earth centre is the origin. Same DOP853 propagation as
    `KeplerModel`.

    With `j2` > 0 the Earth's J2 is added (pole along z, equatorial radius `req`):
      * `j2_mode = "secular"`: the first-order secular theory, an independent element-form implementation of the model of
        the fast engine (the node and the argument of perigee drift, the mean anomaly rate changes; a, e, i constant);
        the state transition matrix is by central finite differences of that map;
      * `j2_mode = "full"`: the complete J2 acceleration integrated with DOP853 (rtol 1e-13), with its variational equations:
        the truth the secular model is compared with."""
    mu: float = MU_EARTH
    earth: object = None
    t_max: float = 10 * 86400.0
    j2: float = 0.0
    j2_mode: str = "secular"
    req: float = R_EARTH

    def _secular(self):
        return self.j2 != 0.0 and self.j2_mode == "secular"

    def _integrate(self, p, t_max, with_stm):
        if self.j2 == 0.0:
            return super()._integrate(p, t_max, with_stm)
        from scipy.integrate import solve_ivp
        y0 = np.concatenate([p, np.eye(6).ravel()]) if with_stm else np.asarray(p, float)
        if with_stm:
            fun = lambda t, y: _geo_rhs(t, y, self.mu, self.j2, self.req)
        else:
            fun = lambda t, y: np.concatenate([y[3:6], -self.mu * y[:3] / np.linalg.norm(y[:3]) ** 3
                                               + j2_acceleration(y[:3], self.mu, self.j2, self.req)])
        return solve_ivp(fun, (0.0, t_max), y0, method="DOP853", rtol=1e-13, atol=1e-12, dense_output=True)

    def spacecraft(self, t, p):
        if not self._secular():
            return super().spacecraft(t, p)
        y = secular_j2_states(np.asarray(p, float), t, self.mu, self.j2, self.req)
        return y[:, :3], y[:, 3:6]

    def state_jacobian(self, t):
        if not self._secular():
            return super().state_jacobian(t)
        t = np.atleast_1d(np.asarray(t, dtype=float))
        J = np.zeros((len(t), 6, 6))
        for k in range(6):
            h = 1e-2 if k < 3 else 1e-6                       # km, km/s: truncation ~ h^2, round-off ~ 1e-16 |x| / h
            dp = np.zeros(6)
            dp[k] = h
            J[:, :, k] = (secular_j2_states(self.p_nom + dp, t, self.mu, self.j2, self.req)
                          - secular_j2_states(self.p_nom - dp, t, self.mu, self.j2, self.req)) / (2 * h)
        return J

    def observer(self, st, t):
        return self.stations[st].state(t)

    def los_direction(self, t):
        r, _ = self.spacecraft(t, self.p_nom)
        return r / np.linalg.norm(r, axis=-1, keepdims=True)

    def right_ascension(self, t):
        r, _ = self.spacecraft(t, self.p_nom)
        return np.arctan2(r[:, 1], r[:, 0])


# ---------------------------------------------------------------- observables
def _geom(model, st, t, p):
    r, v = model.spacecraft(t, p)
    rs, vs = model.observer(st, t)
    d, dv = r - rs, v - vs
    rho = np.linalg.norm(d, axis=-1)
    return d, dv, rho


def h_range(model, st, t, p):
    return _geom(model, st, t, p)[2]


def h_doppler(model, st, t, p):
    d, dv, rho = _geom(model, st, t, p)
    return np.einsum("ij,ij->i", d, dv) / rho


def _chain(model, t, dh_dx):
    """Partials wrt the epoch parameters: (dh/dx)(N,6) times the state transition matrix (N,6,6)."""
    return np.einsum("ni,nij->nj", dh_dx, model.state_jacobian(t))


def dh_range(model, st, t, p):
    """Partials wrt p (physical), shape (N, 6), at the nominal trajectory."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    d, dv, rho = _geom(model, st, t, p)
    u = d / rho[:, None]
    return _chain(model, t, np.concatenate([u, np.zeros_like(u)], axis=1))


def dh_doppler(model, st, t, p):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    d, dv, rho = _geom(model, st, t, p)
    u = d / rho[:, None]
    rr = np.einsum("ij,ij->i", u, dv)
    a = (dv - rr[:, None] * u) / rho[:, None]
    return _chain(model, t, np.concatenate([a, u], axis=1))


C_KMS = 299792.458   # km/s


def h_delta_dor(model, st1, st2, t, p):
    """Geometric delay difference between two stations [s]: (rho_2 - rho_1) / c. The quasar leg of a
    delta-DOR measurement is a known constant and does not depend on the spacecraft state."""
    return (_geom(model, st2, t, p)[2] - _geom(model, st1, t, p)[2]) / C_KMS


def dh_delta_dor(model, st1, st2, t, p):
    """Partials wrt p (physical), shape (N, 1, 6)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    d1, _, r1 = _geom(model, st1, t, p)
    d2, _, r2 = _geom(model, st2, t, p)
    du = (d2 / r2[:, None] - d1 / r1[:, None]) / C_KMS
    return _chain(model, t, np.concatenate([du, np.zeros_like(du)], axis=1))[:, None, :]


def h_angles(model, st, t, p):
    """Topocentric direction of the spacecraft in the model frame: (longitude * cos(latitude), latitude) [rad]
    (the cos factor makes both components equal-sized angles on the sky; it is held fixed in the partials)."""
    d, _, rho = _geom(model, st, t, p)
    lon, lat = np.arctan2(d[:, 1], d[:, 0]), np.arcsin(d[:, 2] / rho)
    return np.stack([lon * np.cos(lat), lat], axis=1)


def dh_angles(model, st, t, p):
    """Partials wrt p (physical), shape (N, 2, 6)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    d, _, rho = _geom(model, st, t, p)
    rxy2 = d[:, 0] ** 2 + d[:, 1] ** 2
    rxy = np.sqrt(rxy2)
    coslat = rxy / rho
    zeros = np.zeros((len(t), 3))
    g_lon = coslat[:, None] * np.stack([-d[:, 1], d[:, 0], np.zeros(len(t))], axis=1) / rxy2[:, None]
    g_lat = np.stack([-d[:, 2] * d[:, 0], -d[:, 2] * d[:, 1], rxy2], axis=1) / (rho ** 2 * rxy)[:, None]
    return np.stack([_chain(model, t, np.concatenate([g, zeros], axis=1)) for g in (g_lon, g_lat)], axis=1)


def dh_target_angles(model, t, p):
    """Partials wrt p of the onboard direction to the flyby planet (longitude * cos(latitude), latitude): shape (N, 2, 6).
    Needs a `FlybyModel`."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    r, _ = model.spacecraft(t, p)
    d = model.planet.state(t)[0] - r
    rho = np.linalg.norm(d, axis=-1)
    rxy2 = d[:, 0] ** 2 + d[:, 1] ** 2
    rxy = np.sqrt(rxy2)
    coslat = rxy / rho
    zeros = np.zeros((len(t), 3))
    g_lon = coslat[:, None] * np.stack([-d[:, 1], d[:, 0], np.zeros(len(t))], axis=1) / rxy2[:, None]
    g_lat = np.stack([-d[:, 2] * d[:, 0], -d[:, 2] * d[:, 1], rxy2], axis=1) / (rho ** 2 * rxy)[:, None]
    return np.stack([_chain(model, t, -np.concatenate([g, zeros], axis=1)) for g in (g_lon, g_lat)], axis=1)


OBSERVABLES = {              # single-station, scalar observables (kept for the Phase 0 tests)
    "range": (h_range, dh_range),
    "doppler": (h_doppler, dh_doppler),
}

# name -> (dim, number of stations, partials(model, *stations, t, p) -> (N, dim, 6))
OBSERVABLE_INFO = {
    "range": (1, 1, lambda m, st, t, p: dh_range(m, st, t, p)[:, None, :]),
    "doppler": (1, 1, lambda m, st, t, p: dh_doppler(m, st, t, p)[:, None, :]),
    "delta_dor": (1, 2, dh_delta_dor),
    "angles": (2, 1, dh_angles),
    "target_angles": (2, 0, dh_target_angles),
}


def observable_partials(model, name, stations, t, p):
    """(N, dim, 6) partials of observable `name` wrt the epoch state p (physical units)."""
    return OBSERVABLE_INFO[name][2](model, *stations, t, p)


# --------------------------------------------------------------------- passes
@dataclass
class Pass:
    station: int
    observable: str
    a: float                 # s
    b: float                 # s
    sigma: float             # per-sample 1-sigma at cadence dt_ref (observable units)
    dt_ref: float = 60.0     # s
    sigma_bias: float | None = None   # per-pass constant bias prior (None: no bias)
    profile: tuple | None = None      # weight factors at uniformly spaced knots over the FULL window (linear
                                      # in between; None: constant 1). Scales w inside the pass.
    b_full: float | None = None       # end of the full window when the pass is truncated at b (knots span a..b_full)
    station2: int | None = None       # second station of a baseline observable (delta-DOR)
    body: int = 0                     # body measured (first body of an inter-body observable); several-body models only
    body2: int | None = None          # second body of an inter-body observable
    group: int = -1                   # shared-bias group (engine only; -1: none)
    group_sigma: float | None = None  # 1-sigma of the shared bias of that group
    latency: float = 0.0              # s, delay before the data are available (core engine only)
    batch: bool = False               # the whole pass arrives at once, `latency` after its end (core engine only)

    @property
    def stations(self):
        return (self.station,) if self.station2 is None else (self.station, self.station2)

    @property
    def w(self):
        return 1.0 / (self.sigma ** 2 * self.dt_ref)

    def factor(self, t):
        """Weight profile factor f(t) at times t (the pass keeps ONE bias whatever f does)."""
        if self.profile is None:
            return np.ones_like(np.asarray(t, float))
        b = self.b if self.b_full is None else self.b_full
        s = (np.asarray(t, float) - self.a) / (b - self.a)
        return np.interp(s, np.linspace(0.0, 1.0, len(self.profile)), np.asarray(self.profile, float))


def _samples(p: Pass, dt):
    n = max(int(np.ceil((p.b - p.a) / dt)), 1)
    h = (p.b - p.a) / n
    t = p.a + (np.arange(n) + 0.5) * h
    return t, h


def _pass_G(model: CruiseModel, p: Pass, dt):
    """q-space partials (N, dim, 6) at the quadrature samples and the sample weights w f(t) h, shape (N,).
    Every component of a vector observable is an independent measurement with the same sigma and its own bias."""
    t, h = _samples(p, dt)
    G = observable_partials(model, p.observable, p.stations, t, model.p_nom) @ prior_matrix(model)
    return G, p.w * p.factor(t) * h


def pass_blocks(model: CruiseModel, p: Pass, dt=30.0, comp=0):
    """Return (Lpp, Lpb, Lbb) information blocks of ONE COMPONENT of a pass in q-space, with the (optional)
    bias parameter explicit and scaled by its prior sigma (b = sigma_bias * q_b), so that
    Lbb = 1 + (sum of weights) * sigma_bias^2. Lpb, Lbb are None if the pass has no bias."""
    G, wt = _pass_G(model, p, dt)
    G = G[:, comp, :]
    WG = wt[:, None] * G
    Lpp = G.T @ WG
    if p.sigma_bias is None:
        return Lpp, None, None
    return Lpp, WG.sum(axis=0) * p.sigma_bias, 1.0 + wt.sum() * p.sigma_bias ** 2


def _component_information(G, wt, sigma_bias):
    """Information of one scalar measurement stream after eliminating its constant bias (centred form)."""
    if sigma_bias is None:
        return G.T @ (wt[:, None] * G)
    W = wt.sum()
    if W <= 0:
        return np.zeros((G.shape[1],) * 2)
    gbar = (wt[:, None] * G).sum(axis=0) / W
    Gc = G - gbar
    beta = 1.0 / sigma_bias ** 2
    return Gc.T @ (wt[:, None] * Gc) + (W * beta / (W + beta)) * np.outer(gbar, gbar)


def pass_information(model: CruiseModel, p: Pass, dt=30.0):
    """Information added by one pass after eliminating its bias (if any).

    Numerically stable centred form: with W = sum of sample weights wt_i and gbar = sum wt_i g_i / W,
    the Schur complement is
        sum wt_i (g_i - gbar)(g_i - gbar)^T  +  [W beta / (W + beta)] gbar gbar^T ,   beta = 1/sigma_bias^2,
    i.e. only the weighted within-pass variation of g counts when the bias is free (beta -> 0).
    A vector observable adds the information of each component (each with its own bias).
    """
    G, wt = _pass_G(model, p, dt)
    return sum(_component_information(G[:, k, :], wt, p.sigma_bias) for k in range(G.shape[1]))


@dataclass
class Event:
    """A discrete measurement (point mass in time): delta-DOR session, optical image, ...
    `sigma` is the 1-sigma of each component in observable units; events carry no separate bias."""
    observable: str
    stations: tuple
    t: float
    sigma: float
    body: int = 0           # index of the body observed (multi-body scenarios; the reference solver handles body 0)
    latency: float = 0.0    # s, delay before the event is available (core engine only)


def event_information(model, ev: Event):
    G = observable_partials(model, ev.observable, tuple(ev.stations), np.array([ev.t]), model.p_nom)[0]
    G = G @ prior_matrix(model)
    return G.T @ G / ev.sigma ** 2


def information(model: CruiseModel, passes, dt=30.0, events=()):
    """Total information in q-space (prior = identity), per-pass biases eliminated."""
    L = np.eye(6)
    for ps in passes:
        L = L + pass_information(model, ps, dt)
    for ev in events:
        L = L + event_information(model, ev)
    return L


def covariance_augmented(model: CruiseModel, passes, dt=30.0, events=()):
    """Brute-force route: build the full normal matrix with one explicit (prior-scaled) bias
    parameter per biased pass component and invert it. Returns the (6,6) q-space covariance of the state."""
    dims = [OBSERVABLE_INFO[ps.observable][0] for ps in passes]
    nb = sum(d for ps, d in zip(passes, dims) if ps.sigma_bias is not None)
    L = np.zeros((6 + nb, 6 + nb))
    L[:6, :6] = np.eye(6)
    for ev in events:
        L[:6, :6] += event_information(model, ev)
    k = 0
    for ps, d in zip(passes, dims):
        for comp in range(d):
            Lpp, Lpb, Lbb = pass_blocks(model, ps, dt, comp)
            L[:6, :6] += Lpp
            if Lpb is not None:
                L[:6, 6 + k] += Lpb
                L[6 + k, :6] += Lpb
                L[6 + k, 6 + k] += Lbb  # includes the unit prior of the scaled bias
                k += 1
    return np.linalg.inv(L)[:6, :6]


def covariance(model, passes, dt=30.0, events=()):
    return np.linalg.inv(information(model, passes, dt, events))


def covariance_mp(model, passes, dt=20.0, dps=50, events=()):
    """High-precision (mpmath) version of `covariance`, for validation only (slow).

    The sensitivities come from the float64 partials (their errors, ~1e-12 relative at worst, only
    perturb the weak-direction information at the 1e-6 level or below); the accumulation of the
    centred normal matrix and its inversion are done in `dps`-digit arithmetic. Needed because the
    normal matrix reaches condition numbers ~1e14 right after the first pass, where float64
    accumulation + inversion is off by ~1e-2 (found in Phase 1a). Returns the q-space covariance.
    """
    import mpmath as mp
    mp.mp.dps = dps
    n = 6
    L = mp.eye(n)
    for p in passes:
        t, h = _samples(p, dt)
        Gall = observable_partials(model, p.observable, p.stations, t, model.p_nom) @ prior_matrix(model)
        wts = [mp.mpf(float(p.w)) * mp.mpf(float(f)) * mp.mpf(float(h)) for f in p.factor(t)]
        W = sum(wts)
        if W == 0:
            continue
        sb2 = mp.mpf(0) if p.sigma_bias is None else mp.mpf(float(p.sigma_bias)) ** 2
        f = W / (1 + W * sb2)
        for comp in range(Gall.shape[1]):
            Gm = [[mp.mpf(float(x)) for x in row] for row in Gall[:, comp, :]]
            gbar = [sum(wk * g[j] for wk, g in zip(wts, Gm)) / W for j in range(n)]
            for wk, g in zip(wts, Gm):
                gc = [g[j] - gbar[j] for j in range(n)]
                for i in range(n):
                    for j in range(n):
                        L[i, j] += wk * gc[i] * gc[j]
            for i in range(n):
                for j in range(n):
                    L[i, j] += f * gbar[i] * gbar[j]
    for ev in events:
        Ge = observable_partials(model, ev.observable, tuple(ev.stations), np.array([ev.t]), model.p_nom)[0] @ prior_matrix(model)
        for row in Ge:
            gm = [mp.mpf(float(x)) for x in row]
            for i in range(n):
                for j in range(n):
                    L[i, j] += gm[i] * gm[j] / mp.mpf(float(ev.sigma)) ** 2
    P = L ** -1
    return np.array([[float(P[i, j]) for j in range(n)] for i in range(n)])


def state_covariance(model, Pq, t):
    """Physical-space covariance of the spacecraft state at time t (6x6)."""
    S = prior_matrix(model)
    J = model.state_jacobian(np.array([t]))[0]
    return J @ S @ Pq @ S.T @ J.T


def knowledge_from_covariance(model, Pq, t):
    """(sigma_los, sigma_sky) position knowledge [km]: line of sight = Earth-spacecraft direction at t."""
    P = state_covariance(model, Pq, t)[:3, :3]
    u = model.los_direction(np.array([t]))[0]
    los = float(np.sqrt(u @ P @ u))
    return los, float(np.sqrt(max(np.trace(P) - los ** 2, 0.0)))


def rtn_from_covariance(model, Pq, t):
    """(sigma_R, sigma_T, sigma_N) position knowledge [km]: radial, along-track, cross-track of the nominal
    trajectory at t (R = r/|r|, N = r x v/|r x v|, T = N x R)."""
    P = state_covariance(model, Pq, t)[:3, :3]
    r, v = (x[0] for x in model.spacecraft(np.array([t]), model.p_nom))
    R = r / np.linalg.norm(r)
    N = np.cross(r, v)
    N /= np.linalg.norm(N)
    A = np.stack([R, np.cross(N, R), N])
    return tuple(float(x) for x in np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", A, P, A), 0.0)))


# ------------------------------------------------------------------ test scenario
def demo_model(n_stations=1):
    """~0.5 AU cruise; spacecraft direction RA 45 deg, Dec 20 deg."""
    ra, dec = np.deg2rad(45.0), np.deg2rad(20.0)
    u = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    r0 = 7.5e7 * u
    v0 = np.array([4.0, -6.0, 3.0])  # km/s
    sts = [Station(lat=np.deg2rad(40.0), lon0=0.0),
           Station(lat=np.deg2rad(-35.0), lon0=np.deg2rad(148.0)),
           Station(lat=np.deg2rad(40.4), lon0=np.deg2rad(-4.2))][:n_stations]
    return CruiseModel(p_nom=np.concatenate([r0, v0]),
                       prior_sigma=np.array([1e3] * 3 + [1e-3] * 3),
                       stations=sts)
