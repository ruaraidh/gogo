"""Orbital dynamics in JAX (float64): universal-variable Kepler propagation and a simple Earth orbit.

Everything is differentiable by forward mode: the Kepler equation is solved with a fixed number of
Newton iterations (no data-dependent control flow), so `jacfwd` gives the state transition matrix.
After convergence the derivative of the unrolled iteration equals the implicit-function derivative.
"""
from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp

MU_SUN = 1.32712440018e11   # km^3/s^2
AU = 1.495978707e8          # km
MU_EARTH = 398600.4418      # km^3/s^2

# Taylor coefficients of the Stumpff functions: C(z) = sum (-z)^k / (2k+2)!, S(z) = sum (-z)^k / (2k+3)!
_C_COEF = [1.0 / math.factorial(2 * k + 2) for k in range(12)]
_S_COEF = [1.0 / math.factorial(2 * k + 3) for k in range(12)]


def _horner(coefs, x):
    acc = jnp.zeros_like(x)
    for c in reversed(coefs):
        acc = c + x * acc
    return acc


def stumpff(z):
    """Stumpff functions C(z), S(z): series for |z| < 1 (no 0/0, smooth derivatives), closed forms outside."""
    small = jnp.abs(z) < 1.0
    zz = jnp.where(small, z, 0.0)
    C_ser, S_ser = _horner(_C_COEF, -zz), _horner(_S_COEF, -zz)
    zs = jnp.where(small, 4.0, z)               # safe argument for the closed forms
    sq = jnp.sqrt(jnp.abs(zs))
    pos = zs > 0
    C_big = jnp.where(pos, (1.0 - jnp.cos(sq)) / zs, (jnp.cosh(sq) - 1.0) / (-zs))
    S_big = jnp.where(pos, (sq - jnp.sin(sq)) / sq ** 3, (jnp.sinh(sq) - sq) / sq ** 3)
    return jnp.where(small, C_ser, C_big), jnp.where(small, S_ser, S_big)


def kepler_iterations(t_max_s: float) -> int:
    """Newton iterations needed (to ~1e-13 in the STM) for arcs up to t_max: the guess is poor on long arcs."""
    d = t_max_s / 86400.0
    return 8 if d <= 20 else 12 if d <= 45 else 18 if d <= 60 else 30


def geo_iterations(t_max_s: float) -> int:
    """Newton iterations for an Earth orbiter (days of arc, many revolutions; starting guess chi0 ~ dt)."""
    d = t_max_s / 86400.0
    return 16 if d <= 3 else 24 if d <= 8 else 32


def _hyperbolic_guess(r0, v0, r0n, alpha, dt, mu):
    """chi0 = sqrt(-a) (H - H0) from the hyperbolic Kepler equation e sinh H - H = M (safe, smooth values where alpha >= 0)."""
    hyp = alpha < -1e-12
    ma = -1.0 / jnp.where(hyp, alpha, -1.0)                       # |a|
    X = r0n / ma + 1.0                                            # e cosh H0
    Y = (r0 @ v0) / jnp.sqrt(mu * ma)                             # e sinh H0
    X = jnp.where(hyp, X, 2.0)
    Y = jnp.where(hyp, Y, 0.0)
    e = jnp.sqrt(jnp.maximum(X * X - Y * Y, 1.0 + 1e-12))
    H0 = 0.5 * jnp.log((X + Y) / jnp.maximum(X - Y, 1e-300))
    M = (Y - H0) + jnp.sqrt(mu / ma ** 3) * dt                    # M = e sinh H0 - H0 + n dt
    H = jnp.arcsinh(M / e)
    H = jax.lax.fori_loop(0, 8, lambda _, H: H - (e * jnp.sinh(H) - H - M) / (e * jnp.cosh(H) - 1.0), H)
    return jnp.sqrt(ma) * (H - H0)


def kepler_propagate(r0, v0, dt, mu, n_iter: int = 18, hyperbolic: bool = False):
    """Two-body propagation of (r0, v0) over dt with universal variables. Returns (r, v).

    Elliptic orbits start from chi0 = sqrt(mu) alpha dt. With `hyperbolic=True` the starting value of a hyperbolic arc
    (alpha < 0) comes from the hyperbolic Kepler equation, which converges in a few iterations for the long arcs of a
    flyby (the coarse guess does not); elliptic arcs are unaffected."""
    sqmu = jnp.sqrt(mu)
    r0n = jnp.sqrt(r0 @ r0)
    alpha = 2.0 / r0n - (v0 @ v0) / mu
    sig0 = (r0 @ v0) / sqmu
    chi_ell = sqmu * dt * alpha
    chi_hyp = _hyperbolic_guess(r0, v0, r0n, alpha, dt, mu) if hyperbolic else sqmu * dt / r0n
    chi0 = jnp.where(alpha > 1e-9, chi_ell, jnp.where(alpha < -1e-12, chi_hyp, sqmu * dt / r0n))

    def body(_, chi):
        z = alpha * chi * chi
        C, S = stumpff(z)
        F = sig0 * chi * chi * C + (1.0 - alpha * r0n) * chi ** 3 * S + r0n * chi - sqmu * dt
        dF = chi * chi * C + sig0 * chi * (1.0 - z * S) + r0n * (1.0 - z * C)       # = r: the exact derivative (Newton, quadratic)
        return chi - F / dF

    chi = jax.lax.fori_loop(0, n_iter, body, chi0)
    z = alpha * chi * chi
    C, S = stumpff(z)
    f = 1.0 - chi * chi * C / r0n
    g = dt - chi ** 3 * S / sqmu
    r = f * r0 + g * v0
    rn = jnp.sqrt(r @ r)
    fdot = sqmu / (rn * r0n) * (z * S - 1.0) * chi
    gdot = 1.0 - chi * chi * C / rn
    return r, fdot * r0 + gdot * v0


def planet_state(t, el):
    """A planet on a Kepler orbit about the Sun: heliocentric (r, v) in the ecliptic frame. `el` = [a, e, inc, node, varpi,
    lam0, mu_sun] (angles in rad; varpi = node + argument of perihelion = longitude of perihelion; lam0 = mean longitude at t = 0)."""
    a, e, inc, node, varpi, lam0, mu = el[0], el[1], el[2], el[3], el[4], el[5], el[6]
    n = jnp.sqrt(mu / a ** 3)
    M = jnp.mod(lam0 - varpi + n * t, 2.0 * jnp.pi)
    E = jax.lax.fori_loop(0, 10, lambda _, E: E - (E - e * jnp.sin(E) - M) / (1.0 - e * jnp.cos(E)), M)
    c, s = jnp.cos(E), jnp.sin(E)
    q = jnp.sqrt(1.0 - e * e)
    fac = a * n / (1.0 - e * c)
    po, vo = jnp.stack([a * (c - e), a * q * s, 0.0 * s]), jnp.stack([-fac * s, fac * q * c, 0.0 * s])
    w = varpi - node
    Rz = lambda x: jnp.stack([jnp.stack([jnp.cos(x), -jnp.sin(x), 0.0 * x]), jnp.stack([jnp.sin(x), jnp.cos(x), 0.0 * x]),
                              jnp.stack([0.0 * x, 0.0 * x, 1.0 + 0.0 * x])])
    Rx = jnp.stack([jnp.array([1.0, 0.0, 0.0]) + 0.0 * inc, jnp.stack([0.0 * inc, jnp.cos(inc), -jnp.sin(inc)]),
                    jnp.stack([0.0 * inc, jnp.sin(inc), jnp.cos(inc)])])
    Q = Rz(node) @ Rx @ Rz(w)
    return Q @ po, Q @ vo


def earth_state(t, a, e, varpi, lam0, mu):
    """Earth on a Kepler orbit in the ecliptic plane: heliocentric (r, v), ecliptic frame."""
    n = jnp.sqrt(mu / a ** 3)
    M = jnp.mod(lam0 - varpi + n * t, 2.0 * jnp.pi)
    E = jax.lax.fori_loop(0, 10, lambda _, E: E - (E - e * jnp.sin(E) - M) / (1.0 - e * jnp.cos(E)), M)
    c, s = jnp.cos(E), jnp.sin(E)
    q = jnp.sqrt(1.0 - e * e)
    fac = a * n / (1.0 - e * c)
    xo, yo = a * (c - e), a * q * s
    vxo, vyo = -fac * s, fac * q * c
    cw, sw = jnp.cos(varpi), jnp.sin(varpi)
    zero = 0.0 * xo
    r = jnp.stack([cw * xo - sw * yo, sw * xo + cw * yo, zero])
    v = jnp.stack([cw * vxo - sw * vyo, sw * vxo + cw * vyo, zero])
    return r, v


def ecliptic_from_equatorial(eps):
    """Rotation M with r_ecl = M r_eq (obliquity eps about the common x axis)."""
    c, s = jnp.cos(eps), jnp.sin(eps)
    o, z = jnp.ones_like(c), jnp.zeros_like(c)
    return jnp.stack([jnp.stack([o, z, z]), jnp.stack([z, c, s]), jnp.stack([z, -s, c])])


def _rotate(axis, ang, x):
    """Rodrigues rotation of x about the unit vector `axis` by `ang` [rad]."""
    c, s_ = jnp.cos(ang), jnp.sin(ang)
    return x * c + jnp.cross(axis, x) * s_ + axis * (axis @ x) * (1.0 - c)


def kepler_j2_propagate(r0, v0, dt, mu, n_iter, j2, req):
    """Two-body propagation with the first-order SECULAR J2 of an oblate central body (pole along z), returns (r, v).

    The orbit is a Kepler orbit whose plane turns about z at the node rate, whose apsidal line turns about the orbit normal
    at the rate of the argument of perigee, and whose mean anomaly advances at the J2-corrected rate (a, e, i constant):
    r = Rz(raan_dot dt) Rh(argp_dot dt) r_kepler(dt M_dot / n), and the same rotation of the velocity. Same map as the
    element form (`gogo.reference.secular_j2_states`) but made of rotations, so there is no singularity for e = 0 or i = 0
    and forward-mode autodiff gives the state transition matrix, including the differential drift of the angles with
    a, e, i. The epoch state is p exactly (dt = 0). Short-period J2 terms are not modelled."""
    h = jnp.cross(r0, v0)
    hn2 = h @ h
    hn = jnp.sqrt(hn2)
    hh = h / hn
    p = hn2 / mu
    alpha = 2.0 / jnp.sqrt(r0 @ r0) - (v0 @ v0) / mu                  # 1 / a
    n = jnp.sqrt(mu * alpha ** 3)
    eta = jnp.sqrt(jnp.clip(p * alpha, 0.0, 1.0))                      # sqrt(1 - e^2)
    ci = hh[2]
    k = j2 * (req / p) ** 2
    raan_dot = -1.5 * n * k * ci
    argp_dot = 0.75 * n * k * (5.0 * ci * ci - 1.0)
    m_ratio = 1.0 + 0.75 * k * eta * (3.0 * ci * ci - 1.0)             # M_dot / n
    r, v = kepler_propagate(r0, v0, dt * m_ratio, mu, n_iter)
    ez = jnp.array([0.0, 0.0, 1.0])
    r, v = _rotate(hh, argp_dot * dt, r), _rotate(hh, argp_dot * dt, v)
    return _rotate(ez, raan_dot * dt, r), _rotate(ez, raan_dot * dt, v)
