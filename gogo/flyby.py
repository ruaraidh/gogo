"""Phase 6: flybys (patched conic). Mission design of a generic flyby, B-plane knowledge, amplification across the encounter
and a linearity check.

The dynamics are a chain in `gogo.core` (`core.compile._flyby`): heliocentric two-body arc, planetocentric hyperbola between two fixed
patch epochs, heliocentric arc again. Here:

- `design(scn)`: from `FlybySettings` (planet, encounter epoch, v_inf, approach direction, B-plane aim) the nominal planetocentric
  hyperbola, the patch epochs and the heliocentric state at the epoch t = 0 by backward propagation.
- `bplane(x, mu, t)`: (B.T, B.R, time of periapsis) of a planetocentric state, differentiable.
- `bplane_knowledge`, `bplane_evolution`: covariance of (B.T, B.R, T_p) given the data up to t.
- `amplification`: state transition across the planetocentric arc.
- `linearity_check`: Monte Carlo of the non-linear map against the linear covariance.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from . import epoch
from . import reference as ref
from .core.dynamics import MU_SUN, kepler_propagate, planet_state
from .model import earth_lam0_deg
from .settings import PLANETS, DAY, HOUR, Scenario

K_ECL = np.array([0.0, 0.0, 1.0])

_kepler = jax.jit(kepler_propagate, static_argnames=("n_iter", "hyperbolic"))
_planet = jax.jit(planet_state)
_DESIGNS: dict = {}


def planet_orbit(scn: Scenario, planet: str | None = None, lam0_deg: float | None = None):
    """(PlanetOrbit, mu_planet, radius, soi) of a planet: the flyby planet of the scenario, or `planet` (with `lam0_deg`, its mean longitude at the
    start, default from the date). The Earth is the Earth of the scenario."""
    if planet is None:
        planet, lam0_deg = scn.flyby.planet, scn.flyby.lam0_deg
    P = PLANETS[planet]
    if planet == "earth":
        e = scn.earth
        po = ref.PlanetOrbit(a=e.a_au * ref.AU, e=e.e, varpi=np.radians(e.varpi_deg), lam0=np.radians(earth_lam0_deg(scn)))
    else:
        lam0 = epoch.mean_longitude_deg(planet, scn.start_epoch) if lam0_deg is None else lam0_deg
        po = ref.PlanetOrbit(a=P["a_au"] * ref.AU, e=P["e"], inc=np.radians(P["inc_deg"]), node=np.radians(P["node_deg"]),
                             varpi=np.radians(P["varpi_deg"]), lam0=np.radians(lam0))
    return po, P["mu"], P["radius_km"], P["soi_km"]


# --------------------------------------------------------------------------------------------------- B-plane
def bplane_axes(S, k=None):
    """T = S x k / |S x k| (k: ecliptic north, in the axes of S; default the ecliptic pole of ecliptic axes) and R = S x T for an incoming
    asymptote direction S."""
    k = jnp.asarray(K_ECL if k is None else k)
    T = jnp.cross(S, k)
    T = T / jnp.linalg.norm(T)
    return T, jnp.cross(S, T)


def hyperbola(x, mu):
    """Elements of the planetocentric hyperbola of the state x = [r, v]: dict(a_abs, e, S (incoming asymptote), h_hat, p_hat, q_hat, rp)."""
    r, v = x[:3], x[3:6]
    rn = jnp.sqrt(r @ r)
    h = jnp.cross(r, v)
    hh = h / jnp.linalg.norm(h)
    ev = jnp.cross(v, h) / mu - r / rn
    e = jnp.sqrt(ev @ ev)
    ma = -1.0 / (2.0 / rn - (v @ v) / mu)
    ph = ev / e
    qh = jnp.cross(hh, ph)
    s2 = jnp.sqrt(jnp.maximum(e * e - 1.0, 1e-300))
    S = ph / e + s2 / e * qh
    return dict(a_abs=ma, e=e, S=S, h_hat=hh, p_hat=ph, q_hat=qh, rp=ma * (e - 1.0), s2=s2)


def bplane(x, mu, t=0.0, k=None):
    """B-plane coordinates of the hyperbola of the planetocentric state x [km, km/s] observed at time t [s]:
    (B.T, B.R) [km] and the time of periapsis passage T_p [s] (the linearised time of flight). Differentiable."""
    h = hyperbola(x, mu)
    r, v = x[:3], x[3:6]
    Bvec = h["a_abs"] * h["s2"] * jnp.cross(h["S"], h["h_hat"])
    T, R = bplane_axes(h["S"], k)                            # k: the ecliptic pole in the axes of x (default: x in ecliptic axes)
    Y = (r @ v) / jnp.sqrt(mu * h["a_abs"])                  # e sinh(H)
    H = jnp.arcsinh(Y / h["e"])
    tau = jnp.sqrt(h["a_abs"] ** 3 / mu) * (Y - H)           # time since periapsis (negative before it)
    return jnp.stack([Bvec @ T, Bvec @ R, t - tau])


# ------------------------------------------------------------------------------------------------ design
@dataclass
class FlybyDesign:
    p0: np.ndarray            # heliocentric ecliptic state at t = 0 [km, km/s]
    planet: ref.PlanetOrbit
    mu_planet: float
    radius_km: float
    t_in: float               # patch epochs [s]
    t_out: float
    t_peri: float             # epoch of the periapsis [s]
    x_in: np.ndarray          # planetocentric state at t_in
    S: np.ndarray             # incoming asymptote direction (ecliptic)
    T: np.ndarray
    R: np.ndarray
    b_t_km: float
    b_r_km: float
    periapsis_km: float       # planetocentric periapsis radius
    e: float
    v_inf_kms: float
    turn_deg: float           # turn angle of the hyperbola


def design(scn: Scenario) -> FlybyDesign:
    """Nominal flyby of a scenario (cached per scenario: the design is called often)."""
    try:
        key = (scn.flyby, scn.earth)
        hash(key)
    except TypeError:
        return _design(scn)
    if key not in _DESIGNS:
        _DESIGNS[key] = _design(scn)
    return _DESIGNS[key]


def _design(scn: Scenario) -> FlybyDesign:
    fl = scn.flyby
    if fl is None:
        raise ValueError("the scenario has no flyby")
    po, mu_p, radius, soi = planet_orbit(scn)
    t_enc = fl.encounter_day * DAY
    rp_, vp_ = (x[0] for x in po.state(t_enc))
    rh, nh = rp_ / np.linalg.norm(rp_), np.cross(rp_, vp_)
    nh = nh / np.linalg.norm(nh)
    th = np.cross(nh, rh)
    az, el = np.radians(fl.approach_az_deg), np.radians(fl.approach_el_deg)
    S = np.cos(el) * (np.cos(az) * th + np.sin(az) * rh) + np.sin(el) * nh
    T, R = (np.asarray(x) for x in bplane_axes(jnp.asarray(S)))
    Bv = fl.b_t_km * T + fl.b_r_km * R
    B = np.linalg.norm(Bv)
    vinf = fl.v_inf_kms
    a_abs = mu_p / vinf ** 2
    e = np.sqrt(1.0 + (B / a_abs) ** 2)
    hh = np.cross(Bv / B, S) if B > 0 else np.cross(T, S)
    c, s2 = 1.0 / e, np.sqrt(e * e - 1.0) / e
    ph = c * S - s2 * np.cross(hh, S)
    qh = np.cross(hh, ph)
    rper = a_abs * (e - 1.0)
    x_peri = np.concatenate([rper * ph, np.sqrt(mu_p * (e + 1.0) / rper) * qh])
    rpatch = soi if fl.patch_radius_km is None else fl.patch_radius_km
    Hp = np.arccosh((rpatch / a_abs + 1.0) / e)
    tau = np.sqrt(a_abs ** 3 / mu_p) * (e * np.sinh(Hp) - Hp)
    t_in, t_out = t_enc - tau, t_enc + tau
    if t_in <= 0:
        raise ValueError(f"the planetocentric arc starts {t_in / DAY:.2f} d after the epoch: increase encounter_day (> {tau / DAY:.2f} d)")
    kp = lambda x0, dt, mu: np.concatenate([np.asarray(z) for z in _kepler(jnp.asarray(x0[:3]), jnp.asarray(x0[3:]), dt, mu, 30, True)])
    x_in = kp(x_peri, -tau, mu_p)
    xh_in = x_in + np.concatenate([np.asarray(z) for z in _planet(t_in, _planet_array(po, mu_p))])
    p0 = kp(xh_in, -t_in, MU_SUN)
    turn = 2.0 * np.degrees(np.arcsin(1.0 / e))
    return FlybyDesign(p0, po, mu_p, radius, t_in, t_out, t_enc, x_in, S, T, R, fl.b_t_km, fl.b_r_km, rper, e, vinf, turn)


def _planet_array(po, mu_p):
    return jnp.asarray([po.a, po.e, po.inc, po.node, po.varpi, po.lam0, po.mu, mu_p], float)


# ------------------------------------------------------------------------------------------------ B-plane knowledge
@dataclass
class BPlaneKnowledge:
    t: np.ndarray             # epochs [s]
    nominal: np.ndarray       # (3,) B.T, B.R [km], T_p [s]
    cov: np.ndarray           # (T, 3, 3) covariance of (B.T, B.R, T_p) [km, km, s]
    S: np.ndarray             # incoming asymptote
    T: np.ndarray
    R: np.ndarray

    @property
    def sigma_bt(self): return np.sqrt(self.cov[..., 0, 0])
    @property
    def sigma_br(self): return np.sqrt(self.cov[..., 1, 1])
    @property
    def sigma_tof(self): return np.sqrt(self.cov[..., 2, 2])

    @property
    def sigma_b(self):
        """RSS of the two B-plane components [km] (the size of the B-plane error)."""
        return np.sqrt(self.cov[..., 0, 0] + self.cov[..., 1, 1])

    def as_evolution(self, scn: Scenario, quantity: str = "b"):
        """`scenario.Evolution` with the chosen B-plane quantity ('bt', 'br', 'b', 'tof') in `sigma_sky`, to reuse the plot conventions
        of `viz.plot_evolution` (solid in passes, light between, markers at pass edges, diamonds at events)."""
        from . import scenario as sc
        y = {"bt": self.sigma_bt, "br": self.sigma_br, "b": self.sigma_b, "tof": self.sigma_tof}[quantity]
        return sc.Evolution(self.t, y, y, sc.all_windows(scn), events=[e.t for e in sc.build_events(scn)])

    def table(self) -> str:
        """The B-plane knowledge at the last epoch (1-sigma of B.T, B.R and the time of periapsis, and the ellipse)."""
        a, b, ang = self.ellipse()
        return (f"B-plane at day {self.t[-1] / 86400.0:.2f}: nominal B.T {self.nominal[0]:.1f} km, B.R {self.nominal[1]:.1f} km, T_p {self.nominal[2]:.0f} s\n"
                f"  1-sigma: B.T {self.sigma_bt[-1]:.4g} km, B.R {self.sigma_br[-1]:.4g} km, T_p {self.sigma_tof[-1]:.4g} s; "
                f"ellipse {a:.4g} x {b:.4g} km at {np.degrees(ang):.1f} deg from T")

    def plot(self):
        """The 1-sigma ellipse of the B-plane at the last epoch around the nominal point; with several epochs, the size of the error through time."""
        import matplotlib.pyplot as plt
        from . import viz
        viz.apply_style()
        n = 1 if len(self.t) < 2 else 2
        fig, ax = plt.subplots(1, n, figsize=(5.5 * n, 4.5), constrained_layout=True)
        ax = np.atleast_1d(ax)
        a, b, ang = self.ellipse()
        th = np.linspace(0.0, 2.0 * np.pi, 200)
        e = np.stack([a * np.cos(th), b * np.sin(th)])
        c, s = np.cos(ang), np.sin(ang)
        e = np.array([[c, -s], [s, c]]) @ e
        ax[0].plot(self.nominal[0] + e[0], self.nominal[1] + e[1], color=viz.COLORS[0], lw=2)
        ax[0].plot([self.nominal[0]], [self.nominal[1]], "o", color=viz.COLORS[0])
        ax[0].set_aspect("equal")
        ax[0].set_xlabel("B.T [km]")
        ax[0].set_ylabel("B.R [km]")
        ax[0].set_title("B-plane, 1-sigma ellipse")
        if n == 2:
            ax[1].plot(self.t / 86400.0, self.sigma_b, color=viz.COLORS[0], lw=2)
            ax[1].set_yscale("log")
            ax[1].set_xlabel("days since epoch")
            ax[1].set_ylabel("sigma B [km]")
            ax[1].set_title("Size of the B-plane error")
        return fig

    def ellipse(self, i=-1):
        """(semi-major, semi-minor [km], angle of the major axis from T towards R [rad]) of the 1-sigma B-plane ellipse at sample i."""
        C = self.cov[i][:2, :2]
        w, V = np.linalg.eigh(C)
        return np.sqrt(w[1]), np.sqrt(max(w[0], 0.0)), float(np.arctan2(V[1, 1], V[0, 1]))


def bplane_knowledge(scn: Scenario, t=None) -> BPlaneKnowledge:
    """Covariance of the B-plane coordinates and the time of periapsis given the data up to t (default: the end of the scenario); impulses in
    the planetocentric arc are included (`gogo.core.bplane`)."""
    from .core import bplane as _b
    return _b.bplane_knowledge(scn, t)


def bplane_evolution(scn: Scenario, t_grid=None, grid_hours: float = 6.0) -> BPlaneKnowledge:
    """B-plane knowledge on a time grid (default every `grid_hours` and at the start and end of every pass): the parameter covariance mapped
    directly to the B-plane (`gogo.core.bplane`)."""
    from .core import bplane as _b
    return _b.bplane_evolution(scn, t_grid, grid_hours)


# ------------------------------------------------------------------------------------------ amplification
@dataclass
class Amplification:
    phi: np.ndarray           # (6, 6) state transition matrix from t_in to t_out (heliocentric, km and km/s)
    position_gain: float      # spectral norm of the position block d r(t_out) / d r(t_in)
    velocity_gain: float      # spectral norm of the velocity block d v(t_out) / d v(t_in)
    coupling: float           # spectral norm of d r(t_out) / d v(t_in) [s]
    singular_values: np.ndarray

    def table(self) -> str:
        return (f"position gain {self.position_gain:.4g}, velocity gain {self.velocity_gain:.4g}, coupling {self.coupling:.4g} s; "
                f"singular values {np.array2string(self.singular_values, precision=4)}")


def amplification(scn: Scenario) -> Amplification:
    """How the planetocentric arc maps an error at the entry patch into the exit patch: the state transition matrix across the
    encounter and its norms. The position gain is the amplification of the position error by the flyby."""
    from .core import bplane as _b
    return _b.amplification(scn)


# ------------------------------------------------------------------------------------------ linearity check
@dataclass
class Linearity:
    output: str
    t: float
    n: int
    sigma_lin: np.ndarray     # (m,) linear 1-sigma of the output components
    sigma_mc: np.ndarray      # (m,) sample standard deviation of the non-linear map
    bias: np.ndarray          # (m,) mean of (non-linear - nominal)
    index: float              # rms of (non-linear - linear) over the samples / rms of the linear deviation: 0 = linear
    impact_fraction: float    # fraction of samples with a periapsis radius below the planet radius
    linear: bool              # index below the tolerance used
    ok: bool                  # linear and no sample hits the planet

    def table(self) -> str:
        lines = [f"linearity check of the {self.output} at day {self.t / 86400.0:.2f}, {self.n} samples: index {self.index:.3g} ({'linear' if self.linear else 'NOT linear'}), "
                 f"impact fraction {self.impact_fraction:.3g}, {'ok' if self.ok else 'not ok'}", " component   linear sigma   Monte Carlo sigma   mean shift"]
        lines += [f"{k:10d}   {a:12.4g}   {b:17.4g}   {c:10.4g}" for k, (a, b, c) in enumerate(zip(self.sigma_lin, self.sigma_mc, self.bias))]
        return "\n".join(lines)


def linearity_check(scn: Scenario, t: float | None = None, output: str = "bplane", t_after: float | None = None,
                    n: int = 4000, seed: int = 0, tol: float = 0.1) -> Linearity:
    """Compare the linear covariance with a Monte Carlo of the non-linear map. At epoch `t` the parameters have covariance Pq (the
    knowledge given the data up to t); draw n samples, map each non-linearly (the full patched-conic propagation) to the
    B-plane (`output="bplane"`: B.T, B.R [km], T_p [s]) or to the state at `t_after` (`output="state"`), and compare with the linear
    prediction J q. `index` is the rms of the difference over the rms of the linear deviation: below `tol` the linear analysis is
    trustworthy at that epoch (`linear`); `ok` also requires that no sample hits the planet. The index is large where the knowledge is
    still poor and the map is non-linear (typically the state after a close flyby): the tool then flags the linear covariance as
    unreliable. The map to the B-plane is usually much more linear than the map to the post-flyby state."""
    from .core import bplane as _b
    return _b.linearity_check(scn, t, output, t_after, n, seed, tol)
