"""Proximity operations around a small body (asteroid): spacecraft relative to the body on the numerical backend, body on an
uncertain heliocentric Kepler orbit, GM and Cr estimated.

Structure (see `docs/principles/proximity.md`):

* two bodies in the engine, state [spacecraft, body] heliocentric ecliptic (12). Body 0 = spacecraft, body 1 = the small body,
  so the existing machinery applies unchanged: ground range/Doppler of body 0, inter-body links `LinkSettings("spacecraft", "asteroid")` (lidar
  range = `range_sigma_km`, optical bearing to the body centre = `angle_sigma_rad`, range rate), relative knowledge
  `Evolution.relative("asteroid", "spacecraft")`, correlations, Monte Carlo of dropouts, optimiser...
* parameters p = [relative epoch state (6), GM, Cr, body epoch state (6), shared-bias slots]. The relative arc (point-mass
  gravity of the body + cannonball SRP, Sun direction from the nominal orbit of the body) is integrated once with the sensitivities to its epoch
  state, GM and Cr (`gogo.core.numeric`) and cached; the body arc is the closed-form Kepler propagation (autodiff STM).
  Heliocentric spacecraft state = body state + relative state, so ground tracking sees both and the optical/lidar data only
  the relative one: they separate the two.
* The solar tide on the relative motion (Sun as third body) is not included; the Sun direction of the SRP follows the nominal
  orbit of the body (its uncertainty does not enter the force).

A proximity `Scenario` (`small_body=`, spacecraft with `dynamics='proximity'`) compiles in `gogo.core.compile` (a cached numeric arc for the relative motion
and a Kepler arc for the body); its nominal geometry is the core's own (`gogo.core.nominal`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import jax.numpy as jnp

from . import reference as ref
from .settings import (EarthSettings, Scenario, SpacecraftSettings, DAY)

@dataclass(frozen=True)
class AsteroidSettings:
    """INTERNAL engine description of a proximity pair (build it with `asteroid_view(small_body, spacecraft)`; the public settings are
    `SmallBodySettings` and `SpacecraftSettings` with `dynamics='proximity'`). The spacecraft moves around the body: the spacecraft moves in the gravity field of the body (point mass, GM estimated) with
    cannonball solar radiation pressure (scale Cr estimated), the body is on a heliocentric Kepler orbit with an UNCERTAIN state.
    Build the scenario with `gogo.proximity.make_scenario`. Frames: heliocentric ecliptic J2000 for the body, axes parallel to it
    (centred on the body) for the spacecraft; km, km/s, degrees.

    Body orbit at the epoch: `elements` = (a [AU], e, i, Omega, omega, M [deg]) or `state_km_kms` = (x, y, z, vx, vy, vz).
    Its prior: `elements_sigma` = (a [km], e, i, Omega, omega, M [deg]) or `covariance` (6x6, km and km/s) or, failing both,
    `position_sigma_km`, `velocity_sigma_kms` per axis.

    Spacecraft relative to the body: `rel_elements` = (a [km], e, i, Omega, omega, M [deg]) about the body (with the nominal GM) or
    `rel_state_km_kms` = (x, y, z, vx, vy, vz). Prior likewise: `rel_elements_sigma` (a [km], e, ...), `rel_covariance`, or
    `rel_position_sigma_km`, `rel_velocity_sigma_kms`.

    Dynamics parameters, estimated: GM of the body (`gm_km3s2`, prior `gm_rel_sigma` x GM) and Cr (`cr` +- `cr_sigma`) multiplying the
    cannonball SRP acceleration  Cr * area_to_mass * 4.56e-6 N/m^2 * (1 AU / d)^2  away from the Sun; set a sigma to 0 to hold it."""
    elements: tuple | None = (1.1, 0.2, 5.0, 60.0, 100.0, 0.0)
    state_km_kms: tuple | None = None
    elements_sigma: tuple | None = None
    covariance: tuple | None = None
    position_sigma_km: float = 100.0
    velocity_sigma_kms: float = 1e-5
    rel_elements: tuple | None = (3.0, 0.02, 60.0, 0.0, 0.0, 0.0)
    rel_state_km_kms: tuple | None = None
    rel_elements_sigma: tuple | None = None
    rel_covariance: tuple | None = None
    rel_position_sigma_km: float = 0.05
    rel_velocity_sigma_kms: float = 1e-6
    gm_km3s2: float = 5e-9
    gm_rel_sigma: float = 0.5
    cr: float = 1.0
    cr_sigma: float = 0.2
    area_to_mass_m2kg: float = 0.005
    step_factor: float = 0.02               # numerical integration: orbital rate at closest approach x step [rad]
    step_s: float | None = None             # fixed integration step [s] (e.g. for flyby sequences); overrides step_factor


SRP_1AU = 4.56e-6          # N/m^2: solar radiation pressure at 1 AU (flux 1361 W/m^2 / c)


def _elements_state(el, mu):
    a, e, i, node, argp, M = el
    r, v = ref.state_from_elements(a, e, np.radians(i), np.radians(node), np.radians(argp), np.radians(M), mu)
    return np.concatenate([r, v])


def _ecliptic(v, axes, obliquity_deg=None):
    """Vector (6, a state) given in `axes` ('ecliptic' | 'equatorial') rotated to ecliptic axes."""
    from . import frames
    if axes == "ecliptic":
        return np.asarray(v, float)
    return np.asarray(frames.convert_state(np.asarray(v, float), frames.Frame("sun", axes), frames.Frame("sun", "ecliptic")), float)


def small_body_state(body, obliquity_deg=None):
    """Heliocentric ecliptic state of the small body at the epoch [km, km/s]."""
    from .model import initial_state
    sp = body.as_spacecraft()
    v = np.asarray(getattr(sp, sp.state_form), float)
    if sp.state_form != "cartesian":
        a, e = (v[0], v[1]) if sp.state_form == "kepler" else (0.5 * (v[0] + v[1]), (v[1] - v[0]) / (v[1] + v[0]))
        r, w = ref.state_from_elements(a, e, *np.radians(v[2:]), mu=ref.MU_SUN)
        v = np.concatenate([r, w])
    return _ecliptic(v, sp.axes)


def spacecraft_state(spacecraft, small_body):
    """State of a proximity spacecraft relative to the small body (ecliptic axes) [km, km/s]; elements use the nominal GM."""
    form = spacecraft.state_form
    if form is None:
        raise ValueError(f"spacecraft {spacecraft.name!r} has no state yet (design it with `arc_sequence` and take `design.state`)")
    v = np.asarray(getattr(spacecraft, form), float)
    if form != "cartesian":
        a, e = (v[0], v[1]) if form == "kepler" else (0.5 * (v[0] + v[1]), (v[1] - v[0]) / (v[1] + v[0]))
        r, w = ref.state_from_elements(a, e, *np.radians(v[2:]), mu=small_body.gm_km3s2)
        v = np.concatenate([r, w])
    return _ecliptic(v, spacecraft.axes)


def _prior_for_view(obj, what):
    """(covariance, elements_sigma, position_sigma, velocity_sigma) of a prior in the legacy form of `AsteroidSettings` (ecliptic axes)."""
    if obj.prior_covariance is not None:
        if obj.axes not in (None, "ecliptic"):
            raise ValueError(f"{what}: a covariance prior needs ecliptic axes in proximity scenarios")
        return obj.prior_covariance, None, 0.0, 0.0
    if obj.prior_elements_sigma is not None:
        if obj.axes not in (None, "ecliptic") or getattr(obj, "prior_elements_kind", "classical") != "classical":
            raise ValueError(f"{what}: an element prior needs ecliptic axes and classical elements in proximity scenarios")
        return None, obj.prior_elements_sigma, 0.0, 0.0
    return None, None, float(obj.prior_sigma[0]), float(obj.prior_sigma[1])


def asteroid_view(small_body, spacecraft) -> AsteroidSettings:
    """The internal engine description (`AsteroidSettings`) of a proximity pair: body state and prior, relative state and prior,
    GM, SRP and integration step."""
    srp = spacecraft.srp
    if srp is None:
        raise ValueError(f"spacecraft {spacecraft.name!r} needs `srp=SrpSettings(...)` for proximity dynamics")
    cov, el, ps, vs = _prior_for_view(small_body, "small body")
    rcov, rel, rps, rvs = _prior_for_view(spacecraft, "spacecraft")
    xr = spacecraft_state(spacecraft, small_body) if spacecraft.state_form is not None else (3.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return AsteroidSettings(elements=None, state_km_kms=tuple(float(c) for c in small_body_state(small_body)), elements_sigma=el,
                            covariance=cov, position_sigma_km=ps, velocity_sigma_kms=vs, rel_elements=None,
                            rel_state_km_kms=tuple(float(c) for c in xr), rel_elements_sigma=rel, rel_covariance=rcov,
                            rel_position_sigma_km=rps, rel_velocity_sigma_kms=rvs, gm_km3s2=small_body.gm_km3s2,
                            gm_rel_sigma=small_body.gm_rel_sigma, cr=srp.cr, cr_sigma=srp.cr_sigma,
                            area_to_mass_m2kg=srp.area_to_mass_m2kg, step_factor=spacecraft.step_factor, step_s=spacecraft.step_s)


def body_state(ast: AsteroidSettings):
    """Heliocentric ecliptic state of the small body at the epoch [km, km/s]."""
    return np.asarray(ast.state_km_kms, float)


def relative_state(ast: AsteroidSettings):
    """State of the spacecraft relative to the small body at the epoch (axes parallel to the ecliptic) [km, km/s]."""
    return np.asarray(ast.rel_state_km_kms, float)


def icrf_view(ast: AsteroidSettings, R) -> AsteroidSettings:
    """The same description with the body state and the relative state rotated by R (r_icrf = R r_ecl): the model works in ICRF axes
    (design/dbep-migration.md, the core in ICRF), the proximity description in ecliptic axes. Priors are rotated where the model is built."""
    rot = lambda x: tuple(float(c) for c in np.concatenate([R @ np.asarray(x[:3], float), R @ np.asarray(x[3:], float)]))
    return replace(ast, state_km_kms=rot(ast.state_km_kms), rel_state_km_kms=rot(ast.rel_state_km_kms))


def geometry_scenario(scn: Scenario) -> Scenario:
    """Ordinary two-body (Kepler) scenario of a proximity scenario, for the geometry of visibility and windows: the spacecraft
    (with its manoeuvres) and the small body, both at the heliocentric state of the body. Tracking, links and events are those of
    `scn`; the proximity engine uses it for everything that is not the relative motion."""
    sb, sp = scn.small_body, scn.spacecraft[0]
    x = small_body_state(sb)
    kw = dict(dynamics="kepler", cartesian=tuple(float(c) for c in x), kepler=None, keprad=None, origin="sun", axes="ecliptic",
              prior_sigma=(1.0, 1e-6), prior_elements_sigma=None, prior_covariance=None, srp=None)
    return replace(scn, small_body=None, spacecraft=(replace(sp, **kw), replace(sp, name=sb.name, manoeuvres=(), **kw)))


_FORCES = {}


def force(ast: AsteroidSettings, t_end: float):
    """Relative-motion force model (one object per (settings, t_end), so that the compiled propagation is reused between scenarios that differ only in tracking, links, priors or manoeuvres)"""
    try:
        key = (ast, float(t_end))
        hash(key)
    except TypeError:                                       # covariance arrays are not hashable: no cache
        return _force(ast, t_end)
    if key not in _FORCES:
        _FORCES[key] = _force(ast, t_end)
    return _FORCES[key]


def _force(ast: AsteroidSettings, t_end: float):
    """Relative-motion force model, theta = [GM, Cr]: point-mass gravity of the body and cannonball SRP away from the Sun (the
    direction and the distance from the nominal orbit of the body plus the relative position)."""
    from .core import numeric as N
    from .core.dynamics import kepler_propagate, kepler_iterations
    xa = body_state(ast)
    ra0, va0, n_it = jnp.asarray(xa[:3]), jnp.asarray(xa[3:]), kepler_iterations(t_end)
    k = ast.area_to_mass_m2kg * SRP_1AU * 1e-3 * ref.AU ** 2         # km/s^2 km^2: a = Cr k / d^2 (d in km)

    def acc(t, r, v, th):
        r_sun, _ = kepler_propagate(ra0, va0, t, ref.MU_SUN, n_it)
        rs = r_sun + r
        d2 = jnp.sum(rs * rs)
        return -th[0] * r / jnp.sum(r * r) ** 1.5 + th[1] * k * rs / d2 ** 1.5
    return N.Force(acc, ("GM", "Cr"))


def _factor(prior_cov, elements_sigma, pos, vel, p_nom, mu):
    from .model import _prior_factor
    sc = (SpacecraftSettings(prior_covariance=prior_cov) if prior_cov is not None else
          SpacecraftSettings(prior_elements_sigma=elements_sigma) if elements_sigma is not None else SpacecraftSettings(prior_sigma=(pos, vel)))
    S = np.asarray(_prior_factor(sc, p_nom, mu), float)
    return np.diag(S) if S.ndim == 1 else S


INDEX = dict(rel=slice(0, 6), GM=6, Cr=7)      # positions of the blocks in the parameter vector without manoeuvres (then body = 8:14);
# with M manoeuvres their 3 M velocity changes follow Cr and the body state starts at 8 + 3 M


def parameter_knowledge(scn: Scenario, t: float | None = None):
    """1-sigma of the dynamic parameters and of the body state after the data up to `t` (default: the end of the scenario): dict with `GM` [km^3/s^2], `GM_rel`, `Cr`
    and the covariance blocks `rel` and `body` (6x6, epoch states), found by the names of the registry (so manoeuvres do not
    move the blocks). `t` defaults to the end of the scenario."""
    import jax.numpy as jnp
    from .core import information as I
    from .core.compile import compile_model
    model, src = compile_model(scn)
    Pq = np.asarray(I.parameter_covariance(model, src, jnp.asarray(scn.t_end if t is None else t, float)))
    reg, S = model.registry, np.asarray(model.trajectory.scale)
    S = np.diag(S) if S.ndim == 1 else S
    P = S @ Pq @ S.T
    sp, sb = scn.spacecraft[0].name, scn.small_body.name
    rel, body = reg.slice_of(f"{sp}.state"), reg.slice_of(f"{sb}.state")
    gm = reg.slice_of("dynamics").start
    g = float(np.sqrt(P[gm, gm]))
    from . import frames
    B = np.kron(np.eye(2), frames.obliquity_matrix(np.radians(scn.earth.obliquity_deg)))     # the model is ICRF; reported in ecliptic axes
    return dict(GM=g, GM_rel=g / float(model.trajectory.p_nom[gm]), Cr=float(np.sqrt(P[gm + 1, gm + 1])), rel=B @ P[rel, rel] @ B.T,
                body=B @ P[body, body] @ B.T)


def sun_direction(small_body):
    """Unit vector from the Sun to the body at the epoch (heliocentric ecliptic)."""
    x = small_body_state(small_body)
    return x[:3] / np.linalg.norm(x[:3])


def terminator_elements(small_body, a_km: float, e: float = 0.02, mean_anomaly_deg: float = 0.0):
    """`kepler` state (relative to the body, ecliptic axes) of a terminator orbit: the orbit normal along the direction of the Sun at the epoch, so that the radiation pressure
    acts across the orbit plane and does not pump the eccentricity (the usual choice for small bodies). The Sun direction turns by
    about 360 deg per year, the plane follows only approximately."""
    s = sun_direction(small_body)
    inc = np.degrees(np.arccos(s[2]))
    node = np.degrees(np.arctan2(s[0], -s[1])) % 360.0
    return (a_km, e, float(inc), float(node), 0.0, mean_anomaly_deg)


# ---------------------------------------------------------------- design of a sequence of arcs joined by manoeuvres
def _craft(spacecraft):
    """The spacecraft of a design: the settings of `gogo.settings`, or the interface `Proximity` arc (its solar pressure and integration step are what a design reads)."""
    from .spec import Proximity
    from .settings import STATE_FORMS
    if isinstance(spacecraft, Proximity):
        forms = {k: getattr(spacecraft, k) for k in STATE_FORMS if getattr(spacecraft, k) is not None}
        return SpacecraftSettings(dynamics="proximity", srp=spacecraft.srp, step_s=None if spacecraft.step is None else spacecraft.step.s,
                                  step_factor=spacecraft.step_factor, axes=spacecraft.axes, prior_sigma=(1.0, 1e-3), **forms)
    return spacecraft


def sun_frame(small_body):
    """Axes of the Sun-side frame centred on the body, expressed in the ecliptic frame (rows): e1 towards the Sun, e2 along the
    projection of the ecliptic pole's perpendicular (in the ecliptic plane, normal to the Sun line, roughly along the orbit), e3 completing the set
    (roughly north)."""
    e1 = -sun_direction(small_body)
    e2 = np.cross([0.0, 0.0, 1.0], e1)
    e2 /= np.linalg.norm(e2)
    return np.array([e1, e2, np.cross(e1, e2)])


class Design(dict):
    """Result of `design_sequence` / `arc_sequence` (a dict with the keys documented there) with the pieces to build a scenario from:
    `design.state` (the keyword arguments of the spacecraft's initial state: `cartesian`, `origin`, `axes`, `step_s`) and
    `design.manoeuvres(execution_error=...)` (the `ManoeuvreSettings` of the manoeuvres), e.g.
    `replace(spacecraft, **design.state, manoeuvres=design.manoeuvres(execution_error=ExecutionError(sigma_kms=1e-6, sigma_gain=0.01)))`."""
    small_body_name: str = "asteroid"

    @property
    def cartesian(self) -> tuple:
        return tuple(float(c) for c in self["x0"])

    @property
    def origin(self) -> str:
        return self.small_body_name

    @property
    def axes(self) -> str:
        return "ecliptic"

    @property
    def state(self) -> dict:
        return dict(cartesian=self.cartesian, kepler=None, keprad=None, origin=self.origin, axes=self.axes, step_s=float(self["h"]))

    def manoeuvres(self, execution_error):
        return manoeuvre_settings(self, execution_error)

    def elements(self, small_body, srp, error_kms: float, gain_error: float = 0.0) -> tuple:
        """The arcs and impulses of the design as elements of an interface `Trajectory`: `Trajectory(*design.elements(asteroid, srp, error_kms=1e-6), prior=...)`.
        `small_body`: the `SmallBody` the arcs fly around; `srp`: the `Srp` of the spacecraft; `error_kms`, `gain_error`: the execution error of every impulse."""
        from .spec import Arc, Impulse, Proximity
        from .units import days, seconds
        first = Proximity(small_body=small_body, srp=srp, cartesian=self.cartesian, axes=self.axes, step=seconds(float(self["h"])))
        follow = Proximity(small_body=small_body, srp=srp, step=seconds(float(self["h"])))
        out = [Arc("arc1", first)]
        for k, (t, dv) in enumerate(zip(self["man_t"], self["man_dv"]), start=1):
            out += [Impulse(f"tcm{k}", at=days(float(t) / DAY), dv_kms=tuple(float(c) for c in dv), error_kms=error_kms, gain_error=gain_error, axes="ecliptic"),
                    Arc(f"arc{k + 1}", follow)]
        return tuple(out)


def design_sequence(small_body, spacecraft, waypoints, durations_days, h_target: float | None = None,
                    continuation=(0.0, 0.25, 0.5, 0.75, 1.0), tol_km: float = 1e-9, max_iter: int = 25, u0=None):
    """Chain of arcs through the relative waypoints W_0..W_n (n+1, 3) [km, ecliptic axes parallel, relative to the body] at the times
    t_j = sum of `durations_days` (n,), the arc j taking the spacecraft from W_{j-1} to W_j under the full force model (body gravity
    with the nominal GM plus SRP). The velocity at the start and the manoeuvre at every waypoint but the last are found by Newton's
    method on the position conditions, with the exact Jacobian from the sensitivities of the cache; a continuation in GM (default
    0, 0.25 ... 1 times the nominal value) keeps the iteration on the intended branch when the arcs are strongly bent.

    Returns a dict: `x0` (6) relative epoch state, `man_t` (n-1) [s], `man_dv` (n-1, 3) [km/s], `t_end` [s], `h` [s], `traj`."""
    from .core import numeric as N
    ast = asteroid_view(small_body, _craft(spacecraft))
    W = np.asarray(waypoints, float)
    T = np.asarray(durations_days, float) * DAY
    n = len(T)
    if W.shape != (n + 1, 3):
        raise ValueError("need one more waypoint than durations")
    t_b = np.concatenate([[0.0], np.cumsum(T)])
    t_end = float(t_b[-1])
    man_t = t_b[1:-1]
    f = force(ast, t_end)
    theta0 = np.array([ast.gm_km3s2, ast.cr])
    if h_target is None:
        h_target = N.nominal_step(np.array([2.0, 0.0, 0.0]), np.array([0.0, 6e-5, 0.0]), ast.gm_km3s2, ast.step_factor)
    h = N.grid_step(np.diff(t_b), h_target)
    u = np.zeros(3 * n)                                           # [v0, dv_1 .. dv_{n-1}]
    leg = [(W[j + 1] - W[j]) / T[j] for j in range(n)]
    u[:3] = leg[0]
    for j in range(1, n):
        u[3 * j:3 * j + 3] = leg[j] - leg[j - 1]
    M = n - 1
    if u0 is not None:
        u = np.array(u0, float)

    def residual(u, theta, jac=False):
        x0 = np.concatenate([W[0], u[:3]])
        traj = N.propagate_arcs(f, x0, theta, man_t, u[3:].reshape(M, 3), t_end, h)
        res, J = np.zeros(3 * n), np.zeros((3 * n, 3 * n))
        for j in range(1, n + 1):
            x, Psi = N.interpolate(traj, t_b[j])
            Psi = np.asarray(Psi)
            res[3 * (j - 1):3 * j] = np.asarray(x)[:3] - W[j]
            J[3 * (j - 1):3 * j, 0:3] = Psi[:3, 3:6]
            for i in range(1, j):
                J[3 * (j - 1):3 * j, 3 * i:3 * i + 3] = Psi[:3, 8 + 3 * (i - 1):8 + 3 * i]
        return res, J, traj

    for c in continuation:
        theta = theta0 * np.array([c, 1.0])
        res, J, traj = residual(u, theta)
        for it in range(max_iter):
            if np.max(np.abs(res)) < tol_km:
                break
            du = np.linalg.solve(J, res)
            lam = 1.0
            for _ in range(8):                                        # backtracking: accept a step that reduces the residual
                un = u - lam * du
                rn, Jn, trn = residual(un, theta)
                if np.linalg.norm(rn) < np.linalg.norm(res) or lam < 0.01:
                    break
                lam *= 0.5
            u, res, J, traj = un, rn, Jn, trn
        else:
            raise RuntimeError(f"design_sequence: no convergence at GM factor {c}, residual {np.max(np.abs(res)):.3g} km")
    d = Design(x0=np.concatenate([W[0], u[:3]]), man_t=man_t, man_dv=u[3:].reshape(M, 3), t_end=t_end, h=h, traj=traj, theta=theta0, u=u)
    d.small_body_name = small_body.name
    return d


def closest_approach(design, arc: int, n: int = 4000):
    """(distance to the body centre [km], time [s]) at the closest approach of arc `arc` (0-based) of a designed sequence."""
    import jax
    from .core import numeric as N
    tr = design["traj"]
    t0 = float(tr.t0[arc]) if tr.t0 is not None else 0.0
    t1 = float(tr.t0[arc + 1]) if tr.t0 is not None and arc + 1 < len(tr.t0) else design["t_end"]
    ts = jnp.linspace(t0, t1 - 1e-6 * (t1 - t0), n)
    r = np.asarray(jax.vmap(lambda t: N.interpolate(tr, t)[0][:3])(ts))
    d = np.linalg.norm(r, axis=1)
    k = int(np.argmin(d))
    return float(d[k]), float(ts[k])


def arc_sequence(small_body, spacecraft, waypoints, durations_days, closest_km: dict | None = None, radius_km: float = 0.17,
                 scn=None, x_guess: float | None = None, tol_km: float = 2e-3, warn: bool = True):
    """Chain of hyperbolic arcs through arbitrary waypoints, in the Sun frame of the body (the one that works for any shape).

    `waypoints`: sequence of (x, y, z) [km] relative to the body in the axes of `sun_frame` (x towards the Sun, y roughly along the
    orbit, z roughly north); `durations_days`: the time of every arc (one fewer than waypoints); a manoeuvre is made at every waypoint
    but the first and the last. A waypoint may leave its x as `None`: all such waypoints share one unknown height towards the Sun,
    solved so that the arcs of `closest_km` ({arc number (0-based): altitude [km] of the closest approach above a body of radius
    `radius_km`}, the mean over the listed arcs) come out as asked. Without `closest_km` every x must be given.

    Returns the design of `design_sequence` plus `waypoints` (ecliptic axes), `frame` (`sun_frame`), `x_sun_km` (the solved height, or None),
    `arcs`: per arc `dict(arc, altitude_km, t, side, x_km)` of the closest approach with the side of the body it passes ('sun' or 'far'),
    and `warnings`: texts (also issued with `warnings.warn` when `warn`) for a closest approach on the far side while the waypoints of
    that arc are on the Sun side (the mirror solution of the same geometry: change the heights or the durations), for an arc that hits
    the body, and, when the scenario `scn` is given, for a manoeuvre that falls inside a ground tracking pass (the arc would not be smooth there).
    `spacecraft` is the interface `Proximity(small_body=..., srp=...)` of the arcs, or a `SpacecraftSettings`."""
    import warnings
    spacecraft = _craft(spacecraft)
    E = sun_frame(small_body)
    pts = [tuple(w) for w in waypoints]
    free = [w[0] is None for w in pts]
    if any(free) and not closest_km:
        raise ValueError("waypoints with x=None need `closest_km` to fix the height")
    if closest_km and not any(free):
        raise ValueError("`closest_km` needs at least one waypoint with x=None to adjust")
    state = {}

    def to_ecliptic(x):
        return np.array([(x if f else w[0]) * E[0] + w[1] * E[1] + w[2] * E[2] for w, f in zip(pts, free)])

    def build(x):
        W = to_ecliptic(x)
        full = (0.0, 0.25, 0.5, 0.75, 1.0)
        try:
            d = design_sequence(small_body, spacecraft, W, durations_days, continuation=full if "u" not in state else (1.0,), u0=state.get("u"))
        except RuntimeError:                                      # the warm start left the basin: start again with the continuation
            d = design_sequence(small_body, spacecraft, W, durations_days, continuation=full)
        state["u"] = d["u"]
        d["arcs"] = []
        for k in range(len(durations_days)):
            dist, t = closest_approach(d, k)
            r = np.asarray(_position(d, t))
            d["arcs"].append(dict(arc=k, altitude_km=dist - radius_km, t=t, x_km=float(E[0] @ r), side="sun" if E[0] @ r > 0 else "far"))
        return W, d

    x = None
    if closest_km:
        xs, fs, x = [], [], (radius_km + float(np.mean(list(closest_km.values())))) if x_guess is None else x_guess
        for _ in range(10):                                       # secant on the height of the free waypoints
            W, d = build(x)
            err = float(np.mean([d["arcs"][k]["altitude_km"] for k in closest_km])) - float(np.mean(list(closest_km.values())))
            xs.append(x); fs.append(err)
            if abs(err) < tol_km:
                break
            step = err if len(xs) == 1 else err * (xs[-1] - xs[-2]) / (fs[-1] - fs[-2])
            x = x - float(np.clip(step, -1.5, 1.5))
    else:
        W, d = build(None)
        err = 0.0
    msgs = []
    if closest_km and abs(err) >= tol_km:
        msgs.append(f"the height of the free waypoints did not converge to the asked closest approach (off by {err * 1e3:.0f} m): "
                    "the asked altitude may not exist for this geometry or lies on the other branch")
    for a in d["arcs"]:
        k = a["arc"]
        sun_side = all((E[0] @ W[j]) > 0 for j in (k, k + 1))
        if a["altitude_km"] < 0:
            msgs.append(f"arc {k}: passes {-a['altitude_km'] * 1e3:.0f} m inside the body (closest approach {a['altitude_km']:.3f} km above the surface)")
        elif sun_side and a["side"] == "far":
            msgs.append(f"arc {k}: both waypoints are on the Sun side but the closest approach is on the far side (the mirror solution): "
                        "raise the waypoints or change the durations")
    if scn is not None:
        from .scenario import all_windows
        for j, tm in enumerate(d["man_t"]):
            for w0, w1 in all_windows(scn):
                if w0 <= tm <= w1:
                    msgs.append(f"manoeuvre {j + 1} (day {tm / DAY:.3g}) falls inside a ground tracking pass ({w0 / DAY:.3g} to {w1 / DAY:.3g} d)")
                    break
    d.update(waypoints=W, frame=E, x_sun_km=x, warnings=msgs)
    if warn:
        for m in msgs:
            warnings.warn(m, stacklevel=2)
    return d


def _position(design, t):
    """Relative position [km] (ecliptic axes) of a designed sequence at time t."""
    from .core import numeric as N
    return N.interpolate(design["traj"], t)[0][:3]


def manoeuvre_settings(design, execution_error):
    """`ManoeuvreSettings` (frame 'ecliptic', the axes of the design) for the manoeuvres of a design; put them on
    `SpacecraftSettings.manoeuvres`. `execution_error` is an `ExecutionError` (`sigma_kms` per axis plus `sigma_gain` of the size
    along the burn)."""
    from .settings import ManoeuvreSettings
    return tuple(ManoeuvreSettings(time_days=float(t) / DAY, dv_kms=tuple(float(c) for c in dv), error=execution_error, frame="ecliptic")
                 for t, dv in zip(design["man_t"], design["man_dv"]))


def cruise_start(small_body, relative_km, relative_kms, t_arrival_s: float):
    """The heliocentric state [km, km/s; ecliptic axes] at the start of the scenario of a spacecraft that, WITHOUT manoeuvres, is at `relative_km`
    with velocity `relative_kms` relative to `small_body` (axes parallel to the ecliptic) at the arrival `t_arrival_s` [s]: the asteroid is
    propagated to the arrival, the relative state added and the sum propagated back on a heliocentric Kepler orbit. Use it as the `cartesian` of
    the first `Kepler(central='sun')` arc of a trajectory that arrives with `Patch` and `Proximity` (the manoeuvres of the cruise then move the
    arrival state: they are the way to correct it)."""
    from .core.dynamics import kepler_propagate, kepler_iterations
    xa = small_body_state(small_body)
    n_it = kepler_iterations(abs(t_arrival_s) + 3 * 86400.0)
    ra, va = kepler_propagate(jnp.asarray(xa[:3]), jnp.asarray(xa[3:]), float(t_arrival_s), ref.MU_SUN, n_it)
    r, v = kepler_propagate(ra + jnp.asarray(relative_km, float), va + jnp.asarray(relative_kms, float), -float(t_arrival_s), ref.MU_SUN, n_it)
    return np.concatenate([np.asarray(r), np.asarray(v)])
