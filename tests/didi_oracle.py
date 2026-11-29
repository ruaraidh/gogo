"""An independent integration of proximity operations with didi's forces (design/dbep-migration.md, step G2), for the tests.

The spacecraft relative to the small body and the small body relative to the Sun, integrated together by scipy's DOP853 on a pure numpy
right-hand side: the body's point mass, the Sun as a third body (direct minus indirect term), cannonball radiation pressure with didi's solar
constant (A/m in m^2/kg, d^-2 from the Sun), the body on its two-body orbit about the Sun with didi's GM of the Sun. Impulses on the
spacecraft at given times. Axes: whatever the inputs are in (the forces do not depend on the axes).
"""
import numpy as np
from scipy.integrate import solve_ivp

from didi.constants import AU_KM, C_LIGHT_M_S, SOLAR_FLUX_W_M2
from didi.ephemeris import body_gm

MU_SUN = body_gm("sun")


def rhs(gm, cr, area_to_mass):
    k = cr * area_to_mass * SOLAR_FLUX_W_M2 / C_LIGHT_M_S * 1e-3 * AU_KM ** 2

    def f(_, y):
        r, ra = y[:3], y[6:9]
        rs, sun = ra + r, -ra                                             # Sun -> spacecraft; the Sun relative to the body
        a = (-gm * r / np.linalg.norm(r) ** 3 + k * rs / np.linalg.norm(rs) ** 3
             + MU_SUN * ((sun - r) / np.linalg.norm(sun - r) ** 3 - sun / np.linalg.norm(sun) ** 3))
        return np.concatenate([y[3:6], a, y[9:12], -MU_SUN * ra / np.linalg.norm(ra) ** 3])
    return f


def relative_motion(xr, xa, gm, cr, area_to_mass, man_t, man_dv, ts, t_start=0.0):
    """(len(ts), 6): the spacecraft relative to the body at the times `ts` (increasing, after `t_start`), impulses `man_dv` at `man_t`."""
    f = rhs(gm, cr, area_to_mass)
    y, t0, out = np.concatenate([np.asarray(xr, float), np.asarray(xa, float)]), float(t_start), []
    events = sorted([(float(t), np.asarray(d, float)) for t, d in zip(man_t, man_dv)], key=lambda e: e[0])
    for tq in np.asarray(ts, float):
        while events and events[0][0] <= tq:
            tm, dv = events.pop(0)
            if tm > t0:
                y = solve_ivp(f, (t0, tm), y, method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]
                t0 = tm
            y = y.copy()
            y[3:6] += dv
        if tq > t0:
            y = solve_ivp(f, (t0, tq), y, method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]
            t0 = tq
        out.append(y[:6].copy())
    return np.array(out)
