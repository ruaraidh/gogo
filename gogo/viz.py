"""Plot helpers for gogo scenarios (matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

from . import reference as ref
from .settings import Scenario
from .scenario import DAY, HOUR, SIDEREAL_DAY, Evolution, build_model, first_transit, all_windows, pass_windows

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
# fixed categorical order: blue, orange, aqua, yellow, magenta
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def _ra_dec(scn):
    """Geocentric right ascension and declination [deg] of the spacecraft at the start epoch."""
    from .model import initial_state
    x = initial_state(scn)
    return float(np.degrees(np.arctan2(x[1], x[0])) % 360.0), float(np.degrees(np.arcsin(x[2] / np.linalg.norm(x[:3]))))


def apply_style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 110,
    })


# ------------------------------------------------------------------ knowledge evolution
def plot_evolution(ax, ev: Evolution, quantity: str, color, lw: float = 2.0, z: int = 3,
                   light_alpha: float = 0.28, markers: bool = True):
    """Solid, full colour during passes; the same colour, light, between passes. Discrete events (delta-DOR,
    images) are diamonds on the curve with the jump drawn in full colour.
    Segments never straddle a pass edge because edges are always sampled."""
    y = quantity if isinstance(quantity, np.ndarray) else {"sky": lambda: ev.sigma_sky, "los": lambda: ev.sigma_los, "radial": lambda: ev.sigma_radial,
         "along": lambda: ev.sigma_along, "cross": lambda: ev.sigma_cross}[quantity]()   # or any array on ev.t
    t = ev.t / DAY
    mid = 0.5 * (ev.t[:-1] + ev.t[1:])
    inpass = np.zeros(len(mid), bool)
    for a, b in ev.windows:
        inpass |= (mid > a) & (mid < b)
    i = 0
    while i < len(mid):
        j = i
        while j + 1 < len(mid) and inpass[j + 1] == inpass[i]:
            j += 1
        sl = slice(i, j + 2)
        if inpass[i]:
            ax.plot(t[sl], y[sl], color=color, lw=lw, zorder=z, solid_capstyle="round")
        else:
            ax.plot(t[sl], y[sl], color=color, lw=lw, alpha=light_alpha, zorder=z - 1)
        i = j + 1
    if markers and len(ev.events):
        # discrete events (point masses): the jump is drawn in full colour, the epoch marked with a diamond
        k = np.searchsorted(ev.t, np.asarray(ev.events) - 1e-6)
        for i in k:
            ax.plot(t[max(i - 1, 0):i + 1], y[max(i - 1, 0):i + 1], color=color, lw=lw, zorder=z)
        ax.plot(t[k], y[k], "D", ms=5.5, color=color, mec=SURFACE, mew=0.8, zorder=z + 1)
    if markers:
        s = np.searchsorted(ev.t, [a for a, _ in ev.windows])
        e = np.searchsorted(ev.t, [b for _, b in ev.windows])
        ax.plot(t[s], y[s], "o", ms=4.5, mfc=SURFACE, mec=color, mew=1.3, zorder=z + 1)
        ax.plot(t[e], y[e], "o", ms=4.5, color=color, mec=SURFACE, mew=0.8, zorder=z + 1)


def evolution_figure(evs, title="Knowledge evolution", ylim_sky=None, shade_missing=None, cutoff=None):
    """Two stacked panels (plane of sky, line of sight). `evs` is a list of Evolution objects
    (colours assigned in fixed order). `shade_missing`: list of (start, end) [s] to grey out."""
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for k, ev in enumerate(evs):
        # first series thickest and underneath, later ones thinner on top: overlapping curves stay visible
        lw = 2.4 if len(evs) == 1 else max(3.4 - 0.8 * k, 1.4)
        for a, quantity in zip(ax, ("sky", "los")):
            plot_evolution(a, ev, quantity, COLORS[k % len(COLORS)], lw=lw, z=3 + 2 * k)
    for a, ttl, yl in zip(ax, ("Plane-of-sky position knowledge (1σ, RSS of two axes)",
                               "Line-of-sight position knowledge (1σ)"),
                          ("σ plane-of-sky [km]", "σ line-of-sight [km]")):
        a.set_yscale("log"); a.set_ylabel(yl); a.set_title(ttl)
        for w0, w1 in (shade_missing or []):
            a.axvspan(w0 / DAY, w1 / DAY, color="#8a897f", alpha=0.3, lw=0)
    if cutoff is not None:
        for a in ax:
            a.axvline(cutoff / DAY, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    if ylim_sky: ax[0].set_ylim(*ylim_sky)
    handles = [Line2D([], [], color=COLORS[k % len(COLORS)], lw=max(3.4 - 0.8 * k, 1.4)) for k in range(len(evs))]
    labels = [ev.label for ev in evs]
    handles += [Line2D([], [], color=INK2, lw=2), Line2D([], [], color=INK2, lw=2, alpha=0.28),
                Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK2), Line2D([], [], marker="o", ls="", color=INK2)]
    labels += ["during pass", "between passes", "just before pass start", "just after pass end"]
    if cutoff is not None:
        handles.append(Line2D([], [], color=INK2, lw=1.2, ls=(0, (5, 3)))); labels.append("data cut-off")
    if any(len(ev.events) for ev in evs):
        handles.append(Line2D([], [], marker="D", ls="", color=INK2)); labels.append("discrete event (jump)")
    ax[0].legend(handles, labels, loc="upper right")
    ax[1].set_xlabel("days since epoch"); ax[1].set_xlim(0, evs[0].t[-1] / DAY)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig


# ----------------------------------------------------------------------------- geometry
def geometry_figure(scn: Scenario, trk_index: int = 0, show_days: float = 3.0):
    """Four panels: cruise path, Earth + station + pass arcs, elevation, Doppler signature."""
    model = build_model(scn)
    trk = scn.tracking[trk_index]
    st_cfg, st = scn.stations[trk.station_index], model.stations[trk.station_index]
    t_tr = first_transit(scn, trk.station_index)
    w = pass_windows(scn, trk)
    half = 0.5 * (w[0][1] - w[0][0]) if w else 2 * HOUR
    R = st.radius
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6), constrained_layout=True)

    # A: cruise path
    a = ax[0, 0]
    t = np.linspace(0, scn.t_end, 400)
    r, _ = model.spacecraft(t, model.p_nom)
    s = 1e6
    a.plot(r[:, 0] / s, r[:, 1] / s, color=COLORS[0], lw=2)
    for d in np.linspace(0, scn.duration_days, 3):
        i = np.argmin(abs(t / DAY - d))
        a.plot(r[i, 0] / s, r[i, 1] / s, "o", ms=5, color=COLORS[0])
        a.annotate(f"day {d:.0f}", (r[i, 0] / s, r[i, 1] / s), xytext=(8, 6), textcoords="offset points", color=INK2)
    a.plot(0, 0, "o", ms=9, color=COLORS[2], mec=SURFACE, mew=1.5)
    a.annotate("Earth (not to scale)", (0, 0), xytext=(8, -14), textcoords="offset points", color=INK2)
    a.plot([0, r[0, 0] / s], [0, r[0, 1] / s], color=GRID, lw=1, ls=(0, (4, 3)), zorder=0)
    a.set_aspect("equal"); a.margins(0.15); a.set_xlabel("x [10$^6$ km]"); a.set_ylabel("y [10$^6$ km]")
    a.set_title(f"Spacecraft cruise path, {scn.duration_days:.0f} days (Earth-centred, x–y)")

    # B: Earth, station track, pass arc
    a = ax[0, 1]; a.grid(False)
    a.add_patch(Circle((0, 0), R, fc="#eaf3ee", ec=COLORS[2], lw=1.5, zorder=1))
    tt = np.linspace(0, SIDEREAL_DAY, 600)
    rs, _ = st.state(tt)
    a.plot(rs[:, 0], rs[:, 1], color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=2)
    tp = np.linspace(t_tr - half, t_tr + half, 100)
    p, _ = st.state(tp)
    a.plot(p[:, 0], p[:, 1], color=COLORS[0], lw=5, solid_capstyle="round", zorder=4)
    p0 = st.state(np.array([t_tr]))[0][0]
    a.plot(*p0[:2], "o", ms=8, color=INK, mec=SURFACE, mew=1.5, zorder=5)
    a.annotate(f"{st_cfg.name} at transit", p0[:2], xytext=(-100, -34), textcoords="offset points",
               color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    u = model.p_nom[:3] / np.linalg.norm(model.p_nom[:3]); uh = u[:2] / np.linalg.norm(u[:2])
    a.add_patch(FancyArrowPatch((0, 0), tuple(1.55 * R * uh), arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.4))
    a.annotate(f"to spacecraft\n(RA {_ra_dec(scn)[0]:.0f}°, Dec {_ra_dec(scn)[1]:.0f}°)",
               1.55 * R * uh, xytext=(6, 4), textcoords="offset points", color=INK2)
    a.text(0, -0.55 * R, "Earth rotates\ncounter-clockwise\n(dotted: station track)", color=INK2, fontsize=8, ha="center")
    a.set_aspect("equal"); a.set_xlim(-1.5 * R, 2.2 * R); a.set_ylim(-1.5 * R, 1.7 * R)
    a.set_xlabel("x [km]"); a.set_ylabel("y [km]")
    a.set_title(f"Earth and station track (from north pole, lat {st_cfg.lat_deg:.0f}°); blue = {2 * half / HOUR:g} h pass")

    # C: elevation
    a = ax[1, 0]
    td = np.linspace(0, show_days * DAY, 1500)
    rr, _ = model.spacecraft(td, model.p_nom)
    rsd, _ = st.state(td)
    d = rr - rsd
    zen = rsd / np.linalg.norm(rsd, axis=1)[:, None]
    el = np.degrees(np.arcsin(np.einsum("ij,ij->i", d, zen) / np.linalg.norm(d, axis=1)))
    for w0, w1 in all_windows(scn):
        if w0 < show_days * DAY:
            a.axvspan(w0 / DAY, min(w1, show_days * DAY) / DAY, color=COLORS[0], alpha=0.2, lw=0)
    a.plot(td / DAY, el, color=INK, lw=2); a.axhline(0, color=INK2, lw=1)
    a.set_xlim(0, show_days); a.set_ylim(-90, 90)
    a.set_xlabel("days since epoch"); a.set_ylabel("elevation [deg]")
    a.set_title("Spacecraft elevation at the station (shaded = passes)")

    # D: Doppler
    a = ax[1, 1]
    dop = ref.h_doppler(model, trk.station_index, td, model.p_nom) * 1e3
    a.plot(td / DAY, dop, color=INK, lw=1.2, alpha=0.7)
    for w0, w1 in pass_windows_for_plot(scn, trk_index, show_days):
        tp = np.linspace(w0, w1, 100)
        a.plot(tp / DAY, ref.h_doppler(model, trk.station_index, tp, model.p_nom) * 1e3, color=COLORS[0], lw=4, solid_capstyle="butt")
    a.set_xlim(0, show_days); a.set_xlabel("days since epoch"); a.set_ylabel("range-rate [m/s]")
    a.set_title("Doppler: line-of-sight velocity + diurnal term from Earth rotation")
    return fig


def pass_windows_for_plot(scn, trk_index, show_days):
    from .scenario import pass_windows
    return [(a, min(b, show_days * DAY)) for a, b in pass_windows(scn, scn.tracking[trk_index]) if a < show_days * DAY]


# ----------------------------------------------------------------------------------------------- flybys
def plot_bplane(ax, design, ellipses, impact_radius: float | None = None, lim: float | None = None):
    """B-plane view: the planet's impact cross-section (circle of the impact parameter), the aim point and 1-sigma ellipses.
    `ellipses` = [(label, (semi_major, semi_minor, angle), color), ...] centred on the aim (B.T, B.R) of `design`
    (`flyby.FlybyDesign`); `impact_radius`: default sqrt(R^2 + 2 mu R / v_inf^2)."""
    from matplotlib.patches import Ellipse
    mu = ref.MU_EARTH if design.mu_planet == 0 else design.mu_planet
    R = design.radius_km
    b_imp = np.sqrt(R * R + 2.0 * mu * R / design.v_inf_kms ** 2) if impact_radius is None else impact_radius
    ax.add_patch(Circle((0, 0), b_imp, fc="#d9d7d0", ec=INK2, lw=1.0, alpha=0.6, zorder=1))
    ax.text(0, 0, "impact", ha="center", va="center", color=INK2, fontsize=8, clip_on=True)
    ax.plot([design.b_t_km], [design.b_r_km], "+", color=INK, ms=9, mew=1.5, zorder=5)
    for k, (lab, (a, b, ang), c) in enumerate(ellipses):
        ax.add_patch(Ellipse((design.b_t_km, design.b_r_km), 2 * a, 2 * b, angle=np.degrees(ang), fc="none", ec=c, lw=1.8, zorder=3 + k, label=lab))
    ax.set_aspect("equal"); ax.set_xlabel("B.T [km]"); ax.set_ylabel("B.R [km]")
    if lim:
        ax.set_xlim(design.b_t_km - lim, design.b_t_km + lim); ax.set_ylim(design.b_r_km - lim, design.b_r_km + lim)
    ax.legend(loc="upper right", fontsize=8)
