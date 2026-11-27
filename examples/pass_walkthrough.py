"""Worked example: one tracking pass, step by step, in plain numpy, checked against the engine and the reference.

Companion of docs/walkthrough.md (every number quoted there comes from this script).

The case is the smallest one that still shows everything: the Phase 0 cruise model (`gogo.reference.demo_model`, one station,
constant-velocity spacecraft at 0.5 AU), ONE Doppler pass of 4 hours with a per-pass bias, and a short list of quadrature nodes.
Step by step:

  1. prior-normalised parameters q          p = p_nom + S q
  2. quadrature nodes t_i and weights W_i = w f(t_i) om_i
  3. sensitivities g_i = dh/dq at the nodes (finite differences of h here, autodiff in the engine)
  4. weighted mean gbar and centred sum
  5. the Schur term for the bias
  6. information matrix, square-root rows, QR
  7. parameter covariance, state covariance, sigma_los and sigma_sky

and three independent checks: the explicit bias parameter (no Schur), the engine (`gogo.core`) and 50-digit arithmetic.

    python examples/pass_walkthrough.py        # needs numpy, scipy, jax and mpmath; about 10 s
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gogo import reference as ref   # noqa: E402
import jax.numpy as jnp            # noqa: E402
from gogo.core import analysis as CA, information as I, observables as O   # noqa: E402
from gogo.core.geometry import Geometry   # noqa: E402
from gogo.core.sources import sources_from_reference   # noqa: E402
from gogo.core.trajectory import Chain, Cruise, Trajectory   # noqa: E402

np.set_printoptions(precision=4, linewidth=140, suppress=False)
HOUR = 3600.0

# ---------------------------------------------------------------------------------------------- the case
model = ref.demo_model(1)                      # cruise, 1 station, prior 1e3 km / 1e-3 km/s per axis
st = model.stations[0]
pas = ref.Pass(station=0, observable="doppler", a=6 * HOUR, b=10 * HOUR,
               sigma=1e-7, dt_ref=60.0, sigma_bias=1e-6)     # 0.1 mm/s per 60 s sample, bias prior 1 mm/s
T_EVAL = pas.b                                                # knowledge right after the pass
NQ = 4                                                        # nodes: few, to keep the printout readable

print("== the case")
print(f"pass [{pas.a / HOUR:.0f} h, {pas.b / HOUR:.0f} h], Doppler, sigma {pas.sigma:g} km/s per {pas.dt_ref:g} s,"
      f" bias prior {pas.sigma_bias:g} km/s")
w = 1.0 / (pas.sigma ** 2 * pas.dt_ref)
print(f"information rate w = 1/(sigma^2 dt) = {w:.4e}  [1/((km/s)^2 s)]")

# ----------------------------------------------------------------------------- 1. prior-normalised parameters
S = ref.prior_matrix(model)                                   # p = p_nom + S q,  q ~ N(0, I)
print("\n== 1. prior factor S (diagonal here): ", np.diag(S))


# ----------------------------------------------------------------------------- sensitivities g = dh/dq at a time t (step 3)
def h_doppler(p, t):
    """Range rate [km/s] of a constant-velocity spacecraft seen from the rotating station (cruise model)."""
    r = p[:3] + t * p[3:]
    v = p[3:]
    rs, vs = (x[0] for x in st.state(t))
    d, dv = r - rs, v - vs
    return d @ dv / np.linalg.norm(d)


def g_row(t):
    """dh/dq by central differences of h in q (the engine uses forward-mode autodiff; the reference analytic partials).
    The step is one prior sigma: h is nearly linear over that range, and a much smaller step would drown the
    within-pass variation of g (a few 1e-3 of g) in the round-off of h."""
    g = np.zeros(6)
    for j in range(6):
        e = np.zeros(6)
        e[j] = 1.0
        step = 1.0
        g[j] = (h_doppler(model.p_nom + S @ (step * e), t) - h_doppler(model.p_nom - S @ (step * e), t)) / (2 * step)
    return g


# ----------------------------------------------------------------------------- 2. nodes and weights (Gauss-Legendre)
x, wq = np.polynomial.legendre.leggauss(NQ)
span = pas.b - pas.a
t_i = pas.a + 0.5 * (x + 1.0) * span                          # node times
om_i = 0.5 * wq * span                                        # time weights, sum = span
W_i = w * om_i                                                # constant weight profile: f = 1
W = W_i.sum()
print(f"\n== 2. {NQ} Gauss-Legendre nodes: t_i [h] = {t_i / HOUR}")
print(f"   W_i = w f om_i = {W_i}\n   W = sum W_i = {W:.4e}  (= w * span = {w * span:.4e})")

G = np.array([g_row(t) for t in t_i])                         # (NQ, 6)
print("\n== 3. g_i = dh/dq at the nodes (rows), in km/s per prior sigma:")
print(G)

# ----------------------------------------------------------------------------- 4. weighted mean and centred sum
gbar = (W_i[:, None] * G).sum(0) / W
Gc = G - gbar
within = Gc.T @ (W_i[:, None] * Gc)                           # sum W_i (g_i - gbar)(g_i - gbar)^T
print("\n== 4. gbar =", gbar)
print("   |gbar|^2 =", f"{gbar @ gbar:.4e}", "  largest |g_i - gbar|^2 =", f"{(Gc ** 2).sum(1).max():.4e}",
      "  (the within-pass variation is tiny next to the mean)")

# ----------------------------------------------------------------------------- 5. the Schur term
sb2 = pas.sigma_bias ** 2
coef = W / (1.0 + W * sb2)
schur = coef * np.outer(gbar, gbar)
print(f"\n== 5. norms of the two terms: |within-pass term| = {np.linalg.norm(within):.3e}, |bias-reduced mean term| = {np.linalg.norm(schur):.3e}")
print(f"   bias term: W/(1 + W sb2) = {coef:.4e} (no bias would be W = {W:.4e}: the bias removes {100 * (1 - coef / W):.4f}% of the mean)")

# ----------------------------------------------------------------------------- 6. information, rows, QR
info_centred = within + schur
A = np.vstack([np.sqrt(W_i)[:, None] * Gc, np.sqrt(coef) * gbar])       # (NQ + 1, 6): A^T A = info_centred
print("\n== 6. rows of the square-root form: shape", A.shape, "; |A^T A - Lambda_pass| / |Lambda_pass| =",
      f"{np.linalg.norm(A.T @ A - info_centred) / np.linalg.norm(info_centred):.2e}")

rows = np.vstack([np.eye(6), A])                              # prior (identity) stacked on the pass rows
Rm = np.linalg.qr(rows, mode="reduced")[1]
Ri = np.linalg.solve(Rm, np.eye(6))
Pq = Ri @ Ri.T                                                # covariance of q = (R^T R)^-1
print("   diag(R) of the stacked QR:", np.abs(np.diag(Rm)))

# ----------------------------------------------------------------------------- 7. from q to the state and the metrics
J = model.state_jacobian(np.array([T_EVAL]))[0]               # dx(t)/dp
P6 = J @ S @ Pq @ S.T @ J.T
Ppos = P6[:3, :3]
u = model.los_direction(np.array([T_EVAL]))[0]
los = float(np.sqrt(u @ Ppos @ u))
sky = float(np.sqrt(max(np.trace(Ppos) - los ** 2, 0.0)))
print(f"\n== 7. position knowledge right after the pass: sigma_los = {los:.6g} km, sigma_sky = {sky:.6g} km")
print(f"   (prior: 1000 km per axis, so sigma_los = 1000 km and sigma_sky = {np.sqrt(2) * 1e3:.4g} km)")

# ----------------------------------------------------------------------------- checks against independent routes
mine = np.array([los, sky])
truth = np.array(ref.knowledge_from_covariance(model, ref.covariance_mp(model, [pas], dt=10.0), T_EVAL))   # 50 digits


def err(k):
    return np.abs(np.asarray(k) - truth) / truth


print(f"\n== checks: (sigma_los, sigma_sky) = {truth} km from 50-digit arithmetic (reference.covariance_mp, 10 s samples)")
print("   relative error of")
print("   this script, 4 nodes:                                       ", err(mine))
# the same model for the engine: a constant-velocity chain with the prior factor, and the stations of the reference model
fm = I.Model(Trajectory(model.p_nom, S, [], [Chain(Cruise(), 0)]),
             Geometry([s_.lat for s_ in model.stations], [s_.lon0 for s_ in model.stations], [s_.radius for s_ in model.stations]))


def sources(passes):
    return sources_from_reference(passes)[0]


def knowledge_at(src, t, nq):
    return np.asarray(CA.sigma_at(fm, src, t, nq))[:2]


def rows_of(src, nq):
    """Rows A_k of the square-root form of the pass (A^T A = its information), from the engine."""
    return np.asarray(I.pass_rows(fm, fm.trajectory.arcs(), src.passes, src.passes.b, nq))[0]


fp = sources([pas])
print("   engine, 4 nodes (core.analysis.sigma_at, nq=4):             ", err(knowledge_at(fp, T_EVAL, 4)))
print("   explicit bias parameter, no Schur (covariance_augmented):   ",
      err(ref.knowledge_from_covariance(model, ref.covariance_augmented(model, [pas], dt=10.0), T_EVAL)))
A_eng = rows_of(fp, NQ)
Lam_fast = A_eng.T @ A_eng
print("   |Lambda_pass(engine) - Lambda_pass(this script)| / |Lambda_pass| =",
      f"{np.linalg.norm(Lam_fast - info_centred) / np.linalg.norm(info_centred):.2e}  (same nodes: they are the same computation)")

# ----------------------------------------------------------------------------- how many nodes does one pass need?
print("\n== nodes per pass: relative error of the engine against the 50-digit value, and the rank a pass can carry")
for nq in (2, 3, 4, 6, 8, 12):
    k = knowledge_at(fp, T_EVAL, nq)
    sv = np.linalg.svd(rows_of(fp, nq), compute_uv=False)
    rank = int((sv > 1e-9 * sv[0]).sum())
    print(f"   nq = {nq:2d}: error {err(k)}   rank of the pass rows = {rank}")
print("   A pass with nq nodes has at most nq independent rows (nq - 1 centred ones plus the mean), so nq < 6 cannot carry the")
print("   six directions of the state: a lone pass needs nq >= 6. Many passes together, each in a different geometry, cover them:")

# the same question for a whole schedule: 14 daily passes (4 h, range + Doppler, both with a per-pass bias), knowledge at the end
many = []
for d in range(14):
    a = d * 23.9345 * HOUR + 6 * HOUR
    many += [ref.Pass(0, "doppler", a, a + 4 * HOUR, 1e-7, 60.0, 1e-6), ref.Pass(0, "range", a, a + 4 * HOUR, 1e-3, 60.0, 1e-3)]
fpm = sources(many)
t_end = many[-1].b
k_ref = knowledge_at(fpm, t_end, 12)
print(f"\n   14 daily passes, (sigma_los, sigma_sky) at the end of the last = {k_ref} km (nq = 12); relative change with fewer nodes:")
for nq in (2, 3, 4, 6):
    print(f"   nq = {nq}: ", np.abs(knowledge_at(fpm, t_end, nq) - k_ref) / k_ref)

# ----------------------------------------------------------------------------- what the normal equations lose
print("\n== why the square-root form: range + Doppler, 4 h, no bias")
ps2 = [ref.Pass(0, "doppler", 6 * HOUR, 10 * HOUR, 1e-7, 60.0, None), ref.Pass(0, "range", 6 * HOUR, 10 * HOUR, 1e-3, 60.0, None)]
truth2 = np.array(ref.knowledge_from_covariance(model, ref.covariance_mp(model, ps2, dt=10.0), T_EVAL))
fp2 = sources(ps2)
k_qr = knowledge_at(fp2, T_EVAL, 12)
k_ne = np.array(ref.knowledge_from_covariance(model, ref.covariance(model, ps2, dt=10.0), T_EVAL))   # inverts the normal matrix
print(f"   cond(Lambda) = {np.linalg.cond(ref.information(model, ps2, dt=10.0)):.2e}")
print(f"   50-digit (sigma_los, sigma_sky) = {truth2} km")
print("   relative error, square-root form (engine, QR):    ", np.abs(k_qr - truth2) / truth2)
print("   relative error, invert the normal matrix (float64):", np.abs(k_ne - truth2) / truth2)

# ----------------------------------------------------------------------------- the pass-length law
print("\n== the short-pass law: a pass with a free bias carries information growing like dt^3")
lam = []
for hours in (1.0, 2.0, 4.0):
    pp = ref.Pass(0, "doppler", 6 * HOUR, 6 * HOUR + hours * HOUR, 1e-7, 60.0, 1e3)      # sigma_bias = 1e3 km/s: practically free
    lam.append(np.linalg.eigvalsh(ref.pass_information(model, pp, dt=10.0))[-1])
    print(f"   {hours:3.0f} h pass: largest eigenvalue of Lambda_pass = {lam[-1]:.4e}")
print(f"   ratios 2h/1h = {lam[1] / lam[0]:.2f}, 4h/2h = {lam[2] / lam[1]:.2f}   (dt^3 gives 8; a long pass flattens towards dt)")
