import numpy as np
import pytest

from gogo import reference as ref

HOUR = 3600.0


@pytest.fixture
def model():
    return ref.demo_model(2)


def fd_partials(model, name, st, t, p, rel=1e-6):
    h, _ = ref.OBSERVABLES[name]
    out = np.zeros((len(t), 6))
    for j in range(6):
        step = rel * max(abs(p[j]), 1e-3 * model.prior_sigma[j] * 1e3)
        dp = np.zeros(6)
        dp[j] = step
        out[:, j] = (h(model, st, t, p + dp) - h(model, st, t, p - dp)) / (2 * step)
    return out


@pytest.mark.parametrize("name", ["range", "doppler"])
def test_partials_vs_finite_difference(model, name):
    t = np.linspace(0, 3 * HOUR * 8, 25)
    _, dh = ref.OBSERVABLES[name]
    G = dh(model, 0, t, model.p_nom)
    Gfd = fd_partials(model, name, 0, t, model.p_nom)
    scale = np.abs(G).max(axis=0) + 1e-30
    assert np.all(np.abs(G - Gfd) / scale < 1e-5)


def test_doppler_is_range_derivative(model):
    t0 = 5 * HOUR
    eps = 1.0
    rho = lambda t: ref.h_range(model, 0, np.array([t]), model.p_nom)[0]
    fd = (rho(t0 + eps) - rho(t0 - eps)) / (2 * eps)
    dop = ref.h_doppler(model, 0, np.array([t0]), model.p_nom)[0]
    assert dop == pytest.approx(fd, rel=1e-6)


def test_prior_only_is_identity(model):
    assert np.allclose(ref.covariance(model, []), np.eye(6))


def test_sampling_independence(model):
    passes = [ref.Pass(0, "doppler", 2 * HOUR, 9 * HOUR, 1e-7),
              ref.Pass(1, "range", 20 * HOUR, 26 * HOUR, 1e-3)]
    L1 = ref.information(model, passes, dt=120.0)
    L2 = ref.information(model, passes, dt=15.0)
    assert np.allclose(L1, L2, rtol=1e-5, atol=0)


def test_information_monotone(model):
    p1 = [ref.Pass(0, "doppler", 2 * HOUR, 6 * HOUR, 1e-7)]
    p2 = p1 + [ref.Pass(1, "doppler", 30 * HOUR, 34 * HOUR, 1e-7)]
    d = ref.information(model, p2) - ref.information(model, p1)
    assert np.linalg.eigvalsh(d).min() > -1e-9 * np.abs(d).max()
    # and covariance shrinks
    P1, P2 = ref.covariance(model, p1), ref.covariance(model, p2)
    assert np.linalg.eigvalsh(P1 - P2).min() > -1e-7 * np.abs(P1).max()


def _biased_passes():
    return [ref.Pass(0, "doppler", 2 * HOUR, 8 * HOUR, 1e-7, sigma_bias=3e-8),
            ref.Pass(1, "doppler", 20 * HOUR, 27 * HOUR, 1e-7, sigma_bias=3e-8),
            ref.Pass(0, "range", 40 * HOUR, 45 * HOUR, 1e-3, sigma_bias=3e-4),
            ref.Pass(0, "doppler", 44 * HOUR, 49 * HOUR, 1e-7)]


def test_centred_schur_matches_direct_formula(model):
    """Per-pass information: stable centred form vs Lpp - Lpb Lpb^T / Lbb (algebraic identity)."""
    for ps in _biased_passes()[:3]:
        Lpp, Lpb, Lbb = ref.pass_blocks(model, ps)
        direct = Lpp - np.outer(Lpb, Lpb) / Lbb
        centred = ref.pass_information(model, ps)
        assert np.abs(direct - centred).max() < 1e-10 * np.abs(centred).max()


def test_schur_consistent_with_augmented_inverse(model):
    """Brute-force augmented normal matrix (one explicit bias per pass) vs Schur-eliminated
    information, checked through the residual |Lambda P_aug - I|.

    A direct element-wise comparison of covariances is not meaningful here: the augmented
    matrix has condition number ~1e14, so float64 cannot resolve the weak directions (this was
    confirmed against a 50-digit inverse). The centred Schur form is the accurate one.
    """
    passes = _biased_passes()
    L = ref.information(model, passes)
    P_aug = ref.covariance_augmented(model, passes)
    assert np.abs(L @ P_aug - np.eye(6)).max() < 1e-3


def _info_trace(model, dur, bias):
    mid = 6 * HOUR
    ps = [ref.Pass(0, "doppler", mid - dur / 2, mid + dur / 2, 1e-7,
                   sigma_bias=(1e3 if bias else None))]    # effectively free bias
    return np.trace(ref.information(model, ps) - np.eye(6))


def test_short_pass_scaling_with_free_bias(model):
    """With a free per-pass bias only the within-pass variation of g counts: info ~ dt^3.
    Without bias info ~ dt."""
    durs = np.array([120.0, 240.0, 480.0])  # well below the diurnal period
    with_b = np.array([_info_trace(model, d, True) for d in durs])
    no_b = np.array([_info_trace(model, d, False) for d in durs])
    slope_b = np.polyfit(np.log(durs), np.log(with_b), 1)[0]
    slope_n = np.polyfit(np.log(durs), np.log(no_b), 1)[0]
    assert slope_n == pytest.approx(1.0, abs=0.05)
    assert slope_b == pytest.approx(3.0, abs=0.15)
