"""Frames: every frame has a definition, the words are validated with helpful errors, conversions are consistent, the guide section is current."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gogo import frames as F
from gogo.settings import EarthSettings

ROOT = Path(__file__).resolve().parents[1]
EPS = np.radians(F.OBLIQUITY_J2000_DEG)
XE = np.array([1.4e8, 2.0e7, 0.0, -4.0, 29.0, 0.0])            # an Earth heliocentric state, ecliptic axes


def test_every_frame_has_a_definition_and_the_page_anchors_exist():
    names = [f.name for f in F.all_frames()]
    assert sorted(names) == sorted(F.DEFINITIONS)
    page = (ROOT / "docs" / "guide" / "frames.md").read_text()
    for name in list(F.DEFINITIONS) + list(F.OTHER_FRAMES):
        assert f'<a id="{name}"></a>' in page, f"frames.md has no definition anchor for {name}"
        assert name in F.describe(name)


def test_words_are_validated_and_errors_list_the_valid_ones():
    with pytest.raises(ValueError, match="valid"):
        F.Frame("mars", "equatorial")
    with pytest.raises(ValueError, match="equatorial"):
        F.Frame("earth", "galactic")
    with pytest.raises(ValueError, match="known"):
        F.describe("nonsense")
    assert F.Frame("sun", "ecliptic").name == "heliocentric_ecliptic"


def test_axes_rotation_matches_the_definitions():
    z_eq = F.convert_vector([0.0, 0.0, 1.0], "equatorial", "ecliptic", EPS)       # the celestial pole seen in ecliptic axes
    assert np.allclose(z_eq, [0.0, np.sin(EPS), np.cos(EPS)])
    assert np.allclose(F.convert_vector([1.0, 0.0, 0.0], "equatorial", "ecliptic", EPS), [1.0, 0.0, 0.0])     # shared x axis
    v = np.array([0.3, -0.2, 0.9])
    assert np.allclose(F.convert_vector(F.convert_vector(v, "equatorial", "ecliptic", EPS), "ecliptic", "equatorial", EPS), v)
    assert np.isclose(np.linalg.det(F.rotation("equatorial", "ecliptic", EPS)), 1.0)
    assert np.isclose(EPS, np.radians(EarthSettings().obliquity_deg), atol=1e-6)      # the default obliquity is the same number


def test_state_conversion_round_trips_and_moves_the_origin():
    x = np.array([7000.0, 1000.0, -2000.0, 1.0, 7.0, 2.0])
    XM = np.array([3.6e5, 1.2e5, -2.0e4, -0.3, 0.9, 0.05])                                # the Moon relative to the Earth, ecliptic
    for a in F.all_frames():
        for b in F.all_frames():
            y = F.convert_state(x, a, b, XE, EPS, moon_state_ecliptic=XM)
            assert np.allclose(F.convert_state(y, b, a, XE, EPS, moon_state_ecliptic=XM), x, rtol=1e-12, atol=1e-6)
    helio = F.convert_state(x, F.Frame("earth", "ecliptic"), F.Frame("sun", "ecliptic"), XE, EPS)
    assert np.allclose(helio, x + XE)
    with pytest.raises(ValueError, match="Earth's heliocentric state"):
        F.convert_state(x, F.Frame("earth", "ecliptic"), F.Frame("sun", "ecliptic"))
    same_origin = F.convert_state(x, F.Frame("earth", "equatorial"), F.Frame("earth", "ecliptic"), None, EPS)     # no Earth state needed
    assert np.isclose(np.linalg.norm(same_origin[:3]), np.linalg.norm(x[:3]))


def test_covariance_rotation_preserves_the_trace_and_state_blocks():
    P = np.diag([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    Q = F.convert_covariance(P, "equatorial", "ecliptic", EPS)
    assert np.isclose(np.trace(Q), np.trace(P)) and np.allclose(Q, Q.T)
    assert np.allclose(F.convert_covariance(Q, "ecliptic", "equatorial", EPS), P)
    assert F.convert_covariance(np.eye(3), "equatorial", "ecliptic", EPS).shape == (3, 3)


def test_guide_section_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_frames_section.py"), "--check"], cwd=ROOT)
    assert r.returncode == 0, "run: python tools/gen_frames_section.py"


def test_the_obliquity_is_fixed_and_is_dbeps():
    """The ecliptic axes are DBE-P's ECLIPJ2000: one obliquity (84381.448") for gogo and its back-ends; another value is refused."""
    import dbep
    import pytest
    from gogo import frames
    assert abs(np.radians(frames.OBLIQUITY_J2000_DEG) - dbep.OBLIQUITY_J2000) < 1e-16
    with pytest.raises(ValueError, match="fixed"):
        EarthSettings(obliquity_deg=23.44)
