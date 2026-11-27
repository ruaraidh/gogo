"""Golden parity for the engine redesign (docs/redesign.md).

Every case of `tests/golden/cases.py` is run through the core engine and compared with the numbers recorded from the previous engine
(`gogo.fast`, removed in phase 8; data in `tests/golden/data`).

    PYTHONPATH=.:tests python3 -m pytest -q tests/test_golden.py
"""
import json
import os
import pathlib

import numpy as np
import pytest

from golden import cases, compare, outputs

DATA = pathlib.Path(__file__).parent / "golden" / "data"
ENGINE = "core"
HARDWARE_MARGIN = 1.0


def test_every_case_has_a_record_and_a_family():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for n in cases.CASES:
        assert (DATA / f"{n}.npz").exists(), f"no golden data for {n}: run tools/make_golden.py {n}"
        assert n in manifest["cases"] and cases.FAMILY[n] in cases.RTOL
    assert set(manifest["cases"]) == set(cases.CASES), "the manifest lists cases that no longer exist"
    for n in cases.EXTRAS:
        assert n in cases.CASES and set(cases.EXTRAS[n]) <= set(outputs.ANALYSES)


def test_the_recorded_arrays_are_finite_and_complete():
    for n in cases.CASES:
        rec = np.load(DATA / f"{n}.npz")
        keys = set(rec.files)
        assert {"evolution.t", "evolution.P", "evolution.sigma_rtn", "evolution.x_nom"} <= keys, n
        for k in keys:
            assert np.isfinite(rec[k]).all(), f"{n}: {k}"
        P = rec["evolution.P"]
        assert np.allclose(P, np.swapaxes(P, -1, -2), rtol=1e-6, atol=0.0) or np.abs(P - np.swapaxes(P, -1, -2)).max() <= 1e-6 * np.abs(P).max(), n


def test_comparison_is_scale_free_and_catches_differences():
    P = np.array([[[4.0, 1e-3], [1e-3, 1e-6]]])               # a valid covariance (correlation 0.5)
    assert compare.error("x.P", P * (1 + 1e-12), P) < 1e-11
    big = P.copy()
    big[0, 1, 1] *= 1 + 1e-3                                       # a change of the small variance is a large error in correlation scale
    assert compare.error("x.P", big, P) > 1e-4
    assert compare.error("a.sigma", np.array([1e-9, 1.0]), np.array([1e-9, 1.0])) == 0.0
    assert compare.error("a.sigma", np.zeros(3), np.zeros(3)) == 0.0
    assert compare.error("a.sigma", np.zeros(2), np.zeros(3)) == np.inf
    assert compare.compare({"a": np.ones(2)}, {"a": np.ones(2), "b": np.ones(2)}, 1e-9) == [("b", np.inf)]
    # a per-key tolerance loosens only the key it names
    got, want = {"a": np.array([1.0 + 1e-7]), "b": np.array([1.0 + 1e-7])}, {"a": np.ones(1), "b": np.ones(1)}
    assert [k for k, _ in compare.compare(got, want, 1e-9, {"a": 1e-6})] == ["b"]


@pytest.mark.parametrize("name", list(cases.CASES))
def test_case_matches_the_record(name):
    want = dict(np.load(DATA / f"{name}.npz"))
    try:
        got = outputs.record(outputs.ENGINES[ENGINE](), cases.CASES[name](), cases.EXTRAS.get(name, ()))
    except NotImplementedError as e:
        pytest.skip(str(e))
    rtol = cases.RTOL[cases.FAMILY[name]] * HARDWARE_MARGIN
    bad = compare.compare(got, want, rtol, cases.KEY_RTOL.get(name))
    assert not bad, f"{name} ({ENGINE}): " + ", ".join(f"{k} {e:.2e}" for k, e in bad) + f" (tolerance {rtol:g})"
