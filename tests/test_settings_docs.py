"""The settings reference: every field of every settings class is described, and the generated page is up to date."""
import dataclasses
import subprocess
import sys
from pathlib import Path

from gogo import settings as S
from gogo.settings_docs import CLASS_DOCS, FIELD_DOCS

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = {"station_index", "body_index", "body_a_index", "body_b_index", "station_indices", "landmark_index"}


def settings_classes():
    return [c for c in vars(S).values() if isinstance(c, type) and dataclasses.is_dataclass(c)]


def test_every_field_has_a_description():
    for c in settings_classes():
        assert c.__name__ in CLASS_DOCS and len(CLASS_DOCS[c.__name__]) > 20, f"{c.__name__}: no class description in gogo/settings_docs.py"
        docs = FIELD_DOCS.get(c.__name__, {})
        for f in dataclasses.fields(c):
            if f.name not in INTERNAL:
                assert len(docs.get(f.name, "")) > 8, f"{c.__name__}.{f.name}: add a description to gogo/settings_docs.py"
        extra = set(docs) - {f.name for f in dataclasses.fields(c)}
        assert not extra, f"{c.__name__}: descriptions of fields that do not exist: {extra}"


def test_reference_page_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_settings_reference.py"), "--check"], cwd=ROOT)
    assert r.returncode == 0, "run: python tools/gen_settings_reference.py"
