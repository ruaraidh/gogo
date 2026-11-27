"""The python code blocks of the guide pages run, in order, in one namespace per page (what the guide shows works)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["building.md", "recipes.md", "interface.md"]


def blocks(path):
    text = path.read_text()
    return re.findall(r"```python\n(.*?)```", text, flags=re.S)


@pytest.mark.parametrize("page", PAGES)
def test_guide_code_runs(page):
    ns = {}
    for k, code in enumerate(blocks(ROOT / "docs" / "guide" / page)):
        try:
            exec(compile(code, f"{page}[block {k}]", "exec"), ns)
        except Exception as err:                       # name the block that failed
            raise AssertionError(f"{page}, block {k} failed: {type(err).__name__}: {err}\n{code}") from err
