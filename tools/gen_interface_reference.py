"""Generate docs/guide/interface-reference.md, the reference of the interface (the classes of `gogo` and the methods of `Scenario`) and of the results,
from the signatures and the docstrings.

    python tools/gen_interface_reference.py          # write the page
    python tools/gen_interface_reference.py --check  # exit 1 when the page on disk is not up to date
"""
import dataclasses
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gogo                                            # noqa: E402
from gogo import analysis, flyby, optimize, results, scenario   # noqa: E402

PAGE = ROOT / "docs" / "guide" / "interface-reference.md"
CLASSES = ["Scenario", "Station", "Trajectory", "Arc", "Cruise", "Kepler", "Proximity", "Flyby", "Planetocentric", "Patch", "Impulse", "AccelNoise", "Prior",
           "Pass", "Event", "Latency", "Earth", "SmallBody", "Srp"]
RESULTS = [scenario.Evolution, analysis.DropoutStudy, results.Gradients, results.NoiseScaling, results.WindowSweep, optimize.ScheduleOptimum,
           flyby.BPlaneKnowledge, flyby.Amplification, flyby.Linearity]
STUDIES = ["evolution", "covariance", "dropouts", "gradient", "noise_scaling", "window_sweep", "optimise", "bplane", "bplane_evolution", "amplification",
           "linearity_check", "drop", "degrade", "source", "describe"]


def first(doc):
    return " ".join((inspect.getdoc(doc) or "").split("\n\n")[0].split())


def default(f):
    if f.default is not dataclasses.MISSING:
        return f"`{f.default!r}`"
    return "" if f.default_factory is dataclasses.MISSING else "`" + repr(f.default_factory()) + "`"


def fields_table(c):
    rows = [f for f in dataclasses.fields(c) if f.init and not f.name.startswith("_")]
    if not rows:
        return ""
    out = ["| field | default |", "|---|---|"]
    out += [f"| `{f.name}` | {default(f)} |" for f in rows]
    return "\n".join(out) + "\n"


def build() -> str:
    L = ["# Reference: the interface and its results", "",
         "Generated from the signatures and docstrings by `tools/gen_interface_reference.py`; the guide is [The interface](interface.md).", "",
         "## Constructors", ""]
    for n in CLASSES:
        c = getattr(gogo, n)
        L += [f"### `{n}`", "", first(c), ""]
        if dataclasses.is_dataclass(c):
            L.append(fields_table(c))
    L += ["## Studies of a `Scenario`", "", "| method | what it does |", "|---|---|"]
    for n in STUDIES:
        m = getattr(gogo.Scenario, n)
        L.append(f"| `{n}{inspect.signature(m).replace(parameters=list(inspect.signature(m).parameters.values())[1:])}` | {first(m)} |")
    L += ["", "## Results", "", "Every result has `.table()` (text) and `.plot()` (a matplotlib figure).", ""]
    for c in RESULTS:
        L += [f"### `{c.__name__}`", "", first(c), ""]
        if dataclasses.is_dataclass(c):
            L.append(fields_table(c))
    return "\n".join(L).replace("|  |", "| |").rstrip() + "\n"


if __name__ == "__main__":
    text = build()
    if "--check" in sys.argv:
        sys.exit(0 if PAGE.exists() and PAGE.read_text() == text else 1)
    PAGE.write_text(text)
    print("wrote", PAGE)
