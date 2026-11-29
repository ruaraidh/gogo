"""Generate docs/guide/settings.md, the reference of every settings field, from the dataclasses and `gogo/settings_docs.py`.

    python tools/gen_settings_reference.py          # write the page
    python tools/gen_settings_reference.py --check  # exit 1 when the page on disk is not up to date
"""
import dataclasses
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gogo import settings as S                       # noqa: E402
from gogo.settings_docs import CLASS_DOCS, FIELD_DOCS   # noqa: E402

ORDER = ["Scenario", "SpacecraftSettings", "EarthSettings", "StationSettings", "TrackingSettings", "LinkSettings",
         "EventSettings", "ManoeuvreSettings", "ExecutionError", "AccelerationNoiseSettings", "FlybySettings", "SmallBodySettings", "SrpSettings",
         "LandmarkSettings", "MoonOrientationSettings"]
INTERNAL = {"station_index", "body_index", "body_a_index", "body_b_index", "station_indices", "landmark_index"}

# what a field holds, when it is another table, and what a name refers to
CONTAINS = {
    ("Scenario", "spacecraft"): "SpacecraftSettings", 
    ("Scenario", "stations"): "StationSettings", ("Scenario", "tracking"): "TrackingSettings", ("Scenario", "earth"): "EarthSettings",
    ("Scenario", "events"): "EventSettings", ("Scenario", "links"): "LinkSettings", ("Scenario", "flyby"): "FlybySettings",
    ("Scenario", "small_body"): "SmallBodySettings", ("SpacecraftSettings", "srp"): "SrpSettings",
    ("SpacecraftSettings", "manoeuvres"): "ManoeuvreSettings", ("ManoeuvreSettings", "error"): "ExecutionError", ("SpacecraftSettings", "accel_noise"): "AccelerationNoiseSettings",
}
NAMES = {   # (class, field) -> "Class.field" whose value it names
    ("TrackingSettings", "station"): "StationSettings.name", ("TrackingSettings", "body"): "SpacecraftSettings.name",
    ("LinkSettings", "body_a"): "SpacecraftSettings.name", ("LinkSettings", "body_b"): "SpacecraftSettings.name",
    ("EventSettings", "stations"): "StationSettings.name",
}


def anchor(cls, field=None):
    return f"#{cls.lower()}" + (f"-{field.replace('_', '-')}" if field else "")


def link_classes(text):
    """`ClassName` and `Class.field` in backticks become links to the tables."""
    def sub(m):
        name = m.group(1)
        if name in ORDER:
            return f"[`{name}`]({anchor(name)})"
        if "." in name and name.split(".")[0] in ORDER:
            c, f = name.split(".", 1)
            if f in FIELD_DOCS.get(c, {}):
                return f"[`{name}`]({anchor(c)})"
        return m.group(0)
    return re.sub(r"`([A-Za-z_.]+)`", sub, text)


def default_text(f):
    if f.default is not dataclasses.MISSING:
        d = f.default
    elif f.default_factory is not dataclasses.MISSING:
        d = f.default_factory()
        return f"`{type(d).__name__}()`"
    else:
        return "required"
    if isinstance(d, tuple) and d and dataclasses.is_dataclass(d[0]):
        return f"`({type(d[0]).__name__}(),)`"
    if isinstance(d, float):
        return f"`{d:g}`"
    return f"`{d!r}`"


def type_text(cls, f):
    t = str(f.type).replace("|", "or")
    tgt = CONTAINS.get((cls, f.name))
    if tgt:
        return f"tuple of [`{tgt}`]({anchor(tgt)})" if f.name in ("manoeuvres", "accel_noise", "bodies", "stations", "tracking", "events", "links") else f"[`{tgt}`]({anchor(tgt)})"
    if (cls, f.name) in NAMES:
        c, fld = NAMES[(cls, f.name)].split(".")
        return f"name (of a [`{c}`]({anchor(c)}))" if "tuple" not in t else f"names (of [`{c}`]({anchor(c)}))"
    return t


def build():
    out = ["# Settings tables (internal)", "",
           "!!! note \"Internal\"", "    A scenario is written with the [interface](interface.md) (the fields are in the [interface reference](interface-reference.md)). These are the tables it "
           "lowers to, which the engine reads and the earlier constructors still build; they are kept for one more release.", "",
           "Every field of every settings table: its type, default, units and frame, and what it applies to. Generated from the code "
           "(`gogo/settings_docs.py`), so it cannot drift: a test fails when a field has no description. "
           "Tables link to each other where one holds or names another; see also [Frames and conventions](frames.md) and "
           "[Building a scenario](building.md).", "",
           "```text", "Scenario", "├─ spacecraft : SpacecraftSettings   (state: cartesian | kepler | keprad, with origin and axes)", "│                    ├─ manoeuvres : ManoeuvreSettings, ...",
           "│                    └─ accel_noise : AccelerationNoiseSettings, ...",
           "├─ stations : StationSettings, ...",
           "├─ tracking : TrackingSettings, ...   (station = a station NAME, body = a body NAME)",
           "├─ links : LinkSettings, ...          (body_a, body_b = body NAMES)",
           "├─ events : EventSettings, ...        (stations = station NAMES)", "├─ earth : EarthSettings",
           "├─ flyby : FlybySettings | None", "└─ small_body : SmallBodySettings | None   (proximity: the spacecraft have dynamics 'proximity', origin = its name)", "```", "",
           "Stations and bodies are referred to by **name** everywhere; a wrong or missing name raises an error that lists the valid ones.", ""]
    for cls in ORDER:
        c = getattr(S, cls)
        out += [f"## {cls}", "", link_classes(CLASS_DOCS[cls]), ""]
        out += ["| Field | Type | Default | Description |", "|---|---|---|---|"]
        for f in dataclasses.fields(c):
            if f.name in INTERNAL:
                continue
            desc = link_classes(FIELD_DOCS[cls][f.name]).replace("|", "\\|")
            if (cls, f.name) in NAMES:
                desc += f" (the `name` of a [`{NAMES[(cls, f.name)].split('.')[0]}`]({anchor(NAMES[(cls, f.name)].split('.')[0])}))" if False else ""
            out.append(f"| <a id=\"{cls.lower()}-{f.name.replace('_', '-')}\"></a>`{f.name}` | {type_text(cls, f)} | {default_text(f)} | {desc} |")
        out.append("")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    text = build()
    path = ROOT / "docs" / "guide" / "settings.md"
    if "--check" in sys.argv:
        sys.exit(0 if path.exists() and path.read_text() == text else 1)
    path.write_text(text)
    print("wrote", path)
