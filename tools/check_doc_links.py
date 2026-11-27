"""Check that the code links in the docs still point at the definition they name.

The architecture and walkthrough pages link to GitLab with a line range, for example
    [`pass_information_matrix`](https://gitlab.esa.int/.../-/blob/main/gogo/core/information.py#L147-153)
Line numbers move when code moves. This script reads every such link in docs/*.md (and README.md), opens the file in the working tree,
and checks that the anchored line holds a `def`/`class` (or an assignment) of the linked name. It prints the current location of
every link that no longer matches and exits with status 1, so it can run in CI:

    python tools/check_doc_links.py            # check
    python tools/check_doc_links.py --fix      # rewrite the anchors that moved

Links to a whole file (no anchor) are checked for existence only. A link whose label is not a plain symbol name (for example
`step 3` into an example script) is checked for existence and a valid line number only.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[`([^`]+)`\]\((https://gitlab\.esa\.int/[^)]*?/-/blob/[^/]+/)([^)#]+)(?:#L(\d+)(?:-(\d+))?)?\)")


def definitions(path: Path):
    src = path.read_text()
    out = {}
    for n in ast.walk(ast.parse(src)) if path.suffix == ".py" else []:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            start = min([n.lineno] + [d.lineno for d in n.decorator_list])
            out.setdefault(n.name, (start, n.end_lineno))
            if isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, ast.FunctionDef):
                        out[f"{n.name}.{m.name}"] = (m.lineno, m.end_lineno)
    return src.splitlines(), out


def main(fix: bool) -> int:
    bad = 0
    for md in sorted(list((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]):
        text, changed = md.read_text(), False

        def repl(m):
            nonlocal bad, changed
            label, base, rel, a, b = m.groups()
            path = ROOT / rel
            if not path.exists():
                print(f"{md.name}: {rel} does not exist")
                bad += 1
                return m.group(0)
            if a is None or path.suffix != ".py":
                return m.group(0)
            lines, defs = definitions(path)
            a, b = int(a), int(b) if b else None
            if a > len(lines):
                bad += 1
                if label in defs:
                    s0, e0 = defs[label]
                    print(f"{md.name}: `{label}` is at {rel}#L{s0}-{e0} (the link says L{a}, past the end of the file)")
                    if fix:
                        changed = True
                        return f"[`{label}`]({base}{rel}#L{s0}-{e0})"
                else:
                    print(f"{md.name}: {rel}#L{a} is past the end of the file")
                return m.group(0)
            name = label
            if name in defs:
                s, e = defs[name]
                if (a, b) != (s, e):
                    print(f"{md.name}: `{label}` is at {rel}#L{s}-{e} (the link says L{a}{'-' + str(b) if b else ''})")
                    bad += 1
                    if fix:
                        changed = True
                        return f"[`{label}`]({base}{rel}#L{s}-{e})"
                return m.group(0)
            if re.match(rf"{re.escape(name)}\s*[:=]", lines[a - 1]):   # module-level constant
                return m.group(0)
            if name.isidentifier() and not any(name == k.split(".")[-1] for k in defs):
                hits = [i + 1 for i, l in enumerate(lines) if re.match(rf"{re.escape(name)}\s*[:=]", l)]
                if hits:
                    print(f"{md.name}: `{label}` is at {rel}#L{hits[0]} (the link says L{a})")
                    bad += 1
                    if fix:
                        changed = True
                        return f"[`{label}`]({base}{rel}#L{hits[0]})"
                    return m.group(0)
                print(f"{md.name}: `{label}` is not defined in {rel}")
                bad += 1
            return m.group(0)

        new = LINK.sub(repl, text)
        if fix and changed:
            md.write_text(new)
    print("all code links are current" if bad == 0 else f"{bad} link(s) out of date")
    return 1 if bad and not fix else 0


if __name__ == "__main__":
    sys.exit(main("--fix" in sys.argv))
