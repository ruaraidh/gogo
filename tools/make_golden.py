"""Record the golden results: one npz per case in tests/golden/data and a manifest.

    PYTHONPATH=.:tests python3 tools/make_golden.py [case ...]       # default: every case, one after another

The checked-in data were recorded from the previous engine (`gogo.fast`, removed in phase 8). Re-record only when a case or the engine is changed on purpose, and say why in the commit: the recorded numbers are the
reference every other engine is held to. One case at a time keeps the memory low (the numeric cases compile large programs)."""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))
from golden import cases, outputs  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent.parent / "tests" / "golden" / "data"


def main(names):
    import jax
    import scipy
    DATA.mkdir(parents=True, exist_ok=True)
    mpath = DATA / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"cases": {}}
    manifest.update(jax=jax.__version__, numpy=np.__version__, scipy=scipy.__version__, engine="core")
    eng = outputs.CoreEngine()
    for n in names or cases.CASES:
        t0 = time.time()
        rec = outputs.record(eng, cases.CASES[n](), cases.EXTRAS.get(n, ()))
        np.savez_compressed(DATA / f"{n}.npz", **rec)
        manifest["cases"][n] = {"family": cases.FAMILY[n], "extras": list(cases.EXTRAS.get(n, ())), "keys": {k: list(v.shape) for k, v in rec.items()},
                                "seconds": round(time.time() - t0, 1)}
        mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        print(f"{n:22s} {len(rec):2d} arrays  {time.time() - t0:6.1f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
