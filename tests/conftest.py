"""Test configuration: the persistent compilation cache (`gogo.cache`) in `.jax_cache` of the project, so that the test files, each in its
own process, and later runs share the compiled computations. `GOGO_NO_CACHE=1` runs without it (a cold run)."""
import os
from pathlib import Path

if not os.environ.get("GOGO_NO_CACHE"):
    import gogo
    gogo.enable_cache(Path(__file__).resolve().parent.parent / ".jax_cache")
