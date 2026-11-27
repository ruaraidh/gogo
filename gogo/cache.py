"""The persistent compilation cache: the first call of a study in a new Python process spends most of its time in JAX compiling the computation
for the sizes of that scenario (about 13 s for a knowledge evolution), while the arithmetic takes a fraction of a second. With the cache on,
the compiled code is written to disk and a later process (a restarted notebook, a web server, another test file) loads it instead.

    import gogo
    gogo.enable_cache()                    # ~/.cache/gogo/jax, or the folder in $GOGO_JAX_CACHE
    gogo.enable_cache("my/cache/folder")

A cached function is keyed on its compiled code and the array sizes: changing the engine or upgrading JAX recompiles what changed, and a scenario of
the same size reuses the cache of another. The folder can be deleted at any time."""
from __future__ import annotations

import os
from pathlib import Path


def enable_cache(directory=None) -> Path:
    """Turn on JAX's persistent compilation cache in `directory` (default: `$GOGO_JAX_CACHE`, else `~/.cache/gogo/jax`); returns the folder.
    Call it once, before the first computation."""
    import jax
    path = Path(directory or os.environ.get("GOGO_JAX_CACHE") or Path.home() / ".cache" / "gogo" / "jax").expanduser()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)        # cache every function, not only the slow ones
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return path
