"""The persistent compilation cache helper."""
import jax

import gogo


def test_enable_cache_sets_the_folder_and_caches_everything(tmp_path):
    before = jax.config.jax_compilation_cache_dir
    try:
        folder = gogo.enable_cache(tmp_path / "jax")
        assert folder.is_dir() and jax.config.jax_compilation_cache_dir == str(folder)
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
    finally:
        jax.config.update("jax_compilation_cache_dir", before)
