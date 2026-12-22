"""Regression tests for the shared pytest safety fixtures."""

from pathlib import Path

import pytest

from ormah import config, setup
from ormah.embeddings.cache import get_fastembed_cache_dir
from tests import REAL_HOME


def test_home_is_not_the_developers():
    assert Path.home() != REAL_HOME
    # Module constants resolve at import, before any per-test fixture runs.
    assert setup.ENV_DIR != REAL_HOME / ".config" / "ormah"


@pytest.mark.parametrize("run", [1, 2])
def test_each_test_starts_with_an_empty_home(run):
    assert list(Path.home().iterdir()) == []
    (Path.home() / "left-behind").touch()


def test_fastembed_cache_isolated_from_real_ormah_install(isolate_fastembed_cache):
    cache_dir = get_fastembed_cache_dir()
    real_ormah_data_dir = REAL_HOME / ".local" / "share" / "ormah"

    assert cache_dir == isolate_fastembed_cache
    assert not cache_dir.is_relative_to(real_ormah_data_dir)

    cleanup_probe = cache_dir / ".cleanup-probe.incomplete"
    cleanup_probe.write_text("partial download", encoding="utf-8")
    cleanup_probe.unlink()

    assert not cleanup_probe.exists()


def test_settings_ignore_the_real_home_env_file():
    real_env_file = REAL_HOME / ".config" / "ormah" / ".env"

    assert str(real_env_file) not in config._EXISTING_ENV_FILES


def test_settings_ignore_a_checkout_env_file(tmp_path, monkeypatch):
    # config also reads a relative ".env", so a developer's checkout file would reach the suite.
    (tmp_path / ".env").write_text("ORMAH_CONSOLIDATION_MAX_CLUSTERS_PER_RUN=3\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    default = config.Settings.model_fields["consolidation_max_clusters_per_run"].default

    assert config.Settings().consolidation_max_clusters_per_run == default
