# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for pytest dnn plugin path option parsing."""

import sys
import sysconfig
from pathlib import Path

import pytest

from tests import conftest as project_conftest


def _plugin_dir(root: Path, relative: str) -> Path:
    path = root / relative
    path.mkdir(parents=True)
    (path / "engine.so").write_bytes(b"")
    return Path(relative)


def _absolute_plugin_dir(root: Path, relative: str) -> Path:
    path = root / relative
    path.mkdir(parents=True)
    (path / "engine.so").write_bytes(b"")
    return path


def test_parse_dnn_plugin_paths_accepts_relative_comma_list(
    tmp_path: Path, monkeypatch
) -> None:
    """Relative --dnn-plugin-paths entries are validated from pytest cwd."""
    first = _plugin_dir(tmp_path, "plugins/a")
    second = _plugin_dir(tmp_path, "plugins/b")

    monkeypatch.chdir(tmp_path)

    assert project_conftest._parse_plugin_paths("plugins/a, plugins/b") == [
        first,
        second,
    ]


def test_parse_dnn_plugin_paths_accepts_absolute_path(tmp_path: Path) -> None:
    plugin = _absolute_plugin_dir(tmp_path, "plugins/absolute")

    assert project_conftest._parse_plugin_paths(str(plugin)) == [plugin]


def test_parse_dnn_plugin_paths_accepts_mixed_absolute_and_relative_paths(
    tmp_path: Path, monkeypatch
) -> None:
    relative = _plugin_dir(tmp_path, "plugins/relative")
    absolute = _absolute_plugin_dir(tmp_path, "plugins/absolute")

    monkeypatch.chdir(tmp_path)

    assert project_conftest._parse_plugin_paths(f"plugins/relative, {absolute}") == [
        relative,
        absolute,
    ]


def test_parse_dnn_plugin_paths_ignores_blank_comma_entries(
    tmp_path: Path, monkeypatch
) -> None:
    first = _plugin_dir(tmp_path, "plugins/a")
    second = _plugin_dir(tmp_path, "plugins/b")

    monkeypatch.chdir(tmp_path)

    assert project_conftest._parse_plugin_paths(" plugins/a, ,plugins/b, ") == [
        first,
        second,
    ]


def test_parse_dnn_plugin_paths_rejects_empty_input() -> None:
    with pytest.raises(pytest.UsageError, match="requires at least one path"):
        project_conftest._parse_plugin_paths(" , ")


def test_parse_dnn_plugin_paths_rejects_missing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(pytest.UsageError) as excinfo:
        project_conftest._parse_plugin_paths(str(missing))

    message = str(excinfo.value)
    assert "entries must be directories containing at least one .so file" in message
    assert str(missing) in message


def test_parse_dnn_plugin_paths_rejects_directory_without_shared_library(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(pytest.UsageError) as excinfo:
        project_conftest._parse_plugin_paths(str(empty))

    message = str(excinfo.value)
    assert "entries must be directories containing at least one .so file" in message
    assert str(empty) in message


def test_parse_dnn_plugin_paths_reports_all_invalid_entries(tmp_path: Path) -> None:
    valid = _absolute_plugin_dir(tmp_path, "plugins/valid")
    missing = tmp_path / "missing"
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(pytest.UsageError) as excinfo:
        project_conftest._parse_plugin_paths(f"{valid},{missing},{empty}")

    message = str(excinfo.value)
    assert str(missing) in message
    assert str(empty) in message
    assert str(valid) not in message


def test_parse_dnn_plugin_paths_accepts_windows_plugins(tmp_path: Path) -> None:
    (tmp_path / "miopen_plugin.dll").write_text("", encoding="utf-8")

    assert project_conftest._parse_plugin_paths(str(tmp_path)) == [tmp_path]


@pytest.mark.parametrize("subdir", ["lib", "bin"])
def test_venv_wheel_plugin_dirs_cover_both_wheel_layouts(
    tmp_path: Path, monkeypatch, subdir: str
) -> None:
    """Linux wheels install plugins under lib/, Windows wheels under bin/."""
    site_dir = tmp_path / "site-packages"
    engines = site_dir / "_rocm_sdk_libraries" / subdir / "hipdnn_plugins" / "engines"
    engines.mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sysconfig, "get_path", lambda key: str(site_dir))

    assert engines.resolve() in project_conftest._venv_rocm_sdk_plugin_dirs()
