# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for tools/check_deserialize.py's file selection, encoding and output.

The tool runs as a child process against a stand-in hipdnn_frontend that
records what from_json received and rejects the text "bad".
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_deserialize.py"

_STUB = """
import os

class PluginLoadingMode:
    ABSOLUTE = 0

def set_engine_plugin_paths(paths, mode):
    pass

class Handle:
    pass

class Result:
    def __init__(self, bad=False):
        self.bad = bad

    def is_bad(self):
        return self.bad

    def get_message(self):
        return "rejected"

class Graph:
    def from_json(self, text):
        with open(os.environ["STUB_SEEN"], "w", encoding="utf-8", newline="") as f:
            f.write(text)
        return Result(text == "bad")

    def validate(self):
        return Result()

    def build_operation_graph(self, handle):
        return Result()
"""


@pytest.fixture
def check(tmp_path: Path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "hipdnn_frontend.py").write_text(_STUB, encoding="utf-8")

    def run(*paths, **env):
        return subprocess.run(
            # utf8=0: the encoding bugs only show with the locale's encoding.
            [sys.executable, "-X", "utf8=0", str(_TOOL), *map(str, paths)],
            capture_output=True,
            env={
                **os.environ,
                "PYTHONUTF8": "0",
                "PYTHONPATH": str(stub),
                "STUB_SEEN": str(tmp_path / "seen.txt"),
                **env,
            },
        )

    return run


def _graph(path: Path, text: str = "{}", encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return path


@pytest.mark.parametrize(
    ("name", "encoding"),
    [("\u0394", "utf-8"), ("\u0201", "utf-8"), ("plain", "utf-8-sig")],
)
def test_opgraph_reads_graphs_as_utf8(
    check, tmp_path: Path, name: str, encoding: str
) -> None:
    text = f'{{"name": "{name}"}}'
    result = check(_graph(tmp_path / "g.json", text, encoding))

    assert result.returncode == 0, result.stdout
    assert (tmp_path / "seen.txt").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("target", ["run[1]", "run[1]/g[1].json"])
def test_an_existing_path_with_brackets_is_taken_literally(
    check, tmp_path: Path, target: str
) -> None:
    _graph(tmp_path / "run[1]" / "g[1].json")

    result = check(tmp_path / target)

    assert result.returncode == 0, result.stderr
    assert b"files=1  ok=1" in result.stdout


def test_a_pattern_matching_nothing_is_an_error(check, tmp_path: Path) -> None:
    good = _graph(tmp_path / "ok" / "g.json")

    result = check(good, tmp_path / "nope_typo" / "*.json")

    assert result.returncode == 2
    assert b"nope_typo" in result.stderr


def test_a_glob_does_not_report_directories(check, tmp_path: Path) -> None:
    _graph(tmp_path / "a" / "g.json")
    (tmp_path / "a" / "sub").mkdir()

    result = check(tmp_path / "a" / "*")

    assert result.returncode == 0, result.stdout
    assert b"files=1  ok=1" in result.stdout


def test_failures_are_reported_on_a_narrow_stdout(check, tmp_path: Path) -> None:
    bad = _graph(tmp_path / "\u0394.json", "bad")

    result = check(bad, PYTHONIOENCODING="cp1252")

    assert result.returncode == 1, result.stderr
    assert b"fail=1" in result.stdout
    assert b"\\u0394.json" in result.stdout
