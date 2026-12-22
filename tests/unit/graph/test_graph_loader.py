# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for GraphLoader file handling and tensor extraction."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

from dnn_benchmarking.common.exceptions import GraphLoadError
from dnn_benchmarking.graph import GraphLoader

# "Ł" encodes to C5 81; 0x81 is undefined in cp1252, so a locale-decoded read
# raises on Windows instead of merely garbling the name.
_NON_ASCII_NAME = "conv_Łódź_µ"


def _write_graph(path: Path, graph: Any, *, bom: bool = False) -> Path:
    data = json.dumps(graph, ensure_ascii=False).encode("utf-8")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)
    return path


class TestLoadJson:
    """Tests for GraphLoader.load_json()."""

    def test_loads_graph(
        self, tmp_path: Path, sample_conv_fwd_json: Dict[str, Any]
    ) -> None:
        path = _write_graph(tmp_path / "g.json", sample_conv_fwd_json)

        assert GraphLoader().load_json(path) == sample_conv_fwd_json

    def test_missing_file_raises_graph_load_error(self, tmp_path: Path) -> None:
        with pytest.raises(GraphLoadError, match="not found"):
            GraphLoader().load_json(tmp_path / "absent.json")

    def test_directory_raises_graph_load_error(self, tmp_path: Path) -> None:
        with pytest.raises(GraphLoadError, match="Cannot read graph file"):
            GraphLoader().load_json(tmp_path)

    def test_invalid_json_raises_graph_load_error(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.json"
        path.write_text('{"nodes": [', encoding="utf-8")

        with pytest.raises(GraphLoadError, match="Invalid JSON"):
            GraphLoader().load_json(path)

    def test_empty_file_raises_graph_load_error(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.json"
        path.write_bytes(b"")

        with pytest.raises(GraphLoadError, match="Invalid JSON"):
            GraphLoader().load_json(path)

    @pytest.mark.parametrize("root", [[1, 2], "graph", 7, None])
    def test_non_object_root_raises_graph_load_error(
        self, tmp_path: Path, root: Any
    ) -> None:
        """A JSON array/scalar root used to escape as AttributeError later."""
        path = _write_graph(tmp_path / "root.json", root)

        with pytest.raises(GraphLoadError, match="root must be an object"):
            GraphLoader().load_json(path)

    def test_accepts_utf8_bom(self, tmp_path: Path) -> None:
        """PowerShell 5.1 and Windows editors write UTF-8 with a BOM."""
        graph = {"name": "bom_graph", "nodes": [{"type": "x"}], "tensors": []}
        path = _write_graph(tmp_path / "bom.json", graph, bom=True)

        assert GraphLoader().load_json(path) == graph

    def test_non_utf8_bytes_raise_graph_load_error(self, tmp_path: Path) -> None:
        path = tmp_path / "latin1.json"
        path.write_bytes(b'{"name": "caf\xe9", "nodes": [1]}')

        with pytest.raises(GraphLoadError, match="not valid UTF-8"):
            GraphLoader().load_json(path)

    def test_reads_utf8_regardless_of_locale_encoding(self, tmp_path: Path) -> None:
        """Graph JSON is UTF-8 even when the locale encoding is not.

        Runs in a child interpreter with UTF-8 mode off and the C locale, where
        the default text encoding is cp1252 (Windows) or ASCII (POSIX); a
        locale-dependent read fails or returns mojibake there.
        """
        graph = {"name": _NON_ASCII_NAME, "nodes": [{"type": "x"}], "tensors": []}
        path = _write_graph(tmp_path / "utf8.json", graph)
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            "from dnn_benchmarking.graph import GraphLoader\n"
            "name = GraphLoader().load_json(Path(sys.argv[1]))['name']\n"
            "sys.stdout.buffer.write(name.encode('utf-8'))\n"
        )
        env = {
            **os.environ,
            "PYTHONUTF8": "0",
            "PYTHONCOERCECLOCALE": "0",
            "LC_ALL": "C",
            "LANG": "C",
        }

        proc = subprocess.run(
            [sys.executable, "-X", "utf8=0", "-c", code, str(path)],
            env=env,
            capture_output=True,
            timeout=120,
        )

        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert proc.stdout.decode("utf-8") == _NON_ASCII_NAME


class TestExtractTensorInfo:
    """Tests for GraphLoader.extract_tensor_info()."""

    def test_marks_node_outputs_and_skips_virtual(self) -> None:
        graph = {
            "nodes": [
                {"inputs": {"x_tensor_uid": 1}, "outputs": {"y_tensor_uid": 2}},
                {"inputs": {"x_tensor_uid": 2}, "outputs": {"y_tensor_uid": 3}},
            ],
            "tensors": [
                {"uid": 1, "dims": [2, 3]},
                {"uid": 2, "dims": [2, 3], "virtual": True},
                {"uid": 3, "dims": [2, 3]},
            ],
        }

        infos = GraphLoader().extract_tensor_info(graph)

        assert [(t.uid, t.is_output) for t in infos] == [(1, False), (3, True)]

    def test_null_output_map_is_treated_as_empty(self) -> None:
        """A node with ``"outputs": null`` used to raise AttributeError."""
        graph = {
            "nodes": [{"outputs": None}, {"outputs": {"y_tensor_uid": 1}}],
            "tensors": [{"uid": 1, "dims": [4]}],
        }

        infos = GraphLoader().extract_tensor_info(graph)

        assert [(t.uid, t.is_output) for t in infos] == [(1, True)]

    def test_null_output_uid_is_not_an_output(self) -> None:
        """Optional outputs serialize as null and must not match any tensor."""
        graph = {
            "nodes": [{"outputs": {"y_tensor_uid": 1, "mean_tensor_uid": None}}],
            "tensors": [{"uid": 0, "dims": [4]}, {"uid": 1, "dims": [4]}],
        }

        infos = GraphLoader().extract_tensor_info(graph)

        assert [(t.uid, t.is_output) for t in infos] == [(0, False), (1, True)]
