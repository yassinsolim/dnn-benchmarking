# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for how the hipDNN Executor handles unset data types in graph JSON.

hipDNN writes an unset type as "unset" and reads null as the same thing. It
allows that on the graph but rejects it on a node.
"""

import json
import sys
import types
from unittest.mock import patch

import pytest

from dnn_benchmarking.config.benchmark_config import BenchmarkConfig
from dnn_benchmarking.execution.executor import Executor


class _Ok:
    def is_bad(self):
        return False


class _RecordingGraph:
    """hipDNN Graph stub that records the JSON and data types it is given."""

    def __init__(self):
        self.loaded = None
        self.types = {}

    def set_io_data_type(self, value):
        self.types["io"] = value

    def set_intermediate_data_type(self, value):
        self.types["intermediate"] = value

    def set_compute_data_type(self, value):
        self.types["compute"] = value

    def from_json(self, graph_json):
        self.loaded = json.loads(graph_json)
        return _Ok()

    def validate(self):
        return _Ok()

    def build_operation_graph(self, _handle):
        return _Ok()


def _build(graph_json):
    graph = _RecordingGraph()
    hipdnn = types.SimpleNamespace(
        Graph=lambda: graph,
        DataType=types.SimpleNamespace(FLOAT="FLOAT", HALF="HALF"),
    )
    executor = Executor(json.dumps(graph_json), BenchmarkConfig(graph_path="g.json"))
    with patch.dict(sys.modules, {"hipdnn_frontend": hipdnn}):
        executor._build_through_operation_graph(handle=None)
    return graph


@pytest.mark.parametrize("node_type", ["unset", None])
@pytest.mark.parametrize(
    "graph_type, expected", [("half", "half"), ("unset", "float"), (None, "float")]
)
def test_unset_node_compute_type_is_resolved(node_type, graph_type, expected):
    graph = _build(
        {"compute_data_type": graph_type, "nodes": [{"compute_data_type": node_type}]}
    )

    assert graph.loaded["nodes"][0]["compute_data_type"] == expected


@pytest.mark.parametrize("unset", ["unset", None])
def test_unset_graph_types_are_left_to_hipdnn(unset):
    graph = _build(
        {
            "io_data_type": unset,
            "intermediate_data_type": unset,
            "compute_data_type": "half",
            "nodes": [{"compute_data_type": "float"}],
        }
    )

    assert graph.types == {"compute": "HALF"}
    assert graph.loaded["nodes"][0]["compute_data_type"] == "float"
