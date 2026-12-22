# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for GraphValidator."""

from typing import Any, Dict

import pytest

from dnn_benchmarking.common.exceptions import GraphLoadError
from dnn_benchmarking.graph import GraphValidator


class TestGraphValidator:
    """Tests for GraphValidator."""

    def test_validates_conv_fwd(self, sample_conv_fwd_json: Dict[str, Any]) -> None:
        """Test that Conv Fwd graph validates successfully."""
        validator = GraphValidator()

        # Should not raise
        validator.validate(sample_conv_fwd_json)

    def test_accepts_matmul(self, sample_matmul_json: Dict[str, Any]) -> None:
        """Test that Matmul graph is accepted."""
        validator = GraphValidator()

        # Should not raise - validation is deferred to hipDNN
        validator.validate(sample_matmul_json)

    def test_rejects_empty_nodes(self) -> None:
        """Test that graph with no nodes is rejected."""
        validator = GraphValidator()
        graph_json = {"nodes": []}

        with pytest.raises(GraphLoadError, match="no operation nodes"):
            validator.validate(graph_json)

    def test_rejects_missing_nodes(self) -> None:
        """Test that graph with missing nodes key is rejected."""
        validator = GraphValidator()
        graph_json = {}

        with pytest.raises(GraphLoadError, match="no operation nodes"):
            validator.validate(graph_json)

    def test_accepts_mixed_operations(self) -> None:
        """Test that graph with mixed operations is accepted."""
        validator = GraphValidator()
        graph_json = {
            "nodes": [
                {"type": "ConvolutionFwdAttributes", "name": "conv"},
                {"type": "PointwiseAttributes", "name": "relu"},
            ]
        }

        # Should not raise - validation is deferred to hipDNN
        validator.validate(graph_json)

    def test_accepts_null_node_maps_and_null_strides(self) -> None:
        """hipDNN serializes absent maps and packed strides as null."""
        graph_json = {
            "nodes": [{"type": "x", "inputs": None, "outputs": None}],
            "tensors": [
                {"uid": 0, "dims": [2, 3], "strides": None},
                {"uid": 1, "dims": [], "strides": []},
                {"uid": 2, "dims": [2, 3], "strides": [3, 1]},
            ],
        }

        GraphValidator().validate(graph_json)

    @pytest.mark.parametrize(
        ("graph_json", "message"),
        [
            ({"nodes": {"a": 1}}, "'nodes' must be an array"),
            ({"nodes": ["conv"]}, "node 0 must be an object"),
            ({"nodes": [{}, {"outputs": [1]}]}, "node 1 'outputs' must be an object"),
            ({"nodes": [{"inputs": 3}]}, "node 0 'inputs' must be an object"),
            ({"nodes": [{}], "tensors": None}, "'tensors' must be an array"),
            ({"nodes": [{}], "tensors": {"0": {}}}, "'tensors' must be an array"),
            ({"nodes": [{}], "tensors": [7]}, "tensor 0 must be an object"),
            ({"nodes": [{}], "tensors": [{"dims": [1]}]}, "integer 'uid'"),
            ({"nodes": [{}], "tensors": [{"uid": "0", "dims": [1]}]}, "integer 'uid'"),
            ({"nodes": [{}], "tensors": [{"uid": True, "dims": [1]}]}, "integer 'uid'"),
            ({"nodes": [{}], "tensors": [{"uid": 4}]}, "tensor 4 needs 'dims'"),
            (
                {"nodes": [{}], "tensors": [{"uid": 4, "dims": 16}]},
                "tensor 4 needs 'dims'",
            ),
            (
                {"nodes": [{}], "tensors": [{"uid": 4, "dims": [2, "3"]}]},
                "tensor 4 needs 'dims'",
            ),
            (
                {"nodes": [{}], "tensors": [{"uid": 4, "dims": [2], "strides": 1}]},
                "tensor 4 needs 'strides'",
            ),
            (
                {
                    "nodes": [{}],
                    "tensors": [{"uid": 4, "dims": [2, 3], "strides": [1]}],
                },
                "tensor 4 has 2 dims but 1 strides",
            ),
            (
                {
                    "nodes": [{}],
                    "tensors": [{"uid": 4, "dims": [2], "data_type": None}],
                },
                "tensor 4 needs 'data_type' as a string",
            ),
            (
                {"nodes": [{}], "tensors": [{"uid": 4, "dims": [2], "data_type": 0}]},
                "tensor 4 needs 'data_type' as a string",
            ),
        ],
    )
    def test_rejects_malformed_structure(
        self, graph_json: Dict[str, Any], message: str
    ) -> None:
        """Malformed nodes/tensors used to escape as KeyError/AttributeError.

        Those are not GraphLoadError, so one bad file aborted a whole suite run
        with a traceback instead of being recorded as that graph's error.
        """
        with pytest.raises(GraphLoadError, match=message):
            GraphValidator().validate(graph_json)
