# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Graph validation for supported operations."""

from typing import Any, Dict

from ..common.exceptions import GraphLoadError


def _is_int(value: Any) -> bool:
    """True for a JSON integer; bool is an int subclass but is not one."""
    return isinstance(value, int) and not isinstance(value, bool)


def _type_name(value: Any) -> str:
    return type(value).__name__


class GraphValidator:
    """Validates graph structure before passing to hipDNN.

    Only checks the structure this tool itself reads (non-empty nodes, tensor
    uid/dims/strides), so a malformed file is reported as a graph load error
    instead of crashing the run. Operation-level validation is deferred to
    hipDNN at build time.
    """

    def validate(self, graph_json: Dict[str, Any]) -> None:
        """Validate basic graph structure.

        Args:
            graph_json: The parsed graph JSON dictionary.

        Raises:
            GraphLoadError: If graph contains no operation nodes, or its nodes
                or tensors are structurally malformed.
        """
        nodes = graph_json.get("nodes", [])

        if not nodes:
            raise GraphLoadError("Graph contains no operation nodes")
        if not isinstance(nodes, list):
            raise GraphLoadError(
                f"Graph 'nodes' must be an array, got {_type_name(nodes)}"
            )
        for index, node in enumerate(nodes):
            self._validate_node(index, node)

        tensors = graph_json.get("tensors", [])
        if not isinstance(tensors, list):
            raise GraphLoadError(
                f"Graph 'tensors' must be an array, got {_type_name(tensors)}"
            )
        for index, tensor in enumerate(tensors):
            self._validate_tensor(index, tensor)

    @staticmethod
    def _validate_node(index: int, node: Any) -> None:
        if not isinstance(node, dict):
            raise GraphLoadError(
                f"Graph node {index} must be an object, got {_type_name(node)}"
            )
        for key in ("inputs", "outputs"):
            value = node.get(key)
            if value is not None and not isinstance(value, dict):
                raise GraphLoadError(
                    f"Graph node {index} '{key}' must be an object, "
                    f"got {_type_name(value)}"
                )

    @staticmethod
    def _validate_tensor(index: int, tensor: Any) -> None:
        if not isinstance(tensor, dict):
            raise GraphLoadError(
                f"Graph tensor {index} must be an object, got {_type_name(tensor)}"
            )
        uid = tensor.get("uid")
        if not _is_int(uid):
            raise GraphLoadError(
                f"Graph tensor {index} needs an integer 'uid', got {uid!r}"
            )
        dims = tensor.get("dims")
        if not isinstance(dims, list) or not all(_is_int(dim) for dim in dims):
            raise GraphLoadError(
                f"Graph tensor {uid} needs 'dims' as an array of integers, "
                f"got {dims!r}"
            )
        # Absent, null and empty strides all mean a packed layout.
        strides = tensor.get("strides")
        if strides is None:
            strides = []
        if not isinstance(strides, list) or not all(_is_int(s) for s in strides):
            raise GraphLoadError(
                f"Graph tensor {uid} needs 'strides' as an array of integers, "
                f"got {strides!r}"
            )
        if strides and len(strides) != len(dims):
            raise GraphLoadError(
                f"Graph tensor {uid} has {len(dims)} dims but {len(strides)} strides"
            )
        # An absent data_type defaults to float; anything else is used as a
        # dtype name, so null or a number would fail deep in buffer setup.
        data_type = tensor.get("data_type", "float")
        if not isinstance(data_type, str):
            raise GraphLoadError(
                f"Graph tensor {uid} needs 'data_type' as a string, "
                f"got {data_type!r}"
            )
