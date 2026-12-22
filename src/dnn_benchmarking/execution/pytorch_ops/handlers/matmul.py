# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Matmul reference handler."""

from typing import Any, Dict

import torch

from .._common import *  # noqa: F401,F403
from .._registry import CompiledOp, register_handler


@register_handler("MatmulAttributes")
def compile_matmul(
    node: Dict[str, Any],
    graph_json: Dict[str, Any],
) -> CompiledOp:
    """Plan MatmulAttributes (matrix multiplication)."""
    a_uid = _required_input_uid(node, "a_tensor_uid")
    b_uid = _required_input_uid(node, "b_tensor_uid")
    c_uid = _required_output_uid(node, "c_tensor_uid")
    c_shape = _tensor_shape(graph_json, c_uid)
    c_dtype = _declared_dtype(graph_json, c_uid)

    def run(tensors: Dict[int, torch.Tensor]) -> None:
        a = _tensor(tensors, a_uid, node)
        b = _tensor(tensors, b_uid, node)
        # torch.matmul needs equal operand dtypes and returns that dtype, so a
        # half product overflows before it could reach a wider declared output.
        # Compute in the widest dtype involved; no-op when they all match.
        dtype = torch.promote_types(a.dtype, b.dtype)
        if c_dtype is not None:
            dtype = torch.promote_types(dtype, c_dtype)
        c = torch.matmul(a.to(dtype=dtype), b.to(dtype=dtype))
        if c_dtype is not None:
            c = c.to(dtype=c_dtype)
        _store_planned(tensors, c_uid, c, c_shape)

    return run
