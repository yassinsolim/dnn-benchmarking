# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Reference-op dtype and device-dispatch behaviour, runnable without a GPU."""

import numpy as np
import pytest

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.validation import ReferenceProviderRegistry

torch = pytest.importorskip("torch")

from dnn_benchmarking.execution.pytorch_ops import execute_graph  # noqa: E402
from dnn_benchmarking.execution.pytorch_ops.handlers import batchnorm  # noqa: E402


def _reduction(mode, in_type, out_type):
    return {
        "nodes": [
            {
                "type": "ReductionAttributes",
                "mode": mode,
                "inputs": {"in_tensor_uid": 1},
                "outputs": {"out_tensor_uid": 2},
            }
        ],
        "tensors": [
            {"uid": 1, "dims": [1, 2], "data_type": in_type},
            {"uid": 2, "dims": [1, 1], "data_type": out_type},
        ],
    }


@pytest.mark.parametrize("preallocated", [False, True])
def test_half_to_float_sum_does_not_overflow(preallocated):
    tensors = {1: torch.tensor([[60000.0, 60000.0]], dtype=torch.float16)}
    if preallocated:
        tensors[2] = torch.empty(1, 1, dtype=torch.float32)
    execute_graph(_reduction("ADD", "half", "float"), tensors)
    assert tensors[2].dtype == torch.float32
    assert tensors[2].item() == 120000.0


def test_reduction_keeps_declared_low_precision_output():
    tensors = {1: torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)}
    execute_graph(_reduction("ADD", "bfloat16", "bfloat16"), tensors)
    assert tensors[2].dtype == torch.bfloat16
    assert tensors[2].item() == 3.0


def test_int32_sum_keeps_declared_dtype():
    """torch widens integer sums to int64; the graph declares int32."""
    tensors = {1: torch.tensor([[1, 2]], dtype=torch.int32)}
    execute_graph(_reduction("ADD", "int32", "int32"), tensors)
    assert tensors[2].dtype == torch.int32
    assert tensors[2].item() == 3


@pytest.mark.parametrize("mode", ["AVG", "NORM2"])
def test_integer_mean_and_norm_are_unsupported(mode):
    tensors = {1: torch.tensor([[1, 2]], dtype=torch.int32)}
    with pytest.raises(UnsupportedGraphError, match=mode):
        execute_graph(_reduction(mode, "int32", "int32"), tensors)


@pytest.mark.parametrize("dtype", ["half", "bfloat16"])
def test_provider_rounds_rmsnorm_stat_to_declared_dtype(dtype):
    graph = {
        "nodes": [
            {
                "type": "RMSNormAttributes",
                "inputs": {
                    "x_tensor_uid": 1,
                    "scale_tensor_uid": 2,
                    "epsilon_tensor_uid": 3,
                },
                "outputs": {"y_tensor_uid": 4, "inv_rms_tensor_uid": 5},
            }
        ],
        "tensors": [
            {"uid": 1, "dims": [1, 2], "data_type": dtype},
            {"uid": 2, "dims": [1, 2], "data_type": dtype},
            {"uid": 3, "dims": [1], "data_type": "float"},
            {"uid": 4, "dims": [1, 2], "data_type": dtype},
            {"uid": 5, "dims": [1, 1], "data_type": dtype},
        ],
    }
    inputs = {
        1: np.array([[1.0, 2.0]], dtype=np.float32),
        2: np.ones((1, 2), dtype=np.float32),
        3: np.array([0.0], dtype=np.float32),
    }
    provider = ReferenceProviderRegistry.get_provider("pytorch")
    actual = provider.compute_reference(graph, inputs)[5].data

    torch_dtype = {"half": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    expected = torch.tensor(2.5).rsqrt().to(torch_dtype).item()
    assert actual.dtype == (np.float16 if dtype == "half" else np.float32)
    assert actual.item() == expected


class _ReportsCuda(torch.Tensor):
    """CPU tensor that claims to be on CUDA, to exercise device dispatch."""

    is_cuda = property(lambda self: True)


_BN_FORWARD = {
    "nodes": [
        {
            "type": "BatchnormAttributes",
            "inputs": {
                "x_tensor_uid": 1,
                "scale_tensor_uid": 2,
                "bias_tensor_uid": 3,
                "epsilon_tensor_uid": 4,
            },
            "outputs": {
                "y_tensor_uid": 5,
                "mean_tensor_uid": 6,
                "inv_variance_tensor_uid": 7,
            },
        }
    ]
}
_BN_BACKWARD = {
    "nodes": [
        {
            "type": "BatchnormBackwardAttributes",
            "inputs": {"dy_tensor_uid": 1, "x_tensor_uid": 2, "scale_tensor_uid": 3},
            "outputs": {
                "dx_tensor_uid": 5,
                "dscale_tensor_uid": 6,
                "dbias_tensor_uid": 7,
            },
        }
    ]
}


def _bn_inputs(graph, dtype=torch.float32):
    gen = torch.Generator().manual_seed(0)
    image = lambda: torch.randn(4, 3, 2, 2, generator=gen).to(dtype)  # noqa: E731
    channel = lambda: torch.randn(3, generator=gen).to(dtype)  # noqa: E731
    if graph is _BN_FORWARD:
        return {1: image(), 2: channel(), 3: channel(), 4: torch.tensor([1e-5])}
    return {1: image(), 2: image(), 3: channel()}


@pytest.mark.parametrize("graph", [_BN_FORWARD, _BN_BACKWARD], ids=["fwd", "bwd"])
def test_batchnorm_on_cuda_build_does_not_call_miopen(graph, monkeypatch):
    """NVIDIA tensors also report is_cuda, but only ROCm torch has MIOpen."""
    monkeypatch.setattr(batchnorm, "is_rocm_build", lambda: False, raising=False)
    expected = _bn_inputs(graph)
    execute_graph(graph, expected)

    actual = _bn_inputs(graph)
    x_uid = 1 if graph is _BN_FORWARD else 2
    actual[x_uid] = actual[x_uid].as_subclass(_ReportsCuda)
    execute_graph(graph, actual)

    for uid in (5, 6, 7):
        torch.testing.assert_close(actual[uid].as_subclass(torch.Tensor), expected[uid])


def test_batchnorm_on_rocm_build_still_uses_miopen(monkeypatch):
    calls = []

    def fake_miopen(x, scale, bias, *_args):
        calls.append((scale.dtype, bias.dtype))
        return x, torch.zeros(3), torch.ones(3)

    monkeypatch.setattr(batchnorm, "is_rocm_build", lambda: True, raising=False)
    monkeypatch.setattr(torch.ops.aten, "miopen_batch_norm", fake_miopen)
    tensors = _bn_inputs(_BN_FORWARD, torch.bfloat16)
    tensors[1] = tensors[1].as_subclass(_ReportsCuda)
    execute_graph(_BN_FORWARD, tensors)
    assert calls == [(torch.float32, torch.float32)]
