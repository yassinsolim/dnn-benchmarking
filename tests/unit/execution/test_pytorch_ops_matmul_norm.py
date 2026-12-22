# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Matmul, LayerNorm and RMSNorm reference semantics, runnable without a GPU."""

import pytest

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.graph.tensor_info import TensorInfo

torch = pytest.importorskip("torch")

from dnn_benchmarking.execution.pytorch_buffer_manager import (  # noqa: E402
    PyTorchCudaBufferManager,
)
from dnn_benchmarking.execution.pytorch_ops import (  # noqa: E402
    execute_graph,
    get_reference_warnings,
)

EPS = 1e-5


def _tensor_json(uid, dims, data_type):
    return {"uid": uid, "dims": list(dims), "data_type": data_type}


def _matmul_graph(out_type, out_dims=(2, 2)):
    return {
        "tensors": [_tensor_json(3, out_dims, out_type)],
        "nodes": [
            {
                "type": "MatmulAttributes",
                "inputs": {"a_tensor_uid": 1, "b_tensor_uid": 2},
                "outputs": {"c_tensor_uid": 3},
            }
        ],
    }


def _norm_graph(node_type, outputs, bias=True):
    """``outputs`` maps an output key to its (uid, dims, data_type)."""
    inputs = {"x_tensor_uid": 1, "scale_tensor_uid": 2, "epsilon_tensor_uid": 3}
    if bias:
        inputs["bias_tensor_uid"] = 4
    return {
        "tensors": [_tensor_json(*spec) for spec in outputs.values()],
        "nodes": [
            {
                "type": node_type,
                "inputs": inputs,
                "outputs": {key: spec[0] for key, spec in outputs.items()},
            }
        ],
    }


class TestMatmul:
    def test_half_operands_do_not_overflow_a_float_output(self):
        tensors = {uid: torch.full((2, 2), 300.0).half() for uid in (1, 2)}
        execute_graph(_matmul_graph("float"), tensors)
        assert tensors[3].dtype == torch.float32
        assert torch.equal(tensors[3], torch.full((2, 2), 180000.0))

    @pytest.mark.parametrize("other", [torch.bfloat16, torch.float32])
    def test_mixed_operand_dtypes(self, other):
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        tensors = {1: a.half(), 2: a.to(other)}
        execute_graph(_matmul_graph("half"), tensors)
        assert tensors[3].dtype == torch.float16
        assert torch.equal(tensors[3].float(), a @ a)

    def test_result_that_does_not_fit_the_declared_shape_is_rejected(self):
        tensors = {1: torch.ones(2, 2), 2: torch.ones(2, 2)}
        with pytest.raises(UnsupportedGraphError, match="UID 3"):
            execute_graph(_matmul_graph("float", (3, 3)), tensors)


class TestLayernorm:
    @pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize(
        "param_dtype", [torch.float16, torch.bfloat16, torch.float32]
    )
    def test_low_precision_matches_fp32_rounded_once(self, x_dtype, param_dtype):
        torch.manual_seed(0)
        x = (torch.randn(8, 64) * 3 + 1).to(x_dtype)
        scale = torch.randn(64).to(param_dtype)
        bias = torch.randn(64).to(param_dtype)
        type_name = {torch.float16: "half", torch.bfloat16: "bfloat16"}
        graph = _norm_graph(
            "LayernormAttributes",
            {
                "y_tensor_uid": (5, (8, 64), type_name.get(x_dtype, "float")),
                "mean_tensor_uid": (6, (8, 1), "float"),
                "inv_variance_tensor_uid": (7, (8, 1), "float"),
            },
        )
        tensors = {1: x, 2: scale, 3: torch.tensor([EPS]), 4: bias}
        execute_graph(graph, tensors)

        xd = x.double()
        mean = xd.mean(dim=1, keepdim=True)
        inv = torch.rsqrt(xd.var(dim=1, keepdim=True, unbiased=False) + EPS)
        y = (xd - mean) * inv * scale.double() + bias.double()
        torch.testing.assert_close(tensors[6], mean.float(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(tensors[7], inv.float(), rtol=1e-5, atol=1e-6)
        assert tensors[5].dtype == x_dtype
        # Half an ulp of the output dtype, plus fp32 arithmetic noise.
        bound = torch.finfo(x_dtype).eps / 2 * y.abs() + 2e-6
        assert ((tensors[5].double() - y).abs() <= bound).all()


class TestRmsnorm:
    def test_channel_shaped_scale_normalizes_over_channels_without_spatial_dims(self):
        """hipDNN normalizes the trailing dims where scale matches x: C here."""
        torch.manual_seed(0)
        x = torch.randn(4, 8, 1, 1)
        graph = _norm_graph(
            "RMSNormAttributes",
            {
                "y_tensor_uid": (5, (4, 8, 1, 1), "float"),
                "inv_rms_tensor_uid": (6, (4, 1, 1, 1), "float"),
            },
            bias=False,
        )
        tensors = {1: x, 2: torch.full((1, 8, 1, 1), 2.0), 3: torch.tensor([EPS])}
        execute_graph(graph, tensors)

        inv = torch.rsqrt(x.square().mean(dim=1, keepdim=True) + EPS)
        torch.testing.assert_close(tensors[6], inv)
        torch.testing.assert_close(tensors[5], x * inv * 2.0)

    def test_half_output_with_bias_is_rounded_once(self):
        torch.manual_seed(0)
        x, scale, bias = (
            t.half() for t in (torch.randn(16, 64), torch.randn(64), torch.randn(64))
        )
        graph = _norm_graph(
            "RMSNormAttributes", {"y_tensor_uid": (5, (16, 64), "half")}
        )
        tensors = {1: x, 2: scale, 3: torch.tensor([EPS]), 4: bias}
        execute_graph(graph, tensors)

        xd = x.double()
        inv = torch.rsqrt(xd.square().mean(dim=1, keepdim=True) + EPS)
        y = xd * inv * scale.double() + bias.double()
        assert tensors[5].dtype == torch.float16
        bound = torch.finfo(torch.float16).eps / 2 * y.abs() + 2e-6
        assert ((tensors[5].double() - y).abs() <= bound).all()

    def test_backward_keeps_a_wider_declared_gradient(self):
        """1 + 2**-12 is representable in float but rounds to 1 in half."""
        x = torch.ones(2, 2).half()
        dy = torch.tensor([[1.0, 0.0], [2.0**-12, 0.0]])
        graph = {
            "tensors": [
                _tensor_json(5, (2, 2), "float"),
                _tensor_json(6, (1, 2), "float"),
                _tensor_json(7, (1, 2), "float"),
            ],
            "nodes": [
                {
                    "type": "RMSNormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "scale_tensor_uid": 3,
                        "inv_rms_tensor_uid": 4,
                    },
                    "outputs": {
                        "dx_tensor_uid": 5,
                        "dscale_tensor_uid": 6,
                        "dbias_tensor_uid": 7,
                    },
                }
            ],
        }
        tensors = {1: dy, 2: x, 3: torch.ones(1, 2).half(), 4: torch.ones(2, 1)}
        execute_graph(graph, tensors)
        expected = torch.tensor([[1.0 + 2.0**-12, 0.0]])
        assert torch.equal(tensors[6], expected)
        assert torch.equal(tensors[7], expected)


def test_zero_outputs_leaves_an_aliased_input_intact():
    """At batch 1 RMSNorm's dbias is a view of dy; reruns must still see dy."""
    dims = {1: [1, 4], 2: [1, 4], 3: [1, 4], 4: [1, 1], 5: [1, 4], 6: [1, 4], 7: [1, 4]}
    infos = [
        TensorInfo(
            uid=uid,
            name=f"t{uid}",
            dims=shape,
            strides=[],
            data_type="float",
            is_virtual=False,
            is_output=uid >= 5,
        )
        for uid, shape in dims.items()
    ]
    graph = {
        "tensors": [_tensor_json(uid, shape, "float") for uid, shape in dims.items()],
        "nodes": [
            {
                "type": "RMSNormBackwardAttributes",
                "inputs": {
                    "dy_tensor_uid": 1,
                    "x_tensor_uid": 2,
                    "scale_tensor_uid": 3,
                    "inv_rms_tensor_uid": 4,
                },
                "outputs": {
                    "dx_tensor_uid": 5,
                    "dscale_tensor_uid": 6,
                    "dbias_tensor_uid": 7,
                },
            }
        ],
    }
    buffers = PyTorchCudaBufferManager(infos, device="cpu")
    buffers.allocate_all()
    buffers.fill_inputs_random(seed=0)
    dy = buffers.get_input_data(1).copy()

    execute_graph(graph, buffers.get_tensors())
    first = buffers.get_output_data(5).copy()
    buffers.zero_outputs()
    assert not buffers.get_output_data(7).any()
    assert (buffers.get_output_data(1) == dy).all()
    execute_graph(graph, buffers.get_tensors())
    assert (buffers.get_output_data(5) == first).all()


@pytest.mark.parametrize("graph_type", [None, "unset"])
def test_unspecified_compute_type_is_not_reported_as_non_float32(graph_type):
    graph = {
        "compute_data_type": graph_type,
        "nodes": [{"type": "MatmulAttributes", "compute_data_type": None}],
    }
    assert get_reference_warnings(graph) == []
