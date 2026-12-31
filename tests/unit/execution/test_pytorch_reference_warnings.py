# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Reference warnings must cover every handler that does manual work."""

import pytest

pytest.importorskip("torch")

from dnn_benchmarking.execution import pytorch_ops

_NOT_BUILTIN = "not solely built-in PyTorch operator time"

_SDPA_INPUTS = {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3}


def _warnings_for(op_type, inputs, outputs):
    node = {"name": "op", "type": op_type, "inputs": inputs, "outputs": outputs}
    return pytorch_ops.get_reference_warnings({"tensors": [], "nodes": [node]})


@pytest.mark.parametrize(
    "op_type, inputs, outputs, reason",
    [
        pytest.param(
            "SdpaAttributes",
            _SDPA_INPUTS,
            {"o_tensor_uid": 4, "stats_tensor_uid": 5},
            "log-sum-exp",
            id="sdpa-stats",
        ),
        pytest.param(
            "SdpaAttributes",
            {
                **_SDPA_INPUTS,
                "page_table_k_tensor_uid": 5,
                "page_table_v_tensor_uid": 6,
                "seq_len_kv_tensor_uid": 7,
            },
            {"o_tensor_uid": 4},
            "paged KV cache",
            id="sdpa-paged",
        ),
        pytest.param(
            "BatchnormInferenceAttributes",
            {"x_tensor_uid": 1, "mean_tensor_uid": 2, "inv_variance_tensor_uid": 3},
            {"y_tensor_uid": 4},
            "inverse variance",
            id="batchnorm-inference",
        ),
        pytest.param(
            "BatchnormAttributes",
            {
                "x_tensor_uid": 1,
                "prev_running_mean_tensor_uid": 2,
                "prev_running_variance_tensor_uid": 3,
                "momentum_tensor_uid": 4,
            },
            {
                "y_tensor_uid": 5,
                "next_running_mean_tensor_uid": 6,
                "next_running_variance_tensor_uid": 7,
            },
            "running statistics",
            id="batchnorm-running-stats",
        ),
        pytest.param(
            "BatchnormBackwardAttributes",
            {"dy_tensor_uid": 1, "x_tensor_uid": 2, "scale_tensor_uid": 3},
            {"dx_tensor_uid": 4},
            "recomputes mean and variance",
            id="batchnorm-backward-no-stats",
        ),
    ],
)
def test_manual_reference_work_is_reported(op_type, inputs, outputs, reason) -> None:
    warnings = _warnings_for(op_type, inputs, outputs)

    assert len(warnings) == 1
    assert warnings[0].startswith(f"op: {op_type} ")
    assert reason in warnings[0]
    assert _NOT_BUILTIN in warnings[0]


@pytest.mark.parametrize(
    "op_type, inputs, outputs",
    [
        ("SdpaAttributes", _SDPA_INPUTS, {"o_tensor_uid": 4}),
        (
            "BatchnormAttributes",
            {"x_tensor_uid": 1},
            {"y_tensor_uid": 2, "mean_tensor_uid": 3},
        ),
        (
            "BatchnormBackwardAttributes",
            {"x_tensor_uid": 1, "mean_tensor_uid": 2, "inv_variance_tensor_uid": 3},
            {"dx_tensor_uid": 4},
        ),
    ],
)
def test_builtin_paths_are_not_reported(op_type, inputs, outputs) -> None:
    assert _warnings_for(op_type, inputs, outputs) == []
