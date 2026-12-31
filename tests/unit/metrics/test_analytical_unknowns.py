# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Analytical FLOPs: mask bounds, paged K/V, and tensors without a shape."""

import pytest

from dnn_benchmarking.metrics.analytical import compute_flops

SQ = SKV = 16
HEADS = 2
DIM = 8
PER_SCORE = 2 * HEADS * (DIM + DIM)
DENSE = PER_SCORE * SQ * SKV
CAUSAL = PER_SCORE * SQ * (SQ + 1) // 2


def _sdpa(attributes, k_dims=(1, HEADS, SKV, DIM), paged=False):
    inputs = {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3}
    if paged:
        inputs["page_table_k_tensor_uid"] = 5
        inputs["page_table_v_tensor_uid"] = 5
    return {
        "nodes": [
            {
                "type": "SdpaAttributes",
                "inputs": inputs,
                "outputs": {"o_tensor_uid": 4},
                "attributes": attributes,
            }
        ],
        "tensors": [
            {"uid": 1, "dims": [1, HEADS, SQ, DIM]},
            {"uid": 2, "dims": list(k_dims)},
            {"uid": 3, "dims": list(k_dims)},
            {"uid": 4, "dims": [1, HEADS, SQ, DIM]},
        ],
    }


@pytest.mark.parametrize(
    "attributes, expected",
    [
        ({"left_bound": -1, "right_bound": -1}, (DENSE, False)),
        ({"left_bound": -1, "right_bound": 0}, (CAUSAL, False)),
        ({"left_bound": None, "right_bound": 0}, (CAUSAL, False)),
        ({"causal_mask": True, "left_bound": -1, "right_bound": -1}, (CAUSAL, False)),
        # Finite windows are not modelled, even next to the causal boolean.
        ({"causal_mask": True, "left_bound": 0}, (None, True)),
        ({"left_bound": -1, "right_bound": 4}, (None, True)),
    ],
)
def test_sdpa_bounds(attributes, expected):
    assert compute_flops(_sdpa(attributes)) == expected


def test_paged_sdpa_counts_logical_kv_length():
    graph = _sdpa({"max_seq_len_kv": SKV}, paged=True)
    assert compute_flops(graph) == (DENSE, False)


def test_paged_sdpa_page_pool_is_unknown():
    """K laid out as [pages, heads, page_size, dim] must not count page_size."""
    graph = _sdpa(
        {"max_seq_len_kv": SKV, "left_bound": -1, "right_bound": 0},
        k_dims=(4, HEADS, 4, DIM),
        paged=True,
    )
    assert compute_flops(graph) == (None, True)


def _node(node_type, output_key):
    return {"type": node_type, "inputs": {}, "outputs": {output_key: 1}}


@pytest.mark.parametrize(
    "node",
    [
        _node("PointwiseAttributes", "out_0_tensor_uid"),
        _node("RngAttributes", "out_0_tensor_uid"),
        _node("BatchnormAttributes", "y_tensor_uid"),
        _node("SoftmaxAttributes", "y_tensor_uid"),
    ],
    ids=lambda node: node["type"],
)
def test_output_without_dims_is_partial_not_zero(node):
    assert compute_flops({"nodes": [node], "tensors": [{"uid": 1}]}) == (None, True)


def test_batchnorm_inference_variance_ext_matches_inference():
    tensors = [{"uid": 1, "dims": [2, 3, 4, 4]}]
    ext = _node("BatchnormInferenceAttributesVarianceExt", "y_tensor_uid")
    assert compute_flops({"nodes": [ext], "tensors": tensors}) == (4 * 96, False)
