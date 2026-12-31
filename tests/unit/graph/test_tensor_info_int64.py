# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""int64 tensors must be sized at 8 bytes per element, as hipDNN sizes them."""

import warnings

import pytest

from dnn_benchmarking.execution.buffer_manager import BufferManager
from dnn_benchmarking.graph.tensor_info import TensorInfo
from dnn_benchmarking.metrics.analytical import compute_io_bytes


def _int64_output(**overrides) -> TensorInfo:
    # hipDNN's JSON writes the type as "int64".
    tensor_json = {"uid": 1, "dims": [2, 3], "data_type": "int64", **overrides}
    return TensorInfo.from_json(tensor_json, is_output=True)


@pytest.mark.parametrize(
    "overrides, expected_bytes",
    [
        ({}, 6 * 8),
        # Padded rows: (2 - 1) * 4 + (3 - 1) * 1 + 1 = 7 storage elements.
        ({"strides": [4, 1]}, 7 * 8),
        ({"dims": [0, 3]}, 0),
    ],
)
def test_int64_footprint_is_eight_bytes_per_element(overrides, expected_bytes) -> None:
    tensor = _int64_output(**overrides)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert tensor.size_bytes == expected_bytes
        assert compute_io_bytes([tensor]) == expected_bytes


def test_int64_device_buffer_holds_every_element() -> None:
    """A half-size buffer would let the kernel write past the allocation."""
    torch = pytest.importorskip("torch")
    manager = BufferManager([_int64_output()], device="cpu")
    manager.allocate_all()

    buffer = manager._buffers[1]

    assert buffer.view(torch.int64).numel() == 6
