# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests that GPU metadata describes the GPU the benchmark runs on."""

import subprocess
import sys
import types
from unittest.mock import patch

import pytest

from dnn_benchmarking.metrics import arch
from dnn_benchmarking.metrics._diagnostic import reset as _reset_warns
from dnn_benchmarking.metrics.gpu_smi import AmdsmiSession

_VISIBILITY_VARS = (
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    for name in _VISIBILITY_VARS:
        monkeypatch.delenv(name, raising=False)
    _reset_warns()
    yield
    _reset_warns()


def _handle(hip_ids=None):
    """Resolve device 0 on a host with four GPUs, listed as gpu0..gpu3."""
    amdsmi = types.ModuleType("amdsmi")
    amdsmi.AmdSmiException = type("AmdSmiException", (Exception,), {})
    amdsmi.amdsmi_init = lambda: None
    amdsmi.amdsmi_get_processor_handles = lambda: ["gpu0", "gpu1", "gpu2", "gpu3"]
    if hip_ids is not None:
        amdsmi.amdsmi_get_gpu_enumeration_info = lambda h: {"hip_id": hip_ids[h]}
    with patch.dict(sys.modules, {"amdsmi": amdsmi}):
        return AmdsmiSession().handle(0)


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, "gpu0"),
        ({"HIP_VISIBLE_DEVICES": ""}, "gpu0"),
        ({"HIP_VISIBLE_DEVICES": "2,1"}, "gpu2"),
        ({"CUDA_VISIBLE_DEVICES": "1"}, "gpu1"),
        ({"ROCR_VISIBLE_DEVICES": "3"}, "gpu3"),
        # HIP ordinals index into the GPUs that ROCR leaves visible.
        ({"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "1"}, "gpu3"),
        # No telemetry is better than another GPU's.
        ({"HIP_VISIBLE_DEVICES": "-1"}, None),
        ({"ROCR_VISIBLE_DEVICES": "GPU-0123456789abcdef"}, None),
        ({"HIP_VISIBLE_DEVICES": "7"}, None),
    ],
)
def test_telemetry_follows_visible_devices(monkeypatch, env, expected):
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert _handle() == expected


def test_telemetry_follows_hip_order_when_amdsmi_order_differs(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")

    assert _handle({"gpu0": 2, "gpu1": 3, "gpu2": 0, "gpu3": 1}) == "gpu3"


def test_rocminfo_with_undecodable_bytes_still_detects_arch():
    script = (
        "import sys; sys.stdout.buffer.write("
        "b'  Marketing Name: \\xff\\n  Name: gfx942\\n')"
    )
    real_run = subprocess.run

    def fake_rocminfo(_argv, **kwargs):
        return real_run([sys.executable, "-c", script], **kwargs)

    with (
        patch.object(arch, "resolve_rocm_tool", return_value="rocminfo"),
        patch.object(arch.subprocess, "run", fake_rocminfo),
    ):
        assert arch._detect_via_rocminfo() == "gfx942"
