# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The pip-ROCm preload contract: every shortname is resolved in the same
order ROCm PyTorch generates them, the second call never re-initializes,
and a failing ``initialize_process`` is reported instead of swallowed."""

import sys

import pytest

from dnn_benchmarking.common import rocm_runtime


class FakeRocmSdk:
    """Records the shortnames find_libraries was asked for, in order."""

    def __init__(self, available: set[str]) -> None:
        self.available = available
        self.initialize_calls: list[dict] = []
        self.initialize_raises: Exception | None = None

    def find_libraries(self, shortname: str) -> list[str]:
        if shortname not in self.available:
            raise FileNotFoundError(shortname)
        return [f"lib{shortname}.so"]

    def initialize_process(self, **kwargs) -> None:
        self.initialize_calls.append(kwargs)
        if self.initialize_raises:
            raise self.initialize_raises


@pytest.fixture(autouse=True)
def _fresh_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    # initialize_pip_rocm_runtime latches a module global; reset it per test
    monkeypatch.setattr(rocm_runtime, "_INITIALIZED_PIP_ROCM", False)


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> FakeRocmSdk:
    sdk = FakeRocmSdk(available=set(rocm_runtime._ROCM_PRELOAD_ORDER))
    monkeypatch.setattr(rocm_runtime, "_import_rocm_sdk", lambda: sdk)
    return sdk


@pytest.fixture
def sdk_with(monkeypatch: pytest.MonkeyPatch):
    def install(available: set[str]) -> FakeRocmSdk:
        sdk = FakeRocmSdk(available=available)
        monkeypatch.setattr(rocm_runtime, "_import_rocm_sdk", lambda: sdk)
        return sdk
    return install


def test_every_name_in_the_generated_preload_order_is_asked_for(
    fake_sdk: FakeRocmSdk,
) -> None:
    """The preload list matches what ROCm PyTorch resolves, in order."""
    assert rocm_runtime.initialize_pip_rocm_runtime() is True
    assert fake_sdk.initialize_calls == [
        {
            "preload_shortnames": list(rocm_runtime._ROCM_PRELOAD_ORDER),
            "env_override": True,
        }
    ]


def test_a_library_the_wheel_does_not_ship_is_skipped(sdk_with) -> None:
    """Smaller wheel selections still initialize with what they have."""
    sdk = sdk_with({"amdhip64", "hipdnn"})

    assert rocm_runtime.initialize_pip_rocm_runtime() is True
    assert sdk.initialize_calls[0]["preload_shortnames"] == ["amdhip64", "hipdnn"]


def test_no_libraries_at_all_means_no_attempt(sdk_with) -> None:
    sdk = sdk_with(set())
    assert rocm_runtime.initialize_pip_rocm_runtime() is False
    assert sdk.initialize_calls == []


def test_a_failed_initialize_process_raises_the_runtime_error(fake_sdk) -> None:
    """The RuntimeError message carries the underlying failure."""
    fake_sdk.initialize_raises = RuntimeError("HIP init failed: out of memory")
    with pytest.raises(RuntimeError, match="Failed to initialize pip-installed ROCm runtime"):
        rocm_runtime.initialize_pip_rocm_runtime()


def test_initialization_latches_across_calls(fake_sdk) -> None:
    assert rocm_runtime.initialize_pip_rocm_runtime() is True
    assert rocm_runtime.initialize_pip_rocm_runtime() is True
    assert len(fake_sdk.initialize_calls) == 1


def test_rocm_path_env_disables_the_pip_runtime(
    monkeypatch: pytest.MonkeyPatch, fake_sdk: FakeRocmSdk
) -> None:
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    assert rocm_runtime.initialize_pip_rocm_runtime() is False
    assert fake_sdk.initialize_calls == []
