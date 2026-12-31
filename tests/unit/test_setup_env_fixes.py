# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Regression tests for setup_env.py's platform handling and user input.

Nothing here builds, installs or touches a GPU.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_setup_env_cmake_args import _load_setup_env


@pytest.fixture(scope="module")
def setup_env():
    return _load_setup_env()


def _setup(setup_env, workspace: Path, *argv: str):
    args = setup_env.build_parser().parse_args([*argv, "--workspace", str(workspace)])
    return setup_env.Setup(args)


@pytest.mark.parametrize(
    ("platform", "library", "found"),
    [
        ("win32", "bin/MIOpen.dll", True),
        ("win32", "lib/libMIOpen.so.1", True),
        ("linux", "lib/libMIOpen.so.1", True),
        ("linux", "bin/MIOpen.dll", False),
    ],
)
def test_libraries_wheel_probe_knows_each_platform_layout(
    setup_env, tmp_path: Path, platform: str, library: str, found: bool
) -> None:
    site_dir = tmp_path / "site-packages"
    wheel = site_dir / "_rocm_sdk_libraries"
    (wheel / library).parent.mkdir(parents=True)
    (wheel / library).touch()
    fake_venv = (
        "import sys, sysconfig\n"
        f"sys.prefix = {str(tmp_path)!r}\n"
        f"sysconfig.get_path = lambda key: {str(site_dir)!r}\n"
        f"sys.platform = {platform!r}\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", fake_venv + setup_env._FIND_ROCM_WHEEL_PREFIX]
        + ["libraries"],
        capture_output=True,
        text=True,
    )

    if found:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == str(wheel.resolve())
    else:
        assert result.returncode == 1, result.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="runs cmd.exe")
def test_windows_host_env_keeps_non_ascii_values(
    setup_env, tmp_path: Path, monkeypatch
) -> None:
    """A user name outside the console code page must survive vcvars."""
    vswhere = tmp_path / "vswhere.exe"
    vswhere.touch()
    vcvars = tmp_path / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    vcvars.parent.mkdir(parents=True)
    vcvars.write_text("@echo off\nset VCVARS_RAN=1\n")
    real_run = subprocess.run

    def run(cmd, **kwargs):
        # Point vswhere at the fake install; let cmd.exe really run.
        if isinstance(cmd, list) and cmd[0] == str(vswhere):
            return subprocess.CompletedProcess(cmd, 0, stdout=str(tmp_path))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(
        setup_env,
        "Path",
        lambda path: (
            vswhere if str(path).endswith("vswhere.exe") else Path(str(path))
        ),
    )
    monkeypatch.setattr(setup_env.subprocess, "run", run)
    home = "C:\\Users\\M\u00fcller \u03a9 \u65e5"
    monkeypatch.setenv("SETUP_ENV_TEST_HOME", home)

    env = _setup(setup_env, tmp_path)._windows_host_env()

    assert env["SETUP_ENV_TEST_HOME"] == home
    assert env["VCVARS_RAN"] == "1"


def _working_bash():
    """A bash that runs: on Windows, PATH may offer only a distro-less WSL stub."""
    candidates = [shutil.which("bash")]
    git = shutil.which("git")
    if git:
        git_bash = Path(git).parents[1] / "bin" / "bash.exe"
        if git_bash.is_file():
            candidates.append(str(git_bash))
    for bash in filter(None, candidates):
        if subprocess.run([bash, "-c", "true"], capture_output=True).returncode == 0:
            return bash
    return None


def test_activate_local_handles_a_lib_dir_with_spaces(
    setup_env, tmp_path: Path
) -> None:
    bash = _working_bash()
    if bash is None:
        pytest.skip("needs bash")
    setup = _setup(setup_env, tmp_path / "my work")
    (setup.venv_dir / "bin").mkdir(parents=True)
    (setup.venv_dir / "bin" / "activate").write_text("")
    lib_dir = "/opt/my rocm/lib"

    setup.write_activate_local(lib_dirs=(lib_dir,))

    script = (setup.venv_dir / "bin" / "activate.local").read_text()
    # Sourced twice: the directory must be added once. Fed on stdin so that
    # Windows paths and line endings do not matter.
    script = script + script + 'printf %s "$LD_LIBRARY_PATH"\n'
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    result = subprocess.run([bash], input=script.encode(), capture_output=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.decode() == lib_dir


@pytest.mark.parametrize("answer", ["", "y", " Y ", "yes", "YES"])
def test_confirm_build_proceeds_on_yes(
    setup_env, tmp_path: Path, monkeypatch, answer: str
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: answer)

    _setup(setup_env, tmp_path).confirm_build()


@pytest.mark.parametrize("answer", ["n", "no", "No", "abort", "q"])
def test_confirm_build_aborts_on_anything_else(
    setup_env, tmp_path: Path, monkeypatch, answer: str
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: answer)

    with pytest.raises(SystemExit) as excinfo:
        _setup(setup_env, tmp_path).confirm_build()

    assert excinfo.value.code == 0


def test_confirm_build_with_closed_stdin_points_at_yes_flag(
    setup_env, tmp_path: Path, monkeypatch, capsys
) -> None:
    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)

    with pytest.raises(SystemExit) as excinfo:
        _setup(setup_env, tmp_path).confirm_build()

    assert excinfo.value.code == 1
    assert "-y" in capsys.readouterr().err


@pytest.mark.parametrize("user", ["Jos\u00e9", "O'Brien"])
def test_dll_path_pth_loads_for_any_install_path(
    setup_env, tmp_path: Path, monkeypatch, user: str
) -> None:
    hipdnn_root = tmp_path / "hipdnn"
    (hipdnn_root / "python" / "frontend_bindings").mkdir(parents=True)
    backend_bin = tmp_path / user / "bin"
    backend_bin.mkdir(parents=True)
    (backend_bin / "hipdnn_backend.dll").touch()
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()

    def build(cmd, **kwargs):
        if "--wheel-dir" in cmd:
            wheel_dir = Path(cmd[cmd.index("--wheel-dir") + 1])
            wheel_dir.mkdir(parents=True)
            (wheel_dir / "hipdnn_frontend-0-py3-none-any.whl").touch()

    monkeypatch.setattr(setup_env, "IS_WINDOWS", True)
    monkeypatch.setattr(setup_env, "HIPDNN_ROOT", hipdnn_root)
    monkeypatch.setattr(setup_env, "require_working_cmake", lambda: "cmake")
    monkeypatch.setattr(setup_env, "run", build)
    setup = _setup(setup_env, tmp_path)
    monkeypatch.setattr(setup, "pip", lambda *args, **kwargs: None)
    monkeypatch.setattr(setup, "_cmake_paths", lambda *args: ("", ""))
    monkeypatch.setattr(setup, "_build_env", dict)
    monkeypatch.setattr(
        setup,
        "probe",
        lambda code: subprocess.CompletedProcess([], 0, stdout=f"{site_dir}\n"),
    )

    setup.build_and_install_bindings(str(tmp_path / user), "toolchain")

    # Load the .pth the way a default (non UTF-8 mode) interpreter does.
    load = (
        "import os, site, sys; seen = []; os.add_dll_directory = seen.append; "
        "site.addsitedir(sys.argv[1]); print(ascii(seen))"
    )
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", load, str(site_dir)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONUTF8": "0"},
    )
    assert result.stdout.strip() == ascii([str(backend_bin)]), result.stderr


def test_relative_rocm_prefix_is_made_absolute(
    setup_env, tmp_path: Path, monkeypatch
) -> None:
    """CMake runs with another cwd, so a relative prefix would move."""
    monkeypatch.chdir(tmp_path)

    setup = _setup(setup_env, tmp_path, "--rocm-prefix", "install")

    assert setup.rocm_prefix == os.path.join(os.getcwd(), "install")
    assert _setup(setup_env, tmp_path).rocm_prefix == ""


@pytest.mark.parametrize("arch", ["gfx90a", "gfx1100", "gfx1201"])
def test_gpu_arch_from_agent_enumerator(setup_env, monkeypatch, arch: str) -> None:
    monkeypatch.setattr(
        setup_env.shutil,
        "which",
        lambda name: name if name == "rocm_agent_enumerator" else None,
    )
    monkeypatch.setattr(
        setup_env.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout=f"gfx000\n{arch}\n"
        ),
    )

    assert setup_env.Setup._detect_gpu_arch() == arch


def test_missing_gpu_arch_error_only_offers_what_works(
    setup_env, tmp_path: Path, monkeypatch, capsys
) -> None:
    """--torch-index-url does not get past this check, so do not suggest it."""
    monkeypatch.setattr(setup_env, "IS_WINDOWS", False)  # it has a default arch
    monkeypatch.setattr(setup_env.Setup, "_detect_gpu_arch", staticmethod(lambda: ""))

    with pytest.raises(SystemExit):
        _setup(setup_env, tmp_path)._require_gpu_arch()

    error = capsys.readouterr().err
    assert "--gpu-arch" in error
    assert "--torch-index-url" not in error


@pytest.mark.parametrize(
    ("extra", "warned"), [(["--cmake-arg", "A=1"], True), ([], False)]
)
def test_cmake_arg_without_a_build_is_reported(
    setup_env, tmp_path: Path, monkeypatch, capsys, extra: list, warned: bool
) -> None:
    setup = _setup(setup_env, tmp_path, "--torch-mode", "cuda", *extra)
    for step in (
        "confirm_build",
        "setup_venv",
        "install_torch",
        "pip",
        "verify",
        "_print_complete",
    ):
        monkeypatch.setattr(setup, step, lambda *args, **kwargs: None)

    assert setup.run() == 0

    assert ("--cmake-arg is ignored" in capsys.readouterr().err) is warned
