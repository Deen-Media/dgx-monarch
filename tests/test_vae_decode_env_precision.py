"""A Worker takes torch's settings from the driver for a unit and puts its own back.

Adopting the driver's float32 matmul precision keeps torch's state readable.

``torch.backends.cuda.matmul.allow_tf32`` is a legacy alias of the precision
that ``torch.set_float32_matmul_precision`` sets. A write to the alias after
the new setter, of a value the precision does not imply, leaves the backends
mixed, and ``torch.get_float32_matmul_precision()`` then raises; a write of
the value the alias already reads changes nothing (measured on torch 2.12.0
and 2.15.0). The adoption writes the
precision last, both when it adopts the driver's flags and when it puts this
host's back, and reads every adopted flag back.
"""
from __future__ import annotations

import itertools
import os
import subprocess
import sys
import types

import pytest
import torch

from dgx_monarch import vae_decode_census, vae_decode_env, vae_decode_flags, vae_decode_stock
from dgx_monarch.vae_decode_code import NoCensus

PRECISIONS = ("highest", "high", "medium")


class _NoModules:
    def named_modules(self):
        return []


@pytest.fixture(autouse=True)
def _restore_torch_precision():
    """Leave the process as it started: these flags are process-global."""
    cudnn, enabled = torch.backends.cudnn.allow_tf32, torch.backends.cudnn.enabled
    yield
    torch.backends.cudnn.enabled = enabled
    torch.set_deterministic_debug_mode(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = cudnn


def _flags_at(precision: str) -> dict:
    torch.set_float32_matmul_precision(precision)
    return vae_decode_env.backend_flags()


@pytest.mark.parametrize("here,driver", list(itertools.product(PRECISIONS, PRECISIONS)))
def test_adoption_reads_back_the_drivers_precision_and_restores_this_hosts(here, driver):
    driver_flags = _flags_at(driver)
    before = _flags_at(here)
    with vae_decode_env.adopted(_NoModules(), {"flags": driver_flags}):
        # backend_flags() calls the getter, which raises on a mixed state.
        assert vae_decode_env.backend_flags() == driver_flags
    assert vae_decode_env.backend_flags() == before
    assert torch.get_float32_matmul_precision() == here


def test_the_precision_moves_with_another_flag_in_both_directions():
    """A second differing flag beside the precision changes neither order."""
    driver_flags = dict(_flags_at("medium"), **{"cudnn.allow_tf32": False})
    torch.backends.cudnn.allow_tf32 = True
    before = _flags_at("highest")
    with vae_decode_env.adopted(_NoModules(), {"flags": driver_flags}):
        assert vae_decode_env.backend_flags() == driver_flags
    assert vae_decode_env.backend_flags() == before


def test_a_flag_this_host_cannot_hold_is_a_decline_and_restores(monkeypatch):
    """Readback is the proof: a flag that does not take is a decline, so the
    driver decodes the unit, and the host's own flags come back first."""
    torch.backends.cudnn.allow_tf32 = True
    before = _flags_at("highest")
    driver_flags = dict(_flags_at("high"), **{"cudnn.allow_tf32": False})
    torch.set_float32_matmul_precision("highest")
    real_set = vae_decode_env._set_flag

    def ignore_cudnn_tf32(name, value):
        if name != "cudnn.allow_tf32":
            real_set(name, value)

    monkeypatch.setattr(vae_decode_env, "_set_flag", ignore_cudnn_tf32)
    with pytest.raises(vae_decode_env.Decline, match=r"cudnn\.allow_tf32"):
        with vae_decode_env.adopted(_NoModules(), {"flags": driver_flags}):
            pytest.fail("the decode ran under flags that did not take")
    assert vae_decode_env.backend_flags() == before


@pytest.mark.parametrize("here, driver", [(0, 1), (0, 2), (1, 0), (2, 1)])
def test_a_worker_decodes_under_the_drivers_deterministic_mode(here, driver):
    """torch hands this mode to each convolution, and ``cudnn.deterministic`` does not show it."""
    before = vae_decode_env.backend_flags()
    torch.set_deterministic_debug_mode(driver)
    driver_flags = vae_decode_env.backend_flags()
    assert driver == 0 or driver_flags != before
    assert driver_flags["cudnn.deterministic"] == before["cudnn.deterministic"]
    torch.set_deterministic_debug_mode(here)
    with vae_decode_env.adopted(_NoModules(), {"flags": driver_flags}):
        assert torch.get_deterministic_debug_mode() == driver
    assert torch.get_deterministic_debug_mode() == here


def test_a_worker_decodes_without_cudnn_when_the_driver_does():
    before = vae_decode_env.backend_flags()
    driver_flags = {**before, "cudnn.enabled": not before["cudnn.enabled"]}
    with vae_decode_env.adopted(_NoModules(), {"flags": driver_flags}):
        assert torch.backends.cudnn.enabled is driver_flags["cudnn.enabled"]
    assert vae_decode_env.backend_flags() == before


def test_every_setting_is_the_drivers_during_a_unit_and_this_hosts_after_it():
    """Torch's attention kernels, their order, its default dtype and the libraries for products and convolutions."""
    before = vae_decode_env.backend_flags()
    assert {"attention.flash_sdp_enabled", "attention.sdp_priority_order", "default_dtype",
            "library.blas_preferred_backend"} <= before.keys()
    other = {"float32_matmul_precision": "medium", "deterministic_debug_mode": 1, "default_dtype": "torch.float64",
             "library.cudnn_depthwise_kernel": "native", "library.blas_preferred_backend": "Cublaslt"}
    for name, value in before.items():
        if name in ("cudnn.allow_tf32", "cuda.matmul.allow_tf32"):
            continue  # names for a part of the matmul precision, which moves with it
        if name == "library.blas_preferred_backend" and not torch.backends.cuda.is_built():
            continue  # a torch without cuBLASLt refuses to prefer it
        wanted = {name: other.get(name, value[::-1] if type(value) is list else not value)}
        assert wanted[name] != value
        if name in ("attention.fa3_sdp_enabled", "attention.fa4_sdp_enabled"):
            # torch says with these two that this process registered such a kernel, and no switch can do that for it.
            with pytest.raises(vae_decode_env.Decline, match=name), vae_decode_env.adopted(_NoModules(), {"flags": wanted}):
                pytest.fail("the decode ran without the driver's kernel")
            assert vae_decode_env.backend_flags() == before
            continue
        with vae_decode_env.adopted(_NoModules(), {"flags": wanted}):
            assert vae_decode_env.backend_flags()[name] == wanted[name]
        assert vae_decode_env.backend_flags() == before


def test_the_library_a_variable_picks_at_the_start_is_read(tmp_path):
    """TORCH_BLAS_PREFER_CUBLASLT acts on one machine; the value it gives is among the settings sent."""
    read = ("from dgx_monarch.vae_decode_flags import backend_flags; "
            "print(backend_flags()['library.blas_preferred_backend'])")
    picked = [subprocess.run([sys.executable, "-c", read], env={**os.environ, **variable}, cwd=tmp_path, check=True,
                             capture_output=True, text=True).stdout.strip()
              for variable in ({"TORCH_BLAS_PREFER_CUBLASLT": "0"}, {"TORCH_BLAS_PREFER_CUBLASLT": "1"})]
    if torch.backends.cuda.is_built():
        assert picked == ["Cublas", "Cublaslt"]


@pytest.mark.parametrize("line, version", [
    ("NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.196.07  Release Build  (dvs@U22)  Wed Oct  7", "580.196.07"),
    ("NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.129.03  Thu Oct 19 18:56:32 UTC 2023", "535.129.03"),
    (None, "unreadable"),
])
def test_another_gpu_nvidia_driver_or_cudnn_is_named_and_never_split(monkeypatch, tmp_path, line, version):
    """No process can take these over from another, so they are compared like the torch version."""
    file = tmp_path / "version"
    if line:
        file.write_text(line + "\nGCC version:  gcc version 13.3.0\n")
    monkeypatch.setattr(vae_decode_flags, "_NVIDIA_DRIVER", file)
    found = types.SimpleNamespace(name="NVIDIA GB10", major=12, minor=1, multi_processor_count=48)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: found)
    vae = types.SimpleNamespace(first_stage_model=_NoModules(), device=torch.device("cuda", 0))
    driver = {**vae_decode_env.describe(vae), "comfy": "a" * 12}
    assert driver["gpu"] == "NVIDIA GB10 12.1 with 48 units" and driver["nvidia_driver"] == version
    assert driver["cudnn"] == str(torch.backends.cudnn.version())
    assert vae_decode_env.mismatches(driver, driver) == []
    file.write_text("NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  999.1  Release Build\n")
    found.multi_processor_count = 20
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 1)
    monkeypatch.setattr(vae_decode_flags, "_replaced_kernels", lambda: "_fused_rms_norm by cutedsl 4.8.0")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    here = {**vae_decode_env.describe(vae), "comfy": "a" * 12}
    assert [text.split()[0] for text in vae_decode_env.mismatches(driver, here)] == [
        "gpu", "nvidia_driver", "cudnn", "replaced_kernels", "variables"]


def test_the_kernels_torch_replaced_are_named_with_the_package_that_builds_them(monkeypatch):
    """torch replaces its norm for some releases of nvidia-cutlass-dsl only, and MiniMax H3's decoder calls that norm."""
    registry = sys.modules.get("torch._native.registry")
    if registry is None:
        pytest.skip("this torch replaces no kernel")
    before = vae_decode_flags.machine(None)["replaced_kernels"]
    assert "cutedsl" not in before
    node = registry._OverrideNode("cutedsl", "aten", "_fused_rms_norm", "CUDA", lambda: True, lambda: None, "test")
    monkeypatch.setitem(registry._graphs, ("aten", "_fused_rms_norm", "CUDA"), [node])
    monkeypatch.setattr("importlib.metadata.version", lambda name: {"nvidia-cutlass-dsl": "4.8.0"}.get(name, "1"))
    assert "_fused_rms_norm by cutedsl 4.8.0" in vae_decode_flags.machine(None)["replaced_kernels"]
    node.active = False
    assert "cutedsl" not in vae_decode_flags.machine(None)["replaced_kernels"]


@pytest.mark.parametrize("name, compared", [
    ("NVIDIA_TF32_OVERRIDE", True), ("CUBLAS_WORKSPACE_CONFIG", True), ("CUBLASLT_HEURISTICS_LUT_FILE", True),
    ("CUDNN_UNFUSE_FMA", True), ("TORCH_CUDNN_USE_HEURISTIC_MODE_B", True), ("CUDA_FORCE_PTX_JIT", True),
    ("CUDNN_ERRATA_JSON_FILE", True), ("CUBLASLT_WORKSPACE_SIZE", True), ("TORCH_CUDNN_V8_API_DISABLED", True),
    ("DISABLE_ADDMM_CUDA_LT", True), ("TORCH_LINEAR_FLATTEN_3D", True), ("ONEDNN_DEFAULT_FPMATH_MODE", True),
    ("PYTORCH_TUNABLEOP_ENABLED", True), ("PYTORCH_TUNABLEOP_VERBOSE", False),
    ("CUBLASLT_LOG_LEVEL", False), ("CUDNN_LOGLEVEL_DBG", False), ("CUDNN_NVTX_LEVEL", False),
    ("CUDA_VISIBLE_DEVICES", False), ("TORCH_HOME", False),
])
def test_the_variables_of_nvidias_libraries_are_compared_and_those_for_logs_are_not(monkeypatch, name, compared):
    monkeypatch.delenv(name, raising=False)
    before = vae_decode_flags.machine(None)["variables"]
    monkeypatch.setenv(name, "7")
    assert (vae_decode_flags.machine(None)["variables"] != before) is compared


def test_a_precision_that_torch_cannot_report_keeps_the_decode_here(monkeypatch):
    """Torch's newer setting for convolutions alone makes the older getter raise; that must not fail the decode."""
    monkeypatch.setattr(vae_decode_census, "census", lambda _vae, **_options: {})
    vae, route = types.SimpleNamespace(first_stage_model=_NoModules()), types.SimpleNamespace(census={}, env={})
    before = torch.backends.cudnn.conv.fp32_precision
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    try:
        with pytest.raises(NoCensus, match="through its newer fp32_precision setting"):
            vae_decode_stock._revalidate_live_evidence(vae, route, "multidim", None)
    finally:
        torch.backends.cudnn.conv.fp32_precision = before


def test_a_setting_that_torch_offers_no_way_to_change_is_a_decline(monkeypatch):
    monkeypatch.setattr(vae_decode_flags, "_kernels", lambda: {"attention.new": (lambda: True, None)})
    with pytest.raises(vae_decode_env.Decline, match=r"attention\.new"):
        with vae_decode_env.adopted(_NoModules(), {"flags": {"attention.new": False}}):
            pytest.fail("the decode ran under a setting that did not take")
