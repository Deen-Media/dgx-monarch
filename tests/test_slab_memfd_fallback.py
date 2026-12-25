"""Slab weights on a Python built without os.memfd_create.

Python has the function only where the C library it was built against had it.
uv's builds lack it, and os.MFD_CLOEXEC with it, so the arena calls the C
library's own. These tests take both names away, which on such a build changes
nothing, and load through that call.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import pickle
import platform
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from dgx_monarch import residency_mode
from dgx_monarch.actor import comfy_bridge, comfy_dynamic, slab_arena, slab_lifetime, worker_env
from dgx_monarch.actor.model_store import ModelStore
from dgx_monarch.actor.slab import WeightSlab
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.refusal import parse_refusal_tag
from slab_lifetime_helpers import reset_slab_lifetime, without_python_memfd
from test_residency_ladder import _resolve


@pytest.fixture(autouse=True)
def _isolated_slab_lifetime(monkeypatch):
    reset_slab_lifetime(monkeypatch)


@pytest.fixture
def checkpoint(tmp_path) -> tuple[str, dict[str, torch.Tensor]]:
    tensors = {"blocks.0.weight": torch.arange(4096, dtype=torch.float32).reshape(64, 64).to(torch.bfloat16),
               "blocks.0.bias": torch.arange(64, dtype=torch.float32)}
    path = str(tmp_path / "model.safetensors")
    save_file(tensors, path)
    return path, tensors


def _assert_loads(checkpoint) -> None:
    path, tensors = checkpoint
    slab = WeightSlab(path)
    slab.confirm_handoff()
    try:
        fd = slab.arena.fd
        assert os.readlink(f"/proc/self/fd/{fd}").startswith("/memfd:dgxm-weight-slab")
        assert fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC, "a child process would inherit the weights"
        state = slab.state_dict()
        assert set(state) == set(tensors)
        assert all(torch.equal(state[name].cpu(), tensor) for name, tensor in tensors.items())
        del state
    finally:
        slab.close()
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not slab_lifetime.cleanup_pending()


def test_a_python_without_memfd_create_loads_a_slab(checkpoint, monkeypatch):
    without_python_memfd(monkeypatch)
    _assert_loads(checkpoint)


def test_a_python_that_has_memfd_create_does_not_ask_the_c_library(checkpoint, monkeypatch):
    if not hasattr(os, "memfd_create"):
        pytest.skip("this Python has no os.memfd_create")
    monkeypatch.setattr(slab_arena, "_libc_memfd_create", lambda: pytest.fail("asked the C library"))
    _assert_loads(checkpoint)


@pytest.mark.parametrize("own", [True, False], ids=["Python's own", "the C library's"])
def test_an_error_of_the_call_is_the_systems_own(monkeypatch, own):
    """The kernel refuses a name over 249 bytes: one error, whichever function made the call."""
    if not own:
        without_python_memfd(monkeypatch)
    elif not hasattr(os, "memfd_create"):
        pytest.skip("this Python has no os.memfd_create")
    ctypes.set_errno(errno.ENOENT)  # left by an earlier call, and not this call's error
    handoff: list[slab_arena._Arena] = []
    with pytest.raises(OSError) as caught:
        slab_arena._Arena("n" * 300, 4096, handoff=handoff)
    assert caught.value.errno == errno.EINVAL
    assert caught.value.strerror.startswith(os.strerror(errno.EINVAL) + ". ")
    assert handoff[0].acquisition_uncertain and slab_lifetime.cleanup_poisoned()


@pytest.mark.parametrize("own", [True, False], ids=["Python's own", "the C library's"])
def test_a_system_that_forbids_the_call_is_not_answered_with_a_reset_alone(checkpoint, monkeypatch, own):
    """A sandbox refuses it with EPERM after every reset too. The load's own
    error, the next load's and an unload's each name the setting that helps, and
    that setting comes before the reset."""
    def forbidden(*_args):
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    if own:
        monkeypatch.setattr(os, "memfd_create", forbidden, raising=False)
        monkeypatch.setattr(os, "MFD_CLOEXEC", 1, raising=False)
    else:
        monkeypatch.setattr(slab_arena, "_memfd_from_libc", lambda: forbidden)
    with pytest.raises(PermissionError) as first:
        WeightSlab(checkpoint[0])
    with pytest.raises(RuntimeError, match="could not be cleaned up") as later:
        ModelStore().ensure("model.safetensors", None, None)
    # A ClearVRAM node at level hard asks for unload_all, a change of the Worker's settings for the other.
    management = types.ModuleType("comfy.model_management")
    management.unload_all_models = management.soft_empty_cache = lambda: None
    comfy = types.ModuleType("comfy")
    comfy.model_management = management
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)
    with pytest.raises(RuntimeError, match="cleanup remains blocked") as unload:
        ModelStore().unload_all()
    with pytest.raises(RuntimeError, match="cleanup remains blocked") as settings:
        ModelStore().release_retained_cleanup()
    assert first.value.errno == errno.EPERM
    for error in (first.value, pickle.loads(pickle.dumps(first.value)), later.value,  # noqa: S301
                  unload.value, settings.value):
        text = str(error)
        assert text.count(os.strerror(errno.EPERM)) == 1, text
        assert 0 < text.index("a mesh reset alone cannot help") < text.index("slab_weights to off")
        assert text.index("slab_weights to off") < text.index("then reset the Attached mesh")


def test_with_neither_function_the_load_refuses_and_the_worker_stays_usable(checkpoint, monkeypatch):
    with monkeypatch.context() as patch:
        without_python_memfd(patch)
        patch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: object())  # a C library without the function
        with pytest.raises(UnsupportedModelError) as caught:
            WeightSlab(checkpoint[0])
    text = str(caught.value)
    tag = parse_refusal_tag(text)
    assert tag is not None and tag.refusal_class == "P"
    assert platform.python_version() in text and "slab_weights to off" in text and "more memory" in text
    assert "reset" not in text
    assert not slab_lifetime.cleanup_pending(), "a load that made nothing asks for a reset"
    _assert_loads(checkpoint)


@pytest.mark.parametrize(("settings", "slab"), [
    ({}, True),
    ({"lora_low_rss": True}, True),
    ({"slab_weights": False}, False),
    ({"slab_weights": False, "lora_low_rss": True}, False),
    ({"slab_weights": False, "lora_low_rss": False}, False),
    ({"comfy_managed": True}, False),
], ids=["defaults", "low-rss", "slab-off", "slab-off-low-rss", "slab-off-low-rss-off", "comfy-managed"])
def test_the_way_out_it_names_makes_no_slab_with_any_other_setting(monkeypatch, settings, slab):
    """slab_weights off on a Spark, for a Krea 2 file the Worker has loaded before.

    The Worker decides no slab, and the driver prices none.
    ComfyUI's own residency makes none by itself, so it never meets the refusal."""
    monkeypatch.setattr(comfy_dynamic, "_REQUESTED", None)
    monkeypatch.setattr(comfy_dynamic, "_STAGE_B_DONE", None)
    effective = comfy_bridge._uma_memory_defaults(dict(settings), integrated=True)
    mode = worker_env.slab_mode_effective(effective, {})
    decision = _resolve(slab_weights=mode, lora_low_rss=effective["lora_low_rss"],
                        memoized_family=lambda _path: "krea2")
    assert decision.use_slab is slab
    assert (residency_mode.pricing_value(settings) in (None, "auto", True)) is slab
