"""The opt-in DiT compile warns when it finds nothing to compile, skips a
slab-resident model, and does nothing when the switch is off."""
from __future__ import annotations

import types

import pytest
import torch

from dgx_monarch.actor import worker_compile


@pytest.fixture(autouse=True)
def _torchs_compile_settings_come_back(monkeypatch):
    """The compile path sets both for the whole process. From pytest 9.2 on, monkeypatch would delete torch's setting."""
    import torch._inductor.config as inductor_config

    monkeypatch.setenv("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    backends = inductor_config.max_autotune_gemm_backends
    yield
    inductor_config.max_autotune_gemm_backends = backends


class _Log:
    def __init__(self):
        self.warnings, self.infos = [], []

    def warning(self, message, *args):
        self.warnings.append(message % args)

    def info(self, message, *args):
        self.infos.append(message % args)


class _Block:
    def __init__(self):
        self.compiled = []

    def compile(self, **kwargs):
        self.compiled.append(kwargs)


def test_a_model_without_a_blocks_list_warns_and_compiles_nothing(monkeypatch):
    log = _Log()
    monkeypatch.setattr(worker_compile, "log", log)
    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    flux_like = types.SimpleNamespace(double_blocks=[_Block()], single_blocks=[_Block()])

    worker_compile.maybe_compile_dit(flux_like)

    assert len(log.warnings) == 1 and "nothing was compiled" in log.warnings[0]
    assert not flux_like.double_blocks[0].compiled and not flux_like.single_blocks[0].compiled


def test_slab_marker_blocks_the_worker_compile_seam():
    patcher = types.SimpleNamespace(_dgxm_slab_resident=True)
    assert not worker_compile.compile_dit_allowed(patcher)


def test_a_model_with_a_blocks_list_compiles_without_the_warning(monkeypatch):
    log = _Log()
    monkeypatch.setattr(worker_compile, "log", log)
    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    model = types.SimpleNamespace(blocks=[_Block(), _Block()])

    worker_compile.maybe_compile_dit(model)

    assert not log.warnings
    assert all(block.compiled for block in model.blocks)
    assert log.infos == ["DiT: 2 blocks compiled (max-autotune-no-cudagraphs)"]


def test_the_lever_off_touches_nothing(monkeypatch):
    log = _Log()
    monkeypatch.setattr(worker_compile, "log", log)
    monkeypatch.delenv("DGXM_COMPILE_DIT", raising=False)

    worker_compile.maybe_compile_dit(types.SimpleNamespace())

    assert not log.warnings and not log.infos


class _TorchBlock(torch.nn.Module):
    """nn.Module.compile's contract: it stores the compiled call on the block."""

    def __init__(self, fail=False):
        super().__init__()
        self.mlp = torch.nn.Module()
        for name in ("gate", "up", "down"):
            setattr(self.mlp, name, torch.nn.Linear(2, 2))
        self._fail = fail

    def compile(self, *args, **kwargs):
        if self._fail:
            raise RuntimeError("this block rejects compilation")
        self._compiled_call_impl = self._call_impl


def _compiled(model) -> list[bool]:
    return [getattr(block, "_compiled_call_impl", None) is not None for block in model.blocks]


def _overridden(model) -> list[bool]:
    return ["forward" in vars(block.mlp) for block in model.blocks]


def test_a_block_that_fails_to_compile_leaves_the_whole_model_eager(monkeypatch):
    """No mixed model: every block this call wrapped is unwrapped, and the log says so."""
    log = _Log()
    monkeypatch.setattr(worker_compile, "log", log)
    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    model = types.SimpleNamespace(blocks=[_TorchBlock(), _TorchBlock(fail=True), _TorchBlock()])

    worker_compile.maybe_compile_dit(model)

    assert _compiled(model) == [False, False, False]
    assert _overridden(model) == [False, False, False]
    assert worker_compile.compile_failed(model)
    assert len(log.warnings) == 1 and "every block of this model runs eager" in log.warnings[0]


@pytest.mark.parametrize("peer_failed", [False, True])
def test_the_ranks_agree_to_run_eager_when_any_rank_could_not_compile(monkeypatch, peer_failed):
    """A rank whose compile worked runs eager too when a peer's failed, so the ranks run one path."""
    from dgx_monarch.actor import partial_load_guard

    log = _Log()
    monkeypatch.setattr(worker_compile, "log", log)
    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    crossed = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_verdict",
                        lambda flag: crossed.append(flag) or int(flag and not peer_failed))
    model = types.SimpleNamespace(blocks=[_TorchBlock(), _TorchBlock()])
    worker_compile.maybe_compile_dit(model)
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=model))

    worker_compile.agree_on_compile(patcher, None, world=2)

    assert crossed == [True]
    assert _compiled(model) == [not peer_failed] * 2
    assert _overridden(model) == [not peer_failed] * 2
    assert any("a rank could not compile" in line for line in log.warnings) is peer_failed


def test_the_compile_agreement_crosses_nothing_off_the_lever_or_on_one_rank(monkeypatch):
    from dgx_monarch.actor import partial_load_guard

    crossed = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_verdict", lambda flag: crossed.append(flag) or 1)
    monkeypatch.delenv("DGXM_COMPILE_DIT", raising=False)
    worker_compile.agree_on_compile(None, None, world=2)
    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    worker_compile.agree_on_compile(None, None, world=1)
    assert crossed == []


def test_a_peer_that_failed_its_load_is_refused_at_the_compile_agreement(monkeypatch):
    """Under FSDP a rank whose load failed votes in the first exchange its peers reach; with
    compile_dit on that is this one, so it reads the vote as the peer's failure, never as a compile."""
    from dgx_monarch.actor import partial_load_guard, rank_readiness

    monkeypatch.setenv("DGXM_COMPILE_DIT", "1")
    monkeypatch.setattr(partial_load_guard, "all_ranks_verdict", lambda _flag: partial_load_guard.PREPARE_FAILED)
    with pytest.raises(rank_readiness.PeerLoadFailureError, match="a peer rank failed before sampling"):
        worker_compile.agree_on_compile(None, None, world=2)
