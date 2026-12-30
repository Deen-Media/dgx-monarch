"""A hook marked shard-local runs on each rank's own rows, and the forward returns stock's output.

Under sequence parallelism a forward refuses an attention hook its stock runs
on a rank's own token rows unless the hook is marked ``sequence_shard_local``
(adapters/attention_patches.py; tests/test_usp_attention_scope.py holds the
refusal on stand-in models). This file runs the other half on real ComfyUI,
at toy size on the CPU: each family whose stock forward runs such a hook
(Wan, SCAIL, SCAIL 2 and WanDancer ``attn1_patch`` and ``attn2_patch``, Anima
the same two through Cosmos's attention, Qwen-Image ``attn1_patch``) takes a
marked hook that changes nothing, runs its sharded forward to the end on two
rank threads (WanDancer on three: its valid geometries never pad on two),
calls the hook on every rank as often as stock calls it, hands it that rank's
rows and not the whole sequence, and returns stock's output. Anima's hook also
reads stock's ``block_index`` at each call. Every case has a
token count its ranks do not divide, and the pad rows are NaN, so a hook the
forward ran on a pad row it then attended could not hide.

The file skips where no ComfyUI is importable; the comfy-canary job runs it
against comfy master and the newest release.
"""
from __future__ import annotations

import threading

import pytest
import torch

import test_anima_pad_exclusion as anima
import test_scale_rows_families as families
import test_wan_pad_exclusion as wan
from dgx_monarch.adapters import attention_patches
from dgx_monarch.adapters.anima import AnimaAdapter
from dgx_monarch.adapters.qwen_image import QwenImageAdapter
from pad_rows_comfy_helpers import nan_pads, real_comfy, replicas, same
from test_anima_pad_exclusion import comfy_cosmos  # noqa: F401  (a fixture)
from test_wan_pad_exclusion import comfy_wan  # noqa: F401  (a fixture)

WORLD = 2


class _Hooks:
    """Marked hooks that change nothing and note, per thread, the rows each call held."""

    def __init__(self, names: tuple[str, ...], row_axis: int | None = None) -> None:
        self.rows: dict[int, dict[str, list[int]]] = {}
        self.blocks: dict[int, list[int | None]] = {}   # per thread, Cosmos's block_index at each call
        self._lock = threading.Lock()
        self.names = names
        self._hooks = {name: self._make(name, row_axis) for name in names}

    def _note(self, name: str, rows: int) -> None:
        with self._lock:
            self.rows.setdefault(threading.get_ident(), {}).setdefault(name, []).append(rows)

    def _make(self, name: str, row_axis: int | None):
        if row_axis is None:   # Wan: hook(args) returns the block's rows
            def hook(args):
                self._note(name, args["x"].shape[1])
                return args["x"]
        else:   # Cosmos and Qwen-Image: hook(q, k, v, ...) returns what it changes
            def hook(q, _k, _v, **options):
                self._note(name, q.shape[row_axis])
                with self._lock:
                    self.blocks.setdefault(threading.get_ident(), []).append(
                        (options.get("extra_options") or {}).get("block_index"))
                return {}
        setattr(hook, attention_patches.ATTENTION_PATCH_CAPABILITIES_ATTR,
                frozenset({attention_patches.SEQUENCE_SHARD_LOCAL_CAPABILITY}))
        return hook

    def options(self) -> dict:
        return {"patches": {name: [hook] for name, hook in self._hooks.items()}}

    def take(self) -> list[dict[str, list[int]]]:
        with self._lock:
            rows, self.rows = self.rows, {}
        return list(rows.values())


def _check(hooks: _Hooks, stock_rows: dict[str, list[int]], outputs, expected, *, world: int = WORLD) -> None:
    ranks = hooks.take()
    assert len(ranks) == world, f"the hooks ran on {len(ranks)} of {world} ranks"
    for name in hooks.names:
        assert stock_rows.get(name), f"stock never ran {name}, so this case shows nothing for it"
    for rank, rows in enumerate(ranks):
        for name in hooks.names:
            assert len(rows.get(name, [])) == len(stock_rows[name]), (rank, name)
            # A rank holds its shard of the stream, never the whole of it.
            assert all(local < whole for local, whole in zip(rows[name], stock_rows[name],
                                                             strict=True)), (rank, name, rows)
    for rank, output in enumerate(outputs):
        assert not torch.isnan(output).any(), rank
        assert same(output, expected), rank


@pytest.mark.parametrize("kind,latent,world", [("wan", (3, 6, 10), 2), ("scail", (1, 12, 12), 2),
                                               ("scail2", (1, 12, 12), 2), ("wan_dancer", (1, 8, 8), 3)])
def test_the_wan_family_runs_marked_hooks_on_local_rows_to_stocks_output(
    monkeypatch, comfy_wan, kind, latent, world  # noqa: F811
):
    assert wan._tokens(kind, latent) % world, "this case pads nothing"
    model = wan._model(comfy_wan, kind)
    args, kwargs = wan._inputs(kind, latent, 1)
    hooks = _Hooks(("attn1_patch", "attn2_patch"))
    stock = replicas(model, 1)[0]
    with torch.no_grad():
        expected = type(stock)._forward(stock, *args, transformer_options=hooks.options(),
                                        **kwargs)
    (stock_rows,) = hooks.take()
    nan_pads(monkeypatch)
    monkeypatch.setattr("dgx_monarch.adapters.wan_variants._requested_ring_degree", lambda: 1)
    outputs = families._generic_ranks(
        monkeypatch, wan.ADAPTERS[kind](), model, comfy_wan[1].optimized_attention,
        lambda m: m._forward(*args, transformer_options=hooks.options(), **kwargs), world=world)
    _check(hooks, stock_rows, outputs, expected, world=world)


def test_anima_runs_marked_hooks_on_local_rows_to_stocks_output(monkeypatch, comfy_cosmos):  # noqa: F811
    model = anima._toy(comfy_cosmos)
    inputs = anima._inputs((1, 6, 10), 1)   # patched height 3: one pad row on two ranks
    hooks = _Hooks(("attn1_patch", "attn2_patch"), row_axis=1)   # (batch, rows, width)
    stock = replicas(model, 1)[0]
    with torch.no_grad():
        expected = type(stock)._forward(stock, *inputs, transformer_options=hooks.options())
    (stock_rows,) = hooks.take()
    (stock_blocks,) = hooks.blocks.values()
    hooks.blocks = {}
    nan_pads(monkeypatch)
    outputs = families._generic_ranks(
        monkeypatch, AnimaAdapter(), model, anima._kernel(comfy_cosmos[1]),
        lambda m: m._forward(*inputs, transformer_options=hooks.options()))
    _check(hooks, stock_rows, outputs, expected)
    assert set(stock_blocks) == set(range(len(model.blocks)))
    assert list(hooks.blocks.values()) == [stock_blocks] * WORLD


def test_qwen_image_runs_a_marked_hook_on_local_rows_to_stocks_output(monkeypatch):
    import test_flux_pad_exclusion as fpe
    from dgx_monarch.adapters import chroma_text, qwen_image

    with real_comfy("shard-local-hook-qwen", "comfy.ldm.qwen_image.model") as (ops, qwen_model):
        def build():
            torch.manual_seed(12)
            model = qwen_model.QwenImageTransformer2DModel(
                patch_size=2, in_channels=64, out_channels=16, num_layers=2,
                attention_head_dim=16, num_attention_heads=2, joint_attention_dim=12,
                pooled_projection_dim=8, axes_dims_rope=(4, 6, 6), dtype=torch.float32,
                device="cpu", operations=ops.disable_weight_init)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    centre = 1.0 if "norm" in name else 0.0
                    parameter.copy_(torch.randn_like(parameter) * 0.1 + centre)
            return model

        generator = torch.Generator().manual_seed(8)
        x = torch.randn(1, 16, 1, 6, 6, generator=generator)       # 9 image tokens
        context = torch.randn(1, 7, 12, generator=generator)       # 7 text rows
        timestep = torch.tensor([0.5])
        hooks = _Hooks(("attn1_patch",), row_axis=2)   # (batch, heads, rows, width)

        def call(model):
            return model._forward(x, timestep, context, transformer_options=hooks.options())

        with torch.no_grad():
            expected = call(build())
        (stock_rows,) = hooks.take()
        nan_pads(monkeypatch)
        outputs = families._generic_ranks(
            monkeypatch, QwenImageAdapter(), build(), families._sdpa_kernel, call,
            patch=((qwen_image, "sp_rank", fpe._rank), (chroma_text, "sp_rank", fpe._rank),
                   (chroma_text, "sp_world", lambda: WORLD)))
        _check(hooks, stock_rows, outputs, expected)
