"""Auto at four Sparks folds a render it can count into uly4, not into a ring.

A uly2 row at world 4 leaves two data-parallel ranks an odd batch cannot
split, and auto folds them into sequence parallelism. Ring needs no
head count, but its attention does not give one GPU's latent exactly, and it
attends divisibility pad rows, so every family's sharded forward refuses a
padded ring call (class K, the ring_pad waiver); pure Ulysses is exact and
leaves the pad rows out. ``topology_fold.exact_ulysses_fold`` takes
uly4 for a render whose sharded streams the driver counts
(adapters/stream_rows.py, read from the calls the sampler tagged,
nodes/called_rows.py) and whose file's heads tile four
(nodes/auto_streams.header_heads); every other render keeps its ring fold. The fold reads no ring_pad waiver, so a render that
ran on the ring under one takes uly4 and spends none. tests/test_stream_rows.py
holds the readers and the four-rank proofs against stock; this file holds the
decision and its inputs.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

import test_minimax_h3_image_comfy as hi
from dgx_monarch import family_select, topology_fold
from dgx_monarch.nodes import auto_streams, called_rows, common, render_preflight
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.topology import Topology, choose_auto_topology


def _fold(world=4, ulysses=2, dp=2, cfg=1, rows=(4097,), heads=(24,)):
    return topology_fold.exact_ulysses_fold(
        Topology(world=world, ulysses=ulysses, cfg=cfg, dp=dp), world, rows, heads)


def test_the_fold_takes_ulysses_for_a_counted_stream_whose_heads_tile():
    topo, clause = _fold()
    assert (topo.ulysses, topo.ring, topo.dp) == (4, 1, 1)
    assert "4097 rows" in clause and "(24)" in clause and "proved on CPU" in clause
    topo, clause = _fold(rows=(4096, 512))           # nothing pads: ring would run it, not exactly
    assert (topo.ulysses, topo.ring, topo.dp) == (4, 1, 1)
    assert "ring attention does not give one GPU's latent exactly" in clause and "pads" not in clause
    assert _fold(heads=(18,)) is None                # Ideogram4's 18 do not tile four
    assert _fold(heads=(24, 7)) is None              # every count must tile
    assert _fold(heads=()) is None and _fold(rows=()) is None  # unread: no move
    assert _fold(world=8, ulysses=2, dp=4) is None   # four Sparks only
    assert _fold(cfg=2, ulysses=1, dp=2) is None     # a cfg row never folds


@pytest.mark.parametrize("batch", [1, 3, 5, 7])  # every batch two dp ranks cannot split
def test_auto_at_world_4_takes_uly4_for_a_counted_odd_batch(batch):
    padded = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=batch,
                                  stream_rows=(4096, 7, 4103), header_heads=(24,))
    assert padded.topology.describe() == "uly4"
    assert "folded into ulysses4, not ring" in padded.reason
    plain = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=batch,
                                 stream_rows=(4096, 512, 4608), header_heads=(24,))
    assert plain.topology.describe() == "uly4"
    assert "not ring: ring attention does not give one GPU's latent exactly" in plain.reason
    untiled = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=batch,
                                   stream_rows=(4096, 512, 4608), header_heads=(18,))
    assert untiled.topology.describe() == "uly2+ring2" and "folded into ring2" in untiled.reason
    unread = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=batch)
    assert unread.topology.describe() == "uly2+ring2"


def test_a_batch_that_splits_and_world_2_keep_their_routes():
    split = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=2,
                                 stream_rows=(7,), header_heads=(24,))
    assert split.topology.describe() == "uly2+dp2"
    two = choose_auto_topology("flux", "bf16", 1.0, 2, cfg_value=1.0, batch_size=1,
                               stream_rows=(7,), header_heads=(24,))
    assert two.topology.describe() == "uly2"


def test_h3s_community_fold_is_unchanged():
    decision = choose_auto_topology("minimax_h3", "bf16", 1.0, 4, cfg_value=4.0, batch_size=1)
    assert decision.topology.describe() == "uly4" and "community" in decision.reason


def test_the_ring_pad_refusal_names_what_runs_by_the_heads():
    """Bound 5 of the ruling: where no pure-Ulysses route runs, no new auto refusal;
    the ring_pad refusal itself says what runs instead."""
    from dgx_monarch.adapters.ring_refusals import heads_remedy

    tiles = heads_remedy(24, 24, 4)
    assert tiles.startswith("Use uly4") and "pad rows out exactly" in tiles
    eighteen = heads_remedy(18, 18, 4)  # Ideogram4
    assert "18 attention heads do not split 4 ways" in eighteen
    assert "render on 2 machines with uly2" in eighteen and "topology 'single'" in eighteen
    grouped = heads_remedy(28, 7, 4)    # Boogu's 7 key-value heads
    assert "28 query and 7 key-value attention heads" in grouped and "uly2" not in grouped
    assert "multiples of 4" in grouped

    from dgx_monarch.adapters.pixeldit import _ideogram46_ring_pad_sizes

    sizes = _ideogram46_ring_pad_sizes(4, 1, 8, has_text=True)
    ideogram_w4 = heads_remedy(18, 18, 4, sizes=sizes)
    assert "18 attention heads do not split 4 ways" in ideogram_w4
    assert "render on 2 machines with uly2" in ideogram_w4
    assert "divisible by 4" in ideogram_w4
    assert "current packed stream: 4 trimmed text + 1 reference + 8 image = 13" in ideogram_w4
    ideogram_w2 = heads_remedy(18, 18, 2, sizes=sizes)
    assert ideogram_w2.startswith("Use uly2")
    assert "divisible by 2" in ideogram_w2
    assert "current packed stream: 4 trimmed text + 1 reference + 8 image = 13" in ideogram_w2


@pytest.mark.parametrize("degree", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("heads", [(24, 24), (40, 40), (18, 18), (60, 60), (28, 7)])
def test_the_ring_pad_remedy_names_only_presets_that_resolve(degree, heads):
    """Worlds 3, 5 and 6 have no pure-Ulysses preset (auto's ring3 and uly2+ring3 reach
    them), so the remedy names none there; every preset it names resolves."""
    import re

    from dgx_monarch.adapters.ring_refusals import heads_remedy
    from dgx_monarch.topology import PRESETS, topology_from_preset

    remedy = heads_remedy(*heads, degree)
    named = re.findall(r"\b(uly\d+)\b", remedy)
    for name in named:
        assert name in PRESETS, (name, remedy)
        topology_from_preset(name, int(name[3:]))  # resolves at its own world
    if f"uly{degree}" in named:
        assert remedy.startswith(f"Use uly{degree}") and f"multiples of {degree}" in remedy
    else:
        assert "topology 'single'" in remedy and f"multiples of {degree}" in remedy
    if degree in (3, 5, 6) and heads[0] % degree == 0 == heads[1] % degree:
        assert remedy.startswith(f"No preset runs {degree} ranks on pure Ulysses"), remedy


class _Heads(torch.nn.Module):
    """A model whose attention modules carry these head counts and nothing else."""

    def __init__(self, *counts):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for count in counts:
            block = torch.nn.Module()
            block.heads = count
            self.blocks.append(block)


def _refuse_at(site, counts, world):
    """Each site that refuses a padded ring call itself, on a ring of two inside a
    sequence-parallel world of ``world``; returns its refusal's words."""
    from dgx_monarch.adapters import base, minimax_h3, minimax_h3_image, wan_family
    from dgx_monarch.adapters.flux3_packing import refuse_padded_ring
    from dgx_monarch.adapters.ltx import _reject_ring_padding
    from dgx_monarch.adapters.wan_ring_attention import _CallPreflight

    calls = {
        "h3": lambda: minimax_h3._reject_padded_ring(1, _Heads(*counts)),
        "h3 image": lambda: minimax_h3_image._reject_padded_ring(1, _Heads(*counts)),
        "ltx": lambda: _reject_ring_padding({"video": [5], "audio": [3]}, _Heads(*counts)),
        "flux3": lambda: refuse_padded_ring(1, 3, _Heads(*counts)),  # MOSS-Image too
        "wan ring": lambda: _CallPreflight(2).surface(
            None, None, None, counts[0], None, None, False, False, False, [0], None, None, {}),
        "wan": lambda: wan_family.refuse_padded_ring("wan", 13, world, 3, counts[0]),
    }
    with pytest.raises(base.UnsupportedModelError) as caught:
        calls[site]()
    return str(caught.value)


@pytest.mark.parametrize("site", ["ltx", "flux3", "wan ring", "wan", "h3", "h3 image"])
@pytest.mark.parametrize("world,counts,words", [
    (4, (18,), "This model's 18 attention heads do not split 4 ways"),
    (4, (30, 32), "do not split 4 ways"),
    (4, (24,), "Use uly4"),
    (3, (24,), "No preset runs 3 ranks on pure Ulysses"),
    (6, (24,), "No preset runs 6 ranks on pure Ulysses"),
])
def test_every_ring_pad_site_names_what_runs_by_the_heads(monkeypatch, site, world, counts,
                                                          words):
    """LTX, FLUX.3 and MOSS-Image, Wan's ring attention and Wan's block-loop check, and
    MiniMax H3 and MiniMax-H3-Image each refuse a padded ring call themselves: each names
    the way out by the model's heads, and only presets that resolve (the attention site
    in adapters/base.py is held above). The two H3 families name no 'single', which
    derives data parallelism H3 cannot take, and keep their one-GPU reference."""
    import re

    from dgx_monarch.adapters import base, wan_family
    from dgx_monarch.topology import PRESETS

    if site in ("wan ring", "wan") and len(counts) > 1:
        pytest.skip("one head count per Wan call")
    distributed = types.ModuleType("xfuser.core.distributed")
    distributed.get_ring_parallel_world_size = lambda: 2
    for name, module in (("xfuser", types.ModuleType("xfuser")),
                         ("xfuser.core", types.ModuleType("xfuser.core")),
                         ("xfuser.core.distributed", distributed)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(base, "sp_world", lambda: world)
    monkeypatch.setattr(wan_family, "_ring_degree", lambda: 2)
    message = _refuse_at(site, counts, world)
    assert words in message, message
    assert "uly* or single" not in message  # never the generic words where heads are read
    for name in re.findall(r"\b(uly\d+)\b", message):
        assert name in PRESETS, (name, message)
    one_gpu = "mode=local, gpus_per_host=1" if site.startswith("h3") else "topology 'single'"
    assert one_gpu in message and "uly*" not in message
    if site.startswith("h3"):
        assert "'single'" not in message
    if "Use uly4" not in words:
        assert "render on 2 machines with uly2" in message


@pytest.mark.parametrize("heads,world,words", [
    (56, 3, "This model's 56 attention heads do not split 3 ways, so no pure-Ulysses route "
            "runs at this world: render on 2 machines with uly2, or pick a canvas"),
    (56, 4, "Use uly4, which leaves the pad rows out exactly at this world, or pick a canvas"),
    (56, 6, "This model's 56 attention heads do not split 6 ways, so no pure-Ulysses route "
            "runs at this world: render on 2 machines with uly2, or render on 4 machines with "
            "uly4, or pick a canvas"),
    # No Ulysses preset at all: it says so, and the two other ways are all it names.
    (7, 4, "This model's 7 attention heads do not split 4 ways, so no pure-Ulysses route "
           "runs at this world: pick a canvas and prompt whose packed token total is a multiple of the "
           "sequence-parallel degree, or take a true single-GPU reference (mode=local, "
           "gpus_per_host=1)"),
])
@pytest.mark.parametrize("site", ["h3", "h3 image"])
def test_the_h3_refusals_name_the_presets_its_heads_run(monkeypatch, site, heads, world, words):
    """MiniMax H3's and MiniMax-H3-Image's 56 heads: uly4 at world 4, and at worlds 3
    and 6, where no Ulysses preset runs them, the smaller ones that do. No remedy of
    either names topology 'single', which derives data parallelism H3 cannot take, or
    a preset that does not exist; their own words, guard and card stay (the waiver card
    on H3, none on the image model, class P)."""
    import re

    from dgx_monarch.adapters import base
    from dgx_monarch.topology import PRESETS

    distributed = types.ModuleType("xfuser.core.distributed")
    distributed.get_ring_parallel_world_size = lambda: 2
    for name, module in (("xfuser", types.ModuleType("xfuser")),
                         ("xfuser.core", types.ModuleType("xfuser.core")),
                         ("xfuser.core.distributed", distributed)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(base, "sp_world", lambda: world)
    message = _refuse_at(site, (heads,), world)
    assert words in message, message
    assert "maskless and fully bidirectional" in message
    assert "mode=local, gpus_per_host=1" in message and "uly*" not in message
    assert not re.search(r"'single'|`single`|topology single|single topology", message)
    for name in re.findall(r"\b(uly\d+)\b", message):
        assert name in PRESETS, (name, message)
    assert ("ring_pad:minimax_h3" in message) is (site == "h3"), message


@pytest.mark.parametrize("module,check", [
    ("ltx", "_reject_ring_padding"), ("flux3", "refuse_padded_ring"),
    ("moss_image", "refuse_padded_ring"), ("minimax_h3", "_reject_padded_ring"),
    ("minimax_h3_image", "_reject_padded_ring")])
def test_each_forward_hands_its_ring_pad_check_the_model(module, check):
    """The forwards that call a ring_pad check of their own pass ``self``, the
    diffusion model, so the remedy reads its heads; without it the words fall back
    to the generic ones above."""
    import ast
    import importlib
    import inspect

    tree = ast.parse(inspect.getsource(importlib.import_module(f"dgx_monarch.adapters.{module}")))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and getattr(node.func, "id", getattr(node.func, "attr", None)) == check]
    assert calls, (module, check)
    for call in calls:
        assert any(isinstance(arg, ast.Name) and arg.id == "self" for arg in call.args), \
            (module, ast.unparse(call))


def test_a_fabric_that_reads_no_world_keeps_the_generic_remedy(monkeypatch):
    from dgx_monarch.adapters import base, ring_refusals

    def unread():
        raise ImportError("no sequence-parallel world on this stand-in")

    monkeypatch.setattr(base, "sp_world", unread)
    assert ring_refusals.heads_remedy_here(24, 24) is None
    monkeypatch.setattr(base, "sp_world", lambda: 1)
    assert ring_refusals.heads_remedy_here(24, 24) is None
    monkeypatch.setattr(base, "sp_world", lambda: 4)
    assert ring_refusals.heads_remedy_here(18, 18).startswith("This model's 18")


# ---- the tag the sampler nodes write

def _entry(rows, **extras):
    return [torch.zeros(1, rows, 8), extras]


def test_the_tag_records_every_entry_and_which_run_whole():
    source = {"positive": [_entry(7, pooled_output=torch.zeros(1, 4)),
                           _entry(9, start_percent=0.5)],
              "negative": [_entry(5, reference_latents=[torch.zeros(1, 16, 4, 6)])]}
    tagged = called_rows.called_rows(source, {}, 3.5)
    assert [(side, rows, runs) for side, rows, _extras, runs in tagged] == [
        ("positive", 7, True), ("positive", 9, False), ("negative", 5, True)]
    assert called_rows.extras_of(tagged[0]) == {"pooled_output": ((1, 4),)}
    assert dict(tagged[2][2]) == {"reference_latents": ((1, 16, 4, 6),)}
    # At CFG 1.0 the negative makes no call unless the sampler keeps it.
    at_one = called_rows.called_rows(source, {}, 1.0)
    assert [runs for *_head, runs in at_one] == [True, False, False]
    keeps = called_rows.called_rows(source, {render_preflight.CFG_KEEPS_UNCOND_METADATA_KEY: True},
                                    1.0)
    assert keeps[2][3] is True
    assert called_rows.called_rows({"positive": ["not an entry"]}, {}, 3.5) is None


def test_a_window_bound_no_float_holds_reads_as_not_run_whole():
    """The tag reads every render's pair, so a step window whose bound is an int too
    large for a float must not raise there: the entry reads as one that may not run
    whole, as any other window the reader cannot place."""
    source = {"positive": [_entry(7, start_percent=10 ** 400)], "negative": []}
    tagged = called_rows.called_rows(source, {}, 3.5)
    assert tagged[0][:2] == ("positive", 7) and tagged[0][3] is False


def test_the_sampler_latent_carries_the_tag_and_the_wire_never_does():
    latent = {"samples": torch.zeros(1, 16, 8, 8)}
    tagged = render_preflight.sampler_latent(
        latent, "euler", calls={"positive": [_entry(7)], "negative": [_entry(5)]}, cfg_value=4.0)
    assert tagged[called_rows.CALLED_ROWS_METADATA_KEY][0][:2] == ("positive", 7)
    assert called_rows.CALLED_ROWS_METADATA_KEY not in render_preflight.sampler_latent(
        tagged, "euler")  # a sampler with no pair drops an inherited tag
    assert called_rows.CALLED_ROWS_METADATA_KEY not in (
        render_preflight.latent_without_topology_metadata(tagged))


# ---- resolve_topology: the tag through the driver

def _resolve(monkeypatch, tmp_path, latent, family, *, world=4, heads=(24,), config=None,
             fmt=None, pair_differs=False, cfg=1.0, own_paths=False, options=None, found=None):
    from dgx_monarch import render_memory_price
    from dgx_monarch.adapters import stream_rows

    if not own_paths:  # a test that installs its own checkpoint and folder_paths keeps them
        path = tmp_path / "model.safetensors"
        path.write_bytes(b"")
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_full_path = lambda _kind, _name: str(path)
        monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(common, "sniff_checkpoint_for_topology", lambda _path: (family, "bf16"))
    monkeypatch.setattr(common, "file_tags", lambda *_args: dict(found or {}))
    fmt = fmt or SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8,
                                 latent_dimensions=2, temporal_downscale_ratio=1)
    monkeypatch.setattr(render_memory_price, "detect_comfy_model_config",
                        lambda _path: SimpleNamespace(latent_format=fmt))
    monkeypatch.setattr(stream_rows, "unet_config", lambda _path: dict(config or {"patch_size": 2}))
    monkeypatch.setattr(auto_streams, "header_heads", lambda _path: heads)
    model = ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=world), topology_preset="auto",
                      attention="TORCH_FLASH", sync_ulysses=True,
                      worker_args={family_select.WORKER_ARG_KEY: family}),
        unet_name="model.safetensors", options=dict(options or {}))
    extra ={"called": latent[called_rows.CALLED_ROWS_METADATA_KEY]} \
        if called_rows.CALLED_ROWS_METADATA_KEY in latent else {}
    return common.resolve_topology(model, latent["samples"], cfg, pair_differs=pair_differs,
                                   **extra)


def _tagged(samples, *rows, cfg=1.0, **extras):
    return render_preflight.sampler_latent(
        {"samples": samples}, "euler",
        calls={"positive": [_entry(rows[0], **extras)],
               "negative": [_entry(r) for r in rows[1:]]}, cfg_value=cfg)


def test_the_driver_folds_a_flux_render_it_can_count_into_uly4(monkeypatch, tmp_path):
    latent = torch.randn(1, 16, 128, 128)  # 4096 image tokens: divides
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, _tagged(latent, 77), "flux")
    assert topo.describe() == "uly4" and "a sharded stream of 77 rows" in reason
    # 512 text rows and 4096 image tokens divide: ring would run it, but not to one GPU's exact latent.
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, _tagged(latent, 512), "flux")
    assert topo.describe() == "uly4" and "pads" not in reason
    # Heads that do not tile four leave the ring fold and its refusal.
    assert _resolve(monkeypatch, tmp_path, _tagged(latent, 77), "flux",
                    heads=(18,))[0].describe() == "uly2+ring2"
    # A keep-mask of ones adds no row; one with gaps, which Flux's base hands its
    # forward, is not modelled and moves nothing; neither does an unknown extra.
    gaps = torch.ones(1, 77)
    gaps[0, 70:] = 0
    assert _resolve(monkeypatch, tmp_path, _tagged(latent, 77, attention_mask=torch.ones(1, 77)),
                    "flux")[0].describe() == "uly4"
    assert _resolve(monkeypatch, tmp_path, _tagged(latent, 77, attention_mask=gaps),
                    "flux")[0].describe() == "uly2+ring2"
    assert _resolve(monkeypatch, tmp_path, _tagged(latent, 77, control=torch.ones(1)),
                    "flux")[0].describe() == "uly2+ring2"
    # Untagged (no sampler node read the pair): today's route.
    assert _resolve(monkeypatch, tmp_path, {"samples": latent}, "flux")[0].describe() == "uly2+ring2"


def test_combined_prompts_and_their_copy_fold_as_other_lists_do(monkeypatch, tmp_path):
    """The tag of a pair whose two sides hold the same lengths says so on its first entry. That
    note is no input of the model, so at four Sparks the entry's rows count as they do without it."""
    latent = torch.randn(1, 16, 128, 128)  # 4096 image tokens
    for negative in ((77, 512), (77, 77)):  # which CFG 1.0 does not run
        tagged = render_preflight.sampler_latent(
            {"samples": latent}, "euler", cfg_value=1.0,
            calls={"positive": [_entry(77), _entry(512)], "negative": [_entry(rows) for rows in negative]})
        first = tagged[called_rows.CALLED_ROWS_METADATA_KEY][0]
        assert (called_rows.SIDES_ALIKE in auto_streams.extras_of(first)) is (negative == (77, 512))
        topo, _sage, reason = _resolve(monkeypatch, tmp_path, tagged, "flux")
        assert topo.describe() == "uly4" and "a sharded stream of 77 rows" in reason, negative


def test_a_negative_that_never_runs_is_not_counted(monkeypatch, tmp_path):
    latent = torch.randn(1, 16, 128, 128)
    # CFG 1.0: only the positive runs, and its 512 rows divide.
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, _tagged(latent, 512, 77), "flux")
    assert topo.describe() == "uly4" and "pads" not in reason
    # CFG 4: the negative's 77 rows pad on its own call.
    tagged = _tagged(latent, 512, 77, cfg=4.0)
    called = tagged[called_rows.CALLED_ROWS_METADATA_KEY]
    tags = auto_streams.call_tags("unused", "flux", (1, 16, 128, 128), 4, False, called)
    assert 77 in tags["stream_rows"]


def test_a_dual_model_render_keeps_its_route_at_four_sparks(monkeypatch, tmp_path):
    """A dual-model guider runs a second file on every rank (actor/dual_model_cfg.py),
    whose heads the fold does not read, and the fold's proof is one model's forward,
    so such a render keeps the route it had: uly2+ring2 at four Sparks, with a
    negative wired, with none (its image-only call) and with an empty list, where
    its single-model twin,
    the same call on a CFG or a basic guider, folds to uly4."""
    latent = torch.randn(1, 16, 128, 128)  # 4096 image tokens; 77 text rows pad

    def route(spec):
        # As the Sampler Custom node tags a guider's spec (nodes/samplers.py).
        tagged = render_preflight.sampler_latent({"samples": latent}, None, calls=spec,
                                                 cfg_value=spec.get("cfg"))
        topo, _sage, reason = _resolve(monkeypatch, tmp_path, tagged, "flux",
                                       cfg=spec.get("cfg", 1.0))
        return topo.describe(), reason

    duals = [route({"kind": "dual_model", "positive": [_entry(77)], "negative": negative,
                    "cfg": 4.0})[0] for negative in ([_entry(77)], None, [])]
    assert duals == ["uly2+ring2", "uly2+ring2", "uly2+ring2"], duals
    for twin in ({"kind": "cfg", "positive": [_entry(77)], "negative": [_entry(77)], "cfg": 4.0},
                 {"kind": "basic", "positive": [_entry(77)], "cfg": 1.0}):
        topo, reason = route(twin)
        assert topo == "uly4" and "a sharded stream of 77 rows" in reason, twin


def test_a_pass_on_the_ring_route_does_not_cover_the_folded_render(monkeypatch, tmp_path):
    """The Identity Gate keeps one verdict per capability context, and the context
    holds the topology the render resolved (nodes/gate_identity.py). A PASS a Flux
    file earned at four Sparks on uly2+ring2, by a render the driver cannot count,
    still covers such a render; one that auto folds into uly4 reads a
    context with no row, so the first-use check runs once for it (the ledger reads
    stale, nodes/auto_gate.py). Its check resolves uly4 from the same tagged
    latent, so the PASS it writes covers the renders after it."""
    import json

    from dgx_monarch import gate_ledger
    from dgx_monarch.nodes import gate, gate_identity

    samples = torch.randn(1, 16, 128, 128)  # 4096 image tokens divide four ways
    padded, uncounted = _tagged(samples, 77), _tagged(samples, 77, control=torch.ones(1))
    # Installs the driver's stand-ins: a Flux file whose 24 heads split four ways.
    assert _resolve(monkeypatch, tmp_path, padded, "flux")[0].describe() == "uly4"
    handle = SimpleNamespace(world=4, n_hosts=4, gpus_per_host=1,
                             config=SimpleNamespace(worker_args={}, hosts=(), source=""),
                             effective_worker_args=lambda requested: dict(requested))
    # A forced family loads on slab only where slab is asked for, and without slab there is no check.
    model = ModelSpec(
        mesh=MeshSpec(handle=handle, topology_preset="auto", attention="TORCH_FLASH", sync_ulysses=True,
                      worker_args={family_select.WORKER_ARG_KEY: "flux", "slab_weights": True}),
        unet_name="model.safetensors")
    artifacts = gate_ledger.artifact_set_signature(["model-sig"])
    monkeypatch.setattr(gate, "_combo_of", lambda _model: ("combo", artifacts))
    monkeypatch.setattr(gate, "_ledger_dir", lambda: str(tmp_path))
    monkeypatch.setattr(common, "ensure_live", lambda value: value)
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "commit")

    def lookup(latent):
        state, token = common._auto_gate_context(model, "ksampler", latent, 1.0)
        return state, json.loads(token[3])

    state, ring = lookup(uncounted)
    assert state == "unknown"
    assert ring["topology_preset"] == "auto" and ring["resolved_topology"] == {
        "ulysses": 2, "ring": 2, "cfg": 1, "dp": 1, "fsdp": False}
    assert gate_ledger.GateLedger(str(tmp_path)).record(
        "combo", artifacts, "commit", "PASS", {"model": model.unet_name}, ring) is True
    assert lookup(uncounted)[0] == "pass"

    state, folded = lookup(padded)
    assert state == "stale", state  # a row of the combination stands, none in this context
    assert folded["resolved_topology"] == {
        "ulysses": 4, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False}
    assert {**folded, "resolved_topology": None} == {**ring, "resolved_topology": None}
    # The check freezes the render's latent (gate_ceremony.py) and resolves from that copy.
    assert lookup(gate_identity.freeze_transaction(padded)) == (state, folded)


def test_the_identity_gate_node_proves_the_folded_route(monkeypatch, tmp_path):
    """The Identity Gate node tags its proof's latent with the prompt's calls, as
    the samplers do (nodes/gate_node.py), so at four Sparks its check resolves
    uly4 for a counted prompt, the context the folded render reads. Untagged, it
    would prove uly2+ring2, whose PASS that render never reads."""
    from dgx_monarch.nodes import gate as gate_mod
    from dgx_monarch.nodes.gate_node import DGXMonarchIdentityGate

    samples = torch.randn(1, 16, 128, 128)  # 4096 image tokens divide four ways
    # Installs the driver's stand-ins: a Flux file whose 24 heads split four ways.
    assert _resolve(monkeypatch, tmp_path, {"samples": samples}, "flux")[0].describe() \
        == "uly2+ring2"
    model = ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=4), topology_preset="auto",
                      attention="TORCH_FLASH", sync_ulysses=True,
                      worker_args={family_select.WORKER_ARG_KEY: "flux"}),
        unet_name="model.safetensors")
    proved: list = []

    def ceremony(subject, _request, latent, cfg_value, *_args, **_kwargs):
        # As the check resolves its topology (nodes/gate_ceremony.py).
        proved.append(common._resolve_topology_for_latent(subject, latent, cfg_value, 4))
        return {"latent": latent, "verdict": "PASS"}

    monkeypatch.setattr(gate_mod, "run_identity_ceremony", ceremony)
    monkeypatch.setattr(gate_mod, "conditioning_for_wire", lambda value: value)
    routes = []
    for rows in (77, 512):  # 77 text rows pad at four ranks; 512 divide
        DGXMonarchIdentityGate().gate(model, [_entry(rows)], [_entry(rows)],
                                      {"samples": samples}, 0, 8, 4.0, "euler", "simple")
        topo, _sage, reason = proved.pop()
        assert "folded into ulysses4, not ring" in reason
        routes.append((topo.describe(), "pads to split 4 ways" in reason))
    assert routes == [("uly4", True), ("uly4", False)], routes


def test_a_cross_attention_pair_of_different_rows_is_not_counted(monkeypatch):
    """CogVideoX's text is a CONDCrossAttn, which comfy repeats to a common length
    when it batches a pair of different rows; whether it batches depends on free
    memory, so the reader cannot say what the call shards."""
    from dgx_monarch.adapters import stream_rows

    monkeypatch.setattr(stream_rows, "unet_config", lambda _path: {"patch_size": 2,
                                                                    "patch_size_t": 2})
    shape = (1, 16, 13, 60, 90)
    one = [("positive", 226, (), True)]
    assert stream_rows.sharded_stream_rows("cogvideo", "unused", shape, one) == (7 * 30 * 45, 226)
    pair = [*one, ("negative", 113, (), True)]
    assert stream_rows.sharded_stream_rows("cogvideo", "unused", shape, pair) == ()
    assert stream_rows.sharded_stream_rows("cogvideo", "unused", shape, [*one, *one]) == \
        (9450, 226, 9450, 226)


RADIANCE = SimpleNamespace(latent_channels=3, spacial_downscale_ratio=1, latent_dimensions=2,
                           temporal_downscale_ratio=1)


PIXEL = (1, 3, 1024, 1024)


def _mask(rows):
    return torch.ones(1, rows, dtype=torch.long)


def _radiance_tag(positive, negative):
    """The pair tag and the tagged latent a Radiance sampler node hands the driver at CFG 4."""
    from dgx_monarch.cfg_pair import text_rows_differ

    differs = text_rows_differ(positive, negative)
    return differs, render_preflight.sampler_latent(
        {"samples": torch.zeros(PIXEL)}, "euler", differs,
        calls={"positive": positive, "negative": negative}, cfg_value=4.0)


def _radiance_route(monkeypatch, tmp_path, positive, negative):
    """auto's route at two GPUs for a full-precision Radiance file loaded cast to FP8,
    whose cfg2 row keeps a pair of any rows at 1024 square: where the pair tag reads
    no difference, the file reads as a cast kind no pair scope names, as file_tags
    reads it (topology_cfg_evidence.pair_kind)."""
    from dgx_monarch.topology_cfg_evidence import CAST_FP8

    differs, tagged = _radiance_tag(positive, negative)
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, tagged, "chroma", world=2,
                                   fmt=RADIANCE, config={"patch_size": 16},
                                   pair_differs=differs, cfg=4.0,
                                   options={"weight_dtype": "fp8_e4m3fn"},
                                   found={} if differs else {"pair_kind": CAST_FP8})
    return topo.describe(), reason


def test_radiance_reads_every_entry_the_worker_pads(monkeypatch, tmp_path):
    """The Worker pads a cfg pair whose entries' rows differ, combined, hooked or
    controlled ones included, where no entry ships a keep-mask, and refuses the
    pad on a pixel-space grid. The single-entry pair tag reads such a pair as
    unread, so auto kept cfg2 and met that refusal; the tag of every entry lets
    it skip cfg2 instead, which moves no render that runs."""
    from dgx_monarch.actor.sampling import equalize_cond_lengths
    from dgx_monarch.adapters.base import UnsupportedModelError
    from dgx_monarch.adapters.flux_family import ChromaAdapter

    control = object()  # one ControlNet on both sides, as Apply ControlNet sets it
    for positive, negative in (([_entry(77), _entry(84)], [_entry(77)]),
                               ([_entry(77, hooks=object())], [_entry(84)]),
                               ([_entry(77, control=control)], [_entry(84, control=control)]),
                               ([_entry(77, attention_mask=None), _entry(84)], [_entry(77)])):
        differs, tagged = _radiance_tag(positive, negative)
        assert differs is False
        assert auto_streams.call_tags("unused", "chroma", PIXEL, 2, differs,
                                      tagged[called_rows.CALLED_ROWS_METADATA_KEY]
                                      )["cfg_refused"] is True
        with pytest.raises(UnsupportedModelError, match="pixel-space cfg-parallel"):
            equalize_cond_lengths(ChromaAdapter(), positive, negative, torch.zeros(PIXEL))
        route, reason = _radiance_route(monkeypatch, tmp_path, positive, negative)
        assert route == "uly2" and "pixel-space" in reason
    # Equal rows are not refused, and cfg2 runs them.
    _differs, equal = _radiance_tag([_entry(77)], [_entry(77)])
    assert "cfg_refused" not in auto_streams.call_tags(
        "unused", "chroma", PIXEL, 2, False, equal[called_rows.CALLED_ROWS_METADATA_KEY])
    assert _radiance_route(monkeypatch, tmp_path, [_entry(77)], [_entry(77)])[0] == "cfg2"


def test_radiance_keeps_cfg2_for_two_prompts_against_the_same_lengths(monkeypatch, tmp_path):
    """Two combined prompts and their zeroed copy: the Worker leaves them unpadded, the
    ranks split each of ComfyUI's two calls, and auto keeps cfg2 for them. Where the two
    sides agree in their lengths but not in what ComfyUI joins or schedules them by, the
    Worker still refuses, so auto takes Ulysses."""
    from dgx_monarch.actor.sampling import equalize_cond_lengths
    from dgx_monarch.adapters.base import UnsupportedModelError
    from dgx_monarch.adapters.flux_family import ChromaAdapter

    pixel, hook, control = torch.zeros(PIXEL), object(), object()
    early, late = {"start_percent": 0.0, "end_percent": 0.5}, {"start_percent": 0.5, "end_percent": 1.0}
    for on_pos, on_neg in ((({}, {}),) * 2, (({"hooks": hook},) * 2,) * 2,
                           (({"control": control},) * 2,) * 2, ((early, late),) * 2):
        for order in (1, -1):
            positive = [_entry(77, **on_pos[0]), _entry(84, **on_pos[1])]
            negative = [_entry(77, **on_neg[0]), _entry(84, **on_neg[1])][::order]
            out = equalize_cond_lengths(ChromaAdapter(), positive, negative, pixel)
            assert out[0] is positive and out[1] is negative
            assert _radiance_route(monkeypatch, tmp_path, positive, negative)[0] == "cfg2"
    for on_pos, on_neg in ((({"hooks": hook},) * 2, ({}, {})), (({"hooks": hook},) * 2, ({"hooks": object()},) * 2),
                           ((early, late), (late, early)), ((early, late), ({}, {})),
                           (({"control": control},) * 2, ({}, {})),
                           (({"reference_latents": [pixel]}, {}), ({}, {"reference_latents": [pixel]})),
                           (({"gligen": ("position", hook, [])},) * 2,) * 2):
        positive = [_entry(77, **on_pos[0]), _entry(84, **on_pos[1])]
        negative = [_entry(77, **on_neg[0]), _entry(84, **on_neg[1])]
        with pytest.raises(UnsupportedModelError, match="pixel-space cfg-parallel"):
            equalize_cond_lengths(ChromaAdapter(), positive, negative, pixel)
        route, reason = _radiance_route(monkeypatch, tmp_path, positive, negative)
        assert route == "uly2" and "pixel-space" in reason, (on_pos, on_neg)


class _Regular:
    """comfy.conds.CONDRegular as the fold rule calls it: it concatenates at equal shape."""

    def __init__(self, cond):
        self.cond = cond

    def process_cond(self, batch_size, **_kwargs):
        return self

    def can_concat(self, other):
        return self.cond.shape == other.cond.shape


def _comfy_cond(entry):
    """One entry as comfy's cond batch holds it for Chroma: its extras, and the model
    conds Flux's and Chroma's ``extra_conds`` publish (a text keep-mask is not one)."""
    tensor, extras = entry
    return {**extras, "cross_attn": tensor,
            "model_conds": {"c_crossattn": _Regular(tensor), "guidance": _Regular(torch.zeros(1))}}


def test_radiance_keeps_cfg2_for_a_masked_pair_that_runs_there(monkeypatch, tmp_path):
    """A pair in which an entry ships its own keep-mask the Worker's equalizer
    leaves unpadded, and comfy concatenates no conds of different rows, so the
    per-cond dispatch runs each side on its own cfg rank: cfg2 runs it. Where the
    single-entry pair tag cannot read such a pair (two entries, or a ControlNet),
    auto keeps cfg2 for it, as before; where it reads one plain entry a side, its
    answer stands, as before."""
    from dgx_monarch.actor.sampling import equalize_cond_lengths
    from dgx_monarch.adapters.cfg_dispatch import conds_fold
    from dgx_monarch.adapters.cfg_parallel import cfg_dispatches_per_cond
    from dgx_monarch.adapters.flux_family import ChromaAdapter

    adapter, pixel = ChromaAdapter(), torch.zeros(PIXEL)
    assert not cfg_dispatches_per_cond(adapter)  # the Worker runs the equalizer on the pair
    control = object()
    two_entries = ([_entry(77, attention_mask=_mask(77)), _entry(84, attention_mask=_mask(84))],
                   [_entry(77, attention_mask=_mask(77))])
    controlled = ([_entry(77, attention_mask=_mask(77), control=control)],
                  [_entry(84, attention_mask=_mask(84), control=control)])
    for positive, negative in (two_entries, controlled):
        route, reason = _radiance_route(monkeypatch, tmp_path, positive, negative)
        assert route == "cfg2", reason
        out = equalize_cond_lengths(adapter, positive, negative, pixel)
        assert out[0] is positive and out[1] is negative
        conds = [[_comfy_cond(entry) for entry in positive],
                 [_comfy_cond(entry) for entry in negative]]
        assert conds_fold(conds, pixel, getattr(adapter, "cfg_batch_constant", None)) is False
    # One masked entry a side: the pair tag reads it as differing, and that answer stands.
    single = ([_entry(77, attention_mask=_mask(77))], [_entry(84, attention_mask=_mask(84))])
    assert _radiance_tag(*single)[0] is True
    assert _radiance_route(monkeypatch, tmp_path, *single)[0] == "uly2"


def test_the_driver_and_the_worker_agree_on_which_pairs_pad_and_refuse():
    """auto_streams.cfg_pair_refused predicts what the Worker's equalizer does with
    a pair. Both run over one grid: rows equal and not, one and two entries a side,
    an image-only negative, keep-masks of ones, with gaps or set to None on no, some
    or every entry, a shared ControlNet or hook group on every entry or an area or a
    step window on the first, for every padding rule, on a pixel-space and a latent
    grid, as a KSampler's pair, a CFG guider's and a dual-model guider's (which the
    Worker never equalizes: actor/sample_protocol.py pads only the first two).

    a. Every pair the equalizer refuses is refused.
    b. Where the single-entry pair tag cannot read the pair, the driver answers as
       the equalizer does.
    c. Where it reads the pair, the driver keeps that tag's answer, as before. That
       answer is stricter than the equalizer on a masked pair of different rows, which
       the equalizer leaves unpadded and cfg2 runs; skipping cfg2 there costs speed,
       never fidelity, and moving those renders to cfg2 would change a route that
       runs. This is the one place the two may differ."""
    import itertools

    from dgx_monarch.actor.sampling import equalize_cond_lengths
    from dgx_monarch.adapters import cfg_cond_padding_for, cfg_dispatch
    from dgx_monarch.adapters.base import UnsupportedModelError
    from dgx_monarch.adapters.cfg_parallel import pixel_space_pad_refused
    from dgx_monarch.adapters.flux_family import ChromaAdapter
    from dgx_monarch.cfg_pair import text_rows_differ, text_rows_equal

    assert cfg_cond_padding_for("chroma") == ChromaAdapter.cfg_cond_padding == "pad+mask"
    adapters = [ChromaAdapter(), *(SimpleNamespace(family="toy", cfg_cond_padding=rule)
                                   for rule in ("none", "pad"))]
    masks = {"ones": _mask,
             "gaps": lambda rows: torch.cat([_mask(rows - 2), 0 * _mask(2)], dim=1),
             "unset": lambda _rows: None}
    shared = {"control": object(), "hooks": object()}
    first = {"area": {"area": (8, 8, 0, 0), "strength": 1.0},
             "window": {"start_percent": 0.0, "end_percent": 0.5}}

    def side(rows_list, mask, first_only, extra):
        out = []
        for index, rows in enumerate(rows_list):
            if rows is None:
                out.append([None, {}])
                continue
            extras = {extra: shared[extra]} if extra in shared else {}
            if extra in first and index == 0:
                extras.update(first[extra])
            if mask is not None and not (first_only and index):
                extras["attention_mask"] = masks[mask](rows)
            out.append([torch.zeros(1, rows, 8), extras])
        return out

    placements = [(None, None), *itertools.product(masks, ("both", "positive", "negative"))]
    seen, stricter = set(), []
    for pos_rows, neg_rows, (mask, where), extra in itertools.product(
            ((7,), (9,), (7, 7), (7, 9)), ((7,), (5,), (7, 9), (None,)), placements,
            (None, "control", "hooks", "area", "window")):
        positive = side(pos_rows, mask if where in ("both", "positive") else None,
                        where == "positive", extra)
        negative = side(neg_rows, mask if where in ("both", "negative") else None, False,
                        extra if extra in shared else None)
        masked = any(entry[1].get("attention_mask") is not None for entry in [*positive, *negative])
        for kind, adapter, shape in itertools.product(
                (None, "cfg", "dual_model"), adapters, ((1, 3, 16, 16), (1, 16, 16, 16))):
            pair = {"positive": positive, "negative": negative}
            source = pair if kind is None else {"kind": kind, "cfg": 4.0, **pair}
            # The sampler nodes and the CFG guider tag the pair; the dual-model guider does not.
            differs = kind != "dual_model" and text_rows_differ(positive, negative)
            reads = kind != "dual_model" and (differs or text_rows_equal(positive, negative))
            entries = called_rows.called_rows(source, {}, 4.0)
            driver = auto_streams.cfg_pair_refused(adapter.cfg_cond_padding, shape, differs, entries)
            worker = False
            if kind != "dual_model":
                try:
                    equalize_cond_lengths(adapter, positive, negative, torch.zeros(shape))
                except UnsupportedModelError as exc:
                    assert "pixel-space cfg-parallel" in str(exc)
                    worker = True
            case = (kind, pos_rows, neg_rows, mask, where, extra, adapter.cfg_cond_padding, shape)
            assert driver or not worker, case                                        # a
            if not reads:
                assert driver == worker, case                                         # b
            else:
                assert driver == (differs and pixel_space_pad_refused(               # c
                    adapter.cfg_cond_padding, shape)), case
                if driver != worker:
                    stricter.append(case)
                    assert masked and not worker, case
            seen.add((driver, worker, reads, masked))
    cfg_dispatch.record_cfg_pair_lengths([])
    # Not vacuous: both refuse an unmasked pair the pair tag cannot read and one it
    # reads, both pass a masked pair it cannot read, and the one stricter case is met.
    assert {(True, True, False, False), (True, True, True, False),
            (False, False, False, True), (True, False, True, True)} <= seen
    assert stricter
    # A dual-model guider with no negative wired makes an image-only call on its second
    # model (actor/dual_model_cfg.py); the tag records it, and the Worker pads nothing.
    spec = {"kind": "dual_model", "cfg": 4.0, "positive": [_entry(7), _entry(9)], "negative": None}
    entries = called_rows.called_rows(spec, {}, 4.0)
    assert entries[-1] == (called_rows.UNCOND_MODEL, None, (), False)
    assert auto_streams.cfg_pair_refused("pad+mask", (1, 3, 16, 16), False, entries) is False


def test_the_header_heads_are_the_live_models_heads(tmp_path):
    """The heads the driver reads from a file are the counts the model built from it carries."""
    from safetensors.torch import save_file

    import test_flux_views_comfy_exactness as fv
    from dgx_monarch.adapters.ring_refusals import HEAD_ATTRIBUTES
    from real_comfy_helpers import real_comfy

    with real_comfy("header-heads", "comfy.ldm.flux.model", "comfy.sd") as (ops, model, sd):
        loaded, _context = fv._base_flux1(SimpleNamespace(ops=ops, model=model, sd=sd), "flux")
        path = tmp_path / "toy-flux.safetensors"
        save_file({k: v.contiguous() for k, v in loaded.diffusion_model.state_dict().items()},
                  str(path))
        live = {value for module in loaded.diffusion_model.modules()
                for name in HEAD_ATTRIBUTES
                if isinstance(value := getattr(module, name, None), int)
                and not isinstance(value, bool) and value > 0}
        auto_streams._heads_by_identity.cache_clear()
        assert set(auto_streams.header_heads(str(path))) == live == {fv.HEADS}


# Per family the readers name: the ComfyUI class its files load as, the unet_config
# comfy's detection reads from a released header (blocks cut to one), the heads that
# config builds, and the metadata a file of it carries where the class needs it.
_FLUX = {"axes_dim": [16, 56, 56], "num_heads": 24, "mlp_ratio": 4.0, "theta": 10000,
         "qkv_bias": True, "txt_ids_dims": [], "hidden_size": 3072, "patch_size": 2,
         "depth": 1, "depth_single_blocks": 1}
_WAN = {"image_model": "wan2.1", "dim": 5120, "out_dim": 16, "num_heads": 40, "ffn_dim": 13824,
        "num_layers": 1, "patch_size": (1, 2, 2), "freq_dim": 256, "window_size": (-1, -1),
        "qk_norm": True, "cross_attn_norm": True, "eps": 1e-06, "in_dim": 16,
        "model_type": "t2v"}
RELEASED_CLASSES = {
    "flux": ("Flux", {**_FLUX, "image_model": "flux", "out_channels": 16, "in_channels": 16,
                      "context_in_dim": 4096, "vec_in_dim": 768, "guidance_embed": True}, (24,)),
    "longcat": ("LongCatImage", {**_FLUX, "image_model": "flux", "out_channels": 16,
                                 "in_channels": 16, "txt_ids_dims": [1, 2],
                                 "context_in_dim": 3584, "vec_in_dim": None,
                                 "guidance_embed": False}, (24,)),
    "chroma": ("Chroma", {**_FLUX, "image_model": "chroma", "out_channels": 64,
                          "in_channels": 64, "context_in_dim": 4096, "vec_in_dim": None,
                          "in_dim": 64, "out_dim": 3072, "hidden_dim": 5120, "n_layers": 5},
               (24,)),
    "flux2": ("Flux2", {"image_model": "flux2", "axes_dim": [32, 32, 32, 32], "num_heads": 32,
                        "mlp_ratio": 3.0, "theta": 2000, "out_channels": 128,
                        "global_modulation": True, "mlp_silu_act": True, "qkv_bias": False,
                        "ops_bias": False, "txt_ids_dims": [3], "in_channels": 128,
                        "hidden_size": 4096, "context_in_dim": 12288, "patch_size": 1,
                        "vec_in_dim": None, "depth": 1, "depth_single_blocks": 1,
                        "guidance_embed": False}, (32,)),
    "flux3": ("Flux3", {"image_model": "flux3", "hidden_size": 3072, "num_heads": 24,
                        "fused_qkv": False, "flow_map": False, "depth": 1,
                        "depth_single_blocks": 1}, (24,)),
    "ernie": ("ErnieImage", {"image_model": "ernie"}, (32,)),
    "moss_image": ("MOSSImage", {"image_model": "moss_image", "dim": 3072, "ffn_dim": 8192,
                                 "num_heads": 24, "num_layers": 1, "fused_qkv": True}, (24,)),
    "lens": ("Lens", {"image_model": "lens", "in_channels": 128, "out_channels": 32,
                      "num_layers": 1, "num_attention_heads": 24, "enc_hidden_dim": 2880,
                      "multi_layer_encoder_feature": True, "selected_layer_index": (0, 1, 2, 3)},
             (24,)),
    "mage_flow": ("MageFlow", {"image_model": "mage_flow", "in_channels": 128, "num_layers": 1},
                  (24,)),
    "krea2": ("Krea2", {"image_model": "krea2", "features": 6144, "channels": 16, "patch": 2,
                        "layers": 1, "heads": 48, "kvheads": 12, "txtlayers": 12,
                        "txtdim": 2560, "num_heads": -1, "num_head_channels": 64}, (20, 48)),
    "qwen_image": ("QwenImage", {"image_model": "qwen_image", "in_channels": 64,
                                 "num_layers": 1}, (24,)),
    "kandinsky5": ("Kandinsky5", {"image_model": "kandinsky5", "model_dim": 1792,
                                  "axes_dims": (16, 24, 24), "time_dim": 512, "ff_dim": 7168,
                                  "visual_embed_dim": 132, "num_text_blocks": 1,
                                  "num_visual_blocks": 1}, (28,)),
    "anima": ("Anima", {"image_model": "anima", "max_img_h": 240, "max_img_w": 240,
                        "max_frames": 128, "in_channels": 16, "out_channels": 16,
                        "patch_spatial": 2, "patch_temporal": 1, "model_channels": 2048,
                        "concat_padding_mask": True, "crossattn_emb_channels": 1024,
                        "pos_emb_cls": "rope3d", "pos_emb_learnable": True,
                        "pos_emb_interpolation": "crop", "min_fps": 1, "max_fps": 30,
                        "use_adaln_lora": True, "adaln_lora_dim": 256, "num_blocks": 1,
                        "num_heads": 16, "extra_per_block_abs_pos_emb": False,
                        "rope_h_extrapolation_ratio": 4.0, "rope_w_extrapolation_ratio": 4.0,
                        "rope_t_extrapolation_ratio": 1.0}, (16,)),
    "cogvideo": ("CogVideoX_T2V", {"image_model": "cogvideox", "num_attention_heads": 48,
                                   "attention_head_dim": 64, "time_embed_dim": 512,
                                   "num_layers": 1, "patch_size": 2, "patch_size_t": 2,
                                   "in_channels": 16, "text_embed_dim": 4096,
                                   "use_learned_positional_embeddings": False,
                                   "use_rotary_positional_embeddings": True}, (48,)),
    "wan": ("WAN21_T2V", _WAN, (40,)),
    "minimax_h3_image": ("MiniMaxH3Image", {
        "image_model": "minimax_h3_image", "num_layers": 1, "token_refiner_num_layers": 1,
        "hidden_size": 5376, "latents_dim": 24, "attention_head_dim": 128,
        "num_attention_heads": 56, "ffn_hidden_size": 14336, "text_dim": 5120,
        "adaln_curve_grid": 1025, "time_embed_dim": 8, "rope_inv_freq_len": 16,
        "gate_compress": False}, (56,)),
}


def _released_header(path, state, metadata):
    """A safetensors header of these shapes and no tensor bytes: the reader reads no more."""
    import json
    import struct

    header: dict = {"__metadata__": metadata} if metadata else {}
    offset = 0
    for key, tensor in state.items():
        size = 2 * tensor.numel()
        header[key] = {"dtype": "BF16", "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


@pytest.mark.parametrize("family", sorted(RELEASED_CLASSES))
def test_the_header_read_builds_every_readers_released_class(monkeypatch, tmp_path, family):
    """The fold reads the heads from the class comfy's detection names for the header,
    built on meta with the file's metadata, as comfy's loader builds it. MiniMax-H3-Image's
    class takes its PDD grid from that metadata and builds nothing without it, and the
    read says so once per file."""
    import json

    from comfy_version_helpers import fail_if_supported
    from dgx_monarch.adapters import stream_rows
    from real_comfy_helpers import real_comfy

    assert set(RELEASED_CLASSES) == set(stream_rows.READERS)
    name, config, heads = RELEASED_CLASSES[family]
    with real_comfy(f"released-{family}", "comfy.supported_models") as (_ops, supported):
        model_class = getattr(supported, name, None)
        if model_class is None:
            fail_if_supported(supported, f"comfy.supported_models.{name}")
        metadata = ({"config": json.dumps({"transformer": {
            "pdd_steps": hi.PDD_STEPS, "pdd_sigmas": hi.GRID}})}
            if family == "minimax_h3_image" else None)
        with torch.device("meta"):
            built = model_class({**config, **json.loads(metadata["config"])["transformer"]}
                                if metadata else dict(config)).get_model(
                {}, "", device=torch.device("meta")).diffusion_model
        path = tmp_path / f"{family}.safetensors"
        _released_header(path, built.state_dict(), metadata)
        auto_streams._heads_by_identity.cache_clear()
        assert auto_streams.header_heads(str(path)) == heads
        if metadata:  # without the file's metadata the class does not build
            _released_header(path, built.state_dict(), None)
            auto_streams._heads_by_identity.cache_clear()
            said = []
            monkeypatch.setattr(auto_streams.log, "warning", lambda *line: said.append(line))
            assert auto_streams.header_heads(str(path)) == auto_streams.header_heads(str(path)) == ()
            assert len(said) == 1 and said[0][1] == path.name and said[0][2] == "MiniMaxH3Image"
            return
        # A legacy scaled-fp8 file (ComfyUI's older layout: a scaled_fp8 marker and each
        # layer's scale_weight and scale_input): the loader reads each input scale's
        # value, which a header read has not. The heads and the readers' unet_config
        # need none, so such a file folds as the plain one does.
        legacy = dict(built.state_dict())
        legacy["scaled_fp8"] = torch.empty(2, device="meta")
        for key in [key for key in legacy if key.endswith(".weight") and legacy[key].dim() == 2]:
            stem = key[:-len(".weight")]
            legacy[f"{stem}.scale_weight"] = torch.empty(1, device="meta")
            legacy[f"{stem}.scale_input"] = torch.empty(1, device="meta")
        old = tmp_path / f"{family}-legacy.safetensors"
        _released_header(old, legacy, None)
        auto_streams._heads_by_identity.cache_clear()
        assert auto_streams.header_heads(str(old)) == heads
        assert stream_rows.unet_config(str(old)) == stream_rows.unet_config(str(path)) != {}


@pytest.mark.parametrize("check", ["price", "latent", "refusal"])
def test_legacy_scaled_fp8_keeps_the_stock_render_estimate(monkeypatch, tmp_path, check):
    """A header has no input scale values. Stock can still name and price the model."""
    from dgx_monarch import latent_scale
    from dgx_monarch import render_memory_price as price
    from real_comfy_helpers import real_comfy

    with real_comfy("legacy-price", "comfy.supported_models") as (_, supported):
        with torch.device("meta"):
            model = supported.WAN21_T2V(dict(_WAN)).get_model({}, "", device=torch.device("meta"))
            state = dict(model.diffusion_model.state_dict())
            layer = next(k.removesuffix(".weight") for k, value in state.items()
                         if k.endswith(".weight") and value.ndim == 2)
            state["scaled_fp8"] = torch.empty(2)
            state[f"{layer}.scale_weight"] = torch.empty(1)
            state[f"{layer}.scale_input"] = torch.empty(1)
        path = tmp_path / "legacy.safetensors"
        _released_header(path, state, {"format": "pt"})
        samples = torch.zeros(1, 4, 8, 12)
        shape = (1, 16, 1, 16, 24)
        if check == "latent":
            assert latent_scale.comfy_spatial_downscale(str(path)) == 8
            assert latent_scale.rendered_latent_shape(str(path), samples, spatial=16) == shape
        elif check == "price":
            found = price.comfy_render_memory_bound(str(path), shape)
            assert found is not None
            bound, detail = found
            assert bound > 1
            assert detail["config"] == "WAN21_T2V"
            assert detail["area"] == 16 * 24
        else:
            monkeypatch.setattr(price, "gpu_is_integrated", lambda: True)
            monkeypatch.setattr(price, "mem_available_bytes", lambda: 1)
            monkeypatch.setattr(price, "_floors_bytes", lambda: 0)
            monkeypatch.delenv(price.ACTIVATION_PREFLIGHT_DISABLE_ENV, raising=False)
            with pytest.raises(price.RenderMemoryPriceError, match="render memory preflight"):
                price.preflight_render_memory(str(path), path.name, shape)



# The model base each family in stream_rows.MASK_NEVER_READ loads through.
MASK_FREE_BASES = {"ernie": "ErnieImage", "flux3": "Flux3", "moss_image": "MOSSImage",
                   "minimax_h3_image": "MiniMaxH3Image", "krea2": "Krea2",
                   "cogvideo": "CogVideoX", "wan": "WAN21", "anima": "Anima"}


def test_the_bases_said_to_drop_a_text_mask_never_read_one():
    """Most text encoders ship a keep-mask with every prompt. For these families
    the reader lets it pass because their model base never names it: no
    extra_conds on the class's path, BaseModel's included, reads the key, so it
    neither adds a row nor reaches the forward (real ComfyUI)."""
    import inspect

    from comfy_version_helpers import fail_if_supported
    from dgx_monarch.adapters import stream_rows
    from real_comfy_helpers import real_comfy

    assert set(MASK_FREE_BASES) == stream_rows.MASK_NEVER_READ
    assert stream_rows.MASK_UNREAD_BY_FORWARD == {"kandinsky5"}
    with real_comfy("mask-free-bases", "comfy.model_base", "comfy.ldm.kandinsky5.model") as (
            _ops, model_base, k5):
        for family, name in MASK_FREE_BASES.items():
            klass = getattr(model_base, name, None)
            if klass is None:
                fail_if_supported(model_base, f"comfy.model_base.{name}")
            for owner in klass.__mro__:
                method = vars(owner).get("extra_conds")
                if method is not None:
                    assert '"attention_mask"' not in inspect.getsource(method), (family, owner)
        # Kandinsky 5's base hands the mask on; no forward of its model reads it.
        assert "attention_mask" not in inspect.getsource(k5)


def test_a_mask_of_ones_is_tagged_and_passes_where_it_adds_no_row():
    from dgx_monarch.adapters import stream_rows

    ones = called_rows.called_rows(
        {"positive": [_entry(7, attention_mask=torch.ones(1, 7))]}, {}, 1.0)[0]
    gaps = called_rows.called_rows(
        {"positive": [_entry(7, attention_mask=torch.tensor([[1, 1, 0]]))]}, {}, 1.0)[0]
    assert stream_rows.MASK_ALL_ONES in dict(ones[2])
    assert stream_rows.MASK_ALL_ONES not in dict(gaps[2])
    flux = {"patch_size": 2}
    shape = (1, 16, 128, 128)
    for entry, counted in ((ones, True), (gaps, False)):
        extras = stream_rows.normalized_extras("flux", dict(entry[2]))
        assert (stream_rows.READERS["flux"](flux, shape, 7, extras) is not None) is counted
    # A family whose base never reads the mask counts the call either way.
    assert stream_rows.normalized_extras("ernie", dict(gaps[2])) == {}


def test_a_views_or_refused_pair_keeps_its_route():
    """Auto refuses a views render that would keep ring (flux_views), and a pair the
    sequence forward refuses keeps the answer it has; the fold changes neither."""
    for tag in ("views", "sequence_refused"):
        decision = None
        try:
            decision = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=1,
                                            stream_rows=(7,), header_heads=(24,), **{tag: True})
        except Exception as exc:  # the views refusal stands as today
            assert tag == "views", exc
        if decision is not None:
            assert decision.topology.describe() != "uly4", tag


def test_the_tag_reaches_the_fold_through_the_latent(monkeypatch, tmp_path):
    """Every site resolves through _resolve_topology_for_latent, which reads the tag."""
    latent = _tagged(torch.randn(1, 16, 128, 128), 77)
    _resolve(monkeypatch, tmp_path, latent, "flux")  # installs the stand-ins
    model = ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=4), topology_preset="auto",
                      attention="TORCH_FLASH", sync_ulysses=True,
                      worker_args={family_select.WORKER_ARG_KEY: "flux"}),
        unet_name="model.safetensors", options={})
    topo, _sage, reason = common._resolve_topology_for_latent(model, latent, 1.0, 4)
    assert topo.describe() == "uly4" and "77 rows" in reason
    untagged = {"samples": latent["samples"]}
    assert common._resolve_topology_for_latent(model, untagged, 1.0, 4)[0].describe() == "uly2+ring2"


# ---- a ring_pad waiver neither holds the render on the ring nor is spent on uly4

UNET = "model.safetensors"
RING_KIND = "waive-known-wrong:ring-pad"
RING_ROUTE = {"ulysses": 2, "ring": 2, "cfg": 1, "dp": 1, "fsdp": False}


@pytest.fixture
def waiver_rig(tmp_path, monkeypatch):
    """A checkpoint, a consent store and a ledger, as tests/test_accuracy_waivers.py's rig."""
    from dgx_monarch import accuracy_waiver, consent_pending, consent_store
    from dgx_monarch.gate_ledger import GateLedger
    from dgx_monarch.nodes import consent_routes, consent_waiver

    checkpoint = tmp_path / UNET
    checkpoint.write_bytes(b"weights" * 64)
    output = tmp_path / "output"
    output.mkdir()
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = (  # type: ignore[attr-defined]
        lambda _kind, name: str(checkpoint) if name == UNET else None)
    folder_paths.get_output_directory = lambda: str(output)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(tmp_path / "memo.json"))
    monkeypatch.setattr(consent_routes, "_RATE",
                        {"tokens": float(consent_routes.RATE_LIMIT_N), "t": 0.0})
    for spec in consent_pending.KIND_SPECS.values():
        monkeypatch.delenv(spec.env_var, raising=False)
    monkeypatch.delenv(consent_pending.AUTO_RESCUE_ENV, raising=False)
    consent_pending.clear_all()
    accuracy_waiver.clear()
    consent_waiver.reset_pending_audit()
    monkeypatch.setattr(consent_waiver, "_gate_ceremony_active", lambda: False)
    yield SimpleNamespace(checkpoint=str(checkpoint), ledger=GateLedger(str(output)))
    consent_pending.clear_all()
    accuracy_waiver.clear()
    consent_waiver.reset_pending_audit()


def _grant_the_ring_route(rig):
    """The memo an owner granted for this render's ring route before the fold: card, click."""
    from dgx_monarch import accuracy_waiver, consent_pending
    from dgx_monarch.nodes import consent_routes
    from dgx_monarch.nodes.consent_rescue import artifacts_digest, combo_identity

    combo, artifacts = combo_identity(UNET, {}, rig.checkpoint)
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind=RING_KIND, path=rig.checkpoint, combo_key=combo,
        memo_context=accuracy_waiver.waiver_context(combo_key=combo, topology=RING_ROUTE,
                                                    world=4),
        artifacts=artifacts_digest(artifacts), unet_name=UNET, target_guard="ring_pad",
        loras=0))
    assert card is not None
    status, payload = consent_routes.handle_action(
        {"action": "accept", "key": card["key"], "id": card["id"]})
    assert status == 200 and payload["ok"], payload


def _render(monkeypatch, tmp_path, batch, render_id, heads=(24,)):
    """Resolve auto, stamp the dispatch as render_submit does, run the pad guard on
    every rank as the sharded forward does, and fold the ranks' results."""
    from dgx_monarch import accuracy_waiver
    from dgx_monarch.adapters.base import assert_ulysses_only_padding
    from dgx_monarch.nodes import consent_waiver

    latent = _tagged(torch.randn(batch, 16, 128, 128), 77)  # 4096 + 77 rows pad at 4
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, latent, "flux", own_paths=True,
                                   heads=heads)
    model = SimpleNamespace(unet_name=UNET, options={}, loras=(),
                            mesh=SimpleNamespace(worker_args={}, attention="TORCH_FLASH"))
    request = {"model": {"unet_name": UNET, "options": {}, "loras": []},
               "_dgxm_render_id": render_id}
    consent_waiver.stamp_request(request, model, topo, 4, render_id)
    ranks = []
    for _rank in range(4):
        accuracy_waiver.activate(request)
        accuracy_waiver.bind_model(UNET, {}, [], consent_waiver.topology_wire(topo), 4,
                                   dispatch=True)
        assert_ulysses_only_padding(topo.ring, -(4096 + 77) % 4)
        ranks.append({"waived": accuracy_waiver.stamps()})
    out = consent_waiver.stamp_result({"samples": None}, ranks)
    consent_waiver.retire_audit(render_id)
    return topo, reason, request, out


@pytest.mark.parametrize("grant", ["memo", "environment"])
@pytest.mark.parametrize("batch", [1, 3, 5, 7])  # every batch two dp ranks cannot split
def test_a_ring_pad_waiver_neither_keeps_the_ring_nor_is_spent(
        waiver_rig, monkeypatch, tmp_path, batch, grant):
    """The fold reads no waiver: a render that ran on the ring under one now runs
    uly4, which leaves the pad rows out exactly, and spends nothing. A render auto
    keeps on the ring, or this one with the fold off, spends the waiver and writes
    its row."""
    from dgx_monarch import accuracy_waiver, consent_pending, topology

    if grant == "memo":
        _grant_the_ring_route(waiver_rig)
    else:
        monkeypatch.setenv("DGXM_WAIVE_KNOWN_WRONG", "ring_pad")

    def uses():
        return [row for row in waiver_rig.ledger.entries() if row.get("action") == "use"]

    topo, reason, request, out = _render(monkeypatch, tmp_path, batch, "r-uly4")
    assert topo.describe() == "uly4" and "folded into ulysses4, not ring" in reason
    # A memo is scoped to the ring route's topology, so it rides no uly4 dispatch; an
    # environment grant rides every dispatch, and no guard on uly4 spends it.
    assert (accuracy_waiver.REQUEST_KEY in request) is (grant == "environment")
    assert accuracy_waiver.STAMPED_RESULT_KEY not in out
    assert uses() == [] and consent_pending.pending_cards() == []

    # What the waiver still covers: a render auto keeps on the ring, here heads that
    # do not split four ways, and the same render with the fold off. Each spends it,
    # and the spend is seen where it happens. No preset names uly2+ring2.
    kept = _render(monkeypatch, tmp_path, batch, "r-kept", heads=(18,))
    monkeypatch.setattr(topology, "exact_ulysses_fold", lambda *_args: None)
    fold_off = _render(monkeypatch, tmp_path, batch, "r-ring")
    for topo, _reason, request, out in (kept, fold_off):
        assert topo.describe() == "uly2+ring2" and accuracy_waiver.REQUEST_KEY in request
        assert [entry["guard"] for entry in out[accuracy_waiver.STAMPED_RESULT_KEY]] == [
            "ring_pad"]
    assert [(row["target_guard"], row["run_id"]) for row in uses()] == [
        ("ring_pad", "r-kept"), ("ring_pad", "r-ring")]
    assert consent_pending.pending_cards() == []
    with pytest.raises(ValueError, match="unknown topology preset"):
        topology.topology_from_preset("uly2+ring2", 4)


def _write_fake_heads_rig(monkeypatch, tmp_path, mapping):
    """Install fake folder_paths + loader_config returning actual head_counts from each file's text."""
    from dgx_monarch import render_memory_price

    auto_streams._heads_by_identity.cache_clear()
    files = {}
    for name, count in mapping.items():
        path = tmp_path / name
        if count is None:
            path.write_text("unreadable", encoding="utf-8")
        else:
            path.write_text(str(count), encoding="utf-8")
        files[name] = path

    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_full_path = lambda kind, name: (
        str(files[name]) if kind == "diffusion_models" and name in files else None
    )
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    def fake_loader_config(path):
        raw = (tmp_path / str(path).rsplit("/", 1)[-1]).read_text(encoding="utf-8").strip()
        if raw == "unreadable":
            return None, {}
        counts = tuple(int(part) for part in raw.split(","))

        class _Cfg:
            def get_model(self, _sd, _prefix, device=None):
                return SimpleNamespace(diffusion_model=_Heads(*counts))

        return _Cfg(), {}

    monkeypatch.setattr(render_memory_price, "loader_config", fake_loader_config)
    return files


@pytest.mark.parametrize("preset,world", [("uly4", 4), ("uly8", 8)])
@pytest.mark.parametrize("negative_mode", ["wired", "empty", "absent"])
def test_explicit_uly4_and_uly8_dual_model_refuses_indivisible_heads_before_gate_and_load(
        monkeypatch, tmp_path, preset, world, negative_mode):
    """Explicit uly4/uly8 dual-model renders check both headers before Gate or either load."""
    from dgx_monarch.adapters.base import UnsupportedModelError
    from dgx_monarch.nodes import model_patch_preflight
    from dgx_monarch.refusal import parse_refusal_tag

    _write_fake_heads_rig(monkeypatch, tmp_path, {
        "cond48.safetensors": 48,
        "uncond30.safetensors": 30,
        "cond30.safetensors": 30,
        "uncond48.safetensors": 48,
        "twin48.safetensors": 48,
        "unreadable.safetensors": None,
    })

    def _guider():
        spec = {"kind": "dual_model", "positive": [[torch.zeros(1, 7, 16), {}]], "cfg": 5.0}
        if negative_mode == "wired":
            spec["negative"] = [[torch.zeros(1, 7, 16), {}]]
        elif negative_mode == "empty":
            spec["negative"] = []
        return spec

    def _model(name, *, tp=preset, w=world):
        return ModelSpec(
            mesh=MeshSpec(handle=SimpleNamespace(world=w), topology_preset=tp,
                          attention="TORCH_FLASH", sync_ulysses=True, worker_args={}),
            unet_name=name, options={})

    def _req(uncond_name):
        return {"kind": "guider", "guider": _guider(), "uncond_model": {"unet_name": uncond_name}}

    gate_calls: list[str] = []
    submit_calls: list[str] = []
    monkeypatch.setattr(common, "_maybe_auto_gate", lambda *a, **k: gate_calls.append("gate"))
    monkeypatch.setattr(common, "submit_render", lambda *a, **k: submit_calls.append("submit"))
    monkeypatch.setattr(common, "_bind_packed_render_model", lambda m, lat, c: (m, None))
    monkeypatch.setattr(common, "_restore_requested_levers", lambda *a, **k: None)
    monkeypatch.setattr(render_preflight, "activation_footprint_preflight_for_request", lambda *a, **k: None)

    latent = {"samples": torch.zeros(1, 16, 8, 8)}

    # 48 + 30 heads: refused before Gate and before submit/load; offers uly2 and single.
    with pytest.raises(UnsupportedModelError) as exc:
        common.run_render(_model("cond48.safetensors"), _req("uncond30.safetensors"), latent, 5.0, 4)
    msg = str(exc.value)
    assert parse_refusal_tag(msg).refusal_class.value == "P"
    assert "uncond30.safetensors" in msg and "30 attention heads" in msg
    assert "uly2" in msg and "topology 'single'" in msg
    assert gate_calls == [] and submit_calls == []

    # Reversed roles (30 + 48): refused before Gate and load, naming conditional model.
    with pytest.raises(UnsupportedModelError) as rev_exc:
        common.run_render(_model("cond30.safetensors"), _req("uncond48.safetensors"), latent, 5.0, 4)
    rev_msg = str(rev_exc.value)
    assert parse_refusal_tag(rev_msg).refusal_class.value == "P"
    assert "cond30.safetensors" in rev_msg and "uly2" in rev_msg and "topology 'single'" in rev_msg
    assert gate_calls == [] and submit_calls == []

    # Incompatible cond (30) + unreadable uncond: unknown never proves fit, so no uly2 promise.
    with pytest.raises(UnsupportedModelError) as unk_exc:
        common.run_render(_model("cond30.safetensors"), _req("unreadable.safetensors"), latent, 5.0, 4)
    unk_msg = str(unk_exc.value)
    assert parse_refusal_tag(unk_msg).refusal_class.value == "P"
    assert "topology 'single'" in unk_msg and "uly2" not in unk_msg

    # Compatible cond (48) + unreadable uncond: driver does not falsely refuse (Worker enforces).
    topo = Topology(ulysses=world, world=world)
    auto_streams.preflight_explicit_ulysses_dual_heads(
        _model("cond48.safetensors"), topo, _req("unreadable.safetensors"))

    # Compatible twins (48 + 48): admitted on both uly4 and uly8.
    auto_streams.preflight_explicit_ulysses_dual_heads(
        _model("cond48.safetensors"), topo, _req("twin48.safetensors"))
    model_patch_preflight.preflight_model_patches(
        _model("cond48.safetensors"), topo, _req("twin48.safetensors"))

    # Single and uly2 controls: 48 + 30 admitted without refusal.
    auto_streams.preflight_explicit_ulysses_dual_heads(
        _model("cond48.safetensors", tp="single", w=1), Topology(ulysses=1, world=1),
        _req("uncond30.safetensors"))
    auto_streams.preflight_explicit_ulysses_dual_heads(
        _model("cond48.safetensors", tp="uly2", w=2), Topology(ulysses=2, world=2),
        _req("uncond30.safetensors"))


def test_explicit_uly4_and_uly8_detect_replaced_second_file_and_preserve_auto_dual_exclusion(
        monkeypatch, tmp_path):
    """Replacing the second file invalidates header_heads cache; auto still excludes dual-model."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    files = _write_fake_heads_rig(monkeypatch, tmp_path, {
        "cond48.safetensors": 48,
        "second.safetensors": 48,
    })
    model = ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=4), topology_preset="uly4",
                      attention="TORCH_FLASH", sync_ulysses=True, worker_args={}),
        unet_name="cond48.safetensors", options={})
    request = {"uncond_model": {"unet_name": "second.safetensors"}}

    # Initial compatible twins pass and populate header_heads cache.
    for degree in (4, 8):
        auto_streams.preflight_explicit_ulysses_dual_heads(
            model, Topology(ulysses=degree, world=degree), request)

    # Atomically replace second.safetensors on disk with a 30-head file (new inode).
    replacement = tmp_path / "second.new"
    replacement.write_text("30", encoding="utf-8")
    replacement.replace(files["second.safetensors"])

    for degree in (4, 8):
        with pytest.raises(UnsupportedModelError, match="30 attention heads"):
            auto_streams.preflight_explicit_ulysses_dual_heads(
                model, Topology(ulysses=degree, world=degree), request)

    # Preserve auto dual-model exclusion across wired, empty, absent, and custom-uncond tags.
    for negative in ([[torch.zeros(1, 7, 16), {}]], [], None):
        source = {"kind": "dual_model", "positive": [[torch.zeros(1, 7, 16), {}]], "negative": negative}
        for latent in ({}, {render_preflight.CFG_KEEPS_UNCOND_METADATA_KEY: render_preflight.CUSTOM_UNCOND}):
            entries = called_rows.called_rows(source, latent, 1.0)
            assert entries is not None and auto_streams._dual_model(entries)
            tags = auto_streams.call_tags(str(files["cond48.safetensors"]), "flux", (1, 16, 128, 128),
                                          4, False, entries)
            assert "header_heads" not in tags and "stream_rows" not in tags


def test_loader_preflights_and_defers_dual_model_explicit_uly4_and_uly8(monkeypatch, tmp_path):
    """Explicit uly4/uly8 dual-model loaders refuse mismatch before spawn and defer eager loads."""
    import contextlib

    from dgx_monarch import mesh_setup
    from dgx_monarch.adapters.base import UnsupportedModelError
    from dgx_monarch.nodes import (
        abandoned_heal,
        consent_projection,
        loader_preflight,
        loaders,
    )

    _write_fake_heads_rig(monkeypatch, tmp_path, {
        "cond48.safetensors": 48,
        "cond15.safetensors": 15,
        "uncond30.safetensors": 30,
        "cond30.safetensors": 30,
        "unreadable.safetensors": None,
        "twin48.safetensors": 48,
    })

    calls: list[str] = []
    setups: list[str] = []

    class _Handle:
        def __init__(self, world):
            self.world = world
            self.setup_key = None

        def call_all(self, endpoint, *_a, **_k):
            calls.append(endpoint)
            return [{"host": "h", "transition": "load"}]

    monkeypatch.setattr(loaders, "ensure_live", lambda h, **_k: calls.append("ensure_live") or h)
    monkeypatch.setattr(abandoned_heal, "heal_before_eager_setup", lambda h, **_k: h)
    monkeypatch.setattr(loader_preflight, "preflight_upstream_gated_artifact", lambda *_a: None)
    monkeypatch.setattr(loader_preflight, "preflight_comfy_managed_topology", lambda *_a: None)
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", lambda *_a, **_k: None)
    monkeypatch.setattr(consent_projection, "restore_before_price", lambda *_a: None)
    monkeypatch.setattr(consent_projection, "project_for_loader", lambda *_a, **_k: None)
    monkeypatch.setattr(render_preflight, "preflight_sol_sequence_parallel", lambda *_a: None)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup",
                        lambda _h, topo, *_a: setups.append(topo.describe()))
    from dgx_monarch.nodes import render_session
    monkeypatch.setattr(render_session, "mutation_render_session",
                        lambda _h: contextlib.nullcontext())

    def _dual_graph(cond_name, uncond_name):
        return {
            "2": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": cond_name}},
            "3": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": uncond_name}},
            "4": {"class_type": "DGXMonarchDualModelGuider",
                  "inputs": {"model": ["2", 0], "model_negative": ["3", 0]}},
            "5": {"class_type": "DGXMonarchSamplerCustom", "inputs": {"guider": ["4", 0]}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}},
        }

    for preset, world in (("uly4", 4), ("uly8", 8)):
        mesh = MeshSpec(handle=_Handle(world), topology_preset=preset,
                        attention="TORCH_FLASH", sync_ulysses=True, worker_args={})
        # 48 cond + 30 uncond refuses at cond loader BEFORE ensure_live or eager load.
        calls.clear()
        with pytest.raises(UnsupportedModelError) as exc:
            loaders.DGXMonarchUNETLoader().load(
                mesh, "cond48.safetensors", unique_id="2",
                prompt=_dual_graph("cond48.safetensors", "uncond30.safetensors"))
        assert "uncond30.safetensors" in str(exc.value) and "uly2" in str(exc.value)
        assert calls == []

        # 30 cond + unreadable uncond refuses at cond loader without promising uly2.
        calls.clear()
        with pytest.raises(UnsupportedModelError) as unk:
            loaders.DGXMonarchUNETLoader().load(
                mesh, "cond30.safetensors", unique_id="2",
                prompt=_dual_graph("cond30.safetensors", "unreadable.safetensors"))
        assert "topology 'single'" in str(unk.value) and "uly2" not in str(unk.value)
        assert calls == []

        # 48 cond + unreadable uncond defers eager load (setup runs, neither checkpoint loads).
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", unique_id="2",
            prompt=_dual_graph("cond48.safetensors", "unreadable.safetensors"))
        loaders.DGXMonarchUncondUNETLoader().load(
            mesh, "unreadable.safetensors", unique_id="3",
            prompt=_dual_graph("cond48.safetensors", "unreadable.safetensors"))
        assert calls == ["ensure_live", "ensure_live"]
        assert setups == [preset, preset]

        # Promptless uncond loader with 30 heads refuses without promising uly2.
        calls.clear()
        with pytest.raises(UnsupportedModelError) as solo_u:
            loaders.DGXMonarchUncondUNETLoader().load(mesh, "uncond30.safetensors")
        assert "uncond30.safetensors" in str(solo_u.value) and "uly2" not in str(solo_u.value)
        assert calls == []

        # Literal-selected ComfySwitchNode feeding a dual guider preflights BOTH checkpoints and defers.
        switched_graph = {
            "2": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "cond48.safetensors"}},
            "2b": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "twin48.safetensors"}},
            "3": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": "uncond30.safetensors"}},
            "3b": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": "twin48.safetensors"}},
            "sw_c": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": True, "on_true": ["2", 0], "on_false": ["2b", 0]},
            },
            "sw_u": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": True, "on_true": ["3", 0], "on_false": ["3b", 0]},
            },
            "4": {"class_type": "DGXMonarchDualModelGuider",
                  "inputs": {"model": ["sw_c", 0], "model_negative": ["sw_u", 0]}},
            "5": {"class_type": "DGXMonarchSamplerCustom", "inputs": {"guider": ["4", 0]}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}},
        }
        calls.clear()
        with pytest.raises(UnsupportedModelError) as sw_exc:
            loaders.DGXMonarchUNETLoader().load(
                mesh, "cond48.safetensors", unique_id="2", prompt=switched_graph)
        assert "uncond30.safetensors" in str(sw_exc.value) and "uly2" in str(sw_exc.value)
        assert calls == []

        # Dynamic (linked) ComfySwitchNode choosing between distinct 48-head and 15-head loaders,
        # with 30-head uncond and 48-head loader also feeding another output: must NOT refuse
        # 48-head loader with a false uly2 recommendation (actual runtime pair may be 15+30);
        # instead defers eagerly both with unique_id and without unique_id.
        dyn_graph = {
            "2": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "cond48.safetensors"}},
            "2b": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "cond15.safetensors"}},
            "3": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": "uncond30.safetensors"}},
            "sw_c": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": ["99", 0], "on_true": ["2", 0], "on_false": ["2b", 0]},
            },
            "4": {"class_type": "DGXMonarchDualModelGuider",
                  "inputs": {"model": ["sw_c", 0], "model_negative": ["3", 0]}},
            "5": {"class_type": "DGXMonarchSamplerCustom", "inputs": {"guider": ["4", 0]}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}},
            "7": {"class_type": "DGXMonarchKSampler", "inputs": {"model": ["2", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0]}},
        }
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", unique_id="2", prompt=dyn_graph)
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", prompt=dyn_graph)
        assert calls == ["ensure_live", "ensure_live"] and setups == [preset, preset]

        # Downstream linked ComfySwitchNode choosing between a regular KSampler and a dual guider:
        # the dual guider is not provably live (sure=True excludes it), so the shared 48-head
        # loader must NOT refuse eagerly with uly2; it defers conservatively on both ID paths.
        downstream_sw_graph = {
            "2": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "cond48.safetensors"}},
            "3": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": "uncond30.safetensors"}},
            "4": {"class_type": "DGXMonarchDualModelGuider",
                  "inputs": {"model": ["2", 0], "model_negative": ["3", 0]}},
            "5": {"class_type": "DGXMonarchSamplerCustom", "inputs": {"guider": ["4", 0]}},
            "7": {"class_type": "DGXMonarchKSampler", "inputs": {"model": ["2", 0]}},
            "sw_out": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": ["99", 0], "on_true": ["7", 0], "on_false": ["5", 0]},
            },
            "8": {"class_type": "SaveImage", "inputs": {"images": ["sw_out", 0]}},
        }
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", unique_id="2", prompt=downstream_sw_graph)
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", prompt=downstream_sw_graph)
        assert calls == ["ensure_live", "ensure_live"] and setups == [preset, preset]

        # Two live loaders sharing cond48.safetensors: Loader A feeds a regular KSampler on
        # uly4/uly8 while Loader B feeds a dual guider with uncond30.safetensors on uly2.
        # Without unique_id, filename matching is ambiguous and must NOT refuse Loader A.
        shared_name_graph = {
            "2a": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "cond48.safetensors"}},
            "2b": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "cond48.safetensors"}},
            "3": {"class_type": "DGXMonarchUncondUNETLoader", "inputs": {"unet_name": "uncond30.safetensors"}},
            "4": {"class_type": "DGXMonarchDualModelGuider",
                  "inputs": {"model": ["2b", 0], "model_negative": ["3", 0]}},
            "5": {"class_type": "DGXMonarchSamplerCustom", "inputs": {"guider": ["4", 0]}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}},
            "7": {"class_type": "DGXMonarchKSampler", "inputs": {"model": ["2a", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0]}},
        }
        calls.clear()
        setups.clear()
        # Missing unique_id: ambiguous identity defers conservatively instead of false refusal.
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", prompt=shared_name_graph)
        assert calls == ["ensure_live"] and setups == [preset]
        # Explicit unique_id for Loader A: not wired to the dual guider, loads eagerly on uly4/uly8.
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", unique_id="2a", prompt=shared_name_graph)
        assert calls == ["ensure_live", "load_model"] and setups == [preset]
        # Explicit unique_id for Loader B on uly2: allowed without refusal.
        mesh_uly2 = MeshSpec(handle=_Handle(2), topology_preset="uly2",
                             attention="TORCH_FLASH", sync_ulysses=True, worker_args={})
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(
            mesh_uly2, "cond48.safetensors", unique_id="2b", prompt=shared_name_graph)
        assert calls == ["ensure_live", "load_model"] and setups == ["uly2"]
        # Explicit unique_id for Loader B on uly4/uly8: still refuses early with uly2 remedy.
        calls.clear()
        setups.clear()
        with pytest.raises(UnsupportedModelError, match="Use uly2"):
            loaders.DGXMonarchUNETLoader().load(
                mesh, "cond48.safetensors", unique_id="2b", prompt=shared_name_graph)
        assert not calls and not setups

        # A live same-slot loader with a linked unet_name also makes missing-ID matching ambiguous.
        linked_sibling_graph = {
            **shared_name_graph,
            "2a": {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": ["99", 0]}},
        }
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(
            mesh, "cond48.safetensors", prompt=linked_sibling_graph)
        assert calls == ["ensure_live"] and setups == [preset]

        # Promptless dual-capable cond loader (Ideogram4) defers eager load on uly4/uly8.
        from dgx_monarch.adapters import detect as detect_mod
        monkeypatch.setattr(detect_mod, "sniff_checkpoint", lambda _p: ("ideogram4", {}))
        calls.clear()
        setups.clear()
        loaders.DGXMonarchUNETLoader().load(mesh, "cond48.safetensors")
        assert calls == ["ensure_live"] and setups == [preset]
