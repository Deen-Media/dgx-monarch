"""Auto at four Sparks folds a padded render into uly4, not into a ring that refuses it.

A uly2 row at world 4 leaves two data-parallel ranks a batch of one or three
cannot split, and auto folds them into sequence parallelism. Ring needs no
head count but attends divisibility pad rows, so every family's sharded
forward refuses a padded ring call (class K, the ring_pad waiver); pure
Ulysses leaves them out exactly. ``topology_fold.padded_ulysses_fold`` takes
uly4 for a render whose sharded stream pads (adapters/stream_rows.py, read
from the calls the sampler tagged, nodes/called_rows.py) and whose file's
heads tile four (nodes/auto_streams.header_heads); every other render keeps
the route it has today. The fold reads no ring_pad waiver, so a render that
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

from dgx_monarch import family_select, topology_fold
from dgx_monarch.nodes import auto_streams, called_rows, common, render_preflight
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.topology import Topology, choose_auto_topology


def _fold(world=4, ulysses=2, dp=2, cfg=1, rows=(4097,), heads=(24,)):
    return topology_fold.padded_ulysses_fold(
        Topology(world=world, ulysses=ulysses, cfg=cfg, dp=dp), world, rows, heads)


def test_the_fold_takes_ulysses_only_for_a_padded_stream_whose_heads_tile():
    topo, clause = _fold()
    assert (topo.ulysses, topo.ring, topo.dp) == (4, 1, 1)
    assert "4097 rows" in clause and "(24)" in clause and "proved on CPU" in clause
    assert _fold(rows=(4096, 512)) is None           # nothing pads: ring runs it today
    assert _fold(heads=(18,)) is None                # Ideogram4's 18 do not tile four
    assert _fold(heads=(24, 7)) is None              # every count must tile
    assert _fold(heads=()) is None and _fold(rows=()) is None  # unread: no move
    assert _fold(world=8, ulysses=2, dp=4) is None   # four Sparks only
    assert _fold(cfg=2, ulysses=1, dp=2) is None     # a cfg row never folds


@pytest.mark.parametrize("batch", [1, 3])
def test_auto_at_world_4_takes_uly4_for_a_padded_odd_batch(batch):
    padded = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=batch,
                                  stream_rows=(4096, 7, 4103), header_heads=(24,))
    assert padded.topology.describe() == "uly4"
    assert "folded into ulysses4, not ring" in padded.reason
    plain = choose_auto_topology("flux", "bf16", 1.0, 4, cfg_value=1.0, batch_size=batch,
                                 stream_rows=(4096, 512, 4608), header_heads=(24,))
    assert plain.topology.describe() == "uly2+ring2" and "folded into ring2" in plain.reason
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
    assert "divide 4" in grouped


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
    assert dict(tagged[0][2]) == {"pooled_output": ((1, 4),)}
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
             fmt=None, pair_differs=False, cfg=1.0, own_paths=False):
    from dgx_monarch import render_memory_price
    from dgx_monarch.adapters import stream_rows

    if not own_paths:  # a test that installs its own checkpoint and folder_paths keeps them
        path = tmp_path / "model.safetensors"
        path.write_bytes(b"")
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_full_path = lambda _kind, _name: str(path)
        monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(common, "sniff_checkpoint_for_topology", lambda _path: (family, "bf16"))
    monkeypatch.setattr(common, "file_tags", lambda *_args: {})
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
        unet_name="model.safetensors", options={})
    extra ={"called": latent[called_rows.CALLED_ROWS_METADATA_KEY]} \
        if called_rows.CALLED_ROWS_METADATA_KEY in latent else {}
    return common.resolve_topology(model, latent["samples"], cfg, pair_differs=pair_differs,
                                   **extra)


def _tagged(samples, *rows, cfg=1.0, **extras):
    return render_preflight.sampler_latent(
        {"samples": samples}, "euler",
        calls={"positive": [_entry(rows[0], **extras)],
               "negative": [_entry(r) for r in rows[1:]]}, cfg_value=cfg)


def test_the_driver_folds_a_flux_render_whose_text_pads_into_uly4(monkeypatch, tmp_path):
    latent = torch.randn(1, 16, 128, 128)  # 4096 image tokens: divides
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, _tagged(latent, 77), "flux")
    assert topo.describe() == "uly4" and "a sharded stream of 77 rows" in reason
    # 512 text rows and 4096 image tokens divide: the ring fold runs it today, so it stays.
    assert _resolve(monkeypatch, tmp_path, _tagged(latent, 512), "flux")[0].describe() == "uly2+ring2"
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


def test_a_negative_that_never_runs_cannot_move_a_render(monkeypatch, tmp_path):
    latent = torch.randn(1, 16, 128, 128)
    # CFG 1.0: only the positive runs, and its 512 rows divide.
    assert _resolve(monkeypatch, tmp_path, _tagged(latent, 512, 77), "flux")[0].describe() \
        == "uly2+ring2"
    # CFG 4: the negative's 77 rows pad on its own call.
    tagged = _tagged(latent, 512, 77, cfg=4.0)
    called = tagged[called_rows.CALLED_ROWS_METADATA_KEY]
    tags = auto_streams.call_tags("unused", "flux", (1, 16, 128, 128), 4, False, called)
    assert 77 in tags["stream_rows"]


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


def test_radiance_reads_every_entry_the_worker_pads(monkeypatch, tmp_path):
    """The Worker pads a cfg pair whose entries' rows differ, combined or hooked
    ones included, and refuses that on a pixel-space grid; the tag lets auto
    see such a pair, which the single-entry pair tag reads as unread."""
    pixel = torch.zeros(1, 3, 1024, 1024)
    combined = render_preflight.sampler_latent(
        {"samples": pixel}, "euler",
        calls={"positive": [_entry(7), _entry(9)], "negative": [_entry(7)]}, cfg_value=4.0)
    entries = combined[called_rows.CALLED_ROWS_METADATA_KEY]
    tags = auto_streams.call_tags("unused", "chroma", (1, 3, 1024, 1024), 2, False, entries)
    assert tags.get("cfg_refused") is True
    hooked = render_preflight.sampler_latent(
        {"samples": pixel}, "euler",
        calls={"positive": [_entry(7, hooks=object())], "negative": [_entry(5)]}, cfg_value=4.0)
    assert auto_streams.call_tags("unused", "chroma", (1, 3, 1024, 1024), 2, False,
                                  hooked[called_rows.CALLED_ROWS_METADATA_KEY])["cfg_refused"]
    # Equal rows, or an entry with its own mask, the Worker leaves alone.
    equal = render_preflight.sampler_latent(
        {"samples": pixel}, "euler",
        calls={"positive": [_entry(7)], "negative": [_entry(7)]}, cfg_value=4.0)
    assert "cfg_refused" not in auto_streams.call_tags(
        "unused", "chroma", (1, 3, 1024, 1024), 2, False,
        equal[called_rows.CALLED_ROWS_METADATA_KEY])
    masked = render_preflight.sampler_latent(
        {"samples": pixel}, "euler",
        calls={"positive": [_entry(7, attention_mask=torch.ones(1, 7))],
               "negative": [_entry(5)]}, cfg_value=4.0)
    assert "cfg_refused" not in auto_streams.call_tags(
        "unused", "chroma", (1, 3, 1024, 1024), 2, False,
        masked[called_rows.CALLED_ROWS_METADATA_KEY])
    # Through the driver: the combined pair on Radiance skips cfg2.
    topo, _sage, reason = _resolve(monkeypatch, tmp_path, combined, "chroma", world=2,
                                   fmt=RADIANCE, config={"patch_size": 16}, cfg=4.0)
    assert topo.describe() == "uly2" and "pixel-space" in reason


def test_the_header_heads_are_the_live_models_heads(tmp_path):
    """The heads the driver reads from a file are the counts the model built from it carries."""
    from safetensors.torch import save_file

    import test_flux_views_comfy_exactness as fv
    from real_comfy_helpers import real_comfy

    with real_comfy("header-heads", "comfy.ldm.flux.model", "comfy.sd") as (ops, model, sd):
        loaded, _context = fv._base_flux1(SimpleNamespace(ops=ops, model=model, sd=sd), "flux")
        path = tmp_path / "toy-flux.safetensors"
        save_file({k: v.contiguous() for k, v in loaded.diffusion_model.state_dict().items()},
                  str(path))
        live = {value for module in loaded.diffusion_model.modules()
                for name in auto_streams.HEAD_ATTRIBUTES
                if isinstance(value := getattr(module, name, None), int)
                and not isinstance(value, bool) and value > 0}
        auto_streams._heads_by_identity.cache_clear()
        assert set(auto_streams.header_heads(str(path))) == live == {fv.HEADS}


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

    from dgx_monarch.adapters import stream_rows
    from real_comfy_helpers import real_comfy

    assert set(MASK_FREE_BASES) == stream_rows.MASK_NEVER_READ
    assert stream_rows.MASK_UNREAD_BY_FORWARD == {"kandinsky5"}
    with real_comfy("mask-free-bases", "comfy.model_base", "comfy.ldm.kandinsky5.model") as (
            _ops, model_base, k5):
        for family, name in MASK_FREE_BASES.items():
            klass = getattr(model_base, name, None)
            if klass is None:
                continue  # a ComfyUI that predates the family has nothing to read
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
@pytest.mark.parametrize("batch", [1, 3])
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
    monkeypatch.setattr(topology, "padded_ulysses_fold", lambda *_args: None)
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
