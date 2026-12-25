"""The render memory price asks for what one rank needs, on the room its load leaves.

ComfyUI prices a sample from the latent it is handed. A data-parallel rank is
handed its slice of the batch (``actor/sampling.split_batch_for_dp``), and a
sequence-parallel or cfg-parallel rank the whole of it, so the driver's price
divides the batch by the data-parallel degree and by nothing else. The
reference and pose price counts the same rows.

A load still to come that replaces a stock model drops that model first
(``swap_credit.py``). This price charges no weights, so it counts only what the
drop frees beyond the new model's own bytes. Where ranks share the render it
charges the weights too: ``test_shared_render_price.py`` has those swaps, and
the ones here run on ``dp2``, or on both where the preset changes nothing.

The tests run the render site's entry point over the real price. Only the
readings are stand-ins: ComfyUI's model config, its floor, MemAvailable and the
Workers' answers. The clip is Wan 14B at 720p and 81 frames, 13.6 GiB a video.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

import test_driver_unload as rig
from dgx_monarch import capacity_agreement, driver_footprint, mesh_safety, render_memory_price, swap_credit
from dgx_monarch.nodes import common, guiders, render_preflight, residency_record
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.render_memory_price import RenderMemoryPriceError
from residency_status_helpers import ready_group
from test_capacity_old_model import _answer
from test_driver_unload import _comfy
from test_loader_swap_credit import _answers_by_slot, _held, _other

# The driver-unload rig: a fresh progress tracker, a UMA box, the box's reading and the journal.
_isolated, box, journal = rig._isolated, rig.box, rig.journal

_GIB = 2 ** 30
UNET, OLD = "new-model.safetensors", "old-model.safetensors"
FLOOR = int(8.8 * _GIB)
CLIP = (16, 21, 90, 160)
WAN_FACTOR = 5120 / 2222
WAN21 = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8,
                        temporal_downscale_ratio=4, latent_dimensions=3)


@pytest.fixture
def site(monkeypatch, tmp_path, box):
    """The render site on a box with no ComfyUI model left to unload."""
    path = tmp_path / UNET
    path.write_bytes(b"x")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: str(path)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    state = SimpleNamespace(box=box, path=path, family="wan")
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _path: (state.family, "bf16"))
    monkeypatch.setattr(common, "sniff_checkpoint_for_topology", lambda _path: (state.family, "bf16"))
    monkeypatch.setattr(common, "_impl_warned", set())
    monkeypatch.setattr(render_memory_price, "detect_comfy_model_config", lambda _path: SimpleNamespace(
        latent_format=WAN21, memory_usage_factor=WAN_FACTOR))
    monkeypatch.setattr(render_memory_price, "_floors_bytes", lambda: FLOOR)
    monkeypatch.setattr(render_memory_price, "mem_available_bytes", lambda: box.mem)
    state.calls = _comfy(monkeypatch, box, models=())
    residency_record.reset()
    yield state
    residency_record.reset()


def _model(preset: str, world: int, *, loaded: bool = True) -> ModelSpec:
    handle = rig._leased(owns_hosts=False, world=world, call_all=lambda *_a, **_k: [],
                         effective_worker_args=lambda requested=None: dict(requested or {}))
    if loaded:
        residency_record.placed({"cond": UNET})
    return ModelSpec(mesh=MeshSpec(handle=handle, topology_preset=preset, attention="TORCH_FLASH",
                                   sync_ulysses=True), unet_name=UNET)


def _price(model: ModelSpec, batch: int, request: dict | None = None) -> int | None:
    latent = {"samples": torch.empty(batch, *CLIP, device="meta")}
    return render_preflight.activation_footprint_preflight_for_request(
        model, {"kind": "ksampler", "cfg": 5.0, "positive": [], **(request or {})}, latent)


# The batch: each data-parallel rank samples its own slice.

@pytest.mark.parametrize(("preset", "world"), [
    ("dp2", 2), ("dp2+fsdp", 2), ("single", 2), ("uly2", 4), ("cfg2", 4)])
@pytest.mark.parametrize(("batch", "available"), [(8, 100), (4, 55)])
def test_a_data_parallel_rank_is_priced_at_its_slice_of_the_batch(site, preset, world, batch, available):
    """Eight clips price at 108.9 GiB and four at 54.4, so neither whole batch fits its box
    beside the floor. Every rank samples half of it."""
    site.box.mem = available * _GIB
    _price(_model(preset, world), batch)


@pytest.mark.parametrize(("preset", "world"), [
    ("uly2", 2), ("ring2", 2), ("cfg2", 2), ("uly4", 4), ("single", 1)])
def test_a_rank_that_samples_the_whole_batch_is_priced_at_the_whole_batch(site, preset, world):
    site.box.mem = 100 * _GIB
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(_model(preset, world), 8)
    assert "needs at least 108.9 GiB for this latent size" in str(raised.value)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_the_priced_slice_is_the_one_the_worker_samples(monkeypatch, ranks):
    from dgx_monarch.actor import sampling

    batch = torch.empty(8, *CLIP, device="meta")
    for rank in range(ranks):
        monkeypatch.setattr(sampling, "_dp_info", lambda rank=rank: (rank, ranks))
        assert tuple(sampling.split_batch_for_dp(batch).shape) == render_memory_price.rank_latent_shape(
            batch.shape, ranks)


def test_a_slice_that_does_not_fit_refuses_and_says_what_was_priced(site):
    site.box.mem = 60 * _GIB
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(_model("dp2", 2), 8)
    text = str(raised.value)
    assert ("needs at least 54.4 GiB for one data-parallel rank's 4 of the 8 latents in this batch "
            "(model config") in text
    assert "against 60.0 GiB available. At sample time" in text


@pytest.mark.parametrize(("batch", "ranks"), [(8, 2), (7, 1)])
def test_auto_is_priced_at_the_degree_it_will_run(site, batch, ranks):
    """At four Sparks auto keeps two data-parallel groups for a batch they divide, and folds
    them into sequence parallelism for one they do not."""
    per_clip = render_memory_price.comfy_render_memory_bound(str(site.path), (1, *CLIP))[0]
    model = _model("auto", 4)
    latent = {"samples": torch.empty(batch, *CLIP, device="meta")}
    assert common._resolve_topology_for_latent(model, latent, 5.0)[0].dp == ranks
    site.box.mem = FLOOR + per_clip * batch // ranks + _GIB
    _price(model, batch)
    site.box.mem -= 2 * _GIB
    with pytest.raises(RenderMemoryPriceError):
        _price(model, batch)


def test_a_topology_that_cannot_be_resolved_prices_the_whole_batch(site, monkeypatch):
    """The submit raises that refusal itself. Until then the larger price stands."""
    site.box.mem = 100 * _GIB

    def unresolved(*_args, **_kwargs):
        raise FileNotFoundError("no header")

    monkeypatch.setattr(common, "_resolve_topology_for_latent", unresolved)
    with pytest.raises(RenderMemoryPriceError, match=r"needs at least 108\.9 GiB for this latent size"):
        _price(_model("dp2", 2), 8)


def test_a_batch_the_ranks_cannot_split_evenly_is_priced_at_the_larger_slice(site):
    """The submit refuses three clips on dp2. Until then the price must not go under a rank's two."""
    model, latent = _model("dp2", 2), {"samples": torch.empty(3, *CLIP, device="meta")}
    with pytest.raises(ValueError, match="batch"):
        render_preflight.validate_render_topology(
            model, common._resolve_topology_for_latent(model, latent, 5.0)[0], latent["samples"])
    site.box.mem = 30 * _GIB
    with pytest.raises(RenderMemoryPriceError, match=r"27\.2 GiB for one data-parallel rank's 2 of the 3 latents"):
        _price(model, 3)


@pytest.mark.parametrize(("known", "attached", "fits"), [(2, 4, True), (4, 2, False)])
def test_the_degree_is_read_from_the_fleet_attached_now(site, monkeypatch, known, attached, fits):
    """After a reset the model still names the fleet it was built with, and another serves the
    render. Eight clips are two a rank on four Sparks, 27.2 GiB, and four a rank on a pair, 54.4."""
    model, live = _model("single", known), _model("single", attached).mesh.handle
    retired = model.mesh.handle
    retired.defunct = retired.teardown_complete = True
    rig._attached_after(monkeypatch, retired, live)
    site.box.mem = 40 * _GIB
    if fits:
        _price(model, 8)
        return
    with pytest.raises(RenderMemoryPriceError, match="one data-parallel rank's 4 of the 8 latents"):
        _price(model, 8)


def _guider(kind: str) -> dict:
    model, text = _model("dp2", 2), [[torch.zeros(1, 4, 8), {}]]
    if kind == "basic":
        return guiders.DGXMonarchBasicGuider().get_guider(model, text)[0]
    if kind == "cfg":
        return guiders.DGXMonarchCFGGuider().get_guider(model, text, text, 3.5)[0]
    second = ModelSpec(mesh=model.mesh, unet_name="second.safetensors", slot="uncond")
    return guiders.DGXMonarchDualModelGuider().get_guider(model, text, 4.5, second)[0]


@pytest.mark.parametrize("kind", ["basic", "cfg", "dual"])
def test_the_price_resolves_the_topology_with_the_cfg_the_render_uses(site, monkeypatch, kind):
    """``auto`` reads the CFG, and the price has the request alone. A guider's node hands the
    render its ``cfg`` and the request its ``spec``; both must give one value."""
    guider = _guider(kind)
    seen: list = []
    real = common._resolve_topology_for_latent
    monkeypatch.setattr(common, "_resolve_topology_for_latent", lambda model, latent, cfg, world=None:
                        seen.append((cfg, world)) or real(model, latent, cfg, world))
    site.box.mem = 100 * _GIB
    _price(guider["model"], 8, {"kind": "custom", "guider": guider["spec"],
                                "uncond_model": guider["uncond_model"]})
    assert seen == [(guider["cfg"], 2)]


@pytest.mark.parametrize(("preset", "fits"), [("dp2", True), ("uly2", False)])
def test_the_reference_and_pose_price_counts_the_same_slice(site, monkeypatch, preset, fits):
    """Wan SCAIL, two clips, and room for the rows of one and a half."""
    site.family = "wan_scail"
    monkeypatch.setattr(render_memory_price, "comfy_render_memory_bound", lambda *_a: None)
    rows = mesh_safety.ref_pose_token_counts((1, *CLIP), (), None)[0]
    site.box.mem = (rows * mesh_safety.REF_POSE_TOKEN_FAMILIES["wan_scail"] * mesh_safety._ACTIVATION_BF16_BYTES
                    * mesh_safety._ACTIVATION_BLOCK_FACTOR) * 3 // 2
    if fits:
        _price(_model(preset, 2), 2)
        return
    with pytest.raises(mesh_safety.StockLoadCapacityError, match=f"activations for {2 * rows} tokens"):
        _price(_model(preset, 2), 2)


# The swap: a load still to come, over a stock model the Worker drops first.

def _swap(monkeypatch, site, *, new_gib: float, held_gib: float = 37.5, options: dict | None = None,
          preset: str = "dp2") -> ModelSpec:
    """The load waits for this render, and the Worker holds an old model."""
    with open(site.path, "wb") as handle:
        handle.truncate(int(new_gib * _GIB))  # sparse: sized, never read
    model = _model(preset, 2, loaded=False)
    model = ModelSpec(mesh=model.mesh, unet_name=UNET, options=dict(options or {}))
    fleet = model.mesh.handle
    ready_group(fleet)
    fleet.workers, fleet.defunct, fleet.gpus_per_host = object(), False, 2
    fleet.config = SimpleNamespace(hosts=(), worker_args={})
    monkeypatch.setattr(capacity_agreement, "collect", lambda *_a, **_k: [
        _answer(rank, _held(OLD, held_gib), box="this box") for rank in range(2)])
    monkeypatch.setattr(render_memory_price, "comfy_render_memory_bound", lambda _path, _shape: (
        70 * _GIB, {"config": "Fake", "memory_usage_factor": 2.3}))
    site.box.mem = 71 * _GIB
    return model


@pytest.mark.parametrize("preset", ["dp2", "auto"])
def test_a_swap_to_a_smaller_model_counts_the_room_it_leaves(site, monkeypatch, journal, preset):
    """70 GiB and an 8.8 GiB floor against 71 read. The Worker drops 37.5 GiB and loads 16.9,
    so 91.6 GiB is there when sampling starts. Under auto a Worker holds 9 more, and it still fits."""
    model = _swap(monkeypatch, site, new_gib=16.9, preset=preset)
    assert _price(model, 1) == residency_record.drops(), "the price counted a drop, so the submit must know"
    assert site.calls.unload == 0
    assert any(f"{UNET} fits once the Worker on this box drops {OLD} before this load" in record.getMessage()
               for record in journal)


def _on_two_boxes(model: ModelSpec) -> None:
    """One GPU on each of two Sparks, this one first, as a shard build is priced."""
    fleet = model.mesh.handle
    fleet.owns_hosts, fleet.gpus_per_host = True, 1
    fleet.config = SimpleNamespace(worker_args={}, hosts=(
        SimpleNamespace(name="localhost"), SimpleNamespace(name="192.0.2.2")))


def test_a_swap_to_a_model_as_large_as_the_old_one_counts_nothing(site, monkeypatch):
    model = _swap(monkeypatch, site, new_gib=40.0)
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(model, 1)
    assert "against 71.0 GiB available. At sample time" in str(raised.value)
    assert "already count" not in str(raised.value), "no price took the drop, so nothing says it did"


@pytest.mark.parametrize(("held_gib", "fits"), [(37.5, True), (25.0, False)])
def test_a_swap_to_a_sharded_build_counts_one_ranks_shard(site, monkeypatch, held_gib, fits):
    """The new file is larger than the old model, but under FSDP this box loads one shard of it:
    21.25 GiB of 40. The drop leaves 16.25 GiB beyond that, or 3.75, and 7.8 is needed."""
    model = _swap(monkeypatch, site, new_gib=40.0, held_gib=held_gib, preset="dp2+fsdp")
    _on_two_boxes(model)
    if fits:
        assert _price(model, 1) == residency_record.drops()
        return
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(model, 1)
    assert ("against 74.8 GiB available once the old model is dropped and this one's 21.2 GiB "
            "is loaded. At sample time") in str(raised.value)


@pytest.mark.parametrize("preset", ["dp2", "auto"])
def test_resident_weights_take_no_swap_credit(site, monkeypatch, preset):
    """The box's reading already holds a resident model, so a drop is no room for sampling."""
    model = _swap(monkeypatch, site, new_gib=16.9, preset=preset)
    residency_record.placed({"cond": UNET})
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(model, 1)
    assert "against 71.0 GiB available. At sample time" in str(raised.value)
    assert "already count" not in str(raised.value)


@pytest.mark.parametrize("preset", ["dp2", "auto"])
def test_a_load_nothing_can_size_takes_no_swap_credit(site, monkeypatch, preset):
    model = _swap(monkeypatch, site, new_gib=16.9, options={"weight_dtype": "fp8_e4m3fn"}, preset=preset)
    monkeypatch.setattr("dgx_monarch.nodes.graph_load_price.render_cast_bytes", lambda *_a: None)
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(model, 1)
    assert "already count" not in str(raised.value)


def test_a_swap_still_short_says_what_the_figure_holds(site, monkeypatch):
    model = _swap(monkeypatch, site, new_gib=16.9, held_gib=20.0)
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(model, 1)
    text = str(raised.value)
    assert ("against 74.1 GiB available once the old model is dropped and this one's 16.9 GiB "
            "is loaded. At sample time") in text
    assert "frees at least 20.0 GiB. The box itself read 71.0 GiB of MemAvailable." in text


@pytest.mark.parametrize(("uncond_gib", "fits"), [(30.0, True), (38.0, False)])
def test_the_other_slots_load_is_set_aside_first(site, monkeypatch, uncond_gib, fits):
    """A dual-model render: 20.6 GiB is left of the cond slot's drop, and 7.8 is needed. The
    uncond slot replaces 22 GiB, so its load takes 8 of the rest, or 16."""
    model = _swap(monkeypatch, site, new_gib=16.9)
    _answers_by_slot(monkeypatch, cond=_held(OLD, 37.5), uncond=_other(uncond_gib, held_gib=22.0))
    request = {"kind": "custom", "guider": {"kind": "dual_model", "positive": [], "cfg": 4.0},
               "uncond_model": {"unet_name": "second.safetensors", "options": {}, "loras": []}}
    if fits:
        _price(model, 1, request)
        return
    with pytest.raises(RenderMemoryPriceError, match=r"of which 16\.0 GiB is set aside"):
        _price(model, 1, request)


def test_a_reading_net_of_an_uncharged_load():
    """``credited`` marks a drop as taken only where some of it is left for the caller."""
    credit = swap_credit.SwapCredit(20 * _GIB, OLD, "this box")
    for uncharged, counted in ((0, 20), (15 * _GIB, 5), (20 * _GIB, 0), (25 * _GIB, 0)):
        with swap_credit.applying(credit) as applied:
            assert swap_credit.credited(10 * _GIB, uncharged) == (10 + counted) * _GIB
            assert applied.used is bool(counted)
    with swap_credit.applying(credit, current=lambda: False) as applied:
        assert swap_credit.credited(10 * _GIB, _GIB) == 10 * _GIB and not applied.used


def test_the_uncharged_load_is_the_figure_the_other_checks_charge(tmp_path):
    path = tmp_path / UNET
    with open(path, "wb") as handle:
        handle.truncate(20 * _GIB)
    size = render_memory_price.pending_load_bytes
    assert size(str(path)) == 20 * _GIB
    assert size(str(path), fsdp_world=2) == driver_footprint.fsdp_shard_build_bytes(20 * _GIB, 2)
    assert size(str(path), cast_bytes=11 * _GIB) == 11 * _GIB
    assert size(str(path), cast_bytes=None) is None
    assert size(str(tmp_path / "missing.safetensors")) is None
