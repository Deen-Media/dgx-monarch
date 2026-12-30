"""The render memory check counts what a Worker holds where ranks share a render.

Under ``auto`` the model loads after this check. A Worker that shares a render
then holds the model, about 9 GiB beside it and the render's own GPU memory.
The check had compared ComfyUI's sampling estimate alone with the free memory.

The tests run the render site's entry point over the real price. Only the
readings are stand-ins: ComfyUI's model config, its floor, MemAvailable and the
Workers' answers. ``RECORDS`` holds readings of fresh Workers on two DGX Sparks.
"""
from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import test_driver_unload as rig
import test_render_memory_rank_share as share
from dgx_monarch import driver_footprint, render_memory_price
from dgx_monarch.nodes import common, render_preflight, residency_record
from dgx_monarch.render_memory_price import RenderMemoryPriceError

_isolated, box, journal, site = rig._isolated, rig.box, rig.journal, share.site

_GIB = 2 ** 30
STEP = _GIB // 10
FLOOR = int(1.2 * _GIB)  # ComfyUI's own floor on a Spark, under the driver's reserve
RESERVE = 5 * _GIB
HELD = render_memory_price.SHARED_RENDER_BYTES
UNET = share.UNET


def _format(channels: int, spatial: int, temporal: int, dimensions: int) -> SimpleNamespace:
    return SimpleNamespace(latent_channels=channels, spacial_downscale_ratio=spatial,
                           temporal_downscale_ratio=temporal, latent_dimensions=dimensions)


# family, file GiB, ComfyUI's memory factor, its latent format and the latent of a common size
MODELS = {
    "Krea 2 FP8": ("krea2", 12.24, 2.2, _format(16, 8, 4, 3), (1, 16, 1, 128, 128)),
    "FLUX.2 FP8": ("flux2", 33.02, 3.1 * 4 * 6144 / 2604, _format(128, 16, 1, 2), (1, 128, 64, 64)),
    "Kandinsky 5 Lite": ("kandinsky5", 4.26, 1.25, _format(16, 8, 4, 3), (1, 16, 31, 64, 96)),
    "Anima": ("anima", 3.89, 0.95, _format(16, 8, 4, 3), (1, 16, 1, 128, 128)),
    "Wan 2.2 TI2V 5B": ("wan", 9.31, 3072 / 2222, _format(48, 16, 4, 3), (1, 48, 31, 44, 80)),
    "MOSS-Image INT8": ("moss_image", 5.04, 14.6, _format(128, 16, 1, 2), (1, 128, 64, 64)),
}

# Most memory a fresh Worker held beside its file, GiB: private and shared, and the GPU's own.
RECORDS = {"FLUX.2 FP8": (8.46, 2.71), "Anima": (8.55, 1.97), "Wan 2.2 TI2V 5B": (10.06, 6.25)}

_WAN, _FLUX2_LATENT = _format(16, 8, 4, 3), _format(128, 16, 1, 2)
_WAN_14B = 5120 / 2222
# Loads that ran on two DGX Sparks in November 2026: of 333, the one with the least room for each of
# these files. File, family, preset, file GiB, ComfyUI's memory factor, latent format, latent, and the
# most GiB the box had free in the 20 seconds before the load.
LOADS = [
    ("Wan Animate 2 INT8", "wan_animate2", "auto", 15.51, _WAN_14B, _WAN, (1, 16, 21, 104, 60), 51.9),
    ("FLUX.2 FP8", "flux2", "uly2", 33.02, 3.1 * 4 * 6144 / 2604, _FLUX2_LATENT, (1, 128, 32, 32), 68.1),
    ("Ideogram 4 FP8", "ideogram4", "uly2", 8.64, 11.6, _FLUX2_LATENT, (1, 128, 64, 64), 50.1),
    ("FLUX.1 dev", "flux", "uly2", 22.17, 3.1, _format(16, 8, 1, 2), (1, 16, 128, 128), 67.0),
    ("Wan SCAIL 2 FP8", "wan_scail", "auto", 16.48, _WAN_14B, _WAN, (1, 16, 21, 64, 112), 72.5),
    ("Kandinsky 5 Pro", "kandinsky5", "auto", 40.41, 1.25, _WAN, (1, 16, 31, 64, 96), 95.0),
    ("Krea 2 FP8", "krea2", "auto", 12.24, 2.2, _WAN, (1, 16, 1, 192, 192), 79.4),
    ("Wan 2.2 TI2V 5B", "wan", "uly2", 9.31, 3072 / 2222, _format(48, 16, 4, 3), (1, 48, 31, 44, 80), 106.2),
]


@pytest.fixture(autouse=True)
def total(monkeypatch):
    """The box's memory in all, a DGX Spark's, whatever machine runs the test."""
    state = SimpleNamespace(mem=int(121.7 * _GIB))
    monkeypatch.setattr(render_memory_price.capacity_memory, "read_meminfo", lambda: {"MemTotal": state.mem})
    return state


def _arm(site, monkeypatch, name: str, model: tuple | None = None) -> tuple[int, int]:
    """Put one model at the render site; its file's bytes and ComfyUI's estimate."""
    family, file_gib, factor, latent_format, latent = model or MODELS[name]
    site.family, site.latent = family, latent
    size = int(file_gib * _GIB)
    with open(site.path, "wb") as handle:
        handle.truncate(size)  # sparse: sized, never read
    monkeypatch.setattr(render_memory_price, "detect_comfy_model_config", lambda _path: SimpleNamespace(
        latent_format=latent_format, memory_usage_factor=factor))
    monkeypatch.setattr(render_memory_price, "_floors_bytes", lambda: FLOOR)
    found = render_memory_price.comfy_render_memory_bound(str(site.path), latent)
    assert found is not None
    return size, found[0]


def _model(preset: str = "uly2", world: int = 2, *, loaded: bool = False, **worker_args):
    model = share._model(preset, world, loaded=loaded)
    return replace(model, mesh=replace(model.mesh, worker_args=worker_args)) if worker_args else model


def _price(site, model, batch: int = 1):
    latent = {"samples": torch.empty(batch, *site.latent[1:], device="meta")}
    return render_preflight.activation_footprint_preflight_for_request(
        model, {"kind": "ksampler", "cfg": 5.0, "positive": []}, latent)


def _refused(site, model, batch: int = 1) -> str:
    with pytest.raises(RenderMemoryPriceError) as raised:
        _price(site, model, batch)
    return str(raised.value)


# What is charged.

@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("preset", ["uly2", "ring2", "cfg2", "auto"])
def test_a_shared_render_needs_its_file_the_held_part_and_the_reserve(site, monkeypatch, name, preset):
    size, bound = _arm(site, monkeypatch, name)
    need = size + HELD + bound + RESERVE
    site.box.mem = need
    _price(site, _model(preset))
    site.box.mem = need - STEP
    assert "a Worker that shares a render holds about 9.0 GiB beside its model" in _refused(site, _model(preset))


@pytest.mark.parametrize("name", RECORDS)
def test_the_price_covers_what_the_workers_held(site, monkeypatch, name):
    _size, bound = _arm(site, monkeypatch, name)
    held, gpu = RECORDS[name]
    assert held * _GIB + gpu * _GIB <= HELD + bound + RESERVE
    assert held * _GIB + gpu * _GIB > bound + RESERVE, "the estimate and the reserve alone do not"


@pytest.mark.parametrize("reserve", [None, 12, 16])
@pytest.mark.parametrize("load", LOADS, ids=lambda load: load[0])
def test_a_load_that_ran_is_let_through(site, monkeypatch, load, reserve):
    """Also with ``uma_reserve_gb`` at 12 or 16, which keeps that much free above the price."""
    name, family, preset, file_gib, factor, latent_format, latent, free = load
    _arm(site, monkeypatch, name, (family, file_gib, factor, latent_format, latent))
    site.box.mem = int(free * _GIB)
    _price(site, _model(preset, **({"uma_reserve_gb": reserve} if reserve else {})))


# What is not.

@pytest.mark.parametrize(("preset", "world", "batch"), [("dp2", 2, 2), ("single", 2, 2), ("single", 1, 1)])
def test_ranks_that_render_alone_pay_nothing_more(site, monkeypatch, preset, world, batch):
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR
    _price(site, _model(preset, world), batch)
    site.box.mem -= STEP
    assert "shares a render" not in _refused(site, _model(preset, world), batch)


def test_a_batch_of_one_does_not_hide_dp_or_a_shared_render(site, monkeypatch):
    """The data-parallel degree answers 1 for a batch of one, so it cannot tell the two apart."""
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR
    _price(site, _model("dp2"))
    assert "shares a render" in _refused(site, _model("uly2"))


def test_a_model_the_workers_hold_pays_nothing_more(site, monkeypatch):
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR
    _price(site, _model(loaded=True))


@pytest.mark.parametrize("family", ["ltx", "minimax_h3", "minimax_h3_image"])
def test_a_family_with_a_figure_of_its_own_gets_no_second_one(site, monkeypatch, family):
    size, _bound = _arm(site, monkeypatch, "Krea 2 FP8")
    model, latent = _model(), {"samples": torch.empty(site.latent, device="meta")}
    ask = lambda name: render_memory_price.shared_render(  # noqa: E731
        model, {"cfg": 5.0}, latent, family=name, pending=size)
    assert ask("krea2") == render_memory_price.SharedRender(HELD, RESERVE, stock=False)
    assert ask("wan") == render_memory_price.SharedRender(HELD, RESERVE, stock=True)
    assert ask(family) is None


def test_a_forced_family_decides_and_not_the_header(site, monkeypatch):
    _arm(site, monkeypatch, "Krea 2 FP8")
    seen = []
    monkeypatch.setattr(render_memory_price, "shared_render", lambda *_a, family, **_k: seen.append(family))
    monkeypatch.setattr(render_preflight.family_select, "override_for_model", lambda _model: "qwen_image")
    monkeypatch.setattr(render_preflight.family_select, "assert_override_admits_checkpoint", lambda *_a: None)
    site.box.mem = 100 * _GIB
    _price(site, _model())
    assert seen == ["qwen_image"]


def test_a_model_that_comfyui_manages_pays_nothing_more(site, monkeypatch):
    """It need not fit whole: ComfyUI keeps what does not fit in host memory or on disk."""
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR
    _price(site, _model(comfy_managed=True))


def test_a_box_without_a_worker_pays_nothing_more(site, monkeypatch):
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR
    model = _model()
    model.mesh.handle.owns_hosts = True
    model.mesh.handle.config = SimpleNamespace(worker_args={}, hosts=(
        SimpleNamespace(name="192.0.2.2"), SimpleNamespace(name="192.0.2.3")))
    _price(site, model)


@pytest.mark.parametrize("name", ["Krea 2 FP8", "Wan Animate 2 INT8"])
def test_a_box_without_a_worker_is_not_asked_for_the_renders_memory(site, monkeypatch, name):
    """ComfyUI runs here and the Workers run on two other boxes: nothing samples on this one, so
    its memory refuses nothing and its models stay loaded. Wan Animate 2 has a check of its own
    for the pose pass."""
    _size, bound = _arm(site, monkeypatch, name, {row[0]: row[1:2] + row[3:7] for row in LOADS}.get(name))
    site.box.mem = bound // 2
    calls = rig._comfy(monkeypatch, site.box, models=((rig.H3VideoVAE, STEP),))
    asked = []
    monkeypatch.setattr(render_preflight.mesh_safety, "activation_footprint_preflight",
                        lambda *_a, **_k: asked.append("pose"))
    away = _model()
    away.mesh.handle.owns_hosts = True
    away.mesh.handle.config = SimpleNamespace(worker_args={}, hosts=(
        SimpleNamespace(name="192.0.2.2"), SimpleNamespace(name="192.0.2.3")))
    _price(site, away)
    assert asked == [] and calls.unload == 0
    _refused(site, _model())            # a Worker on this box: the same reading still refuses
    assert calls.unload == 1
    site.box.mem = 2 ** 50
    _price(site, _model())
    assert asked == (["pose"] if name == "Wan Animate 2 INT8" else [])


@pytest.mark.parametrize("asked", [lambda cfg: {"cfg": cfg}, lambda cfg: {"guider": {"cfg": cfg}}], ids=["sampler", "guider"])
def test_the_renders_own_cfg_decides_the_layout(site, monkeypatch, asked):
    """LongCat under auto on four Sparks: at CFG 1 the four share one picture. Above it auto splits the prompt
    pair, which leaves two Sparks nothing to do, and refuses. The submit says so, so nothing is added here."""
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.family, site.box.mem = "longcat", bound + FLOOR
    latent = {"samples": torch.empty(1, 16, 64, 64, device="meta")}

    def price(request):
        render_preflight.activation_footprint_preflight_for_request(
            _model("auto", 4), {"kind": "ksampler", "positive": [], **request}, latent)

    price(asked(5.0))
    with pytest.raises(RenderMemoryPriceError, match="a Worker that shares a render holds"):
        price(asked(1.0))
    with pytest.raises(RenderMemoryPriceError, match="a Worker that shares a render holds"):
        price({"guider": {}})  # a basic guider names none and runs the prompt alone


@pytest.mark.parametrize(("planned", "attached", "charged"), [(1, 2, True), (2, 1, False)])
def test_the_fleet_attached_now_decides_and_not_the_one_planned(site, monkeypatch, planned, attached, charged):
    """After a reset the model keeps the old fleet's handle, and the render runs on the one attached since."""
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR
    now = share._model("auto", attached, loaded=False).mesh.handle
    monkeypatch.setattr("dgx_monarch.nodes.recycle_drain.attached_fleet", lambda _handle: now)
    if charged:
        assert "a Worker that shares a render holds" in _refused(site, _model("auto", planned))
    else:
        _price(site, _model("auto", planned))


def test_a_topology_nothing_can_resolve_pays_nothing_more(site, monkeypatch):
    _size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = bound + FLOOR

    def unresolved(*_args, **_kwargs):
        raise FileNotFoundError("no header")

    monkeypatch.setattr(common, "_resolve_topology_for_latent", unresolved)
    _price(site, _model())


# A load that first drops an old model.

def test_a_swap_between_two_files_of_one_size_pays_for_one(site, monkeypatch):
    """The second Wan 2.2 expert replaces the first. Its file is charged, so the whole drop counts:
    40 of 40 GiB, and what is left to find is the 9, the estimate of 70 and the reserve."""
    model = share._swap(monkeypatch, site, new_gib=40.0, held_gib=40.0, preset="auto")
    site.box.mem = HELD + 70 * _GIB + max(share.FLOOR, RESERVE)
    assert share._price(model, 1) == residency_record.drops(), "the price counted the drop"
    site.box.mem -= STEP
    with pytest.raises(RenderMemoryPriceError, match="is available once the old model is dropped"):
        share._price(model, 1)


def test_the_second_wan_expert_at_1080p_fits_beside_what_the_first_one_leaves(site, monkeypatch):
    """Wan 2.2 BF16, 121 frames: 45.2 GiB of sampling. The first expert holds 26.6, which its drop gives
    back, and the second takes them. Net of the second file nothing would count, and this would refuse."""
    model = share._swap(monkeypatch, site, new_gib=26.61, held_gib=26.61, preset="auto")
    bound = 31 * 135 * 240 * 2 * 0.01 * _WAN_14B * 2 ** 20
    monkeypatch.setattr(render_memory_price, "comfy_render_memory_bound", lambda *_a: (int(bound), {"config": "WAN"}))
    monkeypatch.setattr(render_memory_price, "_floors_bytes", lambda: FLOOR)
    site.box.mem = int(HELD + bound + RESERVE) + STEP
    assert site.box.mem < 26.61 * _GIB + HELD + bound + RESERVE
    share._price(model, 1)


@pytest.mark.parametrize("preset", ["uly2+fsdp", "dp2+fsdp"])
def test_a_swap_to_a_shard_build_pays_for_the_shard_and_counts_the_whole_drop(site, monkeypatch, preset):
    """A new file of 40 GiB loads 21.25 of it on each Spark, over an old model of 37.5."""
    model = share._swap(monkeypatch, site, new_gib=40.0, preset=preset)
    share._on_two_boxes(model)
    shard = driver_footprint.fsdp_shard_build_bytes(40 * _GIB, 2)
    held = HELD if preset == "uly2+fsdp" else 0
    site.box.mem = int(shard + held + 70 * _GIB + share.FLOOR - 37.5 * _GIB) + STEP
    share._price(model, 1)
    site.box.mem -= 2 * STEP
    with pytest.raises(RenderMemoryPriceError, match="old model is dropped"):
        share._price(model, 1)


def test_under_auto_the_other_slots_load_is_set_aside_first(site, monkeypatch):
    """A dual-model render. The other slot's 30 GiB replaces 22, so 8 of the 37.5 go to it."""
    model = share._swap(monkeypatch, site, new_gib=16.9, preset="auto")
    share._answers_by_slot(monkeypatch, cond=share._held(share.OLD, 37.5), uncond=share._other(30.0, held_gib=22.0))
    request = {"kind": "custom", "guider": {"kind": "dual_model", "positive": [], "cfg": 4.0},
               "uncond_model": {"unet_name": "second.safetensors", "options": {}, "loras": []}}
    site.box.mem = int((16.9 + 70 - 37.5 + 8) * _GIB) + HELD + share.FLOOR + STEP
    share._price(model, 1, request)
    site.box.mem -= 2 * STEP
    with pytest.raises(RenderMemoryPriceError, match=r"of which 8\.0 GiB is set aside"):
        share._price(model, 1, request)


def test_under_auto_a_swap_still_short_says_what_the_figure_holds(site, monkeypatch):
    model = share._swap(monkeypatch, site, new_gib=16.9, held_gib=20.0, preset="auto")
    with pytest.raises(RenderMemoryPriceError) as raised:
        share._price(model, 1)
    text = str(raised.value)
    assert "needs 104.7 GiB on this box and 91.0 GiB is available once the old model is dropped" in text
    assert "frees at least 20.0 GiB. The box itself read 71.0 GiB of MemAvailable." in text


@pytest.mark.parametrize("name", ["FLUX.2 FP8", "Wan 2.2 TI2V 5B"])
def test_an_fsdp_preset_pays_for_one_shard_and_names_the_whole_file_for_one_gpu(site, monkeypatch, name):
    """TI2V 5B would pass this check on one GPU, but there it loads whole, with its host copy."""
    size, bound = _arm(site, monkeypatch, name)
    monkeypatch.setattr(render_preflight, "shard_world", lambda *_a: 2)
    shard = driver_footprint.fsdp_shard_build_bytes(size, 2)
    need = shard + HELD + bound + RESERVE
    site.box.mem = need
    _price(site, _model("uly2+fsdp"))
    site.box.mem = need - STEP
    text = _refused(site, _model("uly2+fsdp"))
    assert "a file of this model" not in text, "the ceiling would be a shard's"
    assert "The load alone needs" not in text
    assert ("render on one GPU" in text) is (
        max(size + bound + RESERVE, _load(MODELS[name][0], size)) <= site.box.mem)


# What the refusal says.

PRICED = {**MODELS, **{f"{load[0]}, recorded": (load[1], *load[3:7]) for load in LOADS}}
# A small picture, where the load and not the render decides, for the file ceiling too.
PRICED["MOSS-Image BF16 at 512"] = ("moss_image", 9.47, 14.6, _format(128, 16, 1, 2), (1, 128, 32, 32))
SLAB = {"krea2", "flux2"}  # these load without a host copy beside the file


def _load(family: str, size: float, kept: int = RESERVE) -> float:
    """What is asked for next, to load a file of this size: by the Worker, and for MOSS-Image by the
    driver's loader, which keeps a larger ``uma_reserve_gb`` free where the Worker keeps 5 GiB."""
    if family in SLAB:
        return size + kept
    return 2.1 * size + (kept if family == "moss_image" else 5 * _GIB)


@pytest.mark.parametrize("reserve", [5, 12])
@pytest.mark.parametrize("name", PRICED)
def test_every_way_out_that_the_refusal_names_fits_the_load_too(site, monkeypatch, name, reserve):
    """Each way is named exactly where both prices let it through: this check's, and the load's."""
    family, kept = PRICED[name][0], reserve * _GIB
    size, bound = _arm(site, monkeypatch, name, PRICED[name])
    model, need, load, last = _model(uma_reserve_gb=reserve), size + HELD + bound + kept, _load(family, size, kept), 0.0
    whole, least = max(size + bound + kept, load), _load(family, 0, kept)
    for half in range(2 * int(bound / _GIB) + 2, 2 * int(need / _GIB) + 2):
        site.box.mem = mem = half * _GIB // 2
        if mem >= need:
            break
        text = _refused(site, model)
        more = re.search(r"([\d.]+) GiB more free memory", text)
        assert more and max(need, load) <= mem + float(more[1]) * _GIB + STEP // 2 <= max(need, load) + 2 * STEP
        assert ("The load alone needs" in text) is (load > need)

        smaller = re.search(r"a file of this model of at most ([\d.]+) GiB", text)
        room = mem - (need - size)
        assert bool(smaller) is (min(room, (mem - least) / (1 if family in SLAB else 2.1)) >= _GIB)
        if smaller:
            last = float(smaller[1]) * _GIB
            assert last <= room + STEP // 50 and _load(family, last, kept) <= mem + STEP // 50

        estimate = re.search(r"for an estimate of at most ([\d.]+) GiB", text)
        assert bool(estimate) is (load <= mem and bound - (need - mem) >= _GIB // 10)
        if estimate:
            assert size + HELD + float(estimate[1]) * _GIB + kept <= mem + STEP // 50

        alone = re.search(r"render on one GPU .*which needs about ([\d.]+) GiB here", text)
        assert bool(alone) is (whole <= mem)
        if alone:
            assert float(alone[1]) * _GIB == pytest.approx(whole, abs=STEP * 0.51)
    assert last, "a smaller file is named near the limit"


@pytest.mark.parametrize("name", ["FLUX.1 dev", "Wan Animate 2 INT8", "Wan SCAIL 2 FP8", "Kandinsky 5 Pro"])
def test_one_gpu_is_not_named_where_the_load_does_not_fit(site, monkeypatch, name):
    """FLUX.1 dev on one GPU passes this check at 28.2 GiB, but its load needs 51.6."""
    model = PRICED[f"{name}, recorded"]
    size, bound = _arm(site, monkeypatch, name, model)
    site.box.mem = size + HELD + bound + RESERVE - STEP
    text = _refused(site, _model())
    assert "render on one GPU" not in text
    assert f"The load alone needs {_load(model[0], size) / _GIB:.1f} GiB" in text


def test_memory_that_the_box_does_not_have_is_not_a_way_out(site, monkeypatch, total):
    """Kandinsky 5 Pro asks 89.9 GiB to load, for its file and the host copy. No freeing makes 80 that."""
    model = PRICED["Kandinsky 5 Pro, recorded"]
    size, bound = _arm(site, monkeypatch, "Kandinsky 5 Pro", model)
    site.box.mem = 50 * _GIB
    total.mem = int(_load(model[0], size))
    assert "GiB more free memory" in _refused(site, _model())
    total.mem -= STEP
    text = _refused(site, _model())
    assert "more free memory" not in text and "What would fit here: a file of this model of at most 21.4 GiB. If" in text

    site.box.mem = HELD + bound + RESERVE  # and now no file has room beside the render either
    assert f"Nothing that this check can name fits here: the box has {total.mem / _GIB:.1f} GiB of memory in all. If" in (
        _refused(site, _model()))


def test_a_dtype_cast_is_priced_at_its_copy_and_names_no_file(site, monkeypatch):
    """A cast of FLUX.1 dev to 11 GiB: its load holds the file, the copy and a tenth of the file."""
    model = PRICED["FLUX.1 dev, recorded"]
    size, bound = _arm(site, monkeypatch, "FLUX.1 dev", model)
    cast = 11 * _GIB
    load = 1.1 * size + cast + 5 * _GIB
    site.box.mem = cast + HELD + bound + RESERVE - STEP
    with pytest.raises(RenderMemoryPriceError) as raised:
        render_memory_price.preflight_render_memory(
            str(site.path), "flux1-dev.safetensors", model[-1], 1, cast, render_memory_price.SharedRender(HELD, RESERVE))
    text = str(raised.value)
    assert f"The load alone needs {load / _GIB:.1f} GiB" in text
    assert "a file of this model" not in text and "render on one GPU" not in text


def test_a_cast_under_compile_loads_without_slab_and_is_priced_so(site, monkeypatch):
    """Compile keeps slab off for a cast, so Krea 2 loads with a host copy there: 2.1 x 12.24 and 5 more."""
    size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    monkeypatch.setattr("dgx_monarch.nodes.graph_load_price.render_cast_bytes", lambda *_a: size + STEP)
    site.box.mem = size + bound + RESERVE + STEP  # enough for the render on one GPU
    text = _refused(site, _model(compile_dit=True))
    assert f"The load alone needs {(2.1 * size + STEP) / _GIB + 5:.1f} GiB" in text
    assert "render on one GPU" not in text


def test_a_larger_reserve_is_kept_free_and_said(site, monkeypatch):
    size, bound = _arm(site, monkeypatch, "Krea 2 FP8")
    site.box.mem = size + HELD + bound + 12 * _GIB
    _price(site, _model(uma_reserve_gb=12))
    site.box.mem -= STEP
    assert "and 12.0 GiB must stay free" in _refused(site, _model(uma_reserve_gb=12))


@pytest.fixture
def loads(site, monkeypatch):
    """The driver's loader check itself: whether it lets this file load at this much free memory."""
    from dgx_monarch.adapters import detect
    from dgx_monarch.nodes import loader_preflight

    monkeypatch.setattr(detect, "sniff_checkpoint", lambda _path: (site.family, "bf16"))
    monkeypatch.setattr(loader_preflight, "_slab_capable_path", lambda _path: True)

    def check(size: float, free: float, preset: str = "uly2", world: int = 2) -> bool:
        with open(site.path, "wb") as handle:
            handle.truncate(int(size))
        site.box.mem = int(free)
        loader_preflight.reset_memos()
        try:
            loader_preflight.preflight_loader_footprint(_model(preset, world, uma_reserve_gb=12).mesh, UNET, {})
        except driver_footprint.DriverFootprintCapacityError:
            return False
        return True

    return check


@pytest.mark.parametrize("name", ["MOSS-Image BF16 at 512", "MOSS-Image INT8"])
def test_every_way_out_for_moss_image_passes_the_drivers_loader(site, monkeypatch, loads, name):
    """The driver's loader prices this family and asks for ``uma_reserve_gb``, 12 here, where the Worker
    keeps 5 GiB free."""
    named = set()
    for half in range(30, 60):
        mem = half * _GIB // 2
        size, bound = _arm(site, monkeypatch, name, PRICED[name])
        if mem >= size + HELD + bound + 12 * _GIB:
            break
        site.box.mem = mem
        text = _refused(site, _model(uma_reserve_gb=12))
        more = re.search(r"([\d.]+) GiB more free memory", text)
        assert more and loads(size, mem + float(more[1]) * _GIB + STEP // 5)
        if smaller := re.search(r"a file of this model of at most ([\d.]+) GiB", text):
            named.add("file")
            assert loads(float(smaller[1]) * _GIB, mem)
        if "for an estimate of at most" in text:
            named.add("estimate")
            assert loads(size, mem)
        alone = "render on one GPU" in text
        assert alone is (loads(size, mem, "single", 1) and size + bound + 12 * _GIB <= mem)
        named |= {"one GPU"} if alone else set()
    assert named >= ({"file"} if "BF16" in name else {"file", "estimate", "one GPU"})


def test_one_gpu_keeps_its_figure_where_the_drivers_loader_asks_nothing(site, monkeypatch, loads):
    """Ideogram 4 FP8 at ``uma_reserve_gb`` 12: the Worker's load keeps 5 GiB free, so 2.1 x 8.64 and 5."""
    size, _bound = _arm(site, monkeypatch, "Ideogram 4 FP8", PRICED["Ideogram 4 FP8, recorded"])
    assert loads(size, _GIB, "single", 1)
    site.box.mem = int(2.1 * size) + 5 * _GIB + STEP // 10
    assert "which needs about 23.1 GiB here" in _refused(site, _model(uma_reserve_gb=12))
    site.box.mem -= STEP
    assert "render on one GPU" not in _refused(site, _model(uma_reserve_gb=12))


def test_the_refusal_names_the_recycle_for_warm_workers(site, monkeypatch):
    """FLUX.2 dev BF16 to FP8: the old model is on slab, which gives no credit, and its Workers hold
    most of the 9 GiB. The driver cannot see that, so the text says what helps."""
    _arm(site, monkeypatch, "FLUX.2 FP8")
    site.box.mem = 41 * _GIB
    text = _refused(site, _model("auto"))
    assert "needs 49.4 GiB on this box and 41.0 GiB is available" in text
    assert "If these Workers have rendered another model, recycle them first: they hold most of the 9.0 GiB" in text
