"""Which decodes split, which stay on the driver, and what each says (no ComfyUI needed).

The family table admits MiniMax H3 through both stock decode nodes and the
Wan, HunyuanVideo and LTX video VAEs through VAE Decode (Tiled) only. A decode
under its decoder's least size, an unknown family, a VAE with no loader file, a
mesh that is not set up and a mesh with no rank on another GPU all run the
reference decode and log one INFO line naming why. The knob defaults to off. The wire carries
the unit's latent, the VAE's file identity and dtype, the output dtype and the
driver's decode environment, and a reply is used only as an ``ok`` CPU tensor
of the expected dtype and shape, for the unit that was asked. A unit's input
is built when a rank claims it, and a MiniMax H3 VAE object that another
extension patched decodes here with its patch left in place; small loops
stand in for ComfyUI's, and tests/test_vae_decode_split_comfy.py holds the
bytes against the real ones.
"""
from __future__ import annotations

import functools
import logging
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_families, vae_decode_remote, vae_decode_route, vae_decode_telemetry
from dgx_monarch.vae_decode_census import digest
from dgx_monarch.vae_decode_families import (
    DECODE,
    DECODE_TILED,
    H3_CHUNK,
    MULTIDIM,
    classify,
)
from dgx_monarch.vae_decode_schedule import BoardStats, RankFailure, UnitBoard, pump
from dgx_monarch.vae_decode_telemetry import DecodeRecord
from vae_decode_wire_helpers import destination, environment, evidence


def _fsm(qualified, **attributes):
    module, _, name = qualified.rpartition(".")
    cls = type(name, (), {"modules": lambda self: iter([self, *attributes.pop("_children", [])])})
    cls.__module__ = module
    instance = cls()
    for key, value in attributes.items():
        setattr(instance, key, value)
    return instance


def _vae(qualified, *, latent_dim=3, formula=None, channels=16, handles_tiling=False, not_video=False,
         ratio=8, frames=None, **fsm_attributes):
    step = formula[0] if formula else 1
    return SimpleNamespace(first_stage_model=_fsm(qualified, **fsm_attributes), latent_dim=latent_dim,
                           upscale_index_formula=formula, latent_channels=channels, handles_tiling=handles_tiling,
                           not_video=not_video, spacial_compression_decode=lambda: ratio,
                           upscale_ratio=(frames or (lambda latent: latent * step - step + 1), ratio, ratio))


def test_the_family_table():
    h3, why = classify(_vae("comfy.ldm.minimax.vae.MiniMaxH3VideoVAE", handles_tiling=True, decoder=object()))
    assert h3 is not None and h3.name == "minimax_h3" and h3.kind == H3_CHUNK
    assert h3.entries == {DECODE, DECODE_TILED} and not why
    cases = {
        "wan21": _vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8)),
        "wan22": _vae("comfy.ldm.wan.vae2_2.WanVAE", formula=(4, 16, 16), channels=48),
        "ltx": _vae("comfy.ldm.lightricks.vae.causal_video_autoencoder.VideoVAE", formula=(8, 32, 32),
                    timestep_conditioning=False),
        "hunyuan_video": _vae("comfy.ldm.models.autoencoder.AutoencoderKL", formula=(4, 8, 8)),
    }
    for name, vae in cases.items():
        family, why = classify(vae)
        assert family is not None and family.name == name and family.kind == MULTIDIM, (name, why)
        assert family.entries == {DECODE_TILED}
    decoder = _fsm("comfy.ldm.hunyuan_video.vae_refiner.Decoder")
    family, _ = classify(_vae("comfy.ldm.models.autoencoder.AutoencodingEngine", formula=(4, 16, 16),
                              channels=32, decoder=decoder))
    assert family is not None and family.name == "hunyuan_video15"
    diffusion, _ = classify(_vae("comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE",
                                 formula=(8, 32, 32)))
    assert diffusion is not None and diffusion.name == "ltx"


@pytest.mark.parametrize("vae,expected", [
    (_vae("comfy.ldm.cogvideo.vae.AutoencoderKLCogVideoX"), "CogVideoX tiles frames inside its spatial loop"),
    (_vae("comfy.ldm.lightricks.vae.causal_video_autoencoder.VideoVAE", timestep_conditioning=True),
     "draws unseeded noise"),
    (_vae("comfy.ldm.wan.vae2_2.WanVAE", latent_dim=2), "no split for comfy.ldm.wan.vae2_2.WanVAE"),
    (_vae("comfy.ldm.models.autoencoder.AutoencodingEngine", latent_dim=2), "no split for"),
    (_vae("comfy.ldm.minimax.vae.MiniMaxH3VideoVAE", handles_tiling=False, decoder=object()),
     "some other way than its own chunked decode"),
    (SimpleNamespace(first_stage_model=None), "the VAE has no decoder model"),
])
def test_families_that_stay_on_the_driver_say_why(vae, expected):
    family, why = classify(vae)
    assert family is None and expected in why


def test_the_knob_defaults_to_off():
    assert vae_decode_route.knob(SimpleNamespace(config=SimpleNamespace(worker_args={}))) == "off"
    assert vae_decode_route.knob(SimpleNamespace(config=SimpleNamespace(worker_args=None))) == "off"
    on = SimpleNamespace(config=SimpleNamespace(worker_args={"worker_vae_decode": "auto"}))
    assert vae_decode_route.knob(on) == "auto"


class _Handle(SimpleNamespace):
    """A mesh handle double the route can hold by weak reference, as it holds a MeshHandle."""


def _handle(**overrides):
    values = {"lock": threading.RLock(), "setup_key": ("topology",), "worker_args_key": ("policy",),
              "setup_generation": 1, "setup_cleanup_state": None, "defunct": False, "teardown_complete": False,
              "world": 2, "gpus_per_host": 1,
              "config": SimpleNamespace(worker_args={"worker_vae_decode": "auto"}, source="c.toml", hosts=())}
    values.update(overrides)
    return _Handle(**values)


def test_arm_installs_only_when_the_knob_is_auto(monkeypatch, caplog):
    installed = []
    monkeypatch.setattr(vae_decode_route, "install", lambda: installed.append(True))
    monkeypatch.setattr(vae_decode_route, "_ARMED", None)
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    off = _handle(config=SimpleNamespace(worker_args={}, source="c.toml", hosts=()))
    vae_decode_route.arm(off)
    assert not installed and vae_decode_route.armed_handle() is None
    on = _handle()
    vae_decode_route.arm(on)
    assert installed and vae_decode_route.armed_handle() is on
    assert 'Worker-assisted VAE decode is on ([worker_args] worker_vae_decode = "auto")' in caplog.text
    vae_decode_route.arm(off)
    assert vae_decode_route.armed_handle() is None
    assert "Worker-assisted VAE decode is off" in caplog.text


def test_arm_never_raises_into_init(monkeypatch, caplog):
    monkeypatch.setattr(vae_decode_route, "install", lambda: (_ for _ in ()).throw(ImportError("no comfy")))
    monkeypatch.setattr(vae_decode_route, "_ARMED", None)
    vae_decode_route.arm(_handle())
    assert "could not arm" in caplog.text


@pytest.mark.parametrize("broken", ["missing", "directory", "malformed", "unknown key"])
def test_an_init_whose_file_cannot_be_read_leaves_the_route_off_as_its_warning_says(
        monkeypatch, caplog, tmp_path, broken):
    """The Init node arms from the file its config_path names. A file it cannot read logs
    that decodes stay on the driver, and they do, even after an earlier Init armed "auto"."""
    monkeypatch.setattr(vae_decode_route, "install", lambda: None)
    monkeypatch.setattr(vae_decode_route, "_ARMED", None)
    good = tmp_path / "cluster.toml"
    good.write_text('[worker_args]\nworker_vae_decode = "auto"\n', encoding="utf-8")
    handle = _handle(config=SimpleNamespace(worker_args={}, source="", hosts=()))
    vae_decode_route.arm(handle, str(good))
    assert vae_decode_route.armed_handle() is handle
    path = tmp_path / "broken.toml"
    if broken == "directory":
        path.mkdir()
    elif broken == "malformed":
        path.write_text("[worker_args\nworker_vae_decode = \n", encoding="utf-8")
    elif broken == "unknown key":
        path.write_text('[worker_args]\nworker_vae_decode = "auto"\nno_such_key = 1\n', encoding="utf-8")
    vae_decode_route.arm(handle, str(path))
    assert "could not arm, so decodes stay on the driver" in caplog.text
    assert vae_decode_route.armed_handle() is None


def _open(monkeypatch, vae, samples, entry, *, handle="armed", ranks=(1,), source=None):
    armed = _handle() if handle == "armed" else handle
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: armed)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: list(ranks))
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda _vae, **_kwargs: source or {
        "folder": "vae", "name": "wan_2.1_vae.safetensors", "signature": "abc", "metadata": None,
        "dtype": "torch.bfloat16"})
    monkeypatch.setattr("dgx_monarch.vae_decode_env.describe", lambda _vae: {"vae_class": "x"})

    def taken(_vae, _say):  # these VAEs are stand-ins with no modules; tests/test_vae_decode_census.py holds the census
        _CENSUS_TAKEN.append(entry)
        return {"tree": "t"}, ""

    monkeypatch.setattr("dgx_monarch.vae_decode_census.for_driver", taken)
    return vae_decode_route._open(vae, samples, entry)


_CENSUS_TAKEN: list[str] = []


@pytest.mark.parametrize("case,expected", [
    ("unknown", "no split for comfy.ldm.models.autoencoder.AutoencodingEngine"),
    ("vae_decode_on_wan", "use VAE Decode (Tiled) to split it"),
    ("small", "this decode is small and one Spark is as fast"),
    ("no_mesh", "no live DGX Monarch mesh"),
    ("not_set_up", "the mesh has not finished setup"),
    ("no_ranks", "no Worker rank sits on a GPU other than this driver's"),
    ("no_file", "did not come from a VAE loader file"),
])
def test_a_decode_that_stays_here_logs_one_info_line(monkeypatch, caplog, case, expected):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    wan = _vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8))
    video = torch.empty(1, 16, 21, 60, 104)
    kwargs: dict = {}
    vae, samples, entry = wan, video, DECODE_TILED
    if case == "unknown":
        vae = _vae("comfy.ldm.models.autoencoder.AutoencodingEngine", latent_dim=2)
    elif case == "vae_decode_on_wan":
        entry = DECODE
    elif case == "small":  # the real sizes are in tests/test_vae_decode_least_size.py
        monkeypatch.setitem(vae_decode_families.LEAST_MEGAPIXELS, "wan21", 100.0)
    elif case == "no_mesh":
        kwargs["handle"] = None
    elif case == "not_set_up":
        kwargs["handle"] = _handle(setup_key=None)
    elif case == "no_ranks":
        kwargs["ranks"] = ()
    elif case == "no_file":
        kwargs["source"] = "the VAE did not come from a VAE loader file, so no Worker can load the same bytes"
    _CENSUS_TAKEN.clear()
    assert _open(monkeypatch, vae, samples, entry, **kwargs) is None
    lines = [record.getMessage() for record in caplog.records if record.name == "dgx_monarch.vae_decode"]
    assert len(lines) == 1 and lines[0].startswith("VAE decode not split (") and expected in lines[0]
    assert vae_decode_telemetry.last()["split"] is False
    assert _CENSUS_TAKEN == []  # the VAE's code is read only for a decode that would ask a rank


def test_a_minimax_h3_still_stays_here(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    h3 = _vae("comfy.ldm.minimax.vae.MiniMaxH3VideoVAE", handles_tiling=True, decoder=object(), ratio=16)
    assert _open(monkeypatch, h3, torch.empty(1, 24, 1, 96, 96), DECODE) is None
    assert "a MiniMax H3 still is one temporal chunk" in caplog.text
    assert _open(monkeypatch, h3, torch.empty(1, 24, 37, 48, 84), DECODE) is not None


def test_an_eligible_decode_opens_a_route(monkeypatch):
    route = _open(monkeypatch, _vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8)),
                  torch.empty(1, 16, 21, 60, 104), DECODE_TILED, ranks=(1, 2, 3))
    assert route is not None and route.family.name == "wan21" and route.ranks == [1, 2, 3]
    assert route.source["name"] == "wan_2.1_vae.safetensors"
    assert route.census == {"tree": "t"} and _CENSUS_TAKEN[-1:] == [DECODE_TILED]


_SPLIT = {
    "minimax_h3": (_vae("comfy.ldm.minimax.vae.MiniMaxH3VideoVAE", handles_tiling=True, decoder=object(), ratio=16), DECODE),
    "wan21": (_vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8)), DECODE_TILED),
    "wan22": (_vae("comfy.ldm.wan.vae2_2.WanVAE", formula=(4, 16, 16), channels=48), DECODE_TILED),
    "hunyuan_video": (_vae("comfy.ldm.models.autoencoder.AutoencoderKL", formula=(4, 8, 8)), DECODE_TILED),
    "hunyuan_video15": (_vae("comfy.ldm.models.autoencoder.AutoencodingEngine", formula=(4, 16, 16), channels=32,
                             decoder=_fsm("comfy.ldm.hunyuan_video.vae_refiner.Decoder")), DECODE_TILED),
    "ltx": (_vae("comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE", formula=(8, 32, 32)), DECODE_TILED),
}


def _started_with(monkeypatch, *options):
    """ComfyUI's parsed start options, as every module of the process reads them."""
    names = {name: name in options for name in ("use_split_cross_attention", "use_quad_cross_attention")}
    monkeypatch.setitem(sys.modules, "comfy.cli_args", SimpleNamespace(args=SimpleNamespace(**names)))


@pytest.mark.parametrize("option", ["use_split_cross_attention", "use_quad_cross_attention"])
@pytest.mark.parametrize("family", _SPLIT)
def test_no_family_splits_under_an_option_that_goes_by_free_memory(monkeypatch, caplog, family, option):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    vae, entry = _SPLIT[family]
    video = torch.empty(1, 16, 21, 60, 104)
    _started_with(monkeypatch)
    route = _open(monkeypatch, vae, video, entry)
    assert route is not None and route.family.name == family and not caplog.records
    _started_with(monkeypatch, option)
    _CENSUS_TAKEN.clear()
    assert _open(monkeypatch, vae, video, entry) is None and not _CENSUS_TAKEN
    (line,) = [record.getMessage() for record in caplog.records]
    assert f"VAE decode not split ({family}, " in line and f"runs with --{option.replace('_', '-')}. ComfyUI's attention" in line


def test_turning_the_split_on_under_such_an_option_warns_once_and_promises_nothing(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_route, "install", lambda: None)
    monkeypatch.setattr(vae_decode_route, "_ARMED", None)
    _started_with(monkeypatch, "use_split_cross_attention")
    handle = _handle()
    for _ in range(2):  # the Init node runs again
        vae_decode_route.arm(handle)
    (line,) = caplog.records
    assert line.levelno == logging.WARNING
    assert "every decode stays on the driver: this driver's ComfyUI runs with --use-split-cross-attention" in line.getMessage()


def test_remote_ranks_skip_the_drivers_own_gpu(monkeypatch):
    monkeypatch.setattr(vae_decode_remote, "_driver_gpu_index", lambda: 0)
    hosts = (SimpleNamespace(name="head"), SimpleNamespace(name="sibling"))
    pair = _handle(world=2, gpus_per_host=1, config=SimpleNamespace(worker_args={}, source="c", hosts=hosts))
    monkeypatch.setattr("dgx_monarch.monarch_policy_io.driver_host", lambda config: "head")
    assert vae_decode_remote.remote_ranks(pair) == [1]
    monkeypatch.setattr("dgx_monarch.monarch_policy_io.driver_host", lambda config: "sibling")
    assert vae_decode_remote.remote_ranks(pair) == [0]
    monkeypatch.setattr("dgx_monarch.monarch_policy_io.driver_host", lambda config: "")
    assert vae_decode_remote.remote_ranks(pair) == [0, 1]
    local = _handle(world=4, gpus_per_host=4, config=SimpleNamespace(worker_args={}, source="", hosts=()))
    assert vae_decode_remote.remote_ranks(local) == [1, 2, 3]


def test_the_wire_shape():
    base = vae_decode_remote.request_base(
        MULTIDIM, {"folder": "vae", "name": "a.safetensors", "signature": "s", "metadata": {"k": "v"},
                   "dtype": "torch.bfloat16", "weight_fingerprint": "a" * 32}, environment(), torch.float32)
    assert set(base) == {"schema", "kind", "vae", "env", "output_dtype", "context"}
    base["census"] = evidence()["census"]
    assert base["schema"] == 4 and base["kind"] == MULTIDIM and base["output_dtype"] == "torch.float32"
    assert vae_decode_remote.request_base(H3_CHUNK, {}, {}, None)["output_dtype"] is None
    sent = {}

    class Endpoint:
        def call_one(self, request):
            sent.update(request)
            return "future"

    worker = SimpleNamespace(vae_decode=Endpoint())
    handle = _handle(world=2, gpus_per_host=1, workers=SimpleNamespace(
        extent=SimpleNamespace(labels=["hosts", "gpus"]), slice=lambda **coords: worker))
    latent = torch.zeros(1, 16, 5, 8, 8, dtype=torch.bfloat16)
    send = vae_decode_remote.sender(handle, None, base, [latent])
    calls = []
    import dgx_monarch.mesh_setup as mesh_setup

    original = mesh_setup.dispatch_endpoint
    try:
        mesh_setup.dispatch_endpoint = lambda handle, name, send_, setup_token=None: (
            calls.append((name, setup_token)) or send_())
        assert send(1, 0) == "future"
    finally:
        mesh_setup.dispatch_endpoint = original
    assert calls == [("vae_decode", None)]
    assert sent["unit"] == 0 and sent["input"] is latent and sent["input"].dtype == torch.bfloat16
    assert sent["strides"] == [5120, 320, 64, 8, 1]


def test_a_reply_is_used_only_as_the_expected_tensor():
    accept = vae_decode_remote.acceptor(torch.float32, lambda unit: (1, 3, None, None), census="abc", **destination())
    good = {"schema": 4, **destination(), "census": "abc", "ok": True, "unit": 2, "rank": 1, "host": "sibling", "output": torch.zeros(1, 3, 8, 9)}
    assert accept(good, 2) is None
    assert "declined: not the driver's file" in accept({**good, "ok": False, "reason": "not the driver's file"}, 2)
    assert "returned torch.float16" in accept({**good, "output": torch.zeros(1, 3, 8, 9, dtype=torch.float16)}, 2)
    assert "returned shape (1, 4, 8, 9)" in accept({**good, "output": torch.zeros(1, 4, 8, 9)}, 2)
    assert "without the current decode proof" in accept({**good, "schema": 2}, 2)
    assert "no CPU tensor" in accept({**good, "output": [1, 2]}, 2)


_REPLY_SHAPES = [(1, 3, 8, 9), (1, 3, 8, 9), (1, 3, 8, 9), (1, 3, 4, 4)]


def _made_for(unit, label=None):
    """A Worker's reply holding the tensor made for ``unit``, labelled ``label`` (the unit itself by default)."""
    return {"schema": 4, "ok": True, "census": "abc", **destination(), "host": "sibling", "unit": unit if label is None else label,
            "output": torch.full(_REPLY_SHAPES[unit], float(unit))}


def test_a_reply_counts_only_for_the_unit_that_was_asked():
    accept = vae_decode_remote.acceptor(torch.float32, _REPLY_SHAPES.__getitem__, census="abc", **destination())
    assert accept(_made_for(1), 1) is None
    assert "answered for unit 1 where unit 0 was asked" in accept(_made_for(1), 0)  # the same shape, another unit
    for label in (True, -3, 99, 1.0, "1"):
        assert f"answered for unit {label!r} where unit 1 was asked" in accept(_made_for(1, label), 1)
    unlabelled = {key: value for key, value in _made_for(1).items() if key != "unit"}
    assert "answered for unit None where unit 1 was asked" in accept(unlabelled, 1)
    # The shape is the asked unit's: unit 3 is smaller than the tensor made for unit 1.
    assert "returned shape (1, 3, 8, 9) for unit 3, expected (1, 3, 4, 4)" in accept(_made_for(1, 3), 3)


def _one_rank(reply_for):
    """The real pump and reply check for rank 1 over a real board; ``reply_for(unit)`` is the rank's answer."""
    board = UnitBoard(len(_REPLY_SHAPES))
    pump(board, 1, lambda _rank, unit: unit, lambda unit, _timeout_s: reply_for(unit),
         first_timeout_s=1, unit_timeout_s=1,
         accept=vae_decode_remote.acceptor(torch.float32, _REPLY_SHAPES.__getitem__, census="abc", **destination()),
         unwrap=lambda reply: reply["output"])
    return board


@pytest.mark.parametrize("reply_for", [
    lambda unit: _made_for(unit, 99),            # a unit the plan does not hold
    lambda unit: _made_for((unit + 1) % 3),      # another unit's tensor under that unit's own label
    lambda unit: _made_for(unit, True if unit == 1 else unit),  # True where unit 1 was asked
    lambda unit: _made_for(unit, unit - 4),      # the same place counted from the end
], ids=["out of range", "another unit", "a bool", "negative"])
def test_a_reply_for_another_unit_never_fills_a_unit_and_never_stalls_the_loop(reply_for):
    board = _one_rank(reply_for)
    assert [failure.rank for failure in board.stats.failures] == [1]
    started = time.monotonic()
    for unit in range(len(_REPLY_SHAPES)):
        remote, value = board.take(unit, max_wait_s=30)
        # A unit comes from the rank only as the tensor made for it; every other unit is decoded here.
        assert not remote or torch.equal(value, torch.full(_REPLY_SHAPES[unit], float(unit)))
    assert time.monotonic() - started < 5


def test_replies_for_the_units_asked_fill_them():
    board = _one_rank(_made_for)
    assert not board.stats.failures
    for unit in range(1, len(_REPLY_SHAPES)):
        remote, value = board.take(unit, max_wait_s=1)
        assert remote and torch.equal(value, torch.full(_REPLY_SHAPES[unit], float(unit)))


def test_the_vae_source_names_the_loader_file(monkeypatch, tmp_path):
    root = tmp_path / "vae"
    (root / "video").mkdir(parents=True)
    path = root / "video" / "wan.safetensors"
    model = torch.nn.Linear(2, 2)
    from safetensors.torch import save_file

    save_file({key: value.detach().contiguous() for key, value in model.state_dict().items()}, str(path))

    def load_vae_patcher(vae_path, metadata=None, device=None):
        return None

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_folder_paths = lambda folder: [str(root)] if folder == "vae" else []
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    vae = SimpleNamespace(vae_dtype=torch.bfloat16, first_stage_model=model,
                          patcher=SimpleNamespace(
                              cached_patcher_init=(load_vae_patcher, (str(path), {"config": "{}"}, None))))
    source = vae_decode_remote.vae_source(vae)
    assert isinstance(source, dict) and source["weight_fingerprint"]
    cheap = vae_decode_remote.vae_source(vae, digest=False)
    assert cheap == {key: value for key, value in source.items() if key != "weight_fingerprint"}
    assert source["folder"] == "vae" and source["name"] == "video/wan.safetensors"
    assert source["metadata"] == {"config": "{}"} and source["dtype"] == "torch.bfloat16"
    assert source["signature"] not in ("unreadable", "unstable")
    checkpoint = SimpleNamespace(patcher=SimpleNamespace(cached_patcher_init=(object, (str(path),), 2)))
    assert "did not come from a VAE loader file" in vae_decode_remote.vae_source(checkpoint)
    outside = SimpleNamespace(vae_dtype=torch.float16, patcher=SimpleNamespace(
        cached_patcher_init=(load_vae_patcher, (str(tmp_path / "elsewhere.safetensors"), None, None))))
    assert "outside ComfyUI's vae folders" in vae_decode_remote.vae_source(outside)


def test_the_decode_record_and_its_lines(caplog):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    record = DecodeRecord(family="minimax_h3", entry="decode", units=7, local=4, remote={1: 3}, seconds=33.1)
    record.split = True
    assert vae_decode_telemetry.info_line(record) == (
        "VAE decode split over 2 ranks (minimax_h3, VAE Decode): 7 units, 4 here, 3 on rank 1, 33.1 s")
    assert vae_decode_telemetry.warning_line(record) is None
    record.failures.append("rank 1: unit 6: TimeoutError: no reply")
    record.fallback = 1
    assert vae_decode_telemetry.warning_line(record).startswith(
        "Worker-assisted VAE decode fell back to this driver for 1 of 7 units, so the image is the one-host "
        "decode: rank 1: unit 6")
    vae_decode_telemetry.publish(record)
    assert "VAE decode split over 2 ranks" in caplog.text and "fell back to this driver" in caplog.text
    last = vae_decode_telemetry.last()
    assert last["ranks"] == 2 and last["remote"] == {"1": 3} and last["split"] is True
    render = vae_decode_telemetry.with_vae_decode({"last": {}})
    assert render["vae_decode"]["family"] == "minimax_h3"
    from dgx_monarch import telemetry

    assert any(event.get("kind") == "vae_decode" for event in telemetry.events_tail(16))


def test_a_decode_that_the_driver_takes_back_gives_that_reason_and_counts_the_workers_units(caplog):
    """The warning has room for one reason, and one Worker had failed before."""
    board = BoardStats(units=7, local=3, remote={1: 3, 2: 1}, fallback=1, failures=[RankFailure(2, "TimeoutError: no reply")])
    record = DecodeRecord(family="wan21", entry=DECODE_TILED)
    record.absorb(board)
    record.disown(board, "this driver's decoder changed while the decode ran")
    vae_decode_telemetry.publish(record)
    warning, = [entry.getMessage() for entry in caplog.records if entry.levelname == "WARNING"]
    assert warning == ("Worker-assisted VAE decode fell back to this driver for 5 of 7 units, so the image is the "
                       "one-host decode: this driver's decoder changed while the decode ran")
    row = vae_decode_telemetry.last()
    assert (row["local"], row["fallback"], row["remote"]) == (7, 5, {"1": 0, "2": 0})
    assert row["failures"][1] == "rank 2: TimeoutError: no reply"


@pytest.mark.parametrize("remote", [0, 1])
def test_a_cancelled_decode_is_not_reported_as_finished(monkeypatch, caplog, remote):
    """ComfyUI's interrupt leaves the unit loop, after a few of the 40 units."""
    class Interrupted(BaseException):
        pass

    finished = DecodeRecord(family="wan22", entry=DECODE_TILED, reason="one tile")
    vae_decode_telemetry.publish(finished)
    before = vae_decode_telemetry.last()
    route = _route_for(monkeypatch, SimpleNamespace(), MULTIDIM, _Sends(_tile_decode))
    board = UnitBoard(40)
    if remote:
        assert board.claim(1) == 39
        board.deliver(39, 1, "tile")
        assert board.take(39, max_wait_s=1) == (True, "tile")

    def decode():
        try:
            for unit in range(3):
                board.take(unit, max_wait_s=1)
            raise Interrupted
        finally:
            route.record.absorb(board.stats)

    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    caplog.clear()
    with pytest.raises(Interrupted):
        route.run(decode)
    line, = [record.getMessage() for record in caplog.records if "VAE decode" in record.getMessage()]
    assert line == ("VAE decode stopped before it finished (test, VAE Decode (Tiled)): Interrupted, "
                    f"with {3 + remote} of 40 units taken")
    assert vae_decode_telemetry.last() == before
    # Every reader of the events (dgxm top, the panel, the route) sees which of the two ended early.
    from dgx_monarch import telemetry

    done, stopped = [event for event in telemetry.events_tail(16) if event["kind"] == "vae_decode"][-2:]
    assert "stopped" not in done and stopped["stopped"] == "Interrupted" and stopped["units"] == 40
    route.record.failures.append("rank 1: lost")
    assert "one-host decode" not in vae_decode_telemetry.warning_line(route.record)


def test_each_tile_has_its_full_expected_shape_and_its_bytes_on_the_board():
    from dgx_monarch.vae_decode_plan import Geometry, multidim_output_shapes

    plan = [Geometry(0, (1, 16, 2, 8, 8), (1, 1, 1, 1, 1)), Geometry(5, (1, 16, 1, 6, 8), (1, 1, 1, 1, 1))]
    wan = (lambda a: max(0, a * 4 - 3), 8, 8)
    assert multidim_output_shapes(plan, wan, 3) == [(1, 3, 5, 64, 64), (1, 3, 1, 48, 64)]
    flat = [Geometry(0, (1, 4, 37, 53), (1, 1, 1, 1))]
    assert multidim_output_shapes(flat, 8, 3) == [(1, 3, 296, 424)]
    board = vae_decode_route._Route._board([(1, 3, 5, 64, 64), (1, 3, 1, 48, 64)], torch.float32)
    assert board._unit_bytes == [3 * 5 * 64 * 64 * 4, 3 * 48 * 64 * 4]
    assert board._budget == vae_decode_remote.REPLY_BUDGET_BYTES == 2 << 30
    bf16 = vae_decode_route._Route._board([(1, 3, 28, 768, 1344)], torch.bfloat16)
    assert bf16._unit_bytes == [3 * 28 * 768 * 1344 * 2]


class _Chunked:
    """The MiniMax H3 VAE's chunk loop in small: ``decode_temporal`` hands ``_adaptive_decode`` windows of
    five latent frames plus two of overlap and joins what comes back."""

    tokens_chunk_size, token_overlap, vae_ratio, vae_ratio_t = 5, 2, 1, 1
    decoder = SimpleNamespace(out_channels=3)

    def modules(self):
        return iter([self])

    def _decode_temporal_chunks(self, tokens):
        return (-tokens) % self.tokens_chunk_size, -(-tokens // self.tokens_chunk_size)

    def _adaptive_decode(self, z, frames=slice(None)):
        # Multiplies and adds only: each is rounded the same way in any vector width or memory layout.
        return z[:, :3] * 0.5 + z[:, 3:6]

    def decode_temporal(self, z, output_buffer=None):
        pad, chunks = self._decode_temporal_chunks(z.shape[2])
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        step, span = self.tokens_chunk_size, self.tokens_chunk_size + self.token_overlap
        return torch.cat([self._adaptive_decode(z[:, :, index * step:index * step + span])[:, :, :step]
                          for index in range(chunks)], dim=2)


_Chunked.__module__, _Chunked.__qualname__ = "comfy.ldm.minimax.vae", "MiniMaxH3VideoVAE"


def _h3_vae():
    return SimpleNamespace(first_stage_model=_Chunked(), latent_dim=3, handles_tiling=True, not_video=False,
                           upscale_index_formula=None, latent_channels=24, spacial_compression_decode=lambda: 16)


def _same_bytes(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


@pytest.mark.parametrize("name", ["decode_temporal", "_adaptive_decode"])
def test_an_h3_vae_object_another_extension_patched_decodes_here_and_keeps_its_patch(monkeypatch, caplog, name):
    """The split replaces these two methods on the VAE object and calls the class's own, so a
    replacement another extension put there would be bypassed. Such a decode stays here: its result
    is the patched decode's, bytes for bytes, and the patch is still on the object afterwards."""
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    vae = _h3_vae()
    fsm = vae.first_stage_model
    stock = getattr(type(fsm), name)

    def patched(z, *args, **kwargs):
        return stock(fsm, z, *args, **kwargs) + 0.25

    setattr(fsm, name, patched)
    torch.manual_seed(5)
    z = torch.randn(1, 24, 12, 4, 4)
    expected = fsm.decode_temporal(z)
    assert not _same_bytes(expected, _Chunked().decode_temporal(z))  # the patch changes the picture

    def decode(self, samples_in):
        return self.first_stage_model.decode_temporal(samples_in)

    monkeypatch.setattr(vae_decode_route, "_ARMED", object())
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: _handle())
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda _vae: {"folder": "vae", "name": "h3.safetensors"})
    monkeypatch.setattr("dgx_monarch.vae_decode_env.describe", lambda _vae: {"vae_class": "x"})
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_args: pytest.fail("a unit left this driver"))
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    routed = vae_decode_route._entry_wrapper(decode, DECODE)(vae, z)
    assert _same_bytes(routed, expected)
    assert fsm.__dict__.get(name) is patched
    lines = [record.getMessage() for record in caplog.records if record.name == "dgx_monarch.vae_decode"]
    assert len(lines) == 1 and lines[0].startswith("VAE decode not split (") and name in lines[0], lines
    # Without the patch the same object splits again.
    delattr(fsm, name)
    assert classify(vae)[0] is not None


def test_the_h3_shadow_puts_back_what_the_vae_object_held():
    fsm = _Chunked()
    held = lambda z, output_buffer=None: "held"  # noqa: E731 - an instance attribute, as a patch is
    fsm.decode_temporal = held
    route = SimpleNamespace(vae=SimpleNamespace(first_stage_model=fsm), split_h3=lambda *a, **k: "split",
                            _reviewed=lambda *_a: True, _h3_hook=None)
    with vae_decode_route._Route._h3_shadow(route):
        assert fsm.decode_temporal(None) == "split"
    assert fsm.__dict__["decode_temporal"] is held
    del fsm.decode_temporal
    with vae_decode_route._Route._h3_shadow(route):
        assert fsm.decode_temporal(None) == "split"
    assert "decode_temporal" not in fsm.__dict__


class _Sends:
    """One simulated rank whose sender reads its unit's input the way the real one does, on the pump's thread."""

    def __init__(self, compute, fail_build=()):
        self.compute, self.fail_build = compute, set(fail_build)
        self.inputs = None
        self.at_start = None
        self.built: list[tuple[int, str]] = []

    def sender(self, handle, token, base, inputs):
        if not base.get("piece"):
            self.inputs = inputs
            self.at_start = isinstance(inputs, (list, tuple))  # every input already built and held

        def send(rank, unit):
            if unit in self.fail_build:
                raise MemoryError(f"no room for the input of unit {unit}")
            latent = inputs[unit]
            if not base.get("piece"):
                self.built.append((unit, threading.current_thread().name))
            return {"schema": 4, "ok": True, "unit": unit, "host": "sibling", "census": digest(base["census"]),
                    **vae_decode_remote.address(handle, rank, base["context"]),
                    "output": self.compute(latent)}
        return send

    @staticmethod
    def waiter(handle):
        return lambda reply, _timeout_s: reply


def _route_for(monkeypatch, vae, kind, simulated):
    from dgx_monarch.vae_decode_families import Family

    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    source = {"folder": "vae", "name": "x.safetensors", "signature": "s"}
    route = vae_decode_route._Route(_handle(), Family("test", kind, frozenset({DECODE, DECODE_TILED})), vae, [1],
                                    source, environment(), DecodeRecord(family="test", entry=DECODE_TILED), evidence()["census"])
    route._weighed_source = {**source, "weight_fingerprint": "w"}  # a stand-in VAE has no file to weigh
    return route


def _row_loop(samples, function, tile, overlap, upscale_amount, out_channels, output_device, downscale=False,
              index_formulas=None, pbar=None):
    """A tile loop in one dimension, with the stock loop's arguments: each tile is a view of ``samples``."""
    return torch.cat([function(samples[..., start:start + tile[0]])
                      for start in range(0, samples.shape[-1], tile[0])], dim=-1)


def _tile_arguments(samples, function):
    return {"samples": samples, "function": function, "tile": (8,), "overlap": 0, "upscale_amount": 1,
            "out_channels": 3, "output_device": "cpu", "downscale": False, "index_formulas": None, "pbar": None}


def _slow_once(function, delay_s=0.3):
    """Hold the driver on its first unit so the simulated rank claims before the loop moves on."""
    state = {"first": True}

    def held(x):
        if state.pop("first", False):
            time.sleep(delay_s)
        return function(x)
    return held


def _tile_decode(x):
    return x[:, :3].to(torch.float32) * 0.5 + 0.125


@pytest.mark.parametrize("kind", [MULTIDIM, H3_CHUNK])
def test_simulated_tile_and_window_workers_have_no_production_permission(monkeypatch, kind):
    peer = _Sends(_tile_decode)
    vae = (_h3_vae() if kind == H3_CHUNK else
           SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32))
    route = _route_for(monkeypatch, vae, kind, peer)
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("unreviewed unit dispatched"))
    if kind == H3_CHUNK:
        z = torch.arange(24 * 23, dtype=torch.float32).reshape(1, 24, 23, 1, 1)
        expected = vae.first_stage_model.decode_temporal(z)
        result = route.split_h3(vae.first_stage_model, z)
    else:
        args = _tile_arguments(torch.arange(256, dtype=torch.float32).reshape(1, 4, 64), _tile_decode)
        expected = _row_loop(**args)
        result = route.split_multidim(_row_loop, args)
    assert _same_bytes(result, expected)
    assert not peer.built and not route.record.remote and not route.record.failures
    assert len(route._notes) == 1 and "unreviewed" in route._notes[0]


def test_a_tile_input_is_built_when_a_rank_claims_it_and_none_for_a_tile_decoded_here(monkeypatch):
    """Nothing is built before the split starts: a rank's pump builds its unit's input when it sends
    it, under the stock inference mode the latent was made in, and the output keeps the unsplit bytes."""
    from vae_decode_witness import driver_example

    with torch.inference_mode():
        torch.manual_seed(3)
        samples = torch.randn(1, 4, 64)
        stock = _row_loop(**_tile_arguments(samples, _tile_decode))
        simulated = _Sends(_tile_decode)
        vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
        route = _route_for(monkeypatch, vae, MULTIDIM, simulated)
        operation = _slow_once(_tile_decode)
        driver_example(monkeypatch, vae, simulated, _row_loop, operation)
        split = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(split, stock)
    assert simulated.at_start is False
    remote = sum(route.record.remote.values())
    assert 1 <= remote <= len(simulated.built) < route.record.units == 8
    assert all(thread.startswith("dgxm-vae-decode-rank") for _unit, thread in simulated.built)
    assert not route.record.failures


def test_an_input_that_cannot_be_built_retires_the_rank_and_the_decode_keeps_its_bytes(monkeypatch):
    from vae_decode_witness import driver_example

    torch.manual_seed(3)
    samples = torch.randn(1, 4, 64)
    stock = _row_loop(**_tile_arguments(samples, _tile_decode))
    vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    from dgx_monarch import vae_decode_plan

    real = vae_decode_plan.multidim_input

    def no_room(source, geometry, dtype):
        if geometry.offset // 8 % 8 == 6:  # the seventh tile along the row
            raise MemoryError("no room for a tile input")
        return real(source, geometry, dtype)

    monkeypatch.setattr(vae_decode_plan, "multidim_input", no_room)
    simulated = _Sends(_tile_decode)
    route = _route_for(monkeypatch, vae, MULTIDIM, simulated)
    operation = _slow_once(_tile_decode)
    driver_example(monkeypatch, vae, simulated, _row_loop, operation)
    split = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(split, stock)
    assert len(route.record.failures) == 1 and "could not send unit 6: MemoryError" in route.record.failures[0]
    assert route.record.local + sum(route.record.remote.values()) == route.record.units == 8
    # A second tile loop in the same decode asks that rank nothing: it stays retired.
    sent, remote = list(simulated.built), dict(route.record.remote)
    operation = _slow_once(_tile_decode)
    driver_example(monkeypatch, vae, simulated, _row_loop, operation)
    again = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(again, stock) and simulated.built == sent and route.record.remote == remote
    assert route.record.units == 16 and len(route.record.failures) == 1


def test_a_latent_that_cannot_be_copied_to_host_memory_decodes_here_with_the_stock_bytes(monkeypatch):
    """The host copy of a device latent is made before any rank is asked. One that fails for want of
    room costs the split and nothing else."""
    from dgx_monarch import vae_decode_plan
    from vae_decode_witness import driver_example

    torch.manual_seed(4)
    samples = torch.randn(1, 4, 64)
    stock = _row_loop(**_tile_arguments(samples, _tile_decode))
    vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)

    def no_copy(latent, dtype=None):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

    monkeypatch.setattr(vae_decode_plan, "host_latent", no_copy)
    simulated = _Sends(_tile_decode)
    route = _route_for(monkeypatch, vae, MULTIDIM, simulated)
    review = driver_example(monkeypatch, vae, simulated, _row_loop, _tile_decode)
    with pytest.raises(AssertionError):
        review(vae, MULTIDIM, _row_loop, _slow_once(_tile_decode))
    with pytest.raises(AssertionError):
        review(SimpleNamespace(), MULTIDIM, _row_loop, _tile_decode)
    split = route.split_multidim(_row_loop, _tile_arguments(samples, _tile_decode))
    assert _same_bytes(split, stock)
    assert simulated.built == [] and not route.record.remote and not route.record.failures
    assert any("could not be copied to host memory (RuntimeError" in note for note in route._notes)


def test_an_h3_window_input_is_cut_when_a_rank_claims_it(monkeypatch):
    from vae_decode_witness import h3_example

    torch.manual_seed(9)
    z = torch.randn(1, 24, 23, 4, 4)
    fsm = _Chunked()
    stock = fsm.decode_temporal(z)
    worker = _Chunked()
    simulated = _Sends(worker._adaptive_decode)
    route = _route_for(monkeypatch, SimpleNamespace(first_stage_model=fsm), H3_CHUNK, simulated)
    slow = _slow_once(functools.partial(_Chunked._adaptive_decode, fsm))
    monkeypatch.setattr(_Chunked, "_adaptive_decode", lambda self, z, frames=slice(None): slow(z))
    h3_example(monkeypatch, route.vae, simulated)
    split = route.split_h3(fsm, z)
    assert _same_bytes(split, stock)
    assert simulated.at_start is False
    assert 1 <= sum(route.record.remote.values()) <= len(simulated.built) < route.record.units == 5
    assert all(thread.startswith("dgxm-vae-decode-rank") for _unit, thread in simulated.built)
    # Each read cuts the window again and keeps nothing: the bytes of the stock loop's own window.
    pad = z[:, :, -1:].repeat(1, 1, 2, 1, 1)
    window = torch.cat([z, pad], dim=2)[:, :, 20:27]
    assert _same_bytes(simulated.inputs[4], window) and simulated.inputs[4] is not simulated.inputs[4]
    assert "_adaptive_decode" not in fsm.__dict__


def test_a_latent_on_a_device_is_copied_to_host_memory_once_with_its_own_layout():
    """Pump threads do no device work: the decode thread copies a device latent once, cast first as
    the stock decode casts, and the latent's own tile geometry cuts the same bytes from the copy."""
    from dgx_monarch.vae_decode_plan import host_latent, multidim_input, multidim_plan

    torch.manual_seed(2)
    base = torch.randn(2, 4, 64, 3)
    samples = base[..., 1].transpose(0, 1)[:, :, ::2].transpose(0, 1)  # a view with strides of its own
    assert not samples.is_contiguous() and host_latent(samples, torch.bfloat16) is samples
    plan = multidim_plan(_row_loop, samples, tile=(8,), overlap=0, upscale_amount=1, out_channels=3,
                         downscale=False, index_formulas=None)
    casts = []

    def cast(dtype):
        casts.append(dtype)
        return samples.to(dtype)

    on_device = SimpleNamespace(device=SimpleNamespace(type="cuda"), shape=samples.shape, stride=samples.stride,
                                to=cast)
    for dtype in (torch.float32, torch.bfloat16):
        casts.clear()
        host = host_latent(on_device, dtype)
        assert casts == [dtype] and host.device.type == "cpu" and host.dtype == dtype
        assert tuple(host.stride()) == tuple(samples.stride()) and host is not samples
        assert len(plan) == 4
        for geometry in plan:
            assert _same_bytes(multidim_input(host, geometry, dtype), multidim_input(samples, geometry, dtype))


def test_the_real_sender_builds_a_units_input_at_its_send_and_none_before(monkeypatch):
    """The sender itself, not a stand-in: making it reads no input, and each ``send`` builds the one
    unit it was asked for, once, on the thread that sends."""
    import dgx_monarch.mesh_setup as mesh_setup
    from dgx_monarch.vae_decode_plan import AtClaim

    built, sent = [], []

    def build(unit):
        built.append((unit, threading.current_thread().name))
        return torch.full((1, 2), float(unit))

    class Endpoint:
        def call_one(self, request):
            sent.append((request["unit"], request["input"]))
            return "future"

    worker = SimpleNamespace(vae_decode=Endpoint())
    handle = _handle(world=2, gpus_per_host=1, workers=SimpleNamespace(
        extent=SimpleNamespace(labels=["hosts", "gpus"]), slice=lambda **coords: worker))
    monkeypatch.setattr(mesh_setup, "dispatch_endpoint", lambda handle, name, send_, setup_token=None: send_())
    send = vae_decode_remote.sender(handle, None, evidence(), AtClaim(4, build))
    assert built == []
    answers = []
    pump_thread = threading.Thread(target=lambda: answers.append(send(1, 2)), name="a-pump")
    pump_thread.start()
    pump_thread.join()
    assert answers == ["future"] and built == [(2, "a-pump")]
    assert send(1, 0) == "future"
    assert built == [(2, "a-pump"), (0, threading.current_thread().name)]
    assert [unit for unit, _input in sent] == [2, 0]
    assert all(torch.equal(value, torch.full((1, 2), float(unit))) for unit, value in sent)


def _marked_host_copy(monkeypatch):
    """Stand in for the one host copy: a CPU tensor no cut of the original latent could hold."""
    from dgx_monarch import vae_decode_plan

    calls = []

    def host_latent(latent, dtype=None):
        calls.append(threading.current_thread().name)
        return (latent if dtype is None else latent.to(dtype)) + 100.0

    monkeypatch.setattr(vae_decode_plan, "host_latent", host_latent)
    return calls


def test_every_tile_input_is_cut_from_the_one_host_copy_made_on_the_calling_thread(monkeypatch):
    """A pump does no device work: a tile sent to a Worker comes from the host copy, never from the
    caller's latent, and the copy is made once, before any pump could read it."""
    from dgx_monarch.vae_decode_plan import multidim_input, multidim_inputs, multidim_plan

    calls = _marked_host_copy(monkeypatch)
    torch.manual_seed(21)
    samples = torch.randn(1, 4, 64)
    plan = multidim_plan(_row_loop, samples, tile=(8,), overlap=0, upscale_amount=1, out_channels=3,
                         downscale=False, index_formulas=None)
    inputs = multidim_inputs(samples, plan, torch.float32)
    assert calls == [threading.current_thread().name]
    read = []
    reader = threading.Thread(target=lambda: read.extend(inputs[unit] for unit in range(len(inputs))), name="a-pump")
    reader.start()
    reader.join()
    assert calls == [threading.current_thread().name] and len(read) == len(plan) > 1
    for geometry, tile in zip(plan, read, strict=True):
        assert _same_bytes(tile, multidim_input(samples + 100.0, geometry, torch.float32))
        assert not _same_bytes(tile, multidim_input(samples, geometry, torch.float32))


def test_every_h3_window_input_is_cut_from_the_one_host_copy_made_on_the_calling_thread(monkeypatch):
    """The same for the MiniMax H3 chunks: the driver's own windows are the latent's, a Worker's are
    cut from the host copy of the padded latent."""
    from dgx_monarch.vae_decode_plan import h3_units

    calls = _marked_host_copy(monkeypatch)
    torch.manual_seed(22)
    z = torch.randn(1, 24, 23, 4, 4)
    windows, inputs = h3_units(_Chunked(), z)
    assert calls == [threading.current_thread().name]
    read = []
    reader = threading.Thread(target=lambda: read.extend(inputs[unit] for unit in range(len(inputs))), name="a-pump")
    reader.start()
    reader.join()
    assert calls == [threading.current_thread().name] and len(read) == len(windows) == 5
    padded = torch.cat([z, z[:, :, -1:].repeat(1, 1, 2, 1, 1)], dim=2)
    for index, (window, sent) in enumerate(zip(windows, read, strict=True)):
        mine = padded[:, :, index * 5:index * 5 + 7]
        assert _same_bytes(window, mine)  # the driver's own window is the latent's
        assert _same_bytes(sent, mine + 100.0) and sent.is_contiguous()
