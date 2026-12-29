"""Real ComfyUI: a Worker-assisted VAE decode is byte-identical to the stock tiled decode.

The reference is ComfyUI's own one-host tiled decode. These tests run it, then
run the split (vae_decode_route.py) on the same latent with simulated Worker
ranks: threads that compute each unit they claim with the same deterministic
fake decode, exactly as a Worker would with the same VAE file, dtype and
attention. Every case compares bytes (``same_bytes``):

* ``comfy.utils.tiled_scale_multidim`` for 1-D, 2-D and 3-D tiles, odd sizes,
  overlaps, a batch of two, the Wan and MiniMax H3 index formulas, a single
  tile, more ranks than tiles and more tiles than ranks;
* the stock decode function from ``VAE.decode_tiled_3d`` through the installed
  wrappers, which is the path VAE Decode (Tiled) takes;
* MiniMax H3's own chunked decode (``MiniMaxH3VideoVAE.decode``), with and
  without the preallocated output buffer VAE Decode passes;
* fail-open: a rank that raises, declines, answers in the wrong dtype or
  never answers, and a plan that the stock loop leaves;
* what stays on the driver on ComfyUI 0.44.0 and later: the Sol-H3-VAE
  decoder and the p-h3-image VAE (one INFO line each), and a VAE whose compute
  dtype the VAE Compute Dtype node set, whose decode a Worker's VAE built in
  that dtype does not reproduce. These skip on a ComfyUI without them.

What a hardware leg must still show: that a GB10 Worker's real decode of a
unit equals the driver's (docs/VALIDATION.md, Worker-assisted VAE decode).
Skipped where ComfyUI is not importable, as in the ordinary CI job; the
comfy-canary job runs it against comfy master and the newest release.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import H3_ADDITIONS_RELEASE, H3_IMAGE_RELEASE, H3_RELEASE, skip_or_fail
from dgx_monarch import vae_decode_env, vae_decode_piece, vae_decode_remote, vae_decode_route
from dgx_monarch.vae_decode_census import digest
from dgx_monarch.vae_decode_families import H3_CHUNK, MULTIDIM, Family, classify
from dgx_monarch.vae_decode_protocol import with_input
from dgx_monarch.vae_decode_telemetry import DecodeRecord
from module_location_helpers import from_checkout
from vae_decode_wire_helpers import evidence

_DECODE_HERE = vae_decode_piece.decode_here


def _comfy_dir() -> str | None:
    resolved = optional_comfy_dir()
    return str(resolved) if resolved is not None else None


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


def same_bytes(left, right) -> bool:
    """Byte identity: dtype, shape and every byte, NaN payloads included."""
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


@pytest.fixture(scope="module")
def comfy():
    """Import real comfy on its CPU path, then put sys.modules back as found."""
    configured = comfy_dir_configured()
    comfy_dir = _comfy_dir()
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    # Each isolated import represents a new process and its first revision capture.
    prior = vae_decode_env._LOADED_COMFY
    vae_decode_env._LOADED_COMFY = []
    for name in preserved:
        sys.modules.pop(name, None)
    original_path = list(sys.path)
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    original_argv = sys.argv
    try:
        sys.argv = ["pytest-vae-decode-split", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_dir):
                pytest.skip("no ComfyUI checkout on sys.path")
            import comfy.options as options
            options.enable_args_parsing()
            import comfy.sd as sd
            import comfy.utils as utils
            try:
                import comfy.ldm.minimax.vae as minimax
            except ModuleNotFoundError as exc:
                if exc.name in {"comfy.ldm", "comfy.ldm.minimax", "comfy.ldm.minimax.vae"}:
                    skip_or_fail(options, f"MiniMax H3 VAE ({exc.name})", since=H3_RELEASE)
                raise
        finally:
            sys.argv = original_argv
        yield SimpleNamespace(utils=utils, sd=sd, minimax=minimax, options=options, comfy_dir=comfy_dir,
                              tiled=utils.tiled_scale_multidim, decode_tiled_3d=sd.VAE.decode_tiled_3d)
    finally:
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        vae_decode_env._LOADED_COMFY = prior
        sys.path[:] = original_path


def _sizes(shape, factors):
    out = []
    for size, factor in zip(shape, factors, strict=True):
        out.append(round(factor(size)) if callable(factor) else round(factor * size))
    return out


def _fake_decode(factors, out_channels=3):
    """Deterministic, per-sample and per-element: a stand-in for a VAE decoder."""
    def decode(x):
        mixed = torch.stack([torch.tanh(x[:, c % x.shape[1]] * (0.7 + 0.1 * c) + 0.05 * c)
                             for c in range(out_channels)], dim=1)
        sizes = _sizes(x.shape[2:], factors)
        up = torch.nn.functional.interpolate(mixed.float(), size=sizes, mode="nearest").to(mixed.dtype)
        ramp = torch.linspace(0.9, 1.1, up.shape[-1], dtype=up.dtype)
        return up * ramp
    return decode


class _Ranks:
    """Simulated Worker ranks: each claimed unit is computed in a thread, as a Worker would."""

    def __init__(self, compute, *, fail=None, delay_s=0.0):
        self.compute = compute
        self.fail = fail or (lambda rank, unit: None)
        self.delay_s = delay_s
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
        self.seen: list[tuple[int, int]] = []

    def sender(self, handle, token, base, inputs):
        def send(rank, unit):
            fail = None if base.get("piece") else self.fail  # the test piece passes, so a unit meets the failure
            if fail is not None:
                self.seen.append((rank, unit))
            return self.pool.submit(self._reply, fail, rank, unit, inputs[unit],
                                    {**vae_decode_remote.address(handle, rank, base["context"]),
                                     "census": digest(base["census"])})
        return send

    def _reply(self, fail, rank, unit, latent, base):
        time.sleep(self.delay_s)
        failure = fail(rank, unit) if fail is not None else None
        if isinstance(failure, BaseException):
            raise failure
        if failure == "decline":
            return {"schema": 4, **base, "ok": False, "unit": unit, "host": "sibling",
                    "reason": "this host's vae/x.safetensors is not the driver's file"}
        output = self.compute(latent)
        if failure == "dtype":
            output = output.to(torch.float16)
        if failure == "size":
            output = output[..., :-1].contiguous()  # right batch, channels and dtype; one column short
        return {"schema": 4, **base, "ok": True, "unit": unit, "host": "sibling", "output": output}

    def waiter(self, handle):
        return lambda future, timeout_s: future.result(timeout=timeout_s)


def _handle(world=2):
    return SimpleNamespace(
        lock=threading.RLock(), setup_key=("topology",), worker_args_key=("policy",), setup_generation=4,
        setup_cleanup_state=None, defunct=False, teardown_complete=False, world=world, gpus_per_host=1,
        config=SimpleNamespace(worker_args={"worker_vae_decode": "auto"}, source="cluster.toml", hosts=()))


def _route(vae, kind, ranks, world=None):
    family = Family("test", kind, frozenset({"decode", "decode_tiled"}))
    route = vae_decode_route._Route(_handle(world or len(ranks) + 1), family, vae, list(ranks),
                                    {"folder": "vae", "name": "x.safetensors", "signature": "s"},
                                    evidence()["env"], DecodeRecord(family="test", entry="decode_tiled"),
                                    evidence()["census"])
    if getattr(getattr(vae, "patcher", None), "cached_patcher_init", None) is None:
        # A VAE no loader built has no file to digest; the ranks these tests ask are simulated.
        route._weighed_source = {**route.source, "weight_fingerprint": "simulated"}
    return route


@pytest.fixture
def ranks(monkeypatch):
    holder = {}

    def install(simulated):
        monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
        monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
        holder["ranks"] = simulated
        return simulated

    yield install
    if "ranks" in holder:
        holder["ranks"].pool.shutdown(wait=True)


def _slow_first(function, delay_s=0.5):
    """Hold the driver on unit 0 so the simulated ranks claim before it moves on."""
    calls = {"n": 0}

    def wrapped(a):
        calls["n"] += 1
        if calls["n"] == 1:
            time.sleep(delay_s)
        return function(a)
    return wrapped


# (shape, tile, overlap, upscale_amount, index_formulas, dtype)
CASES = {
    "2d": ((1, 4, 37, 53), (16, 16), 4, 8, None, torch.float32),
    "2d-batch2-bf16": ((2, 4, 29, 41), (12, 20), 3, 8, None, torch.bfloat16),
    "1d": ((1, 8, 301), (64,), 16, 4, None, torch.float32),
    "3d-wan": ((1, 16, 13, 23, 31), (5, 8, 8), (1, 2, 2), (lambda a: max(0, a * 4 - 3), 8, 8), (4, 8, 8),
               torch.bfloat16),
    "3d-h3-formulas": ((1, 24, 17, 9, 11), (7, 4, 4), (1, 1, 1),
                       (lambda a: max(1, (a - 2) // 5 * 17 + 5), 16, 16), (4, 16, 16), torch.float32),
    "3d-odd-overlap": ((1, 6, 9, 19, 17), (4, 7, 6), (2, 3, 1), (lambda a: max(0, a * 4 - 3), 8, 8), (4, 8, 8),
                       torch.float32),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("remote", [1, 3])
def test_multidim_split_is_byte_identical_to_stock(comfy, ranks, case, remote, monkeypatch):
    from vae_decode_witness import driver_example

    shape, tile, overlap, upscale, formulas, dtype = CASES[case]
    torch.manual_seed(7)
    samples = torch.randn(shape)
    dims = len(tile)
    factors = list(upscale) if isinstance(upscale, tuple) else [upscale] * dims
    fake = _fake_decode(factors)
    function = lambda a: fake(a.to(dtype)).to(dtype=torch.float32)  # noqa: E731 - the stock lambda's shape
    stock = comfy.tiled(samples, function, tile=tile, overlap=overlap, upscale_amount=upscale, out_channels=3,
                        output_device="cpu", index_formulas=formulas)
    vae = SimpleNamespace(vae_dtype=dtype, vae_output_dtype=lambda: torch.float32)
    simulated = ranks(_Ranks(lambda latent: fake(latent).to(torch.float32)))
    route = _route(vae, MULTIDIM, range(1, remote + 1))
    callback = _slow_first(function)
    driver_example(monkeypatch, vae, simulated, comfy.tiled, callback)
    split = route.split_multidim(comfy.tiled, {
        "samples": samples, "function": callback, "tile": tile, "overlap": overlap,
        "upscale_amount": upscale, "out_channels": 3, "output_device": "cpu", "downscale": False,
        "index_formulas": formulas, "pbar": None})
    assert same_bytes(split, stock)
    assert route.record.units > 1 and sum(route.record.remote.values()) >= 1
    assert route.record.local + sum(route.record.remote.values()) == route.record.units
    assert not route.record.failures


def test_more_ranks_than_tiles_and_a_single_tile(comfy, ranks, monkeypatch):
    from vae_decode_witness import driver_example

    samples = torch.randn(1, 4, 20, 12)
    fake = _fake_decode([8, 8])
    function = lambda a: fake(a).to(torch.float32)  # noqa: E731
    vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    simulated = ranks(_Ranks(lambda latent: fake(latent).to(torch.float32)))
    two = {"samples": samples, "function": _slow_first(function), "tile": (12, 12), "overlap": 4,
           "upscale_amount": 8, "out_channels": 3, "output_device": "cpu", "downscale": False,
           "index_formulas": None, "pbar": None}
    route = _route(vae, MULTIDIM, [1, 2, 3, 4])
    driver_example(monkeypatch, vae, simulated, comfy.tiled, two["function"])
    assert same_bytes(route.split_multidim(comfy.tiled, two), comfy.tiled(**{**two, "function": function}))
    assert route.record.units == 2 and route.record.local == 1 and sum(route.record.remote.values()) == 1
    single = {**two, "tile": (64, 64)}
    route = _route(vae, MULTIDIM, [1])
    assert same_bytes(route.split_multidim(comfy.tiled, single), comfy.tiled(**{**single, "function": function}))
    assert route.record.units == 0 and route._notes == ["the tiled decode is one tile here, so there is nothing to split"]


@pytest.mark.parametrize("failure", ["raise", "decline", "dtype", "silent"])
def test_a_failing_rank_falls_back_with_the_stock_bytes(comfy, ranks, monkeypatch, caplog, failure):
    from vae_decode_witness import driver_example

    samples = torch.randn(1, 4, 37, 41)
    fake = _fake_decode([8, 8])
    function = lambda a: fake(a).to(torch.float32)  # noqa: E731
    vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    monkeypatch.setattr(vae_decode_remote, "FIRST_UNIT_TIMEOUT_S", 0.5)
    monkeypatch.setattr(vae_decode_remote, "UNIT_TIMEOUT_S", 0.5)

    def fail(rank, unit):
        if failure == "raise":
            return RuntimeError("actor on the sibling died")
        if failure == "silent":
            time.sleep(1.5)
        return failure if failure in ("decline", "dtype") else None

    simulated = ranks(_Ranks(lambda latent: fake(latent).to(torch.float32), fail=fail))
    arguments = {"samples": samples, "function": _slow_first(function), "tile": (12, 12), "overlap": 4,
                 "upscale_amount": 8, "out_channels": 3, "output_device": "cpu", "downscale": False,
                 "index_formulas": None, "pbar": None}
    route = _route(vae, MULTIDIM, [1])
    driver_example(monkeypatch, vae, simulated, comfy.tiled, arguments["function"])
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    split = route.split_multidim(comfy.tiled, arguments)
    assert same_bytes(split, comfy.tiled(**{**arguments, "function": function}))
    assert route.record.failures and route.record.failures[0].startswith("rank 1: ")
    assert sum(route.record.remote.values()) == 0
    from dgx_monarch.vae_decode_telemetry import publish

    publish(route.record)
    assert "Worker-assisted VAE decode fell back to this driver for" in caplog.text


@pytest.mark.parametrize("exiting", [True, False], ids=["exiting", "not_exiting"])
def test_a_decode_under_way_at_exit_decodes_here_and_logs_nothing(comfy, monkeypatch, exiting):
    """Through the real sender, the unit schedule and the decode's record. The
    driver begins to exit while a Worker-assisted decode is split: the sender
    sends no unit (driver_exit.refuse_new_call), every unit decodes on this
    driver, the image is the stock decode, and the record logs nothing; before,
    it warned "fell back to this driver for N of N units". The render under way
    gets its image if the process lives long enough, and no Worker is asked.
    Not exiting, a unit whose send fails still names the fallback at WARNING."""
    from dgx_monarch import driver_exit, mesh_setup
    from dgx_monarch.vae_decode_telemetry import publish
    from vae_decode_witness import driver_example

    flag = threading.Event()
    monkeypatch.setattr(driver_exit, "_EXITING", flag)
    sent: list[str] = []

    def dispatch(_handle, endpoint, _send, **_kwargs):
        sent.append(endpoint)
        raise RuntimeError("actor on the sibling died")

    monkeypatch.setattr(mesh_setup, "dispatch_endpoint", dispatch)
    monkeypatch.setattr(vae_decode_remote, "_worker", lambda _handle, _rank: SimpleNamespace())
    kept: list[logging.LogRecord] = []
    keep = logging.Handler()
    keep.emit = kept.append  # type: ignore[method-assign]
    logger = logging.getLogger("dgx_monarch.vae_decode")
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, keep])
    samples = torch.randn(1, 4, 37, 41)
    fake = _fake_decode([8, 8])
    function = lambda a: fake(a).to(torch.float32)  # noqa: E731
    vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    arguments = {"samples": samples, "function": function, "tile": (12, 12), "overlap": 4,
                 "upscale_amount": 8, "out_channels": 3, "output_device": "cpu", "downscale": False,
                 "index_formulas": None, "pbar": None}
    route = _route(vae, MULTIDIM, [1])
    proof = evidence()
    route.env, route.census, route._weighed_source = proof["env"], proof["census"], proof["vae"]
    driver_example(monkeypatch, vae, dispatch, comfy.tiled, function, endpoint=(mesh_setup, "dispatch_endpoint"))
    if exiting:
        flag.set()
    split = route.split_multidim(comfy.tiled, arguments)
    publish(route.record)
    assert same_bytes(split, comfy.tiled(**arguments))
    assert sum(route.record.remote.values()) == 0 and route.record.failures
    loud = [record.getMessage() for record in kept if record.levelno >= logging.WARNING]
    if exiting:
        assert sent == [] and kept == [], [record.getMessage() for record in kept]
        return
    assert sent and any("fell back to this driver" in text for text in loud), loud


@pytest.mark.parametrize("exiting", [True, False], ids=["exiting", "not_exiting"])
def test_a_decode_that_starts_at_exit_stays_here_unlogged(comfy, monkeypatch, exiting):
    """A decode that starts once the driver is exiting is not routed: no armed
    mesh is looked up, nothing is logged, and ComfyUI's own decode runs here.
    Not exiting, the route is planned as before (here it finds no live mesh and
    says so at INFO)."""
    from dgx_monarch import driver_exit

    flag = threading.Event()
    monkeypatch.setattr(driver_exit, "_EXITING", flag)
    looked: list[int] = []
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: looked.append(1))
    monkeypatch.setattr(vae_decode_route, "classify",
                        lambda _vae: (Family("test", MULTIDIM, frozenset({"decode_tiled"})), ""))
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    kept: list[logging.LogRecord] = []
    keep = logging.Handler()
    keep.emit = kept.append  # type: ignore[method-assign]
    logger = logging.getLogger("dgx_monarch.vae_decode")
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, keep])
    if exiting:
        flag.set()
    assert vae_decode_route._open(SimpleNamespace(), torch.randn(1, 4, 64, 64), "decode_tiled") is None
    if exiting:
        assert looked == [] and kept == []
        return
    assert looked == [1] and any("no live DGX Monarch mesh" in r.getMessage() for r in kept)


@pytest.mark.parametrize("case", ["2d", "3d-wan"])
def test_a_wrong_size_reply_is_refused_before_the_stock_blend(comfy, ranks, case, monkeypatch):
    from vae_decode_witness import driver_example

    shape, tile, overlap, upscale, formulas, dtype = CASES[case]
    torch.manual_seed(17)
    samples = torch.randn(shape)
    factors = list(upscale) if isinstance(upscale, tuple) else [upscale] * len(tile)
    fake = _fake_decode(factors)
    function = lambda a: fake(a.to(dtype)).to(dtype=torch.float32)  # noqa: E731
    arguments = {"samples": samples, "function": _slow_first(function), "tile": tile, "overlap": overlap,
                 "upscale_amount": upscale, "out_channels": 3, "output_device": "cpu", "downscale": False,
                 "index_formulas": formulas, "pbar": None}
    vae = SimpleNamespace(vae_dtype=dtype, vae_output_dtype=lambda: torch.float32)
    simulated = ranks(_Ranks(lambda latent: fake(latent).to(torch.float32), fail=lambda rank, unit: "size"))
    route = _route(vae, MULTIDIM, [1])
    driver_example(monkeypatch, vae, simulated, comfy.tiled, arguments["function"])
    split = route.split_multidim(comfy.tiled, arguments)
    assert same_bytes(split, comfy.tiled(**{**arguments, "function": function}))
    assert sum(route.record.remote.values()) == 0
    assert "returned shape" in route.record.failures[0] and "expected (1, 3," in route.record.failures[0]


def test_a_tight_reply_budget_keeps_the_stock_bytes_and_its_bound(comfy, ranks, monkeypatch):
    from vae_decode_witness import driver_example

    shape, tile, overlap, upscale, formulas, dtype = CASES["3d-wan"]
    torch.manual_seed(19)
    samples = torch.randn(shape)
    fake = _fake_decode(list(upscale))
    function = lambda a: fake(a.to(dtype)).to(dtype=torch.float32)  # noqa: E731
    arguments = {"samples": samples, "function": _slow_first(function), "tile": tile, "overlap": overlap,
                 "upscale_amount": upscale, "out_channels": 3, "output_device": "cpu", "downscale": False,
                 "index_formulas": formulas, "pbar": None}
    from dgx_monarch.vae_decode_plan import multidim_output_shapes, multidim_plan

    plan = multidim_plan(comfy.tiled, samples, tile=tile, overlap=overlap, upscale_amount=upscale,
                         out_channels=3, downscale=False, index_formulas=formulas)
    largest = max(4 * int(torch.tensor(s).prod()) for s in multidim_output_shapes(plan, upscale, 3))
    monkeypatch.setattr(vae_decode_remote, "REPLY_BUDGET_BYTES", 2 * largest)
    vae = SimpleNamespace(vae_dtype=dtype, vae_output_dtype=lambda: torch.float32)
    simulated = ranks(_Ranks(lambda latent: fake(latent).to(torch.float32), delay_s=0.01))
    route = _route(vae, MULTIDIM, [1, 2])
    driver_example(monkeypatch, vae, simulated, comfy.tiled, arguments["function"])
    split = route.split_multidim(comfy.tiled, arguments)
    assert same_bytes(split, comfy.tiled(**{**arguments, "function": function}))
    assert len(plan) > 4 and sum(route.record.remote.values()) >= 1 and not route.record.failures
    assert 0 < route.record.peak_reply_bytes <= 2 * largest


def test_a_plan_the_stock_loop_leaves_decodes_the_rest_here(comfy, ranks, monkeypatch):
    from dgx_monarch import vae_decode_plan
    from vae_decode_witness import driver_example

    real_plan = vae_decode_plan.multidim_plan

    def shifted(*args, **kwargs):
        plan = real_plan(*args, **kwargs)
        first = plan[1]
        return [plan[0], vae_decode_plan.Geometry(first.offset + 1, first.size, first.stride), *plan[2:]]

    monkeypatch.setattr(vae_decode_plan, "multidim_plan", shifted)
    samples = torch.randn(1, 4, 33, 33)
    fake = _fake_decode([8, 8])
    function = lambda a: fake(a).to(torch.float32)  # noqa: E731
    vae = SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32)
    simulated = ranks(_Ranks(lambda latent: fake(latent).to(torch.float32)))
    arguments = {"samples": samples, "function": function, "tile": (12, 12), "overlap": 4, "upscale_amount": 8,
                 "out_channels": 3, "output_device": "cpu", "downscale": False, "index_formulas": None,
                 "pbar": None}
    route = _route(vae, MULTIDIM, [1])
    driver_example(monkeypatch, vae, simulated, comfy.tiled, arguments["function"])
    assert same_bytes(route.split_multidim(comfy.tiled, arguments), comfy.tiled(**{**arguments}))
    assert any("left the plan" in failure for failure in route.record.failures)
    assert route.record.local + sum(route.record.remote.values()) == route.record.units


class _FakeVae:
    """The attributes VAE.decode_tiled_3d reads, around a deterministic decoder."""

    def __init__(self, dtype, head_channels=3):
        self.first_stage_model = SimpleNamespace(
            decode=_fake_decode([lambda a: max(0, a * 4 - 3), 8, 8], head_channels))
        self.conv_out_channels = head_channels
        self.vae_dtype = dtype
        self.device = torch.device("cpu")
        self.output_device = torch.device("cpu")
        self.upscale_ratio = (lambda a: max(0, a * 4 - 3), 8, 8)
        self.upscale_index_formula = (4, 8, 8)
        self.output_channels = 3
        self.process_output = lambda image: image

    def vae_output_dtype(self):
        return torch.float32


def test_synthetic_operations_inside_the_stock_tile_loop_stay_local(comfy, monkeypatch):
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("fake tile dispatched"))
    samples = torch.arange(4 * 20 * 12, dtype=torch.float32).reshape(1, 4, 20, 12)
    arguments = {"samples": samples, "function": _fake_decode([8, 8]), "tile": (12, 12), "overlap": 4,
                 "upscale_amount": 8, "out_channels": 3, "output_device": "cpu", "downscale": False,
                 "index_formulas": None, "pbar": None}
    route = _route(SimpleNamespace(vae_dtype=torch.float32, vae_output_dtype=lambda: torch.float32), MULTIDIM, [1])
    assert same_bytes(route.split_multidim(comfy.tiled, arguments), comfy.tiled(**arguments))
    assert len(route._notes) == 1 and "unreviewed" in route._notes[0]
    assert not route.record.remote and not route.record.failures


def test_the_stock_decode_tiled_3d_path_splits_through_the_installed_wrappers(comfy, ranks, monkeypatch):
    from vae_decode_witness import driver_example

    vae_decode_route.install()
    vae_decode_route.install()  # keyed: a second install stacks nothing
    assert not getattr(comfy.utils.tiled_scale_multidim.__wrapped__, "_dgxm_vae_decode_route", False)
    fake = _FakeVae(torch.bfloat16)
    samples = torch.randn(1, 16, 9, 21, 27)
    stock = comfy.decode_tiled_3d(fake, samples, tile_t=4, tile_x=8, tile_y=8, overlap=(1, 2, 2))
    with monkeypatch.context() as check:
        check.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("fake decoder dispatched"))
        local = _route(fake, MULTIDIM, [1])
        actual = local.run(lambda: comfy.decode_tiled_3d(fake, samples, tile_t=4, tile_x=8, tile_y=8, overlap=(1, 2, 2)))
        assert same_bytes(actual, stock) and not local.record.remote and "unreviewed" in local.record.reason
    simulated = ranks(_Ranks(lambda latent: fake.first_stage_model.decode(latent).to(torch.float32), delay_s=0.0))
    route = _route(fake, MULTIDIM, [1])
    driver_example(monkeypatch, fake, simulated, comfy.tiled, fake.first_stage_model.decode,
                   caller=comfy.decode_tiled_3d)
    split = route.run(lambda: comfy.sd.VAE.decode_tiled_3d(fake, samples, tile_t=4, tile_x=8, tile_y=8,
                                                          overlap=(1, 2, 2)))
    assert same_bytes(split, stock)
    assert route.record.units > 1 and route.record.local + sum(route.record.remote.values()) == route.record.units
    assert simulated.seen and all(rank == 1 for rank, _unit in simulated.seen)
    assert sum(route.record.remote.values()) >= 1 and not route.record.failures


def test_a_mask_vaes_one_channel_tiles_come_from_the_workers(comfy, ranks, monkeypatch):
    """FlowRVS's mask VAE decodes one channel, which ComfyUI's loop spreads over its three channel buffer."""
    from vae_decode_witness import driver_example

    vae_decode_route.install()
    fake = _FakeVae(torch.bfloat16, head_channels=1)
    samples = torch.randn(1, 16, 9, 21, 27)
    stock = comfy.decode_tiled_3d(fake, samples, tile_t=4, tile_x=8, tile_y=8, overlap=(1, 2, 2))
    simulated = ranks(_Ranks(lambda latent: fake.first_stage_model.decode(latent).to(torch.float32)))
    route = _route(fake, MULTIDIM, [1])
    driver_example(monkeypatch, fake, simulated, comfy.tiled, fake.first_stage_model.decode,
                   caller=comfy.decode_tiled_3d)
    split = route.run(lambda: comfy.sd.VAE.decode_tiled_3d(fake, samples, tile_t=4, tile_x=8, tile_y=8,
                                                          overlap=(1, 2, 2)))
    assert same_bytes(split, stock) and split.shape[1] == 3
    assert sum(route.record.remote.values()) >= 1 and not route.record.failures


class _Decoder(torch.nn.Module):
    """What decode_output_shape reads off the real ViT decoder."""

    out_channels = 3


def _h3(comfy, dtype=torch.float32):
    """The real MiniMax H3 VAE class with 64 px tiles and a fake per-tile decoder."""
    fsm = comfy.minimax.MiniMaxH3VideoVAE(encoder=False, decoder=False, tile_size=64, tile_overlap_min=16)
    fsm.decoder = _Decoder()

    def pixels(z):
        mixed = torch.stack([torch.tanh(z[:, c] * 0.9 + z[:, c + 3] * 0.2) for c in range(3)], dim=1)
        up = mixed.repeat_interleave(4, dim=2).repeat_interleave(16, dim=3).repeat_interleave(16, dim=4)
        return up * torch.linspace(0.95, 1.05, up.shape[-1], dtype=up.dtype)

    slow = {"armed": False}

    def first_slow(z):
        # Once armed, hold the next call (the driver's chunk 0) so a simulated
        # rank claims a chunk first, however loaded the machine is.
        if slow["armed"]:
            slow["armed"] = False
            time.sleep(0.5)
        return pixels(z)

    fsm._decode_pixels = first_slow
    fsm.arm_slow_first = lambda: slow.update(armed=True)
    return fsm.to(dtype)


@pytest.mark.parametrize("tokens", [12, 27])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("buffered", [False, True])
def test_h3_chunked_decode_split_is_byte_identical(comfy, ranks, tokens, dtype, buffered, monkeypatch):
    from vae_decode_witness import h3_example

    torch.manual_seed(11)
    z = torch.randn(1, 24, tokens, 6, 7).to(dtype)
    driver, worker = _h3(comfy, dtype), _h3(comfy, dtype)
    shape = driver.decode_output_shape(z.shape)
    if buffered:
        stock = torch.empty(shape)
        driver.decode(z, output_buffer=stock)
    else:
        stock = driver.decode(z)
    simulated = ranks(_Ranks(lambda window: type(worker)._adaptive_decode(worker, window), delay_s=0.05))
    route = _route(SimpleNamespace(first_stage_model=driver), H3_CHUNK, [1])
    h3_example(monkeypatch, route.vae, simulated)
    driver.arm_slow_first()
    if buffered:
        split = torch.full(shape, float("nan"))
        route.run(lambda: driver.decode(z, output_buffer=split))
    else:
        split = route.run(lambda: driver.decode(z))
    assert same_bytes(split, stock)
    assert "decode_temporal" not in driver.__dict__ and "_adaptive_decode" not in driver.__dict__
    assert route.record.units == driver._decode_temporal_chunks(tokens)[1]
    assert route.record.local + sum(route.record.remote.values()) == route.record.units
    assert sum(route.record.remote.values()) >= 1


def test_an_h3_decoder_that_changes_itself_gives_the_picture_of_comfyui_alone(comfy, ranks, monkeypatch):
    """The driver's test piece shows the change, so it decodes every chunk, from the decoder as it was before."""
    from vae_decode_witness import h3_example

    def counting():
        fsm = _h3(comfy)
        fsm.register_buffer("counter", torch.zeros(()))
        pixels = fsm._decode_pixels
        fsm._decode_pixels = lambda z: pixels(z) + fsm.counter.add_(0.01)
        return fsm

    driver, alone, worker = counting(), counting(), counting()
    z = torch.randn(1, 24, 27, 6, 7, generator=torch.Generator().manual_seed(5))
    simulated = ranks(_Ranks(lambda window: type(worker)._adaptive_decode(worker, window)))
    route = _route(SimpleNamespace(first_stage_model=driver, device=torch.device("cpu")), H3_CHUNK, [1])
    h3_example(monkeypatch, route.vae, simulated)
    monkeypatch.setattr(vae_decode_piece, "decode_here", _DECODE_HERE)  # h3_example puts another in its place
    driver.arm_slow_first()
    with torch.inference_mode():
        assert same_bytes(route.run(lambda: driver.decode(z)), alone.decode(z))
    assert not simulated.seen and route.record.local == route.record.units > 1
    assert "changed its own buffer counter while it decoded the test piece" in route.record.reason


class _Full:
    """A small H3 decoder on a machine whose memory runs out in one chunk, until ComfyUI starts again in tiles.

    ``change`` is what the decoder does to itself after each tile.
    """

    def __init__(self, comfy, chunk, change=lambda fsm: None, error=torch.OutOfMemoryError):
        self.mm, self.fsm, self.chunk = comfy.sd.model_management, _h3(comfy), chunk
        self.full, self.part, self.ended = chunk is not None, 0, 0
        fsm, pixels, finalize = self.fsm, self.fsm._decode_pixels, self.fsm._finalize_pixels
        fsm.scale = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
        fsm.scale.weight.fill_(0.5)
        fsm.register_buffer("counter", torch.zeros(()))
        fsm.register_buffer("spare", torch.zeros(1))

        def decode(z):
            out = pixels(z) * fsm.scale.weight.float() + fsm.counter
            change(fsm)
            return out

        def written(part):  # ComfyUI's loop calls it for each chunk, whoever decoded that
            self.part += 1
            if self.full and self.part > self.chunk:
                self.part, self.ended = 0, self.ended + 1
                raise error("no room")
            return finalize(part)

        fsm._decode_pixels, fsm._finalize_pixels = decode, written

    def decode(self, z, between=lambda: None):
        """As ``comfy.sd.VAE.decode`` does it, with the load of the weights before the second attempt."""
        try:
            return self.fsm.decode(z, output_buffer=torch.empty(self.fsm.decode_output_shape(z.shape)))
        except Exception as exc:
            self.mm.raise_non_oom(exc)
        self.full = False
        self.fsm.scale.weight.data = self.fsm.scale.weight.data.clone()
        between()
        return self.fsm.decode_tiled(z, tile_x=16, tile_y=16, overlap=4)


H3_CHANGES = {
    "nothing": lambda fsm: None,
    "buffer counter": lambda fsm: fsm.counter.add_(0.01),
    "weight scale.weight": lambda fsm: fsm.scale.half(),
    "buffer spare": lambda fsm: fsm.spare.untyped_storage().resize_(0),  # it cannot be given back, and no picture needs it
    "a move": lambda fsm: setattr(fsm.scale.weight, "data", fsm.scale.weight.data.clone()),
}


@pytest.mark.parametrize("chunk", ["first", "last"])
@pytest.mark.parametrize("change", H3_CHANGES)
def test_an_h3_decode_that_goes_on_in_tiles_after_the_memory_ran_out(comfy, ranks, monkeypatch, change, chunk):
    """The tiles split too, unless the decoder is no longer the one that the Worker has. The picture is always ComfyUI's."""
    from torch.multiprocessing.reductions import StorageWeakRef

    from vae_decode_witness import h3_example

    z = torch.randn(1, 24, 27, 6, 7, generator=torch.Generator().manual_seed(5))
    chunks = _h3(comfy)._decode_temporal_chunks(27)[1]
    driver, alone = (_Full(comfy, 0 if chunk == "first" else chunks - 1, H3_CHANGES[change]) for _ in range(2))
    fsm, worker = driver.fsm, _Full(comfy, None).fsm
    simulated = ranks(_Ranks(lambda window: type(worker)._adaptive_decode(worker, window)))
    route = _route(SimpleNamespace(first_stage_model=fsm), H3_CHUNK, [1])
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: {**route.source, "weight_fingerprint": "simulated"})
    h3_example(monkeypatch, route.vae, simulated)
    fsm.arm_slow_first()
    old, asked = StorageWeakRef(fsm.scale.weight.untyped_storage()), []

    def between():
        asked.append(len(simulated.seen))
        assert old.expired()  # so ComfyUI gets the memory of the old weights back
        fsm.arm_slow_first()

    with torch.inference_mode():
        assert same_bytes(route.run(lambda: driver.decode(z, between)), alone.decode(z))
    assert fsm.scale.weight.dtype == alone.fsm.scale.weight.dtype and torch.equal(fsm.counter, alone.fsm.counter)
    assert asked[0] and (len(simulated.seen) > asked[0]) is (change == "nothing")
    if change == "nothing":
        assert not route.record.failures and not route.record.reason and route.record.units == 2 * chunks
        return
    said = "the decoder's weight scale.weight was moved in memory" if change == "a move" else f"the decoder changed its own {change}"
    assert route.record.reason.startswith(f"{said} in a pass that ended with an error")
    assert any("decodes every unit again" in line for line in route.record.failures) is (
        chunk == "last" and change not in ("a move", "buffer spare"))


def test_a_cancel_in_an_h3_decoder_that_changes_itself_ends_the_decode_at_once(comfy, ranks, monkeypatch):
    """No chunk is decoded again for a picture that nobody wants, and the next decode finds the decoder as this one did."""
    from vae_decode_witness import h3_example

    cancel, chunks = comfy.sd.model_management.InterruptProcessingException, _h3(comfy)._decode_temporal_chunks(27)[1]
    driver, worker = _Full(comfy, chunks - 1, H3_CHANGES["buffer counter"], error=cancel), _Full(comfy, None).fsm
    simulated = ranks(_Ranks(lambda window: type(worker)._adaptive_decode(worker, window)))
    route = _route(SimpleNamespace(first_stage_model=driver.fsm), H3_CHUNK, [1])
    h3_example(monkeypatch, route.vae, simulated)
    driver.fsm.arm_slow_first()
    with torch.inference_mode(), pytest.raises(cancel):
        route.run(lambda: driver.decode(torch.randn(1, 24, 27, 6, 7)))
    assert simulated.seen and driver.ended == 1 and not driver.fsm.counter


def test_h3_still_and_a_failing_rank_keep_the_stock_bytes(comfy, ranks, monkeypatch):
    from vae_decode_witness import h3_example

    z = torch.randn(1, 24, 27, 6, 7)
    driver, worker = _h3(comfy), _h3(comfy)
    stock = driver.decode(z)
    with monkeypatch.context() as check:
        check.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("fake H3 pixels dispatched"))
        local = _route(SimpleNamespace(first_stage_model=driver), H3_CHUNK, [1])
        assert same_bytes(local.run(lambda: driver.decode(z)), stock)
        assert not local.record.remote and "unreviewed" in local.record.reason
        assert "decode_temporal" not in vars(driver) and "_adaptive_decode" not in vars(driver)
    simulated = ranks(_Ranks(lambda window: type(worker)._adaptive_decode(worker, window),
                             fail=lambda rank, unit: RuntimeError("sibling lost") if unit >= 3 else None))
    route = _route(SimpleNamespace(first_stage_model=driver), H3_CHUNK, [1])
    h3_example(monkeypatch, route.vae, simulated)
    driver.arm_slow_first()
    assert same_bytes(route.run(lambda: driver.decode(z)), stock)
    assert route.record.failures and "sibling lost" in route.record.failures[0]
    still = torch.randn(1, 24, 1, 6, 7)
    route = _route(route.vae, H3_CHUNK, [1])
    assert same_bytes(route.run(lambda: driver.decode(still)), driver.decode(still))
    assert route.record.units == 0 and not route.record.split


# The Wan 2.1 VAE, and the Wan 2.2 VAE the TI2V 5B template loads: 48 latent
# channels and a 16x spatial ratio, still one tile per call of the stock decode.
REAL_VAE_FILES = [("wan_2.1_vae.safetensors", 16), ("wan2.2_vae.safetensors", 48),
                  ("wan21_flow_rvs_mask_vae_bf16.safetensors", 16), ("qwen_image_vae.safetensors", 16)]


@pytest.mark.parametrize("name, channels", REAL_VAE_FILES)
def test_a_real_vae_file_splits_through_the_stock_decode_and_the_worker_body(comfy, ranks, name, channels):
    """End to end on CPU: Load VAE's object, the installed wrappers, and a rank running the real ``run()``.

    The rank builds its own VAE from the same file by name, checks its
    signature and decodes each unit it claims, as a Worker does; only Monarch
    transport is simulated. Skipped where the file is absent, as in CI.
    """
    import folder_paths

    from dgx_monarch.actor import vae_decode

    if folder_paths.get_full_path("vae", name) is None:
        pytest.skip(f"no models/vae/{name} in this ComfyUI checkout")
    loader = __import__("nodes").VAELoader()
    vae = loader.load_vae(name)[0]
    family, why = classify(vae)
    assert family is not None and family.kind == MULTIDIM, why
    worker = SimpleNamespace(rank=1, world=2, _setup_key=("topology",), _active_worker_args={}, uma_reserve_gb=0.0)
    gpu = threading.Lock()  # the actor's GPU lock: one unit at a time

    class _WorkerRanks(_Ranks):
        def sender(self, handle, token, base, inputs):
            def send(rank, index):
                request = with_input({**base, **vae_decode_remote.address(handle, rank, base["context"]),
                                      "unit": index}, inputs[index])

                def run():
                    with gpu:
                        return vae_decode.run(worker, request)
                return self.pool.submit(run)
            return send

    ranks(_WorkerRanks(compute=None))
    vae_decode_route.install()
    torch.manual_seed(13)
    latent = torch.randn(1, channels, 3, 12, 12)
    tiled = {"tile_x": 8, "tile_y": 8, "overlap": 2, "tile_t": 2, "overlap_t": 1}
    with torch.inference_mode():
        stock = vae.decode_tiled(latent, **tiled)
        route = _route(vae, MULTIDIM, [1])
        route.source = vae_decode_remote.vae_source(vae)
        from dgx_monarch.vae_decode_census import census
        from dgx_monarch.vae_decode_env import describe

        route.env = describe(vae)
        route.census = census(vae)
        split = route.run(lambda: vae.decode_tiled(latent, **tiled))
    vae_decode.drop_resident(worker)
    assert same_bytes(split, stock)
    assert sum(route.record.remote.values()) >= 1 and not route.record.failures


def test_stock_seams_the_split_replays(comfy):
    """The canary half: the stock names, signatures and decode lambdas the split depends on."""
    import inspect

    assert list(inspect.signature(comfy.tiled).parameters) == list(vae_decode_route._SPLIT_ARGUMENTS)
    source = inspect.getsource(comfy.sd.VAE.decode_tiled_3d)
    assert "self.first_stage_model.decode(a.to(self.vae_dtype).to(self.device)).to(dtype=self.vae_output_dtype())" in source
    assert "comfy.utils.tiled_scale_multidim(" in source
    temporal = inspect.getsource(comfy.minimax.MiniMaxH3VideoVAE.decode_temporal)
    assert "self._adaptive_decode(clip_z)" in temporal
    assert "self._decode_temporal_chunks(z.shape[2])" in temporal
    decode = inspect.getsource(comfy.minimax.MiniMaxH3VideoVAE.decode)
    assert "self.decode_temporal(z, output_buffer)" in decode
    if hasattr(comfy.minimax.MiniMaxH3VideoVAE, "decode_noncausal"):
        # The Sol-H3-VAE path never reaches decode_temporal, which the split shadows.
        assert "if self.noncausal:\n            return self.decode_noncausal(z, output_buffer)" in decode
    # vae_decode_remote.vae_source names the file from the loader's reload factory.
    assert list(inspect.signature(comfy.sd.load_vae_patcher).parameters)[:3] == ["vae_path", "metadata", "device"]
    assert comfy.comfy_dir is not None
    loader = os.path.join(comfy.comfy_dir, "nodes.py")
    with open(loader, encoding="utf-8") as handle:
        assert "cached_patcher_init = (comfy.sd.load_vae_patcher, (vae_path, metadata, None))" in handle.read()


def test_the_sol_h3_and_p_h3_image_vaes_stay_on_the_driver_with_one_info_line(comfy, caplog):
    import inspect

    if "noncausal_decoder" not in inspect.signature(comfy.minimax.MiniMaxH3VideoVAE.__init__).parameters:
        skip_or_fail(comfy.options, "MiniMaxH3VideoVAE(noncausal_decoder=...) (Sol-H3-VAE)",
                     since=H3_ADDITIONS_RELEASE)
    if not hasattr(comfy.minimax, "PH3ImageVAE"):
        skip_or_fail(comfy.options, "comfy.ldm.minimax.vae.PH3ImageVAE", since=H3_ADDITIONS_RELEASE)
    fsm = comfy.minimax.MiniMaxH3VideoVAE(encoder=False, decoder=False, noncausal_decoder=True)
    fsm.decoder = _Decoder()
    sol = SimpleNamespace(first_stage_model=fsm, handles_tiling=True, latent_dim=3, not_video=False)
    family, why = classify(sol)
    assert family is None and "Sol-H3-VAE" in why
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    assert vae_decode_route._open(sol, torch.zeros(1, 24, 12, 6, 7), "decode") is None
    lines = [record.getMessage() for record in caplog.records if "not split" in record.getMessage()]
    assert len(lines) == 1 and "Sol-H3-VAE" in lines[0], lines
    # PH3ImageVAE builds the full H3 encoder; the check reads only its class and flags.
    image = comfy.minimax.PH3ImageVAE.__new__(comfy.minimax.PH3ImageVAE)
    torch.nn.Module.__init__(image)
    vae = SimpleNamespace(first_stage_model=image, handles_tiling=True, latent_dim=3, not_video=True)
    family, why = classify(vae)
    assert family is None and "p-h3-image" in why
    caplog.clear()
    assert vae_decode_route._open(vae, torch.zeros(1, 24, 1, 6, 7), "decode") is None
    lines = [record.getMessage() for record in caplog.records if "not split" in record.getMessage()]
    assert len(lines) == 1 and "p-h3-image" in lines[0], lines


def test_the_minimax_h3_image_vae_stays_on_the_driver(comfy, caplog):
    """ComfyUI 0.45.0's MiniMax-H3-Image VAE is an H3 video VAE subclass with one
    still frame; the split declines it with one INFO line, as for p-h3-image."""
    import inspect

    image_class = getattr(comfy.minimax, "MiniMaxH3ImageVAE", None)
    if image_class is None:
        skip_or_fail(comfy.options, "comfy.ldm.minimax.vae.MiniMaxH3ImageVAE", since=H3_IMAGE_RELEASE)
    assert comfy.minimax.MiniMaxH3VideoVAE in image_class.__mro__
    # The loader flags the VAE a still decoder on the same branch that builds it.
    source = inspect.getsource(comfy.sd.VAE.__init__)
    built = source.index("MiniMaxH3ImageVAE(")
    assert "self.not_video = True" in source[source.rindex("decoder.proj_out.weight", 0, built):built]
    # MiniMaxH3ImageVAE builds the full H3 encoder; the check reads only its class and flags.
    image = image_class.__new__(image_class)
    torch.nn.Module.__init__(image)
    vae = SimpleNamespace(first_stage_model=image, handles_tiling=True, latent_dim=3, not_video=True)
    family, why = classify(vae)
    assert family is None and "MiniMaxH3ImageVAE decodes single frames" in why
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    assert vae_decode_route._open(vae, torch.zeros(1, 24, 1, 6, 7), "decode") is None
    lines = [record.getMessage() for record in caplog.records if "not split" in record.getMessage()]
    assert len(lines) == 1 and "MiniMaxH3ImageVAE" in lines[0], lines


def _tiny_vae_file(comfy, tmp_path):
    """A small real AutoencoderKL, its weights in a file under a vae folder."""
    from safetensors.torch import save_file

    config = {"params": {"embed_dim": 4, "ddconfig": {
        "double_z": True, "z_channels": 4, "resolution": 64, "in_channels": 3, "out_ch": 3, "ch": 32,
        "ch_mult": [1, 1, 1, 1], "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0}}}
    shapes = comfy.sd.VAE(sd={}, config=config, device=torch.device("cpu"), dtype=torch.float32)
    generator = torch.Generator().manual_seed(3)
    state = {key: torch.randn(value.shape, generator=generator) * 0.05
             for key, value in shapes.first_stage_model.state_dict().items()}
    folder = tmp_path / "vae"
    folder.mkdir()
    path = folder / "tiny.safetensors"
    save_file(state, str(path))

    def loaded(dtype):
        vae = comfy.sd.VAE(sd=dict(state), config=config, device=torch.device("cpu"), dtype=dtype)
        # What VAELoader records, and what vae_source names the file from.
        vae.patcher.cached_patcher_init = (comfy.sd.load_vae_patcher, (str(path), None, None))
        return vae
    return folder, loaded


def test_a_vae_compute_dtype_clone_stays_on_the_driver(comfy, tmp_path, monkeypatch):
    """The node's clone keeps the loader's weights and patches the compute dtype; a Worker cannot match it."""
    try:
        import comfy_extras.nodes_model_advanced as nodes_model_advanced
    except ModuleNotFoundError as exc:
        if exc.name in {"comfy_extras", "comfy_extras.nodes_model_advanced"}:
            skip_or_fail(comfy.options, f"VAEComputeDtype ({exc.name})", since=H3_ADDITIONS_RELEASE)
        raise
    VAEComputeDtype = getattr(nodes_model_advanced, "VAEComputeDtype", None)
    if VAEComputeDtype is None or not hasattr(comfy.sd.VAE, "clone"):
        skip_or_fail(comfy.options, "VAEComputeDtype or comfy.sd.VAE.clone", since=H3_ADDITIONS_RELEASE)
    import folder_paths

    folder, loaded = _tiny_vae_file(comfy, tmp_path)
    _paths, extensions = folder_paths.folder_names_and_paths["vae"]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae", ([str(folder)], extensions))
    driver = loaded(torch.bfloat16)
    clone = VAEComputeDtype.execute(driver, "fp32").args[0]
    assert vae_decode_remote.vae_source(driver)["dtype"] == "torch.bfloat16"
    assert isinstance(vae_decode_remote.vae_source(VAEComputeDtype.execute(driver, "default").args[0]), dict)
    why = vae_decode_remote.vae_source(clone)
    assert isinstance(why, str) and "VAE Compute Dtype" in why and "torch.float32" in why
    # Why it declines: a Worker builds the file in the dtype it is sent, fp32
    # here, while the clone computes in fp32 over bf16 weights.
    latent = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(4))
    with torch.inference_mode():
        assert not same_bytes(clone.decode(latent), loaded(torch.float32).decode(latent))
        assert same_bytes(driver.decode(latent), loaded(torch.bfloat16).decode(latent))
