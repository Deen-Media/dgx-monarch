"""Real ComfyUI: the driver and each Worker compare one small decode before a Worker's first unit.

``vae_decode_piece.py`` compares a result where the other checks read code,
settings and weights. The Worker here is a second process that the pack's own
start sets up, or a thread that answers as one. Skipped where ComfyUI is not
importable.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.utils.checkpoint

import vae_piece_helpers as change
from dgx_monarch import vae_decode_piece, vae_decode_remote, vae_decode_telemetry
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_families import H3_CHUNK, MULTIDIM
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_split_comfy import _fake_decode, _Ranks, _route, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_two_processes import ranks as ranks
from test_vae_decode_two_processes import worker as worker
from vae_decode_witness import driver_example
from vae_two_process_helpers import as_served, in_prompt, save_for_load_vae

_DECODE_HERE = vae_decode_piece.decode_here
DIFFERS = "its test piece differs from this driver's"


@pytest.fixture
def ltx(comfy, vae_folder, wrappers, ranks, worker, monkeypatch, caplog):
    """An LTX VAE file both processes load, and a decode of it inside a prompt with its stock result."""
    channels = save_for_load_vae("ltx", vae_folder / "small.safetensors")
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    as_served(monkeypatch)
    latent = torch.randn(1, channels, 3, 12, 12, generator=torch.Generator().manual_seed(3))

    def node():
        vae = load_vae("small.safetensors")
        stock = comfy.sd.VAE.decode_tiled.__wrapped__(vae, latent, **TILED)
        return vae.decode_tiled(latent, **TILED), stock, vae_decode_telemetry.last()

    worker.ask("drop")
    yield lambda: in_prompt(node)
    worker.ask("call", change.heal)
    worker.ask("drop")


def test_an_equal_pair_splits_and_logs_what_the_piece_took(ltx, caplog):
    image, stock, record = ltx()
    assert record["split"] and record["remote"]["1"] and not record["failures"]
    assert same_bytes(image, stock)
    assert set(record["piece_seconds"]) == {"driver", "1"} and all(record["piece_seconds"].values())
    line, = (r.getMessage() for r in caplog.records if "VAE decode split" in r.getMessage())
    took = r"\d+\.\d\d s here, \d+\.\d\d s on rank 1"
    assert re.search(f"; test piece {took}$", line), line


def test_a_process_that_has_trained_with_torchs_checkpoint_splits(ltx):
    """LTX's decoder names that function, and torch leaves a mark on it at the first call, as ComfyUI's training nodes make."""
    torch.utils.checkpoint.checkpoint(torch.square, torch.ones(2), use_reentrant=False)
    image, stock, record = ltx()
    assert record["split"] and record["remote"]["1"] and same_bytes(image, stock)


@pytest.mark.parametrize("spoil", [
    change.mode_after_the_checks, change.patch_model_with_a_blind_digest, change.library_that_reads_the_environment])
def test_a_worker_that_computes_other_values_gets_no_unit(ltx, worker, caplog, spoil):
    """Every check of code, settings and weights passes in these cases; the test piece alone tells them apart."""
    worker.ask("call", spoil)
    image, stock, record = ltx()
    assert same_bytes(image, stock)
    assert not record["split"] and not any(record["remote"].values())
    failure, = record["failures"]
    assert failure.startswith(f"rank 1: {DIFFERS}"), failure
    warning, = (r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert failure in warning and "\n" not in warning
    assert all(word in warning for word in ("ComfyUI", "torch", "NVIDIA driver", "start flags"))
    # Both digests, so that a difference seen once can be compared with a later one.
    theirs, mine = re.search(r"differs from this driver's \((\w{12}) there, (\w{12}) here\)", warning).groups()
    assert theirs != mine
    line, = (r.getMessage() for r in caplog.records if "VAE decode not split" in r.getMessage())
    assert "; test piece " in line


def test_a_mode_on_the_driver_alone_leaves_the_decode_here(ltx):
    with change._Mode():
        image, stock, record = ltx()
    assert same_bytes(image, stock) and not record["split"]


class _Peers(_Ranks):
    """Simulated Workers whose test piece can differ from their units; ``asked`` holds each request in order."""

    def __init__(self, compute, piece):
        super().__init__(compute)
        self.piece, self.asked = piece, []

    def sender(self, handle, token, base, inputs):
        units = super().sender(handle, token, base, inputs)

        def send(rank, unit):
            self.asked.append((rank, unit, base.get("piece", False), base["output_dtype"]))
            if not base.get("piece"):
                return units(rank, unit)
            reply = {**vae_decode_remote.address(handle, rank, base["context"]), "schema": 4, "unit": unit, "ok": True,
                     "host": "sibling", "census": _digest(base["census"])}
            return self.pool.submit(lambda: {**reply, **self.piece(rank, inputs[unit])})
        return send


def _digest(census):
    from dgx_monarch.vae_decode_census import digest

    return digest(census)


@pytest.fixture
def tiled(comfy, monkeypatch):
    """A split of a fake decode over simulated ranks: ``run(piece, ranks)`` gives route, peers and both images.

    ``model`` makes a decoder with a state. The driver, the ranks and ComfyUI alone then have one each, ``run.models``,
    and the ranks' is compared around each decode, as a real Worker does it. ``there`` makes another one for the ranks.
    """
    pools = []
    raw = _fake_decode([8, 8])

    def run(piece=lambda _rank, latent: {"output": raw(latent)}, over=(1,), decode=raw, delay_s=0.05, model=None,
            there=None, tile=12):
        fsm, here, alone, unit = SimpleNamespace(decode=decode), raw, raw, raw
        if model is not None:
            fsm, peer, other = run.models = model(raw), (there or model)(raw), model(raw)
            here, alone, one_at_a_time = fsm.decode, other.decode, threading.Lock()

            def unit(latent, name="a unit"):
                with one_at_a_time, torch.inference_mode(), vae_decode_piece.decoder_kept(peer, name):
                    return peer.decode(latent)

            def piece(_rank, latent):
                return {"output": unit(latent, "the test piece")}
        samples = torch.randn(1, 4, 61, 53, generator=torch.Generator().manual_seed(2))
        vae = SimpleNamespace(vae_dtype=torch.bfloat16, vae_output_dtype=lambda: torch.float32, device=torch.device("cpu"),
                              first_stage_model=fsm)

        def stock(decoder):
            return lambda a: decoder(a.to(torch.bfloat16)).to(dtype=torch.float32)  # the stock lambda's shape

        peers = _Peers(lambda latent: unit(latent).to(torch.float32), piece)
        pools.append(peers.pool)
        monkeypatch.setattr(vae_decode_remote, "sender", peers.sender)
        monkeypatch.setattr(vae_decode_remote, "waiter", peers.waiter)

        def slow(a):
            time.sleep(delay_s)
            return stock(here)(a)

        arguments = {"samples": samples, "function": slow, "tile": (tile, tile), "overlap": 4,
                     "upscale_amount": 8, "out_channels": 3, "output_device": "cpu", "downscale": False,
                     "index_formulas": None, "pbar": None}

        def fresh():
            """The next decode of the same VAE."""
            run.route, run.peers = _route(vae, MULTIDIM, list(over)), peers
            driver_example(monkeypatch, vae, peers, comfy.tiled, arguments["function"])
            monkeypatch.setattr(vae_decode_piece, "decode_here", _DECODE_HERE)  # the piece is under test here
            return run.route

        run.fresh, route = fresh, fresh()
        run.split = lambda: run.route.split_multidim(comfy.tiled, arguments)
        run.alone = lambda: comfy.tiled(**{**arguments, "function": stock(alone)})
        return route, peers, run.split(), run.alone()

    yield run
    for pool in pools:
        pool.shutdown(wait=True)


def test_each_rank_decodes_the_piece_first_and_once_and_it_is_not_in_the_picture(tiled):
    route, peers, image, stock = tiled(over=(1, 2, 3))
    assert same_bytes(image, stock) and not route.record.failures
    units = route.record.units
    for rank in (1, 2, 3):
        asked = [entry[1:] for entry in peers.asked if entry[0] == rank]
        assert asked[0] == (units, True, None)
        assert all(unit < units and not piece and dtype == "torch.float32" for unit, piece, dtype in asked[1:])
    assert route.record.local + sum(route.record.remote.values()) == units


def test_one_bad_rank_of_three_does_not_stop_the_others(tiled):
    raw = _fake_decode([8, 8])

    def piece(rank, latent):
        output = raw(latent)
        if rank == 2:
            flat = output.view(-1)[7:8].view(torch.int16)
            flat ^= 1  # one bit of one value
        return {"output": output}

    route, peers, image, stock = tiled(piece, over=(1, 2, 3))
    assert same_bytes(image, stock)
    failure, = route.record.failures
    assert failure.startswith(f"rank 2: {DIFFERS}")
    assert not route.record.remote.get(2) and route.record.remote[1] and route.record.remote[3]
    assert [unit for rank, unit, piece, _dtype in peers.asked if rank == 2 and not piece] == []


@pytest.mark.parametrize("problem, words", [
    (lambda latent: {"ok": False, "reason": "not enough memory to decode the unit"}, "declined: not enough memory"),
    (lambda latent: {"output": _fake_decode([8, 8])(latent).float()}, "returned torch.float32"),
    (lambda latent: (_ for _ in ()).throw(RuntimeError("actor on the sibling died")), "the test piece: RuntimeError"),
])
def test_a_rank_that_cannot_decode_the_piece_gets_no_unit(tiled, problem, words):
    route, peers, image, stock = tiled(lambda _rank, latent: problem(latent))
    assert same_bytes(image, stock) and not any(route.record.remote.values())
    failure, = route.record.failures
    assert failure.startswith("rank 1: ") and words in failure
    assert len(peers.asked) == 1


def test_a_piece_this_driver_cannot_decode_leaves_every_unit_here(tiled, comfy):
    def out_of_memory(_latent):
        raise comfy.sd.model_management.OOM_EXCEPTION("no room")

    route, peers, image, stock = tiled(decode=out_of_memory)
    assert same_bytes(image, stock) and not peers.asked and not route.record.failures
    assert route.record.local == route.record.units
    note, = route._notes
    assert note.startswith("this driver could not decode the test piece (") and "no room" in note


class _Stateful(torch.nn.Module):
    """A decoder with a layer and two buffers in its picture. It does ``change`` after each unit that ``when`` names."""

    def __init__(self, raw, change, when):
        super().__init__()
        self.raw, self.change, self.when, self.scale = raw, change, when, torch.nn.Conv2d(3, 3, 1).requires_grad_(False)
        for weight in self.scale.parameters():
            torch.nn.init.constant_(weight, 0.1)
        self.register_buffer("counter", torch.zeros(1))
        self.register_buffer("unset", torch.full((1,), float("nan")))

    def decode(self, latent):
        out = self.scale(self.raw(latent).to(self.scale.weight.dtype)).float() + self.counter + self.unset.nan_to_num(7)
        if self.when(latent):
            self.change(self)
        return out


CHANGES = {
    "buffer counter": lambda model: model.counter.add_(1),
    "buffer unset": lambda model: model.unset.zero_(),
    "buffer counter, replaced": lambda model: model.register_buffer("counter", model.counter + 1),
    "weight scale.weight": lambda model: model.scale.half(),
    "weight scale.weight, and back": lambda model: model.scale.half().float(),
}
# The test piece is 16 latents wide and high here, and no unit is. The first unit, which the driver decodes, is in every case.
WHEN = {
    "always": lambda latent: True,
    "for a unit": lambda latent: latent.shape[-2:] != (16, 16),
    "for a larger unit": lambda latent: latent.shape[-1] > 16,
    "for some values": lambda latent: latent.sum() > 50,
}


def _changing(change, when):
    return lambda raw: _Stateful(raw, CHANGES[change], WHEN[when])


def _steady(raw):
    return _Stateful(raw, None, lambda latent: False)


def _same_state(one, other):
    one, other = one.state_dict(), other.state_dict()
    return list(one) == list(other) and all(
        one[name].dtype == other[name].dtype and torch.allclose(one[name], other[name], 0, 0, equal_nan=True) for name in one)


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("when", WHEN)
def test_a_decoder_that_changes_itself_gives_the_picture_of_comfyui_alone(tiled, change, when):
    """In the test piece, or first in a later unit. The driver then decodes all units, from the decoder as it was."""
    with torch.inference_mode():  # as ComfyUI decodes
        route, peers, image, stock = tiled(model=_changing(change, when), there=_steady, tile=20)
    assert same_bytes(image, stock) and _same_state(tiled.models[0], tiled.models[2])
    assert not any(route.record.remote.values()) and route.record.local == route.record.units
    said = f"the decoder changed its own {change.split(',')[0]} while "
    if when == "always":
        assert not peers.asked and route._notes[0].startswith(said + "it decoded the test piece")
    else:
        assert len(peers.asked) > 1 and route.record.failures[0].startswith(said + "the decode ran")


@pytest.mark.parametrize("change", CHANGES)
def test_a_worker_whose_own_decoder_changes_gives_no_such_unit_and_has_it_back(tiled, change):
    """Only the Worker's decoder changes here. What it decoded before that is right and stays in the picture."""
    with torch.inference_mode():
        route, peers, image, stock = tiled(model=_steady, there=_changing(change, "for a unit"), tile=20)
    peers.pool.shutdown(wait=True)  # a unit can still be under way there
    assert same_bytes(image, stock) and all(_same_state(model, tiled.models[2]) for model in tiled.models)
    assert f"the decoder changed its own {change.split(',')[0]} while it decoded a unit" in route.record.failures[0]


@pytest.mark.parametrize("kind, make", [
    ("buffer", lambda: torch.eye(2).to_sparse()), ("buffer", lambda: torch.ones(2, device="meta")),
    ("buffer", lambda: torch.ones(2, dtype=torch.complex64).conj()),
    ("weight", lambda: torch.nn.Parameter(torch.eye(2).to_sparse(), requires_grad=False)),
    ("buffer", lambda: torch.quantize_per_tensor(torch.ones(3), 0.1, 0, torch.qint8)),  # to compare one ends the process
    ("weight", lambda: torch.nn.Parameter(torch.quantize_per_tensor(torch.ones(3), 0.1, 0, torch.qint8), requires_grad=False)),
    ("buffer", lambda: torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])),
    ("weight", lambda: torch.nn.Parameter(torch.nested.nested_tensor([torch.ones(2), torch.ones(3)]), requires_grad=False)),
], ids=["sparse", "without memory", "conjugate", "sparse weight", "quantized", "quantized weight", "nested", "nested weight"])
def test_a_decoder_with_a_tensor_that_cannot_be_compared_is_not_split(tiled, kind, make):
    """It must not end the decode either."""
    def odd(raw):
        model = _steady(raw)
        (model.register_buffer if kind == "buffer" else model.register_parameter)("odd", make())
        return model

    route, peers, image, stock = tiled(model=odd, there=_steady, tile=20)
    assert same_bytes(image, stock) and not peers.asked and not route.record.failures
    assert route._notes[0].startswith(f"the decoder's {kind} odd is of a kind that cannot be compared after a decode")


def test_a_weight_that_comfyui_moves_ends_the_split_with_a_reason_of_its_own(tiled):
    """ComfyUI makes room that way. Its values are the same, so the reason must not blame the decoder."""
    def move(model):
        model.scale.weight.data = model.scale.weight.data.clone()

    for when, words in (("always", "while it decoded the test piece"), ("for some values", "while the decode ran")):
        route, _, image, stock = tiled(model=lambda raw, when=when: _Stateful(raw, move, WHEN[when]), there=_steady, tile=20)
        assert same_bytes(image, stock) and not any(route.record.remote.values())
        assert (route._notes or route.record.failures)[0].startswith(f"the decoder's weight scale.weight was moved in memory {words}")


@pytest.mark.parametrize("when", ["always", "for some values"])
def test_no_worker_is_asked_in_the_passes_after_a_change_and_again_in_the_next_decode(tiled, when):
    """ComfyUI decodes one image in several passes. From the second on, only this driver's buffer has the new value."""
    def once(model):
        model.counter.fill_(1)

    route, peers, image, stock = tiled(model=lambda raw: _Stateful(raw, once, WHEN[when]), there=_steady, tile=20)
    asked = len(peers.asked)
    assert same_bytes(image, stock) and bool(asked) is (when != "always")
    assert same_bytes(tiled.split(), tiled.alone()) and len(peers.asked) == asked
    assert not any(route.record.remote.values()) and route.record.local == route.record.units
    assert route._notes[-1].startswith("the decoder changed its own buffer counter earlier in this decode")
    for model in tiled.models:  # as ComfyUI has it once it has loaded the VAE anew
        model.counter.zero_()
        model.when = lambda latent: False
    route = tiled.fresh()
    assert same_bytes(tiled.split(), tiled.alone()) and any(route.record.remote.values()) and not route.record.failures


@pytest.mark.parametrize("where", ["driver", "inside a layer", "worker"])
def test_a_cancel_during_the_piece_ends_the_decode(tiled, comfy, where):
    mm, raw = comfy.sd.model_management, _fake_decode([8, 8])
    held, answered = threading.Event(), threading.Event()

    def cancelled(latent):
        mm.interrupt_current_processing()
        if where == "inside a layer":
            mm.throw_exception_if_processing_interrupted()  # as ComfyUI's layers do; it clears the flag as it raises
        return raw(latent)

    def piece(_rank, latent):
        mm.interrupt_current_processing()
        held.wait(20)  # longer than the loop needs to reach the unit this rank claimed
        answered.set()
        return {"output": raw(latent)}

    threading.Timer(2.0, held.set).start()
    with pytest.raises(mm.InterruptProcessingException):
        tiled(delay_s=0.005, **({"piece": piece} if where == "worker" else {"decode": cancelled}))
    assert not mm.processing_interrupted()
    if where != "worker":
        assert not tiled.peers.asked
    else:
        assert answered.wait(5)
        assert [unit for _rank, unit, is_piece, _dtype in tiled.peers.asked if not is_piece] == []


def _noisy(family):
    """A decoder that draws noise in each decode: LTX's from torch's global generator, or from one of its own."""
    from test_vae_decode_coverage import _model

    if family == "ltx_na":
        return _model(family)[0]
    from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE

    noisy = [["res_x", {"num_layers": 1, "inject_noise": True}], ["compress_all", 1], ["res_x", 1]]
    return VideoVAE(config={"dims": 3, "latent_channels": 128, "encoder_blocks": [["res_x", 1]], "decoder_blocks": noisy,
                            "norm_layer": "pixel_norm", "patch_size": 4, "encoder_base_channels": 32,
                            "decoder_base_channels": 32})


@pytest.mark.parametrize("family", ["ltx", "ltx_na"])
def test_the_piece_leaves_the_random_state_of_both_processes_alone(comfy, monkeypatch, family):
    """No decoder that draws from the global generator splits today (vae_decode_families.py)."""
    fsm = _noisy(family).eval()
    generator = torch.Generator().manual_seed(4)
    for _name, weight in [*fsm.named_parameters(), *fsm.named_buffers()]:
        if weight.stride() and 0 not in weight.stride() and weight.is_floating_point():
            weight.data.copy_(torch.randn(weight.shape, generator=generator) * 0.05)
    vae = SimpleNamespace(first_stage_model=fsm, device=torch.device("cpu"), vae_dtype=torch.float32,
                          memory_used_decode=lambda _shape, _dtype: 1)
    unit = torch.randn(1, 128, 3, 8, 8, generator=generator)
    latent = vae_decode_piece.noise(unit, (1, 3, 5, 64, 64), MULTIDIM)
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(vae_decode, "review_worker", lambda *_args: None)
    from dgx_monarch import vae_decode_env

    flags = {"flags": vae_decode_env.backend_flags(), "attention": {}}

    def on_the_worker(value, piece):
        spec = SimpleNamespace(kind=MULTIDIM, input=value, output_dtype=None, env=flags, piece=piece, tiles=None)
        return vae_decode._decode(SimpleNamespace(uma_reserve_gb=0.0), SimpleNamespace(vae=vae), spec)

    pieces = {"driver": lambda: vae_decode_piece.decode_here(vae, MULTIDIM, latent), "worker": lambda: on_the_worker(latent, True)}
    with torch.inference_mode():
        torch.manual_seed(9)
        first, second = (on_the_worker(unit, False) for _unit in range(2))
        assert same_bytes(first, second) is (family == "ltx_na")
        for piece in pieces.values():
            torch.manual_seed(9)
            before = torch.get_rng_state()
            piece()
            assert torch.equal(torch.get_rng_state(), before)
            assert same_bytes(on_the_worker(unit, False), first)
            piece()
            assert same_bytes(on_the_worker(unit, False), second)


@pytest.mark.parametrize("unit, output, kind, shape", [
    ((1, 16, 13, 32, 32), (1, 3, 49, 256, 256), MULTIDIM, (1, 16, 3, 16, 16)),
    ((1, 48, 13, 16, 16), (1, 3, 49, 256, 256), MULTIDIM, (1, 48, 3, 8, 8)),
    ((1, 128, 13, 16, 16), (1, 3, 97, 512, 512), MULTIDIM, (1, 128, 3, 8, 8)),
    ((1, 128, 2, 6, 16), (1, 3, 9, 192, 512), MULTIDIM, (1, 128, 2, 6, 8)),
    ((2, 24, 7, 48, 84), (2, 3, 28, 768, 1344), H3_CHUNK, (1, 24, 7, 8, 8)),
    ((1, 4, 64), (1, 3, 256), MULTIDIM, (1, 4, 32)),
])
def test_the_piece_is_fixed_noise_no_larger_than_a_unit(unit, output, kind, shape):
    state = torch.get_rng_state()
    piece = vae_decode_piece.noise(torch.zeros(unit, dtype=torch.bfloat16), output, kind)
    again = vae_decode_piece.noise(torch.ones(unit, dtype=torch.bfloat16), output, kind)
    assert tuple(piece.shape) == shape and piece.dtype == torch.bfloat16 and same_bytes(piece, again)
    assert piece.float().std() > 0.5 and torch.equal(torch.get_rng_state(), state)
