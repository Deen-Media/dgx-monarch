"""Bind a protocol example to its own simulated operation and peer only."""

from types import CodeType

import pytest
import torch

from dgx_monarch import vae_decode_census as census
from dgx_monarch import vae_decode_h3_tiles as h3_tiles
from dgx_monarch import vae_decode_outside as outside
from dgx_monarch import vae_decode_piece as piece
from dgx_monarch import vae_decode_remote as remote
from dgx_monarch import vae_decode_route as route
from dgx_monarch import vae_decode_stock as stock
from dgx_monarch.actor import vae_decode as actor
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_families import H3_CHUNK, MULTIDIM
from dgx_monarch.vae_decode_reads import _nested


def comfys_file_holds(monkeypatch, name, *codes):
    """Read this code as part of the file of ComfyUI's module ``name``, as another release could hold it."""
    stock, added = outside._file_code, {inner for code in codes for inner in _nested(code)}
    monkeypatch.setattr(outside, "_file_code", lambda module: stock(module) | added if module == name else stock(module))


@pytest.fixture
def stand_ins(monkeypatch):
    """The test's own functions in ComfyUI's modules stand for ComfyUI's, so that the other checks decide on them."""
    monkeypatch.setattr(census, "check_comfys_own", lambda fn: None)


def comfys_own(monkeypatch, module, source):
    """What ``source`` defines, run in a ComfyUI module as if that module's file held it."""
    made = {}
    code = compile(source, module.__file__, "exec", dont_inherit=True)
    comfys_file_holds(monkeypatch, module.__name__, code)
    exec(code, vars(module), made)  # noqa: S102 - fixed test sources
    return made


def tiles_counted(monkeypatch):
    """Room on the driver and one tile in each call, for an example that has no MiniMax H3 VAE of ComfyUI's."""
    monkeypatch.setattr(h3_tiles, "room", lambda *_args: (0, 0))
    monkeypatch.setattr(h3_tiles, "tiles_per_call", lambda *_args: [1])


def driver_example(monkeypatch, driver, peer, loop, operation, *, kind=MULTIDIM, endpoint=None, caller=None):
    """Check this example would stay local before exercising its protocol independently."""
    model = getattr(driver, "first_stage_model", None)
    owner, name = endpoint or (remote, "sender")
    bound = getattr(owner, name)
    if endpoint is None:
        assert bound.__self__ is peer
    else:
        assert bound is peer
    compute = getattr(peer, "compute", None)
    other = getattr(peer, "vae", None)
    pixels = getattr(model, "_decode_pixels", None) if kind == H3_CHUNK else None
    if kind == H3_CHUNK:
        tiles_counted(monkeypatch)
    if compute is not None or not hasattr(driver, "device"):
        # A simulated peer: tests/test_vae_decode_piece.py holds the comparison of the test piece.
        monkeypatch.setattr(piece, "decode_here", lambda _vae, _kind, latent: (compute or type(latent).clone)(latent))
    if kind == H3_CHUNK and not hasattr(driver, "device"):
        monkeypatch.setattr(driver, "device", torch.device("cpu"), raising=False)  # where the tiles of the piece are counted

    def review(vae, unit, original, function, *, route=None):
        assert vae is driver and unit == kind and original is loop
        assert getattr(vae, "first_stage_model", None) is model
        assert getattr(owner, name) is bound and getattr(peer, "compute", None) is compute
        assert getattr(peer, "vae", None) is other
        if kind == H3_CHUNK:
            assert type(model).decode_temporal is loop and type(model)._adaptive_decode is operation
            assert getattr(model, "_decode_pixels", None) is pixels
        if caller is None:
            assert function is operation
        else:
            # The stock caller creates a fresh decode_fn, closing only over this VAE.
            body, = (c for c in caller.__code__.co_consts if type(c) is CodeType)
            assert function.__code__ is body and function.__globals__ is caller.__globals__
            cell, = function.__closure__
            assert cell.cell_contents is driver
            method = model.decode
            assert method is operation or (method.__self__ is model and method.__func__ is operation)
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_driver(vae, unit, original, function, route=route)

    monkeypatch.setattr(route, "review_driver", review)
    return review


def h3_example(monkeypatch, driver, peer):
    owner = type(driver.first_stage_model)
    driver_example(monkeypatch, driver, peer, owner.decode_temporal, owner._adaptive_decode, kind=H3_CHUNK)


def worker_example(monkeypatch, worker, driver_copy, request):
    """Keep the actual census, environment adoption and dispatch around a single fake call."""
    model = driver_copy.first_stage_model
    kind = request["kind"]
    name = "decode" if kind == MULTIDIM else "_adaptive_decode"
    callback = getattr(type(model), name)
    run = actor._run_unit
    resident = actor._resident
    latent = request["input"]

    def review(rank, vae, spec):
        assert rank is worker and vae is driver_copy and vae.first_stage_model is model
        assert spec.kind == kind and spec.input is latent and spec.env is request["env"]
        assert spec.unit == request["unit"] and actor._run_unit is run and actor._resident is resident
        method = getattr(model, name)
        assert method.__self__ is model and method.__func__ is callback
        with pytest.raises(NoCensus, match="unreviewed"):
            stock.review_worker(rank, vae, spec)

    monkeypatch.setattr(actor, "review_worker", review)
