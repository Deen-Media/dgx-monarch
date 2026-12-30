"""Worker-assisted decode checks the selected actor before it uses any reply."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from dgx_monarch import vae_decode_remote as remote
from dgx_monarch.actor import vae_decode as actor
from dgx_monarch.vae_decode_protocol import with_input
from dgx_monarch.vae_decode_schedule import UnitBoard, pump
from vae_decode_wire_helpers import destination, environment, evidence


@pytest.fixture
def pair(monkeypatch):
    class Decoder(torch.nn.Module):
        def decode(self, latent):
            return latent + 1

    vae = SimpleNamespace(first_stage_model=Decoder(), device=torch.device("cpu"), vae_dtype=torch.float32,
                          memory_used_decode=lambda *_: 1)
    comfy = ModuleType("comfy")
    comfy.model_management = ModuleType("comfy.model_management")
    comfy.model_management.raise_non_oom = lambda _exc: None  # the unit replaces it while it decodes
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy.model_management)
    held = SimpleNamespace(vae=vae, env=environment(), load_s=0)
    worker = SimpleNamespace(rank=1, world=2, _setup_key=("ready",))
    loads = []

    def resident(current, spec):
        loads.append((current.rank, spec.unit))
        return held, False

    monkeypatch.setattr(actor, "_resident", resident)
    monkeypatch.setattr(actor, "_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(actor, "_host", lambda: "test")
    monkeypatch.setattr(remote.mesh_setup, "dispatch_endpoint", lambda _h, _name, call, **kw: call())
    base = remote.request_base("multidim", evidence()["vae"], held.env, torch.float32)
    base["census"] = code.census(vae)
    return SimpleNamespace(vae=vae, base=base, worker=worker, loads=loads)


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("slot", [0, 1])
def test_a_unit_goes_to_the_selected_host_with_its_active_world(pair, monkeypatch, fleet, slot):
    from vae_decode_witness import worker_example

    assert actor.SCHEMA == remote.SCHEMA == 4
    hosts = [SimpleNamespace(name=name) for name in ("first", "second")]
    selected = []

    def send(request):
        worker_example(monkeypatch, pair.worker, pair.vae, request)
        return actor.run(pair.worker, request)

    def select(**axes):
        selected.append(axes)
        return SimpleNamespace(vae_decode=SimpleNamespace(call_one=send))

    workers = SimpleNamespace(extent=SimpleNamespace(labels=["hosts", "gpus"]), slice=select)
    handle = SimpleNamespace(setup_key=("test", "fleet") if fleet else ("test",), world=2, gpus_per_host=1,
                             workers=workers, config=SimpleNamespace(hosts=hosts))
    monkeypatch.setattr("dgx_monarch.monarch_policy_io.driver_host", lambda _: hosts[1 - slot].name)
    monkeypatch.setattr(remote, "_driver_gpu_index", lambda: 0)
    assert remote.remote_ranks(handle) == [slot]
    pair.worker.rank, pair.worker.world = (0, 1) if fleet else (slot, 2)
    request = remote.sender(handle, None, pair.base, [torch.ones(1)])
    reply = request(slot, 0)
    assert selected == [{"hosts": slot, "gpus": 0}]
    assert pair.loads == [(pair.worker.rank, 0)]
    expected = remote.address(handle, slot, pair.base["context"])
    assert expected["rank"] == pair.worker.rank and expected["world"] == pair.worker.world
    accept = remote.acceptor(torch.float32, lambda _: (1,), census=code.digest(pair.base["census"]), **expected)
    assert accept(reply, 0) is None, reply
    assert reply["output"].item() == 2
    other = remote.address(handle, 1 - slot, pair.base["context"])
    assert other["context"] != expected["context"]
    for key, changed in (("rank", True), ("world", True), ("unit", False), ("unit", 1), ("ok", "false"),
                         ("rank", 3), ("world", 3), ("context", other["context"]), ("schema", 1), ("schema", True)):
        assert accept({**reply, key: changed}, 0) is not None, key


@pytest.mark.parametrize(("key", "value"), [
    ("schema", 1), ("schema", True), ("rank", True), ("rank", 0), ("unit", True), ("unit", -1),
    ("world", True), ("world", 4), ("context", None), ("census", {}), ("env", {}), ("env", environment(flags=None)),
    ("env", environment(flags={})), ("env", environment(flags={**env.backend_flags(), "cudnn.benchmark": 0})),
    ("env", environment(attention={"global:test": {"name": "test.fn"}})),
])
def test_an_incomplete_request_never_loads_weights(pair, key, value):
    request = with_input({**pair.base, **destination(), "unit": 0, key: value}, torch.ones(1))
    reply = actor.run(pair.worker, request)
    assert reply["ok"] is False and reply["reason"]
    assert pair.loads == []


@pytest.mark.parametrize("pending", [True, False])
def test_a_transform_on_the_worker_declines_before_decoding(pair, monkeypatch, pending):
    def scale(x):
        return 2 * x

    if pending:
        pair.vae.patcher = SimpleNamespace(weight_wrapper_patches={"output.weight": [scale]})
    else:
        pair.vae.first_stage_model.weight_function = [scale]
    monkeypatch.setattr(actor, "_run_unit", lambda *_: pytest.fail("worker used an unverified transform"))
    request = with_input({**pair.base, **destination(), "unit": 0}, torch.ones(1))
    reply = actor.run(pair.worker, request)
    assert pair.loads == [(1, 0)]
    assert reply["ok"] is False and "transform" in reply["reason"]
    accept = remote.acceptor(torch.float32, lambda _: (1,), census=code.digest(pair.base["census"]), **destination())
    assert accept(reply, 0)


@pytest.mark.parametrize("key", ["attention", "einops", "flags", "vae_class"])
def test_missing_driver_evidence_prevents_dispatch(pair, key, monkeypatch):
    handle = SimpleNamespace(setup_key=("test",), world=2)
    del pair.base["env"][key]
    monkeypatch.setattr(remote, "_worker", lambda *_: pytest.fail("a rank was selected without proof"))
    with pytest.raises(env.Decline):
        remote.sender(handle, None, pair.base, [torch.ones(1)])(1, 0)


@pytest.mark.parametrize("change", ["empty revision", "context", "signature", "precision", "class"])
def test_unreadable_evidence_stops_before_a_latent_is_prepared(pair, change, monkeypatch):
    handle = SimpleNamespace(setup_key=("mesh",), world=2)
    if change == "empty revision":
        pair.base["env"]["comfy"] = ""
    elif change == "context":
        pair.base["context"] = None
    elif change == "signature":
        pair.base["vae"].pop("signature")
    elif change == "precision":
        pair.base["env"]["flags"]["float32_matmul_precision"] = "invalid"
    else:
        pair.base["census"] = {"tree": "a" * 64}
    monkeypatch.setattr(remote, "_worker", lambda *_: pytest.fail("unproved dispatch"))
    with pytest.raises(env.Decline):
        remote.sender(handle, None, pair.base, [torch.ones(1)])(1, 0)


def test_a_tensor_cannot_be_used_without_an_expected_census():
    accept = remote.acceptor(torch.float32, lambda _: (1,), census=None, **destination())
    reply = {"schema": 4, **destination(), "unit": 0, "ok": True, "output": torch.ones(1)}
    assert accept(reply, 0)


@pytest.mark.parametrize("stage", ["send", "wait", "accept", "unwrap"])
def test_an_error_with_no_readable_message_releases_the_claims(stage):
    class BadMessage(Exception):
        def __str__(self):
            raise RuntimeError("cannot format")

    def fail(*args):
        raise BadMessage()

    board = UnitBoard(5, unit_bytes=[8] * 5)
    assert board.claim(1) == 4
    board.deliver(4, 1, "done")
    callbacks = {"send": lambda _rank, unit: unit, "wait": lambda unit, _timeout: unit,
                 "accept": lambda *_: None, "unwrap": lambda value: value}
    callbacks[stage] = fail
    pump(board, 1, first_timeout_s=0, unit_timeout_s=0, **callbacks)
    assert len(board.stats.failures) == 1
    assert board.claim(1) is None
    board.deliver(3, 1, "late")
    for unit in range(4):
        assert board.take(unit, max_wait_s=0) == (False, None)
    assert board.take(4, max_wait_s=0) == (True, "done")
    assert board.reserved_bytes == 0
