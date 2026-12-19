"""Two independent Worker receipts and ordered stock measurements in memory."""
import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import (
    capacity_agreement,
    capacity_fit,
    consent_observe,
    dual_bake_prequote,
    gate_artifacts,
    gate_ledger,
    lora_file_sizes,
    mesh_safety,
    safetensors_header,
)
from dgx_monarch import capacity_classic_bake as bake
from dgx_monarch import dual_bake_binding as wire
from dgx_monarch.actor import (
    actor_footprint,
    dual_open,
    in_place_fallback,
    model_store,
    worker_capacity,
)
from dgx_monarch.actor import capacity_quote as cq
from dgx_monarch.gate_dual_identity import dual_artifact_signature, dual_combo_key
from dgx_monarch.nodes import in_place_bake_permission, old_model_clear
from test_dual_bake_rebind import decision as decision
from test_dual_bake_round import _actor
from test_dual_bake_round import paired as paired
from test_dual_open import A, B, X, Y
from test_dual_open import files as files
from test_dual_open import stock as stock
from test_dual_open_lifetime import _adopt
from test_lora_backup_credit import BF16_BYTES

GIB = 1 << 30
OLD = "previous.safetensors"
_STOCK = capacity_fit.stock_load_fit
_CHARGE = bake.classic_charge
_PRICED = bake.priced
_EVIDENCE = dual_bake_prequote.require_evidence
_CAPTURE, _CHECK, _IDENTITY = dual_open.capture, dual_open.check, dual_open.local_identity


def _spec(name, stack):
    return {"unet_name": name, "options": {}, "loras": stack}


def _artifacts(specs):
    return [model_store.request_artifact_identity(spec["unet_name"], spec["loras"]) for spec in specs]


def _unreadable(path):
    raise OSError("no checkpoint header")


class Replay:
    def __init__(self, state, gate):
        self.state = state
        self.gate = gate
        self.record = json.loads(gate.rows[0])
        self.sizes = {A: BF16_BYTES, B: GIB, X: GIB}
        self.arena = self.serial = self.misses = 0
        self.attempts = []
        self.observed = []
        self.stores = [model_store.ModelStore(), model_store.ModelStore()]
        for store in self.stores:
            store.world = 2

    def size(self, path):
        if path == Y:
            raise OSError("unknown stack entry")
        if path == X and self.state.rank == 0:
            self.attempts.append(path)
            if len(self.attempts) <= self.misses:
                raise OSError("temporary size failure")
        return self.sizes[path]

    def held(self, first, old_bytes):
        """Actually acquire, read and adopt both residents before pricing a changed stack."""
        specs = [_spec(A, [{"name": X, "strength": 1.0}, {"name": Y, "strength": 1.0}]), _spec(OLD, [])]
        if not first:
            specs.reverse()
        self.sizes[OLD] = old_bytes
        identities = _artifacts(specs)
        for rank, store in enumerate(self.stores):
            worker = _actor(rank, self.state.case)
            worker.store = store
            state = NS(store=store, specs=specs, artifacts=identities)
            state.capture = lambda w=worker: dual_open.capture(w, specs=specs, artifact_sets=identities)
            for index, spec in enumerate(specs):
                held = _adopt(state, index)
                size = self.sizes[spec["unet_name"]]
                held.resident_bytes = held.base_patcher.model.model_loaded_weight_memory = size
                held.residency_rung = cq.RUNG_EXPLICIT_STOCK
                if spec["loras"]:
                    held.base_patcher.backup["w"] = NS(weight=NS(
                        device=NS(type="cpu"), numel=lambda: BF16_BYTES, element_size=lambda: 1))

    def clear(self):
        for store in self.stores:
            for held in (store.current, store.uncond):
                if held is not None:
                    held.stock_pin.close()
            store.current = store.uncond = None

    def raw(self, specs, room, flag):
        """A bare true still works for one slot. It cannot attest to a pair."""
        self.state.rank = 0
        self.state.room[0] = room
        actor = _actor(0, self.state.case)
        actor.store = self.stores[0]
        question = capacity_agreement.quote_request(specs, in_place_bake_proven=flag)
        assert question["in_place_bake_proven"] is (flag and len(specs) == 1)
        question["in_place_bake_proven"] = flag
        return worker_capacity.quote(actor, question)["quotes"]

    def run(self, specs, room, *, allowed=True, misses=0):
        state, gate = self.state, self.gate
        self.serial += 1
        self.misses = misses
        self.attempts.clear()
        self.observed.clear()
        state.sent.clear()
        state.questions.clear()
        state.replies.clear()
        state.room[:] = [room, 300 * GIB]
        state.actors[:] = [_actor(rank, state.case) for rank in range(2)]
        for rank, actor in enumerate(state.actors):
            actor.store = self.stores[rank]
            state.case.receipts[rank]["nonce"] = f"{2 * self.serial + rank:032x}"
        assert [s["slot"] for s in specs] == ["cond", "uncond"]
        pair = [_spec(s["unet_name"], deepcopy(s.get("loras", []))) for s in specs]
        assert all(s["options"] == {} for s in specs)
        sets = _artifacts(pair)
        request = {"model": pair[0], "uncond_model": pair[1], "sage_kernel": "TORCH_FLASH", "sync_ulysses": True,
                   "_dgxm_render_id": f"{self.serial:032x}", "_dgxm_normal_residency_mode": "stock"}
        state.case.request = request
        mesh = NS(handle=state.handle, worker_args=state.handle.active_worker_args, topology_preset="local",
                  attention="TORCH_FLASH", sync_ulysses=True, auto_gate="first_use")
        model = NS(**pair[0], mesh=mesh, request_dict=lambda: deepcopy(pair[0]))

        def stamp():
            in_place_bake_permission.stamp(request, model, state.handle, resolved_topology=state.handle.topology,
                                           resolved_attention="TORCH_FLASH")

        # A previous pair's ledger row cannot authorize these artifacts.
        gate.rows[:] = [wire.canonical(self.record).encode()]
        stamp()
        assert bake.IN_PLACE_BAKE_PROVEN not in request
        if allowed:
            record = dict(self.record, key=dual_combo_key(*pair), artifacts=dual_artifact_signature(sets).current)
            gate.rows[:] = [wire.canonical(record).encode()]
            stamp()
            assert request[bake.IN_PLACE_BAKE_PROVEN] is True
        try:
            state.run()
        except mesh_safety.StockLoadCapacityError as exc:
            assert self.observed == [exc]
            self.error = exc
        else:
            assert not self.observed
            self.error = None
        receipts = [("receipt", 0), ("receipt", 1)] if allowed else []
        assert state.sent == [*receipts, ("price", 0), ("price", 1)]
        assert not state.errors and len(state.questions) == 2 and state.questions[0] == state.questions[1]
        question = state.questions[0]
        assert question["specs"] == [dict(s, slot=slot) for s, slot in zip(pair, ("cond", "uncond"), strict=True)]
        assert question["in_place_bake_proven"] is allowed
        if allowed:
            assert question[wire.BINDING] == request[wire.BINDING]
            proof = json.loads(request[wire.BINDING])
            assert proof["specs"] == pair and proof["artifact_sets"] == sets
            assert [r["rank"] for r in proof["rank_receipts"]] == [0, 1]
            assert len({r["local_identity"] for r in proof["rank_receipts"]}) == 2
            assert [r["nonce"] for r in proof["rank_receipts"]] == [r["nonce"] for r in state.case.receipts]
        else:
            assert wire.BINDING not in question
        result = []
        for rank in range(2):
            reply = state.replies[rank]
            assert reply["rank"] == rank
            if allowed:
                assert reply[dual_bake_prequote.ECHO] == dual_bake_prequote.echo(question)
            rows = tuple(cq.RankPrice.from_row(row) for row in json.loads(json.dumps(reply["quotes"])))
            assert [row.slot for row in rows] == ["cond", "uncond"]
            assert all(row.verdict in ("fits", "refuse") for row in rows)
            assert rows[1].measured["mem_available_bytes"] == state.room[rank] - rows[0].measured["required_bytes"]
            if allowed and not any(row.refuses() for row in rows):
                pending = state.actors[rank]._dual_bake.current
                assert pending.quoted and pending.receipt == proof["rank_receipts"][rank]
                assert pending.binding == request[wire.BINDING]
            result.append(rows)
        self.peer = result[1]
        assert not any(row.refuses() for row in self.peer)
        assert (self.error is not None) == any(row.refuses() for row in result[0])
        return result[0]


@pytest.fixture
def replay(decision, stock, files, paired, monkeypatch):
    """Keep the virtual transport but restore the real evidence, capture and billing functions."""
    case = Replay(paired, decision)
    files.names[OLD] = NS(**{**vars(files.names[A]), "st_ino": 5})
    monkeypatch.setattr(gate_ledger, "artifact_signature", gate_artifacts.artifact_signature)
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: decision.build["comfy"])
    monkeypatch.setattr(dual_bake_prequote, "require_evidence", _EVIDENCE)
    monkeypatch.setattr(dual_open, "capture", _CAPTURE)
    monkeypatch.setattr(dual_open, "check", _CHECK)
    monkeypatch.setattr(dual_open, "local_identity", _IDENTITY)
    monkeypatch.setattr(bake, "priced", _PRICED)
    monkeypatch.setattr(bake, "classic_charge", _CHARGE)
    monkeypatch.setattr(bake, "read_safetensors_header", _unreadable)
    monkeypatch.setattr(safetensors_header, "read_safetensors_header", _unreadable)
    monkeypatch.setattr(in_place_fallback, "worker_reserve", lambda: None)
    monkeypatch.setattr(capacity_fit, "stock_load_fit", _STOCK)
    monkeypatch.setattr(worker_capacity, "_spec_bytes", lambda spec: case.sizes[spec["unet_name"]])
    path = NS(exists=lambda name: name in files.names, getsize=case.size)
    for module in (capacity_fit, cq, lora_file_sizes):
        monkeypatch.setattr(module, "os", NS(path=path))
    monkeypatch.setattr(mesh_safety, "env_enabled", lambda name: False)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: paired.room[paired.rank])
    monkeypatch.setattr(actor_footprint, "arena_bytes", lambda: case.arena)
    monkeypatch.setattr(capacity_agreement, "fleet_faults", lambda *args: ())
    monkeypatch.setattr(old_model_clear, "card_possible", lambda name: True)
    monkeypatch.setattr(consent_observe, "observe_refusal", lambda exc, args: case.observed.append(exc))
    yield case
    case.clear()
    assert not files.fds and not files.aliases


def ordered(first=True, count=3, unknown=False):
    stack = [{"name": X, "strength": 0.5} for _ in range(count)]
    if unknown:
        stack.insert(1, {"name": Y, "strength": 0.25})
    pair = [_spec(A, stack), _spec(B, [])]
    if not first:
        pair.reverse()
    return [dict(spec, slot=slot) for spec, slot in zip(pair, ("cond", "uncond"), strict=True)]
