"""One dual bake decision from ledger lookup through quote, parity and use."""
from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, gate_ledger, gate_runtime, mesh_rpc, runtime_provenance, telemetry
from dgx_monarch.actor import dual_bake_use, in_place_fallback, model_store, store_fsdp, worker_authorization
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes import (
    common,
    gate,
    gate_dual,
    gate_identity,
    gate_inconclusive,
    gate_process_state,
    in_place_bake_permission,
    render_quarantine,
    slab_proof,
)


def _spec(name, *stack):
    return {"unet_name": name, "options": {"dtype": "fp16"},
            "loras": [{"name": entry, "strength": 0.5} for entry in stack]}


@pytest.mark.parametrize("dual", [False, True])
def test_bare_permission_has_no_dual_authority(monkeypatch, dual):
    request = {"model": _spec("base", "one"), IN_PLACE_BAKE_PROVEN: True}
    if dual:
        request["uncond_model"] = _spec("other", "two")
    quotes = []
    monkeypatch.setattr(capacity_agreement, "agree_or_refuse",
                        lambda handle, quote, **kw: quotes.append(quote))
    capacity_agreement.agree_sample(object(), request)
    with in_place_fallback.permission(request):
        load = in_place_fallback.permitted()
    assert not in_place_fallback.permitted()
    assert (quotes[0]["in_place_bake_proven"], load) == (not dual, not dual)


@pytest.fixture
def pair(monkeypatch):
    """Keep the Gate, ledger parser, driver and rank checks real, with all data in memory."""
    policy = {"lora_low_rss": False, "slab_weights": False}
    topology = {"ulysses": 1, "ring": 1, "dp": 1, "cfg": 1, "fsdp": False}
    physical = {"mesh_mode": "local", "config_source": "local", "config_fingerprint": "local",
                "physical_world": 1, "hosts": 1, "gpus_per_host": 1, "runtime": dict(_BUILD)}
    resolved = {"resolved_topology": topology, "resolved_attention": "TORCH_FLASH"}
    contents = {name: name for name in ("base", "other", "one", "two", "three")}
    sampled, reads, rows = [], [], []

    def sign(name):
        sampled.append(name)
        return hashlib.sha256(contents[name.removesuffix(".sft")].encode()).hexdigest()[:24]

    def read(path):
        reads.append(gate_process_state._AUTO_GATE_LOCK.locked())
        return rows.copy()

    def parity(endpoint, specs, timeout_s):
        assert endpoint == "artifact_identity"
        return [{"rank": 0, "artifact_sets": [
            model_store.request_artifact_identity(spec["unet_name"], spec["loras"]) for spec in specs]}]

    monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", read)
    monkeypatch.setattr(gate_ledger, "time", SimpleNamespace(strftime=lambda fmt: "2026-01-01 00:00:00"))
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "abcd1234abcd")
    monkeypatch.setattr(gate_ledger, "artifact_signature", sign)
    monkeypatch.setattr(gate, "artifact_signature", sign)
    monkeypatch.setattr(gate, "_ledger_dir", lambda: "synthetic")
    monkeypatch.setattr(gate_identity, "physical_capability_context", lambda handle: deepcopy(physical))
    monkeypatch.setattr(gate_runtime, "runtime_build_identity", lambda: dict(_BUILD))
    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "a" * 64)
    monkeypatch.setattr(mesh_rpc.driver_exit, "refuse_new_call", lambda: None)
    monkeypatch.setattr(model_store, "resolve_model_path", lambda kind, name: name)
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda kind, name: name))
    monkeypatch.setattr(common._AUTO_GATE_ACTIVE, "on", False, raising=False)
    monkeypatch.setattr(gate_process_state, "_PROCESS_GATE_DENIALS", {})
    monkeypatch.setattr(gate_process_state, "_AUTO_GATE_SESSION", {})
    monkeypatch.setattr(gate_inconclusive, "_NO_MATERIAL_TOKENS", {})
    monkeypatch.setattr(gate_inconclusive, "_KNOWN_WRONG_ABORT_TOKENS", {})
    monkeypatch.setattr(telemetry, "emit", lambda *args, **kwargs: None)
    handle = SimpleNamespace(world=1, setup_generation=3, active_worker_args=policy.copy(),
                             call_all=parity, topology=SimpleNamespace(**topology))
    worker = SimpleNamespace(world=1, rank=0, _setup_generation=3, topology=topology.copy(),
                             _active_worker_args=policy.copy())
    mesh = SimpleNamespace(handle=handle, worker_args=policy, topology_preset="local",
                           attention="TORCH_FLASH", sync_ulysses=True, auto_gate="first_use")
    first, second = _spec("base", "one"), _spec("other", "two", "three")
    model = SimpleNamespace(**first, mesh=mesh, request_dict=lambda: deepcopy(first))
    request = {"model": deepcopy(first), "uncond_model": deepcopy(second),
               "_dgxm_normal_residency_mode": "stock", "_dgxm_render_id": "a" * 32,
               "sage_kernel": "TORCH_FLASH", "sync_ulysses": True}
    ledger = gate_ledger.GateLedger("synthetic")
    _, key, _, signature, _ = gate_identity.capture(model, second)
    context = gate_identity.gate_capability_context(
        model, handle, effective_worker_args={**policy, "lora_low_rss": True}, **resolved)
    entry = ledger._entry(key, signature, "abcd1234abcd", "PASS", None, context)
    rows.append(json.dumps(entry).encode())
    token = gate_ledger.gate_verdict_token(key, signature.current, "abcd1234abcd", context)
    sampled.clear()

    def stamp():
        in_place_bake_permission.stamp(request, model, handle, **resolved)
        return request.get(IN_PLACE_BAKE_PROVEN) is True

    return SimpleNamespace(stamp=stamp, sampled=sampled, reads=reads, token=token, rows=rows,
                           model=model, topology=topology, policy=policy, physical=physical,
                           handle=handle, worker=worker, request=request, contents=contents, patch=monkeypatch)


_BUILD = {"torch": "1", "cuda": "none", "xfuser": "1"}


class _Owner(SimpleNamespace):
    """Weak-referenceable resident or patcher, held only by its synthetic store."""


class _Store(SimpleNamespace):
    _stored = model_store.ModelStore._stored


class _Files:
    """In-memory open descriptions freeze the identity at open, unlike the mutable name."""

    available = True

    def __init__(self):
        self.fds = {}
        self.aliases = {}
        self.serial = 0

    def stat(self, path):
        import stat

        if path in self.aliases:
            return self.fstat(self.aliases[path])
        return SimpleNamespace(st_mode=stat.S_IFREG, key=(path, gate_ledger.artifact_signature(path)))

    def open(self, path, flags=None):
        assert path not in self.aliases
        self.serial += 1
        self.fds[self.serial] = self.stat(path)
        return self.serial

    def fstat(self, fd):
        return self.fds[fd]

    def alias(self, fd, suffix):
        alias = f"synthetic/{fd}{suffix}"
        assert fd in self.fds and alias not in self.aliases
        self.aliases[alias] = fd
        return alias

    def unlink(self, alias):
        del self.aliases[alias]

    def close(self, fd):
        assert fd not in self.aliases.values()
        del self.fds[fd]


def _stock_inputs(patch):
    from contextlib import nullcontext

    from dgx_monarch import gate_artifacts
    from dgx_monarch.actor import dual_open, dual_reader

    files = _Files()
    generations = iter(range(1, 100))

    def observed(alias, backend):
        assert alias in files.aliases and backend == "synthetic-pread"
        return nullcontext()

    def closed(child, before):
        assert child is before and child.fd == -1 and child.alias is None

    patch.setattr(model_store, "resolve_model_path", lambda kind, name: name + ".sft")
    patch.setattr(dual_open, "_backend", lambda: "synthetic-pread")
    patch.setattr(dual_open, "_files", files)
    patch.setattr(dual_reader, "open_regular_file", files.open)
    patch.setattr(dual_open, "pread_backend", SimpleNamespace(observed=observed))
    patch.setattr(dual_open, "secrets", SimpleNamespace(token_hex=lambda size: f"{next(generations):032x}"))
    patch.setattr(dual_open, "slab_lifetime", SimpleNamespace(
        cleanup_pending=lambda: False, prepublish_resource=lambda child: child,
        confirm_prepublished_resource=closed))
    patch.setattr(gate_artifacts, "_artifact_stat_key", lambda path, value: value.key)
    patch.setattr(gate_artifacts, "capture_signature", lambda path: (
        gate_ledger.artifact_signature(path), files.stat(path).key))


def _dispatch(patch, request, *, before_price=None, after_parity=None, world=1):
    """Collect real rank receipts. A single rank skips the capacity exchange."""
    from dgx_monarch import dual_bake_prequote, dual_bake_wait, mesh_session, mesh_setup, quote_wait
    from dgx_monarch.actor import worker_capacity, worker_env
    from dgx_monarch.topology import Topology
    from test_dual_bake_dispatch import _Lock

    clock = SimpleNamespace(now=1.0, monotonic=lambda: 1.0)
    end = clock.now + capacity_agreement.CAPACITY_QUOTE_DEADLINE_S
    for module in (mesh_setup, dual_bake_wait, capacity_agreement):
        patch.setattr(module, "time", clock)
    patch.setattr(dual_bake_prequote, "monotonic", clock.monotonic)
    patch.setattr(mesh_session, "env_seconds", SimpleNamespace(seconds=lambda key, default: default))
    policy = {"slab_weights": False, "lora_low_rss": False}
    sync = request["sync_ulysses"]
    topology = Topology(world=world, ulysses=world)
    degrees = {k: getattr(topology, k) for k in ("ulysses", "ring", "cfg", "dp", "fsdp")}
    handle = SimpleNamespace(
        world=world, gpus_per_host=world, n_hosts=1, config=None, owns_hosts=False, lock=_Lock(clock),
        topology=topology, config_fingerprint="local",
        active_worker_args=dict(policy), setup_generation=3, defunct=False, setup_cleanup_state=None,
        setup_key=mesh_setup.nccl_setup_key(topology, "TORCH_FLASH", sync),
        worker_args_key=tuple(sorted((k, str(v)) for k, v in policy.items())),
        worker_capabilities=[{"rank": i, "world": world, "host": "local", "source": "a" * 16}
                             for i in range(world)],
        sample_leases={}, abandoned_sample_leases={})

    def rank_worker(rank):
        env = {"setup_generation": 3, "rank": rank, "world": world, "topology": degrees, "master_addr": "192.0.2.1",
                   "master_port": 29500, "comfy_dir": "synthetic", "sync_ulysses": sync, "local_gpu_index": rank,
                   "gpus_per_host": world}
        receipt = dual_bake_use.Pending(lock=_Lock(clock), clock=clock.monotonic, nonce=lambda: f"{rank + 1:032x}")
        store = _Store(**policy, _drop_failed=set(), current=None, uncond=None,
                       snapshot=dict, slab_blocked_reason="")
        return SimpleNamespace(rank=rank, world=world, topology=dict(degrees), store=store, _dual_bake=receipt,
                               _setup_key=worker_env._setup_key(env, {}), _setup_generation=3,
                               _active_worker_args=dict(policy))

    actors = [rank_worker(i) for i in range(world)]
    worker = actors[0]
    pending = worker._dual_bake
    if world == 2:
        from test_dual_bake_round import _BAKE, _STOCK, _TIGHT, _measurements

        state = SimpleNamespace(rank=0, room=[_TIGHT] * world, changed=True)
        _measurements(patch, state)
    _stock_inputs(patch)
    sent, questions, observations = [], [], []

    def parity(specs, rank):
        sets = [model_store.request_artifact_identity(s["unet_name"], s["loras"]) for s in specs]
        return {"host": "local", "rank": rank, "artifact_sets": sets}

    def select(*, gpus):
        assert 0 <= gpus < world and not handle.lock.depth
        actor = actors[gpus]
        return SimpleNamespace(
            dual_bake_prequote=SimpleNamespace(call_one=lambda core: lambda: dual_bake_use.prequote(actor, core)),
            dual_bake_release=SimpleNamespace(call_one=lambda core, row: dual_bake_use.release(actor, core, row)),
            capacity_quote=SimpleNamespace(call_one=lambda q: lambda: worker_capacity.quote(actor, deepcopy(q))),
            artifact_identity=SimpleNamespace(call_one=lambda specs: lambda: parity(specs, gpus)))

    def observe(owner, futures, watched, *, started, cutoff, current):
        assert owner is handle and list(futures) == list(range(world)) and not watched and current()
        assert started == clock.now and cutoff == end and not handle.lock.depth
        answers = {}
        for rank in reversed(futures):
            if world == 2:
                state.rank = rank
            answers[rank] = futures[rank]()
        observations.append([deepcopy(answers[i]) for i in range(world)])
        return {i: quote_wait.Observation(0.1, reply=deepcopy(a)) for i, a in answers.items()}

    def send(payload, *, progress_port):
        assert handle.lock.depth and progress_port is None
        sent.append(dict(payload))
        return object()

    handle.workers = SimpleNamespace(extent=SimpleNamespace(labels=["gpus"]), slice=select,
                                     sample=SimpleNamespace(call=send))
    patch.setattr(quote_wait, "observe", observe)
    price = capacity_agreement.agree_or_refuse
    agree = capacity_agreement.agree_sample
    check = mesh_rpc.verify_request_artifacts

    def record(owner, question, **kw):
        assert kw["deadline"] == end
        questions.append(deepcopy(question))
        price(owner, question, **kw)

    def measure(owner, payload, **kw):
        if before_price:
            before_price(payload)
        agree(owner, payload, **kw)

    def verify_parity(owner, payload, *, deadline):
        check(owner, payload, deadline=deadline)
        assert payload["_dgxm_artifact_preflight"] == {"generation": 3, "worker_index": None}
        if after_parity:
            after_parity(owner, payload, deadline, check)

    with patch.context() as local:
        local.setattr(capacity_agreement, "agree_or_refuse", record)
        local.setattr(capacity_agreement, "agree_sample", measure)
        local.setattr(mesh_rpc, "verify_request_artifacts", verify_parity)
        with handle.lock:
            token = mesh_setup.current_setup_token(handle)
        lease = mesh_setup.dispatch_collective_sample(handle, request, None, token)
        mesh_setup.release_sample(lease)
        assert not handle.sample_leases and not handle.abandoned_sample_leases
    (wire,), (question,) = sent, questions
    if BINDING in wire:
        with pytest.raises(ArtifactBindingError, match="bounded collective"):
            check(handle, wire)
        receipts, *prices, parity_rows = observations
        assert json.loads(wire[BINDING])["rank_receipts"] == receipts
        for actor in actors:
            attempt = actor._dual_bake.current
            assert attempt.quoted and attempt.binding == question[BINDING] == wire[BINDING]
        if world == 2:
            (replies,) = prices
            for reply in replies:
                first, second = reply["quotes"]
                assert first["measured"]["required_bytes"] == _STOCK + _BAKE
                assert second["measured"]["mem_available_bytes"] == _TIGHT - _STOCK - _BAKE
                assert second["measured"]["bake"] == "in_place"
        else:
            assert not prices
    else:
        (parity_rows,) = observations
        assert pending.current is None and BINDING not in question
    assert all(row["artifact_sets"] == wire["_dgxm_artifact_sets"] for row in parity_rows)
    worker.store.expected = deepcopy(wire["_dgxm_artifact_sets"])
    return wire, question, worker


def _adopt(scope, args, slot, attr, identity):
    """Publish through the real stock build, retaining only synthetic patchers and files."""
    from dgx_monarch.actor import dual_open, stock_open

    def load(alias, *, model_options):
        return _Owner(cached_patcher_init=(load, (alias, model_options)))

    store = scope.worker.store
    item = scope.match(store, slot, *args)
    allowed = in_place_fallback.permitted()
    store._drop_failed.add(slot)
    handoff = []
    pin, spec, sources = stock_open.fresh_pin(
        store, slot, *args, identity, item.sources[0].path, True, handoff)
    assert handoff == [pin] and spec == item.spec and sources == item.sources
    base = pin.load_base(load, args[1])
    build = dual_open.Build(slot, spec, sources, pin)
    with stock_open.building(build):
        for entry in args[2] or ():
            build.stack_file(entry["name"], lambda alias, *, safe_load: None)
    active = _Owner(cached_patcher_init=base.cached_patcher_init)
    files = pin.files
    held = _Owner(base_patcher=base, active_patcher=active, artifact_identity=identity,
                  artifact_stat_keys=tuple(files.stat(source.path).key for source in sources),
                  slab=None, fsdp_checkpoint_pin=None, slab_auto_retry=False)
    stock_open.guard()
    stock_open.publish(held, build)
    assert pin.revoked and pin.owns(held, held.opened_proof)
    stock_open.guard()
    setattr(store, attr, held)
    stock_open.adopted(slot, held)
    store._drop_failed.remove(slot)
    assert not pin.revoked and scope.pair.slots[scope.index].resident is held.opened_proof
    # Independent confirmation must verify each published alias as well as its path.
    dual_open.check(scope.worker, scope.pair)
    assert files.aliases[pin.alias] == pin.fd and files.fstat(pin.fd).key == sources[0].key
    assert len(files.aliases) == len(files.fds) == scope.index + 1
    if slot == "uncond":
        first = store.current
        assert first.stock_pin.alias != pin.alias and first.opened_proof is not held.opened_proof
        assert first.base_patcher is not base and first.active_patcher is not active
    return allowed


def _store_call(worker, args, slot):
    from dgx_monarch.actor import dual_open

    index, attr = {"cond": (0, "current"), "uncond": (1, "uncond")}[slot]
    store = worker.store
    assert store._stored(slot) is None
    identity = model_store.request_artifact_identity(args[0], args[2])
    scope = dual_open.current()
    if scope is None:
        allowed = in_place_fallback.permitted()
        setattr(store, attr, _Owner(artifact_identity=identity))
    else:
        assert scope.worker is worker and scope.index == index
        allowed = _adopt(scope, args, slot, attr, identity)
    worker_authorization.assert_resident_artifact_identity(worker, slot, store.expected[index])
    return allowed


def test_candidate_is_one_frozen_pair_with_the_exact_winning_context(pair, monkeypatch):
    calls = []

    def source():
        calls.append(gate_process_state._AUTO_GATE_LOCK.locked())
        return "a" * 64

    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", source)
    assert pair.stamp()
    saved = pair.request["_dgxm_dual_bake_candidate"]
    proof = json.loads(saved)
    assert proof["specs"] == [pair.request["model"], pair.request["uncond_model"]]
    assert proof["context"]["worker_args"] == pair.policy
    assert proof["context"]["resolved_topology"] == pair.topology
    assert proof["context"]["resolved_attention"] == "TORCH_FLASH"
    assert proof["gate_token"] == list(pair.token)
    assert [[item["name"] for item in group["artifacts"]] for group in proof["artifact_sets"]] == [
        ["base", "one"], ["other", "two", "three"]]
    assert calls == [False]
    pair.request["uncond_model"]["loras"][0]["strength"] = 0.25
    assert json.loads(saved)["specs"][1]["loras"][0]["strength"] == 0.5
    assert pair.stamp()
    assert pair.request["_dgxm_dual_bake_candidate"] != saved
    assert pair.reads == [False, False]


@pytest.mark.parametrize("change", ["placement", "policy", "config", "bytes", "commit", "source", "session"])
def test_retry_drops_the_candidate_and_permission_together(pair, change, monkeypatch):
    assert pair.stamp()
    if change == "placement":
        pair.topology["cfg"] = 2
    elif change == "policy":
        pair.policy["reserve_vram_gb"] = 2
    elif change == "config":
        pair.physical["config_fingerprint"] = "new"
    elif change == "bytes":
        pair.contents["three"] += " changed"
    elif change == "commit":
        monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "new")
    elif change == "source":
        monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "b" * 64)
    else:
        gate_process_state._AUTO_GATE_SESSION[pair.token] = "FAIL"
    assert not pair.stamp()
    assert IN_PLACE_BAKE_PROVEN not in pair.request
    assert "_dgxm_dual_bake_candidate" not in pair.request


@pytest.mark.parametrize("drift", ["generation", "session", "second_spec", "model"])
def test_a_change_during_the_scan_cannot_grant_a_new_dispatch(pair, drift, monkeypatch):
    read = gate_ledger.gate_ledger_io.read_lines

    def changed(path):
        rows = read(path)
        if pair.reads[-1]:
            return rows
        if drift == "generation":
            with gate_process_state._AUTO_GATE_LOCK:
                gate_process_state._PROCESS_GATE_DENIALS = {}
        elif drift == "session":
            with gate_process_state._AUTO_GATE_LOCK:
                gate_process_state._AUTO_GATE_SESSION.clear()
        elif drift == "second_spec":
            pair.request["uncond_model"]["loras"][1]["strength"] = 0.625
        else:
            pair.request["model"]["options"]["dtype"] = "bf16"
        return rows

    if drift == "session":
        gate_process_state._AUTO_GATE_SESSION[pair.token] = "PASS"
    monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", changed)
    assert not pair.stamp()
    assert pair.reads == [False]
    assert "_dgxm_dual_bake_candidate" not in pair.request


@pytest.mark.parametrize("slot", ["model", "uncond_model"])
def test_a_readable_standalone_veto_survives_damage_before_a_new_pair_pass(pair, slot):
    from dgx_monarch.mesh_residency import request_combo_key

    spec = pair.request[slot]
    local = model_store.request_artifact_identity(spec["unet_name"], spec["loras"])
    veto = json.loads(pair.rows[0])
    veto.update(verdict="FAIL", key=request_combo_key(spec), artifacts=local["digest"])
    pair.rows[:0] = [json.dumps(veto).encode(), b"{"]
    assert not pair.stamp()
    assert pair.reads == [False]
    assert "_dgxm_dual_bake_candidate" not in pair.request


def test_one_capture_and_one_unlocked_ledger_view(pair):
    assert pair.stamp()
    assert pair.sampled == ["base", "one", "other", "two", "three"]
    assert pair.reads == [False]


def _quarantine(pair):
    pair.policy["lora_low_rss"] = True
    return render_quarantine._enforce_persisted_quarantine(
        pair.model, pair.handle, resolved_topology=pair.topology, resolved_attention="TORCH_FLASH",
        uncond=pair.request["uncond_model"])


@pytest.mark.parametrize("auto_gate", ["off", "first_use"])
def test_ordinary_quarantine_reads_both_slots_once_and_never_confers_a_pass(pair, auto_gate):
    pair.model.mesh.auto_gate = auto_gate
    pair.rows.clear()
    assert _quarantine(pair) is None
    assert pair.sampled == ["base", "one", "other", "two", "three"]
    assert pair.reads == [False]
    assert pair.policy["lora_low_rss"] is True
    assert IN_PLACE_BAKE_PROVEN not in pair.request


@pytest.mark.parametrize("failure", ["torn", "source", "interleaved"])
def test_readable_second_veto_survives_a_damaged_or_changing_pair(pair, failure, monkeypatch, caplog):
    from dgx_monarch.mesh_residency import request_combo_key

    spec = pair.request["uncond_model"]
    identity = model_store.request_artifact_identity(spec["unet_name"], spec["loras"])
    entry = json.loads(pair.rows[0])
    entry.update(verdict="FAIL", key=request_combo_key(spec), artifacts=identity["digest"],
                 quarantine_levers=["lora_low_rss", "slab_weights"])
    pair.rows.append(json.dumps(entry).encode())
    if failure == "torn":
        pair.rows.append(b"{")
    elif failure == "source":
        def unavailable():
            raise OSError("source unavailable")

        monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", unavailable)
    else:
        read = gate_ledger.gate_ledger_io.read_lines

        def replace(path):
            before = read(path)
            if len(pair.reads) == 1:
                pair.rows.append(json.dumps({**json.loads(before[0]), "verdict": "FAIL"}).encode())
                pair.rows.append(json.dumps({**entry, "verdict": "PASS"}).encode())
            return before

        monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", replace)
    clone = _quarantine(pair)
    assert clone.mesh.worker_args == {"slab_weights": False, "lora_low_rss": False}
    assert pair.policy["lora_low_rss"] is True
    assert pair.reads == [False]
    assert "previously FAILED for other" in caplog.text
    assert request_combo_key(spec) in caplog.text


@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("change", ["replace", "denials", "session", "no_material", "known_wrong"])
def test_a_generation_or_in_place_process_change_cannot_clear_a_veto(pair, monkeypatch, optional, change):
    read = gate_ledger.gate_ledger_io.read_lines

    def transition(path):
        captured = read(path)
        if pair.reads[-1] or gate_inconclusive._LOCK.locked():
            pytest.fail("ledger I/O under a Gate lock")
        with gate_process_state._AUTO_GATE_LOCK:
            if change == "replace":
                gate_process_state._PROCESS_GATE_DENIALS = {}
            elif change == "denials":
                gate_process_state._PROCESS_GATE_DENIALS[pair.token] = "ERROR"
            elif change == "session":
                gate_process_state._AUTO_GATE_SESSION[pair.token] = "PASS"
            else:
                gate_inconclusive.restore_classification(pair.token, change)
        return captured

    monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", transition)
    if optional:
        assert not pair.stamp()
        assert "_dgxm_dual_bake_candidate" not in pair.request
    else:
        assert _quarantine(pair) is None
        assert pair.policy["lora_low_rss"] is False
    assert pair.reads == [False]


def test_a_ceremony_can_retest_the_quarantined_pair_without_any_reads(pair, monkeypatch):
    monkeypatch.setattr(common._AUTO_GATE_ACTIVE, "on", True)
    assert _quarantine(pair) is None
    assert not pair.sampled and not pair.reads
    assert pair.policy["lora_low_rss"] is True


@pytest.mark.parametrize("fault", ["unknown", "second_commit", "digest", "missing"])
def test_incomplete_capture_is_never_filled_from_a_second_open(pair, monkeypatch, fault):
    identity = model_store.request_artifact_identity
    calls = []

    def read(name, stack):
        calls.append(name)
        result = identity(name, stack)
        if name == "other":
            if fault == "missing":
                raise OSError("second slot unavailable")
            if fault == "digest":
                result["digest"] = "different"
            else:
                result["comfy"] = "unknown" if fault == "unknown" else "other commit"
        return result

    monkeypatch.setattr(model_store, "request_artifact_identity", read)
    assert not pair.stamp()
    assert calls == ["base", "other"]
    assert not pair.reads
    assert "_dgxm_dual_bake_candidate" not in pair.request


@pytest.mark.parametrize("changed", [False, True])
def test_price_requires_the_original_pair(pair, monkeypatch, changed):
    assert pair.stamp()
    quotes = []
    price = capacity_agreement.agree_or_refuse

    def record(handle, quote, **kw):
        quotes.append(quote)
        price(handle, quote, **kw)

    monkeypatch.setattr(capacity_agreement, "agree_or_refuse", record)
    with pytest.raises(ArtifactBindingError):
        capacity_agreement.agree_sample(pair.handle, pair.request)
    assert not quotes

    def drift(payload):
        assert BINDING in payload
        pair.contents["two"] += " changed"

    if changed:
        with pytest.raises(ArtifactBindingError):
            _dispatch(monkeypatch, pair.request, before_price=drift)
        assert pair.contents["two"] == "two changed"
        assert not quotes
    else:
        wire, question, worker = _dispatch(monkeypatch, pair.request)
        assert quotes == [question] and question[BINDING] == wire[BINDING]
        assert quotes[0]["in_place_bake_proven"] is True
        assert worker._dual_bake.current.quoted


def test_two_rank_price_binds_both_receipts_and_the_first_debit(pair, monkeypatch):
    pair.topology["ulysses"] = 2
    pair.handle.world = 2
    pair.physical.update(physical_world=2, gpus_per_host=2)
    _, key, _, signature, _ = gate_identity.capture(pair.model, pair.request["uncond_model"])
    context = gate_identity.gate_capability_context(
        pair.model, pair.handle, effective_worker_args={**pair.policy, "lora_low_rss": True},
        resolved_topology=pair.topology, resolved_attention="TORCH_FLASH")
    entry = gate_ledger.GateLedger("synthetic")._entry(key, signature, "abcd1234abcd", "PASS", None, context)
    pair.rows.append(json.dumps(entry).encode())
    assert pair.stamp()
    wire, question, worker = _dispatch(monkeypatch, pair.request, world=2)
    assert wire[BINDING] == question[BINDING]
    assert worker._dual_bake.current.quoted


def test_no_candidate_is_classic_but_an_inconsistent_capture_is_refused(pair, monkeypatch):
    pair.rows.clear()
    assert not pair.stamp()
    wire, question, _ = _dispatch(monkeypatch, pair.request)
    assert BINDING not in wire and question["in_place_bake_proven"] is False
    pair.request["_dgxm_dual_bake_candidate"] = "{}"
    with pytest.raises(ArtifactBindingError):
        _dispatch(monkeypatch, pair.request)


def test_a_local_denial_during_a_read_invalidates_the_decision(pair, monkeypatch):
    read = gate_ledger.gate_ledger_io.read_lines

    def publish(path):
        rows = read(path)
        if not pair.reads[-1]:
            with gate_process_state._AUTO_GATE_LOCK:
                gate_process_state._PROCESS_GATE_DENIALS = {pair.token: "FAIL"}
        return rows

    monkeypatch.setattr(gate_ledger.gate_ledger_io, "read_lines", publish)
    assert not pair.stamp()
    assert pair.reads and not any(pair.reads)


@pytest.mark.parametrize("change", ["other", "one", "order", "strength", "render", "attention"])
def test_a_cached_parity_marker_cannot_reauthorize_a_changed_dispatch(pair, change):
    assert pair.stamp()
    reached = []

    def retry(handle, wire, deadline, check):
        assert BINDING in wire
        if change in pair.contents:
            pair.contents[change] += " changed"
        elif change == "order":
            wire["uncond_model"]["loras"].reverse()
        elif change == "strength":
            wire["model"]["loras"][0]["strength"] = 0.75
        elif change == "render":
            wire["_dgxm_render_id"] = "b" * 32
        else:
            wire["sage_kernel"] = "other"
        reached.append(change)
        check(handle, wire, deadline=deadline)
        pytest.fail("cached parity accepted a changed request")

    with pytest.raises(ArtifactBindingError):
        _dispatch(pair.patch, pair.request, after_parity=retry)
    assert reached == [change]


@pytest.mark.parametrize("change", ["generation", "policy", "options", "strength"])
def test_worker_denies_drift_even_when_local_files_match_preflight(pair, change):
    assert pair.stamp()
    wire, _, pair.worker = _dispatch(pair.patch, pair.request)
    if change == "generation":
        pair.worker._setup_generation += 1
    elif change == "policy":
        pair.worker._active_worker_args["reserve_vram_gb"] = 2.0
    elif change == "options":
        wire["uncond_model"]["options"]["dtype"] = "bf16"
    else:
        wire["uncond_model"]["loras"][1]["strength"] = 0.125
    sets = worker_authorization.verify_sample_artifact_authorization(
        pair.worker, wire, model_store.request_artifact_identity)
    assert sets == wire["_dgxm_artifact_sets"]
    with pytest.raises(ArtifactBindingError):
        with dual_bake_use.sample(pair.worker, wire, sets):
            pytest.fail("the Worker accepted drift before the first slot")


@pytest.mark.parametrize("changed", [None, "base", "other", "three"])
def test_each_load_rechecks_the_authorized_pair(pair, monkeypatch, changed):
    from dgx_monarch import accuracy_waiver

    assert pair.stamp()
    wire, _, pair.worker = _dispatch(monkeypatch, pair.request)
    sets = worker_authorization.verify_sample_artifact_authorization(
        pair.worker, wire, model_store.request_artifact_identity)
    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", lambda *args: None)
    monkeypatch.setattr(store_fsdp, "_assert_comfy_managed_supported", lambda *args: None)
    monkeypatch.setattr(store_fsdp, "active", lambda worker: False)
    monkeypatch.setattr(accuracy_waiver, "bind_model", lambda *args, **kw: None)
    calls = []

    def observe(*args, slot):
        calls.append((slot, _store_call(pair.worker, args, slot)))

    pair.worker.store.ensure = observe

    def load(slot, spec):
        store_fsdp.ensure(pair.worker, spec["unet_name"], spec["options"], spec["loras"],
                          slot=slot, sample_request=wire)

    with pytest.raises(ArtifactBindingError):
        load("cond", wire["model"])
    with pytest.raises(ArtifactBindingError):
        with in_place_fallback.permission(wire):
            pytest.fail("a sealed request alone cannot enter the store")
    assert not calls

    def both():
        with dual_bake_use.sample(pair.worker, wire, sets) as use:
            with use.slot_load("cond"):
                load("cond", wire["model"])
            assert calls == [("cond", True)]
            assert not in_place_fallback.permitted()
            if changed:
                pair.contents[changed] += " changed"
            with use.slot_load("uncond"):
                load("uncond", wire["uncond_model"])

    if changed:
        with pytest.raises(ArtifactBindingError):
            both()
        assert calls == [("cond", True)]
    else:
        both()
        assert calls == [("cond", True), ("uncond", True)]
    assert pair.worker._dual_bake.current is None and pair.worker._dual_bake.active is None
    assert not in_place_fallback.permitted()


@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("flag", [False, 0, "false", "missing"])
def test_stock_requires_explicit_placement_on_both_slots(slot, stacked, flag):
    rows = [{"rank": rank, "world": 2, "setup_generation": 3, "family": "ideogram4",
             "conclusive": True, "slab_active": False} for rank in range(2)]
    replies = deepcopy(rows[::-1])
    if not stacked:
        for reply in replies:
            reply.update(conclusive=False, no_material=True)
    target = rows[1] if slot == "cond" else replies[0]
    if flag == "missing":
        del target["slab_active"]
    else:
        target["slab_active"] = flag
    handle = SimpleNamespace(world=2, setup_generation=3, call_all=lambda *args, **kw: replies)
    request = {"uncond_model": _spec("other", "two") if stacked else _spec("other")}
    folded = gate_dual.fold_uncond_cycle(handle, rows, request, {"artifact_sets": [{}, {}]}, None)
    assert slab_proof._cycle_state(folded, handle)[2] is (flag is False)
