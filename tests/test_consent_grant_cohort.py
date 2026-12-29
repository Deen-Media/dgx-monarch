"""Consent decisions share a ledger read and eager rescue needs every reply."""

import sys
from threading import RLock
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    __version__,
    consent_store,
    driver_footprint,
    gate_audit,
    gate_ledger,
    mesh_creation,
    mesh_safety,
    mesh_setup,
    runtime_provenance,
)
from dgx_monarch.actor.slab_certificate import SlabCertificateError
from dgx_monarch.gate_audit_vocab import waiver_key
from dgx_monarch.nodes import consent_quarantine as quarantine
from dgx_monarch.nodes import consent_rescue, loaders, render_session, residency_record
from dgx_monarch.refusal import parse_refusal_tag

_HOSTS = ("192.0.2.1", "198.51.100.2")


@pytest.fixture
def _rig():
    """Only supply the missing external directory service in a headless test."""
    assert "folder_paths" not in sys.modules
    paths = SimpleNamespace(get_output_directory=lambda: "synthetic-output",
                            get_full_path=lambda kind, name: None)
    with pytest.MonkeyPatch.context() as local:
        local.setitem(sys.modules, "folder_paths", paths)
        yield paths
        assert sys.modules["folder_paths"] is paths
    assert "folder_paths" not in sys.modules


@pytest.mark.parametrize("mode", ["load", "batch"])
def test_one_snapshot_per_decision(_rig, monkeypatch, mode):
    entries = []
    scans = []
    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "source")

    def read(self):
        scans.append(len(entries))
        return list(entries), 1

    monkeypatch.setattr(gate_ledger.GateLedger, "entries_with_integrity", read)
    row = {"key": "combo", "artifacts": "a", "verdict": "PASS", "capability_context": "local",
           "gate_protocol": gate_ledger.GATE_PROTOCOL_VERSION, "dgx_monarch": __version__,
           "dgx_source": "source"}
    base = quarantine.quarantine_query("combo", "a")
    local = quarantine.quarantine_query("combo", "a", "local")
    foreign = quarantine.quarantine_query("combo", "a", "other")

    reads = []

    def check(expected, aggregate, other):
        before = len(scans)
        if mode == "load":
            assert quarantine.quarantine_decision_for_load("combo", "a", "local").state == expected
        else:
            answers = quarantine.offer_decisions(
                [(base, local), (base, None), (base, foreign), (base, local)])
            assert [answer.state for answer in answers] == [expected, aggregate, other, expected]
        reads.append(scans[before:])

    check("unknown", "unknown", "unknown")
    entries.append((2, row))
    check("clear", "unknown", "unknown")
    entries.append((3, dict(row, capability_context="other", verdict="INCONCLUSIVE")))
    check("denied", "denied", "denied")
    entries.append((4, dict(row, capability_context="other", verdict="FAIL")))
    check("fail", "fail", "fail")
    assert reads == [[0], [1], [2], [3]]


def _inputs(monkeypatch, paths, name, ordinary):
    if not ordinary:
        paths.get_full_path = lambda kind, item: name if item == name else None
    monkeypatch.setattr(driver_footprint, "file_size_bytes", lambda path: 8)
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda host: False)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 1024)
    monkeypatch.setattr(gate_ledger, "artifact_signature", lambda path: "a" * 24)
    monkeypatch.setattr(gate_ledger, "comfy_commit", lambda: "stock")
    monkeypatch.setattr(gate_ledger.GateLedger, "entries_with_integrity", lambda self: ([], 0))
    monkeypatch.setattr(runtime_provenance, "cached_dgx_source_manifest_sha256", lambda: "source")
    monkeypatch.setattr(consent_store, "file_identity", lambda path: "1:2:8:4:5")
    context = consent_rescue.memo_context(name, {})
    combo, artifacts = consent_rescue.combo_identity(name, {}, name)
    kind = consent_rescue.RESCUE_KIND
    record = consent_store.ConsentRecord(
        id="c" * 32, kind=kind, target_guard="loader_footprint_preflight", waiver_class="C",
        artifact=name, path=name, file_identity="1:2:8:4:5", memo_context=context,
        granted_at="2026-01-01 00:00:00", granted_epoch=1767225600, consent_source="panel",
        reason="Synthetic capacity grant", ledger_key=waiver_key(kind, combo), combo_key=combo,
        artifacts=artifacts.current, artifacts_legacy=artifacts.legacy,
        artifacts_legacy_complete=artifacts.legacy_complete, unet_name=name)
    key = consent_store.memo_key(kind, name, context)
    records = {} if ordinary else {key: record.as_json()}
    monkeypatch.setattr(consent_store, "read", lambda: {"consents": records, "auto_rescue": False})
    return record


def _handle(setup, rpc):
    reports = [{"host": host, "rank": index, "world": 2} for index, host in enumerate(_HOSTS)]
    boxes = list(dict.fromkeys(_HOSTS))
    return SimpleNamespace(
        world=2, defunct=False, ensure_setup=setup, call_all=rpc, lock=RLock(),
        config=SimpleNamespace(hosts=[SimpleNamespace(name=host) for host in boxes]),
        owns_hosts=True, n_hosts=len(boxes), gpus_per_host=2 // len(boxes), worker_capabilities=reports,
        setup_key=(2, 1, 1, 1, False, 2, "TORCH_FLASH", True),
        setup_generation=3, setup_cleanup_state=None)


def _unloaded():
    return [{"rank": rank, "host": host, "unloaded": True} for rank, host in enumerate(_HOSTS)]


@pytest.mark.parametrize("loader_type,slot,endpoint", [
    (loaders.DGXMonarchUNETLoader, "cond", "load_model"),
    (loaders.DGXMonarchUncondUNETLoader, "uncond", "load_uncond_model"),
])
@pytest.mark.parametrize("case,ranks", [
    ("empty", []), ("partial", [0]), ("duplicate", [0, 0]),
    ("missing_certificate", [0, 1]), ("stock", [1, 0]), ("slab", [1, 0]),
    ("ordinary", [0, 1]), ("unmeasured_slab", [1, 0]), ("two_copies", [0, 1]), ("another_file", [0, 1]),
], ids=["empty", "partial", "duplicate", "missing", "stock", "slab", "ordinary", "unmeasured_slab",
        "two_copies", "another_file"])
def test_credit_waits_for_required_evidence(_rig, monkeypatch, loader_type, slot, endpoint, case, ranks):
    # A synthetic non-header name takes the no-estimate path. No checkpoint exists.
    name = "synthetic.ckpt"
    ordinary = case == "ordinary"
    record = _inputs(monkeypatch, _rig, name, ordinary)
    if case == "unmeasured_slab":
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: None)
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    monkeypatch.setattr(residency_record, "_UNLOADED", False)
    monkeypatch.setattr(residency_record, "_DROPS", 0)
    observations, calls, certificates, status = [], [], [], []
    residency_record.placed({slot: "old.ckpt"})
    before = residency_record.store_guard()
    in_flight = []

    def credited():
        return residency_record.credit(name, lambda: status.append(slot) or [], slot)[0]

    def price():
        credit = credited()
        estimate = driver_footprint.estimate_driver_footprint(
            profile=driver_footprint.DRIVER_STACK_FAMILIES["minimax_h3"],
            mem_available=1024, weight_bytes=8, weights_resident=credit,
            slab_weights=not ordinary, reserve=0)
        return credit, estimate.weight_bytes

    class Reply(dict):
        def get(self, key, default=None):
            if key == "rank":
                observations.append(("validate", price()))
            return super().get(key, default)

    def reply(rank):
        wire = {"algorithm": "memcmp-tensor-sampled-v1", "digest": "d" * 64, "complete": True,
                "tensors_verified": 2, "tensors_total": 2, "bytes_verified": 8, "checkpoint_bytes": 8,
                "artifact_signature": "a" * 24, "file_identity": f"1:{rank + 2}:8:4:5"}
        if case == "another_file" or (case == "two_copies" and rank == 1):
            wire["artifact_signature"] = "b" * 24  # whole and verified, of a file with other bytes
        stock = case in ("stock", "ordinary")
        cert = None if stock or (case == "missing_certificate" and rank == 1) else wire
        return Reply(rank=rank, host=_HOSTS[rank], gpu_evicted=[], **{slot: {
            "request_key": repr((name, (), (), "stock")),
            "residency": "stock" if stock else "slab", "slab_certificate": cert}})

    def rpc(method, *args, **kwargs):
        calls.append(method)
        observations.append((method, price()))
        if method == "unload":
            return _unloaded()
        assert method == endpoint and args == (name, {}, [])
        assert not before() and not residency_record.held("old.ckpt", slot)
        in_flight.append(residency_record.store_guard())
        return [reply(rank) for rank in ranks]

    def write(ledger, combo, artifacts, commit, **fields):
        certificates.append((combo, artifacts, fields["consent_id"],
                             fields["certificate"]["ranks_certified"]))
        return True

    def setup(topo, attention, sync, policy):
        assert bool(policy.get("slab_weights")) == (not ordinary)

    monkeypatch.setattr(gate_audit, "record_rescue_certificate", write)
    handle = _handle(setup, rpc)
    mesh = SimpleNamespace(handle=handle, topology_preset="uly2", worker_args={},
                           attention="TORCH_FLASH", sync_ulysses=True, world=2)

    def attach(candidate, *, mesh_preflight):
        assert candidate is handle
        mesh_preflight(None, handle.world)
        return handle

    monkeypatch.setattr(loaders, "ensure_live", attach)
    succeeds = case in ("slab", "stock", "ordinary", "unmeasured_slab")
    assert price() == (False, 8)
    if succeeds:
        (model,) = loader_type().load(mesh, name)
        assert (model.slot, model.unet_name) == (slot, name)
    else:
        with pytest.raises(SlabCertificateError) as refused:
            loader_type().load(mesh, name)
        text = str(refused.value)
        assert parse_refusal_tag(text).refusal_class.value == "P" and "See docs/TROUBLESHOOTING.md #54" in text
        says = {"two_copies": "copy the right file over the other one",
                "another_file": "read another file than the consent names"}.get(case, "no byte-verify certificate")
        assert says in text
        assert ("dgxm restart" in text) is (case not in ("two_copies", "another_file"))  # it would change nothing
    assert calls == ([endpoint] if succeeds else [endpoint, "unload"])
    assert len(in_flight) == 1 and not in_flight[0]()
    assert price() == ((True, 0) if succeeds else (False, 8))
    assert residency_record.held(name, slot) is succeeds
    assert not residency_record.held(name, "uncond" if slot == "cond" else "cond")
    assert residency_record.unloaded() is (not succeeds)
    assert certificates == ([(record.combo_key, record.artifacts, record.id, 2)] if case == "slab" else [])
    pending = (True, 0) if ordinary else (False, 8)
    if case in ("stock", "slab", "duplicate", "missing_certificate", "unmeasured_slab"):
        assert any(stage == "validate" for stage, _ in observations)
    assert observations[0][0] == endpoint
    assert [(stage, value) for stage, value in observations if value != pending] == []
    assert not status


@pytest.mark.parametrize("case", [
    "unmeasured", "unmeasured_partial", "changed", "vanished", "renewed",
    "no_rank", "wrong_rank", "wrong_slot", "wrong_host", "mixed",
    "rank_only", "negative", "reversed", "short", "raised",
    "unranked_drop", "wrong_drop_host", "local_duplicate", "local_complete", "local_reversed",
    "wrong_checkpoint", "missing_request", "evicted", "changed_during_load",
])
def test_replacement_rescue_needs_current_authority_and_confirmed_drop(_rig, monkeypatch, case):
    if case.startswith("local_"):
        monkeypatch.setattr(sys.modules[__name__], "_HOSTS", (_HOSTS[0], _HOSTS[0]))
    name = "synthetic.ckpt"
    record = _inputs(monkeypatch, _rig, name, False)
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    monkeypatch.setattr(residency_record, "_DROPS", 0)
    monkeypatch.setattr(residency_record, "_UNLOADED", False)
    if case.startswith("unmeasured"):
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: None)
    writes, calls, active, credits = [], [], [], []
    monkeypatch.setattr(gate_audit, "record_rescue_certificate", lambda *a, **kw: writes.append(kw))
    uncertain = case in {"rank_only", "negative", "reversed", "short", "raised",
                         "unranked_drop", "wrong_drop_host", "local_duplicate", "local_reversed"}

    def rpc(method, *args, **kwargs):
        calls.append(method)
        active.append(render_session.active_render_session() is not None)
        credits.append(residency_record.held(name))
        if method == "unload":
            replies = _unloaded()
            if case == "rank_only":
                return [{"rank": 0}, {"rank": 1}]
            if case == "negative":
                replies[1]["unloaded"] = False
            if case == "unranked_drop":
                del replies[1]["rank"]
            if case == "wrong_drop_host":
                replies[1]["host"] = replies[0]["host"]
            if case == "local_duplicate":
                replies[1]["rank"] = 0
            if case in {"reversed", "local_reversed"}:
                replies.reverse()
            if case == "short":
                replies.pop()
            if case == "raised":
                raise OSError("cleanup failed")
            return replies
        assert method == "load_model"
        rows = [{"rank": rank, "host": host, "gpu_evicted": [],
                 "cond": {"residency": "stock", "slab_certificate": None,
                          "request_key": repr((name, (), (), "stock"))}}
                for rank, host in enumerate(_HOSTS)]
        if uncertain or case in {"unmeasured_partial", "local_complete"}:
            rows.pop()
        elif case == "no_rank":
            del rows[1]["rank"]
        elif case == "wrong_rank":
            rows[1]["rank"] = 2
        elif case == "wrong_slot":
            rows[1]["uncond"] = rows[1].pop("cond")
        elif case == "wrong_host":
            rows[1]["host"] = rows[0]["host"]
        elif case == "mixed":
            rows[1]["cond"]["residency"] = "slab"
        elif case == "wrong_checkpoint":
            rows[1]["cond"]["request_key"] = repr(("other", (), (), "stock"))
        elif case == "missing_request":
            del rows[1]["cond"]["request_key"]
        elif case == "evicted":
            rows[1]["gpu_evicted"] = ["cond"]
        elif case == "changed_during_load":
            monkeypatch.setattr(consent_store, "file_identity", lambda path: "1:3:8:4:5")
        return rows

    def setup(topo, attention, sync, policy):
        assert policy["slab_weights"] is True

    old = _handle(setup, lambda *a, **kw: pytest.fail("dispatched on retired handle"))
    fresh = _handle(setup, rpc)
    mesh = SimpleNamespace(handle=old, topology_preset="uly2", worker_args={},
                           attention="TORCH_FLASH", sync_ulysses=True, world=2)

    def attach(candidate, *, mesh_preflight):
        assert candidate is old and mesh.worker_args["slab_weights"] is True
        mesh_preflight(None, fresh.world)
        if case == "changed":
            monkeypatch.setattr(consent_store, "file_identity", lambda path: "1:3:8:4:5")
        if case == "vanished":
            def missing(path):
                raise FileNotFoundError(path)

            monkeypatch.setattr(consent_store, "file_identity", missing)
        if case == "renewed":
            key = consent_store.record_key(record)
            consent_store.read()["consents"][key]["grant_revision"] = "new"
        return fresh

    monkeypatch.setattr(loaders, "ensure_live", attach)
    loader = loaders.DGXMonarchUNETLoader()
    if case in {"changed", "vanished", "renewed"}:
        with pytest.raises(mesh_safety.ArtifactBindingError):
            loader.load(mesh, name)
        assert not calls and not writes and not residency_record.held(name)
        return
    if case == "unmeasured":
        model, = loader.load(mesh, name)
        assert model.unet_name == name and residency_record.held(name)
        assert calls == ["load_model"]
    else:
        with pytest.raises(SlabCertificateError):
            loader.load(mesh, name)
        assert calls == ["load_model", "unload"]
        assert not residency_record.held(name)
        assert residency_record.unloaded() is (not uncertain)
    assert not writes and all(active) and not any(credits)
    assert old.setup_cleanup_state is None
    if not uncertain:
        assert fresh.setup_cleanup_state is None
        return
    state = fresh.setup_cleanup_state
    assert state is not None and state.generation == fresh.setup_generation
    # A billing observation can identify bytes but cannot authorize their use.
    status = {"models": {"gpu_evicted": [], "cond": {"request_key": repr((name, (), (), "stock"))}}}
    assert residency_record.credit(name, lambda: [status]) == (True, "")
    assert fresh.setup_cleanup_state is state
    with pytest.raises(mesh_setup.TopologyTransitionError):
        mesh_setup.require_endpoint(fresh, "load_model")
    assert mesh_safety.coherent_lifecycle_verdict(fresh, RuntimeError) == "unresolved"
    runtime = {
        "_MESHES": {("current",): fresh}, "_MESH_PENDING": {}, "MeshAttachError": RuntimeError,
        "_coherent_lifecycle_verdict": lambda handle: mesh_safety.coherent_lifecycle_verdict(handle, RuntimeError),
    }
    with pytest.raises(RuntimeError, match="stop is unconfirmed"):
        mesh_creation.admission_occupant(runtime, ("other",))
