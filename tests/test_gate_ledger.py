"""Gate ledger semantics: a verdict binds to the identity that gate_ledger's module docstring
lists; a PASS reads stale when any part of it moves, and a FAIL quarantine stays sticky."""
import copy
import hashlib
import json
import os
import pickle
import sys
import types

import pytest
import torch

import dgx_monarch.gate_ledger as ledger_mod
from dgx_monarch.gate_ledger import (
    GateLedger,
    artifact_set_signature,
    artifact_signature,
    combo_key,
)


def _current_source() -> str:
    """The source digest a lookup compares with: a row that carries it reads stale
    for its protocol number alone."""
    return ledger_mod.runtime_provenance.cached_dgx_source_manifest_sha256()


def test_combo_key_ignores_lora_order_and_detects_name_change():
    a = combo_key("m.safetensors", {"weight_dtype": "default"}, ["x", "y"])
    b = combo_key("m.safetensors", {"weight_dtype": "default"}, ["y", "x"])
    c = combo_key("m.safetensors", {"weight_dtype": "default"}, ["y", "z"])
    assert a == b and a != c


def test_combo_key_is_canonical_for_nested_options_and_binds_every_axis():
    left = combo_key(
        "model.safetensors",
        {"compile": {"mode": "default", "dynamic": False}, "dtype": "bf16"},
        ["style-b.safetensors", "style-a.safetensors"],
    )
    reordered = combo_key(
        "model.safetensors",
        {"dtype": "bf16", "compile": {"dynamic": False, "mode": "default"}},
        ["style-a.safetensors", "style-b.safetensors"],
    )
    assert left == reordered
    assert len(left) == 24
    assert left != combo_key("other.safetensors", {"dtype": "bf16"}, [])
    assert left != combo_key("model.safetensors", {"dtype": "fp16"}, [])
    assert left != combo_key("model.safetensors", {"dtype": "bf16"}, ["other.safetensors"])


def test_artifact_signature_tracks_bytes(tmp_path):
    p = tmp_path / "w.safetensors"
    p.write_bytes(torch.randn(1024).numpy().tobytes())
    s1 = artifact_signature(str(p))
    s2 = artifact_signature(str(p))
    data = p.read_bytes()
    expected = hashlib.sha256(str(len(data)).encode() + data * 3).hexdigest()[:24]
    assert s1 == s2 == expected
    data = bytearray(p.read_bytes())
    data[100] ^= 0xFF
    p.write_bytes(bytes(data))
    assert artifact_signature(str(p)) != s1     # same size, different bytes


def test_artifact_signature_bounds_io_to_sample_windows(tmp_path, monkeypatch):
    p = tmp_path / "large.safetensors"
    data = bytearray(5 * 1024 * 1024)
    p.write_bytes(data)
    advised = []
    reads = []
    real_pread = os.pread

    def tracked_pread(fd, length, offset):
        reads.append((offset, length))
        return real_pread(fd, length, offset)

    monkeypatch.setattr(ledger_mod.os, "pread", tracked_pread)
    monkeypatch.setattr(
        ledger_mod.os,
        "posix_fadvise",
        lambda _fd, offset, length, advice: advised.append((offset, length, advice)),
    )
    before = artifact_signature(str(p))
    assert {offset for offset, _, _ in advised} == {
        0,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
    }
    assert sum(length for _, length, _ in advised) == 3 * 1024 * 1024
    assert all(advice == os.POSIX_FADV_DONTNEED for _, _, advice in advised)
    assert sum(length for _, length in reads) == 3 * 1024 * 1024

    # The bounded fingerprint reads only its sample windows; other bytes do not count.
    data[1_250_000] = 1
    p.write_bytes(data)
    assert artifact_signature(str(p)) == before


def test_artifact_signature_fails_closed_on_a_short_sample_read(tmp_path, monkeypatch):
    p = tmp_path / "truncated-read.safetensors"
    p.write_bytes(b"x" * 4096)
    monkeypatch.setattr(ledger_mod.os, "pread", lambda *_args: b"")
    assert artifact_signature(str(p)) == "unreadable"


def test_artifact_signature_missing_path_is_unreadable(tmp_path):
    assert artifact_signature(str(tmp_path / "missing.safetensors")) == "unreadable"


def test_cached_signature_rechecks_path_after_atomic_replacement(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    old_data = b"A" * 4096
    new_data = b"B" * 4096
    path.write_bytes(old_data)
    replacement.write_bytes(new_data)
    old_signature = artifact_signature(str(path))
    expected = hashlib.sha256(str(len(new_data)).encode() + new_data * 3).hexdigest()[:24]
    real_fstat = os.fstat
    replace_on_first_stat = True

    def replacing_fstat(fd):
        nonlocal replace_on_first_stat
        stat = real_fstat(fd)
        if replace_on_first_stat:
            replace_on_first_stat = False
            replacement.replace(path)
        return stat

    monkeypatch.setattr(ledger_mod.os, "fstat", replacing_fstat)
    assert artifact_signature(str(path)) == expected
    assert expected != old_signature


def test_artifact_set_signature_binds_every_entry_without_truncation():
    prefix = ["a" * 64, "b" * 64]
    left = artifact_set_signature([*prefix, "c" * 64])
    right = artifact_set_signature([*prefix, "d" * 64])
    assert left.current != right.current


def test_artifact_set_signature_is_an_explicit_copyable_value():
    artifacts = artifact_set_signature(["a" * 24, "b" * 24])
    assert not isinstance(artifacts, str)
    assert copy.deepcopy(artifacts) == artifacts
    restored = pickle.loads(pickle.dumps(artifacts))  # noqa: S301 - trusted round-trip
    assert restored == artifacts


def test_artifact_set_signature_pins_current_digest_and_legacy_boundary():
    signatures = ["a" * 24, "b" * 24]
    artifacts = artifact_set_signature(signatures)
    payload = json.dumps(signatures, separators=(",", ":"), ensure_ascii=True)
    assert artifacts.current == hashlib.sha256(payload.encode()).hexdigest()
    assert artifact_set_signature(["x" * 96]).legacy_complete
    assert not artifact_set_signature(["x" * 97]).legacy_complete


def test_comfy_commit_reads_loose_packed_and_detached_git_state(tmp_path, monkeypatch):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.base_path = str(tmp_path)
    folder_paths.__file__ = str(tmp_path / "folder_paths.py")
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    git = tmp_path / ".git"
    refs = git / "refs" / "heads"
    refs.mkdir(parents=True)
    head = git / "HEAD"

    head.write_text("ref: refs/heads/main\n")
    (refs / "main").write_text("1" * 40 + "\n")
    assert ledger_mod.comfy_commit() == "1" * 12

    (refs / "main").unlink()
    (git / "packed-refs").write_text("2" * 40 + " refs/heads/main\n")
    assert ledger_mod.comfy_commit() == "2" * 12

    head.write_text("3" * 40 + "\n")
    assert ledger_mod.comfy_commit() == "3" * 12

    head.unlink()
    assert ledger_mod.comfy_commit() == "unknown"


def test_lookup_accepts_complete_pre_upgrade_artifact_aggregate(tmp_path):
    signatures = ["a" * 24, "b" * 24, "c" * 24]
    artifacts = artifact_set_signature(signatures)
    led = GateLedger(str(tmp_path))

    assert len(artifacts.current) == 64
    assert artifacts.legacy_complete
    led.record("k1", artifacts.legacy, "c1", "PASS")
    assert led.lookup("k1", artifacts, "c1") == "pass"


def test_incomplete_legacy_aggregate_preserves_fail_but_not_pass(tmp_path):
    signatures = ["a" * 24, "b" * 24, "c" * 24, "d" * 24, "e" * 24]
    artifacts = artifact_set_signature(signatures)
    changed = artifact_set_signature([*signatures[:-1], "f" * 24])
    led = GateLedger(str(tmp_path))

    assert not artifacts.legacy_complete
    assert artifacts.current != changed.current
    assert artifacts.legacy == changed.legacy
    led.record("k1", artifacts.legacy, "c1", "PASS")
    assert led.lookup("k1", artifacts, "c1") == "stale"
    assert led.lookup("k1", changed, "c1") == "stale"
    led.record("k1", artifacts.legacy, "c1", "FAIL")
    assert led.lookup("k1", artifacts, "c1") == "fail"
    assert led.lookup("k1", changed, "c1") == "fail"


def test_record_normalizes_explicit_artifact_set_to_current_digest(tmp_path):
    artifacts = artifact_set_signature(["a" * 24])
    led = GateLedger(str(tmp_path))
    led.record("k1", artifacts, "c1", "PASS")
    assert led.entries()[0]["artifacts"] == artifacts.current


def test_lookup_semantics(tmp_path):
    led = GateLedger(str(tmp_path))
    assert led.lookup("k1", "sigA", "c1") == "unknown"
    led.record("k1", "sigA", "c1", "PASS")
    assert led.lookup("k1", "sigA", "c1") == "pass"
    assert led.lookup("k1", "sigB", "c1") == "stale"     # file changed
    assert led.lookup("k1", "sigA", "c2") == "stale"     # comfy changed
    assert led.lookup("k1", "sigA", "unknown") == "stale"  # cannot inherit PASS
    led.record("k1", "sigA", "c1", "FAIL")
    assert led.lookup("k1", "sigA", "c1") == "fail"      # last writer wins
    led.record("k1", "sigA", "c1", "INCONCLUSIVE")
    assert led.lookup("k1", "sigA", "c1") == "inconclusive"
    led.record("k1", "sigA", "c1", "PASS")
    assert led.lookup("k1", "sigA", "c1") == "pass"


def test_unknown_recorded_verdict_never_becomes_a_trust_grant(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "MAYBE")
    state, entry = led.lookup_with_entry("k", "sig", "commit")
    assert state == "unknown"
    assert entry is not None and entry["verdict"] == "MAYBE"


def test_context_value_has_exact_canonical_encoding(tmp_path):
    led = GateLedger(str(tmp_path))
    context = {"world": 2, "worker_args": {"slab_weights": True, "compile_dit": False}}
    expected = '{"worker_args":{"compile_dit":false,"slab_weights":true},"world":2}'
    assert led._context_value(context) == expected
    assert led._context_value(expected) == expected


def test_pass_is_bound_to_protocol_version_and_capability_context(tmp_path):
    led = GateLedger(str(tmp_path))
    slab = {"worker_args": {"slab_weights": True, "lora_low_rss": True,
                            "compile_dit": False}, "world": 2}
    stock = {"worker_args": {"slab_weights": False, "lora_low_rss": True,
                             "compile_dit": False}, "world": 2}
    led.record("k", "artifact", "commit", "PASS", context=slab)
    assert led.lookup("k", "artifact", "commit", slab) == "pass"
    assert led.lookup("k", "artifact", "commit", stock) == "stale"
    changed_config = {**slab, "config_fingerprint": "different-cluster-toml"}
    assert led.lookup("k", "artifact", "commit", changed_config) == "stale"
    row = led.entries()[0]
    # The comment above GATE_PROTOCOL_VERSION in gate_ledger.py records why each
    # version from v4 on was added or burned. Older PASSes re-prove.
    assert ledger_mod.GATE_PROTOCOL_VERSION == 14
    assert row["gate_protocol"] == ledger_mod.GATE_PROTOCOL_VERSION
    assert row["dgx_monarch"]

    # A historical row without the capability identity never grants runtime
    # trust; context-free reporting still reads it.
    led.record("legacy", "artifact", "commit", "PASS")
    assert led.lookup("legacy", "artifact", "commit") == "pass"
    assert led.lookup("legacy", "artifact", "commit", slab) == "stale"


def test_v5_pass_without_frozen_transaction_inputs_reads_stale(tmp_path):
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True}, "world": 2}
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 5,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    led.path = str(tmp_path / "dgxm_gate_ledger.jsonl")
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"


def test_divergent_v6_lineages_read_stale_under_current_protocol(tmp_path):
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True}, "world": 2}
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 6,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_burned_v4_rows_read_stale_not_current_trust(tmp_path):
    """Code committed on 2026-07-10 wrote v4 rows whose semantics were later rejected:
    slab_unreferenced PASS grants and on/auto siblings stamped in both directions. Both
    v4 rows must read stale under the current protocol, so auto-gating re-proves them
    instead of inheriting them."""
    import json

    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True, "lora_low_rss": True},
               "world": 2}
    context_value = led._context_value(context)
    unsafe_rows = [
        {"key": "k", "artifacts": "artifact", "comfy": "commit",
         "verdict": "PASS", "slab_unreferenced": True,
         "cross_mode": "UNREFERENCED", "gate_protocol": 4,
         "dgx_monarch": ledger_mod.__version__, "dgx_source": _current_source(),
         "capability_context": context_value},
        {"key": "k2", "artifacts": "artifact", "comfy": "commit",
         "verdict": "PASS", "stamped": "slab-mode-equivalence",
         "gate_protocol": 4, "dgx_monarch": ledger_mod.__version__, "dgx_source": _current_source(),
         "capability_context": context_value},
    ]
    led.path = str(tmp_path / "dgxm_gate_ledger.jsonl")
    with open(led.path, "w") as f:
        for row in unsafe_rows:
            f.write(json.dumps(row) + "\n")
    assert led.lookup("k", "artifact", "commit", context) == "stale"
    assert led.lookup("k2", "artifact", "commit", context) == "stale"
    # Row shape does not decide trust: the ledger never reads `stamped` or
    # `slab_unreferenced`, and nodes/gate_verdict.py still writes stamped sibling
    # rows at the current protocol. A fresh record still reads pass.
    led.record("k3", "artifact", "commit", "PASS", context=context)
    assert led.lookup("k3", "artifact", "commit", context) == "pass"


def test_recorded_unknown_commit_never_grants_pass(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("k1", "sigA", "unknown", "PASS")
    assert led.lookup("k1", "sigA", "c1") == "stale"
    assert led.lookup("k1", "sigA", "unknown") == "stale"


def test_contextual_pass_is_invalidated_by_package_version(tmp_path, monkeypatch):
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True}, "world": 2}
    led.record("k1", "sigA", "c1", "PASS", context=context)
    assert led.lookup("k1", "sigA", "c1", context) == "pass"

    monkeypatch.setattr(ledger_mod, "__version__", f"{ledger_mod.__version__}+next")
    assert led.lookup("k1", "sigA", "c1", context) == "stale"


def test_fail_quarantine_is_sticky_across_commit_uncertainty(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("k1", "sigA", "unknown", "FAIL")
    assert led.lookup("k1", "sigA", "c1") == "fail"
    assert led.lookup("k1", "sigA", "unknown") == "fail"
    assert led.lookup("k1", "sigB", "c1") == "stale"


def test_lookup_with_entry_pairs_state_with_its_exact_row(tmp_path):
    """Lever recovery reads verdict and row from one scan: a newer row moves
    state and entry together, never a FAIL verdict with another row's levers."""
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True, "lora_low_rss": True},
               "world": 2}
    led.record("k", "sig", "commit", "FAIL",
               detail={"quarantine_levers": ["slab_weights"]}, context=context)
    state, entry = led.lookup_with_entry("k", "sig", "commit", context)
    assert state == "fail"
    assert entry["verdict"] == "FAIL"
    assert entry["quarantine_levers"] == ["slab_weights"]

    led.record("k", "sig", "commit", "INCONCLUSIVE", context=context)
    state, entry = led.lookup_with_entry("k", "sig", "commit", context)
    assert state == "inconclusive"
    assert entry["verdict"] == "INCONCLUSIVE"


def test_lookup_delegates_to_single_read_implementation(tmp_path):
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True}, "world": 2}
    led.record("k", "sig", "commit", "PASS", context=context)
    assert led.lookup("k", "sig", "commit", context) == "pass"
    assert led.lookup_with_entry("k", "sig", "commit", context)[0] == "pass"
    assert led.lookup_with_entry("missing", "sig", "commit", context) == ("unknown", None)
    clean_missing = led.lookup_with_integrity("missing", "sig", "commit", context)
    assert clean_missing.session_pass_safe is True


def test_matching_entry_verdict_filter_skips_newer_other_verdicts(tmp_path):
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True}, "world": 2}
    led.record("k", "sig", "commit", "FAIL",
               detail={"quarantine_levers": ["slab_weights"]}, context=context)
    led.record("k", "sig", "commit", "INCONCLUSIVE", context=context)
    assert led.matching_entry("k", "sig", context)["verdict"] == "INCONCLUSIVE"
    fail_row = led.matching_entry("k", "sig", context, verdict="FAIL")
    assert fail_row["verdict"] == "FAIL"
    assert fail_row["quarantine_levers"] == ["slab_weights"]
    assert led.matching_entry("k", "sig", context, verdict="PASS") is None


def test_matching_entry_skips_every_foreign_identity_before_valid_older_row(tmp_path):
    """Diagnostic/quarantine recovery is as identity-bound as trust lookup."""
    led = GateLedger(str(tmp_path))
    context = {"worker_args": {"slab_weights": True}, "world": 2}
    other_context = {"worker_args": {"slab_weights": False}, "world": 2}
    led.record("k", "sig", "commit", "FAIL", detail={"marker": "valid"}, context=context)
    led.record("other-key", "sig", "commit", "FAIL",
               detail={"marker": "wrong-key"}, context=context)
    led.record("k", "other-sig", "commit", "FAIL",
               detail={"marker": "wrong-artifact"}, context=context)
    led.record("k", "sig", "commit", "FAIL",
               detail={"marker": "wrong-context"}, context=other_context)

    rows = led.entries()
    context_value = led._context_value(context)
    for marker, protocol, version in (
        ("old-protocol", ledger_mod.GATE_PROTOCOL_VERSION - 1, ledger_mod.__version__),
        ("other-version", ledger_mod.GATE_PROTOCOL_VERSION, "0.0.0-test"),
    ):
        rows.append({
            "key": "k",
            "artifacts": "sig",
            "comfy": "commit",
            "verdict": "FAIL",
            "marker": marker,
            "gate_protocol": protocol,
            "dgx_monarch": version,
            "capability_context": context_value,
        })
    with open(led.path, "w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")

    match = led.matching_entry("k", "sig", context, verdict="FAIL")
    assert match is not None
    assert match["marker"] == "valid"


def test_record_concurrent_writers_preserve_every_row(tmp_path):
    """record() takes an advisory flock, so N racing writers leave N intact rows."""
    import threading

    led = GateLedger(str(tmp_path))
    n = 16
    barrier = threading.Barrier(n)

    def write(i):
        barrier.wait()
        led.record(f"k{i}", "sig", "commit", "PASS")

    threads = [threading.Thread(target=write, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    rows = led.entries()
    assert len(rows) == n
    assert {row["key"] for row in rows} == {f"k{i}" for i in range(n)}


def test_record_write_failure_logs_and_leaves_no_durable_row(
    tmp_path, monkeypatch, caplog,
):
    from dgx_monarch import gate_ledger_io

    led = GateLedger(str(tmp_path))

    def fail_dir_open(*_args, **_kwargs):
        raise OSError("read-only ledger directory")

    monkeypatch.setattr(gate_ledger_io, "_open_dir_nofollow", fail_dir_open)
    led.record("k", "sig", "commit", "PASS")

    assert "gate ledger not writable" in caplog.text
    assert not os.path.exists(led.path)
    assert led.lookup("k", "sig", "commit") == "unknown"


def test_retest_guard_atomically_denies_every_context_until_exact_finals(
    tmp_path,
):
    contexts = [
        {"kind": "normal", "worker_args": {"slab_weights": "auto"}},
        {"kind": "fleet", "worker_args": {"slab_weights": "auto"}},
        {"kind": "normal", "worker_args": {"slab_weights": True}},
        {"kind": "fleet", "worker_args": {"slab_weights": True}},
    ]
    led = GateLedger(str(tmp_path))
    for context in contexts:
        led.record("k", "sig", "commit", "PASS", context=context)
        assert led.lookup("k", "sig", "commit", context) == "pass"

    led.begin_retest_required(
        "k", "sig", "commit", contexts, {"phase": "ceremony-preflight"})

    # A fresh instance models restart/crash before any final verdict append.
    restarted = GateLedger(str(tmp_path))
    assert [
        restarted.lookup("k", "sig", "commit", context)
        for context in contexts
    ] == ["inconclusive"] * 4
    guard = restarted.entries()[-1]
    assert guard["verdict"] == "RETESTING"
    assert len(guard["blocked_contexts"]) == 4

    # Final rows supersede the one guard independently. A partial final-write
    # sequence can grant only the context whose PASS was appended.
    restarted.record("k", "sig", "commit", "PASS", context=contexts[0])
    healed = GateLedger(str(tmp_path))
    assert healed.lookup("k", "sig", "commit", contexts[0]) == "pass"
    assert [
        healed.lookup("k", "sig", "commit", context)
        for context in contexts[1:]
    ] == ["inconclusive"] * 3


_RETEST_CONTEXTS = [
    {"kind": "normal", "worker_args": {}},
    {"kind": "fleet", "worker_args": {}},
    {"kind": "normal", "worker_args": {"slab_weights": True}},
]


def _withdrawable_retest(tmp_path):
    """A PASS, an INCONCLUSIVE and no row at all, then one retest over the three."""
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "PASS", context=_RETEST_CONTEXTS[0])
    led.record("k", "sig", "commit", "INCONCLUSIVE", context=_RETEST_CONTEXTS[1])
    before = [led.lookup_with_integrity("k", "sig", "commit", context)
              for context in _RETEST_CONTEXTS]
    led.begin_retest_required("k", "sig", "commit", _RETEST_CONTEXTS,
                              {"phase": "ceremony-preflight", "retest_id": "a" * 32})
    assert [led.lookup("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == ["inconclusive"] * 3
    return led, before


def test_a_withdrawn_retest_reads_exactly_as_the_ledger_stood_before_it(tmp_path):
    """A fleet fault is no verdict: its withdrawal restores each context it denied,
    the PASS, the INCONCLUSIVE and the absent row alike, and every reader sees
    neither row. A process killed before the withdrawal keeps the denial above."""
    led, before = _withdrawable_retest(tmp_path)

    assert led.withdraw_retest("k", "sig", "commit", _RETEST_CONTEXTS, "a" * 32,
                               {"reason": "a fleet fault"}) is True
    restarted = GateLedger(str(tmp_path))
    assert [restarted.lookup_with_integrity("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == before
    assert [entry["verdict"] for entry in restarted.entries()] == ["PASS", "INCONCLUSIVE"]
    with open(restarted.path, encoding="utf-8") as handle:  # append-only: all four rows remain
        assert [json.loads(line)["verdict"] for line in handle] == [
            "PASS", "INCONCLUSIVE", "RETESTING", "WITHDRAWN"]


@pytest.mark.parametrize("change", ["id", "contexts", "source", "commit", "earlier"])
def test_a_withdrawal_that_does_not_match_its_retest_exactly_withdraws_nothing(
        tmp_path, monkeypatch, change):
    led, _before = _withdrawable_retest(tmp_path)
    retest_id, contexts, commit = "a" * 32, _RETEST_CONTEXTS, "commit"
    if change == "id":
        retest_id = "b" * 32
    elif change == "contexts":
        contexts = _RETEST_CONTEXTS[:2]
    elif change == "commit":
        commit = "other"
    elif change == "source":
        cached = ledger_mod.runtime_provenance.cached_dgx_source_manifest_sha256
        monkeypatch.setattr(ledger_mod.runtime_provenance,
                            "cached_dgx_source_manifest_sha256", lambda: "f" * 64)
    if change == "earlier":  # a withdrawal can only follow its retest
        led2 = GateLedger(str(tmp_path / "earlier"))
        assert led2.withdraw_retest("k", "sig", "commit", contexts, retest_id, {})
        led2.begin_retest_required("k", "sig", "commit", contexts, {"retest_id": retest_id})
        led = led2
    else:
        assert led.withdraw_retest("k", "sig", commit, contexts, retest_id, {})
    if change == "source":
        monkeypatch.setattr(ledger_mod.runtime_provenance,
                            "cached_dgx_source_manifest_sha256", cached)
    assert [led.lookup("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == ["inconclusive"] * 3
    assert all(entry["verdict"] != "WITHDRAWN" for entry in led.entries())


def test_a_reader_that_does_not_know_a_withdrawal_still_reads_the_denial(tmp_path, monkeypatch):
    """A build without the pairing sees an audit row it never matches to a combination."""
    from dgx_monarch import gate_ledger_withdrawal
    from dgx_monarch.gate_audit_vocab import trust_rows

    led, _before = _withdrawable_retest(tmp_path)
    assert led.withdraw_retest("k", "sig", "commit", _RETEST_CONTEXTS, "a" * 32, {})
    monkeypatch.setattr(gate_ledger_withdrawal, "drop_withdrawn", lambda entries: entries)
    assert [led.lookup("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == ["inconclusive"] * 3
    assert led.lookup("k", "sig", "commit") == "inconclusive"
    assert [row["verdict"] for row in trust_rows(led.entries())] == [
        "PASS", "INCONCLUSIVE", "RETESTING"]


def test_a_withdrawal_that_cannot_be_written_leaves_the_denial(tmp_path, monkeypatch):
    led, _before = _withdrawable_retest(tmp_path)

    def refuse(*_args, **_kwargs):
        raise OSError("read-only output directory")

    monkeypatch.setattr(led, "_append", refuse)
    assert led.withdraw_retest("k", "sig", "commit", _RETEST_CONTEXTS, "a" * 32, {}) is False
    assert [led.lookup("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == ["inconclusive"] * 3


def test_repair_and_the_consent_quarantine_read_a_withdrawn_retest_as_absent(
        tmp_path, monkeypatch):
    """`dgxm gate --repair` finds no open transaction in a withdrawn retest and the
    consent quarantine reads the PASS it had held; a withdrawal that names another
    retest leaves both reading as today."""
    from dgx_monarch.cli.gate_repair import find_orphans
    from dgx_monarch.nodes import consent_quarantine

    paths = types.ModuleType("folder_paths")
    paths.get_output_directory = lambda: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", paths)
    led, _before = _withdrawable_retest(tmp_path)
    assert led.withdraw_retest("k", "sig", "commit", _RETEST_CONTEXTS, "b" * 32, {})
    assert len(find_orphans(led.entries_with_integrity()[0])[0]) == 1
    assert consent_quarantine.quarantine_decision("k", "sig", _RETEST_CONTEXTS[0]).state == "denied"

    assert led.withdraw_retest("k", "sig", "commit", _RETEST_CONTEXTS, "a" * 32, {})
    assert find_orphans(led.entries_with_integrity()[0]) == ([], 0)
    assert consent_quarantine.quarantine_decision("k", "sig", _RETEST_CONTEXTS[0]).state == "clear"


def test_a_terminal_inconclusive_supersedes_one_blocked_context_only(tmp_path):
    """The abort arm closes its transaction one context at a time (2026-09-02).

    Closing the context the ceremony proved must not close the siblings the
    same row still guards; those stay open for `dgxm gate --repair`.
    """
    contexts = [
        {"kind": "normal", "worker_args": {"slab_weights": "auto"}},
        {"kind": "fleet", "worker_args": {"slab_weights": "auto"}},
        {"kind": "normal", "worker_args": {"slab_weights": True}},
    ]
    led = GateLedger(str(tmp_path))
    led.begin_retest_required("k", "sig", "commit", contexts)

    led.record("k", "sig", "commit", "INCONCLUSIVE",
               {"inconclusive_reasons": ["the FSDP clean-reload proof met a "
                                         "typed class P refusal"]},
               contexts[0])

    closed = GateLedger(str(tmp_path))
    rows = closed.entries()
    assert [row["verdict"] for row in rows] == ["RETESTING", "INCONCLUSIVE"]
    # State-neutral: a closed context reads exactly what the open one read.
    assert [
        closed.lookup("k", "sig", "commit", context) for context in contexts
    ] == ["inconclusive"] * 3
    assert closed.matching_entry(
        "k", "sig", contexts[0], "INCONCLUSIVE") is not None
    assert closed.matching_entry(
        "k", "sig", contexts[1], "INCONCLUSIVE") is None


def test_a_repaired_row_keeps_its_own_time_beside_the_row_it_closed(tmp_path):
    """`_entry` owns "time"; a repair detail may only name the original."""
    context = {"kind": "normal", "worker_args": {"slab_weights": "auto"}}
    led = GateLedger(str(tmp_path))
    led.begin_retest_required("k", "sig", "commit", [context])
    opened = led.entries()[-1]

    led.record("k", "sig", "commit", "INCONCLUSIVE", {
        "origin": "gate_repair",
        "inconclusive_reasons": ["repaired: ceremony ended without a terminal row"],
        "repaired_from_time": opened["time"],
        "repaired_from_line": 1,
    }, context)

    repaired = GateLedger(str(tmp_path)).entries()[-1]
    assert repaired["verdict"] == "INCONCLUSIVE"
    assert repaired["repaired_from_time"] == opened["time"]
    assert repaired["repaired_from_line"] == 1
    assert isinstance(repaired["time"], str) and repaired["time"]
    assert repaired["capability_context"] == led._context_value(context)


@pytest.mark.parametrize("missing_field", ["gate_protocol", "dgx_monarch"])
def test_retest_guard_missing_runtime_identity_cannot_resurrect_older_pass(
    tmp_path, missing_field,
):
    context = {"kind": "normal", "worker_args": {"slab_weights": "auto"}}
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "PASS", context=context)
    guard = {
        "key": "k",
        "artifacts": "sig",
        "comfy": "commit",
        "verdict": "RETESTING",
        "gate_protocol": ledger_mod.GATE_PROTOCOL_VERSION,
        "dgx_monarch": ledger_mod.__version__,
        "blocked_contexts": [led._context_value(context)],
    }
    del guard[missing_field]
    with open(led.path, "a") as stream:
        stream.write(json.dumps(guard) + "\n")

    result = led.lookup_with_integrity("k", "sig", "commit", context)
    assert result.state == "error"
    assert result.entry is not None and result.entry["verdict"] == "PASS"
    assert result.session_pass_safe is False
    assert [entry["verdict"] for entry in led.entries()] == ["PASS"]


def test_retest_guard_write_failure_is_not_best_effort(
    tmp_path, monkeypatch,
):
    from dgx_monarch import gate_ledger_io

    led = GateLedger(str(tmp_path))

    def fail_dir_open(*_args, **_kwargs):
        raise OSError("read-only ledger directory")

    monkeypatch.setattr(gate_ledger_io, "_open_dir_nofollow", fail_dir_open)
    with pytest.raises(
        ledger_mod.GateLedgerWriteError, match="could not durably begin"
    ):
        led.begin_retest_required(
            "k", "sig", "commit", [{"kind": "normal"}])


def test_retest_guard_requires_lock_support_but_record_remains_best_effort(
    tmp_path, monkeypatch,
):
    led = GateLedger(str(tmp_path))
    monkeypatch.setitem(sys.modules, "fcntl", None)

    with pytest.raises(
        ledger_mod.GateLedgerWriteError, match="could not durably begin"
    ):
        led.begin_retest_required(
            "k", "sig", "commit", [{"kind": "normal"}])
    assert led.entries() == []

    assert led.record("diagnostic", "sig", "commit", "INCONCLUSIVE") is True
    assert [entry["key"] for entry in led.entries()] == ["diagnostic"]


def test_existing_ledger_read_error_is_not_clean_unknown(
    tmp_path, monkeypatch,
):
    led = GateLedger(str(tmp_path))
    assert led.lookup("k", "sig", "commit") == "unknown"
    open(led.path, "wb").close()

    def unreadable(*_args, **_kwargs):
        raise PermissionError("denied")

    from dgx_monarch import gate_ledger_io  # the locked read lives there

    monkeypatch.setattr(gate_ledger_io, "_open_nofollow_read", unreadable)
    with pytest.raises(ledger_mod.GateLedgerReadError, match="could not read"):
        led.lookup("k", "sig", "commit")


def test_damaged_newer_row_cannot_resurrect_an_older_pass(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "PASS")
    with open(led.path, "ab") as stream:
        stream.write(
            b'{"key":"k","artifacts":"sig","comfy":"commit",'
            b'"verdict":"FAIL","damaged":"\xff"}\n')

    assert led.lookup("k", "sig", "commit") == "error"
    assert led.entries()[0]["verdict"] == "PASS"


def test_unscoped_damage_does_not_pollute_an_absent_identity_state(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("other", "other-sig", "commit", "FAIL")
    with open(led.path, "ab") as stream:
        stream.write(b'{"torn":')

    # There is no positive target row to resurrect, so the canonical state is
    # still unknown and first-use orchestration may re-prove it. The same scan
    # marks an older process PASS unsafe, because the torn row's key is unknown.
    assert led.lookup_with_entry("new", "sig", "commit") == ("unknown", None)
    result = led.lookup_with_integrity("new", "sig", "commit")
    assert result.state == "unknown"
    assert result.entry is None
    assert result.session_pass_safe is False


def test_unscoped_damage_does_not_pollute_an_unmatched_identity_state(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("target", "old-sig", "commit", "PASS")
    with open(led.path, "ab") as stream:
        stream.write(b'not-json\n')

    result = led.lookup_with_integrity("target", "new-sig", "commit")
    assert result.state == "stale"
    assert result.entry is None
    assert result.session_pass_safe is False


def test_later_exact_pass_heals_older_damage(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "PASS")
    with open(led.path, "ab") as stream:
        stream.write(b'not-json\n')

    assert led.lookup("k", "sig", "commit") == "error"
    led.record("k", "sig", "commit", "PASS")
    assert GateLedger(str(tmp_path)).lookup("k", "sig", "commit") == "pass"


@pytest.mark.parametrize(
    "damaged",
    [
        b'[]\n',
        b'{"key":"k"}\n',
        b'{"key":"k","artifacts":"sig","comfy":7,"verdict":"FAIL"}\n',
    ],
)
def test_non_dict_and_invalid_schema_rows_taint_older_positive_authority(
    tmp_path, damaged,
):
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "PASS")
    with open(led.path, "ab") as stream:
        stream.write(damaged)

    assert led.lookup("k", "sig", "commit") == "error"


def test_capability_token_and_ledger_share_strict_canonical_encoding():
    context = {
        "world": 2,
        "worker_args": {
            "slab_weights": True,
            "private_metadata": ["stable", {"rank": 1}],
        },
    }
    reordered = {
        "worker_args": {
            "private_metadata": ["stable", {"rank": 1}],
            "slab_weights": True,
        },
        "world": 2,
    }

    expected = GateLedger._context_value(context)
    token = ledger_mod.gate_verdict_token("key", "artifact", "commit", context)
    reordered_token = ledger_mod.gate_verdict_token(
        "key", "artifact", "commit", reordered)

    assert expected == GateLedger._context_value(reordered)
    assert token == reordered_token
    assert token[3] == expected


@pytest.mark.parametrize("opaque", [object(), {"set-values"}])
def test_capability_context_rejects_opaque_metadata_before_grant_or_record(
    tmp_path, opaque,
):
    context = {"worker_args": {"_private": opaque}}
    copied_context = copy.deepcopy(context)

    for candidate in (context, copied_context):
        with pytest.raises(TypeError):
            ledger_mod.gate_verdict_token(
                "key", "artifact", "commit", candidate)
        with pytest.raises(TypeError):
            GateLedger._context_value(candidate)

    led = GateLedger(str(tmp_path))
    with pytest.raises(TypeError):
        led.record("key", "artifact", "commit", "PASS", context=context)
    assert not os.path.exists(led.path)


@pytest.mark.parametrize(
    "context",
    [
        {"worker_args": {"value": float("nan")}},
        {"worker_args": {"value": float("inf")}},
        {"worker_args": {"value": float("-inf")}},
    ],
)
def test_capability_context_rejects_non_finite_numbers(context):
    with pytest.raises(ValueError, match="Out of range float values"):
        ledger_mod.gate_verdict_token("key", "artifact", "commit", context)
    with pytest.raises(ValueError, match="Out of range float values"):
        GateLedger._context_value(context)


@pytest.mark.parametrize(
    "context",
    [
        {"worker_args": {1: "integer key"}},
        {"worker_args": {"tuple": ("not", "a", "JSON", "array")}},
    ],
)
def test_capability_context_rejects_non_json_container_shapes(context):
    with pytest.raises(TypeError, match="only JSON-native values"):
        ledger_mod.gate_verdict_token("key", "artifact", "commit", context)
    with pytest.raises(TypeError, match="only JSON-native values"):
        GateLedger._context_value(context)


def test_v7_pass_without_fsdp_clean_reload_reads_stale_under_v8(tmp_path):
    led = GateLedger(str(tmp_path))
    context = {
        "worker_args": {"slab_weights": False, "lora_low_rss": False},
        "world": 2,
        "resolved_topology": {
            "ulysses": 2,
            "ring": 1,
            "cfg": 1,
            "dp": 1,
            "fsdp": True,
        },
        "proof_scope": "fsdp_clean_reload_v1",
    }
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 7,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_v8_pass_without_the_byte_verify_rule_reads_stale_under_v9(tmp_path):
    """v9 changed what a trusted PASS means: a pre-gate slab load is permitted
    only under a byte-verify certificate, and every bypass writes a
    permanent waiver row. A v8 PASS predates both, so it re-proves once per
    (combination, artifact digest, comfy commit, capability context) on first
    use. No migration and no backfill: the JSONL keeps every older row."""
    led = GateLedger(str(tmp_path))
    context = {
        "worker_args": {"slab_weights": True, "lora_low_rss": True},
        "world": 1,
    }
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 8,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    # Context-free reporting still reads the historical row.
    assert led.lookup("k", "artifact", "commit") == "pass"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_v11_pass_reads_stale_under_v12(tmp_path):
    """v11 slab PASS rows lacked exact current rank-cohort evidence.

    A response count alone cannot prove that each rank participated in the
    current setup generation, so every v11 PASS re-proves once.
    """
    led = GateLedger(str(tmp_path))
    context = {
        "worker_args": {"slab_weights": True, "lora_low_rss": False},
        "world": 2,
    }
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 11,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_v12_pass_reads_stale_under_v13(tmp_path):
    """v12 PASS rows predate the fourth class-K waiver kind (shard-quant scale).

    A semantic change to the frozen waiver vocabulary advances the protocol, so
    every v12 PASS re-proves once.
    """
    led = GateLedger(str(tmp_path))
    context = {
        "worker_args": {"slab_weights": True, "lora_low_rss": False},
        "world": 2,
    }
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 12,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_v13_pass_reads_stale_under_v14(tmp_path, monkeypatch):
    """v13 PASS rows predate the ``studio`` consent source in the frozen vocabulary.

    A new member of the frozen audit vocabulary advances the protocol, so every
    v13 PASS re-proves once. Both rows carry the current source digest, so the
    protocol number alone separates the stale row from the live one.
    """
    source = "a" * 64
    monkeypatch.setattr(
        ledger_mod.runtime_provenance,
        "cached_dgx_source_manifest_sha256",
        lambda: source,
    )
    led = GateLedger(str(tmp_path))
    context = {
        "worker_args": {"slab_weights": True, "lora_low_rss": False},
        "world": 2,
    }
    rows = [
        {
            "key": key,
            "artifacts": "artifact",
            "comfy": "commit",
            "verdict": "PASS",
            "gate_protocol": protocol,
            "dgx_monarch": ledger_mod.__version__,
            "dgx_source": source,
            "capability_context": led._context_value(context),
        }
        for key, protocol in (("k", 13), ("current", ledger_mod.GATE_PROTOCOL_VERSION))
    ]
    with open(led.path, "w") as f:
        f.write("".join(json.dumps(row) + "\n" for row in rows))

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    assert led.lookup("current", "artifact", "commit", context) == "pass"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_v9_cross_mode_pass_without_repeat_identity_reads_stale_under_v10(tmp_path):
    """v9 could record PASS when slab matched stock but the repeated slab
    render diverged. v10 requires both comparisons, so every v9 PASS re-proves.
    """
    led = GateLedger(str(tmp_path))
    context = {
        "worker_args": {"slab_weights": True, "lora_low_rss": False},
        "world": 1,
    }
    row = {
        "key": "k",
        "artifacts": "artifact",
        "comfy": "commit",
        "verdict": "PASS",
        "gate_protocol": 9,
        "dgx_monarch": ledger_mod.__version__,
        "dgx_source": _current_source(),
        "capability_context": led._context_value(context),
    }
    with open(led.path, "w") as f:
        f.write(json.dumps(row) + "\n")

    assert led.lookup("k", "artifact", "commit", context) == "stale"
    assert led.lookup("k", "artifact", "commit") == "pass"
    led.record("fresh", "artifact", "commit", "PASS", context=context)
    assert led.lookup("fresh", "artifact", "commit", context) == "pass"


def test_contextual_authority_and_token_bind_exact_dgx_source(tmp_path, monkeypatch):
    source = "a" * 64
    monkeypatch.setattr(
        ledger_mod.runtime_provenance,
        "cached_dgx_source_manifest_sha256",
        lambda: source,
    )
    led = GateLedger(str(tmp_path))
    pass_context = {"kind": "normal", "world": 2}
    inconclusive_context = {"kind": "fleet", "world": 1}
    retest_context = {"kind": "normal", "world": 1}

    led.record("k", "artifact", "commit", "PASS", context=pass_context)
    led.record(
        "k", "artifact", "commit", "INCONCLUSIVE",
        context=inconclusive_context,
    )
    led.begin_retest_required("k", "artifact", "commit", [retest_context])

    rows = led.entries()
    assert [row["dgx_source"] for row in rows] == [source] * 3
    assert led.lookup("k", "artifact", "commit", pass_context) == "pass"
    assert led.lookup("k", "artifact", "commit", inconclusive_context) == "inconclusive"
    assert led.lookup("k", "artifact", "commit", retest_context) == "inconclusive"
    token = ledger_mod.gate_verdict_token(
        "k", "artifact", "commit", pass_context)
    assert token[-3:] == (
        source, str(ledger_mod.GATE_PROTOCOL_VERSION), str(ledger_mod.__version__))


def test_contextual_legacy_authority_without_dgx_source_reads_stale(tmp_path):
    context = {"kind": "normal", "world": 2}
    context_value = GateLedger._context_value(context)
    for verdict, unscoped_state in (
        ("PASS", "pass"),
        ("INCONCLUSIVE", "inconclusive"),
        ("RETESTING", "inconclusive"),
    ):
        led = GateLedger(str(tmp_path / verdict.lower()))
        row = {
            "key": "k",
            "artifacts": "artifact",
            "comfy": "commit",
            "verdict": verdict,
            "gate_protocol": ledger_mod.GATE_PROTOCOL_VERSION,
            "dgx_monarch": ledger_mod.__version__,
        }
        if verdict == "RETESTING":
            row["blocked_contexts"] = [context_value]
        else:
            row["capability_context"] = context_value
        led._append(row, strict_lock=False)

        result = led.lookup_with_integrity("k", "artifact", "commit", context)
        assert result.state == "stale"
        assert result.entry == row
        assert result.session_pass_safe is False
        assert led.lookup("k", "artifact", "commit") == unscoped_state


def test_same_version_source_change_invalidates_after_process_cache_reset(
    tmp_path, monkeypatch,
):
    source = ["a" * 64]
    cached_source = ledger_mod.runtime_provenance.cached_dgx_source_manifest_sha256
    cached_source.cache_clear()
    monkeypatch.setattr(
        ledger_mod.runtime_provenance,
        "dgx_source_manifest_sha256",
        lambda: source[0],
    )
    try:
        led = GateLedger(str(tmp_path))
        context = {"kind": "normal", "world": 2}
        led.record("k", "artifact", "commit", "PASS", context=context)
        before = ledger_mod.gate_verdict_token(
            "k", "artifact", "commit", context)
        row = led.entries()[0]

        source[0] = "b" * 64
        assert led.lookup("k", "artifact", "commit", context) == "pass"
        assert ledger_mod.gate_verdict_token(
            "k", "artifact", "commit", context) == before

        # A process restart gets a fresh cache; clear() models that boundary.
        cached_source.cache_clear()
        result = led.lookup_with_integrity("k", "artifact", "commit", context)
        assert (result.state, result.entry, result.session_pass_safe) == (
            "stale", row, False)
        assert led.matching_entry(
            "k", "artifact", context, verdict="PASS") is None
        after = ledger_mod.gate_verdict_token(
            "k", "artifact", "commit", context)
        assert after != before and after[-3] == source[0]
        assert led.lookup("k", "artifact", "commit") == "pass"

        led.record("failed", "artifact", "commit", "FAIL", context=context)
        assert "dgx_source" not in led.entries()[-1]
        source[0] = "c" * 64
        cached_source.cache_clear()
        assert led.lookup("failed", "artifact", "other-commit", context) == "fail"
    finally:
        cached_source.cache_clear()


@pytest.mark.parametrize("newer_verdict", ["PASS", "INCONCLUSIVE", "RETESTING"])
def test_foreign_source_row_cannot_displace_sticky_fail_or_revive_older_pass(
    tmp_path, monkeypatch, newer_verdict,
):
    source = ["a" * 64]
    monkeypatch.setattr(
        ledger_mod.runtime_provenance,
        "cached_dgx_source_manifest_sha256",
        lambda: source[0],
    )
    led = GateLedger(str(tmp_path))
    context = {"kind": "normal", "world": 2}
    led.record("failed", "artifact", "commit", "FAIL", context=context)
    fail_row = led.entries()[-1]
    led.record("positive", "artifact", "commit", "PASS", context=context)
    led.record("healed", "artifact", "commit", "FAIL", context=context)
    led.record("healed", "artifact", "commit", "PASS", context=context)

    source[0] = "b" * 64
    if newer_verdict == "RETESTING":
        led.begin_retest_required(
            "failed", "artifact", "commit", [context])
        led.begin_retest_required(
            "positive", "artifact", "commit", [context])
        led.begin_retest_required(
            "healed", "artifact", "commit", [context])
    else:
        led.record(
            "failed", "artifact", "commit", newer_verdict, context=context)
        led.record(
            "positive", "artifact", "commit", newer_verdict, context=context)
        led.record(
            "healed", "artifact", "commit", newer_verdict, context=context)

    source[0] = "a" * 64
    result = led.lookup_with_integrity(
        "failed", "artifact", "commit", context)
    assert (result.state, result.entry) == ("fail", fail_row)
    positive = led.lookup_with_integrity(
        "positive", "artifact", "commit", context)
    assert positive.state == "stale"
    assert positive.session_pass_safe is False
    assert led.lookup("healed", "artifact", "commit", context) == "stale"


def test_retest_source_manifest_failure_is_typed_and_writes_nothing(
    tmp_path, monkeypatch,
):
    def fail_source_manifest():
        raise RuntimeError("source changed while hashing")

    monkeypatch.setattr(
        ledger_mod.runtime_provenance,
        "cached_dgx_source_manifest_sha256",
        fail_source_manifest,
    )
    led = GateLedger(str(tmp_path))

    with pytest.raises(ledger_mod.GateLedgerWriteError, match="durably begin"):
        led.begin_retest_required(
            "k", "artifact", "commit", [{"kind": "normal"}])

    assert not os.path.exists(led.path)


@pytest.mark.parametrize("audit_verdict", ["WAIVER", "CAPACITY_CERTIFIED"])
def test_source_failure_preserves_unscoped_diagnostics_and_audit_rows(
    tmp_path, monkeypatch, audit_verdict,
):
    led = GateLedger(str(tmp_path))
    context = {"kind": "normal"}
    led.record("trusted", "artifact", "commit", "PASS", context=context)
    pass_row = led.entries()[-1]
    monkeypatch.setattr(
        ledger_mod.runtime_provenance,
        "cached_dgx_source_manifest_sha256",
        lambda: (_ for _ in ()).throw(RuntimeError("manifest unavailable")),
    )

    assert led.lookup("trusted", "artifact", "commit") == "pass"
    assert led.matching_entry("trusted", "artifact") == pass_row
    assert led.record(
        "audit", "artifact", "commit", audit_verdict,
        context={"record": audit_verdict.lower()},
    )
    audit_row = led.entries()[-1]
    assert "dgx_source" not in audit_row
    assert led.lookup(
        "audit", "artifact", "commit",
        {"record": audit_verdict.lower()},
    ) == "unknown"


def test_public_entries_returns_the_intact_diagnostic_snapshot(tmp_path):
    led = GateLedger(str(tmp_path))
    led.record("k", "sig", "commit", "FAIL")

    rows = led.entries()
    positioned, damage = led.entries_with_integrity()

    assert rows == led.entries()
    assert positioned == [(1, rows[0])] and damage == 0
    rows[0]["verdict"] = "PASS"
    assert led.lookup("k", "sig", "commit") == "fail"


def test_the_first_append_to_a_fresh_directory_syncs_the_directory(tmp_path, monkeypatch):
    """The file's bytes are durable; without this the name that reaches them is not.

    ``consent_routes`` writes the permanent audit row here before the consent
    memo, and the memo syncs its own parent, so a power cut right after a first
    grant on a fresh output directory could take the whole ledger while the
    memo survived. A later append syncs the directory too, because nothing the
    process saw earlier proves the name is still the one it synced.
    """
    directory = tmp_path / "fresh"
    gate = GateLedger(str(directory))
    synced: list[tuple[bool, int]] = []
    real_fsync = os.fsync

    def record_kind(fd):
        st = os.fstat(fd)
        synced.append((st.st_mode & 0o170000 == 0o040000, st.st_ino))
        return real_fsync(fd)

    monkeypatch.setattr(ledger_mod.os, "fsync", record_kind)
    assert gate.record("combo", "sig", "commit", "PASS")
    assert [is_dir for is_dir, _ino in synced] == [True, True, False, True]
    assert [ino for is_dir, ino in synced if is_dir] == [
        os.stat(tmp_path).st_ino,
        os.stat(tmp_path).st_ino,
        os.stat(directory).st_ino,
    ]

    synced.clear()
    assert gate.record("combo", "sig", "commit", "FAIL")
    assert [is_dir for is_dir, _ino in synced] == [False, True]
    assert [ino for is_dir, ino in synced if is_dir] == [os.stat(directory).st_ino]


# What ``record`` answers for a row written whose directory sync then failed.
NAME_NOT_DURABLE = ledger_mod.gate_ledger_withdrawal.NAME_NOT_DURABLE


@pytest.mark.parametrize("failure", ["open", "fsync"])
def test_a_first_row_whose_directory_will_not_sync_is_not_reported_durable(
        tmp_path, monkeypatch, failure):
    """The row is on disk, but its file's name may not survive a power cut, so the
    write is not reported durable (``NAME_NOT_DURABLE``, never True): an audit row
    then refuses its grant and no consent is saved without its row. Reversed on
    purpose since its first form: the retry against the now-existing file syncs the
    directory again, so while the sync keeps failing the retry answers the same,
    where it used to answer True with no sync. It answered False before the answer
    told a written row apart."""
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    gate = GateLedger(str(fresh))
    from dgx_monarch import gate_ledger_io

    real_open, real_fsync = os.open, os.fsync
    real_fsync_dir = gate_ledger_io.fsync_directory

    def failing_open(path, flags, *args, **kwargs):
        if flags & getattr(os, "O_DIRECTORY", 0):
            raise OSError("no directory handle here")
        return real_open(path, flags, *args, **kwargs)

    def refuse_sync_open(_directory):
        raise OSError("no directory handle here")

    def refuse_fsync(fd):
        if os.fstat(fd).st_mode & 0o170000 == 0o040000:
            raise OSError(5, "directory sync failed")
        return real_fsync(fd)

    if failure == "open":
        with monkeypatch.context() as mp:
            mp.setattr(gate_ledger_io.os, "open", failing_open)
            with pytest.raises(OSError, match="no directory handle here"):
                real_fsync_dir(str(fresh))
        monkeypatch.setattr(gate_ledger_io, "fsync_directory", refuse_sync_open)
    else:
        monkeypatch.setattr(ledger_mod.os, "fsync", refuse_fsync)
    assert gate.record("combo", "sig", "commit", "PASS") == NAME_NOT_DURABLE
    assert gate.lookup("combo", "sig", "commit") == "pass"
    assert gate.record("combo", "sig", "commit", "FAIL") == NAME_NOT_DURABLE

    # When the directory cannot be opened or parent sync fails before creation, nothing is written.
    uncreated = tmp_path / "uncreated"
    gate_new = GateLedger(str(uncreated))
    if failure == "open":
        with monkeypatch.context() as mp:
            mp.setattr(gate_ledger_io.os, "open", failing_open)
            assert gate_new.record("combo", "sig", "commit", "PASS") is False
            assert not uncreated.exists()
    else:
        assert gate_new.record("combo", "sig", "commit", "PASS") is False
        assert not uncreated.exists()


def test_a_retry_after_a_failed_directory_sync_syncs_until_one_succeeds(tmp_path, monkeypatch):
    """Every append syncs the ledger's directory: the retry after a failed sync, and
    the appends after one that worked (reversed on purpose: those used to skip it)."""
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    gate = GateLedger(str(fresh))
    real_fsync, directory_syncs, failing = os.fsync, [], [True]

    def fsync(fd):
        if os.fstat(fd).st_mode & 0o170000 == 0o040000:
            directory_syncs.append(failing[0])
            if failing[0]:
                raise OSError(5, "directory sync failed")
        return real_fsync(fd)

    monkeypatch.setattr(ledger_mod.os, "fsync", fsync)
    assert gate.record("combo", "sig", "commit", "PASS") == NAME_NOT_DURABLE
    failing[0] = False
    assert gate.record("combo", "sig", "commit", "FAIL") is True  # the retry synced
    assert gate.record("combo", "sig", "commit", "PASS") is True
    assert directory_syncs == [True, False, False]  # one sync per append


def test_a_ledger_deleted_and_written_again_syncs_its_new_name(tmp_path, monkeypatch):
    """A synced path that is empty again (deleted or moved aside, then written by
    the same process) is a new name, and the append syncs the directory again, as
    every append does."""
    gate = GateLedger(str(tmp_path / "fresh"))
    real_fsync, directory_syncs = os.fsync, []

    def fsync(fd):
        if os.fstat(fd).st_mode & 0o170000 == 0o040000:
            directory_syncs.append(os.fstat(fd).st_ino)
        return real_fsync(fd)

    monkeypatch.setattr(ledger_mod.os, "fsync", fsync)
    assert gate.record("combo", "sig", "commit", "PASS")
    assert gate.record("combo", "sig", "commit", "PASS")
    fresh_ino = os.stat(tmp_path / "fresh").st_ino
    parent_ino = os.stat(tmp_path).st_ino
    assert directory_syncs == [parent_ino, parent_ino, fresh_ino, fresh_ino]
    os.unlink(gate.path)
    assert gate.record("combo", "sig", "commit", "FAIL")
    assert directory_syncs == [parent_ino, parent_ino, fresh_ino, fresh_ino, fresh_ino]


def _directory_syncs(monkeypatch, failing):
    """Count directory syncs, and fail each one while ``failing[0]`` is true."""
    real_fsync, seen = os.fsync, []

    def fsync(fd):
        if os.fstat(fd).st_mode & 0o170000 == 0o040000:
            seen.append("failed" if failing[0] else "synced")
            if failing[0]:
                raise OSError(5, "directory sync failed")
        return real_fsync(fd)

    monkeypatch.setattr(ledger_mod.os, "fsync", fsync)
    return seen


def test_a_recreated_ledger_whose_directory_will_not_sync_is_not_durable_on_the_retry(
        tmp_path, monkeypatch):
    """A ledger this process synced, then deleted and written again, is a new name.
    While the directory sync of that new name fails, no append is reported durable,
    the retry against the now non-empty file included: what this process knew
    about the old file says nothing about the new one. No identity of the file is
    read, so a filesystem that gives the new file the old one's inode changes
    nothing (that was a second case here while the process kept a memory)."""
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    gate = GateLedger(str(fresh))
    failing = [False]
    syncs = _directory_syncs(monkeypatch, failing)
    assert gate.record("combo", "sig", "commit", "PASS") is True
    os.unlink(gate.path)
    failing[0] = True
    assert gate.record("combo", "sig", "commit", "FAIL") == NAME_NOT_DURABLE
    assert gate.record("combo", "sig", "commit", "FAIL") == NAME_NOT_DURABLE  # syncs again
    failing[0] = False
    assert gate.record("combo", "sig", "commit", "FAIL") is True
    assert gate.record("combo", "sig", "commit", "PASS") is True
    assert syncs == ["synced", "failed", "failed", "synced", "synced"]


def test_a_ledger_moved_aside_and_made_again_by_another_writer_syncs_its_new_name(
        tmp_path, monkeypatch):
    """The path holds another file than the one this process synced, and it is not
    empty: a writer whose own directory sync never ran made it. Its name is not
    known durable here, so the append syncs the directory, and fails while that
    sync fails."""
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    gate = GateLedger(str(fresh))
    failing = [False]
    syncs = _directory_syncs(monkeypatch, failing)
    assert gate.record("combo", "sig", "commit", "PASS") is True
    os.rename(gate.path, gate.path + ".aside")
    with open(gate.path, "wb") as other:
        other.write((json.dumps({"key": "combo", "artifacts": "sig", "comfy": "commit",
                                 "verdict": "FAIL"}) + "\n").encode())
    failing[0] = True
    assert gate.record("combo", "sig", "commit", "PASS") == NAME_NOT_DURABLE
    assert gate.record("combo", "sig", "commit", "PASS") == NAME_NOT_DURABLE
    failing[0] = False
    assert gate.record("combo", "sig", "commit", "PASS") is True
    assert gate.record("combo", "sig", "commit", "PASS") is True
    assert syncs == ["synced", "failed", "failed", "synced", "synced"]


def _away_and_back(path, how):
    """Give the ledger's own file a new directory entry at the same path."""
    if how == "moved":
        os.rename(path, path + ".aside")
        os.rename(path + ".aside", path)
    else:
        os.link(path, path + ".other")
        os.unlink(path)
        os.link(path + ".other", path)
        os.unlink(path + ".other")


@pytest.mark.parametrize("how", ["moved", "hard-linked"])
def test_a_ledger_taken_away_and_put_back_syncs_the_name_it_now_has(
        tmp_path, monkeypatch, how):
    """The same file, with its rows, under a directory entry nobody has synced: the
    entry was made by the move or the link back. The append syncs the directory
    again, is not reported durable while that sync fails, and its retry syncs once
    more."""
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    gate = GateLedger(str(fresh))
    failing = [False]
    syncs = _directory_syncs(monkeypatch, failing)
    assert gate.record("combo", "sig", "commit", "PASS") is True
    identity = os.stat(gate.path).st_ino
    _away_and_back(gate.path, how)
    assert os.stat(gate.path).st_ino == identity  # the very file, not one made again
    assert gate.record("combo", "sig", "commit", "PASS") is True
    assert syncs == ["synced", "synced"]
    _away_and_back(gate.path, how)
    failing[0] = True
    assert gate.record("combo", "sig", "commit", "FAIL") == NAME_NOT_DURABLE
    assert gate.record("combo", "sig", "commit", "FAIL") == NAME_NOT_DURABLE  # syncs again
    failing[0] = False
    assert gate.record("combo", "sig", "commit", "FAIL") is True
    assert syncs == ["synced", "synced", "failed", "failed", "synced"]


def test_no_append_leaves_a_descriptor_or_a_memory_of_the_ledger_behind(tmp_path, monkeypatch):
    """Between appends the process holds no descriptor of a ledger (a deleted one's
    blocks are freed at once, and its filesystem can be unmounted) and remembers
    nothing about one: a failed append and a ledger deleted between two appends
    included, over more ledgers than any bound would have kept."""
    from dgx_monarch import gate_ledger_io

    def open_descriptors():
        return sorted(os.listdir("/proc/self/fd"))

    failing = [False]
    syncs = _directory_syncs(monkeypatch, failing)
    gates = [GateLedger(str(tmp_path / f"out-{index}")) for index in range(12)]
    before = open_descriptors()
    for gate in gates:
        assert gate.record("combo", "sig", "commit", "PASS") is True
    os.unlink(gates[0].path)
    assert gates[0].record("combo", "sig", "commit", "FAIL") is True
    failing[0] = True
    assert gates[1].record("combo", "sig", "commit", "FAIL") == NAME_NOT_DURABLE
    assert open_descriptors() == before
    # Each newly created out-<i> syncs parent marker + parent mkdir + out-<i> (3 * 12), plus 2 appends.
    assert len(syncs) == 3 * len(gates) + 2
    state = {name: value for name, value in vars(gate_ledger_io).items()
             if isinstance(value, (dict, list, set)) and not name.startswith("__")}
    assert state == {}, state  # no table a ledger could be remembered in


def _replace_while_the_writer_waits(monkeypatch, gate, replace, times):
    """Run ``replace`` just before each of the first ``times`` lock attempts: what a
    writer sees when the ledger changes between its open and its lock."""
    from dgx_monarch import gate_ledger_io

    real_lock, calls = gate_ledger_io._lock, []

    def lock(handle, exclusive, **how):
        calls.append(handle)
        if exclusive and len(calls) <= times:
            replace()
        return real_lock(handle, exclusive, **how)

    monkeypatch.setattr(gate_ledger_io, "_lock", lock)
    return calls


@pytest.mark.parametrize("replaced_by", ["another writer's file", "nothing"])
def test_a_ledger_replaced_while_its_writer_waited_for_the_lock_gets_the_row_at_the_path(
        tmp_path, monkeypatch, replaced_by):
    """The writer opened one file and the path names another by the time it holds
    the lock (deleted, or moved aside and made again). A row written to the file
    it opened would reach no reader of the path and still be answered True, so
    the writer opens the path again and writes there."""
    gate = GateLedger(str(tmp_path / "fresh"))
    assert gate.record("combo", "sig", "commit", "FAIL") is True
    aside = gate.path + ".aside"

    def replace():
        os.rename(gate.path, aside)
        if replaced_by != "nothing":
            with open(gate.path, "wb") as other:
                other.write(b'{"key":"other","verdict":"FAIL"}\n')

    calls = _replace_while_the_writer_waits(monkeypatch, gate, replace, 1)
    assert gate.record("combo", "sig", "commit", "PASS") is True
    with open(aside, "rb") as moved:
        assert [json.loads(line)["verdict"] for line in moved] == ["FAIL"]  # no row went there
    with open(gate.path, "rb") as current:
        assert json.loads(current.readlines()[-1])["verdict"] == "PASS"
    assert GateLedger(str(tmp_path / "fresh")).lookup("combo", "sig", "commit") == "pass"
    assert len(calls) == 2 and all(handle.closed for handle in calls)


def test_a_ledger_replaced_at_every_attempt_writes_nothing_and_is_not_reported_durable(
        tmp_path, monkeypatch):
    """Fail closed: a path that names another file each time the lock is taken gets
    no row anywhere, and the write answers False (a retest then refuses to begin)."""
    from dgx_monarch import gate_ledger_io
    from dgx_monarch.gate_ledger import GateLedgerWriteError

    gate = GateLedger(str(tmp_path / "fresh"))
    assert gate.record("combo", "sig", "commit", "FAIL") is True
    moved: list[str] = []

    def replace():
        moved.append(f"{gate.path}.aside-{len(moved)}")
        os.rename(gate.path, moved[-1])

    calls = _replace_while_the_writer_waits(monkeypatch, gate, replace, 10 ** 6)
    assert gate.record("combo", "sig", "commit", "PASS") is False
    assert len(calls) == gate_ledger_io._OPEN_TRIES and all(handle.closed for handle in calls)
    with pytest.raises(GateLedgerWriteError):
        gate.begin_retest_required("combo", "sig", "commit", _RETEST_CONTEXTS,
                                   {"retest_id": "c" * 32})
    written = b"".join(open(path, "rb").read() for path in moved)
    assert written.count(b"\n") == 1 and b'"PASS"' not in written and b"RETESTING" not in written


def test_a_withdrawal_whose_directory_will_not_sync_says_what_a_reader_reads(
        tmp_path, monkeypatch, caplog):
    """The WITHDRAWN row is written and fsynced, then the directory sync fails. The
    row is in the file and pairs with its retest, so every reader reads the
    verdicts from before the retest: neither log line may say the denial stands,
    and the answer is neither "withdrawn and durable" nor "not written"."""
    import logging
    import shutil
    from types import SimpleNamespace

    from dgx_monarch import gate_ledger_withdrawal
    from dgx_monarch.mesh import MeshAttachError
    from dgx_monarch.nodes import gate_retest

    def same_rows_in_a_new_file():
        # So the case does not lean on what a process may know about the file.
        shutil.copyfile(led.path, led.path + ".copy")
        os.replace(led.path + ".copy", led.path)

    led, before = _withdrawable_retest(tmp_path)
    same_rows_in_a_new_file()
    failing = [True]
    _directory_syncs(monkeypatch, failing)
    with caplog.at_level(logging.WARNING):
        took = led.withdraw_retest("k", "sig", "commit", _RETEST_CONTEXTS, "a" * 32, {})
    restarted = GateLedger(str(tmp_path))
    assert [restarted.lookup_with_integrity("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == before
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "denial stands" not in said and "was not withdrawn" not in said
    assert "the withdrawal row is in the ledger" in said and "power cut" in said
    assert took == gate_ledger_withdrawal.NAME_NOT_DURABLE and took is not True and took

    # The ceremony's own line, through the real ledger, for a second retest.
    failing[0] = False
    led.begin_retest_required("k", "sig", "commit", _RETEST_CONTEXTS, {"retest_id": "b" * 32})
    same_rows_in_a_new_file()
    failing[0] = True
    retest = gate_retest.Retest({})
    retest.opened, retest.retest_id = True, "b" * 32
    retest.where = (led, "k", SimpleNamespace(current="sig"), "commit", _RETEST_CONTEXTS)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        retest.withdraw(MeshAttachError("no mesh"), origin="auto_first_use", run_id="", model="m")
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "denial stands" not in said and "did not take the withdrawal" not in said
    assert "its retest withdrawn in the ledger" in said and "power cut" in said
    assert [GateLedger(str(tmp_path)).lookup_with_integrity("k", "sig", "commit", context)
            for context in _RETEST_CONTEXTS] == before


def test_a_verdict_whose_directory_will_not_sync_says_what_a_reader_reads(
        tmp_path, monkeypatch, caplog):
    """A FAIL row written and fsynced whose directory sync then fails is read by
    every reader, so ``record`` answers as the withdrawal does, neither "durable"
    nor "not written", and its log line says the row is in the ledger."""
    import logging

    gate = GateLedger(str(tmp_path))
    assert gate.record("combo", "sig", "commit", "PASS") is True
    _directory_syncs(monkeypatch, [True])
    with caplog.at_level(logging.WARNING):
        took = gate.record("combo", "sig", "commit", "FAIL")
    assert took == NAME_NOT_DURABLE and took is not True
    assert GateLedger(str(tmp_path)).lookup("combo", "sig", "commit") == "fail"
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "will not persist" not in said and "not writable" not in said
    assert "the row is in the ledger and readers read it" in said and "power cut" in said


def test_a_reader_does_not_wait_past_its_bound_for_a_stopped_writer(tmp_path, monkeypatch):
    """A writer stopped while it holds the lock (Ctrl-Z, a frozen cgroup, a stalled
    fsync) must not hold the render path: the read waits at most its bound, then
    reads without the lock."""
    import fcntl
    import time as time_mod

    from dgx_monarch import gate_ledger_io

    monkeypatch.setattr(gate_ledger_io, "READ_LOCK_DEADLINE_S", 0.2)
    gate = GateLedger(str(tmp_path))
    assert gate.record("combo", "sig", "commit", "PASS")
    with open(gate.path, "a+b") as stopped:
        fcntl.flock(stopped.fileno(), fcntl.LOCK_EX)
        started = time_mod.monotonic()
        entries, damage = gate.entries_with_integrity()
        waited = time_mod.monotonic() - started
        fcntl.flock(stopped.fileno(), fcntl.LOCK_UN)
    assert 0.15 <= waited < 10
    assert [entry["verdict"] for _line, entry in entries] == ["PASS"] and damage == 0


def test_the_first_writer_syncs_the_new_name_before_it_lets_go_of_the_lock(
        tmp_path, monkeypatch):
    """No second writer can take the lock, append and return before the name is durable."""
    import fcntl

    from dgx_monarch import gate_ledger_io

    events: list[str] = []
    real_flock, real_sync = fcntl.flock, gate_ledger_io.fsync_directory

    def flock(fd, operation):
        if operation == fcntl.LOCK_UN and (os.fstat(fd).st_mode & 0o170000) == 0o100000:
            events.append("unlock")
        return real_flock(fd, operation)

    def sync(directory):
        events.append("directory synced")
        return real_sync(directory)

    monkeypatch.setattr(fcntl, "flock", flock)
    monkeypatch.setattr(gate_ledger_io, "fsync_directory", sync)
    assert GateLedger(str(tmp_path / "fresh")).record("combo", "sig", "commit", "PASS")
    assert events == ["directory synced", "unlock"]


def test_ledger_nested_ancestor_creation_syncs_every_created_parent_and_refuses_symlinks_or_swaps(
    tmp_path, monkeypatch,
):
    import threading

    from dgx_monarch import gate_ledger_io

    # 1. Nested multi-level creation syncs each newly created parent in order before file write, then leaf dir.
    deep = tmp_path / "lvl1" / "lvl2" / "lvl3"
    synced_dir_inos: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd):
        st = os.fstat(fd)
        if st.st_mode & 0o170000 == 0o040000:
            synced_dir_inos.append(st.st_ino)
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", spy_fsync)
        assert GateLedger(str(deep)).record("combo", "sig", "commit", "PASS") is True
    assert synced_dir_inos == [
        os.stat(tmp_path).st_ino,
        os.stat(tmp_path).st_ino,
        os.stat(tmp_path / "lvl1").st_ino,
        os.stat(tmp_path / "lvl1").st_ino,
        os.stat(tmp_path / "lvl1" / "lvl2").st_ino,
        os.stat(tmp_path / "lvl1" / "lvl2").st_ino,
        os.stat(deep).st_ino,
    ]

    # 2. Failed post-mkdir parent sync leaves the parent's per-child marker so a retry while
    # parent sync still fails cannot bypass durability; once parent sync succeeds, retry clears it.
    retry_dir = tmp_path / "retry1" / "retry2"
    retry2_marker = tmp_path / "retry1" / gate_ledger_io._marker_name("retry2")
    retry1_sync_seen = [0]

    def fail_mid_parent(fd):
        st = os.fstat(fd)
        if (
            st.st_mode & 0o170000 == 0o040000
            and (tmp_path / "retry1").exists()
            and st.st_ino == os.stat(tmp_path / "retry1").st_ino
        ):
            retry1_sync_seen[0] += 1
            # Let the first (pre-mkdir marker) sync succeed, then fail the second (post-mkdir) and third (retry).
            if retry1_sync_seen[0] in (2, 3):
                raise OSError(5, "mid ancestor sync failed")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", fail_mid_parent)
        assert GateLedger(str(retry_dir)).record("combo", "sig", "commit", "PASS") is False
        assert retry_dir.is_dir() and retry2_marker.exists()
        # Second attempt sees retry1's per-child marker and still fails closed.
        assert GateLedger(str(retry_dir)).record("combo", "sig", "commit", "PASS") is False
        assert retry2_marker.exists()
        assert GateLedger(str(retry_dir)).lookup("combo", "sig", "commit") == "unknown"
        # Third attempt syncs retry1, clears the marker, and persists the row durably.
        assert GateLedger(str(retry_dir)).record("combo", "sig", "commit", "PASS") is True
        assert not retry2_marker.exists()
        assert GateLedger(str(retry_dir)).lookup("combo", "sig", "commit") == "pass"

    # 3. Concurrent creator holds LOCK_EX on parent across post-mkdir fsync so a peer cannot publish early.
    import fcntl

    conc_parent = tmp_path / "conc_parent"
    conc_parent.mkdir()
    conc_parent_ino = os.stat(conc_parent).st_ino
    conc_target = conc_parent / "child"
    in_parent_sync = threading.Event()
    peer_waiting_on_lock = threading.Event()
    release_parent_sync = threading.Event()
    peer_result: list[tuple[str, object]] = []
    real_flock = fcntl.flock
    conc_sync_calls = [0]

    def spy_flock(fd, op):
        if (op & fcntl.LOCK_SH) == fcntl.LOCK_SH and os.fstat(fd).st_ino == conc_parent_ino and in_parent_sync.is_set():
            peer_waiting_on_lock.set()
        return real_flock(fd, op)

    def slow_parent_sync(fd):
        st = os.fstat(fd)
        if st.st_mode & 0o170000 == 0o040000 and st.st_ino == conc_parent_ino:
            conc_sync_calls[0] += 1
            if conc_sync_calls[0] == 1:
                return real_fsync(fd)
            if conc_sync_calls[0] == 2:
                in_parent_sync.set()
                assert release_parent_sync.wait(timeout=5.0)
            raise OSError(5, "parent sync failed under lock")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(fcntl, "flock", spy_flock)
        mp.setattr(gate_ledger_io.os, "fsync", slow_parent_sync)
        t_creator = threading.Thread(
            target=lambda: peer_result.append(("creator", GateLedger(str(conc_target)).record("k", "s", "c", "PASS"))),
        )
        t_creator.start()
        assert in_parent_sync.wait(timeout=2.0)
        t_peer = threading.Thread(
            target=lambda: peer_result.append(("peer", GateLedger(str(conc_target)).record("k", "s", "c", "FAIL"))),
        )
        t_peer.start()
        # Peer reaches LOCK_SH on conc_parent and blocks while creator still holds LOCK_EX.
        assert peer_waiting_on_lock.wait(timeout=2.0)
        t_peer.join(timeout=0.1)
        assert t_peer.is_alive()
        release_parent_sync.set()
        t_creator.join(timeout=2.0)
        t_peer.join(timeout=2.0)
        assert not t_creator.is_alive() and not t_peer.is_alive()
    assert len(peer_result) == 2
    assert ("creator", False) in peer_result
    assert ("peer", False) in peer_result

    # 4. A symlinked ledger file is refused. The append itself follows no symlinked directory and no '..'
    # either: ``GateLedger`` hands it a path whose links are already followed, so one met here was put there since.
    def append(directory):
        gate_ledger_io.append_row(os.path.join(directory, ledger_mod.LEDGER_NAME), {"key": "k"}, strict_lock=False)

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_existing = outside / "existing_sub"
    outside_existing.mkdir()
    outside_target = outside / "target.jsonl"
    outside_target.write_text("", encoding="utf-8")

    sym_file_dir = tmp_path / "symfile_dir"
    sym_file_dir.mkdir()
    sym_gate = GateLedger(str(sym_file_dir))
    os.symlink(str(outside_target), sym_gate.path)
    assert sym_gate.record("combo", "sig", "commit", "PASS") is False
    assert outside_target.read_text(encoding="utf-8") == ""

    sym_dir = tmp_path / "sym_dir"
    os.symlink(str(outside), str(sym_dir), target_is_directory=True)
    with pytest.raises(NotADirectoryError, match="'sym_dir' is a link"):
        append(str(sym_dir))
    assert not (outside / os.path.basename(sym_gate.path)).exists()
    with pytest.raises(NotADirectoryError, match="'sym_dir' is a link"):
        append(str(sym_dir / "child"))
    assert not (outside / "child").exists()
    # Intermediate symlink whose target subdirectory already exists must still be refused.
    with pytest.raises(NotADirectoryError, match="'sym_dir' is a link"):
        append(str(sym_dir / "existing_sub"))
    assert not (outside_existing / os.path.basename(sym_gate.path)).exists()
    # Traversal with '..' past a symlink must be refused before normalization can fold it away.
    parent_a = tmp_path / "parent_a"
    parent_a.mkdir()
    os.symlink(str(outside_existing), str(parent_a / "link"), target_is_directory=True)
    traversal_path = os.path.join(str(parent_a), "link", "..", "ledger_out")
    with pytest.raises(OSError, match="disallowed component"):
        append(traversal_path)
    assert not (parent_a / "ledger_out").exists()
    assert not (outside / "ledger_out").exists()

    # 5. Path moved away after file fsync (before or during directory sync) returns False, NOT NAME_NOT_DURABLE.
    swap_dir = tmp_path / "swap_dir"
    swap_dir.mkdir()
    swap_gate = GateLedger(str(swap_dir))
    swapped = [False]

    def swap_after_file_sync(fd):
        res = real_fsync(fd)
        if not swapped[0] and (os.fstat(fd).st_mode & 0o170000) != 0o040000:
            swapped[0] = True
            os.rename(swap_gate.path, swap_gate.path + ".moved")
        return res

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", swap_after_file_sync)
        assert swap_gate.record("combo", "sig", "commit", "PASS") is False
        assert swap_gate.lookup("combo", "sig", "commit") == "unknown"

    # 6. Directory flock OSError fails closed without creating or writing.
    lock_fail_dir = tmp_path / "lock_fail" / "nested"

    def fail_dir_flock(fd, op):
        if (os.fstat(fd).st_mode & 0o170000) == 0o040000 and (op & ~fcntl.LOCK_NB) in (fcntl.LOCK_SH, fcntl.LOCK_EX):
            raise OSError(37, "no locks available")
        return real_flock(fd, op)

    with monkeypatch.context() as mp:
        mp.setattr(fcntl, "flock", fail_dir_flock)
        assert GateLedger(str(lock_fail_dir)).record("combo", "sig", "commit", "PASS") is False
        assert not (tmp_path / "lock_fail").exists()

    # 7. Directory ABA swap during directory sync still syncs original held dir_fd A (never B),
    # and a non-restored A -> B replacement fails closed as False.
    aba_dir = tmp_path / "aba_dir"
    aba_dir.mkdir()
    aba_orig_ino = os.stat(aba_dir).st_ino
    aba_aside = tmp_path / "aba_aside"
    aba_gate = GateLedger(str(aba_dir))
    synced_aba_inos: list[int] = []
    real_fsync_dir = gate_ledger_io.fsync_directory

    def aba_sync_wrapper(directory):
        os.rename(aba_dir, aba_aside)
        aba_dir.mkdir()
        try:
            return real_fsync_dir(directory)
        finally:
            os.rmdir(aba_dir)
            os.rename(aba_aside, aba_dir)

    def record_dir_fsync(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000:
            synced_aba_inos.append(st.st_ino)
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io, "fsync_directory", aba_sync_wrapper)
        mp.setattr(gate_ledger_io.os, "fsync", record_dir_fsync)
        assert aba_gate.record("combo", "sig", "commit", "PASS") is True
    assert synced_aba_inos == [aba_orig_ino]

    def permanent_dir_swap(directory):
        os.rename(aba_dir, aba_aside)
        aba_dir.mkdir()
        return real_fsync_dir(directory)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io, "fsync_directory", permanent_dir_swap)
        assert aba_gate.record("combo", "sig", "commit", "FAIL") is False

    # 8. No descriptor leak when fallback parent sync fails without fcntl.
    nofcntl_dir = tmp_path / "nofcntl_existing"
    nofcntl_dir.mkdir()
    fds_before = sorted(os.listdir("/proc/self/fd"))

    def fail_all_dir_fsync(fd):
        if (os.fstat(fd).st_mode & 0o170000) == 0o040000:
            raise OSError(5, "fallback ancestor sync failed")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "fcntl", None)
        mp.setattr(gate_ledger_io.os, "fsync", fail_all_dir_fsync)
        for _ in range(3):
            assert GateLedger(str(nofcntl_dir)).record("combo", "sig", "commit", "PASS") is False
    assert sorted(os.listdir("/proc/self/fd")) == fds_before

    # 9. Failed post-mkdir parent sync never deletes a concurrent replacement directory by name.
    rep_parent = tmp_path / "rep_parent"
    rep_parent.mkdir()
    rep_parent_ino = os.stat(rep_parent).st_ino
    rep_child = rep_parent / "child"
    rep_aside = tmp_path / "rep_orig_child"
    replacement_ino: list[int] = []
    rep_sync_calls = [0]

    def swap_during_parent_sync(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == rep_parent_ino:
            rep_sync_calls[0] += 1
            if rep_sync_calls[0] == 1:
                return real_fsync(fd)
            os.rename(rep_child, rep_aside)
            rep_child.mkdir()
            replacement_ino.append(os.stat(rep_child).st_ino)
            raise OSError(5, "parent sync failed after external replacement")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", swap_during_parent_sync)
        assert GateLedger(str(rep_child)).record("combo", "sig", "commit", "PASS") is False
    assert len(replacement_ino) == 1
    assert rep_child.is_dir() and os.stat(rep_child).st_ino == replacement_ino[0]

    # 10. A concurrent empty directory appearing right before os.mkdir is preserved (same inode)
    # and its parent is still synced even without fcntl.
    race_parent = tmp_path / "race_parent"
    race_parent.mkdir()
    race_parent_ino = os.stat(race_parent).st_ino
    race_child = race_parent / "child"
    raced_ino: list[int] = []
    race_parent_syncs = [0]

    def appear_before_mkdir(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == race_parent_ino:
            race_parent_syncs[0] += 1
            res = real_fsync(fd)
            if race_parent_syncs[0] == 1 and not race_child.exists():
                race_child.mkdir()
                raced_ino.append(os.stat(race_child).st_ino)
            return res
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "fcntl", None)
        mp.setattr(gate_ledger_io.os, "fsync", appear_before_mkdir)
        assert GateLedger(str(race_child)).record("combo", "sig", "commit", "PASS") is True
    assert len(raced_ino) == 1
    assert os.stat(race_child).st_ino == raced_ino[0]
    assert race_parent_syncs[0] >= 2
    assert GateLedger(str(race_child)).lookup("combo", "sig", "commit") == "pass"

    # 11. KeyboardInterrupt after os.mkdir before post-mkdir parent fsync leaves the parent marker
    # intact so a subsequent writer must still sync the parent before trusting the directory.
    intr_parent = tmp_path / "intr_parent"
    intr_parent.mkdir()
    intr_parent_ino = os.stat(intr_parent).st_ino
    intr_child = intr_parent / "child"
    intr_marker = intr_parent / gate_ledger_io._marker_name("child")
    intr_syncs = [0]

    def interrupt_after_mkdir(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == intr_parent_ino:
            intr_syncs[0] += 1
            if intr_syncs[0] == 2:
                raise KeyboardInterrupt("interrupted before post-mkdir parent sync")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", interrupt_after_mkdir)
        with pytest.raises(KeyboardInterrupt):
            GateLedger(str(intr_child)).record("combo", "sig", "commit", "PASS")
    assert intr_child.is_dir() and intr_marker.exists()
    followup_parent_syncs: list[int] = []

    def count_followup_sync(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == intr_parent_ino:
            followup_parent_syncs.append(st.st_ino)
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", count_followup_sync)
        assert GateLedger(str(intr_child)).record("combo", "sig", "commit", "PASS") is True
    assert followup_parent_syncs == [intr_parent_ino]
    assert not intr_marker.exists()

    # 12. Lockless interleaving: Writer B seeing Writer A's pre-mkdir marker never clears it
    # prematurely and always syncs the parent after opening the child that Writer A created.
    il_parent = tmp_path / "il_parent"
    il_parent.mkdir()
    il_parent_ino = os.stat(il_parent).st_ino
    il_child = il_parent / "child"
    il_marker = il_parent / gate_ledger_io._marker_name("child")
    il_marker.mkdir(mode=0o700)
    real_open = os.open
    post_open_parent_syncs: list[int] = []
    child_created_on_open = [False]

    def appear_just_before_open(path, flags, *args, **kwargs):
        if path == "child" and not child_created_on_open[0]:
            child_created_on_open[0] = True
            il_child.mkdir()
        return real_open(path, flags, *args, **kwargs)

    def track_post_open_sync(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == il_parent_ino and child_created_on_open[0]:
            post_open_parent_syncs.append(st.st_ino)
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "fcntl", None)
        mp.setattr(gate_ledger_io.os, "open", appear_just_before_open)
        mp.setattr(gate_ledger_io.os, "fsync", track_post_open_sync)
        assert GateLedger(str(il_child)).record("combo", "sig", "commit", "PASS") is True
    # Initial open plus both _still_named walks see the retained marker and sync il_parent.
    assert post_open_parent_syncs == [il_parent_ino] * 3
    assert il_marker.exists()

    # 13. Concurrent directory swap during post-mkdir parent sync fails closed and keeps marker.
    sw_parent = tmp_path / "sw_parent"
    sw_parent.mkdir()
    sw_parent_ino = os.stat(sw_parent).st_ino
    sw_child = sw_parent / "child"
    sw_aside = tmp_path / "sw_aside"
    sw_marker = sw_parent / gate_ledger_io._marker_name("child")
    sw_syncs = [0]

    def swap_during_successful_sync(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == sw_parent_ino:
            sw_syncs[0] += 1
            res = real_fsync(fd)
            if sw_syncs[0] == 2:
                os.rename(sw_child, sw_aside)
                sw_child.mkdir()
            return res
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", swap_during_successful_sync)
        assert GateLedger(str(sw_child)).record("combo", "sig", "commit", "PASS") is False
    assert sw_marker.exists()
    assert GateLedger(str(sw_child)).lookup("combo", "sig", "commit") == "unknown"

    # 14. KeyboardInterrupt inside _unlock_fd after opening child leaks no file descriptor.
    ul_dir = tmp_path / "ul_dir"
    ul_dir.mkdir()
    ul_fds_before = sorted(os.listdir("/proc/self/fd"))
    real_unlock_fd = gate_ledger_io._unlock_fd
    ul_interrupted = [False]

    def interrupt_unlock(fd):
        real_unlock_fd(fd)
        if not ul_interrupted[0] and (os.fstat(fd).st_mode & 0o170000) == 0o040000:
            ul_interrupted[0] = True
            raise KeyboardInterrupt("interrupted while unlocking parent dir")

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io, "_unlock_fd", interrupt_unlock)
        with pytest.raises(KeyboardInterrupt):
            GateLedger(str(ul_dir)).record("combo", "sig", "commit", "PASS")
    assert ul_interrupted[0]
    assert sorted(os.listdir("/proc/self/fd")) == ul_fds_before

    # 15. Parent-sync ABA swap (A -> B during parent fsync -> A before lstat) triggers follow-up
    # parent sync of restored A, and fails closed keeping the marker if that follow-up sync fails.
    aba_p1 = tmp_path / "aba_p1"
    aba_p1.mkdir()
    aba_p1_ino = os.stat(aba_p1).st_ino
    aba_c1 = aba_p1 / "child"
    aba_c1_aside = tmp_path / "aba_c1_aside"
    aba_m1 = aba_p1 / gate_ledger_io._marker_name("child")
    aba_p1_syncs = [0]

    def aba_once_then_clean(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == aba_p1_ino:
            aba_p1_syncs[0] += 1
            if aba_p1_syncs[0] == 2:
                os.rename(aba_c1, aba_c1_aside)
                aba_c1.mkdir()
                try:
                    return real_fsync(fd)
                finally:
                    os.rmdir(aba_c1)
                    os.rename(aba_c1_aside, aba_c1)
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", aba_once_then_clean)
        assert GateLedger(str(aba_c1)).record("combo", "sig", "commit", "PASS") is True
    # First sync persisted marker, second saw ABA swap, third cleanly synced restored child A.
    assert aba_p1_syncs[0] == 3
    assert not aba_m1.exists()

    aba_p2 = tmp_path / "aba_p2"
    aba_p2.mkdir()
    aba_p2_ino = os.stat(aba_p2).st_ino
    aba_c2 = aba_p2 / "child"
    aba_c2_aside = tmp_path / "aba_c2_aside"
    aba_m2 = aba_p2 / gate_ledger_io._marker_name("child")
    aba_p2_syncs = [0]

    def aba_then_fail_followup(fd):
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == aba_p2_ino:
            aba_p2_syncs[0] += 1
            if aba_p2_syncs[0] == 2:
                os.rename(aba_c2, aba_c2_aside)
                aba_c2.mkdir()
                try:
                    return real_fsync(fd)
                finally:
                    os.rmdir(aba_c2)
                    os.rename(aba_c2_aside, aba_c2)
            if aba_p2_syncs[0] >= 3:
                raise OSError(5, "follow-up parent sync failed after ABA")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fsync", aba_then_fail_followup)
        assert GateLedger(str(aba_c2)).record("combo", "sig", "commit", "PASS") is False
    assert aba_p2_syncs[0] == 3
    assert aba_m2.exists()
    assert GateLedger(str(aba_c2)).lookup("combo", "sig", "commit") == "unknown"

    # 16. Pre-existing FIFO, symlink, or non-empty file at marker path fails closed immediately
    # without blocking or unlinking the unexpected object (both missing-child and existing-child).
    import stat

    fifo_parent = tmp_path / "fifo_parent"
    fifo_parent.mkdir()
    fifo_marker = fifo_parent / gate_ledger_io._marker_name("child")
    os.mkfifo(str(fifo_marker))
    assert GateLedger(str(fifo_parent / "child")).record("combo", "sig", "commit", "PASS") is False
    assert stat.S_ISFIFO(os.lstat(fifo_marker).st_mode)
    (fifo_parent / "child").mkdir()
    assert GateLedger(str(fifo_parent / "child")).record("combo", "sig", "commit", "PASS") is False
    assert stat.S_ISFIFO(os.lstat(fifo_marker).st_mode)

    sym_mk_parent = tmp_path / "sym_mk_parent"
    sym_mk_parent.mkdir()
    (sym_mk_parent / "child").mkdir()
    decoy = tmp_path / "decoy_marker_target"
    decoy.write_text("keep", encoding="utf-8")
    sym_mk = sym_mk_parent / gate_ledger_io._marker_name("child")
    os.symlink(str(decoy), str(sym_mk))
    assert GateLedger(str(sym_mk_parent / "child")).record("combo", "sig", "commit", "PASS") is False
    assert os.path.islink(sym_mk) and decoy.read_text(encoding="utf-8") == "keep"

    nonempty_parent = tmp_path / "nonempty_mk_parent"
    nonempty_parent.mkdir()
    (nonempty_parent / "child").mkdir()
    nonempty_mk = nonempty_parent / gate_ledger_io._marker_name("child")
    nonempty_mk.write_bytes(b"payload")
    assert GateLedger(str(nonempty_parent / "child")).record("combo", "sig", "commit", "PASS") is False
    assert nonempty_mk.read_bytes() == b"payload"

    empty_file_parent = tmp_path / "empty_file_mk_parent"
    empty_file_parent.mkdir()
    (empty_file_parent / "child").mkdir()
    empty_file_mk = empty_file_parent / gate_ledger_io._marker_name("child")
    empty_file_mk.write_bytes(b"")
    assert GateLedger(str(empty_file_parent / "child")).record("combo", "sig", "commit", "PASS") is False
    assert empty_file_mk.is_file() and empty_file_mk.read_bytes() == b""

    nonempty_dir_parent = tmp_path / "nonempty_dir_mk_parent"
    nonempty_dir_parent.mkdir()
    (nonempty_dir_parent / "child").mkdir()
    nonempty_dir_mk = nonempty_dir_parent / gate_ledger_io._marker_name("child")
    nonempty_dir_mk.mkdir(mode=0o700)
    (nonempty_dir_mk / "keep.txt").write_text("keep", encoding="utf-8")
    assert GateLedger(str(nonempty_dir_parent / "child")).record("combo", "sig", "commit", "PASS") is False
    assert (nonempty_dir_mk / "keep.txt").read_text(encoding="utf-8") == "keep"

    # 17. Equal-timestamp parent-sync ABA (identical fstat timestamps before and after A to B to A)
    # is still caught by kernel inotify so restored A receives a clean follow-up parent fsync
    # before marker removal, and fails closed keeping the marker if that follow-up sync fails.
    from types import SimpleNamespace

    real_fstat = os.fstat

    def frozen_fstat(fd):
        st = real_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode, st_ino=st.st_ino, st_dev=st.st_dev, st_nlink=st.st_nlink,
            st_uid=st.st_uid, st_gid=st.st_gid, st_size=st.st_size,
            st_mtime_ns=1_000_000_000, st_ctime_ns=1_000_000_000,
        )

    eq_p1 = tmp_path / "eq_aba_p1"
    eq_p1.mkdir()
    eq_p1_ino = os.stat(eq_p1).st_ino
    eq_c1 = eq_p1 / "child"
    eq_c1_aside = tmp_path / "eq_c1_aside"
    eq_m1 = eq_p1 / gate_ledger_io._marker_name("child")
    eq_p1_syncs = [0]

    def eq_aba_once(fd):
        st = real_fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == eq_p1_ino:
            eq_p1_syncs[0] += 1
            if eq_p1_syncs[0] == 2:
                os.rename(eq_c1, eq_c1_aside)
                eq_c1.mkdir()
                try:
                    return real_fsync(fd)
                finally:
                    os.rmdir(eq_c1)
                    os.rename(eq_c1_aside, eq_c1)
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fstat", frozen_fstat)
        mp.setattr(gate_ledger_io.os, "fsync", eq_aba_once)
        assert GateLedger(str(eq_c1)).record("combo", "sig", "commit", "PASS") is True
    assert eq_p1_syncs[0] == 3
    assert not eq_m1.exists()

    eq_p2 = tmp_path / "eq_aba_p2"
    eq_p2.mkdir()
    eq_p2_ino = os.stat(eq_p2).st_ino
    eq_c2 = eq_p2 / "child"
    eq_c2_aside = tmp_path / "eq_c2_aside"
    eq_m2 = eq_p2 / gate_ledger_io._marker_name("child")
    eq_p2_syncs = [0]

    def eq_aba_fail_followup(fd):
        st = real_fstat(fd)
        if (st.st_mode & 0o170000) == 0o040000 and st.st_ino == eq_p2_ino:
            eq_p2_syncs[0] += 1
            if eq_p2_syncs[0] == 2:
                os.rename(eq_c2, eq_c2_aside)
                eq_c2.mkdir()
                try:
                    return real_fsync(fd)
                finally:
                    os.rmdir(eq_c2)
                    os.rename(eq_c2_aside, eq_c2)
            if eq_p2_syncs[0] >= 3:
                raise OSError(5, "follow-up parent sync failed after equal-timestamp ABA")
        return real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(gate_ledger_io.os, "fstat", frozen_fstat)
        mp.setattr(gate_ledger_io.os, "fsync", eq_aba_fail_followup)
        assert GateLedger(str(eq_c2)).record("combo", "sig", "commit", "PASS") is False
    assert eq_p2_syncs[0] == 3
    assert eq_m2.is_dir()
    assert GateLedger(str(eq_c2)).lookup("combo", "sig", "commit") == "unknown"

    # 18. External replacement of marker right before rmdir cleanup never deletes an unrelated
    # nonempty file, symlink, FIFO, or populated directory; append fails closed.
    real_rmdir = os.rmdir
    for kind in ("file", "symlink", "fifo", "populated_dir"):
        rp_parent = tmp_path / f"rp_cleanup_{kind}"
        rp_parent.mkdir()
        rp_child = rp_parent / "child"
        rp_marker = rp_parent / gate_ledger_io._marker_name("child")
        rp_decoy = tmp_path / f"rp_decoy_{kind}"
        rp_decoy.write_text("decoy-safe", encoding="utf-8")
        replaced = [False]

        def replace_before_rmdir(path, *args, _kind=kind, _marker=rp_marker,
                                 _decoy=rp_decoy, _flag=replaced, **kwargs):
            if path == _marker.name and not _flag[0]:
                _flag[0] = True
                if _kind == "populated_dir":
                    (_marker / "victim.txt").write_bytes(b"important-data")
                else:
                    real_rmdir(_marker)
                    if _kind == "file":
                        _marker.write_bytes(b"unrelated-nonempty-file")
                    elif _kind == "symlink":
                        os.symlink(str(_decoy), str(_marker))
                    elif _kind == "fifo":
                        os.mkfifo(str(_marker))
            return real_rmdir(path, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(gate_ledger_io.os, "rmdir", replace_before_rmdir)
            assert GateLedger(str(rp_child)).record("combo", "sig", "commit", "PASS") is False
        assert replaced[0]
        if kind == "file":
            assert rp_marker.read_bytes() == b"unrelated-nonempty-file"
        elif kind == "symlink":
            assert os.path.islink(rp_marker) and rp_decoy.read_text(encoding="utf-8") == "decoy-safe"
        elif kind == "fifo":
            assert stat.S_ISFIFO(os.lstat(rp_marker).st_mode)
        else:
            assert (rp_marker / "victim.txt").read_bytes() == b"important-data"
        assert GateLedger(str(rp_child)).lookup("combo", "sig", "commit") == "unknown"


def test_a_reader_waits_for_a_live_writer_and_never_reads_its_half_row(tmp_path):
    """A writer holds the exclusive lock through its whole row; a reader takes the
    shared one, so it reads the row whole or not at all, never as damage."""
    import fcntl
    import threading
    import time as time_mod

    gate = GateLedger(str(tmp_path))
    assert gate.record("combo", "sig", "commit", "PASS")
    row = (json.dumps({"key": "combo", "artifacts": "sig", "comfy": "commit",
                       "verdict": "FAIL"}) + "\n").encode()
    seen: list = []
    with open(gate.path, "a+b") as writer:
        fcntl.flock(writer.fileno(), fcntl.LOCK_EX)
        writer.write(row[:20])
        writer.flush()
        reader = threading.Thread(target=lambda: seen.append(gate.entries_with_integrity()))
        reader.start()
        time_mod.sleep(0.2)
        assert reader.is_alive(), "the reader did not wait for the writer's lock"
        writer.write(row[20:])
        writer.flush()
        fcntl.flock(writer.fileno(), fcntl.LOCK_UN)
    reader.join(timeout=10)
    ((entries, damage),) = seen
    assert damage == 0
    assert [entry["verdict"] for _line, entry in entries] == ["PASS", "FAIL"]


def test_a_non_finite_detail_is_written_as_null_in_strict_json(tmp_path):
    """No writer sends one today; a FAIL row that did must still be written."""
    gate = GateLedger(str(tmp_path))
    assert gate.record("combo", "sig", "commit", "FAIL", {"max_abs_latent_diff": float("nan")})
    with open(gate.path, encoding="utf-8") as handle:
        text = handle.read()
    assert "NaN" not in text
    assert json.loads(text)["max_abs_latent_diff"] is None
    assert gate.lookup("combo", "sig", "commit") == "fail"


def _git_branch_head(root, commit):
    """A minimal checkout ``.git``: HEAD on a branch whose loose ref holds ``commit``."""
    refs = root / ".git" / "refs" / "heads"
    refs.mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/master\n")
    (refs / "master").write_text(commit + "\n")


def _folder_paths_stub(monkeypatch, *, base_path, module_file):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.base_path = str(base_path)
    folder_paths.__file__ = str(module_file)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    return folder_paths


def test_comfy_commit_reads_the_code_checkout_under_base_directory(tmp_path, monkeypatch):
    """--base-directory moves folder_paths.base_path to the user-data root, so a
    driver started with it must still stamp the commit of the checkout it imported,
    which is the commit every Worker stamps."""
    checkout = tmp_path / "ComfyUI"
    _git_branch_head(checkout, "a" * 40)
    data = tmp_path / "comfy-data"
    data.mkdir()
    folder_paths = _folder_paths_stub(
        monkeypatch, base_path=data, module_file=checkout / "folder_paths.py")
    assert ledger_mod.comfy_commit() == "a" * 12

    # A data root that is itself a Git repository never lends its commit.
    _git_branch_head(data, "b" * 40)
    assert ledger_mod.comfy_commit() == "a" * 12

    # A driver that imports the checkout through a symlink stamps the same commit.
    link = tmp_path / "comfy-link"
    link.symlink_to(checkout, target_is_directory=True)
    folder_paths.__file__ = str(link / "folder_paths.py")
    assert ledger_mod.comfy_commit() == "a" * 12


def test_comfy_commit_reads_a_linked_worktree_and_a_submodule(tmp_path, monkeypatch):
    """A worktree's or submodule's ``.git`` is a file naming the git dir; a worktree's
    git dir names the shared one, where its branch lives, in ``commondir``."""
    repo = tmp_path / "repo"
    _git_branch_head(repo, "c" * 40)
    worktree_git = repo / ".git" / "worktrees" / "ComfyUI"
    worktree_git.mkdir(parents=True)
    (worktree_git / "HEAD").write_text("ref: refs/heads/master\n")
    (worktree_git / "commondir").write_text("../..\n")
    checkout = tmp_path / "ComfyUI"
    checkout.mkdir()
    (checkout / ".git").write_text(f"gitdir: {worktree_git}\n")
    _folder_paths_stub(monkeypatch, base_path=checkout, module_file=checkout / "folder_paths.py")
    assert ledger_mod.comfy_commit() == "c" * 12

    module_git = tmp_path / "parent" / ".git" / "modules" / "ComfyUI"
    _git_branch_head(module_git.parent, "d" * 40)  # a decoy one level up
    (module_git / "refs" / "heads").mkdir(parents=True)
    (module_git / "HEAD").write_text("ref: refs/heads/master\n")
    (module_git / "refs" / "heads" / "master").write_text("e" * 40 + "\n")
    submodule = tmp_path / "parent" / "ComfyUI"
    submodule.mkdir(parents=True)
    (submodule / ".git").write_text("gitdir: ../.git/modules/ComfyUI\n")
    _folder_paths_stub(monkeypatch, base_path=submodule, module_file=submodule / "folder_paths.py")
    assert ledger_mod.comfy_commit() == "e" * 12


@pytest.mark.parametrize("packed", [False, True], ids=["loose refs", "packed refs"])
def test_comfy_commit_reads_linked_worktrees_that_git_itself_made(tmp_path, monkeypatch, packed):
    """Worktrees made by ``git worktree add``, one on a branch of its own and one
    detached, read the commit ``git rev-parse HEAD`` names there, with the
    branch loose and after ``git pack-refs``. Each reads "unknown" where the
    ledger opened ``.git/HEAD`` as a path under the checkout, and a PASS stamped
    "unknown" never matches again."""
    import subprocess

    def git(where, *args):
        return subprocess.check_output(
            ["git", "-C", str(where), "-c", "user.name=Test", "-c", "user.email=test@example.test",
             "-c", "commit.gpgsign=false", *args], text=True).strip()

    main = tmp_path / "main"
    main.mkdir()
    # Loose and packed ref files are what the ledger reads; a git that would
    # default to another ref store is told to use them (an older one ignores it).
    git(main, "-c", "init.defaultRefFormat=files", "init", "-q", "-b", "trunk")
    git(main, "commit", "-q", "--allow-empty", "-m", "first")
    first = git(main, "rev-parse", "HEAD")
    on_branch, detached = tmp_path / "on-branch" / "ComfyUI", tmp_path / "detached" / "ComfyUI"
    git(main, "worktree", "add", "-q", "-b", "feature/heads/trunk", str(on_branch), "HEAD")
    git(on_branch, "commit", "-q", "--allow-empty", "-m", "second")
    git(main, "worktree", "add", "-q", "--detach", str(detached), first)
    if packed:
        git(main, "pack-refs", "--all")
    assert (on_branch / ".git").is_file() and (detached / ".git").is_file()
    second = git(on_branch, "rev-parse", "HEAD")
    assert second != first
    for checkout, commit in ((on_branch, second), (detached, first), (main, first)):
        _folder_paths_stub(monkeypatch, base_path=checkout,
                           module_file=checkout / "folder_paths.py")
        assert ledger_mod.comfy_commit() == commit[:12], checkout


def test_comfy_commit_matches_a_packed_ref_by_its_whole_name(tmp_path, monkeypatch):
    checkout = tmp_path / "ComfyUI"
    git = checkout / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/master\n")
    (git / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted\n"
        + "f" * 40 + " refs/remotes/mirror/refs/heads/master\n"
        + "^" + "9" * 40 + "\n"
        + "1" * 40 + " refs/heads/master\n")
    _folder_paths_stub(monkeypatch, base_path=checkout, module_file=checkout / "folder_paths.py")
    assert ledger_mod.comfy_commit() == "1" * 12


def test_comfy_commit_is_unknown_only_when_the_checkout_has_no_git(tmp_path, monkeypatch):
    checkout = tmp_path / "ComfyUI"
    checkout.mkdir()
    data = tmp_path / "comfy-data"
    data.mkdir()
    _folder_paths_stub(monkeypatch, base_path=data, module_file=checkout / "folder_paths.py")
    assert ledger_mod.comfy_commit() == "unknown"

    # Git state under the data root is not the ComfyUI commit either.
    _git_branch_head(data, "b" * 40)
    assert ledger_mod.comfy_commit() == "unknown"


def test_ledger_reads_refuse_symlinks_traversal_and_non_regular_files(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_sub = outside / "sub"
    outside_sub.mkdir()
    forged_dir = outside / "forged"
    forged_dir.mkdir()
    forged_gate = GateLedger(str(forged_dir))
    assert forged_gate.record("combo", "sig", "commit", "PASS") is True
    forged_sub = GateLedger(str(outside_sub))
    assert forged_sub.record("combo", "sig", "commit", "PASS") is True

    # Missing directory and missing file still read as absent ("unknown").
    assert GateLedger(str(tmp_path / "missing_dir")).lookup("combo", "sig", "commit") == "unknown"
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert GateLedger(str(empty_dir)).lookup("combo", "sig", "commit") == "unknown"

    # Symlinked final ledger file pointing to forged ledger refuses fail-closed.
    sym_file_dir = tmp_path / "sym_file_dir"
    sym_file_dir.mkdir()
    sym_file_gate = GateLedger(str(sym_file_dir))
    os.symlink(forged_gate.path, sym_file_gate.path)
    with pytest.raises(ledger_mod.GateLedgerReadError, match="could not read"):
        sym_file_gate.lookup("combo", "sig", "commit")

    # Dangling symlink at final ledger name also refuses fail-closed instead of reading unknown.
    dangling_dir = tmp_path / "dangling_dir"
    dangling_dir.mkdir()
    dangling_gate = GateLedger(str(dangling_dir))
    os.symlink(str(outside / "does_not_exist.jsonl"), dangling_gate.path)
    with pytest.raises(ledger_mod.GateLedgerReadError, match="could not read"):
        dangling_gate.lookup("combo", "sig", "commit")

    # The read itself follows no symlinked parent or ancestor and no '..': ``GateLedger`` hands it a
    # path whose links are already followed, so one met here was put there since.
    def read(directory):
        return ledger_mod.gate_ledger_io.read_lines(os.path.join(directory, ledger_mod.LEDGER_NAME))

    sym_parent = tmp_path / "sym_parent"
    os.symlink(str(forged_dir), str(sym_parent), target_is_directory=True)
    with pytest.raises(NotADirectoryError, match="'sym_parent' is a link"):
        read(str(sym_parent))

    sym_ancestor = tmp_path / "sym_ancestor"
    os.symlink(str(outside), str(sym_ancestor), target_is_directory=True)
    with pytest.raises(NotADirectoryError, match="'sym_ancestor' is a link"):
        read(str(sym_ancestor / "sub"))

    # '..' traversal past a symlink refuses fail-closed.
    parent_a = tmp_path / "parent_a"
    parent_a.mkdir()
    os.symlink(str(outside_sub), str(parent_a / "link"), target_is_directory=True)
    traversal_dir = os.path.join(str(parent_a), "link", "..", "forged")
    with pytest.raises(OSError, match="disallowed component"):
        read(traversal_dir)

    # Non-regular files (FIFO and directory) at the ledger name refuse immediately without blocking.
    fifo_dir = tmp_path / "fifo_dir"
    fifo_dir.mkdir()
    fifo_gate = GateLedger(str(fifo_dir))
    os.mkfifo(fifo_gate.path)
    with pytest.raises(ledger_mod.GateLedgerReadError, match="could not read"):
        fifo_gate.lookup("combo", "sig", "commit")

    dir_at_file = tmp_path / "dir_at_file"
    dir_at_file.mkdir()
    dir_at_file_gate = GateLedger(str(dir_at_file))
    os.mkdir(dir_at_file_gate.path)
    with pytest.raises(ledger_mod.GateLedgerReadError, match="could not read"):
        dir_at_file_gate.lookup("combo", "sig", "commit")


def test_stalled_parent_dir_lock_is_bounded_and_never_blocks_sibling_reads(
    tmp_path, monkeypatch,
):
    import fcntl
    import time as time_mod

    from dgx_monarch import gate_ledger_io

    shared = tmp_path / "shared"
    sibling = shared / "existing"
    sibling.mkdir(parents=True)
    sibling_gate = GateLedger(str(sibling))
    assert sibling_gate.record("combo", "sig", "commit", "PASS") is True

    monkeypatch.setattr(gate_ledger_io, "DIR_LOCK_DEADLINE_S", 0.15)
    parent_fd = os.open(str(shared), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        # Sibling reads (existing and missing) take no parent lock and return immediately.
        read_start = time_mod.monotonic()
        assert sibling_gate.lookup("combo", "sig", "commit") == "pass"
        assert GateLedger(str(shared / "missing")).lookup("combo", "sig", "commit") == "unknown"
        assert time_mod.monotonic() - read_start < 0.5

        # Best-effort record on an existing or new sibling directory fails at the bounded deadline.
        rec_start = time_mod.monotonic()
        assert sibling_gate.record("combo", "sig", "commit", "FAIL") is False
        rec_elapsed = time_mod.monotonic() - rec_start
        assert 0.10 <= rec_elapsed < 5.0
        new_start = time_mod.monotonic()
        assert GateLedger(str(shared / "new_sibling")).record("combo", "sig", "commit", "PASS") is False
        assert 0.10 <= time_mod.monotonic() - new_start < 5.0

        # Strict retest guard fails closed with GateLedgerWriteError at the bounded deadline.
        strict_start = time_mod.monotonic()
        with pytest.raises(ledger_mod.GateLedgerWriteError, match="could not durably begin"):
            sibling_gate.begin_retest_required("combo", "sig", "commit", [{"kind": "normal"}])
        strict_elapsed = time_mod.monotonic() - strict_start
        assert 0.10 <= strict_elapsed < 5.0
    finally:
        fcntl.flock(parent_fd, fcntl.LOCK_UN)
        os.close(parent_fd)

    # Once the stalled writer releases the parent lock, sibling writes succeed again.
    assert sibling_gate.record("combo", "sig", "commit", "FAIL") is True
    assert sibling_gate.lookup("combo", "sig", "commit") == "fail"


def test_a_damaged_line_is_logged_once_a_process_and_still_counts_at_every_read(tmp_path, caplog):
    """A damaged line stays in the file and telemetry reads the ledger every poll, so
    a warning at each read would fill the log for as long as the service runs."""
    ledger = GateLedger(str(tmp_path))
    ledger.record("combo", "files", "commit", "PASS")
    with open(ledger.path, "ab") as handle:
        handle.write(b'{"key": "combo", "artif')  # the disk filled up here

    def warnings():
        return [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]

    for _poll in range(3):
        assert GateLedger(str(tmp_path)).entries_with_integrity()[1] == 2
    # The next row ends the torn line with a newline; that is the same damage.
    ledger.record("other", "files", "commit", "PASS")
    for _poll in range(3):
        rows, damage = GateLedger(str(tmp_path)).entries_with_integrity()
        assert ([row["key"] for _line, row in rows], damage) == (["combo", "other"], 2)
    assert len(warnings()) == 1, warnings()
    assert "damaged record on line 2" in warnings()[0]

    with open(ledger.path, "ab") as handle:
        handle.write(b'{"key": "combo", "artif\n{"verdict": "PASS"}\n')
    for _poll in range(3):
        assert GateLedger(str(tmp_path)).entries_with_integrity()[1] == 5
    assert len(warnings()) == 3, "each further damaged line is logged once too"
    assert "damaged record on line 4" in warnings()[1] and "invalid record schema on line 5" in warnings()[2]
