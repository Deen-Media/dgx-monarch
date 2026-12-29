"""The persisted consent memo: keying, self-invalidation, atomic writes, modes."""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from dgx_monarch import consent_pending, consent_store

CONTEXT = {"combo_key": "9a3f2c81d4e6f0a1b2c3d4e5", "weight_dtype": "default"}


@pytest.fixture(autouse=True)
def _memo(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_store, "MEMO_PATH",
                        str(tmp_path / "cache" / "dgx-monarch" / "consent_memo.json"))
    return consent_store.MEMO_PATH


def _checkpoint(tmp_path, name="minimax_h3_fl2va_bf16.safetensors", body=b"weights"):
    path = tmp_path / name
    path.write_bytes(body)
    return str(path)


def _record(path, key_kind="rescue-slab", **overrides):
    fields = {
        "id": "9f2c4ab17d0e4c1fa3b58e6d21c7f480",
        "kind": key_kind,
        "target_guard": "stock_load_preflight",
        "waiver_class": "C",
        "artifact": os.path.basename(path),
        "path": path,
        "file_identity": consent_store.file_identity(path),
        "memo_context": dict(CONTEXT),
        "granted_at": "2026-08-04 13:22:07",
        "granted_epoch": time.time(),
        "consent_source": "panel",
        "reason": "Stock residency cannot fit this checkpoint on this box.",
        "ledger_key": "waiver:rescue-slab:9a3f2c81d4e6f0a1b2c3d4e5",
        "combo_key": "9a3f2c81d4e6f0a1b2c3d4e5",
        "artifacts": "b" * 64,
        "artifacts_legacy": "legacy-checkpoint-digest",
        "artifacts_legacy_complete": True,
    }
    fields.update(overrides)
    return consent_store.ConsentRecord(**fields)


def test_grant_lookup_and_revoke_round_trip(tmp_path):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None

    consent_store.grant(_record(path), key)
    found = consent_store.lookup("rescue-slab", path, CONTEXT)
    assert found is not None
    assert found.kind == "rescue-slab"
    assert found.consent_source == "panel"

    assert consent_store.revoke(key) is True
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    assert consent_store.revoke(key) is False


def test_a_different_kind_or_context_is_a_different_authorization(tmp_path):
    path = _checkpoint(tmp_path)
    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))

    other_context = {**CONTEXT, "weight_dtype": "fp8_e4m3fn"}
    assert consent_store.lookup("rescue-slab", path, other_context) is None
    assert consent_store.lookup("waive-first-load-stock", path, CONTEXT) is None


def test_an_in_place_rewrite_invalidates_the_memo_and_marks_it_stale(tmp_path):
    """A new file is a new authorization, including a same-size rewrite."""
    path = _checkpoint(tmp_path, body=b"weights")
    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is not None

    with open(path, "r+b") as handle:  # same size, different bytes
        handle.write(b"WEIGHTS")
    os.utime(path, (time.time() + 5, time.time() + 5))

    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    rows = consent_store.list_active()
    assert len(rows) == 1
    assert rows[0]["stale"] is True
    assert "path" not in rows[0] and "file_identity" not in rows[0]


def test_a_missing_checkpoint_never_grants(tmp_path):
    path = _checkpoint(tmp_path)
    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    os.unlink(path)
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    assert consent_store.list_active()[0]["stale"] is True


def test_a_failed_write_leaves_the_previous_memo_intact_and_no_temp_file(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    consent_store.grant(_record(path), key)
    before = open(consent_store.MEMO_PATH).read()

    def boom(*_args, **_kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(json, "dump", boom)
    with pytest.raises(consent_store.ConsentStoreError):
        consent_store.grant(_record(path, id="0" * 32), key)

    assert open(consent_store.MEMO_PATH).read() == before
    directory = os.path.dirname(consent_store.MEMO_PATH)
    assert [name for name in os.listdir(directory) if name.endswith(".tmp")] == []


def test_directory_fsync_failure_after_replace_is_loud(tmp_path, monkeypatch):
    """A rename that was not made durable is not reported as a durable one."""
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    consent_store.grant(_record(path), key)
    real_fsync = consent_store.os.fsync
    calls = 0

    def fail_directory_sync(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory sync failed")
        return real_fsync(fd)

    monkeypatch.setattr(consent_store.os, "fsync", fail_directory_sync)
    with pytest.raises(consent_store.ConsentStoreError, match="directory sync failed"):
        consent_store.revoke(key)
    assert calls == 2


def test_directory_fsync_cancellation_is_not_recast_as_success(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    consent_store.grant(_record(path), key)
    real_fsync = consent_store.os.fsync
    calls = 0

    class Cancelled(KeyboardInterrupt):
        pass

    cancelled = Cancelled("sync interrupted")

    def cancel_directory_sync(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise cancelled
        return real_fsync(fd)

    monkeypatch.setattr(consent_store.os, "fsync", cancel_directory_sync)
    with pytest.raises(Cancelled) as raised:
        consent_store.revoke(key)
    assert raised.value is cancelled


def test_a_failed_directory_sync_leaves_the_revoke_already_applied(
    tmp_path, monkeypatch,
):
    """The raise means not durable, not that the change never happened.

    ``os.replace`` has already run when the directory sync fails, so the memo
    on disk is the new one and every reader sees it. Do not report this failure
    as an unknown mutation: that points the caller at the wrong recovery. The
    consent is gone, and a retry that expects to find it writes nothing at all.
    """
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    consent_store.grant(_record(path), key)
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is not None
    real_fsync = consent_store.os.fsync
    calls = 0

    def fail_directory_sync(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory sync failed")
        return real_fsync(fd)

    monkeypatch.setattr(consent_store.os, "fsync", fail_directory_sync)
    with pytest.raises(consent_store.ConsentStoreError):
        consent_store.revoke(key)

    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None


def test_a_lost_consent_is_loud_not_best_effort(tmp_path, monkeypatch):
    """The family memo swallows OSError; a consent must not. A user who clicked
    and got nothing has to be told."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    unwritable = tmp_path / "locked"
    unwritable.mkdir(mode=0o500)
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(unwritable / "sub" / "consent_memo.json"))
    with pytest.raises(consent_store.ConsentStoreError):
        consent_store.grant(_record(_checkpoint(tmp_path)), "k" * 32)


def test_the_memo_file_is_private(tmp_path):
    path = _checkpoint(tmp_path)
    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    assert os.stat(consent_store.MEMO_PATH).st_mode & 0o777 == 0o600
    assert os.stat(os.path.dirname(consent_store.MEMO_PATH)).st_mode & 0o077 == 0


def test_eviction_drops_the_oldest_grant(tmp_path, monkeypatch):
    monkeypatch.setattr(consent_store, "CONSENT_LIMIT", 4)
    path = _checkpoint(tmp_path)
    for index in range(6):
        consent_store.grant(_record(path, id=f"{index:032d}"), f"key-{index}")
    memo = consent_store.read()["consents"]
    assert list(memo) == ["key-2", "key-3", "key-4", "key-5"]


def test_a_foreign_schema_reads_as_empty_and_is_replaced(tmp_path):
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    with open(consent_store.MEMO_PATH, "w") as handle:
        json.dump({"schema": consent_store.SCHEMA + 1,
                   "consents": {"k": {"id": "x"}}, "auto_rescue": True}, handle)

    assert consent_store.read()["consents"] == {}
    assert consent_store.auto_rescue() is False

    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    consent_store.grant(_record(path), key)
    written = json.load(open(consent_store.MEMO_PATH))
    assert written["schema"] == consent_store.SCHEMA
    assert list(written["consents"]) == [key]


def test_a_foreign_schema_is_reported_once_per_file_state(monkeypatch):
    """An open page reads the memo every few seconds; the same file is worth one line, a changed one another."""
    warned = []
    monkeypatch.setattr(consent_store, "log", SimpleNamespace(warning=lambda *args: warned.append(args)))
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    for count, rows in enumerate(({}, {"k": {"id": "x"}}), start=1):
        with open(consent_store.MEMO_PATH, "w") as handle:
            json.dump({"schema": consent_store.SCHEMA + 1, "consents": rows}, handle)
        for _poll in range(3):
            assert consent_store.read()["consents"] == {}
        assert len(warned) == count


def test_a_memo_set_aside_is_named_even_where_its_directory_does_not_sync(tmp_path, monkeypatch):
    _write_memo_bytes(b"{torn")
    said = []
    monkeypatch.setattr(consent_store, "log", SimpleNamespace(
        error=lambda text, *args: said.append(text % args), warning=lambda *args: None))

    def failing(_path):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(consent_store.memo_file, "fsync_parent", failing)
    path = _checkpoint(tmp_path)
    with pytest.raises(consent_store.ConsentStoreError):
        consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    aside = consent_store.MEMO_PATH + ".corrupt-1"
    assert os.path.exists(aside) and not os.path.exists(consent_store.MEMO_PATH)
    assert any(aside in line and "grant each consent again" in line for line in said), said


def test_a_malformed_row_is_treated_as_absent(tmp_path):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    with open(consent_store.MEMO_PATH, "w") as handle:
        json.dump({"schema": consent_store.SCHEMA, "auto_rescue": False,
                   "consents": {key: {"id": "x"}}}, handle)
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    assert consent_store.list_active() == []


def test_a_1_4_0_consent_for_a_lora_render_stays_listed_and_covers_nothing(tmp_path):
    """1.4.0 keyed a consent by the checkpoint alone and stored ``loras`` 0 for a LoRA render.
    A capacity consent it stored for a render without a LoRA still covers that render."""
    from dgx_monarch.gate_ledger import combo_key

    path, lora = _checkpoint(tmp_path), _checkpoint(tmp_path, "style.safetensors", b"lora")
    kind, rows = "rescue-slab", {}
    plain, with_lora = ({"combo_key": combo_key(os.path.basename(path), {"weight_dtype": "default"}, names),
                         "weight_dtype": "default"} for names in ((), ("style.safetensors",)))
    for context in (plain, with_lora):
        row = _record(path, kind, memo_context=context, combo_key=context["combo_key"]).as_json()
        for newer in ("grant_revision", "lora_paths", "lora_identities"):
            row.pop(newer, None)
        rows[consent_store.memo_key(kind, path, context)] = row
    _write_memo_bytes(json.dumps({"schema": 2, "consents": rows}).encode())

    assert [(row["kind"], row["stale"]) for row in consent_store.list_active()] == [(kind, False)] * 2
    assert consent_store.lookup(kind, path, with_lora, lora_paths=(lora,)) is None
    assert consent_store.lookup(kind, path, plain) is not None


def test_schema_one_memos_are_invalidated_before_projection_or_regrant(tmp_path):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    old = _record(path).as_json()
    old.pop("artifacts_legacy")
    old.pop("artifacts_legacy_complete")
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    with open(consent_store.MEMO_PATH, "w") as handle:
        json.dump({"schema": 1, "auto_rescue": True, "consents": {key: old}}, handle)

    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    assert consent_store.list_active() == []
    assert consent_store.auto_rescue() is False
    consent_store.grant(_record(path), key)
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is not None
    assert json.load(open(consent_store.MEMO_PATH))["schema"] == consent_store.SCHEMA
    assert [row["key"] for row in consent_store.list_active()] == [key]


def test_current_schema_capacity_memo_without_legacy_identity_is_absent(tmp_path):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    incomplete = _record(path).as_json()
    incomplete.pop("artifacts_legacy")
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    with open(consent_store.MEMO_PATH, "w") as handle:
        json.dump({"schema": consent_store.SCHEMA, "auto_rescue": False,
                   "consents": {key: incomplete}}, handle)

    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    assert consent_store.list_active() == []


@pytest.mark.parametrize(
    "epoch", [10 ** 1000, float("inf"), float("-inf"), float("nan"), "yesterday", None],
    ids=["overflow", "positive-inf", "negative-inf", "nan", "string", "missing"],
)
def test_malformed_or_nonfinite_grant_epoch_is_absent(tmp_path, epoch):
    raw = _record(_checkpoint(tmp_path)).as_json()
    raw["granted_epoch"] = epoch

    assert consent_store.ConsentRecord.from_json(raw) is None


def test_nonfinite_grant_epoch_is_not_persisted(tmp_path):
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)

    with pytest.raises(consent_store.ConsentStoreError, match="epoch must be finite"):
        consent_store.grant(_record(path, granted_epoch=float("inf")), key)
    assert consent_store.read()["consents"] == {}


def test_auto_rescue_toggle_round_trip(tmp_path):
    assert consent_store.auto_rescue() is False
    consent_store.set_auto_rescue(True)
    assert consent_store.auto_rescue() is True
    consent_store.set_auto_rescue(False)
    assert consent_store.auto_rescue() is False


def test_stale_entries_are_pruned_once_they_have_aged_out(tmp_path):
    path = _checkpoint(tmp_path)
    old = time.time() - consent_store.STALE_PRUNE_S - 1
    consent_store.grant(_record(path, granted_epoch=old, file_identity="gone"), "stale-key")
    fresh = _checkpoint(tmp_path, name="other.safetensors")
    consent_store.grant(_record(fresh), consent_store.memo_key("rescue-slab", fresh, CONTEXT))
    assert "stale-key" not in consent_store.read()["consents"]


def test_context_must_be_json_native_and_exact(tmp_path):
    with pytest.raises(ValueError):
        consent_pending.consent_context("rescue-slab", combo_key="abc")
    with pytest.raises(ValueError):
        consent_pending.consent_context("rescue-slab", combo_key="abc", weight_dtype="d", extra=1)
    with pytest.raises(ValueError):
        consent_pending.consent_context("no-such-kind", combo_key="abc")
    with pytest.raises(ValueError):  # NaN is not JSON compliant, same rule the ledger uses
        consent_pending.consent_context(
            "rescue-slab", combo_key="abc", weight_dtype=float("nan"))
    with pytest.raises(TypeError):
        consent_pending.consent_context("rescue-slab", combo_key="abc", weight_dtype=object())


def _write_memo_bytes(body: bytes) -> None:
    os.makedirs(os.path.dirname(consent_store.MEMO_PATH), exist_ok=True)
    with open(consent_store.MEMO_PATH, "wb") as handle:
        handle.write(body)


def _errors(monkeypatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(consent_store.log, "error", lambda message, *args: seen.append(message % args))
    return seen


_UNDECODABLE = {
    "not json": b"{corrupt json",
    "empty file": b"",
    "not utf-8": b"\xff\xfe{}",
    "a json list": b"[]",
    "consents not an object": b'{"schema": %d, "consents": []}' % consent_store.SCHEMA,
}


@pytest.mark.parametrize("action", ["grant", "revoke", "toggle"])
@pytest.mark.parametrize("body", list(_UNDECODABLE.values()), ids=list(_UNDECODABLE))
def test_an_undecodable_memo_is_moved_aside_by_the_next_write(tmp_path, monkeypatch, body, action):
    """Bytes read whole that do not decode hold no grant anyone can honor: the next
    grant, revoke or toggle keeps them under a numbered name, says so, and goes on."""
    errors = _errors(monkeypatch)
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    _write_memo_bytes(body)

    if action == "grant":
        consent_store.grant(_record(path), key)
        assert list(consent_store.read()["consents"]) == [key]
    elif action == "revoke":
        assert consent_store.revoke(key) is False
        assert consent_store.read()["consents"] == {}
    else:
        consent_store.set_auto_rescue(True)
        assert consent_store.auto_rescue() is True

    aside = consent_store.MEMO_PATH + ".corrupt-1"
    with open(aside, "rb") as handle:
        assert handle.read() == body
    assert len(errors) == 1, errors
    assert consent_store.MEMO_PATH in errors[0] and aside in errors[0]
    assert "every earlier grant is gone" in errors[0]


def test_a_second_undecodable_memo_never_overwrites_the_first(tmp_path):
    path = _checkpoint(tmp_path)
    _write_memo_bytes(b"{first")
    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    _write_memo_bytes(b"{second")
    consent_store.set_auto_rescue(True)

    with open(consent_store.MEMO_PATH + ".corrupt-1", "rb") as handle:
        assert handle.read() == b"{first"
    with open(consent_store.MEMO_PATH + ".corrupt-2", "rb") as handle:
        assert handle.read() == b"{second"
    assert consent_store.read()["consents"] == {} and consent_store.auto_rescue() is True


def test_a_memo_that_cannot_be_read_refuses_every_write_and_names_the_step(tmp_path, monkeypatch):
    """An OS error is not evidence the bytes are bad: nothing moves, nothing is written,
    and the refusal names the file and what to do."""
    path = _checkpoint(tmp_path)
    key = consent_store.memo_key("rescue-slab", path, CONTEXT)
    consent_store.grant(_record(path), key)
    with open(consent_store.MEMO_PATH, "rb") as handle:
        before = handle.read()
    real_open = open

    def unreadable(file, *args, **kwargs):
        if str(file) == consent_store.MEMO_PATH:
            raise PermissionError(13, "Permission denied")
        return real_open(file, *args, **kwargs)

    writes = (lambda: consent_store.grant(_record(path), "k" * 32), lambda: consent_store.revoke(key),
              lambda: consent_store.set_auto_rescue(True),
              lambda: consent_store.revoke_where(lambda _key, _record: True))
    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", unreadable)
        for write in writes:
            with pytest.raises(consent_store.ConsentStoreError) as refused:
                write()
            text = str(refused.value)
            assert consent_store.MEMO_PATH in text and "could not be read" in text
            assert "nothing was changed" in text and "move it aside" in text
        with pytest.raises(consent_store.ConsentStoreError):
            consent_store.read_strict()

    with open(consent_store.MEMO_PATH, "rb") as handle:
        assert handle.read() == before
    assert not os.path.exists(consent_store.MEMO_PATH + ".corrupt-1")
    assert consent_store.lookup("rescue-slab", path, CONTEXT) is not None


def test_a_read_only_caller_reports_an_undecodable_memo_and_sees_no_grant(tmp_path, monkeypatch):
    errors = _errors(monkeypatch)
    path = _checkpoint(tmp_path)
    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    consent_store.set_auto_rescue(True)
    _write_memo_bytes(b"{corrupt json")

    assert consent_store.lookup("rescue-slab", path, CONTEXT) is None
    assert consent_store.read()["consents"] == {} and consent_store.auto_rescue() is False
    assert consent_store.list_active() == []
    assert len(errors) == 1, errors  # once for these bytes, not once per read
    assert consent_store.MEMO_PATH in errors[0] and "holds no grant" in errors[0]
    assert consent_store.MEMO_PATH in (consent_store.memo_problem() or "")
    with pytest.raises(consent_store.MemoUndecodableError):
        consent_store.read_strict()
    assert os.path.exists(consent_store.MEMO_PATH)  # a reader moves nothing

    consent_store.grant(_record(path), consent_store.memo_key("rescue-slab", path, CONTEXT))
    assert consent_store.memo_problem() is None


def test_revoke_where_removes_every_matching_row_in_one_write(tmp_path):
    path = _checkpoint(tmp_path)
    for index in range(3):
        consent_store.grant(_record(path, id=f"{index:032d}", unet_name=f"m{index % 2}"), f"key-{index}")
    removed = consent_store.revoke_where(lambda _key, record: record.unet_name == "m0")
    assert [(key, record.id) for key, record in removed] == [("key-0", "0" * 32), ("key-2", f"{2:032d}")]
    assert list(consent_store.read()["consents"]) == ["key-1"]
    assert consent_store.revoke_where(lambda _key, record: record.unet_name == "m0") == []


def test_file_identity_matches_the_family_memo_definition(tmp_path):
    """The memo self-invalidates on the same rule the family memo uses. The
    function is a copy of actor/store_family.file_identity (the docstring of
    consent_store.file_identity says why), so the two must be pinned equal."""
    path = _checkpoint(tmp_path)
    donor = os.path.join(os.path.dirname(consent_store.__file__), "actor", "store_family.py")
    probe = (
        "import importlib.util, sys\n"
        "donor, checkpoint = sys.argv[1:]\n"
        "assert 'dgx_monarch.actor' not in sys.modules\n"
        "assert 'dgx_monarch.actor.worker' not in sys.modules\n"
        "spec = importlib.util.spec_from_file_location('dgxm_store_family_probe', donor)\n"
        "assert spec is not None and spec.loader is not None\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert 'dgx_monarch.transfer_utils' in sys.modules\n"
        "assert 'dgx_monarch.actor' not in sys.modules\n"
        "assert 'dgx_monarch.actor.worker' not in sys.modules\n"
        "print(module.file_identity(checkpoint))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe, donor, path],
        check=True, capture_output=True, text=True,
    )
    assert result.stdout.strip() == consent_store.file_identity(path)


def test_descriptor_rejects_bool_version_and_deeply_nested_json(monkeypatch):
    from dgx_monarch import consent_descriptor

    valid = consent_descriptor.ConsentDescriptor(
        version=1, kind=consent_descriptor.KIND_RESCUE_SLAB,
        consent_id="a" * 32, unet_name="m.safetensors",
        file_identity="1:2:3:4:5", context_fingerprint="0" * 16,
        family_hint="wan", measured={"need_gib": 1.0},
        human_reason="needs slab", evidence=consent_descriptor.EVIDENCE_BYTE_VERIFIED,
        panel_action="Allow", env_fallback=consent_descriptor.ENV_SLAB_RESCUE,
        memo_context={"combo_key": "k"},
    )
    encoded = consent_descriptor.encode(valid)
    assert consent_descriptor.parse(encoded) == valid
    # Boolean True equals 1 in Python, but version must be an exact int.
    bool_ver = encoded.replace('"version":1', '"version":true')
    assert consent_descriptor.parse(bool_ver) is None
    # Nesting too deep for the parser returns None. How deep that is depends on the
    # Python version, so the parser is made to give up.
    def too_deep(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    with monkeypatch.context() as patch:
        patch.setattr(consent_descriptor.json, "loads", too_deep)
        assert consent_descriptor.parse(encoded) is None


def test_memo_sync_error_distinguishes_post_replace_failure_from_pre_replace_failure(
    tmp_path, monkeypatch,
):
    from dgx_monarch import consent_memo_file

    path = _checkpoint(tmp_path)
    rec = _record(path)
    key = consent_store.record_key(rec)

    def fail_sync(_path):
        raise OSError(5, "parent sync failed")

    monkeypatch.setattr(consent_memo_file, "fsync_parent", fail_sync)
    with pytest.raises(consent_store.MemoSyncError):
        consent_store.grant(rec, key)
    # The replacement landed on disk even though parent directory sync failed.
    assert consent_store.lookup(rec.kind, path, rec.memo_context) is not None

    with pytest.raises(consent_store.MemoSyncError) as exc_info:
        consent_store.remove_grant(key)
    removed, stored = exc_info.value.outcome
    assert removed is True and stored is not None and stored.id == rec.id and stored.grant_revision
    assert consent_store.lookup(rec.kind, path, rec.memo_context) is None
