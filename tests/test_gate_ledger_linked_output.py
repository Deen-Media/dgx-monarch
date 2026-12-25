"""The gate ledger where ComfyUI's output folder is not a plain path from the root.

ComfyUI takes its output folder as configured and saves through any link in it, so the
ledger beside those files has to be read and written through the same link. A link that
leads nowhere, a folder swapped for a link later and a link at the ledger's own name are
still refused, and a parent folder that may be entered but not listed is no obstacle.
"""
import errno
import json
import os
import shutil
import sys
import types

import pytest

from dgx_monarch import consent_pending, consent_store, gate_ledger_io
from dgx_monarch.gate_ledger import LEDGER_NAME, GateLedger, GateLedgerReadError, GateLedgerWriteError
from test_auto_gate_fsdp_refusal import _real_ledger_fsdp_rig
from test_consent_endpoints import _checkpoint, _descriptor, _seam_fields
from test_quarantine_scope import _ASKED, _OFF, _enforce, _persist_fail, _two_checkpoints

CONTEXTS = [{"kind": "normal"}]
needs_modes = pytest.mark.skipif(os.geteuid() == 0, reason="root lists a folder whatever its mode")


def _verdicts(folder):
    with open(os.path.join(folder, LEDGER_NAME), "rb") as handle:
        return [json.loads(line)["verdict"] for line in handle]


def _linked(tmp_path, how):
    """The folder as ComfyUI names it, and the real folder the files land in."""
    real = tmp_path / "disk" / "share" / "output"
    real.mkdir(parents=True)
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    if how == "output is a link":
        (comfy / "output").symlink_to(real, target_is_directory=True)
        named = str(comfy / "output")
    elif how == "a parent is a link":
        (comfy / "data").symlink_to(tmp_path / "disk", target_is_directory=True)
        named = str(comfy / "data" / "share" / "output")
    elif how == "a link to a link":
        (tmp_path / "second").symlink_to(real, target_is_directory=True)
        (comfy / "output").symlink_to(os.path.join("..", "second"), target_is_directory=True)
        named = str(comfy / "output")
    else:  # the kernel steps up from where the link leads, never from where it stands
        (comfy / "data").symlink_to(real, target_is_directory=True)
        named = os.path.join(str(comfy), "data", "..", "output")
    return named, str(real)


@pytest.mark.parametrize("how", ["output is a link", "a parent is a link", "a link to a link", "up from a link"])
def test_a_linked_output_folder_holds_a_working_ledger(tmp_path, how):
    named, real = _linked(tmp_path, how)
    gate = GateLedger(named)
    assert gate.lookup("k", "sig", "commit") == "unknown"
    assert gate.record("k", "sig", "commit", "PASS") is True
    assert gate.lookup("k", "sig", "commit") == "pass"
    gate.begin_retest_required("k", "sig", "commit", CONTEXTS)
    assert GateLedger(named).record("k", "sig", "commit", "FAIL") is True
    assert _verdicts(real) == ["PASS", "RETESTING", "FAIL"]
    # One ledger, by whichever name it is reached.
    assert GateLedger(real).lookup("k", "sig", "commit") == GateLedger(named).lookup("k", "sig", "commit") == "fail"


def test_a_relative_report_folder_with_a_step_up_is_followed(tmp_path, monkeypatch):
    (tmp_path / "output").mkdir()
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    assert GateLedger(os.path.join("..", "output")).record("k", "sig", "commit", "PASS") is True
    assert _verdicts(tmp_path / "output") == ["PASS"]


def test_an_output_folder_not_made_yet_is_made_behind_the_link(tmp_path):
    named, real = _linked(tmp_path, "output is a link")
    gate = GateLedger(os.path.join(named, "run", "one"))
    assert gate.lookup("k", "sig", "commit") == "unknown"
    assert gate.record("k", "sig", "commit", "PASS") is True
    assert _verdicts(os.path.join(real, "run", "one")) == ["PASS"]


@pytest.mark.parametrize("relative", [False, True], ids=["from the root", "relative"])
@pytest.mark.parametrize("path", ["data", "data/output", "data/../output", "nope/../data/output"])
def test_a_link_that_leads_nowhere_is_refused_and_nothing_is_made_behind_it(
        tmp_path, monkeypatch, caplog, path, relative):
    """The disk is not mounted: folders made at its mount point would hide below it later."""
    disk = tmp_path / "mnt" / "disk"
    disk.mkdir(parents=True)
    (tmp_path / "data").symlink_to(disk / "share", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    named = path if relative else os.path.join(str(tmp_path), path)
    gate = GateLedger(named)
    assert gate.record("k", "sig", "commit", "PASS") is False
    with pytest.raises(GateLedgerWriteError) as unwritten:
        gate.begin_retest_required("k", "sig", "commit", CONTEXTS)
    with pytest.raises(GateLedgerReadError) as unread:
        gate.lookup("k", "sig", "commit")
    assert os.listdir(disk) == [] and sorted(os.listdir(tmp_path)) == ["data", "mnt"]
    if ".." not in path:  # with one, the path is refused before the link is met
        said = "'data' is a link whose target is missing"
        assert said in caplog.text and said in str(unwritten.value) and said in str(unread.value)

    (tmp_path / "nope").mkdir()
    (disk / "share").mkdir()  # the disk is back: the next ledger object follows the link
    assert GateLedger(named).record("k", "sig", "commit", "PASS") is True
    assert GateLedger(named).lookup("k", "sig", "commit") == "pass"


def test_a_folder_swapped_for_a_link_after_the_ledger_was_made_is_not_followed(tmp_path):
    named, real = _linked(tmp_path, "output is a link")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    gate = GateLedger(named)
    assert gate.record("k", "sig", "commit", "FAIL") is True
    os.rename(real, real + ".aside")
    os.symlink(elsewhere, real, target_is_directory=True)
    assert gate.record("k", "sig", "commit", "PASS") is False
    with pytest.raises(GateLedgerReadError, match="'output' is a link that appeared or changed after"):
        gate.lookup("k", "sig", "commit")
    assert os.listdir(elsewhere) == []


def test_a_linked_ledger_file_is_refused_in_words_that_name_it(tmp_path, caplog):
    named, real = _linked(tmp_path, "output is a link")
    other = tmp_path / "other.jsonl"
    other.write_bytes(b"")
    os.symlink(other, os.path.join(real, LEDGER_NAME))
    gate = GateLedger(named)
    assert gate.record("k", "sig", "commit", "PASS") is False
    said = f"the gate ledger '{LEDGER_NAME}' is a link, not a file"
    assert said in caplog.text and os.path.join(real, LEDGER_NAME) in caplog.text
    with pytest.raises(GateLedgerReadError, match=said):
        gate.lookup("k", "sig", "commit")
    assert other.read_bytes() == b""


@pytest.fixture
def closed(tmp_path):
    """Take rights to a folder, by default to list it, as another owner's mode 0711 does, and give them back."""
    folders = []

    def close(folder, mode=0o300):
        folders.append(folder)
        os.chmod(folder, mode)
        assert not os.access(folder, os.R_OK | os.W_OK)

    yield close
    for folder in folders:
        os.chmod(folder, 0o700)


@pytest.mark.parametrize(("why", "said"), [
    ("missing", "whose target is missing"),
    ("a loop", f"that cannot be followed: {os.strerror(errno.ELOOP)}"),
    pytest.param("no entry", f"that cannot be followed: {os.strerror(errno.EACCES)}", marks=needs_modes),
])
def test_a_refusal_names_the_link_that_fails_and_why_not_a_good_link_above_it(tmp_path, closed, caplog, why, said):
    """The log sends the user to the link at fault, so it must not name one that leads where it should."""
    comfy = tmp_path / "disk" / "comfy"
    target = tmp_path / "far" / "output"
    comfy.mkdir(parents=True)
    target.parent.mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "disk", target_is_directory=True)
    (comfy / "output").symlink_to("output" if why == "a loop" else target, target_is_directory=True)
    if why == "no entry":
        target.mkdir()
        closed(target.parent, 0o000)
    for named in (tmp_path / "data" / "comfy" / "output", tmp_path / "data" / "comfy" / "output" / "run"):
        caplog.clear()
        gate = GateLedger(str(named))
        assert gate.record("k", "sig", "commit", "PASS") is False
        with pytest.raises(GateLedgerReadError) as unread:
            gate.lookup("k", "sig", "commit")
        for words in (caplog.text, str(unread.value)):
            assert f"'output' is a link {said}" in words and "'data'" not in words


@needs_modes
@pytest.mark.parametrize("mode", [0o500, 0o300], ids=["read only", "not listable"])
def test_a_refused_write_names_its_cause_and_the_ledger(tmp_path, closed, caplog, mode):
    """The first row of an identity check and a withdrawal say it too, not only a verdict's row."""
    output = tmp_path / "output"
    output.mkdir()
    closed(output, mode)
    gate = GateLedger(str(output))
    with pytest.raises(GateLedgerWriteError) as unwritten:
        gate.begin_retest_required("k", "sig", "commit", CONTEXTS)
    said = [str(unwritten.value)]
    for write in (lambda: gate.record("k", "sig", "commit", "PASS"),
                  lambda: gate.withdraw_retest("k", "sig", "commit", CONTEXTS, "a" * 32, {})):
        caplog.clear()
        assert write() is False
        said.append(caplog.text)
    for words in said:
        assert os.strerror(errno.EACCES) in words and gate.path in words


@needs_modes
def test_a_parent_folder_that_cannot_be_listed_is_passed_through(tmp_path, closed):
    home = tmp_path / "home"
    output = home / "user" / "output"
    output.mkdir(parents=True)
    closed(home / "user")
    closed(home)
    before = sorted(os.listdir("/proc/self/fd"))
    gate = GateLedger(str(output))
    assert gate.lookup("k", "sig", "commit") == "unknown"
    assert gate.record("k", "sig", "commit", "PASS") is True
    gate.begin_retest_required("k", "sig", "commit", CONTEXTS)
    assert gate.record("k", "sig", "commit", "FAIL") is True
    assert gate.lookup("k", "sig", "commit") == "fail"
    assert _verdicts(output) == ["PASS", "RETESTING", "FAIL"]
    assert sorted(os.listdir("/proc/self/fd")) == before


@needs_modes
def test_nothing_is_made_in_a_parent_that_cannot_be_synced(tmp_path, closed):
    """Its new name could not be made durable, so the append fails with nothing made."""
    parent = tmp_path / "parent"
    parent.mkdir()
    closed(parent)
    before = sorted(os.listdir("/proc/self/fd"))
    gate = GateLedger(str(parent / "output"))
    assert gate.record("k", "sig", "commit", "PASS") is False
    assert gate.lookup("k", "sig", "commit") == "unknown"
    os.chmod(parent, 0o700)
    assert os.listdir(parent) == []
    assert sorted(os.listdir("/proc/self/fd")) == before


@needs_modes
def test_a_folder_whose_name_is_still_unsynced_is_refused_below_such_a_parent(tmp_path, closed):
    """Its maker's marker says the name could still be lost, and this account cannot sync it."""
    parent = tmp_path / "parent"
    output = parent / "output"
    output.mkdir(parents=True)
    marker = parent / gate_ledger_io._marker_name("output")
    marker.mkdir(mode=0o700)
    closed(parent)
    before = sorted(os.listdir("/proc/self/fd"))
    gate = GateLedger(str(output))
    assert gate.record("k", "sig", "commit", "PASS") is False
    assert os.listdir(output) == [] and marker.is_dir()
    marker.rmdir()  # what the maker does once it has synced the name
    assert gate.record("k", "sig", "commit", "PASS") is True
    assert sorted(os.listdir("/proc/self/fd")) == before


@needs_modes
def test_an_output_folder_that_cannot_be_listed_is_read_but_never_appended_to(tmp_path, closed):
    """An append syncs the ledger's own folder, so it stops before the row and not after it."""
    output = tmp_path / "output"
    output.mkdir()
    assert GateLedger(str(output)).record("k", "sig", "commit", "FAIL") is True
    closed(output)
    assert GateLedger(str(output)).record("k", "sig", "commit", "PASS") is False
    assert GateLedger(str(output)).lookup("k", "sig", "commit") == "fail"
    assert _verdicts(output) == ["FAIL"]


@pytest.mark.parametrize("how", ["output is a link", "a parent is a link"])
def test_a_render_on_a_linked_output_folder_keeps_its_residency_settings(tmp_path, monkeypatch, caplog, how):
    """Before, no lookup could be read, and every render lost slab and the low-memory LoRA path."""
    from dgx_monarch.topology import Topology

    named, _real = _linked(tmp_path, how)
    handle, first, second, artifacts = _two_checkpoints(monkeypatch, named)
    topology = Topology(world=1)
    assert _enforce(first, handle, topology) is None
    assert first.mesh.worker_args == _ASKED
    assert "could not check persisted identity-gate quarantine" not in caplog.text
    # A recorded FAIL is read through the same link, for its own combination only.
    _persist_fail(named, first, handle, artifacts, topology)
    assert _enforce(first, handle, topology).mesh.worker_args == _OFF
    assert _enforce(second, handle, topology) is None


def test_an_fsdp_render_on_a_linked_output_folder_reads_its_gate_state(tmp_path, monkeypatch):
    """Before, the lookup itself failed and the render was refused with no way to earn a PASS."""
    from dgx_monarch.nodes import auto_gate, common

    named, _real = _linked(tmp_path, "output is a link")
    model, artifacts = _real_ledger_fsdp_rig(monkeypatch, named)
    state, token = common._auto_gate_context(model, "ksampler")
    assert state == "unknown" and auto_gate.token_requires_fsdp_proof(token) is True
    assert GateLedger(named).record("combo", artifacts, "commit", "PASS", None, token[3]) is True
    assert common._auto_gate_context(model, "ksampler")[0] == "pass"


def test_a_consent_on_a_linked_output_folder_is_audited_and_not_held_by_an_unknown_state(tmp_path, monkeypatch):
    from dgx_monarch.nodes import consent_quarantine, consent_routes

    named, real = _linked(tmp_path, "output is a link")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: named
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    fields = _seam_fields()
    query = consent_quarantine.QuarantineQuery(fields["combo_key"], fields["artifacts"], fields["artifacts"], True, None)
    assert consent_quarantine.quarantine_decisions([query])[query].state == "clear"
    assert consent_routes.record_waiver(**fields) == f"audit:waiver:rescue-slab:{fields['combo_key']}"
    assert _verdicts(real) == ["WAIVER"]
    # A disk that went away is still an unknown state, and the grant is refused.
    shutil.rmtree(real)
    assert consent_quarantine.quarantine_decisions([query])[query].state == "unknown"
    assert consent_routes.record_waiver(**fields) is None


@pytest.fixture
def consents(tmp_path, monkeypatch):
    """An empty consent memo and no pending card, with ComfyUI's output folder as the test sets it."""
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(tmp_path / "cache" / "consent_memo.json"))
    folder_paths = types.ModuleType("folder_paths")
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    consent_pending.clear_all()
    yield lambda folder: setattr(folder_paths, "get_output_directory", lambda: str(folder))
    consent_pending.clear_all()


@needs_modes
def test_a_refused_grant_points_to_the_log_and_the_log_names_the_cause(tmp_path, consents, closed, caplog):
    """The folder can be read, so nothing holds the consent back before its row is refused."""
    from dgx_monarch.nodes import consent_routes

    output = tmp_path / "output"
    output.mkdir()
    closed(output, 0o500)
    consents(output)
    card = consent_pending.register_pending(_descriptor(_checkpoint(tmp_path)))
    said = "The ComfyUI log says why; check that the ComfyUI output directory is there and writable"
    for grant in ({"action": "accept", "key": card["key"], "id": card["id"]},
                  {"action": "auto_rescue", "value": True}):
        caplog.clear()
        status, body = consent_routes.handle_action(grant)
        assert status == 503 and said in body["detail"]
        assert os.strerror(errno.EACCES) in caplog.text and str(output / LEDGER_NAME) in caplog.text
        assert f"{said}. The next click or load tries again." in caplog.text  # the ledger's own refusal
    assert consent_store.read()["consents"] == {} and consent_store.auto_rescue() is False


def test_an_unwritten_use_or_bypass_row_points_to_the_cause_logged_above_it(tmp_path, monkeypatch, consents, caplog):
    """The ledger is a link in a folder that is writable, so the folder alone is no answer."""
    from dgx_monarch.nodes import consent_projection, consent_waiver

    (tmp_path / LEDGER_NAME).symlink_to(tmp_path / "other.jsonl")
    consents(tmp_path)
    fields = _seam_fields()
    monkeypatch.setattr(consent_waiver, "_PENDING_AUDIT", {"run": fields})
    monkeypatch.setattr(consent_projection, "_AUDITED_NON_MEMO_GRANTS", {})
    bypass = types.SimpleNamespace(
        key=None, consent_source="env", kind=fields["kind"], id="c" * 32, reason="headless", file_identity="1:2:3")

    def used():
        consent_waiver._record_use_row({
            "run_id": "run", "kind": "waive-known-wrong:ring-pad", "guard": "ring_pad", "consent_id": "d" * 32,
            "stamp": "rendered-under-waiver"})

    def bypassed():
        consent_projection.audit_non_memo_grant(
            bypass, combo_key=fields["combo_key"], artifacts=fields["artifacts"], unet_name="m.safetensors",
            path=str(tmp_path / "m.safetensors"), context={})

    for write in (used, bypassed):
        caplog.clear()
        write()
        cause, *_, said = [record.getMessage() for record in caplog.records]
        assert f"the gate ledger '{LEDGER_NAME}' is a link, not a file" in cause
        assert "was not written to the identity-gate ledger, for the reason logged above" in said
    assert not (tmp_path / "other.jsonl").exists()
