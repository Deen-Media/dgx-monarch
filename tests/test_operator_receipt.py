"""Disclosure and durability contract for shared operator receipts."""
from __future__ import annotations

import json
import os
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dgx_monarch.cli import operator_receipt as receipt

SOURCE = "a" * 64
TARGET = "b" * 40


class _Values:
    def __init__(self, *values):
        self._values = iter(values)

    def __call__(self):
        return next(self._values)


def _built(*, note: str = "all ranks agreed") -> dict[str, object]:
    started = datetime(2026, 8, 9, 1, 2, 3, 4000, tzinfo=UTC)
    builder = receipt.OperatorReceiptBuilder(
        "update",
        profile="balanced",
        target=TARGET,
        source_hashes={"cluster": SOURCE},
        clock=_Values(started, started + timedelta(seconds=1, microseconds=250000)),
        timer=_Values(10.0, 11.25),
    )
    builder.add_step(
        "source_attestation", "succeeded", counts={"ranks": 2}, notes=[note]
    )
    return builder.finish("succeeded", notes=["source-bound grants will revalidate"])


def test_builder_is_versioned_deterministic_and_uses_injected_clocks():
    first = _built()
    second = _built()

    assert first == second
    assert first["schema"] == "dgx-monarch.operator-receipt"
    assert first["schema_version"] == 2
    assert first["started_at"] == "2026-08-09T01:02:03.004000Z"
    assert first["finished_at"] == "2026-08-09T01:02:04.254000Z"
    assert first["duration_ms"] == 1250
    assert first["summary"] == {
        "total_steps": 1,
        "step_counts": {
            "failed": 0,
            "partial": 0,
            "planned": 0,
            "succeeded": 1,
            "unknown": 0,
        },
    }
    assert receipt.canonical_json(first) == receipt.canonical_json(second)
    assert receipt.canonical_json(first).endswith("\n")


@pytest.mark.parametrize("operation", ["", "doctor-repair", "render", "setup\n"])
def test_operation_vocabulary_is_closed(operation):
    with pytest.raises(ValueError, match="operation"):
        receipt.OperatorReceiptBuilder(operation)  # type: ignore[arg-type]


def test_builder_rejects_unstable_identity_and_count_fields():
    with pytest.raises(ValueError, match="profile"):
        receipt.OperatorReceiptBuilder("setup", profile="safe /home/alice")
    with pytest.raises(ValueError, match="target"):
        receipt.OperatorReceiptBuilder("update", target="origin/main")
    with pytest.raises(ValueError, match="source hash"):
        receipt.OperatorReceiptBuilder("cluster_smoke", source_hashes={"cluster": "not-a-hash"})

    builder = receipt.OperatorReceiptBuilder("doctor_repair")
    with pytest.raises(ValueError, match="step name"):
        builder.add_step("Restart Worker A", "planned")
    with pytest.raises(ValueError, match="non-negative"):
        builder.add_step("repair", "planned", counts={"hosts": -1})
    with pytest.raises(ValueError, match="non-negative"):
        builder.add_step("repair", "planned", counts={"hosts": True})


def test_notes_redact_infrastructure_paths_commands_environment_and_secrets():
    unsafe = (
        "host=worker-01 at 192.0.2.40 and 2001:db8::2; path /home/alice/private/config.toml; "
        "API_TOKEN=ghp_123456789abcdef; argv=['ssh','worker-01']; "
        "RuntimeError('password=hunter2')"
    )
    safe = receipt.sanitize_note(unsafe)

    for leaked in (
        "worker-01",
        "192.0.2.40",
        "2001:db8::2",
        "/home/alice",
        "ghp_",
        "ssh",
        "hunter2",
        "RuntimeError(",
    ):
        assert leaked not in safe
    assert "redacted" in safe


def test_notes_distinguish_dotted_identifiers_from_hosts_and_relative_paths():
    safe = receipt.sanitize_note(
        "source-bound evidence remains; report.json, foo.py, model.safetensors, "
        "torch.float16, torch.nn, and "
        "dgx_monarch.cli are benign; worker.example.internal failed; "
        "inspect private/rig/cluster.toml ../operator/cluster.toml logs/worker.log"
    )

    assert "report.json" in safe
    assert "foo.py" in safe
    assert "model.safetensors" in safe
    assert "torch.float16" in safe
    assert "torch.nn" in safe
    assert "dgx_monarch.cli" in safe
    assert "worker.example.internal" not in safe
    assert "private/rig/cluster.toml" not in safe
    assert "../operator/cluster.toml" not in safe
    assert "logs/worker.log" not in safe
    assert "source-bound" in safe
    assert "[path redacted]" in safe
    assert "[network identity redacted]" in safe


@pytest.mark.parametrize("path", [
    "/home/user/ticks.jsonl", "~/.config/systemd/user/dgxm-worker.service", "/srv/spark-b/zeus.lab/notes.txt",
    "/home/user/my-runs/cluster.toml",
])
def test_notes_redact_a_path_as_one_piece_when_a_part_of_it_reads_as_a_host(path):
    assert receipt.sanitize_note(f"No such file: '{path}'") == "No such file: '[path redacted]'"


def test_notes_keep_no_word_of_an_exception_glued_to_a_path():
    cleaned = receipt.sanitize_note("/home/user/runs/ValueError(private words)")
    assert cleaned == "[path redacted][exception redacted]"


def test_notes_redact_arbitrary_two_label_private_hosts():
    private_hosts = (
        "zeus.lab", "apollo.cluster", "controller.corp", "render.private",
        "box.home", "atlas.uk",
    )
    safe = receipt.sanitize_note(" ".join(private_hosts))

    for private_host in private_hosts:
        assert private_host not in safe
    assert safe.count("[network identity redacted]") == len(private_hosts)


@pytest.mark.parametrize("name", [
    "anima-base-v1.0.safetensors", "kroma-v0.3.1-turbo-opd.safetensors",
    "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "model.safetensors.index.json",
    "m.sft", "m-v1.5.gguf", "m-v1.5.ckpt", "m-v1.5.pth", "m-v1.5.bin",
    "wan2.2.vae.gguf", "flux.dev.gguf", "sd3.medium.ckpt", "receipt-v1.5.0.json",
])
def test_notes_keep_a_file_name_with_several_dots_whole(name):
    for note in (name, f"{name}: refused", f"The gate refused {name}."):
        assert receipt.sanitize_note(note) == note


@pytest.mark.parametrize("name", [
    "render.example.internal", "zeus.lab.example.com", "render.spark-b.json", "render.node7.lab.safetensors",
    "dgx.lab.log", "notes.zeus.md", "tool.zeus.py", "example.pt", "m.zeus.pt", "render.json.example",
    "zeus.example.com.log", "smoke-zeus.example.com.json", "ip-192-0-2-5.ec2.internal.log", "zeus.lab.bin",
    "zeus.example.com.2026-12-24.log", "zeus.example.com-2.json",
])
def test_notes_redact_a_dotted_name_that_reads_as_a_host_or_holds_an_address(name):
    assert receipt.sanitize_note(f"{name} failed") == "[network identity redacted] failed"


@pytest.mark.parametrize("name, hidden", [("run_192.0.2.5.json", "0.2.5"), ("zeus.lab.log-host", "zeus.lab")])
def test_notes_do_not_take_part_of_a_longer_word_for_a_file_name(name, hidden):
    assert hidden not in receipt.sanitize_note(f"{name} failed")


@pytest.mark.parametrize("note", [
    "192.0.2.5: up", "dial 192.0.2.5:8188 refused", "tcp:192.0.2.5:26600", "No route to 192.0.2.5.",
    "rig-192.0.2.5.json failed", "192.0.2.5.log failed", "Connecting...192.0.2.5: refused", "::ffff:192.0.2.5",
    "192.0.2.5/24", "192.0.2.5-192.0.2.5", "(192.0.2.5)", "http 192.0.2.5... timed out",
])
def test_notes_redact_an_address_whatever_stands_beside_it(note):
    safe = receipt.sanitize_note(note)
    assert "192.0.2.5" not in safe and "[network identity redacted]" in safe


@pytest.mark.parametrize("address", ["192.0.2.5", "2001:db8::5", "2001:db8:0:0:0:0:0:5"])
@pytest.mark.parametrize("note", [
    "{}: up", "dial {}:26600 refused", "dial {}:26600: refused", "tcp:{}:26600", "No route to {}", "No route to {}.",
    "Connecting...{}: refused", "[{}]:8188, {}, up", "{}.log failed", "{}.2026-12-24", "{}.2026-12-24: x",
])
def test_notes_redact_either_kind_of_address_and_keep_what_stands_beside_it(address, note):
    assert receipt.sanitize_note(note.replace("{}", address)) == note.replace("{}", "[network identity redacted]")


@pytest.mark.parametrize("note", ["2001:db8::5%eth0: up", "2001:db8::192.0.2.5: up", "17:44:14:192.0.2.5: up"])
def test_notes_redact_an_address_with_a_zone_an_ipv4_ending_or_a_time_before_it(note):
    safe = receipt.sanitize_note(note)
    assert "db8::5" not in safe and "0.2.5" not in safe and safe.endswith("[network identity redacted]: up")


@pytest.mark.parametrize("note", [
    "aa:bb:cc:dd:ee:ff: a card", "ratio 4:3:2:1", "took 1:02:03: fine", "bound to [::1]:8220",
    "::1: up", "listens on [::]:8188", "torch::jit: ok",
    "17:44:14 done", "took 0:03:12.5.", "ratio 16:9", "torch 2.9.1: ok", "driver 580.95.05: ok",
    "ComfyUI 0.50.0.", "section 1.2.3.4.5: ok", "tag 580.300.20.1: ok", "read 12.5:3.4 GiB", "2026-12-24 17:44:14: up",
    "driver at 127.0.0.1:8188", "Cannot listen on 127.0.0.1:8220: in use.", "listens on 0.0.0.0:8188",
])
def test_notes_keep_times_ratios_and_versions_beside_a_colon_or_a_full_stop(note):
    assert receipt.sanitize_note(note) == note


def test_notes_redact_unenumerated_dotted_namespace_values():
    private_hosts = (
        "torch.private", "torch.nn.private",
        "dgx_monarch.private", "dgx_monarch.cli.private",
    )
    safe = receipt.sanitize_note(" ".join(private_hosts))

    for private_host in private_hosts:
        assert private_host not in safe
    assert safe.count("[network identity redacted]") >= len(private_hosts)


def test_schema_v2_counts_unknown_steps_and_v1_receipts_still_validate():
    builder = receipt.OperatorReceiptBuilder("update", target=TARGET)
    builder.add_step("worker_start", "unknown")
    current = builder.finish("partial")

    assert current["schema_version"] == 2
    assert current["summary"]["step_counts"]["unknown"] == 1

    legacy = _built()
    legacy["schema_version"] = 1
    legacy["summary"]["step_counts"].pop("unknown")
    validated = receipt.validate_receipt(legacy)
    assert validated["schema_version"] == 1
    assert "unknown" not in validated["summary"]["step_counts"]

    legacy_with_unknown = json.loads(json.dumps(legacy))
    legacy_with_unknown["steps"][0]["status"] = "unknown"
    legacy_with_unknown["summary"]["step_counts"]["succeeded"] = 0
    with pytest.raises(ValueError, match="step status"):
        receipt.validate_receipt(legacy_with_unknown)


def test_exception_objects_and_scalar_notes_are_refused():
    builder = receipt.OperatorReceiptBuilder("setup")
    with pytest.raises(TypeError, match="sequence"):
        builder.add_step("probe", "failed", notes="not a note list")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strings"):
        builder.add_step("probe", "failed", notes=[RuntimeError("secret")])  # type: ignore[list-item]


def test_validator_rejects_unknown_fields_and_unsanitized_injected_notes():
    valid = _built()
    unknown = dict(valid, hosts=["worker-01"])
    with pytest.raises(ValueError, match="top-level"):
        receipt.validate_receipt(unknown)

    injected = json.loads(json.dumps(valid))
    injected["steps"][0]["notes"] = ["host=worker-01"]
    with pytest.raises(ValueError, match="unsanitized"):
        receipt.validate_receipt(injected)


def test_finished_builder_is_immutable():
    builder = receipt.OperatorReceiptBuilder("setup")
    builder.finish("planned")
    with pytest.raises(RuntimeError, match="finished"):
        builder.add_step("probe", "planned")
    with pytest.raises(RuntimeError, match="already"):
        builder.finish("planned")


def test_write_is_private_atomic_and_deterministic(tmp_path: Path):
    target = tmp_path / "receipts" / "update.json"
    written = receipt.write_receipt(_built(), target)

    assert written == target
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert target.read_text(encoding="ascii") == receipt.canonical_json(_built())
    assert target.stat().st_nlink == 1
    assert not list(target.parent.glob(".*.tmp-*"))


@pytest.mark.parametrize("occupied", [False, True])
def test_a_custom_path_never_changes_the_mode_of_an_existing_folder(tmp_path: Path, occupied: bool):
    shared = tmp_path / "project"
    shared.mkdir()
    shared.chmod(0o750)
    target = shared / "update.json"
    if occupied:
        target.write_text("keep", encoding="utf-8")
        with pytest.raises(FileExistsError):
            receipt.write_receipt(_built(), target)
        assert target.read_text(encoding="utf-8") == "keep"
    else:
        receipt.write_receipt(_built(), target)
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(shared.stat().st_mode) == 0o750


def test_a_failed_close_while_walking_the_parents_never_closes_a_descriptor_twice(
    tmp_path: Path, monkeypatch
):
    closed: list[int] = []
    real_close = os.close

    def close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)
        if len(closed) == 1:
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(receipt.os, "close", close)
    with pytest.raises(OSError):
        receipt.write_receipt(_built(), tmp_path / "receipts" / "update.json")
    assert len(closed) == len(set(closed))


def test_the_receipt_preflight_reads_and_creates_nothing(tmp_path: Path):
    from dgx_monarch.cli.receipt_preflight import check_receipt_destination

    target = tmp_path / "new" / "deeper" / "update.json"
    assert check_receipt_destination(target) == target
    assert not (tmp_path / "new").exists()
    (tmp_path / "taken.json").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        check_receipt_destination(tmp_path / "taken.json")
    with pytest.raises(ValueError, match="absolute"):
        check_receipt_destination("relative.json")


def test_the_receipt_preflight_refuses_a_folder_it_cannot_create_in(tmp_path: Path):
    """A part is missing: the deepest folder that exists must let this user create the rest."""
    from dgx_monarch.cli.receipt_preflight import check_receipt_destination

    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    try:
        with pytest.raises(OSError, match="not writable"):
            check_receipt_destination(locked / "new" / "update.json")
    finally:
        locked.chmod(0o700)
    assert not (locked / "new").exists()


def test_the_receipt_preflight_refuses_another_users_folder(tmp_path: Path, monkeypatch):
    """The writer needs the receipt's own folder to be this user's; so does the check."""
    from dgx_monarch.cli import receipt_files
    from dgx_monarch.cli.receipt_preflight import check_receipt_destination

    folder = tmp_path / "receipts"
    folder.mkdir(mode=0o700)
    real_uid = os.geteuid()
    monkeypatch.setattr(receipt_files.os, "geteuid", lambda: real_uid + 1)
    with pytest.raises(OSError, match="another user"):
        check_receipt_destination(folder / "update.json")


def test_the_preflight_refuses_an_ancestor_it_can_search_but_not_open(tmp_path: Path):
    """Publication opens every folder of the path; an unreadable one refuses both, in the same words."""
    from dgx_monarch.cli.receipt_preflight import check_receipt_destination

    gate = tmp_path / "gate"
    (gate / "receipts").mkdir(parents=True, mode=0o700)
    gate.chmod(0o311)
    try:
        for check in (check_receipt_destination, lambda path: receipt.write_receipt(_built(), path)):
            with pytest.raises(OSError, match="cannot be opened") as raised:
                check(gate / "receipts" / "update.json")
            assert "symlink" not in str(raised.value)
    finally:
        gate.chmod(0o700)
    assert not (gate / "receipts" / "update.json").exists()


def test_a_folder_without_hard_links_still_gets_its_receipt(tmp_path: Path, monkeypatch):
    """vfat and exFAT refuse link(2): the receipt is then created exclusively, never over a file."""
    import errno

    def no_links(*_args, **_kwargs):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(receipt.os, "link", no_links)
    target = tmp_path / "stick" / "update.json"
    assert receipt.write_receipt(_built(), target) == target
    assert target.read_text(encoding="ascii") == receipt.canonical_json(_built())
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert sorted(path.name for path in target.parent.iterdir()) == ["update.json"]
    with pytest.raises(FileExistsError):
        receipt.write_receipt(_built(note="a second run"), target)
    assert target.read_text(encoding="ascii") == receipt.canonical_json(_built())
    assert sorted(path.name for path in target.parent.iterdir()) == ["update.json"]


@pytest.mark.parametrize(("stick_mode", "published"), [(0o755, True), (0o700, False)])
def test_a_folder_created_on_a_mount_without_permission_bits(tmp_path: Path, monkeypatch, stick_mode, published):
    """vfat gives a new folder the mount's mode: accepted when no more open than the folder it was made in.

    Simulated as the kernel's vfat and exFAT drivers behave: mkdir takes the
    mount's mode whatever was asked, and a chmod that mode cannot hold
    succeeds and changes nothing.
    """
    from dgx_monarch.cli import receipt_files
    from dgx_monarch.cli.receipt_preflight import check_receipt_destination

    stick = tmp_path / "stick"
    stick.mkdir()
    stick.chmod(stick_mode)
    real_mkdir = os.mkdir

    def mount_mode(name, mode=0o777, *, dir_fd=None):
        real_mkdir(name, mode, dir_fd=dir_fd)
        os.chmod(name, 0o755, dir_fd=dir_fd)  # noqa: S103  # the mount's mode, whatever was asked

    monkeypatch.setattr(receipt_files.os, "mkdir", mount_mode)
    monkeypatch.setattr(receipt_files.os, "fchmod", lambda _fd, _mode: None)
    target = stick / "receipts" / "update.json"
    assert check_receipt_destination(target) == target
    if published:
        assert receipt.write_receipt(_built(), target) == target
        assert target.read_text(encoding="ascii") == receipt.canonical_json(_built())
    else:
        with pytest.raises(OSError, match="unsafe"):
            receipt.write_receipt(_built(), target)


def test_a_file_that_appears_at_the_final_name_is_never_overwritten(tmp_path: Path, monkeypatch):
    """Another writer takes the name after the absence check: the exclusive create refuses, its file stays."""
    import errno

    target = tmp_path / "stick" / "update.json"
    target.parent.mkdir(mode=0o700)

    def another_writer_then_no_links(*_args, **_kwargs):
        target.write_text("another writer's file", encoding="ascii")
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(receipt.os, "link", another_writer_then_no_links)
    with pytest.raises(FileExistsError):
        receipt.write_receipt(_built(), target)
    assert target.read_text(encoding="ascii") == "another writer's file"
    assert sorted(path.name for path in target.parent.iterdir()) == ["update.json"]


def test_a_failed_exclusive_publication_leaves_nothing(tmp_path: Path, monkeypatch):
    import errno

    from dgx_monarch.cli import receipt_files

    def no_links(*_args, **_kwargs):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    real_fsync = os.fsync
    calls = []

    def full_disk_on_the_final_file(fd):
        calls.append(fd)
        if len(calls) == 2:  # the temporary's fsync passes; the final file's fails
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_fsync(fd)

    monkeypatch.setattr(receipt.os, "link", no_links)
    monkeypatch.setattr(receipt_files.os, "fsync", full_disk_on_the_final_file)
    target = tmp_path / "stick" / "update.json"
    target.parent.mkdir(mode=0o700)
    with pytest.raises(OSError, match="No space"):
        receipt.write_receipt(_built(), target)
    assert list(target.parent.iterdir()) == []


def test_write_never_replaces_an_existing_file_or_symlink(tmp_path: Path):
    parent = tmp_path / "receipts"
    parent.mkdir()
    existing = parent / "existing.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        receipt.write_receipt(_built(), existing)
    assert existing.read_text(encoding="utf-8") == "keep"

    outside = tmp_path / "outside"
    outside.write_text("outside", encoding="utf-8")
    linked = parent / "linked.json"
    linked.symlink_to(outside)
    with pytest.raises(FileExistsError):
        receipt.write_receipt(_built(), linked)
    assert linked.is_symlink()
    assert outside.read_text(encoding="utf-8") == "outside"


def test_write_refuses_a_symlink_parent(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(OSError, match="real directory"):
        receipt.write_receipt(_built(), linked / "receipt.json")
    assert not list(real.iterdir())


def test_write_refuses_a_symlink_in_the_parent_chain(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(OSError):
        receipt.write_receipt(_built(), linked / "nested" / "receipt.json")
    assert not list(real.iterdir())


def test_prepublication_failure_leaves_no_file_or_temporary_inode(tmp_path: Path, monkeypatch):
    target = tmp_path / "receipts" / "update.json"

    def fail_link(*_args, **_kwargs):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(receipt.os, "link", fail_link)
    with pytest.raises(OSError, match="publication"):
        receipt.write_receipt(_built(), target)
    assert not target.exists()
    assert not list(target.parent.glob(".*.tmp-*"))


def test_interruption_after_hard_link_revokes_only_the_owned_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "receipts" / "update.json"
    interrupt = KeyboardInterrupt()
    real_link = os.link

    def interrupted_link(*args, **kwargs):
        real_link(*args, **kwargs)
        raise interrupt

    monkeypatch.setattr(receipt.os, "link", interrupted_link)
    with pytest.raises(KeyboardInterrupt) as raised:
        receipt.write_receipt(_built(), target)

    assert raised.value is interrupt
    assert not target.exists()
    assert not list(target.parent.glob(".*.tmp-*"))


def test_interrupted_publication_does_not_unlink_a_foreign_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "receipts" / "update.json"
    interrupt = SystemExit(17)
    real_link = os.link

    def replaced_link(*args, **kwargs):
        real_link(*args, **kwargs)
        target.unlink()
        target.write_text("foreign", encoding="ascii")
        raise interrupt

    monkeypatch.setattr(receipt.os, "link", replaced_link)
    with pytest.raises(SystemExit) as raised:
        receipt.write_receipt(_built(), target)

    assert raised.value is interrupt
    assert target.read_text(encoding="ascii") == "foreign"


def test_default_path_stays_under_the_private_state_root(tmp_path: Path):
    built = _built()
    expected = (
        tmp_path
        / "dgx-monarch"
        / "receipts"
        / "20260809T010204254000-update-bbbbbbbbbbbb.json"
    )
    assert receipt.default_receipt_path(built, state_home=tmp_path) == expected
    assert receipt.write_receipt(built, state_home=tmp_path) == expected
    assert stat.S_IMODE(expected.parent.stat().st_mode) == 0o700


def test_relative_state_and_destination_paths_are_refused(monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", "relative-state")
    with pytest.raises(ValueError, match="absolute"):
        receipt.default_receipt_path(_built())
    with pytest.raises(ValueError, match="absolute"):
        receipt.write_receipt(_built(), "relative-receipt.json")


def test_file_and_directory_are_both_fsynced(tmp_path: Path, monkeypatch):
    seen_modes: list[int] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int):
        seen_modes.append(stat.S_IFMT(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(receipt.os, "fsync", recording_fsync)
    receipt.write_receipt(_built(), tmp_path / "receipts" / "update.json")
    assert stat.S_IFREG in seen_modes
    assert stat.S_IFDIR in seen_modes


def test_every_new_receipt_directory_ancestor_is_fsynced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    existing.chmod(0o700)
    target = existing / "first" / "second" / "update.json"
    synced: set[tuple[int, int]] = set()
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            synced.add((info.st_dev, info.st_ino))
        real_fsync(fd)

    monkeypatch.setattr(receipt.os, "fsync", recording_fsync)
    receipt.write_receipt(_built(), target)

    required = {
        (path.stat().st_dev, path.stat().st_ino)
        for path in (existing, existing / "first", existing / "first" / "second")
    }
    assert required <= synced


def test_a_failed_close_on_a_missing_folder_never_closes_a_reused_descriptor(tmp_path, monkeypatch):
    """The preflight gives the number up before it closes it, as the walk below it does."""
    import errno

    from dgx_monarch.cli import receipt_files
    from dgx_monarch.cli.receipt_preflight import check_receipt_destination

    existing = tmp_path / "existing"
    existing.mkdir(mode=0o700)
    identity = (existing.stat().st_dev, existing.stat().st_ino)
    closed_after_reuse: list[int] = []
    reused: list[int] = []
    real_close = os.close

    def close_and_reuse(fd: int) -> None:
        if reused:
            closed_after_reuse.append(fd)
        info = os.fstat(fd)
        real_close(fd)
        if not reused and (info.st_dev, info.st_ino) == identity:
            # Another thread takes the freed number, and the close then reports an error.
            other = os.open(os.devnull, os.O_RDONLY)
            if other != fd:
                os.dup2(other, fd)
                real_close(other)
            reused.append(fd)
            raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(receipt_files.os, "close", close_and_reuse)
    try:
        with pytest.raises(OSError) as raised:
            check_receipt_destination(existing / "missing" / "deeper" / "update.json")
        assert raised.value.errno == errno.EIO
        assert closed_after_reuse == []
        assert stat.S_ISCHR(os.fstat(reused[0]).st_mode)
    finally:
        for fd in reused:
            try:
                real_close(fd)
            except OSError:
                pass  # closed twice, which the assertion above reports
