"""Plan, apply, verification and compensation contracts for the guided setup backend."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import pwd
import stat
import subprocess
import tomllib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from account_helpers import only_group
from dgx_monarch import TORCHMONARCH_PIN
from dgx_monarch.cli import (
    cluster_smoke,
    operator_receipt,
    setup_command,
    setup_config_carry,
    setup_config_io,
    setup_config_lock,
    setup_config_parent,
    setup_config_transaction,
    setup_probe,
    setup_receipt_timing,
    setup_services,
    setup_source,
    setup_verification,
)
from dgx_monarch.config import load_cluster_config


def _payload(
    *,
    artifact_hash: str = "a" * 64,
    dirty: bool = False,
    service_installed: bool | None = False,
    service_active: bool | None = False,
) -> dict[str, object]:
    return {
        "schema": 1,
        "python_available": True,
        "python_version": "3.12.3",
        "torch_version": "2.8.0+cu128",
        "cuda_available": True,
        "gpu_count": 1,
        "integrated": True,
        "gpu_models": ["NVIDIA GB10"],
        "torchmonarch_version": TORCHMONARCH_PIN,
        "comfy_exists": True,
        "comfy_runtime_marker": True,
        "comfy_git": True,
        "comfy_dirty": dirty,
        "comfy_commit": "b" * 40,
        "fabric_interface_count": 2,
        "link_layers": ["Ethernet"],
        "rsync_available": True,
        "systemd_user_available": True,
        "linger_enabled": True,
        "service_installed": service_installed,
        "systemd_service_active": service_active,
        "worker_process_active": False if service_active is not None else None,
        "worker_listener_active": False if service_active is not None else None,
        "service_active": service_active,
        "artifacts": [],
    }


def _runner(payloads: list[dict[str, object]] | None = None):
    rows = payloads or [_payload()]
    calls: list[int] = []

    def run(_config, _host, _script, *, timeout):
        index = len(calls)
        calls.append(index)
        return subprocess.CompletedProcess([], 0, setup_probe._MARKER + json.dumps(rows[index % len(rows)]) + "\n", "")

    return run, calls


def _request(tmp_path: Path, **changes) -> setup_command.SetupRequest:
    values = {
        "hosts": (setup_command.CandidateHost("secret-spark", "198.51.100.40"),),
        "client_ip": "198.51.100.40",
        "config_path": tmp_path / "cluster.toml",
        "profile": "safe",
        "python_bin": "python3",
        "transport_security": "trusted_fabric",
    }
    values.update(changes)
    return setup_command.SetupRequest(**values)


def _ops(runner, **changes) -> setup_command.SetupOps:
    written: list[dict[str, object]] = changes.pop("written", [])

    def write_receipt(receipt, _path=None):
        written.append(dict(receipt))
        return Path("/not/exposed/receipt.json")

    selected_writer = changes.pop("write_receipt", write_receipt)
    changes.setdefault(
        "source_snapshot",
        lambda: setup_source.SetupSource(Path("/not/exposed/source"), "d" * 64),
    )
    changes.setdefault("is_local", lambda _host: False)  # these names resolve nowhere
    changes.setdefault("execute_services", _successful_services)
    changes.setdefault("compensate_services", _compensated_services)
    changes.setdefault("config_lock", lambda _path: contextlib.nullcontext())
    return replace(setup_command.SetupOps(), run_host=runner, write_receipt=selected_writer, **changes)


def _service_result(
    request: setup_services.SetupServiceRequest,
    *,
    certainty: setup_services.ServiceCertainty,
    code: str,
    changed: bool,
    compensated: bool,
    interruption: BaseException | None = None,
) -> setup_services.SetupServiceResult:
    final = "succeeded" if certainty is setup_services.ServiceCertainty.SUCCEEDED else str(certainty)
    hosts = tuple(
        setup_services.HostServiceResult(
            ordinal,
            stage="succeeded" if changed else "not_run",
            activate=final if changed else "not_run",
            compensate="succeeded" if compensated else "not_run",
            cleanup="succeeded" if compensated else "not_run",
        )
        for ordinal in range(1, len(request.config.hosts) + 1)
    )
    return setup_services.SetupServiceResult(
        certainty,
        code,
        changed,
        compensated,
        request.source_manifest,
        hosts,
        interruption,
        request.binding(),
    )


def _successful_services(request):
    return _service_result(
        request,
        certainty=setup_services.ServiceCertainty.SUCCEEDED,
        code="succeeded",
        changed=True,
        compensated=False,
    )


def _compensated_services(request, _result):
    return _service_result(
        request,
        certainty=setup_services.ServiceCertainty.SUCCEEDED,
        code="compensated",
        changed=True,
        compensated=True,
    )


def test_setup_source_identity_is_canonical_and_digest_bound():
    with pytest.raises(ValueError, match="absolute Path"):
        setup_source.SetupSource(Path("relative/source"), "d" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        setup_source.SetupSource(Path("/source"), "not-a-digest")


def test_config_snapshot_and_mutation_records_reject_malformed_injected_state(tmp_path: Path):
    with pytest.raises(ValueError, match="snapshot"):
        setup_config_io.ConfigSnapshot(Path("relative"), False, b"", None, None, None)
    with pytest.raises(ValueError, match="snapshot"):
        setup_config_io.ConfigSnapshot(tmp_path / "cluster.toml", True, b"bytes", "d" * 64, 0o600, (1, 2))
    snapshot = setup_config_io.read_snapshot(tmp_path / "cluster.toml")
    with pytest.raises(ValueError, match="mutation"):
        setup_config_io.ConfigMutation(snapshot.path, True, snapshot, "d" * 64, None, None, True)
    with pytest.raises(ValueError, match="mutation"):
        setup_config_io.ConfigMutation(snapshot.path, False, snapshot, "d" * 64, None, None, True)


def test_config_parent_creation_is_private_and_fsyncs_each_new_entry(tmp_path: Path):
    parent = tmp_path / "one" / "two"
    fsynced: list[tuple[int, int]] = []

    setup_config_parent.prepare_config_parent(
        parent,
        fsync=lambda descriptor: fsynced.append((os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino)),
    )

    assert fsynced == [
        (tmp_path.stat().st_dev, tmp_path.stat().st_ino),
        ((tmp_path / "one").stat().st_dev, (tmp_path / "one").stat().st_ino),
    ]
    assert stat.S_IMODE((tmp_path / "one").stat().st_mode) == 0o700
    assert stat.S_IMODE(parent.stat().st_mode) == 0o700


def test_config_parent_refuses_an_unsafe_intermediate_directory(tmp_path: Path):
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir(mode=0o700)
    unsafe.chmod(0o777)

    with pytest.raises(OSError, match="unsafe"):
        setup_config_parent.prepare_config_parent(unsafe / "private")

    assert not (unsafe / "private").exists()


def _group_of(monkeypatch, *members: str) -> None:
    """Every group is this account's own, with ``members`` in it too, whatever accounts the test machine has."""
    only_group(monkeypatch, os.getegid(), *members)


def test_only_the_config_folder_admits_its_owners_private_group(tmp_path: Path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir(mode=0o700)
    folder.chmod(0o775)
    _group_of(monkeypatch)

    setup_config_parent.prepare_config_parent(folder, private_group_ok=True)
    assert setup_config_parent.config_parent_blocker(folder) is None
    with pytest.raises(OSError, match="can be written by its group"):
        setup_config_parent.prepare_config_parent(folder)
    with pytest.raises(setup_config_lock.SetupConfigLockUnavailable):
        with setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=folder):
            pass

    _group_of(monkeypatch, "another-user")
    with pytest.raises(OSError, match="can be written by its group"):
        setup_config_parent.prepare_config_parent(folder, private_group_ok=True)
    assert setup_config_parent.config_parent_blocker(folder) == "config_folder_writable_by_others"


def test_the_config_folder_check_creates_nothing_and_accepts_a_folder_setup_would_make(tmp_path: Path):
    missing = tmp_path / "new" / "deeper"
    assert setup_config_parent.config_parent_blocker(missing) is None
    assert not (tmp_path / "new").exists()

    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o1777)
    # The sticky bit keeps other accounts from replacing a folder made here, but not from adding files beside it.
    assert setup_config_parent.config_parent_blocker(shared / "mine") is None
    assert setup_config_parent.config_parent_blocker(shared) == "config_folder_writable_by_others"


def test_the_config_folder_check_names_a_folder_this_account_cannot_use(tmp_path: Path, monkeypatch):
    (tmp_path / "file").write_text("not a folder", encoding="utf-8")
    assert setup_config_parent.config_parent_blocker(tmp_path / "file" / "config") == "config_folder_unusable"

    with monkeypatch.context() as patched:
        patched.setattr(setup_config_parent.os, "access", lambda *_args, **_kwargs: False)
        assert setup_config_parent.config_parent_blocker(tmp_path) == "config_folder_unusable"
        assert setup_config_parent.config_parent_blocker(tmp_path / "new") == "config_folder_unusable"
    assert setup_config_parent.config_parent_blocker(tmp_path) is None
    monkeypatch.setattr(setup_config_parent.os, "geteuid", lambda: tmp_path.stat().st_uid + 1)
    assert setup_config_parent.config_parent_blocker(tmp_path) == "config_folder_unusable"


def test_config_parent_fd_handoff_preserves_primary_and_closes_children(tmp_path: Path, monkeypatch):
    primary = KeyboardInterrupt()
    real_close = setup_config_parent.os.close
    closed: list[int] = []

    def interrupted_close(descriptor):
        closed.append(descriptor)
        real_close(descriptor)
        if len(closed) == 1:
            raise primary

    monkeypatch.setattr(setup_config_parent.os, "close", interrupted_close)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_config_parent.prepare_config_parent(tmp_path / "one" / "two")

    assert raised.value is primary
    assert len(closed) == 2
    for descriptor in set(closed):
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_config_parent_final_close_cancellation_preserves_identity_and_closes_fd(tmp_path: Path, monkeypatch):
    primary = KeyboardInterrupt()
    real_close = setup_config_parent.os.close
    expected = tmp_path.stat().st_dev, tmp_path.stat().st_ino
    interrupted_descriptor = -1

    def interrupted_close(descriptor):
        nonlocal interrupted_descriptor
        info = os.fstat(descriptor)
        real_close(descriptor)
        if (info.st_dev, info.st_ino) == expected:
            interrupted_descriptor = descriptor
            raise primary

    monkeypatch.setattr(setup_config_parent.os, "close", interrupted_close)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_config_parent.prepare_config_parent(tmp_path)

    assert raised.value is primary
    with pytest.raises(OSError):
        os.fstat(interrupted_descriptor)


class _CloseLedger:
    """Track the descriptors prepare_config_parent opens, and fail one close on request."""

    def __init__(self, position: int = 0, failure: BaseException | None = None, after_syscall: bool = True):
        self.real_open = setup_config_parent.os.open
        self.real_close = setup_config_parent.os.close
        self.position = position
        self.failure = failure
        self.after_syscall = after_syscall
        self.live: set[int] = set()
        self.closes: list[int] = []
        self.foreign: list[int] = []

    def open(self, *args, **kwargs) -> int:
        descriptor = self.real_open(*args, **kwargs)
        self.live.add(descriptor)
        return descriptor

    def close(self, descriptor: int) -> None:
        self.closes.append(descriptor)
        if descriptor not in self.live:
            # A released number. In a threaded process it may already name another file.
            self.foreign.append(descriptor)
            raise OSError(errno.EBADF, "close of a descriptor that is not open")
        failure = self.failure if len(self.closes) == self.position else None
        if failure is not None and not self.after_syscall:
            raise failure
        # Linux releases the number even when close(2) then reports an error.
        self.live.remove(descriptor)
        self.real_close(descriptor)
        if failure is not None:
            raise failure


@pytest.mark.parametrize("after_syscall", [True, False], ids=["after-syscall", "before-syscall"])
@pytest.mark.parametrize("existing", [False, True], ids=["create", "reuse"])
@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, OSError], ids=["interrupt", "eio"])
def test_config_parent_never_closes_a_released_descriptor_at_any_close_position(
    tmp_path: Path, monkeypatch, failure_type, existing: bool, after_syscall: bool
):
    counted = _CloseLedger()
    with monkeypatch.context() as patch:
        patch.setattr(setup_config_parent.os, "open", counted.open)
        patch.setattr(setup_config_parent.os, "close", counted.close)
        setup_config_parent.prepare_config_parent(tmp_path / "count" / "one" / "two")
    assert counted.foreign == []
    assert counted.live == set()
    total = len(counted.closes)
    assert total >= 3

    problems = []
    for position in range(1, total + 1):
        target = tmp_path / f"position{position}" / "one" / "two"
        if existing:
            setup_config_parent.prepare_config_parent(target)
        failure = KeyboardInterrupt() if failure_type is KeyboardInterrupt else OSError(errno.EIO, "close failed")
        ledger = _CloseLedger(position, failure, after_syscall)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(setup_config_parent.os, "open", ledger.open)
                patch.setattr(setup_config_parent.os, "close", ledger.close)
                with pytest.raises(failure_type) as raised:
                    setup_config_parent.prepare_config_parent(target)
        finally:
            leaked = set(ledger.live)
            for descriptor in leaked:
                ledger.real_close(descriptor)

        assert raised.value is failure, position
        # An interrupt before the syscall may leak the one number it held. Nothing else may stay open.
        allowed = set() if after_syscall else {ledger.closes[position - 1]}
        if ledger.foreign or not leaked <= allowed:
            problems.append((position, ledger.closes, ledger.foreign, sorted(leaked)))

    assert problems == []


def test_config_lock_refuses_contention_and_normalizes_dotdot_aliases(tmp_path: Path):
    state = tmp_path / "state"
    alias = tmp_path / "alias"
    alias.mkdir()
    direct = tmp_path / "cluster.toml"
    equivalent = alias / ".." / "cluster.toml"

    with setup_config_lock.SetupConfigLock(direct, state_root=state):
        with pytest.raises(setup_config_lock.SetupConfigLockUnavailable):
            with setup_config_lock.SetupConfigLock(equivalent, state_root=state):
                pass


@pytest.mark.skipif(os.name != "posix", reason="double-slash root aliases are POSIX-specific")
def test_config_lock_serializes_single_and_double_slash_root_aliases(tmp_path: Path):
    state = tmp_path / "state"
    direct = tmp_path / "cluster.toml"
    double_slash = Path(f"//{direct.as_posix().lstrip('/')}")

    with setup_config_lock.SetupConfigLock(direct, state_root=state):
        with pytest.raises(setup_config_lock.SetupConfigLockUnavailable):
            with setup_config_lock.SetupConfigLock(double_slash, state_root=state):
                pass


def test_config_lock_refuses_unsafe_root_and_existing_lock(tmp_path: Path):
    unsafe = tmp_path / "unsafe-locks"
    unsafe.mkdir(mode=0o700)
    unsafe.chmod(0o777)
    with pytest.raises(setup_config_lock.SetupConfigLockUnavailable):
        with setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=unsafe):
            pass

    state = tmp_path / "private-locks"
    with setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=state):
        pass
    lock_path = next(state.iterdir())
    lock_path.chmod(0o644)
    with pytest.raises(setup_config_lock.SetupConfigLockUnavailable):
        with setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=state):
            pass


def test_config_lock_cancellation_after_flock_closes_the_descriptor(tmp_path: Path, monkeypatch):
    state = tmp_path / "locks"
    lock = setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=state)
    interrupt = KeyboardInterrupt()
    real_flock = setup_config_lock.fcntl.flock

    def interrupted_flock(descriptor, operation):
        real_flock(descriptor, operation)
        if operation & setup_config_lock.fcntl.LOCK_EX:
            raise interrupt

    monkeypatch.setattr(setup_config_lock.fcntl, "flock", interrupted_flock)
    with pytest.raises(KeyboardInterrupt) as raised:
        lock.__enter__()
    assert raised.value is interrupt
    assert lock._descriptor is None

    monkeypatch.setattr(setup_config_lock.fcntl, "flock", real_flock)
    with setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=state):
        pass


def test_config_lock_cleanup_preserves_body_cancellation_and_surfaces_its_own(tmp_path: Path, monkeypatch):
    state = tmp_path / "locks"
    body_interrupt = KeyboardInterrupt()
    cleanup_interrupt = SystemExit(7)
    real_flock = setup_config_lock.fcntl.flock
    lock = setup_config_lock.SetupConfigLock(tmp_path / "cluster.toml", state_root=state)
    descriptor = -1

    with pytest.raises(KeyboardInterrupt) as raised:
        with lock:
            descriptor = lock._descriptor or -1

            def fail_unlock(fd, operation):
                if operation & setup_config_lock.fcntl.LOCK_UN:
                    raise cleanup_interrupt
                return real_flock(fd, operation)

            monkeypatch.setattr(setup_config_lock.fcntl, "flock", fail_unlock)
            raise body_interrupt
    assert raised.value is body_interrupt
    with pytest.raises(OSError):
        os.fstat(descriptor)

    monkeypatch.setattr(setup_config_lock.fcntl, "flock", real_flock)
    lock = setup_config_lock.SetupConfigLock(tmp_path / "other.toml", state_root=state)
    lock.__enter__()
    monkeypatch.setattr(
        setup_config_lock.fcntl,
        "flock",
        lambda _fd, operation: (
            (_ for _ in ()).throw(cleanup_interrupt) if operation & setup_config_lock.fcntl.LOCK_UN else None
        ),
    )
    with pytest.raises(SystemExit) as raised_cleanup:
        lock.__exit__(None, None, None)
    assert raised_cleanup.value is cleanup_interrupt


def test_config_lock_unlock_oserror_is_settled_by_descriptor_close(tmp_path: Path, monkeypatch):
    state = tmp_path / "locks"
    target = tmp_path / "cluster.toml"
    real_flock = setup_config_lock.fcntl.flock

    def fail_unlock(descriptor, operation):
        if operation & setup_config_lock.fcntl.LOCK_UN:
            raise OSError("unlock interrupted")
        return real_flock(descriptor, operation)

    with setup_config_lock.SetupConfigLock(target, state_root=state):
        monkeypatch.setattr(setup_config_lock.fcntl, "flock", fail_unlock)

    monkeypatch.setattr(setup_config_lock.fcntl, "flock", real_flock)
    with setup_config_lock.SetupConfigLock(target, state_root=state):
        pass


def test_plan_is_strict_deterministic_model_aware_and_sanitized(tmp_path: Path):
    current = tmp_path / "cluster.toml"
    current.write_text("# prior config\n", encoding="utf-8")
    runner, calls = _runner()
    request = _request(tmp_path)

    first = setup_command.build_setup_plan(request, ops=_ops(runner))
    second = setup_command.build_setup_plan(request, ops=_ops(runner))

    assert len(calls) == 2  # one explicitly supplied candidate per plan
    assert first.config_digest == second.config_digest
    assert first.diff == second.diff
    assert first.topology == "auto"
    assert first.fabric_profile == "single-node"
    assert first.config.worker_args == {"lora_low_rss": False, "slab_weights": False}
    assert first.config.rdma_latent_return is False
    assert "operator_profile" not in first.config_text
    assert first.gate_context_changes is True
    assert "will be replaced after confirmation" in first.gate_warning
    assert "existing_config_replacement_planned" in first.warnings

    public = json.dumps(first.as_dict(), sort_keys=True)
    for secret in ("secret-spark", "198.51.100.40", str(tmp_path)):
        assert secret not in public
    assert "diff" not in first.as_dict()
    assert "current/cluster.toml" in first.diff


def test_dry_run_has_no_config_service_or_receipt_mutation(tmp_path: Path):
    runner, _calls = _runner()
    touched: list[str] = []
    ops = _ops(
        runner,
        execute_services=lambda _request: touched.append("service") or None,
        written=[],
    )

    outcome = setup_command.run_setup(
        _request(tmp_path, install_service=True, start_workers=True), ops=ops)

    assert outcome.status == "planned"
    assert outcome.applied is False
    assert not (tmp_path / "cluster.toml").exists()
    assert touched == []
    assert outcome.receipt_written is False


def test_reviewed_plan_rechecks_once_then_applies_without_rebuilding(tmp_path: Path):
    runner, calls = _runner()
    ops = _ops(runner)
    preview_request = _request(tmp_path)
    plan = setup_command.build_setup_plan(preview_request, ops=ops)

    outcome = setup_command.run_setup(replace(preview_request, apply=True, assume_yes=True), ops=ops, plan=plan)

    assert outcome.status == "succeeded"
    assert len(calls) == 2
    assert (tmp_path / "cluster.toml").read_text() == plan.config_text


def test_reviewed_plan_refuses_changed_live_evidence_before_mutation(tmp_path: Path):
    changed = _payload(dirty=True)
    runner, calls = _runner([_payload(), changed])
    ops = _ops(runner)
    preview = _request(tmp_path)
    plan = setup_command.build_setup_plan(preview, ops=ops)

    outcome = setup_command.run_setup(replace(preview, apply=True, assume_yes=True), ops=ops, plan=plan)

    assert len(calls) == 2
    assert outcome.failure == "live_readiness_changed"
    assert outcome.applied is False
    assert not (tmp_path / "cluster.toml").exists()


def test_live_recheck_cancellation_is_receipted_and_re_raised_by_identity(tmp_path: Path):
    base_runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    written: list[dict[str, object]] = []
    calls = 0

    def runner(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise interrupt
        return base_runner(*args, **kwargs)

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True),
            ops=_ops(runner, written=written),
        )

    assert raised.value is interrupt
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert written[0]["status"] == "failed"
    steps = {step["name"]: step["status"] for step in written[0]["steps"]}
    assert steps["live_recheck"] == "unknown"
    assert steps["interrupted"] == "failed"


def test_smoke_cancellation_retains_state_and_preserves_identity(tmp_path: Path):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    calls: list[str] = []
    written: list[dict[str, object]] = []

    def smoke(_path, _comfy):
        calls.append("smoke")
        raise interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(
                tmp_path,
                apply=True,
                assume_yes=True,
                install_service=True,
                start_workers=True,
                verify=True,
            ),
            ops=_ops(
                runner,
                execute_services=lambda request: calls.append("service") or _successful_services(request),
                compensate_services=lambda request, result: (
                    calls.append("compensate") or _compensated_services(request, result)
                ),
                run_doctor=lambda _config: calls.append("doctor") or True,
                run_smoke=smoke,
                written=written,
            ),
        )

    assert raised.value is interrupt
    assert calls == ["service", "doctor", "smoke"]
    assert (tmp_path / "cluster.toml").exists()
    assert written[0]["status"] == "partial"
    steps = {step["name"]: step for step in written[0]["steps"]}
    assert steps["doctor_verify"]["status"] == "succeeded"
    assert steps["cluster_smoke"]["status"] == "unknown"
    assert steps["cluster_smoke"]["counts"]["attempted"] == 1
    assert steps["setup_compensation"]["status"] == "unknown"


def test_apply_refuses_when_local_source_changes_after_review(tmp_path: Path):
    runner, _calls = _runner()
    snapshots = iter(
        (
            setup_source.SetupSource(Path("/not/exposed/source"), "a" * 64),
            setup_source.SetupSource(Path("/not/exposed/source"), "b" * 64),
        )
    )
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, source_snapshot=lambda: next(snapshots)),
    )

    assert outcome.failure == "live_readiness_changed"
    assert outcome.applied is False
    assert not (tmp_path / "cluster.toml").exists()


def test_live_recheck_uses_the_reviewed_deduplicated_artifact_set(tmp_path: Path):
    artifact = {
        "ordinal": 1,
        "exists": True,
        "regular": True,
        "size": 1,
        "sha256": "a" * 64,
    }
    runner, calls = _runner([{**_payload(), "artifacts": [artifact]}] * 2)

    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            artifacts=("models/a.safetensors", "models/a.safetensors"),
            apply=True,
            assume_yes=True,
        ),
        ops=_ops(runner),
    )

    assert len(calls) == 2
    assert outcome.status == "succeeded"
    assert outcome.failure is None


def test_receipt_timing_starts_before_probe_and_spans_config_apply(tmp_path: Path):
    base_runner, _calls = _runner()
    events: list[str] = []
    started_at = datetime(2026, 8, 8, 12, 0, tzinfo=UTC)
    clock_values = iter((started_at, started_at + timedelta(seconds=5)))
    timer_values = iter((100.0, 104.25))

    def clock():
        assert events in ([], ["probe", "probe", "apply"])
        return next(clock_values)

    def timer():
        assert events in ([], ["probe", "probe", "apply"])
        return next(timer_values)

    def runner(*args, **kwargs):
        events.append("probe")
        return base_runner(*args, **kwargs)

    def apply(path, text, *, expected, _transaction=None):
        events.append("apply")
        return setup_config_io.apply_config(path, text, expected=expected, _transaction=_transaction)

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(
            runner,
            apply_config=apply,
            begin_receipt=lambda: setup_receipt_timing.PrestartedReceipt.start(clock=clock, timer=timer),
        ),
    )

    assert outcome.status == "succeeded"
    assert events == ["probe", "probe", "apply"]
    assert outcome.receipt["started_at"] == "2026-08-08T12:00:00.000000Z"
    assert outcome.receipt["duration_ms"] == 4250


def test_a_clock_set_back_during_a_verified_setup_rolls_nothing_back(tmp_path: Path):
    """The receipt is finished inside the step whose failure takes the setup back."""
    runner, _calls = _runner()
    started_at = datetime(2026, 8, 8, 12, 0, tzinfo=UTC)
    times = iter([started_at] + [started_at - timedelta(hours=1)] * 4)
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, begin_receipt=lambda: setup_receipt_timing.PrestartedReceipt.start(clock=lambda: next(times))),
    )
    assert (outcome.status, outcome.failure) == ("succeeded", None)
    assert outcome.receipt["status"] == "succeeded" and outcome.receipt["duration_ms"] >= 0
    assert outcome.receipt["finished_at"] == "2026-08-08T11:00:00.000000Z"
    assert any("clock was set back" in note for note in outcome.receipt["notes"])
    assert (tmp_path / "cluster.toml").exists()


def test_reviewed_plan_refuses_changed_request_without_reprobe(tmp_path: Path):
    runner, calls = _runner()
    ops = _ops(runner)
    preview_request = _request(tmp_path)
    plan = setup_command.build_setup_plan(preview_request, ops=ops)

    with pytest.raises(ValueError, match="does not match"):
        setup_command.run_setup(
            replace(
                preview_request,
                client_ip="198.51.100.41",
                apply=True,
                assume_yes=True,
            ),
            ops=ops,
            plan=plan,
        )

    assert len(calls) == 1
    assert not (tmp_path / "cluster.toml").exists()


def test_reviewed_plan_refuses_tampered_config_snapshot_without_reprobe(tmp_path: Path):
    runner, calls = _runner()
    ops = _ops(runner)
    preview = _request(tmp_path)
    plan = setup_command.build_setup_plan(preview, ops=ops)
    tampered = replace(plan, config_text=plan.config_text + "# unreviewed\n")

    with pytest.raises(ValueError, match="does not match"):
        setup_command.run_setup(
            replace(preview, apply=True, assume_yes=True),
            ops=ops,
            plan=tampered,
        )

    assert len(calls) == 1
    assert not (tmp_path / "cluster.toml").exists()


def test_reviewed_plan_refuses_a_tampered_display_diff_without_reprobe(tmp_path: Path):
    runner, calls = _runner()
    ops = _ops(runner)
    preview = _request(tmp_path)
    plan = setup_command.build_setup_plan(preview, ops=ops)

    with pytest.raises(ValueError, match="does not match"):
        setup_command.run_setup(
            replace(preview, apply=True, assume_yes=True),
            ops=ops,
            plan=replace(plan, diff="no changes\n"),
        )

    assert len(calls) == 1
    assert not (tmp_path / "cluster.toml").exists()


def test_apply_requires_confirmation_and_yes_bypasses_only_that_prompt(tmp_path: Path):
    runner, _calls = _runner()
    denied = setup_command.run_setup(_request(tmp_path, apply=True), ops=_ops(runner, confirm=lambda _prompt: False))
    assert denied.failure == "confirmation_declined"
    assert not (tmp_path / "cluster.toml").exists()

    runner, _calls = _runner()
    prompted: list[str] = []
    accepted = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, confirm=lambda prompt: prompted.append(prompt) or False),
    )
    assert accepted.status == "succeeded"
    assert prompted == []
    assert stat.S_IMODE((tmp_path / "cluster.toml").stat().st_mode) == 0o600
    assert load_cluster_config(tmp_path / "cluster.toml").worker_args["slab_weights"] is False
    assert accepted.receipt_written is True


def test_malformed_confirmation_value_is_a_sanitized_decline(tmp_path: Path):
    runner, _calls = _runner()
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True),
        ops=_ops(runner, confirm=lambda _prompt: "/secret/confirmation"),
    )

    assert outcome.failure == "confirmation_declined"
    assert not (tmp_path / "cluster.toml").exists()
    assert "/secret" not in json.dumps(outcome.as_dict())


def test_config_lock_refusal_is_receipted_before_mutation(tmp_path: Path):
    runner, _calls = _runner()
    written: list[dict[str, object]] = []

    def unavailable(_path):
        raise OSError("/secret/lock/path")

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, config_lock=unavailable, written=written),
    )

    assert outcome.status == "failed"
    assert outcome.failure == "config_lock_unavailable"
    assert outcome.applied is False
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert any(step["name"] == "config_lock_unavailable" for step in written[0]["steps"])
    assert "/secret" not in json.dumps(outcome.as_dict())


def test_a_lock_folder_that_a_group_can_write_is_named_with_the_command_that_clears_it(tmp_path: Path, capsys):
    runner, _calls = _runner()
    shared = tmp_path / "a home" / ".local"
    shared.mkdir(parents=True)
    shared.parent.chmod(0o700)  # under umask 0002 the refusal would name this folder
    shared.chmod(0o775)
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, config_lock=lambda path: setup_config_lock.SetupConfigLock(path, state_root=shared / "locks")),
    )
    assert outcome.failure == "config_lock_unavailable" and str(shared) not in json.dumps(outcome.as_dict())
    said = capsys.readouterr().err
    assert "this machine: setup changed nothing" in said
    assert f"{shared} (mode 0775) can be written by its group or others; run chmod go-w '{shared}'" in said


def test_config_lock_cancellation_is_receipted_and_re_raised_by_identity(tmp_path: Path):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    written: list[dict[str, object]] = []

    def cancelled(_path):
        raise interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True),
            ops=_ops(runner, config_lock=cancelled, written=written),
        )

    assert raised.value is interrupt
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert any(step["name"] == "config_lock_unavailable" for step in written[0]["steps"])


def test_denied_replacement_preserves_existing_config_byte_for_byte(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    original = b"# operator-owned formatting and comments\n"
    target.write_bytes(original)
    runner, _calls = _runner()

    outcome = setup_command.run_setup(_request(tmp_path, apply=True), ops=_ops(runner, confirm=lambda _prompt: False))

    assert outcome.failure == "confirmation_declined"
    assert target.read_bytes() == original


def test_plan_refuses_a_lossy_diff_of_non_utf8_existing_bytes(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    original = b"\xffoperator-owned\n"
    target.write_bytes(original)
    runner, _calls = _runner()

    with pytest.raises(OSError, match="not valid UTF-8"):
        setup_command.build_setup_plan(_request(tmp_path), ops=_ops(runner))

    assert target.read_bytes() == original


def test_apply_preserves_private_backup_and_rollback_metadata(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    target.write_text("old private config\n", encoding="utf-8")
    target.chmod(0o640)
    snapshot = setup_config_io.read_snapshot(target)

    mutation = setup_config_io.apply_config(target, "new config\n", expected=snapshot)

    assert mutation.changed is True
    assert mutation.rollback_available is True
    assert mutation.backup_path is not None and mutation.backup_path.read_bytes() == snapshot.content
    assert stat.S_IMODE(mutation.backup_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert setup_config_io.rollback_config(mutation) is True
    assert target.read_bytes() == snapshot.content
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_apply_never_repurposes_an_existing_nonprivate_backup(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    target.write_text("operator config\n", encoding="utf-8")
    snapshot = setup_config_io.read_snapshot(target)
    backup = target.with_name(f".{target.name}.setup-backup-{snapshot.digest[:12]}")
    backup.write_bytes(snapshot.content)
    backup.chmod(0o644)

    with pytest.raises(OSError, match="backup is not private"):
        setup_config_io.apply_config(target, "planned config\n", expected=snapshot)

    assert target.read_bytes() == snapshot.content
    assert stat.S_IMODE(backup.stat().st_mode) == 0o644


def test_atomic_apply_refuses_a_changed_target(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    target.write_text("first\n")
    snapshot = setup_config_io.read_snapshot(target)
    target.write_text("second\n")
    with pytest.raises(OSError, match="changed"):
        setup_config_io.apply_config(target, "planned\n", expected=snapshot)
    assert target.read_text() == "second\n"


def test_absent_config_publication_never_overwrites_a_raced_file(tmp_path: Path, monkeypatch):
    target = tmp_path / "cluster.toml"
    snapshot = setup_config_io.read_snapshot(target)
    real_write = setup_config_io._write_exclusive

    def raced_write(path, payload, mode):
        identity = real_write(path, payload, mode)
        if ".tmp-" in path.name:
            target.write_bytes(b"foreign\n")
        return identity

    monkeypatch.setattr(setup_config_io, "_write_exclusive", raced_write)
    with pytest.raises(OSError, match="appeared immediately"):
        setup_config_io.apply_config(target, "planned\n", expected=snapshot)

    assert target.read_bytes() == b"foreign\n"


def test_existing_config_publication_preserves_a_raced_replacement(tmp_path: Path, monkeypatch):
    target = tmp_path / "cluster.toml"
    target.write_bytes(b"reviewed\n")
    snapshot = setup_config_io.read_snapshot(target)
    real_write = setup_config_io._write_exclusive

    def raced_write(path, payload, mode):
        identity = real_write(path, payload, mode)
        if ".tmp-" in path.name:
            replacement = tmp_path / "foreign"
            replacement.write_bytes(b"foreign\n")
            os.replace(replacement, target)
        return identity

    monkeypatch.setattr(setup_config_io, "_write_exclusive", raced_write)
    with pytest.raises(OSError, match="changed immediately"):
        setup_config_io.apply_config(target, "planned\n", expected=snapshot)

    assert target.read_bytes() == b"foreign\n"


def test_no_change_transaction_recovery_requires_the_reviewed_inode(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    target.write_bytes(b"same\n")
    target.chmod(0o600)
    snapshot = setup_config_io.read_snapshot(target)
    transaction = setup_config_transaction.ConfigTransaction(
        target,
        "same\n",
        snapshot,
        setup_config_io.apply_config,
    )
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"foreign\n")
    os.replace(replacement, target)

    assert transaction.recover_mutation() is None
    assert transaction.unchanged() is False


def test_apply_rejects_a_forged_success_without_published_config(tmp_path: Path):
    runner, _calls = _runner()

    def forged(path, text, *, expected, _transaction=None):
        return setup_config_io.ConfigMutation(
            path,
            True,
            expected,
            hashlib.sha256(text.encode()).hexdigest(),
            None,
            (1, 2),
            True,
        )

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, apply_config=forged),
    )

    assert outcome.status == "partial"
    assert outcome.failure == "apply_failed"
    assert outcome.applied is True
    assert not (tmp_path / "cluster.toml").exists()


def test_custom_config_publisher_cancellation_recovers_and_rolls_back(tmp_path: Path):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    written: list[dict[str, object]] = []

    def cancelled(path, text, *, expected, _transaction):
        setup_config_io.apply_config(
            path,
            text,
            expected=expected,
            _transaction=_transaction,
        )
        raise interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True),
            ops=_ops(runner, apply_config=cancelled, written=written),
        )

    assert raised.value is interrupt
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert written[0]["status"] == "failed"
    assert any(step["name"] == "interrupted" for step in written[0]["steps"])


def test_config_mutation_constructor_cancellation_is_recovered_by_intent(tmp_path: Path, monkeypatch):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    written: list[dict[str, object]] = []

    def cancelled_record(*_args, **_kwargs):
        raise interrupt

    monkeypatch.setattr(setup_config_io, "ConfigMutation", cancelled_record)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True),
            ops=_ops(runner, written=written),
        )

    assert raised.value is interrupt
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1


def test_atomic_apply_restores_prior_bytes_when_cancelled_after_publish(tmp_path: Path, monkeypatch):
    target = tmp_path / "cluster.toml"
    target.write_text("operator config\n", encoding="utf-8")
    target.chmod(0o640)
    snapshot = setup_config_io.read_snapshot(target)
    interrupt = KeyboardInterrupt()
    real_fsync = setup_config_io._fsync_directory
    calls = 0

    def interrupt_publication(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise interrupt
        real_fsync(path)

    monkeypatch.setattr(setup_config_io, "_fsync_directory", interrupt_publication)

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_config_io.apply_config(target, "planned config\n", expected=snapshot)

    assert raised.value is interrupt
    assert target.read_bytes() == snapshot.content
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_apply_preserves_primary_when_temp_cleanup_is_interrupted(tmp_path: Path, monkeypatch):
    target = tmp_path / "cluster.toml"
    snapshot = setup_config_io.read_snapshot(target)
    primary = KeyboardInterrupt()
    secondary = SystemExit(4)
    real_unlink = Path.unlink

    class Transaction:
        def note_prepared(self, _identity, _backup):
            raise primary

    def interrupted_unlink(path, *args, **kwargs):
        if ".tmp-" in path.name:
            raise secondary
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted_unlink)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_config_io.apply_config(
            target,
            "planned\n",
            expected=snapshot,
            _transaction=Transaction(),
        )

    assert raised.value is primary
    assert not target.exists()


def test_exclusive_write_fstat_cancellation_closes_and_removes_created_inode(tmp_path: Path, monkeypatch):
    target = tmp_path / "exclusive"
    primary = KeyboardInterrupt()
    real_fstat = setup_config_io.os.fstat
    descriptors: list[int] = []

    def interrupted_fstat(descriptor):
        descriptors.append(descriptor)
        if len(descriptors) == 1:
            raise primary
        return real_fstat(descriptor)

    monkeypatch.setattr(setup_config_io.os, "fstat", interrupted_fstat)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_config_io._write_exclusive(target, b"planned\n", 0o600)

    assert raised.value is primary
    assert not target.exists()
    monkeypatch.setattr(setup_config_io.os, "fstat", real_fstat)
    with pytest.raises(OSError):
        real_fstat(descriptors[0])


def test_private_roundtrip_cancellation_closes_and_removes_temp(tmp_path: Path, monkeypatch):
    primary = KeyboardInterrupt()

    def interrupted_fchmod(_descriptor, _mode):
        raise primary

    monkeypatch.setattr(setup_config_io.os, "fchmod", interrupted_fchmod)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_config_io.private_roundtrip("[cluster]\n", temp_dir=tmp_path)

    assert raised.value is primary
    assert list(tmp_path.iterdir()) == []


def test_setup_writes_a_folder_named_with_any_character(tmp_path: Path):
    shared, own = "/srv/\N{ARTIST PALETTE} \"Comfy\" \\ UI", "/srv/Bilder-\N{SNOWMAN}\N{ARTIST PALETTE}"
    runner, _calls = _runner()
    hosts = (setup_command.CandidateHost("spark-a", "198.51.100.40", ssh_user="oper.ator", comfy_dir=own),)
    outcome = setup_command.run_setup(
        _request(tmp_path, hosts=hosts, comfy_dir=shared, apply=True, assume_yes=True), ops=_ops(runner))
    assert outcome.status == "succeeded", outcome.failure
    written = tomllib.loads((tmp_path / "cluster.toml").read_text(encoding="utf-8"))
    assert written["cluster"]["comfy_dir"] == shared
    assert (written["hosts"][0]["comfy_dir"], written["hosts"][0]["ssh_user"]) == (own, "oper.ator")


def test_apply_rolls_back_if_post_publish_strict_load_changes_meaning(tmp_path: Path):
    runner, _calls = _runner()
    calls = 0

    def roundtrip(text):
        nonlocal calls
        calls += 1
        parsed = setup_config_io.private_roundtrip(text)
        return replace(parsed, auto_heal=not parsed.auto_heal) if calls == 3 else parsed

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, roundtrip=roundtrip),
    )

    assert calls == 3
    assert outcome.status == "failed"
    assert outcome.failure == "apply_failed"
    assert not (tmp_path / "cluster.toml").exists()


def test_rollback_refuses_a_same_byte_replacement_from_another_writer(tmp_path: Path):
    target = tmp_path / "cluster.toml"
    snapshot = setup_config_io.read_snapshot(target)
    mutation = setup_config_io.apply_config(target, "planned\n", expected=snapshot)
    replacement = tmp_path / "replacement"
    replacement.write_text("planned\n")
    os.replace(replacement, target)

    assert setup_config_io.rollback_config(mutation) is False
    assert target.read_text() == "planned\n"


def test_worker_start_requires_install_in_the_same_transaction(tmp_path: Path):
    with pytest.raises(ValueError, match="same setup transaction"):
        _request(tmp_path, start_workers=True)

    assert _request(tmp_path, install_service=True).start_workers is False


@pytest.mark.parametrize(
    "field",
    ["apply", "assume_yes", "install_service", "start_workers", "verify", "privileged_process_inspection"],
)
def test_backend_request_rejects_truthy_non_boolean_authority(tmp_path: Path, field: str):
    with pytest.raises(ValueError, match="booleans"):
        replace(_request(tmp_path), **{field: "/secret/authority"})


@pytest.mark.parametrize("start", [False, True])
def test_service_transaction_receives_exact_opt_in_authority(tmp_path: Path, start: bool):
    runner, _calls = _runner()
    seen: list[tuple[bool, bool, bool]] = []

    def execute(request):
        seen.append((request.install_service, request.start_service, request.privileged_process_inspection))
        return _successful_services(request)

    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=start,
            privileged_process_inspection=True,
        ),
        ops=_ops(runner, execute_services=execute),
    )

    assert outcome.status == "succeeded"
    assert outcome.services_changed is True
    assert seen == [(True, start, True)]
    assert (tmp_path / "cluster.toml").exists()


def test_reviewed_plan_refuses_changed_process_inspection_selection_without_reprobe(tmp_path: Path):
    runner, calls = _runner()
    ops = _ops(runner)
    preview = _request(tmp_path)
    plan = setup_command.build_setup_plan(preview, ops=ops)

    with pytest.raises(ValueError, match="does not match"):
        setup_command.run_setup(
            replace(preview, apply=True, assume_yes=True, privileged_process_inspection=True),
            ops=ops,
            plan=plan,
        )

    assert len(calls) == 1
    assert not (tmp_path / "cluster.toml").exists()


def test_plan_and_receipt_record_process_inspection_selection(tmp_path: Path):
    runner, _calls = _runner()
    outcome = setup_command.run_setup(
        _request(tmp_path, privileged_process_inspection=True),
        ops=_ops(runner),
    )

    assert outcome.plan.as_dict()["privileged_process_inspection"] is True
    config_plan = next(step for step in outcome.receipt["steps"] if step["name"] == "config_plan")
    assert any(note.startswith("Privileged process inspection: requested") for note in config_plan["notes"])


def test_service_safety_transaction_precedes_config_publication(tmp_path: Path) -> None:
    runner, _calls = _runner()
    target = tmp_path / "cluster.toml"
    events: list[str] = []

    def execute(request):
        assert not target.exists()
        events.append("service")
        return _successful_services(request)

    def publish(path, text, *, expected, _transaction=None):
        assert events == ["service"]
        events.append("config")
        return setup_config_io.apply_config(path, text, expected=expected, _transaction=_transaction)

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, install_service=True),
        ops=_ops(runner, execute_services=execute, apply_config=publish),
    )

    assert outcome.status == "succeeded"
    assert events == ["service", "config"]
    assert target.exists()


@pytest.mark.parametrize(
    ("payload", "changes", "blocker"),
    [
        (
            _payload(service_active=True),
            {"install_service": True, "start_workers": True},
            "host_1_worker_state_not_owned",
        ),
        (
            _payload(service_installed=True),
            {"install_service": True, "start_workers": True},
            "host_1_service_not_owned",
        ),
        (
            _payload(service_installed=None),
            {"install_service": True, "start_workers": True},
            "host_1_service_not_owned",
        ),
        (
            _payload(service_active=None),
            {"install_service": True, "start_workers": True},
            "host_1_worker_state_not_owned",
        ),
    ],
)
def test_setup_never_mutates_preexisting_service_state(
    tmp_path: Path, payload: dict[str, object], changes: dict[str, bool], blocker: str
):
    runner, _calls = _runner([payload])
    mutations: list[str] = []
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, **changes),
        ops=_ops(
            runner,
            execute_services=lambda _request: mutations.append("service") or None,
        ),
    )
    assert blocker in outcome.plan.blockers
    assert outcome.failure == "readiness_blocked"
    assert mutations == []


def test_apply_requires_explicit_trusted_fabric_acknowledgement(tmp_path: Path):
    runner, _calls = _runner()
    outcome = setup_command.run_setup(
        _request(tmp_path, transport_security="", apply=True, assume_yes=True),
        ops=_ops(runner),
    )
    assert "trusted_fabric_not_acknowledged" in outcome.plan.blockers
    assert outcome.failure == "readiness_blocked"
    assert not (tmp_path / "cluster.toml").exists()


def test_failed_service_transaction_with_exact_cleanup_rolls_back_config(tmp_path: Path):
    runner, _calls = _runner()
    calls: list[str] = []

    def fail(request):
        calls.append("execute")
        return _service_result(
            request,
            certainty=setup_services.ServiceCertainty.FAILED,
            code="activation_failed",
            changed=True,
            compensated=True,
        )

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True),
        ops=_ops(runner, execute_services=fail),
    )

    assert outcome.status == "failed"
    assert outcome.failure == "service_activation_failed"
    assert calls == ["execute"]
    assert not (tmp_path / "cluster.toml").exists()
    assert "No service change remains, and the config was not published" in json.dumps(outcome.receipt)
    service_step = next(step for step in outcome.receipt["steps"] if step["name"] == "service_transaction")
    assert service_step["status"] == "failed"
    assert service_step["counts"] == {
        "activated": 0,
        "cleaned": 1,
        "compensated": 1,
        "failed": 1,
        "hosts": 1,
        "staged": 1,
        "unknown": 0,
    }
    compensation_step = next(
        step for step in outcome.receipt["steps"] if step["name"] == "setup_compensation"
    )
    assert compensation_step["counts"] == {"config_unchanged": 1, "service_compensated": 1}
    assert any(step["name"] == "service_activation_failed" for step in outcome.receipt["steps"])


def test_unconfirmed_worker_compensation_never_publishes_config_and_reports_partial(tmp_path: Path):
    runner, _calls = _runner()

    def fail(request):
        return _service_result(
            request,
            certainty=setup_services.ServiceCertainty.UNKNOWN,
            code="activation_unknown",
            changed=True,
            compensated=False,
        )

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True),
        ops=_ops(runner, execute_services=fail),
    )

    assert outcome.status == "partial"
    assert outcome.failure == "service_activation_unknown"
    assert outcome.applied is False
    assert not (tmp_path / "cluster.toml").exists()


def test_ambiguous_worker_start_exception_is_not_compensated_as_owned(tmp_path: Path):
    runner, _calls = _runner()
    calls: list[str] = []

    def ambiguous_start(_request):
        calls.append("execute")
        raise RuntimeError("secret remote state")

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True),
        ops=_ops(runner, execute_services=ambiguous_start),
    )

    assert outcome.status == "partial"
    assert outcome.failure == "apply_failed"
    assert calls == ["execute"]
    assert not (tmp_path / "cluster.toml").exists()
    assert "secret remote state" not in json.dumps(outcome.as_dict())


def test_unsettled_service_cancellation_is_resettled_before_exact_reraise(tmp_path: Path) -> None:
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    calls: list[str] = []

    def cancelled(request):
        calls.append("execute")
        return _service_result(
            request,
            certainty=setup_services.ServiceCertainty.UNKNOWN,
            code="interrupted",
            changed=True,
            compensated=False,
            interruption=interrupt,
        )

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True),
            ops=_ops(
                runner,
                execute_services=cancelled,
                compensate_services=lambda request, result: (
                    calls.append("compensate") or _compensated_services(request, result)
                ),
            ),
        )

    assert raised.value is interrupt
    assert calls == ["execute", "compensate"]
    assert not (tmp_path / "cluster.toml").exists()


def test_service_cancellation_is_settled_receipted_and_re_raised_by_identity(tmp_path: Path):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    written: list[dict[str, object]] = []

    def cancelled(request):
        return _service_result(
            request,
            certainty=setup_services.ServiceCertainty.FAILED,
            code="interrupted",
            changed=True,
            compensated=True,
            interruption=interrupt,
        )

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True),
            ops=_ops(runner, execute_services=cancelled, written=written),
        )

    assert raised.value is interrupt
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert written[0]["status"] == "failed"
    assert any(step["name"] == "interrupted" for step in written[0]["steps"])


def test_cancellation_after_owned_start_compensates_before_re_raise(tmp_path: Path):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    calls: list[str] = []
    written: list[dict[str, object]] = []

    def doctor(_config):
        calls.append("doctor")
        raise interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(
                tmp_path,
                apply=True,
                assume_yes=True,
                install_service=True,
                start_workers=True,
                verify=True,
            ),
            ops=_ops(
                runner,
                execute_services=lambda request: calls.append("service") or _successful_services(request),
                compensate_services=lambda request, result: (
                    calls.append("compensate") or _compensated_services(request, result)
                ),
                run_doctor=doctor,
                written=written,
            ),
        )

    assert raised.value is interrupt
    assert calls == ["service", "doctor", "compensate"]
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert written[0]["status"] == "failed"
    steps = {step["name"]: step for step in written[0]["steps"]}
    assert steps["doctor_verify"]["status"] == "unknown"
    assert steps["doctor_verify"]["counts"] == {"attempted": 1, "passed": 0}
    assert steps["cluster_smoke"]["status"] == "planned"
    assert steps["cluster_smoke"]["counts"]["attempted"] == 0


def test_post_compensation_cancellation_rolls_back_config_and_preserves_identity(tmp_path: Path) -> None:
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    calls: list[str] = []

    def interrupted_compensation(request, _result):
        calls.append("compensate")
        return _service_result(
            request,
            certainty=setup_services.ServiceCertainty.FAILED,
            code="interrupted",
            changed=True,
            compensated=True,
            interruption=interrupt,
        )

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(
                tmp_path,
                apply=True,
                assume_yes=True,
                install_service=True,
                start_workers=True,
                verify=True,
            ),
            ops=_ops(
                runner,
                execute_services=lambda request: calls.append("service") or _successful_services(request),
                compensate_services=interrupted_compensation,
                run_doctor=lambda _config: calls.append("doctor") or False,
            ),
        )

    assert raised.value is interrupt
    assert calls == ["service", "doctor", "compensate"]
    assert not (tmp_path / "cluster.toml").exists()


def test_verification_receipt_error_does_not_replace_primary_cancellation(tmp_path: Path):
    class Builder:
        def __init__(self, *args, **kwargs):
            self.inner = operator_receipt.OperatorReceiptBuilder(*args, **kwargs)

        def add_step(self, name, status, **kwargs):
            if name == "doctor_verify":
                raise RuntimeError("/secret/receipt")
            self.inner.add_step(name, status, **kwargs)

        def finish(self, status, **kwargs):
            return self.inner.finish(status, **kwargs)

    runner, _calls = _runner()
    primary = KeyboardInterrupt()
    written: list[dict[str, object]] = []

    def cancelled_doctor(_config):
        raise primary

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(
                tmp_path,
                apply=True,
                assume_yes=True,
                install_service=True,
                start_workers=True,
                verify=True,
            ),
            ops=_ops(
                runner,
                receipt_builder=Builder,
                run_doctor=cancelled_doctor,
                written=written,
            ),
        )

    assert raised.value is primary
    assert not (tmp_path / "cluster.toml").exists()
    assert any(step["name"] == "verification_evidence_unavailable" for step in written[0]["steps"])
    assert "/secret" not in json.dumps(written[0])


def test_settlement_receipt_cancellation_does_not_replace_primary_cancellation(tmp_path: Path):
    secondary = SystemExit(9)

    class Builder:
        def __init__(self, *args, **kwargs):
            self.inner = operator_receipt.OperatorReceiptBuilder(*args, **kwargs)

        def add_step(self, name, status, **kwargs):
            if name == "setup_compensation":
                raise secondary
            self.inner.add_step(name, status, **kwargs)

        def finish(self, status, **kwargs):
            return self.inner.finish(status, **kwargs)

    runner, _calls = _runner()
    primary = KeyboardInterrupt()
    written: list[dict[str, object]] = []

    def cancelled_doctor(_config):
        raise primary

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(
                tmp_path,
                apply=True,
                assume_yes=True,
                install_service=True,
                start_workers=True,
                verify=True,
            ),
            ops=_ops(
                runner,
                receipt_builder=Builder,
                run_doctor=cancelled_doctor,
                written=written,
            ),
        )

    assert raised.value is primary
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert any(step["name"] == "receipt_recovery" for step in written[0]["steps"])


def test_receipt_publication_cancellation_recovers_receipt_then_re_raises(tmp_path: Path):
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    calls: list[str] = []
    written: list[dict[str, object]] = []
    rolled_back: list[bool] = []

    def writer(receipt, _path=None):
        calls.append("receipt")
        if len(calls) == 2:
            raise interrupt
        written.append(dict(receipt))
        return Path("/not/exposed/receipt.json")

    def rollback(mutation):
        result = setup_config_io.rollback_config(mutation)
        rolled_back.append(result)
        return result

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True),
            ops=_ops(
                runner,
                execute_services=lambda request: calls.append("service") or _successful_services(request),
                compensate_services=lambda request, result: (
                    calls.append("compensate") or _compensated_services(request, result)
                ),
                write_receipt=writer,
                rollback_config=rollback,
            ),
        )

    assert raised.value is interrupt
    assert calls == ["service", "receipt", "compensate", "receipt"]
    assert rolled_back == [True]
    assert not (tmp_path / "cluster.toml").exists()
    assert len(written) == 1
    assert written[0]["status"] == "partial"
    assert any(step["name"] == "receipt_recovery" for step in written[0]["steps"])


@pytest.mark.parametrize("presses", [1, 2])
def test_ctrl_c_in_the_receipt_of_a_finished_setup_takes_services_and_config_back(tmp_path: Path, presses: int):
    """docs/INSTALL.md: the verified setup is undone, and a second Ctrl-C leaves that without a receipt."""
    runner, _calls = _runner()
    config = tmp_path / "cluster.toml"
    earlier = b'[cluster]\nclient_bind = "tcp://198.51.100.40:0"\n'
    config.write_bytes(earlier)
    config.chmod(0o600)
    calls: list[str] = []
    written: list[dict[str, object]] = []

    def writer(receipt, _path=None):
        calls.append("receipt")
        if calls.count("receipt") == 1:
            assert receipt["status"] == "succeeded" and config.read_bytes() != earlier
        if calls.count("receipt") <= presses:
            raise KeyboardInterrupt
        written.append(dict(receipt))
        return Path("/not/exposed/receipt.json")

    smoke = {"result": "PASS", "world": 1, "status_rank_coverage": 1, "source_manifest_sha256": "d" * 64,
             "source_rank_coverage": 1, "teardown_confirmed": True}
    with pytest.raises(KeyboardInterrupt):
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True, verify=True),
            ops=_ops(
                runner,
                execute_services=lambda request: calls.append("service") or _successful_services(request),
                compensate_services=lambda request, result: (
                    calls.append("compensate") or _compensated_services(request, result)
                ),
                run_smoke=lambda _path, _comfy: SimpleNamespace(as_dict=lambda: smoke),
                run_doctor=lambda _config: True,
                write_receipt=writer,
            ),
        )

    assert calls == ["service", "receipt", "compensate", "receipt"]
    assert config.read_bytes() == earlier
    assert [receipt["status"] for receipt in written] == (["partial"] if presses == 1 else [])


def test_cancellation_after_success_receipt_link_rolls_back_and_replaces_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, _calls = _runner()
    receipt_path = tmp_path / "setup-receipt.json"
    interrupt = KeyboardInterrupt()
    real_link = operator_receipt.os.link
    receipt_links = 0

    def interrupted_first_receipt_link(*args, **kwargs):
        nonlocal receipt_links
        real_link(*args, **kwargs)
        if kwargs.get("src_dir_fd") is not None:
            receipt_links += 1
            if receipt_links == 1:
                raise interrupt

    monkeypatch.setattr(operator_receipt.os, "link", interrupted_first_receipt_link)
    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, receipt_path=receipt_path),
            ops=_ops(runner, write_receipt=operator_receipt.write_receipt),
        )

    assert raised.value is interrupt
    assert not (tmp_path / "cluster.toml").exists()
    payload = json.loads(receipt_path.read_text(encoding="ascii"))
    assert payload["status"] == "partial"
    assert any(step["name"] == "setup_compensation" for step in payload["steps"])


def test_artifact_or_dirty_source_mismatch_blocks_before_any_mutation(tmp_path: Path):
    dirty = _payload(dirty=True)
    dirty["artifacts"] = [{"ordinal": 1, "exists": True, "regular": True, "size": 1, "sha256": "a" * 64}]
    runner, _calls = _runner([dirty])
    started: list[bool] = []
    request = _request(
        tmp_path,
        artifacts=("models/a.safetensors",),
        apply=True,
        assume_yes=True,
        install_service=True,
        start_workers=True,
    )

    outcome = setup_command.run_setup(
        request,
        ops=_ops(runner, execute_services=lambda _request: started.append(True) or None),
    )

    assert outcome.status == "failed"
    assert "host_1_comfy_dirty" in outcome.plan.blockers
    assert started == []
    assert not (tmp_path / "cluster.toml").exists()


@pytest.mark.parametrize(
    ("payloads", "changes", "blocker"),
    [
        ([_payload()], {"verify": True}, "verify_requires_worker_start"),
        (
            [_payload(service_active=None)],
            {"verify": True, "install_service": True, "start_workers": True},
            "host_1_worker_state_not_owned",
        ),
        (
            [_payload(service_active=False), _payload(service_active=True)],
            {
                "hosts": (
                    setup_command.CandidateHost("secret-a", "198.51.100.40"),
                    setup_command.CandidateHost("secret-b", "198.51.100.41"),
                ),
                "verify": True,
                "install_service": True,
                "start_workers": True,
            },
            "host_2_worker_state_not_owned",
        ),
    ],
)
def test_verify_refuses_without_owned_explicit_start_authority(
    tmp_path: Path,
    payloads: list[dict[str, object]],
    changes: dict[str, object],
    blocker: str,
):
    runner, _calls = _runner(payloads)
    events: list[str] = []
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, **changes),
        ops=_ops(
            runner,
            execute_services=lambda _request: events.append("service") or None,
            run_doctor=lambda _config: events.append("doctor") or True,
            run_smoke=lambda _path, _comfy: events.append("smoke") or True,
        ),
    )

    assert blocker in outcome.plan.blockers
    assert outcome.failure == "readiness_blocked"
    assert events == []
    assert not (tmp_path / "cluster.toml").exists()


def test_verify_runs_doctor_then_smoke_and_compensates_on_smoke_failure(tmp_path: Path):
    runner, _calls = _runner()
    calls: list[str] = []

    def smoke(path, comfy_dir):
        assert path == tmp_path / "cluster.toml"
        assert comfy_dir == ""
        calls.append("smoke")
        return {"result": "FAIL", "error": "sample_failed"}

    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=True,
            verify=True,
        ),
        ops=_ops(
            runner,
            execute_services=lambda request: calls.append("service") or _successful_services(request),
            compensate_services=lambda request, result: (
                calls.append("compensate") or _compensated_services(request, result)
            ),
            run_smoke=smoke,
            run_doctor=lambda _config: calls.append("doctor") or True,
        ),
    )

    assert calls == ["service", "doctor", "smoke", "compensate"]
    assert outcome.failure == "verification_failed"
    assert outcome.status == "failed"
    assert not (tmp_path / "cluster.toml").exists()
    assert not hasattr(setup_command.SetupOps, "hosts_shutdown")
    verify_steps = [
        step["name"] for step in outcome.receipt["steps"] if step["name"] in {"doctor_verify", "cluster_smoke"}
    ]
    assert verify_steps == [
        "doctor_verify",
        "cluster_smoke",
    ]


def test_typed_smoke_failure_is_sanitized_negative_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failure = cluster_smoke.ClusterSmokeError("status_failed")

    def fail(_path: Path, *, comfy_dir: str | None) -> object:
        assert comfy_dir is None
        raise failure

    monkeypatch.setattr(cluster_smoke, "run_cluster_smoke", fail)

    assert setup_verification.run_setup_smoke(tmp_path / "cluster.toml", "") == {
        "result": "FAIL",
        "error": "status_failed",
    }


def _smoke_pass(world: int, /, **changes) -> dict[str, object]:
    """Complete PASS evidence of a smoke over this many ranks, from the source setup reviewed."""
    return {"result": "PASS", "world": world, "status_rank_coverage": world, "source_rank_coverage": world,
            "source_manifest_sha256": "d" * 64, "teardown_confirmed": True, **changes}


@pytest.mark.parametrize(
    ("changes", "smoke_ok"),
    [
        ({}, True),
        ({"world": 1, "status_rank_coverage": 1, "source_rank_coverage": 1}, False),
        ({"status_rank_coverage": 1}, False),
        ({"source_rank_coverage": 1}, False),
        ({"source_manifest_sha256": "e" * 64}, False),
        ({"teardown_confirmed": False}, None),
    ],
    ids=["complete", "world", "status-ranks", "source-ranks", "source", "teardown"],
)
def test_each_check_of_complete_smoke_evidence_decides(changes: dict[str, object], smoke_ok: bool | None):
    """The evidence is whole each time, so only the named check can turn the verdict; an
    unconfirmed teardown is no failure but an unknown one, which leaves the Workers up."""
    verified = setup_verification.verify_setup(
        SimpleNamespace(world_size=2), Path("cluster.toml"), "", "d" * 64,
        doctor=lambda _config: True, smoke=lambda _path, _comfy: _smoke_pass(2, **changes))

    assert verified.smoke_ok is smoke_ok
    assert verified.unknown is (smoke_ok is None)


@pytest.mark.parametrize("code", sorted(cluster_smoke.CLEANUP_CODES))
def test_every_cleanup_the_smoke_could_not_confirm_is_unknown(code: str) -> None:
    """Setup rolls back on a definite failure, and after such a code the smoke's own actors may still run."""
    verified = setup_verification.verify_setup(
        SimpleNamespace(world_size=2), Path("cluster.toml"), "", "d" * 64,
        doctor=lambda _config: True, smoke=lambda _path, _comfy: {"result": "FAIL", "error": code})

    assert verified.smoke_ok is None and verified.unknown


@pytest.mark.parametrize(
    "smoke_result",
    [
        OSError("/secret/transport"),
        _smoke_pass(1, teardown_confirmed=False),
        {"result": "FAIL", "error": "cleanup_not_confirmed"},
    ],
)
def test_unknown_smoke_evidence_retains_config_and_worker_service(
    tmp_path: Path, smoke_result: object
) -> None:
    runner, _calls = _runner()
    calls: list[str] = []

    def smoke(_path, _comfy):
        calls.append("smoke")
        if isinstance(smoke_result, BaseException):
            raise smoke_result
        return smoke_result

    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=True,
            verify=True,
        ),
        ops=_ops(
            runner,
            execute_services=lambda request: calls.append("service") or _successful_services(request),
            compensate_services=lambda request, result: (
                calls.append("compensate") or _compensated_services(request, result)
            ),
            run_doctor=lambda _config: calls.append("doctor") or True,
            run_smoke=smoke,
        ),
    )

    assert calls == ["service", "doctor", "smoke"]
    assert outcome.status == "partial"
    assert outcome.failure == "verification_unknown"
    assert (tmp_path / "cluster.toml").exists()
    smoke_step = next(step for step in outcome.receipt["steps"] if step["name"] == "cluster_smoke")
    assert smoke_step["status"] == "unknown"
    assert "/secret" not in json.dumps(outcome.as_dict())


def test_exact_failed_doctor_never_enters_cluster_smoke(tmp_path: Path):
    runner, _calls = _runner()
    calls: list[str] = []
    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=True,
            verify=True,
        ),
        ops=_ops(
            runner,
            execute_services=lambda request: calls.append("service") or _successful_services(request),
            compensate_services=lambda request, result: (
                calls.append("compensate") or _compensated_services(request, result)
            ),
            run_doctor=lambda _config: calls.append("doctor") or False,
            run_smoke=lambda _path, _comfy: calls.append("smoke") or True,
        ),
    )

    assert calls == ["service", "doctor", "compensate"]
    assert outcome.status == "failed"
    smoke_step = next(step for step in outcome.receipt["steps"] if step["name"] == "cluster_smoke")
    assert smoke_step["counts"]["attempted"] == 0
    assert smoke_step["counts"]["passed"] == 0
    assert "/secret" not in json.dumps(outcome.as_dict())


@pytest.mark.parametrize("doctor_result", ["/secret/doctor/result", OSError("/secret/transport")])
def test_malformed_or_exceptional_doctor_is_unknown_without_rollback(
    tmp_path: Path, doctor_result: object
) -> None:
    runner, _calls = _runner()
    calls: list[str] = []

    def doctor(_config):
        calls.append("doctor")
        if isinstance(doctor_result, BaseException):
            raise doctor_result
        return doctor_result

    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=True,
            verify=True,
        ),
        ops=_ops(
            runner,
            execute_services=lambda request: calls.append("service") or _successful_services(request),
            compensate_services=lambda request, result: (
                calls.append("compensate") or _compensated_services(request, result)
            ),
            run_doctor=doctor,
            run_smoke=lambda _path, _comfy: calls.append("smoke") or True,
        ),
    )

    assert calls == ["service", "doctor"]
    assert outcome.status == "partial"
    assert outcome.failure == "verification_unknown"
    assert (tmp_path / "cluster.toml").exists()
    steps = {step["name"]: step for step in outcome.receipt["steps"]}
    assert steps["doctor_verify"]["status"] == "unknown"
    assert steps["cluster_smoke"]["status"] == "planned"
    assert "/secret" not in json.dumps(outcome.as_dict())


def test_a_doctor_probe_without_an_answer_keeps_the_setup_and_names_the_probe(tmp_path: Path, monkeypatch) -> None:
    """The doctor that exits 75: nothing failed, so the services just started stay and the outcome is not verified."""
    from dgx_monarch.cli import doctor, probe_certainty

    runner, _calls = _runner()
    calls: list[str] = []
    rows = [
        doctor._row("OK", "torch CUDA", "fine"),
        doctor._row("WARN", "secret-spark env", "unobserved: ssh timed out", probe_certainty.UNOBSERVED, critical=True),
    ]
    monkeypatch.setattr(doctor, "_doctor_rows", lambda _config: rows)
    assert doctor.doctor_exit(None) == probe_certainty.UNKNOWN_EXIT == 75
    request = _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True, verify=True)
    outcome = setup_command.run_setup(
        request,
        ops=_ops(
            runner,
            execute_services=lambda request: calls.append("service") or _successful_services(request),
            compensate_services=lambda request, result: (
                calls.append("compensate") or _compensated_services(request, result)
            ),
            run_doctor=setup_command.SetupOps().run_doctor,
            run_smoke=lambda _path, _comfy: calls.append("smoke") or True,
        ),
    )

    assert calls == ["service"]
    assert (outcome.status, outcome.failure, outcome.verified) == ("partial", "verification_unknown", False)
    assert (tmp_path / "cluster.toml").exists()
    assert outcome.unanswered == ("host 1 env",) and outcome.as_dict()["unanswered"] == ["host 1 env"]
    notes = " ".join(outcome.receipt["notes"])
    assert "no answer to: host 1 env" in notes and "Run dgxm doctor" in notes
    assert "secret-spark" not in json.dumps(outcome.as_dict())
    steps = {step["name"]: step for step in outcome.receipt["steps"]}
    assert (steps["doctor_verify"]["status"], steps["cluster_smoke"]["status"]) == ("unknown", "planned")

    rows.append(doctor._row("FAIL", "secret-spark worker service", "not installed"))
    calls.clear()
    (tmp_path / "cluster.toml").unlink()
    failed = setup_command.run_setup(
        request,
        ops=_ops(
            runner,
            execute_services=lambda request: calls.append("service") or _successful_services(request),
            compensate_services=lambda request, result: (
                calls.append("compensate") or _compensated_services(request, result)
            ),
            run_doctor=setup_command.SetupOps().run_doctor,
        ),
    )
    assert calls == ["service", "compensate"] and failed.failure == "verification_failed"


def test_successful_verify_accepts_typed_smoke_result_and_sanitizes_receipt(tmp_path: Path):
    class Result:
        def as_dict(self):
            return {
                "result": "PASS",
                "world": 1,
                "status_rank_coverage": 1,
                "source_manifest_sha256": "d" * 64,
                "source_rank_coverage": 1,
                "teardown_confirmed": True,
            }

    runner, _calls = _runner()
    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=True,
            verify=True,
        ),
        ops=_ops(
            runner,
            run_smoke=lambda _path, _comfy: Result(),
            run_doctor=lambda _config: True,
        ),
    )

    assert outcome.status == "succeeded"
    assert outcome.verified is True
    encoded = json.dumps(outcome.receipt, sort_keys=True)
    for secret in ("secret-spark", "198.51.100.40", str(tmp_path)):
        assert secret not in encoded


def test_smoke_evidence_requires_literal_strings_not_equality_overloads(tmp_path: Path):
    class Hostile:
        def __eq__(self, _other):
            return True

        def __repr__(self):
            return "/secret/evidence"

    runner, _calls = _runner()
    outcome = setup_command.run_setup(
        _request(
            tmp_path,
            apply=True,
            assume_yes=True,
            install_service=True,
            start_workers=True,
            verify=True,
        ),
        ops=_ops(
            runner,
            run_doctor=lambda _config: True,
            run_smoke=lambda _path, _comfy: {
                "result": Hostile(),
                "world": 1,
                "status_rank_coverage": 1,
                "source_manifest_sha256": Hostile(),
                "source_rank_coverage": 1,
                "teardown_confirmed": True,
            },
        ),
    )

    assert outcome.status == "partial"
    assert outcome.failure == "verification_unknown"
    assert (tmp_path / "cluster.toml").exists()
    assert "/secret" not in json.dumps(outcome.as_dict())


def test_unknown_verification_receipt_cancellation_never_authorizes_rollback(tmp_path: Path) -> None:
    runner, _calls = _runner()
    interrupt = KeyboardInterrupt()
    calls: list[str] = []

    def writer(_receipt, _path=None):
        calls.append("receipt")
        raise interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        setup_command.run_setup(
            _request(
                tmp_path,
                apply=True,
                assume_yes=True,
                install_service=True,
                start_workers=True,
                verify=True,
            ),
            ops=_ops(
                runner,
                execute_services=lambda request: calls.append("service") or _successful_services(request),
                compensate_services=lambda request, result: (
                    calls.append("compensate") or _compensated_services(request, result)
                ),
                run_doctor=lambda _config: OSError("malformed"),
                write_receipt=writer,
            ),
        )

    assert raised.value is interrupt
    assert "compensate" not in calls
    assert (tmp_path / "cluster.toml").exists()


def test_required_receipt_publication_failure_is_a_partial_outcome(tmp_path: Path):
    runner, _calls = _runner()

    def fail_receipt(_receipt, _path=None):
        raise OSError("state directory unavailable")

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, write_receipt=fail_receipt),
    )

    assert outcome.status == "partial"
    assert outcome.failure == "receipt_write_failed"
    assert outcome.receipt_written is False
    assert (tmp_path / "cluster.toml").exists()


def test_a_receipt_whose_folder_close_failed_reads_as_maybe_written(tmp_path: Path, monkeypatch):
    """Published before its folder's close failed, the receipt may be on disk: neither written nor absent."""
    runner, _calls = _runner()
    target = tmp_path / "receipts" / "setup.json"
    real_close = os.close
    failed = {"close": False}

    def failing_close(fd: int) -> None:
        if not failed["close"] and target.exists() and os.path.samefile(f"/proc/self/fd/{fd}", target.parent):
            failed["close"] = True
            real_close(fd)
            raise OSError(5, "simulated close EIO")
        real_close(fd)

    monkeypatch.setattr(operator_receipt.os, "close", failing_close)
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True),
        ops=_ops(runner, write_receipt=lambda receipt, _path=None: operator_receipt.write_receipt(receipt, target)),
    )

    assert failed["close"] and target.is_file()
    assert outcome.status == "partial"
    assert outcome.failure == "receipt_write_unknown"
    assert outcome.receipt_written is None


@pytest.mark.parametrize("uncertain", [True, False], ids=["may-be-on-disk", "not-written"])
@pytest.mark.parametrize("refusal", ["readiness_blocked", "config_lock_unavailable"])
def test_a_refused_setup_says_what_is_true_of_its_receipt(tmp_path: Path, refusal: str, uncertain: bool):
    """A refused setup's result code says whether its receipt may be on disk, as a setup that succeeded does."""
    runner, _calls = _runner()
    target = tmp_path / "receipts" / "setup.json"

    def write_receipt(_receipt, _path=None):
        if uncertain:
            raise operator_receipt._uncertain_publication_error("published, but its folder's close failed", target)
        raise OSError("state directory unavailable")

    def unavailable(_path):
        raise OSError("lock")

    changes = {"transport_security": ""} if refusal == "readiness_blocked" else {}
    ops_changes = {"config_lock": unavailable} if refusal == "config_lock_unavailable" else {}
    outcome = setup_command.run_setup(_request(tmp_path, apply=True, assume_yes=True, **changes),
                                      ops=_ops(runner, write_receipt=write_receipt, **ops_changes))

    assert outcome.status == "partial"
    assert outcome.failure == f"{refusal}_receipt_write_{'unknown' if uncertain else 'failed'}"
    assert outcome.receipt_written is (None if uncertain else False)


def test_a_result_code_names_its_receipt_by_what_publication_answered():
    assert operator_receipt.receipt_failure("live_readiness_changed", True) == "live_readiness_changed"
    assert operator_receipt.receipt_failure("live_readiness_changed", False) == "live_readiness_changed_receipt_write_failed"
    assert operator_receipt.receipt_failure("live_readiness_changed", None) == "live_readiness_changed_receipt_write_unknown"


@pytest.mark.parametrize("uncertain", [True, False], ids=["unknown", "failed"])
@pytest.mark.parametrize(
    ("exit_kind", "expected_base"),
    [
        ("live_readiness_changed", "live_readiness_changed"),
        ("apply_failed", "apply_failed"),
        ("pre_config_service", "service_activation_failed"),
        ("verification_unknown", "verification_unknown"),
        ("verification_failed", "verification_failed"),
    ],
)
def test_setup_apply_receipt_exits_distinguish_unknown_from_failed(
    tmp_path: Path, exit_kind: str, expected_base: str, uncertain: bool
):
    """Every receipt publication exit in cli/setup_apply.py preserves unknown vs failed receipt status."""
    target = tmp_path / "receipts" / "setup.json"

    def write_receipt(_receipt, _path=None):
        if uncertain:
            raise operator_receipt._uncertain_publication_error("published, but folder close failed", target)
        raise OSError("state directory unavailable")

    if exit_kind == "live_readiness_changed":
        runner, _calls = _runner([_payload(), _payload(dirty=True)])
        ops = _ops(runner, write_receipt=write_receipt)
        preview = _request(tmp_path)
        plan = setup_command.build_setup_plan(preview, ops=ops)
        outcome = setup_command.run_setup(replace(preview, apply=True, assume_yes=True), ops=ops, plan=plan)
    elif exit_kind == "apply_failed":
        runner, _calls = _runner()
        default_roundtrip = setup_command.SetupOps().roundtrip
        roundtrip_calls = 0

        def fail_apply_roundtrip(text: str):
            nonlocal roundtrip_calls
            roundtrip_calls += 1
            if roundtrip_calls >= 2:
                raise OSError("roundtrip boom")
            return default_roundtrip(text)

        preview = _request(tmp_path)
        plan = setup_command.build_setup_plan(preview, ops=_ops(runner))
        ops = _ops(runner, write_receipt=write_receipt, roundtrip=fail_apply_roundtrip)
        outcome = setup_command.run_setup(replace(preview, apply=True, assume_yes=True), ops=ops, plan=plan)
    elif exit_kind == "pre_config_service":
        runner, _calls = _runner()

        def fail_services(service_request):
            return _service_result(
                service_request,
                certainty=setup_services.ServiceCertainty.FAILED,
                code="activation_failed",
                changed=True,
                compensated=True,
            )

        ops = _ops(runner, write_receipt=write_receipt, execute_services=fail_services)
        outcome = setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True),
            ops=ops,
        )
    elif exit_kind == "verification_unknown":
        runner, _calls = _runner()
        ops = _ops(
            runner,
            write_receipt=write_receipt,
            execute_services=_successful_services,
            compensate_services=_compensated_services,
            run_doctor=lambda _config: True,
            run_smoke=lambda _path, _comfy: (_ for _ in ()).throw(OSError("smoke transport lost")),
        )
        outcome = setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True, verify=True),
            ops=ops,
        )
    else:
        runner, _calls = _runner()
        ops = _ops(
            runner,
            write_receipt=write_receipt,
            execute_services=_successful_services,
            compensate_services=_compensated_services,
            run_doctor=lambda _config: True,
            run_smoke=lambda _path, _comfy: {"result": "FAIL", "error": "sample_failed"},
        )
        outcome = setup_command.run_setup(
            _request(tmp_path, apply=True, assume_yes=True, install_service=True, start_workers=True, verify=True),
            ops=ops,
        )

    assert outcome.status == "partial"
    assert outcome.receipt_written is (None if uncertain else False)
    assert outcome.failure == f"{expected_base}_receipt_write_{'unknown' if uncertain else 'failed'}"


# A re-apply over an existing file keeps the operator's override tables
# (setup_config_carry.py, docs/CLUSTER.md#re-running-setup). The fabric block is
# the switched-fabric override a four-Spark owner reported in the forum.
_PAIR = (
    setup_command.CandidateHost("secret-spark", "198.51.100.40"),
    setup_command.CandidateHost("secret-spark-b", "198.51.100.41"),
)
_OPERATOR_FILE = """\
# hand-edited after the first setup
[cluster]
client_bind = "tcp://198.51.100.99:0"
fabric_profile = "generic-roce"
transport_security = "trusted_fabric"
python = "/old/venv/bin/python"
ssh_key = "/old/keys/id_ed25519"

[[hosts]]
name = "secret-spark"
address = "tcp://198.51.100.40:26600"

[[hosts]]
name = "secret-spark-b"
address = "tcp://198.51.100.41:26600"

[fabric.dgx-spark-pair]
# all four RoCE functions on the switch
NCCL_IB_HCA = "rocep1s0f0,roceP2p1s0f1,roceP2p1s0f0,rocep1s0f1"
NCCL_IB_TC = 104

[fabric."lab.switch"]
NCCL_DEBUG = "INFO"

[worker_args]
slab_weights = true
reserve_vram_gb = 8
disable_pinned_memory = true

[monarch.rdma]
target = "nic:mlx5_0"
host_targets = { "secret-spark-b" = "nic:mlx5_1" }
"""


def _existing(tmp_path: Path, text: str) -> Path:
    target = tmp_path / "cluster.toml"
    target.write_text(text, encoding="utf-8")
    target.chmod(0o600)
    return target


def test_reapply_keeps_operator_tables_while_setup_values_win(tmp_path: Path):
    target = _existing(tmp_path, _OPERATOR_FILE)
    before = tomllib.loads(_OPERATOR_FILE)
    runner, _calls = _runner()
    written: list[dict[str, object]] = []
    request = _request(tmp_path, hosts=_PAIR)

    plan = setup_command.build_setup_plan(request, ops=_ops(runner))
    candidate = tomllib.loads(plan.config_text)

    # Every [fabric.<name>] table, the dormant one included, keeps its values
    # and types: NCCL_IB_TC stays the integer 104.
    assert candidate["fabric"] == before["fabric"]
    assert candidate["monarch"] == before["monarch"]
    assert candidate["worker_args"] == {
        "slab_weights": False,  # the safe profile's key wins
        "reserve_vram_gb": 8,
        "disable_pinned_memory": True,
        "lora_low_rss": False,
    }
    assert type(candidate["worker_args"]["reserve_vram_gb"]) is int
    # Setup's own values win wherever it renders them.
    assert plan.config.client_bind == "tcp://198.51.100.40:0"
    assert plan.config.python_bin == "python3"
    assert plan.config.ssh_key == ""
    assert plan.config.fabric_profile == "dgx-spark-pair"
    assert plan.config.fabric_env == {
        "NCCL_IB_HCA": "rocep1s0f0,roceP2p1s0f1,roceP2p1s0f0,rocep1s0f1",
        "NCCL_IB_TC": "104",
    }
    assert plan.config.monarch.rdma.target == "nic:mlx5_0"
    assert plan.config.monarch.rdma.host_targets == (("secret-spark-b", "nic:mlx5_1"),)
    assert plan.kept_tables == (
        "worker_args",
        "fabric.dgx-spark-pair",
        'fabric."lab.switch"',
        "monarch.rdma",
        "monarch.rdma.host_targets",
    )
    assert plan.refused_tables == ()
    assert plan.blockers == ()
    assert {setup_config_carry.KEPT_WARNING, "existing_config_replacement_planned"} <= set(plan.warnings)
    public = plan.as_dict()
    assert public["kept_tables"] == list(plan.kept_tables)
    assert public["refused_tables"] == []
    for secret in ("secret-spark", "198.51.100.4", "/old/", str(tmp_path)):
        assert secret not in json.dumps(public, sort_keys=True)

    outcome = setup_command.run_setup(
        replace(request, apply=True, assume_yes=True), ops=_ops(runner, written=written), plan=plan
    )

    assert outcome.status == "succeeded"
    assert target.read_text(encoding="utf-8") == plan.config_text
    loaded = load_cluster_config(target)
    assert loaded.fabric_env == plan.config.fabric_env
    assert loaded.monarch.rdma.host_targets == (("secret-spark-b", "nic:mlx5_1"),)
    kept_steps = [step for step in written[0]["steps"] if step["name"] == "existing_config_overrides_kept"]
    assert kept_steps == [{
        "name": "existing_config_overrides_kept",
        "status": "succeeded",
        "counts": {"fabric": 2, "monarch": 2, "studio": 0, "worker_args": 1},
        "notes": [],
    }]

    # A second re-apply with the same options writes the same bytes, so the
    # config digest and the Gate context stay as they are.
    again = setup_command.build_setup_plan(request, ops=_ops(runner))
    assert again.config_text == plan.config_text
    assert again.gate_context_changes is False
    assert again.warnings == (setup_config_carry.KEPT_WARNING,)


def test_reapply_keeps_studio_and_lets_the_profile_decide_residency_keys(tmp_path: Path):
    _existing(
        tmp_path,
        "[worker_args]\nslab_weights = true\nlora_low_rss = true\nreserve_vram_gb = 6.5\n\n"
        '[studio]\ndriver = "http://127.0.0.1:8191"\nport = 8221\n',
    )
    runner, _calls = _runner()

    # The GB10 payload is a homogeneous UMA fleet, so balanced removes both
    # residency keys and the worker's model-aware defaults decide them.
    plan = setup_command.build_setup_plan(_request(tmp_path, hosts=_PAIR, profile="balanced"), ops=_ops(runner))

    assert plan.resolution.worker_args_unset == ("lora_low_rss", "slab_weights")
    assert tomllib.loads(plan.config_text)["worker_args"] == {"reserve_vram_gb": 6.5}
    assert plan.config.worker_args == {"reserve_vram_gb": 6.5}
    assert tomllib.loads(plan.config_text)["studio"] == {"driver": "http://127.0.0.1:8191", "port": 8221}
    assert plan.kept_tables == ("worker_args", "studio")


_REFUSALS = {
    "host_targets_names_a_dropped_host": (
        "[fabric.dgx-spark-pair]\nNCCL_IB_TC = 104\n\n"
        '[monarch.rdma.host_targets]\nretired-spark = "nic:mlx5_1"\n',
        "safe",
        ("monarch.rdma.host_targets",),
        "existing_config_monarch_invalid",
        ("fabric.dgx-spark-pair",),
    ),
    "fabric_sets_nccl_proto": (
        '[fabric.dgx-spark-pair]\nNCCL_PROTO = "LL"\n\n[studio]\nport = 8221\n',
        "safe",
        ("fabric.dgx-spark-pair",),
        "existing_config_fabric_invalid",
        ("studio",),
    ),
    "studio_port_below_1024": ("[studio]\nport = 80\n", "safe", ("studio",), "existing_config_studio_invalid", ()),
    "worker_args_clash_with_the_profile": (
        "[worker_args]\ncomfy_managed = true\n",
        "advanced",
        ("worker_args",),
        "existing_config_worker_args_invalid",
        (),
    ),
    "worker_args_not_a_table": ("worker_args = 5\n", "safe", ("worker_args",), "existing_config_worker_args_invalid", ()),
    "table_no_release_knows": (
        "[worker_arg]\nslab_weights = true\n\n[studio]\nport = 8221\n",
        "safe",
        ("worker_arg",),
        "existing_config_unknown_table",
        ("studio",),
    ),
    "file_is_not_toml": ("[fabric.dgx-spark-pair\nNCCL_IB_TC = 104\n", "safe", (), "existing_config_invalid_toml", ()),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_reapply_refuses_an_existing_table_that_fails_the_checks(tmp_path: Path, case: str):
    text, profile, refused, blocker, kept = _REFUSALS[case]
    target = _existing(tmp_path, text)
    runner, _calls = _runner()
    written: list[dict[str, object]] = []
    request = _request(tmp_path, hosts=_PAIR, profile=profile)

    plan = setup_command.build_setup_plan(request, ops=_ops(runner))

    assert plan.refused_tables == refused
    assert plan.kept_tables == kept
    assert blocker in plan.blockers
    assert plan.as_dict()["ready"] is False
    outcome = setup_command.run_setup(
        replace(request, apply=True, assume_yes=True), ops=_ops(runner, written=written), plan=plan
    )
    assert outcome.failure == "readiness_blocked"
    assert outcome.applied is False
    assert target.read_text(encoding="utf-8") == text
    assert any(step["name"] == "readiness_blocked" for step in written[0]["steps"])


def test_first_apply_without_a_file_renders_exactly_as_before(tmp_path: Path):
    runner, _calls = _runner()
    written: list[dict[str, object]] = []
    request = _request(tmp_path, hosts=_PAIR)

    plan = setup_command.build_setup_plan(request, ops=_ops(runner))

    direct = setup_config_io.render_setup_config(
        [(host.name, host.fabric_ip, host.gpus, host.ssh_user, host.comfy_dir) for host in _PAIR],
        client_ip=request.client_ip,
        fabric_profile=plan.fabric_profile,
        resolution=plan.resolution,
        python_bin=request.python_bin,
        ssh_key=request.ssh_key,
        comfy_dir=request.comfy_dir,
        transport_security=request.transport_security,
    )
    assert plan.config_text == direct
    assert (plan.kept_tables, plan.refused_tables, plan.warnings) == ((), (), ())
    outcome = setup_command.run_setup(
        replace(request, apply=True, assume_yes=True), ops=_ops(runner, written=written), plan=plan
    )
    assert outcome.status == "succeeded"
    assert (tmp_path / "cluster.toml").read_text(encoding="utf-8") == direct
    assert all(step["name"] != "existing_config_overrides_kept" for step in written[0]["steps"])


def _stub_render(_resolution) -> str:
    return "# rendered\n"


def test_carried_names_are_quoted_and_a_table_that_cannot_round_trip_is_refused():
    resolution = setup_command.compile_profile("safe", observations=())
    existing = (
        '[fabric."lab switch.v2"]\nNCCL_IB_TC = 104\nNCCL_IB_TIMEOUT = 22.5\n\n'
        '[fabric."bad\\u007fname"]\nNCCL_DEBUG = "INFO"\n\n'
        '[monarch.rdma.host_targets]\n"198.51.100.41" = "nic:mlx5_1"\n'
    )

    carried = setup_config_carry.carry_existing_tables(
        _stub_render, existing, resolution, ["198.51.100.40", "198.51.100.41"]
    )

    parsed = tomllib.loads(carried.text)
    assert parsed["fabric"] == {"lab switch.v2": {"NCCL_IB_TC": 104, "NCCL_IB_TIMEOUT": 22.5}}
    assert parsed["monarch"] == {"rdma": {"host_targets": {"198.51.100.41": "nic:mlx5_1"}}}
    assert carried.kept == ('fabric."lab switch.v2"', "monarch.rdma.host_targets")
    # A raw DEL is not valid inside a TOML string, so that name cannot be
    # written back; the table blocks the apply instead of being dropped.
    assert carried.refused == ('fabric."bad\u007fname"',)
    assert carried.blockers == ("existing_config_fabric_invalid",)
    assert setup_config_carry.kept_counts(carried.kept) == {"fabric": 1, "monarch": 1, "studio": 0, "worker_args": 0}


@pytest.mark.parametrize("apply", [False, True])
def test_a_repeated_artifact_survives_the_cli_build_then_supplied_plan_path(
    tmp_path: Path, monkeypatch, capsys, apply: bool,
):
    """The CLI builds one plan and hands it back to run_setup, which validates it.

    Plan building deduplicated a repeated --artifact while validation counted the
    raw paths, so a plan-only run with the same artifact twice refused as invalid input.
    """
    from dgx_monarch.cli import setup_cli
    from test_setup_cli import _args

    artifact = {"ordinal": 1, "exists": True, "regular": True, "size": 1, "sha256": "a" * 64}
    runner, calls = _runner([{**_payload(), "artifacts": [artifact]}])
    ops = _ops(runner)
    monkeypatch.setattr(setup_command, "SetupOps", lambda: ops)
    args = _args(
        host=["spark-a,192.0.2.2,1"], setup_config_path=str(tmp_path / "cluster.toml"),
        fabric_profile="single-node", comfy_dir="", artifact=["models/a.safetensors"] * 2,
        apply=apply, yes=apply,
    )

    assert setup_cli.run(args) == 0, capsys.readouterr()
    # One host: the plan's probe, then on apply the live recheck before mutation.
    assert len(calls) == (2 if apply else 1)
    assert (tmp_path / "cluster.toml").exists() is apply
    request = setup_cli.request_from_args(args)
    assert request.artifacts == ("models/a.safetensors",)


def _host_replies(monkeypatch, tmp_path: Path, second: object, **changes):
    """Run the CLI's own path over two hosts: the first answers, the second replies with ``second``."""
    from dgx_monarch.cli import setup_cli
    from test_setup_cli import _args

    def run(_config, host, _script, *, timeout):
        reply = _payload() if host.name == "spark-a" else second
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, int):
            return subprocess.CompletedProcess([], reply, "", "no route to host")
        return subprocess.CompletedProcess([], 0, setup_probe._MARKER + json.dumps(reply) + "\n", "")

    changed: list[str] = []

    def execute(request):
        changed.append("services")
        return _successful_services(request)

    monkeypatch.setattr(setup_command, "SetupOps", lambda _ops=_ops(run, execute_services=execute): _ops)
    values = {
        "setup_config_path": str(tmp_path / "cluster.toml"), "profile": "balanced", "fabric_profile": None,
        "comfy_dir": "", **changes,
    }
    return setup_cli.run(_args(**values)), changed


_NO_INTERPRETER = {"schema": 1, "python_available": False, "artifacts": []}


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        (255, ["fabric_profile_not_inferred", "host_2_probe_failed"]),
        (subprocess.TimeoutExpired("ssh", 300), ["fabric_profile_not_inferred", "host_2_transport_unavailable"]),
        (_NO_INTERPRETER, ["fabric_profile_not_inferred", "host_2_python_unavailable"]),
        ({**_payload(), "link_layers": []}, ["fabric_profile_not_inferred", "host_2_rdma_port_not_active"]),
        ({**_payload(), "link_layers": ["InfiniBand"]}, ["fabric_profile_not_inferred"]),
    ],
    ids=["unreachable", "timeout", "no-interpreter", "no-active-port", "other-link-layer"],
)
def test_a_host_that_leaves_the_fabric_open_is_named_in_the_plan(
    tmp_path: Path, monkeypatch, capsys, second: object, expected: list[str],
):
    code, _changed = _host_replies(monkeypatch, tmp_path, second, json=True)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["status"] == "planned"
    assert payload["plan"]["blockers"] == expected
    assert payload["plan"]["ready"] is False
    assert [item["blocker"] for item in payload["plan"]["remediations"]] == expected
    last = payload["plan"]["remediations"][-1]["action"]
    assert last.endswith("Its last error line: no route to host") == (second == 255)

    code, changed = _host_replies(monkeypatch, tmp_path, second, apply=True, yes=True, install_service=True)

    output = capsys.readouterr().out
    assert code == 2 and "result: readiness_blocked" in output
    assert all(blocker in output for blocker in expected)
    assert changed == [] and not (tmp_path / "cluster.toml").exists()


@pytest.mark.parametrize(("local", "ssh_user", "blocker"), [
    (None, "", "host_1_location_unknown"),
    (True, "someone-else", "host_1_other_account"),
    (True, pwd.getpwuid(os.geteuid()).pw_name, None),
    (False, "someone-else", None),
], ids=["alias", "other-account", "own-account", "other-box"])
def test_a_host_whose_worker_commands_cannot_run_from_here_blocks_the_dry_run(
        tmp_path: Path, local: bool | None, ssh_user: str, blocker: str | None):
    """The service step refused both layouts, after a dry run that had found nothing."""
    changed: list[object] = []
    request = _request(tmp_path, hosts=(setup_command.CandidateHost("secret-spark", "198.51.100.40", ssh_user=ssh_user),))
    ops = _ops(_runner()[0], is_local=lambda _host: local, execute_services=changed.append)
    plan = setup_command.build_setup_plan(request, ops=ops)
    assert plan.blockers == ((blocker,) if blocker else ())
    if blocker:
        applied = setup_command.run_setup(
            replace(request, apply=True, assume_yes=True, install_service=True), ops=ops)
        assert (applied.status, applied.failure) == ("failed", "readiness_blocked")
        assert changed == [] and not (tmp_path / "cluster.toml").exists()


def test_a_host_that_loses_its_place_after_the_plan_ends_failed_with_the_reason(tmp_path: Path, monkeypatch, capsys):
    """The lookup answered for the plan and fails at the service step, before anything was done."""
    written: list[dict[str, object]] = []
    ops = _ops(_runner()[0], execute_services=setup_services.execute_setup_services, written=written)
    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, install_service=True), ops=ops)
    assert (outcome.status, outcome.failure) == ("failed", "service_target_refused")
    assert not outcome.applied and not outcome.services_changed and not (tmp_path / "cluster.toml").exists()
    said = capsys.readouterr().err
    assert "setup stopped: host secret-spark: This machine cannot tell whether this host is itself" in said
    assert "secret-spark" not in json.dumps(written)


def test_a_name_that_stops_resolving_after_the_plan_does_not_blame_the_options(tmp_path: Path, capsys):
    """A resolver that fails now and then, such as mDNS. The dry run ends as printed, the apply at the service step."""
    answers = iter([False])
    ops = _ops(_runner()[0], is_local=lambda _host: next(answers, None),
               execute_services=setup_services.execute_setup_services)
    request = _request(tmp_path, install_service=True)
    plan = setup_command.build_setup_plan(request, ops=ops)
    assert setup_command.run_setup(request, ops=ops, plan=plan).status == "planned"

    outcome = setup_command.run_setup(replace(request, apply=True, assume_yes=True), ops=ops, plan=plan)
    assert (outcome.status, outcome.failure) == ("failed", "service_target_refused")
    assert "setup stopped: host secret-spark: This machine cannot tell" in capsys.readouterr().err
    assert not (tmp_path / "cluster.toml").exists()


def test_a_name_that_resolves_only_after_the_plan_leaves_the_printed_blocker(tmp_path: Path):
    answers = iter([None])
    ops = _ops(_runner()[0], is_local=lambda _host: next(answers, False))
    request = _request(tmp_path, install_service=True)
    plan = setup_command.build_setup_plan(request, ops=ops)
    assert plan.blockers == ("host_1_location_unknown",)
    outcome = setup_command.run_setup(replace(request, apply=True, assume_yes=True), ops=ops, plan=plan)
    assert (outcome.status, outcome.failure) == ("failed", "readiness_blocked")


def test_an_unforeseen_fault_of_the_apply_names_its_cause(tmp_path: Path, capsys):
    def broken(_request):
        raise RuntimeError("the disk went away")

    outcome = setup_command.run_setup(
        _request(tmp_path, apply=True, assume_yes=True, install_service=True),
        ops=_ops(_runner()[0], execute_services=broken))
    assert (outcome.status, outcome.failure) == ("partial", "apply_failed")  # what it did is not known
    assert "setup stopped: the disk went away" in capsys.readouterr().err


def test_a_named_fabric_profile_still_plans_without_an_active_port(tmp_path: Path, monkeypatch, capsys):
    idle = {**_payload(), "link_layers": []}
    code, _changed = _host_replies(monkeypatch, tmp_path, idle, fabric_profile="generic-roce", json=True)

    plan = json.loads(capsys.readouterr().out)["plan"]
    assert code == 0 and plan["blockers"] == [] and plan["fabric_profile"] == "generic-roce"


def test_an_unanswered_host_does_not_read_as_hardware_that_rules_the_profile_out(
    tmp_path: Path, monkeypatch, capsys,
):
    receipt = tmp_path / "receipt.json"
    code, changed = _host_replies(
        monkeypatch, tmp_path, 255, profile="advanced", fabric_profile="generic-roce", json=True,
        apply=True, yes=True, receipt=str(receipt),
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 2 and changed == []
    assert payload["plan"]["blockers"] == ["host_2_probe_failed", "profile_hardware_not_observed"]
    assert payload["receipt"]["selection"]["profile"] == "advanced"
    assert {step["name"]: step["status"] for step in payload["receipt"]["steps"]}["profile_compile"] == "failed"

    no_torch = {
        **_payload(), "torch_version": None, "cuda_available": None, "gpu_count": None, "integrated": None,
        "gpu_models": [],
    }
    for second in (255, no_torch):  # a dry run shows the plan, like any other blocked dry run
        code, _changed = _host_replies(
            monkeypatch, tmp_path, second, profile="advanced", fabric_profile="generic-roce", json=True,
        )
        plan = json.loads(capsys.readouterr().out)["plan"]
        assert code == 0 and plan["ready"] is False and plan["profile"]["name"] == "balanced"
        assert "profile_hardware_not_observed" in plan["blockers"]

    discrete = {**_payload(), "integrated": False}
    code, _changed = _host_replies(
        monkeypatch, tmp_path, discrete, profile="advanced", fabric_profile="generic-roce", json=True,
    )
    assert code == 2 and json.loads(capsys.readouterr().out)["error"]["code"] == "profile_refused"


def _install(tmp_path: Path, folder: Path):
    """Apply with a service install through the real config writer; return the outcome and the service calls."""
    runner, _calls = _runner()
    services: list[str] = []

    def execute(request):
        services.append("services")
        return _successful_services(request)

    outcome = setup_command.run_setup(
        _request(tmp_path, config_path=folder / "cluster.toml", apply=True, assume_yes=True, install_service=True),
        ops=_ops(runner, execute_services=execute),
    )
    return outcome, services


def test_setup_writes_into_a_config_folder_of_the_accounts_private_group(tmp_path: Path, monkeypatch):
    """A 0002 umask makes ~/.config/dgx-monarch 0775 by a group of its owner only: nobody else can write it."""
    parent = tmp_path / "config"
    folder = parent / "dgx-monarch"
    folder.mkdir(parents=True)
    parent.chmod(0o775)
    folder.chmod(0o775)
    _group_of(monkeypatch)

    outcome, services = _install(tmp_path, folder)

    assert outcome.status == "succeeded", outcome.failure
    assert outcome.plan.blockers == () and services == ["services"]
    assert stat.S_IMODE((folder / "cluster.toml").stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("case", "blocker"),
    [
        ("open-folder", "config_folder_writable_by_others"),
        ("open-parent", "config_folder_writable_by_others"),
        ("shared-group", "config_folder_writable_by_others"),
        ("linked", "config_folder_linked"),
        ("file", "config_folder_unusable"),
    ],
)
def test_an_unsafe_config_folder_blocks_the_plan_before_any_service_change(
    tmp_path: Path, monkeypatch, case: str, blocker: str,
):
    parent = tmp_path / "config"
    folder = parent / "dgx-monarch"
    umask = os.umask(0o022)  # with 0002 the shared group could write the parent in every case
    try:
        folder.mkdir(parents=True)
    finally:
        os.umask(umask)
    _group_of(monkeypatch, "another-user")
    if case == "open-folder":
        folder.chmod(0o777)
    elif case == "open-parent":
        folder.rmdir()
        parent.chmod(0o777)
    elif case == "shared-group":
        folder.chmod(0o775)
    elif case == "file":
        folder.rmdir()
        folder.write_text("not a folder", encoding="utf-8")
    else:
        (tmp_path / "linked").symlink_to(parent)
        folder = tmp_path / "linked" / "dgx-monarch"

    outcome, services = _install(tmp_path, folder)

    assert services == []
    assert outcome.failure == "readiness_blocked"
    assert outcome.plan.blockers == (blocker,)
    assert not (folder / "cluster.toml").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and enters a folder whatever its mode")
@pytest.mark.parametrize(
    ("closed", "mode"),
    [("above/config", 0o311), ("above", 0o444), ("above", 0o600), ("above/config", 0o444), ("above/config", 0o600)],
)
def test_a_folder_this_account_cannot_read_or_enter_blocks_the_plan_with_its_own_reason(
    tmp_path: Path, monkeypatch, capsys, closed: str, mode: int,
):
    """Setup cannot even look for the file below a folder it cannot enter; the action has to say what is missing."""
    folder = tmp_path / "above" / "config"
    folder.mkdir(parents=True)
    folder.chmod(0o700)
    (tmp_path / closed).chmod(mode)
    try:
        with pytest.raises(PermissionError):
            setup_config_parent.prepare_config_parent(folder, private_group_ok=True)
            (folder / "cluster.toml").write_text("", encoding="utf-8")
        code, _changed = _host_replies(
            monkeypatch, tmp_path, _payload(), setup_config_path=str(folder / "cluster.toml"), json=True,
        )
    finally:
        (tmp_path / closed).chmod(0o700)

    plan = json.loads(capsys.readouterr().out)["plan"]
    assert code == 0 and plan["ready"] is False and plan["blockers"] == ["config_folder_unusable"]
    action = plan["remediations"][0]["action"]
    assert "be able to read, write and enter it" in action
    assert "every part of the path above it must be a folder this account can enter" in action


@pytest.mark.skipif(os.geteuid() == 0, reason="root enters a folder whatever its mode")
def test_a_linked_folder_that_hides_the_config_blocks_the_plan_as_linked(tmp_path: Path, monkeypatch, capsys):
    folder = tmp_path / "real"
    folder.mkdir()
    folder.chmod(0o600)
    (tmp_path / "linked").symlink_to(folder)
    try:
        code, _changed = _host_replies(
            monkeypatch, tmp_path, _payload(), setup_config_path=str(tmp_path / "linked" / "cluster.toml"), json=True,
        )
    finally:
        folder.chmod(0o700)

    plan = json.loads(capsys.readouterr().out)["plan"]
    assert code == 0 and plan["ready"] is False and plan["blockers"] == ["config_folder_linked"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
@pytest.mark.parametrize("second", [_payload(), 255], ids=["every-host-answers", "a-host-is-silent"])
def test_a_config_that_cannot_be_read_in_a_sound_folder_is_not_shown_as_new(
    tmp_path: Path, monkeypatch, capsys, second: object,
):
    """A blocker that says nothing about the folder does not excuse the unread file."""
    (tmp_path / "cluster.toml").write_text("", encoding="utf-8")
    (tmp_path / "cluster.toml").chmod(0)

    code, _changed = _host_replies(monkeypatch, tmp_path, second, json=True)

    error = json.loads(capsys.readouterr().out)["error"]
    assert code == 1 and error["code"] == "setup_failed"
    assert "the existing cluster config cannot be read by this account; correct its owner or mode" in error["message"]


@pytest.mark.parametrize(("case", "said"), [
    ("linked", "must be a regular file, not a symlink; put the file itself there, then run setup again, "
               "or give its real path with --output"),
    ("too-large", "is larger than 1 MB; shorten it"), ("not-utf-8", "is not valid UTF-8; correct it")])
def test_setup_says_why_it_does_not_take_the_existing_config(tmp_path: Path, monkeypatch, capsys, case, said):
    config = tmp_path / "cluster.toml"
    if case == "linked":
        (tmp_path / "elsewhere.toml").write_text("", encoding="utf-8")
        config.symlink_to(tmp_path / "elsewhere.toml")
    else:
        config.write_bytes(b"#" * 1_000_001 if case == "too-large" else b"\xff\n")
    code, _changed = _host_replies(monkeypatch, tmp_path, _payload())

    message = capsys.readouterr().err
    assert code == 1 and f"the existing cluster config {said}" in message and "run setup again" in message


def test_a_folder_name_beyond_the_basic_plane_is_written_as_toml_reads_it():
    """JSON's ASCII form writes such a character as two escapes, which TOML refuses."""
    folder = "/srv/comfy \U0001f98b"
    text = setup_config_io.render_setup_config(
        [("spark-a", "192.0.2.1", 1, "", folder)], client_ip="192.0.2.1", fabric_profile="single-node",
        resolution=setup_command.compile_profile("safe", observations=()), python_bin="python3", ssh_key="",
        comfy_dir=folder, transport_security="trusted_fabric")
    raw = tomllib.loads(text)
    assert raw["cluster"]["comfy_dir"] == raw["hosts"][0]["comfy_dir"] == folder


def test_a_supplied_plan_is_refused_when_its_config_folder_became_unsafe(tmp_path: Path):
    runner, _calls = _runner()
    folder = tmp_path / "config"
    folder.mkdir(mode=0o700)
    preview = _request(tmp_path, config_path=folder / "cluster.toml")
    ops = _ops(runner)
    plan = setup_command.build_setup_plan(preview, ops=ops)
    folder.chmod(0o777)

    with pytest.raises(ValueError, match="does not match"):
        setup_command.run_setup(replace(preview, apply=True, assume_yes=True), ops=ops, plan=plan)

    assert not (folder / "cluster.toml").exists()
