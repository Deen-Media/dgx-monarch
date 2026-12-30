"""ReleaseManager host activation, compensation, finalize and lock regressions."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch import __version__
from dgx_monarch.cli import lifecycle, update_command
from dgx_monarch.cli.lifecycle_systemd import systemd_worker_unit
from dgx_monarch.cli.update_driver_pin import site_payload_digest
from dgx_monarch.cli.update_release import (
    ReleaseLayoutError,
    ReleaseManager,
    ReleaseMetadata,
    ReleaseSlot,
)
from dgx_monarch.cli.update_transaction import (
    ActivitySnapshot,
    Certainty,
    OperationResult,
    UpdateRequest,
    execute_verified_update,
)
from dgx_monarch.cli.update_worker_attestation import site_tree_digest, verifier_tree_digest
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.runtime_provenance import dgx_source_manifest_sha256
from update_command_helpers import (  # noqa: F401  # autouse fixture import.
    DEPS,
    RELEASE_ID,
    SOURCE,
    _checkout,
    _config,
    _isolated_update_locks,
    _metadata,
    _PinHarness,
)


def _operation(script: str, operation: str) -> bool:
    return f"# DGXM_INSTALLATION_OPERATION={operation}\n" in script


def _pair() -> ClusterConfig:
    return ClusterConfig(
        hosts=(
            HostConfig("one", "tcp://192.0.2.10:26600", gpus=1),
            HostConfig("two", "tcp://192.0.2.11:26600", gpus=1),
        ),
        transport_security="trusted_fabric",
    )


def _start_request(script: str) -> dict:
    payload = re.search(r"start_restored\(json\.loads\(base64\.b64decode\('([A-Za-z0-9+/=]+)'\)\)", script)
    assert payload is not None
    return json.loads(base64.b64decode(payload[1]))


def _recording(host_run, calls: list[tuple[str, str]]):
    """Record (operation, host) for each installation call, then run it."""
    def run(config, host, script, timeout):
        for operation in ("activate", "settle", "compensate", "start_prior", "finalize"):
            if _operation(script, operation):
                calls.append((operation, host.name))
        return host_run(config, host, script, timeout)
    return run


class _HostHarness:
    def __init__(self) -> None:
        self.scripts: list[str] = []
        self.activation = "success"
        self.rsync_ok = True

    def host(self, _config, _host, script: str, _timeout: int):
        self.scripts.append(script)
        if _operation(script, "snapshot"):
            unit = systemd_worker_unit(_config, _host, managed_source=True)
            row = {"unit": base64.b64encode(unit.encode()).decode(), "sha256": hashlib.sha256(unit.encode()).hexdigest(), "site": "/home/user/.local/share/dgx-monarch/src", "home": "/home/user", "user": "user", "site_packages": "", "live": {"kind": "directory", "target": ""}}
            return subprocess.CompletedProcess([], 0, json.dumps(row), "")
        if _operation(script, "start_prior"):
            return subprocess.CompletedProcess([], 0, "STARTED_PRIOR\n", "")
        if "echo RELEASE_MATCH" in script and not _operation(script, "activate"):
            return subprocess.CompletedProcess([], 0, "RELEASE_MATCH\n", "")
        if _operation(script, "activate"):
            if self.activation == "timeout":
                raise subprocess.TimeoutExpired([], 60)
            if self.activation == "failed":
                return subprocess.CompletedProcess(
                    [], 0, "ACTIVATION_PROBE_PRIOR\n", ""
                )
            return subprocess.CompletedProcess([], 0, "ACTIVATED\n", "")
        if "echo NEW" in script:
            return subprocess.CompletedProcess([], 0, "PRIOR\n", "")
        if _operation(script, "compensate"):
            return subprocess.CompletedProcess([], 0, "COMPENSATED\n", "")
        if _operation(script, "cleanup"):
            return subprocess.CompletedProcess([], 0, "CLEANED\n", "")
        if _operation(script, "finalize"):
            return subprocess.CompletedProcess([], 0, "FINALIZED\n", "")
        return subprocess.CompletedProcess([], 0, "", "")

    def command(self, argv, **_kwargs):
        status = 0 if self.rsync_ok or argv[0] != "rsync" else 1
        return subprocess.CompletedProcess(list(argv), status, "", "")


def _manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: _HostHarness,
    config: ClusterConfig | None = None,
) -> ReleaseManager:
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(
        "dgx_monarch.cli.update_release.site_payload_digest", lambda _site, _pin: "c" * 64
    )
    manager = ReleaseManager(
        config or _config(), command_runner=harness.command, host_runner=harness.host,
        state_root=tmp_path / "state", token_factory=lambda: RELEASE_ID,
    )

    def fake_pip(site: Path, checkout: Path, _pin: str) -> None:
        shutil.copytree(checkout / "src" / "dgx_monarch", site / "dgx_monarch")

    monkeypatch.setattr(manager, "_pip_stage", fake_pip)
    return manager


def _attest_prior(manager: ReleaseManager, repo: Path, sha: str) -> None:
    assert manager.attest_prior(_metadata(repo, sha), "d" * 64)


def _hold_lifecycle_lock(home: Path) -> int:
    parent = home
    for name in (".local", "state", "dgx-monarch"):
        parent = parent / name
        parent.mkdir(mode=0o700, exist_ok=True)
        parent.chmod(0o700)
    lock = parent / "lifecycle.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    os.fchmod(fd, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


class _LiveInstallation:
    """One host whose Worker unit and source link the real installation helper switches.

    The helper runs through bash under the real lifecycle lock. A stand-in
    ``systemctl`` reports the unit stopped and loaded from its own file, so no
    real service manager is reached.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path / "home"
        self.home.mkdir(mode=0o700)
        base = self.home / ".local" / "share" / "dgx-monarch"
        self.prior_site = base / "releases" / "u-111111111111-2222222222222222" / "site"
        self.target_site = base / "releases" / RELEASE_ID / "site"
        self.prior_site.mkdir(parents=True)
        (self.target_site / "dgx_monarch").mkdir(parents=True)
        (self.home / ".local").chmod(0o700)
        self.live = base / "src"
        self.live.symlink_to(self.prior_site, target_is_directory=True)
        self.journal = base / "transactions" / RELEASE_ID
        self.unit = self.home / ".config" / "systemd" / "user" / "dgxm-worker.service"
        self.unit.parent.mkdir(parents=True)
        self.unit.write_bytes(b"prior unit\n")
        self.unit.chmod(0o600)
        tools = tmp_path / "bin"
        tools.mkdir()
        systemctl = tools / "systemctl"
        systemctl.write_text(
            "#!/bin/sh\n"
            'if [ "$2" = show ]; then\n'
            "  printf 'FragmentPath=%s\\nDropInPaths=\\nMainPID=0\\nActiveState=inactive\\n"
            "SubState=dead\\nJob=\\nNeedDaemonReload=no\\nControlGroup=\\n' "
            f"'{self.unit}'\n"
            "fi\n",
            encoding="ascii",
        )
        systemctl.chmod(0o755)
        self.environment = {"HOME": str(self.home), "PATH": f"{tools}:{os.defpath}"}
        self.entered = threading.Event()
        self.snapshot = {
            "unit": base64.b64encode(b"prior unit\n").decode(), "mode": 0o600, "site_packages": "",
            "live": {"kind": "symlink", "target": str(self.prior_site)},
        }

    def host(self, _config, _host, script, timeout):
        self.entered.set()
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, timeout=timeout,
            env=self.environment,
        )

    def manager(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ReleaseManager:
        metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
        config = replace(_config(), python_bin=sys.executable)
        manager = ReleaseManager(config, host_runner=self.host)
        manager.slot = ReleaseSlot(
            RELEASE_ID, tmp_path / "slot", tmp_path / "site", metadata,
            prior_metadata=metadata, prior_pin_payload_digest="d" * 64,
            installations={config.hosts[0].name: self.snapshot},
        )
        # The prior attestation reads a staged verifier; it has its own tests.
        monkeypatch.setattr(manager, "_prior_attestation_script", lambda _host, _slot: ":")
        return manager


def test_activation_and_compensation_wait_for_shared_lifecycle_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    installation = _LiveInstallation(tmp_path)
    home, live, entered = installation.home, installation.live, installation.entered
    prior_site, target_site = installation.prior_site, installation.target_site
    manager = installation.manager(monkeypatch, tmp_path)
    results: list[OperationResult] = []
    errors: list[BaseException] = []

    def activate() -> None:
        try:
            results.append(manager.activate_workers())
        except BaseException as exc:
            errors.append(exc)

    fd = _hold_lifecycle_lock(home)
    thread = threading.Thread(target=activate)
    thread.start()
    assert entered.wait(2)
    try:
        thread.join(0.1)
        assert thread.is_alive()
        assert live.resolve() == prior_site
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    thread.join(5)
    assert not thread.is_alive() and not errors
    assert results.pop().certainty == Certainty.SUCCEEDED
    assert live.resolve() == target_site
    assert installation.unit.read_bytes() != b"prior unit\n"

    monkeypatch.setattr(manager, "_prior_hosts_match", lambda _slot: True)
    entered.clear()
    fd = _hold_lifecycle_lock(home)
    thread = threading.Thread(target=lambda: results.append(manager.compensate_workers()))
    thread.start()
    assert entered.wait(2)
    try:
        thread.join(0.1)
        assert thread.is_alive()
        assert live.resolve() == target_site
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    thread.join(5)
    assert not thread.is_alive()
    assert results.pop().certainty == Certainty.SUCCEEDED
    assert live.resolve() == prior_site
    assert installation.unit.read_bytes() == b"prior unit\n"


def test_source_finalization_waits_for_shared_lifecycle_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    installation = _LiveInstallation(tmp_path)
    manager = installation.manager(monkeypatch, tmp_path)
    assert manager.activate_workers().certainty == Certainty.SUCCEEDED
    finalized = installation.journal / "finalized"
    installation.entered.clear()
    results: list[OperationResult] = []
    fd = _hold_lifecycle_lock(installation.home)
    thread = threading.Thread(target=lambda: results.append(manager.finalize()))
    thread.start()
    assert installation.entered.wait(2)
    try:
        thread.join(0.1)
        assert thread.is_alive()
        assert not finalized.exists()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    thread.join(5)
    assert not thread.is_alive()
    assert results.pop().certainty == Certainty.SUCCEEDED
    assert finalized.read_bytes() == b"FINALIZED\n"
    # Prior releases stay on disk after finalize.
    assert installation.prior_site.is_dir() and installation.live.resolve() == installation.target_site


def test_release_manager_supports_one_colocated_worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: True)
    manager = ReleaseManager(_config())
    manager.ensure_supported()


def test_release_manager_refuses_unknown_worker_colocation(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: None)
    manager = ReleaseManager(_config())
    with pytest.raises(ReleaseLayoutError, match=r"definite.*colocation"):
        manager.ensure_supported()


@pytest.mark.parametrize(
    ("target_sha", "token", "refusal"),
    [
        ("not-a-commit", RELEASE_ID, "release target must be a full commit"),
        ("0" * 40, "u-short", "release token is invalid"),
    ],
)
def test_prepare_refuses_bad_metadata_and_tokens_before_resolving_any_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target_sha: str, token: str, refusal: str,
):
    """Neither refusal needs a host, so `prepare` raises both before the layout check.

    The layout check resolves every worker host. The detector answers "remote"
    here, so a layout check that ran first would pass, and only the recorded
    host lookups would show it.
    """
    resolved: list[str] = []

    def locality(host: HostConfig) -> bool:
        resolved.append(host.name)
        return False

    monkeypatch.setattr(lifecycle, "_is_local", locality)
    harness = _HostHarness()
    commands: list[list[str]] = []

    def command(argv, **_kwargs):
        commands.append(list(argv))
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    manager = ReleaseManager(
        _config(), command_runner=command, host_runner=harness.host,
        state_root=tmp_path / "state", token_factory=lambda: token,
    )
    metadata = ReleaseMetadata(target_sha, __version__, "0.6.0", SOURCE, DEPS)

    with pytest.raises(ValueError, match=rf"^{refusal}$"):
        manager.prepare(tmp_path, metadata)
    assert resolved == [] and harness.scripts == [] and commands == []
    assert manager.slot is None and not (tmp_path / "state").exists()


def test_unknown_layout_is_an_actionable_end_to_end_precondition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    config = ClusterConfig(
        hosts=(HostConfig("local", "tcp://127.0.0.1:26600"),),
        transport_security="trusted_fabric", source=str(config_path),
    )
    ops = update_command.SystemUpdateOps(repo, config, worktree_root=tmp_path / "worktrees")
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: None)
    monkeypatch.setattr(ops, "resolve_target", lambda _ref: sha)
    monkeypatch.setattr(
        ops, "activity_snapshot", lambda: ActivitySnapshot(False, False, 0, 0)
    )

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    assert result.code == "release_layout_unsupported"
    assert result.exit_code == 2
    assert not (tmp_path / "worktrees").exists()


def test_live_driver_pin_drift_is_an_actionable_end_to_end_precondition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    root, site = tmp_path / "release", tmp_path / "release" / "site"
    site.mkdir(parents=True)
    cleaned: list[bool] = []
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        prepare=lambda *_args: SimpleNamespace(root=root, site=site, remote_staged=1),
        cleanup=lambda: cleaned.append(True) or OperationResult(Certainty.SUCCEEDED),
    )
    pins = _PinHarness()
    pins.live = "target"
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=pins, worktree_root=tmp_path / "worktrees",  # type: ignore[arg-type]
    )
    monkeypatch.setattr(ops, "resolve_target", lambda _ref: sha)
    monkeypatch.setattr(
        ops, "activity_snapshot", lambda: ActivitySnapshot(False, False, 0, 0)
    )
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: True)

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    assert result.code == "driver_pin_drift"
    assert result.exit_code == 2
    assert cleaned == [True]
    assert not list((tmp_path / "worktrees").glob("update-*"))


def test_prior_worker_drift_is_an_actionable_pre_mutation_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    root, site = tmp_path / "release", tmp_path / "release" / "site"
    site.mkdir(parents=True)
    cleaned: list[bool] = []
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        prepare=lambda *_args: SimpleNamespace(root=root, site=site, remote_staged=1),
        attest_prior=lambda *_args: False,
        cleanup=lambda: cleaned.append(True) or OperationResult(Certainty.SUCCEEDED),
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=_PinHarness(), worktree_root=tmp_path / "worktrees",  # type: ignore[arg-type]
    )
    monkeypatch.setattr(ops, "resolve_target", lambda _ref: sha)
    monkeypatch.setattr(ops, "activity_snapshot", lambda: ActivitySnapshot(False, False, 0, 0))
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: True)

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    assert result.code == "prior_worker_drift"
    assert result.exit_code == 2
    assert cleaned == [True]
    assert not list((tmp_path / "worktrees").glob("update-*"))


def test_attest_prior_records_every_host_whose_attestation_refused_on_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """The real attest_prior over every host: each host's bounded refusal line
    lands in prior_refusals, the second host's too after the first refused."""
    from dgx_monarch.cli.update_pin_diagnostic import PinDiagnostic

    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    manager.prepare(repo, _metadata(repo, sha))
    refusal = PinDiagnostic("record_outside_site", "xfuser", "xfuser-0.8.0.dist-info/RECORD")
    answer = harness.host

    def host(config, host_config, script, timeout):
        if "echo RELEASE_MATCH" in script and not _operation(script, "snapshot"):
            return subprocess.CompletedProcess([], 1, "noise\n" + refusal.attest_line() + "\n", "")
        return answer(config, host_config, script, timeout)

    manager._host_run = host
    first = manager.config.hosts[0]
    manager.config = replace(manager.config, hosts=(
        first, replace(first, name="remote-b", address="tcp://192.0.2.9:26600")))
    assert not manager.attest_prior(_metadata(repo, sha), "d" * 64)
    assert manager.prior_refusals == [(first.name, refusal), ("remote-b", refusal)]


def _staging_ops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **release_fields):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    root, site = tmp_path / "release", tmp_path / "release" / "site"
    site.mkdir(parents=True)
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        prepare=lambda *_args: SimpleNamespace(root=root, site=site, remote_staged=1),
        cleanup=lambda: OperationResult(Certainty.SUCCEEDED), **release_fields,
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=_PinHarness(), worktree_root=tmp_path / "worktrees",  # type: ignore[arg-type]
    )
    monkeypatch.setattr(ops, "resolve_target", lambda _ref: sha)
    monkeypatch.setattr(ops, "activity_snapshot", lambda: ActivitySnapshot(False, False, 0, 0))
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: True)
    return ops


def test_a_worker_s_ownership_refusal_names_its_host_beside_prior_worker_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
):
    """The bare prior_worker_drift of issue 158's Worker side: the host's own
    refusal line now reaches the terminal, and the receipt keeps a fixed text."""
    from dgx_monarch.cli.update_pin_diagnostic import PinDiagnostic

    release_fields: dict = {}

    def attest_prior(*_args):
        release_fields["self"].prior_refusals = [
            ("worker-b", PinDiagnostic("record_outside_site", "xfuser", "xfuser-0.8.0.dist-info/RECORD"))]
        return False

    ops = _staging_ops(monkeypatch, tmp_path, attest_prior=attest_prior, prior_refusals=[])
    release_fields["self"] = ops._releases
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    assert (result.code, result.exit_code) == ("prior_worker_drift", 2)
    assert "worker-b" not in result.message and "the host lines above" in result.message
    printed = capsys.readouterr().err
    assert "worker-b: the Worker's torchmonarch check refused" in printed
    assert "grep '^\\.\\./'" in printed


def test_unmet_target_dependencies_refuse_with_a_code_and_point_at_the_named_lines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    """Before, this refusal read "release staging failed before any live change"
    and named nothing; the check now prints each requirement and interpreter."""
    ops = _staging_ops(monkeypatch, tmp_path)
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: False)

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    assert (result.code, result.exit_code) == ("target_dependencies_unsatisfied", 2)
    assert "name each requirement and the interpreter that failed it" in result.message


def test_failed_stage_reports_unconfirmed_cleanup_in_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    cleanup_calls: list[bool] = []
    release = SimpleNamespace(
        slot=None,
        ensure_supported=lambda: None,
        prepare=lambda *_args: (_ for _ in ()).throw(RuntimeError("rsync failed")),
        cleanup=lambda: cleanup_calls.append(True) or OperationResult(Certainty.UNKNOWN),
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=_PinHarness(), worktree_root=tmp_path / "worktrees",  # type: ignore[arg-type]
    )
    monkeypatch.setattr(ops, "resolve_target", lambda _ref: sha)
    monkeypatch.setattr(ops, "activity_snapshot", lambda: ActivitySnapshot(False, False, 0, 0))
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: True)

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    cleanup_steps = [step for step in result.receipt["steps"] if step["name"] == "stage_cleanup"]
    assert result.code == "stage_failed"
    assert result.receipt["status"] == "partial"
    assert cleanup_steps == [{"name": "stage_cleanup", "status": "unknown", "counts": {}, "notes": []}]
    assert cleanup_calls == [True]
    assert not list((tmp_path / "worktrees").glob("update-*"))


def test_release_stage_failure_cleans_owned_remote_and_local_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    harness.rsync_ok = False
    manager = _manager(tmp_path, monkeypatch, harness)

    with pytest.raises(ReleaseLayoutError, match="validation"):
        manager.prepare(repo, _metadata(repo, sha))

    assert not (tmp_path / "state" / RELEASE_ID).exists()
    assert any(_operation(script, "cleanup") for script in harness.scripts)
    assert not any(_operation(script, "activate") for script in harness.scripts)


def test_remote_readback_binds_exact_torchmonarch_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    site = home / ".local" / "share" / "dgx-monarch" / "releases" / RELEASE_ID / "site"
    package_root = Path(update_command.__file__).parents[1]
    shutil.copytree(package_root, site / "dgx_monarch")
    verifier = site.parent / "verifier" / "dgx_monarch"
    shutil.copytree(package_root, verifier)
    candidate_verifier = site / "dgx_monarch" / "cli" / "update_driver_pin.py"
    candidate_verifier.write_text(
        candidate_verifier.read_text(encoding="utf-8")
        + "\ndef site_payload_digest(*_args):\n    raise RuntimeError('candidate verifier ran')\n",
        encoding="utf-8",
    )
    torch_package = site / "torchmonarch"
    torch_package.mkdir()
    (torch_package / "__init__.py").write_text('VERSION = "0.6.0"\n', encoding="utf-8")
    (torch_package / "runtime.py").write_text('PIN = "0.6.0"\n', encoding="utf-8")
    dist_info = site / "torchmonarch-0.6.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: torchmonarch\nVersion: 0.6.0\n",
        encoding="utf-8",
    )
    (dist_info / "RECORD").write_text(
        "torchmonarch/__init__.py,,\ntorchmonarch/runtime.py,,\n"
        "torchmonarch-0.6.0.dist-info/METADATA,,\n"
        "torchmonarch-0.6.0.dist-info/RECORD,,\n",
        encoding="utf-8",
    )
    metadata = ReleaseMetadata(
        "2" * 40, __version__, "0.6.0",
        dgx_source_manifest_sha256(site / "dgx_monarch"), DEPS,
    )
    local_site = tmp_path / "slot" / "site"
    shutil.copytree(site, local_site)
    shadow = home / "dgx_monarch"
    (shadow / "cli").mkdir(parents=True)
    for path in (shadow / "__init__.py", shadow / "cli" / "__init__.py"):
        path.write_text("", encoding="utf-8")
    (shadow / "cli" / "update_driver_pin.py").write_text(
        "raise RuntimeError('cwd shadow imported')\n", encoding="utf-8"
    )
    (shadow / "runtime_provenance.py").write_text(
        "raise RuntimeError('cwd shadow imported')\n", encoding="utf-8"
    )

    def host_runner(_config, _host, script, _timeout):
        assert "\0" not in script
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True,
            cwd=home, env={"HOME": str(home), "PATH": os.environ["PATH"]},
        )

    config = ClusterConfig(
        hosts=_config().hosts, python_bin=sys.executable,
        transport_security="trusted_fabric",
    )
    manager = ReleaseManager(config, host_runner=host_runner)
    manager.slot = ReleaseSlot(
        RELEASE_ID, tmp_path / "slot", local_site, metadata,
        pin_payload_digest=site_payload_digest(site, "0.6.0"),
        site_manifest=site_tree_digest(local_site),
        verifier_digest=verifier_tree_digest(verifier),
    )
    live = home / ".local" / "share" / "dgx-monarch" / "src"
    live.symlink_to(site, target_is_directory=True)
    assert manager.readback_hosts()
    (site / "sitecustomize.py").write_text("raise RuntimeError('drift')\n", encoding="utf-8")
    assert not manager.readback_hosts()
    (site / "sitecustomize.py").unlink()
    assert manager.readback_hosts()
    (site / "sitecustomize.pyc").write_bytes(b"sourceless drift")
    assert not manager.readback_hosts()
    (site / "sitecustomize.pyc").unlink()
    assert manager.readback_hosts()
    other = home / ".local" / "share" / "dgx-monarch" / "releases" / "u-333333333333-4444444444444444" / "site"
    shutil.copytree(site, other)
    live.unlink()
    live.symlink_to(other, target_is_directory=True)
    assert not manager.readback_hosts()
    live.unlink()
    live.symlink_to(site, target_is_directory=True)
    live.unlink()
    shutil.copytree(site, live)
    digest = site_payload_digest(live, "0.6.0")
    monkeypatch.setattr("dgx_monarch.cli.update_release.capture_installation", lambda *_args: {"site": str(live)})
    assert manager.attest_prior(metadata, digest)
    (live / "torchmonarch" / "runtime.py").write_text("PIN = 'skewed'\n", encoding="utf-8")
    assert not manager.attest_prior(metadata, digest)
    shutil.rmtree(live)
    live.symlink_to(site, target_is_directory=True)
    (torch_package / "runtime.py").write_text("PIN = 'tampered'\n", encoding="utf-8")
    assert not manager.readback_hosts()


def test_release_activation_unknown_suppresses_compensation_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    harness.activation = "timeout"

    assert manager.activate_workers().certainty == Certainty.UNKNOWN
    assert manager.compensate_workers().certainty == Certainty.UNKNOWN
    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert (tmp_path / "state" / RELEASE_ID).exists()
    assert not any(_operation(script, "compensate") for script in harness.scripts)


def _activated_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: _HostHarness):
    repo, sha = _checkout(tmp_path)
    manager = _manager(tmp_path, monkeypatch, harness, config=_pair())
    manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    calls: list[tuple[str, str]] = []
    manager._host_run = _recording(manager._host_run, calls)
    return manager, calls


def test_an_unanswered_activation_switches_no_later_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    harness = _HostHarness()
    manager, calls = _activated_pair(tmp_path, monkeypatch, harness)
    harness.activation = "timeout"

    assert manager.activate_workers().certainty == Certainty.UNKNOWN
    assert [host for operation, host in calls if operation == "activate"] == ["one"]
    assert manager.compensate_workers().certainty == Certainty.UNKNOWN
    assert not [call for call in calls if call[0] in ("compensate", "start_prior")]


def test_a_definite_activation_failure_switches_no_later_host_and_restores_the_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    harness = _HostHarness()
    manager, calls = _activated_pair(tmp_path, monkeypatch, harness)
    harness.activation = "failed"

    assert manager.activate_workers().certainty == Certainty.FAILED
    assert manager.compensate_workers().certainty == Certainty.SUCCEEDED
    starts: list[tuple[str, bool]] = []
    recorded = manager._host_run

    def start(config, host, script, timeout):
        if _operation(script, "start_prior"):
            starts.append((host.name, _start_request(script)["attempted"]))
        return recorded(config, host, script, timeout)

    manager._host_run = start
    assert manager.start_prior_workers(RELEASE_ID).certainty == Certainty.SUCCEEDED
    # The second host was never switched: nothing on it is compensated, and its
    # prior start knows that no transaction reached it.
    assert [call for call in calls if call[0] in ("activate", "compensate")] == [
        ("activate", "one"), ("compensate", "one"),
    ]
    assert starts == [("one", True), ("two", False)]


def _settled_as(harness: _HostHarness, answer: str):
    def run(config, host, script, timeout):
        if _operation(script, "settle"):
            return subprocess.CompletedProcess([], 0, answer, "")
        return harness.host(config, host, script, timeout)
    return run


def test_a_lost_activation_reply_is_read_back_before_the_next_host_is_switched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    harness = _HostHarness()
    calls: list[tuple[str, str]] = []
    manager, _ = _activated_pair(tmp_path, monkeypatch, harness)
    lost = {"one"}

    def first_reply_lost(config, host, script, timeout):
        if _operation(script, "activate") and host.name in lost:
            lost.discard(host.name)
            raise subprocess.TimeoutExpired([], 60)
        return _settled_as(harness, "ACTIVATED\n")(config, host, script, timeout)

    manager._host_run = _recording(first_reply_lost, calls)
    assert manager.activate_workers().certainty == Certainty.SUCCEEDED
    assert calls == [("activate", "one"), ("settle", "one"), ("activate", "two")]


def test_an_activation_that_never_began_is_a_definite_failure_and_restores_the_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    harness = _HostHarness()
    harness.activation = "timeout"
    calls: list[tuple[str, str]] = []
    manager, _ = _activated_pair(tmp_path, monkeypatch, harness)
    manager._host_run = _recording(_settled_as(harness, "ACTIVATION_PROBE_PRIOR\n"), calls)

    assert manager.activate_workers().certainty == Certainty.FAILED
    assert manager.compensate_workers().certainty == Certainty.SUCCEEDED
    assert manager.start_prior_workers(RELEASE_ID).certainty == Certainty.SUCCEEDED
    assert [call for call in calls if call[0] != "start_prior"] == [
        ("activate", "one"), ("settle", "one"), ("compensate", "one"),
    ]


def test_an_unreadable_activation_stops_with_the_later_hosts_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    harness = _HostHarness()
    harness.activation = "timeout"
    manager, calls = _activated_pair(tmp_path, monkeypatch, harness)

    assert manager.activate_workers() == OperationResult(
        Certainty.UNKNOWN, counts={"hosts_switched": 0, "hosts_unknown": 1, "hosts_not_reached": 1})
    assert calls == [("activate", "one"), ("settle", "one")]
    err = capsys.readouterr().err
    assert "activation on one is unknown" in err
    assert f"/home/user/.local/share/dgx-monarch/releases/{RELEASE_ID}/site" in err
    assert "a plain source directory" in err
    assert "never sent an activation, still on the old release: two" in err
    # No host switched, so the old release is still reachable by one command.
    assert "if ~/.local/share/dgx-monarch/src is still a plain directory, `dgxm up`" in err


def test_an_unreadable_second_host_after_a_switched_first_names_the_forward_repair_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    harness = _HostHarness()
    manager, _calls = _activated_pair(tmp_path, monkeypatch, harness)
    recorded = manager._host_run

    def second_lost(config, host, script, timeout):
        if _operation(script, "activate") and host.name == "two":
            raise subprocess.TimeoutExpired([], 60)
        return recorded(config, host, script, timeout)

    manager._host_run = second_lost
    assert manager.activate_workers() == OperationResult(
        Certainty.UNKNOWN, counts={"hosts_switched": 1, "hosts_unknown": 1, "hosts_not_reached": 0})
    err = capsys.readouterr().err
    assert "switched to the new release before it: one" in err
    assert "the hosts may run different releases, every Worker stopped: use the forward repair" in err
    assert "dgxm up" not in err


def test_a_compensation_not_confirmed_everywhere_names_each_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    harness = _HostHarness()
    manager, _calls = _activated_pair(tmp_path, monkeypatch, harness)
    recorded = manager._host_run

    def second_fails(config, host, script, timeout):
        if _operation(script, "activate") and host.name == "two":
            return subprocess.CompletedProcess([], 0, "ACTIVATION_PROBE_PRIOR\n", "")
        if _operation(script, "compensate") and host.name == "two":
            raise subprocess.TimeoutExpired([], 60)
        return recorded(config, host, script, timeout)

    manager._host_run = second_fails
    assert manager.activate_workers().certainty == Certainty.FAILED
    capsys.readouterr()
    assert manager.compensate_workers().certainty == Certainty.UNKNOWN
    err = capsys.readouterr().err
    assert "compensation restored the old release on: one" in err
    assert "compensation could not confirm the old release on: two" in err


def test_the_prior_start_tries_every_host_and_names_the_ones_that_did_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    harness = _HostHarness()
    harness.activation = "failed"
    manager, calls = _activated_pair(tmp_path, monkeypatch, harness)
    assert manager.activate_workers().certainty == Certainty.FAILED
    assert manager.compensate_workers().certainty == Certainty.SUCCEEDED
    recorded = manager._host_run

    def first_start_lost(config, host, script, timeout):
        if _operation(script, "start_prior") and host.name == "one":
            calls.append(("start_prior", host.name))
            raise subprocess.TimeoutExpired([], 90)
        return recorded(config, host, script, timeout)

    manager._host_run = first_start_lost
    capsys.readouterr()
    assert manager.start_prior_workers(RELEASE_ID).certainty == Certainty.UNKNOWN
    assert [call for call in calls if call[0] == "start_prior"] == [("start_prior", "one"), ("start_prior", "two")]
    assert "the old release's Worker could not be confirmed running on: one;" in capsys.readouterr().err


def test_retirement_runs_the_real_shipped_helpers_under_the_lock_and_fence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    installation = _LiveInstallation(tmp_path)
    manager = installation.manager(monkeypatch, tmp_path)
    releases = installation.target_site.parent.parent
    dead = releases / "u-333333333333-4444444444444444"
    (dead / "site").mkdir(parents=True)
    (dead / "site" / "payload.bin").write_bytes(b"x" * 64)
    journal = releases.parent / "transactions" / dead.name
    journal.mkdir(parents=True)
    (journal / "finalized").write_bytes(b"FINALIZED\n")
    (journal / "finalized").chmod(0o600)  # as the helper's own durable writes leave it
    scripts: list[str] = []
    no_processes = tmp_path / "proc"
    no_processes.mkdir()
    (no_processes / "1").symlink_to("/proc/1")  # a host that hides no process shows this one
    constant = 'RETIRE_PROC = Path("/proc")'

    def recorded(config, host, script, timeout):
        if _operation(script, "retire"):
            # The shipped helper scans no other process of this machine: only that folder.
            assert script.count(constant) == 1
            script = script.replace(constant, f'RETIRE_PROC = Path("{no_processes}")')
        scripts.append(script)
        return installation.host(config, host, script, timeout)

    manager._host_run = recorded
    assert manager.activate_workers().certainty == Certainty.SUCCEEDED
    assert manager.finalize().certainty == Certainty.SUCCEEDED
    # A Worker start check holds the generation lock: retirement must not wait for it or block it.
    state = installation.home / ".local" / "state" / "dgx-monarch"
    state.mkdir(parents=True, exist_ok=True)
    generation = os.open(state / "worker-generation.lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(generation, fcntl.LOCK_EX)
    try:
        assert manager.retire_releases() == OperationResult(Certainty.SUCCEEDED, counts={
            "releases_retired": 1, "bytes_retired": 64, "releases_not_retired": 0, "hosts_retire_unconfirmed": 0})
    finally:
        os.close(generation)
    assert not dead.exists() and installation.prior_site.is_dir() and installation.target_site.is_dir()
    retire = next(script for script in scripts if _operation(script, "retire"))
    assert "flock" in retire and "UNKNOWN_GENERATION_FENCE" not in retire


def test_the_readback_of_a_lost_reply_runs_the_real_helper_under_the_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    installation = _LiveInstallation(tmp_path)
    manager = installation.manager(monkeypatch, tmp_path)
    scripts: list[str] = []

    def reply_lost(config, host, script, timeout):
        scripts.append(script)
        result = installation.host(config, host, script, timeout)
        if _operation(script, "activate"):
            assert "ACTIVATED" in result.stdout.splitlines(), result.stderr
            raise subprocess.TimeoutExpired([], timeout)
        return result

    manager._host_run = reply_lost
    assert manager.activate_workers().certainty == Certainty.SUCCEEDED
    assert installation.live.resolve() == installation.target_site
    assert [_operation(script, "settle") for script in scripts] == [False, True]
    assert all("flock" in script for script in scripts)


def test_a_failure_on_the_second_host_compensates_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    harness = _HostHarness()
    manager, calls = _activated_pair(tmp_path, monkeypatch, harness)
    recorded = manager._host_run

    def second_fails(config, host, script, timeout):
        if _operation(script, "activate") and host.name == "two":
            calls.append(("activate", host.name))
            return subprocess.CompletedProcess([], 0, "ACTIVATION_PROBE_PRIOR\n", "")
        return recorded(config, host, script, timeout)

    manager._host_run = second_fails
    assert manager.activate_workers() == OperationResult(
        Certainty.FAILED, counts={"hosts_switched": 1, "hosts_failed": 1, "hosts_not_reached": 0})
    assert manager.compensate_workers().certainty == Certainty.SUCCEEDED
    assert [call for call in calls if call[0] in ("activate", "compensate")] == [
        ("activate", "one"), ("activate", "two"), ("compensate", "one"), ("compensate", "two"),
    ]


def test_an_empty_installation_capture_never_activates(tmp_path: Path):
    calls: list[str] = []
    manager = ReleaseManager(_config(), host_runner=lambda *_args: calls.append("host") or subprocess.CompletedProcess([], 0, "", ""))
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    manager.slot = ReleaseSlot(
        RELEASE_ID, tmp_path / "slot", tmp_path / "site", metadata,
        prior_metadata=metadata, prior_pin_payload_digest="d" * 64,
    )
    assert manager.activate_workers().certainty == Certainty.UNKNOWN
    assert manager.compensate_workers().certainty == Certainty.UNKNOWN
    assert calls == []


def test_keyboard_interrupt_during_activation_latches_ambiguity_and_retains_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    slot = manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    interrupt = KeyboardInterrupt()

    def interrupted_host(_config, _host, script, _timeout):
        if _operation(script, "activate"):
            raise interrupt
        return harness.host(_config, _host, script, _timeout)

    manager._host_run = interrupted_host
    with pytest.raises(KeyboardInterrupt) as raised:
        manager.activate_workers()

    assert raised.value is interrupt
    assert slot.activation_ambiguous
    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert slot.root.exists()
    assert not any(_operation(script, "cleanup") for script in harness.scripts)


def test_activation_failure_probe_is_in_the_same_lock_held_host_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    slot = manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    calls: list[str] = []

    def definite_prior(_config, _host, script, _timeout):
        calls.append(script)
        return subprocess.CompletedProcess([], 0, "ACTIVATION_PROBE_PRIOR\n", "")

    manager._host_run = definite_prior
    assert manager.activate_workers().certainty == Certainty.FAILED
    assert len(calls) == 1
    assert _operation(calls[0], "activate")
    assert "ACTIVATION_PROBE_PRIOR" in calls[0]
    assert "flock" in calls[0]
    assert not slot.activation_ambiguous


def test_definite_partial_promotion_can_be_compensated_and_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    harness.activation = "failed"

    assert manager.activate_workers().certainty == Certainty.FAILED
    assert manager.compensate_workers().certainty == Certainty.SUCCEEDED
    assert manager.cleanup().certainty == Certainty.SUCCEEDED
    assert any(_operation(script, "compensate") for script in harness.scripts)
    assert not (tmp_path / "state" / RELEASE_ID).exists()


def test_an_ambiguous_activation_keeps_its_backup_and_stage(tmp_path: Path):
    home = tmp_path / "home"
    backup = home / ".local" / "share" / "dgx-monarch" / "backups" / RELEASE_ID / "src"
    backup.mkdir(parents=True)
    calls: list[str] = []
    manager = ReleaseManager(_config(), host_runner=lambda *_args: calls.append("host") or subprocess.CompletedProcess([], 0, "", ""),
                             state_root=tmp_path / "state")
    slot = ReleaseSlot(
        RELEASE_ID, tmp_path / "state" / RELEASE_ID, tmp_path / "state" / RELEASE_ID / "site",
        ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS), remote_staged=1,
        activation_ambiguous=True,
    )
    slot.site.mkdir(parents=True)
    manager.slot = slot

    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert backup.is_dir() and slot.root.is_dir()
    assert calls == []


def test_unconfirmed_remote_cleanup_retains_local_recovery_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    slot = manager.prepare(repo, _metadata(repo, sha))

    def refused_cleanup(config, host, script, timeout):
        if _operation(script, "cleanup"):
            return subprocess.CompletedProcess([], 60, "", "live release")
        return harness.host(config, host, script, timeout)

    manager._host_run = refused_cleanup
    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert slot.root.exists()


def test_cleanup_attempts_every_host_and_preserves_cancellation(tmp_path: Path):
    hosts = (
        HostConfig("one", "tcp://192.0.2.10:26600"),
        HostConfig("two", "tcp://192.0.2.11:26600"),
    )
    config = ClusterConfig(hosts=hosts, transport_security="trusted_fabric")
    calls: list[str] = []
    interrupt = KeyboardInterrupt()

    def host_runner(_config, host, _script, _timeout):
        calls.append(host.name)
        if host.name == "one":
            raise interrupt
        return subprocess.CompletedProcess([], 0, "CLEANED\n", "")

    state = tmp_path / "state"
    root = state / RELEASE_ID
    site = root / "site"
    site.mkdir(parents=True)
    manager = ReleaseManager(config, host_runner=host_runner, state_root=state)
    manager.slot = ReleaseSlot(
        RELEASE_ID, root, site,
        ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS),
        remote_staged=2,
    )
    with pytest.raises(KeyboardInterrupt) as raised:
        manager.cleanup()
    assert raised.value is interrupt
    assert calls == ["one", "two"]
    assert root.exists()


def test_failed_compensation_retains_all_recovery_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    harness.activation = "failed"
    assert manager.activate_workers().certainty == Certainty.FAILED

    original = harness.host
    def failed_compensation(config, host, script, timeout):
        if _operation(script, "compensate"):
            return subprocess.CompletedProcess([], 1, "", "")
        return original(config, host, script, timeout)
    manager._host_run = failed_compensation

    assert manager.compensate_workers().certainty == Certainty.UNKNOWN
    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert manager.slot is not None and manager.slot.root.exists()


def test_keyboard_interrupt_during_compensation_retains_recovery_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    slot = manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    harness.activation = "failed"
    assert manager.activate_workers().certainty == Certainty.FAILED
    interrupt = KeyboardInterrupt()

    def interrupted_compensation(config, host, script, timeout):
        if _operation(script, "compensate"):
            raise interrupt
        return harness.host(config, host, script, timeout)

    manager._host_run = interrupted_compensation
    with pytest.raises(KeyboardInterrupt) as raised:
        manager.compensate_workers()
    assert raised.value is interrupt
    assert slot.activation_ambiguous
    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert slot.root.exists()


def test_compensation_requires_exact_prior_worker_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    slot = manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)
    harness.activation = "failed"
    assert manager.activate_workers().certainty == Certainty.FAILED

    def skewed_prior(config, host, script, timeout):
        if "echo RELEASE_MATCH" in script and not _operation(script, "activate"):
            return subprocess.CompletedProcess([], 1, "", "skewed prior")
        return harness.host(config, host, script, timeout)

    manager._host_run = skewed_prior
    assert manager.compensate_workers().certainty == Certainty.UNKNOWN
    assert slot.activation_ambiguous
    assert manager.cleanup().certainty == Certainty.UNKNOWN


def test_active_unfinalized_release_retains_local_recovery_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    slot = manager.prepare(repo, _metadata(repo, sha))
    _attest_prior(manager, repo, sha)

    assert manager.activate_workers().certainty == Certainty.SUCCEEDED
    assert manager.cleanup().certainty == Certainty.UNKNOWN
    assert slot.root.exists()


def test_finalize_attempts_every_host_before_aggregating_failure(tmp_path: Path):
    hosts = (
        HostConfig("one", "tcp://192.0.2.10:26600"),
        HostConfig("two", "tcp://192.0.2.11:26600"),
    )
    config = ClusterConfig(hosts=hosts, transport_security="trusted_fabric")
    calls: list[str] = []
    def host_runner(_config, host, _script, _timeout):
        calls.append(host.name)
        return subprocess.CompletedProcess([], 1 if host.name == "one" else 0,
                                           "FINALIZED\n", "")
    manager = ReleaseManager(config, host_runner=host_runner)
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    manager.slot = ReleaseSlot(
        RELEASE_ID, tmp_path / "slot", tmp_path / "site", metadata,
        remote_activated=True, installations=_captured(hosts),
    )

    # A finalize that does not answer FINALIZED after the commit is unknown.
    assert manager.finalize().certainty == Certainty.UNKNOWN
    assert calls == ["one", "two"]


def test_finalize_attempts_every_host_and_preserves_cancellation(tmp_path: Path):
    hosts = (
        HostConfig("one", "tcp://192.0.2.10:26600"),
        HostConfig("two", "tcp://192.0.2.11:26600"),
    )
    calls: list[str] = []
    interrupt = KeyboardInterrupt()

    def host_runner(_config, host, _script, _timeout):
        calls.append(host.name)
        if host.name == "one":
            raise interrupt
        return subprocess.CompletedProcess([], 0, "FINALIZED\n", "")

    manager = ReleaseManager(
        ClusterConfig(hosts=hosts, transport_security="trusted_fabric"),
        host_runner=host_runner,
    )
    manager.slot = ReleaseSlot(
        RELEASE_ID, tmp_path / "slot", tmp_path / "site",
        ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS),
        remote_activated=True, installations=_captured(hosts),
    )
    with pytest.raises(KeyboardInterrupt) as raised:
        manager.finalize()
    assert raised.value is interrupt
    assert calls == ["one", "two"]
    assert not manager.slot.finalized


def _finalized_pair(tmp_path: Path, retire_answer):
    hosts = (HostConfig("one", "tcp://192.0.2.10:26600"), HostConfig("two", "tcp://192.0.2.11:26600"))
    calls: list[tuple[str, str, int]] = []

    def host_runner(_config, host, script, timeout):
        for operation in ("finalize", "retire"):
            if _operation(script, operation):
                calls.append((operation, host.name, timeout))
        if _operation(script, "retire"):
            return retire_answer(host, script, timeout)
        return subprocess.CompletedProcess([], 0, "FINALIZED\n", "")

    manager = ReleaseManager(ClusterConfig(hosts=hosts, transport_security="trusted_fabric"), host_runner=host_runner)
    manager.slot = ReleaseSlot(
        RELEASE_ID, tmp_path / "slot", tmp_path / "site", ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS),
        remote_activated=True, installations=_captured(hosts),
    )
    return manager, calls


def test_retirement_runs_after_finalize_on_every_host_and_counts_only_what_was_removed(tmp_path: Path, capsys):
    removed = "REMOVED u-cccccccccccc-dddddddddddddddd 1000\nREMOVED u-dddddddddddd-eeeeeeeeeeeeeeee 2000\n"

    def answer(host, _script, timeout):
        if host.name == "one":
            return subprocess.CompletedProcess([], 0, removed + "RETIRED 2 1 0\n", "")
        # The second host's helper removed one slot before its connection was lost.
        raise subprocess.TimeoutExpired([], timeout, output="REMOVED u-111111111111-2222222222222222 500\n")

    manager, calls = _finalized_pair(tmp_path, answer)
    assert manager.finalize() == OperationResult(Certainty.SUCCEEDED)
    assert [call[:2] for call in calls] == [("finalize", "one"), ("finalize", "two")]
    capsys.readouterr()
    result = manager.retire_releases()
    assert result == OperationResult(Certainty.UNKNOWN, counts={
        "releases_retired": 3, "bytes_retired": 3500, "releases_not_retired": 1, "hosts_retire_unconfirmed": 1})
    # The call allows twice the helper's own budget, lock wait included.
    assert {call[2] for call in calls if call[0] == "retire"} == {240}
    err = capsys.readouterr().err
    assert "1 old release slots on one were not removed this time" in err
    assert "on two was not confirmed after 1 were removed; some may remain" in err


@pytest.mark.parametrize(("stdout", "returncode", "confirmed", "not_removed"), [
    ("REMOVED u-cccccccccccc-dddddddddddddddd 5\nRETIRED 1 1 2\n", 0, True, 3),  # one failed, two held back
    ("REMOVED u-cccccccccccc-dddddddddddddddd 5\nRETIRED 2 0 0\n", 0, False, 0),  # a removal line went missing
    ("REMOVED u-cccccccccccc-dddddddddddddddd 5\nRETIRED 1 0 0\n", 1, False, 0),
    ("REMOVED u-cccccccccccc-dddddddddddddddd 5\n", 0, False, 0),
])
def test_a_host_confirms_its_retirement_only_with_a_matching_closing_line(stdout, returncode, confirmed, not_removed):
    from dgx_monarch.cli.update_retirement import _read

    outcome = _read(stdout, returncode)
    assert (outcome.confirmed, outcome.removed, outcome.bytes, outcome.not_removed) == (confirmed, 1, 5, not_removed)


@pytest.mark.parametrize(("line", "why"), [
    ("HELD hidden 4242 (sftp-server)",
     " (process 4242 (sftp-server) does not show which files it has open, so it may use any of them)"),
    ("HELD hidden 2718 ((sd-pam))",
     " (process 2718 ((sd-pam)) does not show which files it has open, so it may use any of them)"),
    ("HELD used 4242 (python3)", " (process 4242 (python3) uses one)"),
    ("HELD time", " (the time for removals ran out)"),
    ("HELD changed", " (the installation or its Worker could not be confirmed again before a removal)"),
    ("HELD leftover", " (what an earlier removal left of the same slot is still there)"),
    ("HELD unseen", " (this host hides the processes you may not inspect, so one may use any of them)"),
    ("HELD failed", " (a rename or a removal failed, for example on a file that is not yours)"),
    ("HELD something a later version says", ""),
    ("HELD hidden 4242 (\x1b[31mred)", ""),
])
def test_slots_that_stayed_say_what_held_them_and_never_unsettle_the_update(tmp_path: Path, capsys, line, why):
    """A cleanup put off is no failed update: the host confirmed it, and the next update cleans up."""
    from dgx_monarch.cli.update_retirement import retirement_status

    manager, _ = _finalized_pair(
        tmp_path, lambda _host, _script, _timeout: subprocess.CompletedProcess([], 0, f"{line}\nRETIRED 0 0 2\n", ""))
    assert manager.finalize() == OperationResult(Certainty.SUCCEEDED)
    capsys.readouterr()
    result = manager.retire_releases()
    assert result == OperationResult(Certainty.SUCCEEDED, counts={
        "releases_retired": 0, "bytes_retired": 0, "releases_not_retired": 4, "hosts_retire_unconfirmed": 0})
    assert retirement_status(result) == "partial"
    assert capsys.readouterr().err.splitlines() == [
        f"2 old release slots on {name} were not removed this time{why}; the next update tries again" for name in ("one", "two")]


@pytest.mark.parametrize("unsettled", ["ambiguous", "uncaptured"])
def test_retirement_runs_on_no_host_after_an_ambiguous_activation_or_without_captures(tmp_path: Path, unsettled):
    def never(_host, _script, _timeout):
        raise AssertionError("retirement must not reach a host")

    manager, calls = _finalized_pair(tmp_path, never)
    assert manager.finalize().certainty == Certainty.SUCCEEDED
    if unsettled == "ambiguous":
        manager.slot = replace(manager.slot, activation_ambiguous=True)
    else:
        manager.slot = replace(manager.slot, installations={})
    assert manager.retire_releases() == OperationResult(Certainty.UNKNOWN)
    assert not [call for call in calls if call[0] == "retire"]


def test_retirement_needs_every_host_finalized_and_a_stop_ends_only_it(tmp_path: Path, capsys):
    def stopped(_host, _script, _timeout):
        raise KeyboardInterrupt

    manager, calls = _finalized_pair(tmp_path, stopped)
    assert manager.retire_releases() == OperationResult(Certainty.UNKNOWN)  # finalize has not run
    assert manager.finalize().certainty == Certainty.SUCCEEDED
    result = manager.retire_releases()
    assert result.certainty == Certainty.UNKNOWN and result.counts["hosts_retire_unconfirmed"] == 2
    assert [call[:2] for call in calls if call[0] == "retire"] == [("retire", "one")]
    assert "was stopped; some may remain" in capsys.readouterr().err


def test_the_activation_report_names_a_linked_prior_release_by_its_full_path(capsys):
    from dgx_monarch.cli.update_release_report import report_activation

    hosts = (HostConfig("one", "tcp://192.0.2.10:26600"), HostConfig("two", "tcp://192.0.2.11:26600"))
    slot = SimpleNamespace(token=RELEASE_ID, activation_attempted=1, installations={"one": {
        "home": "/home/user", "live": {"kind": "symlink", "target": "releases/u-aaaaaaaaaaaa-bbbbbbbbbbbbbbbb/site"}}})
    report_activation(hosts, slot, Certainty.UNKNOWN)
    err = capsys.readouterr().err
    prior = "/home/user/.local/share/dgx-monarch/releases/u-aaaaaaaaaaaa-bbbbbbbbbbbbbbbb/site"
    assert f"a link to {prior}" in err
    # The condition quotes the link's own text, which plain readlink prints byte for byte.
    raw = "releases/u-aaaaaaaaaaaa-bbbbbbbbbbbbbbbb/site"
    assert f"if `readlink ~/.local/share/dgx-monarch/src` prints {raw}, `dgxm up`" in err


def test_the_activation_report_condition_matches_what_readlink_prints(tmp_path: Path, capsys):
    """The snapshot records os.readlink's text; the report must quote that text, not a resolved path."""
    from dgx_monarch.cli.update_release_report import report_activation

    home = tmp_path / "home"
    real = tmp_path / "data" / "releases" / "u-aaaaaaaaaaaa-bbbbbbbbbbbbbbbb" / "site"
    real.mkdir(parents=True)
    link = home / ".local" / "share" / "dgx-monarch" / "src"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "data" / "releases" / ".." / "releases" / real.parent.name / "site")
    printed = subprocess.run(["readlink", str(link)], capture_output=True, text=True, check=True).stdout.strip()
    hosts = (HostConfig("one", "tcp://192.0.2.10:26600"),)
    slot = SimpleNamespace(token=RELEASE_ID, activation_attempted=1, installations={"one": {
        "home": str(home), "live": {"kind": "symlink", "target": os.readlink(link)}}})
    report_activation(hosts, slot, Certainty.UNKNOWN)
    assert f"prints {printed}, `dgxm up`" in capsys.readouterr().err


def _captured(hosts) -> dict[str, dict]:
    unit = base64.b64encode(b"prior unit\n").decode()
    return {
        host.name: {"unit": unit, "mode": 0o600, "site_packages": "", "live": {"kind": "directory", "target": ""}}
        for host in hosts
    }


@pytest.mark.parametrize("unsafe_context", [False, True])
def test_pin_conflict_details_are_local_and_absent_from_receipt(monkeypatch, tmp_path, unsafe_context):
    from dgx_monarch.cli.update_pin_diagnostic import PinDiagnostic

    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    root, site = tmp_path / "release", tmp_path / "release/site"
    site.mkdir(parents=True)
    cleaned = []
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        prepare=lambda *_args: SimpleNamespace(root=root, site=site, remote_staged=1),
        cleanup=lambda: cleaned.append(True) or OperationResult(Certainty.SUCCEEDED),
    )
    pins = _PinHarness()
    pins.live = "target"
    distribution = "ultralytics\x1b[31m" if unsafe_context else "ultralytics"
    path = "tests/\nspoof.py" if unsafe_context else "tests/__init__.py"
    pins.last_diagnostic = PinDiagnostic("pinned_payload_claim", distribution, path)
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=pins, worktree_root=tmp_path / "worktrees",
    )
    monkeypatch.setattr(ops, "resolve_target", lambda _ref: sha)
    monkeypatch.setattr(ops, "activity_snapshot", lambda: ActivitySnapshot(False, False, 0, 0))
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: True)

    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)

    assert result.code == "driver_pin_drift" and result.exit_code == 2
    if unsafe_context:
        assert "ultralytics" not in result.message and "spoof" not in result.message
        assert "\x1b" not in result.message and "\n" not in result.message
    else:
        assert "ultralytics" in result.message and "tests/__init__.py" in result.message
    receipt = json.dumps(result.receipt)
    assert result.receipt["notes"][0] == "driver_pin_drift"
    assert "ultralytics" not in receipt and "tests/__init__.py" not in receipt
    assert str(tmp_path) not in receipt
    assert cleaned == [True]
    assert not list((tmp_path / "worktrees").glob("update-*"))


def test_attest_prior_names_every_host_whose_release_differs_without_an_ownership_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """A Worker whose payload digest differs prints no refusal line; the real
    attest_prior still records its host, so prior_worker_drift can name it."""
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    manager.prepare(repo, _metadata(repo, sha))
    answer = harness.host

    def host(config, host_config, script, timeout):
        if "echo RELEASE_MATCH" in script and not _operation(script, "snapshot"):
            return subprocess.CompletedProcess([], 1, "payload digest differs\n", "")
        return answer(config, host_config, script, timeout)

    manager._host_run = host
    first = manager.config.hosts[0]
    manager.config = replace(manager.config, hosts=(
        first, replace(first, name="remote-b", address="tcp://192.0.2.9:26600")))
    assert not manager.attest_prior(_metadata(repo, sha), "d" * 64)
    assert manager.prior_refusals == [(first.name, None), ("remote-b", None)]


def test_attest_prior_names_a_host_whose_installation_did_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """A host whose installation snapshot fails stops the attestation before
    any release check; it is still named, and a host that answered is not."""
    repo, sha = _checkout(tmp_path)
    harness = _HostHarness()
    manager = _manager(tmp_path, monkeypatch, harness)
    manager.prepare(repo, _metadata(repo, sha))
    answer = harness.host

    def host(config, host_config, script, timeout):
        if host_config.name == "remote-b" and _operation(script, "snapshot"):
            return subprocess.CompletedProcess([], 1, "", "no answer")
        return answer(config, host_config, script, timeout)

    manager._host_run = host
    first = manager.config.hosts[0]
    manager.config = replace(manager.config, hosts=(
        first, replace(first, name="remote-b", address="tcp://192.0.2.9:26600")))
    assert not manager.attest_prior(_metadata(repo, sha), "d" * 64)
    assert manager.prior_refusals == [("remote-b", None)]
