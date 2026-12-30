from __future__ import annotations

import ast
import itertools
import json
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch import __version__
from dgx_monarch.cli import lifecycle, lifecycle_scripts, update_command, update_entrypoint
from dgx_monarch.cli.receipt_sanitize import sanitize_note
from dgx_monarch.cli.update_end_state import END_STATES, NOT_SENT, activation_not_sent, activation_stop
from dgx_monarch.cli.update_lock import UpdateLock
from dgx_monarch.cli.update_receipt import interrupted_result
from dgx_monarch.cli.update_release import ReleaseMetadata, ReleaseSlot
from dgx_monarch.cli.update_transaction import (
    FAILURE_CAUSES,
    ActivitySnapshot,
    Certainty,
    ExactReadback,
    OperationResult,
    RepoSnapshot,
    StagedRelease,
    UpdatePreconditionError,
)
from dgx_monarch.config import ClusterConfig, HostConfig
from update_command_helpers import (  # noqa: F401  # autouse fixture import.
    DEPS,
    RELEASE_ID,
    SOURCE,
    _checkout,
    _config,
    _isolated_update_locks,
    _run,
    _stage,
)


@pytest.fixture
def tmp_path():
    """A private folder whose every parent is safe, whatever pytest's temp root inherits.

    The receipt preflight refuses a folder any parent of which another account
    could write, and a host's temp root can sit under a group-writable folder.
    /var/tmp is root's and sticky on every Linux host, so the test builds its
    own 0700 folder there and removes it afterwards.
    """
    with tempfile.TemporaryDirectory(dir="/var/tmp", prefix="dgxm-test-") as path:
        yield Path(path)


def test_checkout_inspection_binds_version_pin_dependencies_and_tracked_source(tmp_path: Path):
    repo, sha = _checkout(tmp_path)

    metadata, dependencies = update_command._inspect_checkout(repo, sha)

    assert metadata.target_sha == sha
    assert metadata.version == __version__
    assert metadata.torchmonarch_pin == "0.6.0"
    assert len(metadata.source_manifest) == 64
    assert len(metadata.dependency_manifest) == 64
    assert dependencies[0] == "torchmonarch==0.6.0"


def test_checkout_inspection_rejects_dependency_mirror_and_source_drift(tmp_path: Path):
    repo, sha = _checkout(tmp_path)
    (repo / "requirements.txt").write_text("torchmonarch==0.6.0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="requirements"):
        update_command._inspect_checkout(repo, sha)

    _run("git", "checkout", "--", "requirements.txt", cwd=repo)
    (repo / "src" / "dgx_monarch" / "untracked.py").write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="tracked commit"):
        update_command._inspect_checkout(repo, sha)


def test_repo_snapshot_detects_dirty_and_hidden_index_state(tmp_path: Path):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    config = ClusterConfig(source=str(config_path))
    ops = update_command.SystemUpdateOps(repo, config, release_manager=SimpleNamespace())

    assert ops.repo_snapshot(sha) == RepoSnapshot(sha, True, True)
    (repo / "untracked.txt").write_text("dirty", encoding="utf-8")
    assert ops.repo_snapshot(sha).clean is False
    (repo / "untracked.txt").unlink()
    _run("git", "update-index", "--assume-unchanged", "requirements.txt", cwd=repo)
    assert ops.repo_snapshot(sha).clean is False


def test_the_real_ops_and_the_studio_wrapper_both_reach_the_release_retirement(tmp_path: Path):
    """The transaction calls retire_releases on what the CLI and Studio pass it; both reach the release manager."""
    from dgx_monarch.cli.update_retirement import retire_after_finalize
    from dgx_monarch.studio.management_update import ReviewedUpdate

    retired = OperationResult(Certainty.SUCCEEDED, counts={"releases_retired": 2})
    calls: list[str] = []
    manager = SimpleNamespace(retire_releases=lambda: calls.append("retire") or retired)
    config = ClusterConfig(source=str(tmp_path / "cluster.toml"))
    ops = update_command.SystemUpdateOps(tmp_path, config, release_manager=manager)
    staged = SimpleNamespace()
    assert retire_after_finalize(ops, staged) == retired
    assert retire_after_finalize(ReviewedUpdate(ops, {}), staged) == retired
    assert calls == ["retire", "retire"]


def test_repo_snapshot_rechecks_exact_cluster_config_bytes(tmp_path: Path):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=SimpleNamespace()
    )
    config_path.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="config changed"):
        ops.repo_snapshot(sha)


def test_repo_snapshot_refuses_a_partial_target_before_probing_the_prior_workers(tmp_path: Path):
    """The full-commit check reads only the string, so a partial target fails before the remote prior-release probe."""
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    probed: list[str] = []
    release = SimpleNamespace(
        slot=SimpleNamespace(prior_metadata=object(), remote_activated=False),
        prior_hosts_match=lambda: probed.append("prior_hosts_match") or False,
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release
    )

    with pytest.raises(RuntimeError, match=r"^update target is not a full commit$"):
        ops.repo_snapshot("not-a-sha")
    assert probed == []


def test_repo_snapshot_rechecks_exact_prior_workers_before_stop(tmp_path: Path):
    repo, sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    release = SimpleNamespace(
        slot=SimpleNamespace(prior_metadata=object(), remote_activated=False),
        prior_hosts_match=lambda: False,
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release
    )

    with pytest.raises(UpdatePreconditionError, match="worker release changed") as raised:
        ops.repo_snapshot(sha)

    assert raised.value.code == "prior_worker_changed"


@pytest.mark.parametrize(
    ("status_coverage", "source_coverage"),
    [(1, 2), (True, 2), (2, True), ("2", 2), (2, None)],
)
def test_exact_readback_requires_complete_typed_rank_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status_coverage: object, source_coverage: object,
):
    repo, sha = _checkout(tmp_path)
    metadata = update_command._inspect_checkout(repo, sha)[0]
    staged = _stage(metadata, ranks=2)
    ops = object.__new__(update_command.SystemUpdateOps)
    ops._checkout = repo
    ops._prior_sha = sha
    ops._config_current = lambda: True
    monkeypatch.setattr(update_command, "repository_snapshot", lambda *_: RepoSnapshot(sha, True, True))
    ops._releases = SimpleNamespace(readback_hosts=lambda: True)
    ops._target_site = lambda: repo / "src"
    ops._site_matches = lambda _site, _stage: True
    ops._pins = SimpleNamespace(target_matches_site=lambda _site: True)
    ops._smoke = {
        "result": "PASS",
        "world": 2,
        "data_parallel": 2,
        "nccl": True,
        "status_rank_coverage": status_coverage,
        "source_rank_coverage": source_coverage,
        "source_manifest_sha256": metadata.source_manifest,
        "source_cohort_boundaries": 2,
        "owned_procmeshes": 1,
        "teardown_confirmed": True,
    }
    monkeypatch.setattr(update_command, "_inspect_checkout", lambda *_args: (metadata, ()))

    readback = ops.exact_readback(staged)

    assert readback.certainty is Certainty.FAILED
    assert readback.ranks_matched == 0


def test_activity_is_ambiguous_for_unconfirmed_comfy_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    config = _config()
    ops = update_command.SystemUpdateOps(repo, config, release_manager=SimpleNamespace())
    monkeypatch.setattr(update_command.comfy_ports, "find_comfy_ports", lambda: {9000: 123})
    monkeypatch.setattr(
        update_command.comfy_ports, "driver_probe", lambda *_args: (None, True))
    monkeypatch.setattr(update_command, "_comfy_candidate_count", lambda: 1)
    monkeypatch.setattr(ops, "_marked_actor_count", lambda: 0)

    snapshot = ops.activity_snapshot()

    assert snapshot == ActivitySnapshot(True, None, None, 0)
    assert snapshot.blockers() == ("comfy_running",)


def test_activity_is_ambiguous_when_comfy_process_enumeration_is_denied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    ops = update_command.SystemUpdateOps(repo, _config(), release_manager=SimpleNamespace())
    monkeypatch.setattr(update_command.comfy_ports, "find_comfy_ports", lambda: {8188: None})
    monkeypatch.setattr(
        update_command.comfy_ports, "driver_probe", lambda *_args: (None, True))
    monkeypatch.setattr(update_command, "_comfy_candidate_count", lambda: None)
    monkeypatch.setattr(ops, "_marked_actor_count", lambda: 0)

    assert ops.activity_snapshot().blockers() == ("activity_unknown",)


def test_marked_actor_report_is_read_only_and_counts_every_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    ops = update_command.SystemUpdateOps(repo, _config(), release_manager=SimpleNamespace())
    payload = json.dumps({"candidates": [{"pid": 1}, {"pid": 2}]}) + "\n"
    scripts: list[str] = []

    def run_host(_config, _host, script, timeout=60):
        scripts.append(script)
        return subprocess.CompletedProcess([], 0, payload, "")

    monkeypatch.setattr(lifecycle, "run_on_host", run_host)

    assert ops._marked_actor_count() == 2
    assert "--report" in scripts[0]
    assert "--sweep" not in scripts[0]


@pytest.mark.parametrize(("hosts", "limit_s"), [(1, 180), (2, 225), (5, 450)])
def test_start_uses_target_subprocess_without_resyncing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hosts: int, limit_s: int
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        slot=ReleaseSlot(
            RELEASE_ID, tmp_path / "slot", target_site, metadata,
            remote_activated=True,
        ),
    )
    calls: list[list[str]] = []
    environments: list[dict[str, str]] = []
    limits: list[float] = []

    def runner(argv, **kwargs):
        calls.append(list(argv))
        environments.append(kwargs["env"])
        limits.append(kwargs["timeout"])
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    monkeypatch.setattr(
        lifecycle,
        "up",
        lambda *_args, **_kwargs: pytest.fail("loaded lifecycle.up must not start target code"),
    )
    fleet = tuple(HostConfig(f"worker-{n}", f"tcp://192.0.2.{n}:26600") for n in range(1, hosts + 1))
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path), hosts=fleet), command_runner=runner,
        release_manager=release,
    )

    assert ops.start_target_workers(_stage(metadata)).certainty == Certainty.SUCCEEDED
    # The child runs the target site's own entry point; what it passes to
    # `up` is that function's contract, pinned by the start_target_main test below.
    assert "start_target_main" in calls[0][2]
    assert str(config_path) == calls[0][3]
    assert calls[0][4] == RELEASE_ID
    assert environments[0]["PYTHONPATH"] == str(target_site)
    # The child starts one host after the other, so more hosts need more time.
    assert limits == [limit_s]


@pytest.mark.parametrize(("ended", "certainty", "said"), [
    (0, Certainty.SUCCEEDED, "  worker-1: worker listening"),
    (1, Certainty.FAILED, "  worker-2: a drop-in changes this service; nothing was started"),
    (75, Certainty.UNKNOWN, "  worker-2: UNKNOWN (lifecycle transport unavailable)"),
    # What the child had said when its time ran out names the host it was at.
    (subprocess.TimeoutExpired, Certainty.UNKNOWN, "  worker-2: starting the Worker (can take up to 60 s)"),
])
def test_what_the_start_child_says_of_each_host_reaches_the_terminal(
    tmp_path: Path, capsys, ended, certainty: Certainty, said: str
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        slot=ReleaseSlot(RELEASE_ID, tmp_path / "slot", tmp_path, metadata, remote_activated=True),
        ensure_supported=lambda: None,
    )

    def runner(argv, **kwargs):
        if isinstance(ended, int):
            return subprocess.CompletedProcess(list(argv), ended, said + "\n", "")
        raise ended(list(argv), kwargs["timeout"], output=(said + "\n").encode())

    ops = update_command.SystemUpdateOps(repo, ClusterConfig(source=str(config_path)), command_runner=runner,
                                         release_manager=release)
    assert ops.start_target_workers(_stage(metadata)).certainty == certainty
    streams = capsys.readouterr()
    assert (streams.out, streams.err) == ("", said + "\n")


@pytest.mark.parametrize(
    ("returncode", "certainty"),
    # A signalled child never observed its own outcome: -2 is SIGINT, -15
    # SIGTERM, -9 SIGKILL (what the OOM killer sends); none is a definite failed start.
    [(1, Certainty.FAILED), (75, Certainty.UNKNOWN), (-2, Certainty.UNKNOWN),
     (-15, Certainty.UNKNOWN), (-9, Certainty.UNKNOWN)],
)
def test_target_start_subprocess_preserves_lifecycle_certainty(
    tmp_path: Path, returncode: int, certainty: Certainty
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        slot=ReleaseSlot(
            RELEASE_ID, tmp_path / "slot", target_site, metadata,
            remote_activated=True,
        ),
        ensure_supported=lambda: None,
    )
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(source=str(config_path)),
        command_runner=lambda argv, **_kwargs: subprocess.CompletedProcess(
            list(argv), returncode, "", ""
        ),
        release_manager=release,
    )

    assert ops.start_target_workers(_stage(metadata)).certainty == certainty


@pytest.mark.parametrize("hosts", [1, 2, 4])
def test_target_start_outlasts_a_silent_start_on_every_host(tmp_path: Path, hosts: int):
    """The child starts the hosts in turn, so a limit short of their sum leaves the last ones stopped."""
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        slot=ReleaseSlot(RELEASE_ID, tmp_path / "slot", target_site, metadata, remote_activated=True),
    )
    limits: list[float] = []

    def runner(argv, **kwargs):
        limits.append(kwargs["timeout"])
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    config = ClusterConfig(
        source=str(config_path),
        hosts=tuple(HostConfig(f"worker-{n}", f"tcp://192.0.2.{n + 1}:26600") for n in range(hosts)),
    )
    ops = update_command.SystemUpdateOps(repo, config, command_runner=runner, release_manager=release)
    assert ops.start_target_workers(_stage(metadata)).certainty == Certainty.SUCCEEDED
    one = lifecycle_scripts.start_run_timeout_s("u-0123456789ab-0123456789abcdef")
    assert limits == [max(180, (hosts + 1) * one)] and limits[0] >= hosts * one + 30


def test_target_start_without_exact_active_generation_makes_no_mutation(tmp_path: Path):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    calls: list[list[str]] = []
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    invalid_generation = "not-a-generation"
    release = SimpleNamespace(
        slot=SimpleNamespace(
            token=invalid_generation,
            site=tmp_path / "target-site",
            metadata=metadata,
            remote_activated=True,
        ),
        ensure_supported=lambda: None,
    )
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(source=str(config_path)),
        command_runner=lambda argv, **_kwargs: calls.append(list(argv))
        or subprocess.CompletedProcess(list(argv), 0, "", ""),
        release_manager=release,
    )

    assert ops.start_target_workers(_stage(metadata)).certainty == Certainty.UNKNOWN
    assert calls == []


def test_prior_restart_uses_the_exact_compensated_transaction_generation(tmp_path: Path):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    slot = ReleaseSlot(
        RELEASE_ID,
        tmp_path / "slot",
        tmp_path / "site",
        metadata,
        prior_metadata=metadata,
        remote_activated=False,
        activation_ambiguous=False,
    )
    calls: list[str] = []
    release = SimpleNamespace(
        slot=slot, ensure_supported=lambda: None,
        start_prior_workers=lambda generation: calls.append(generation) or OperationResult(Certainty.SUCCEEDED),
    )
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(source=str(config_path)),
        release_manager=release,
    )

    assert ops.start_prior_workers(_stage(metadata)).certainty == Certainty.SUCCEEDED
    assert calls == [RELEASE_ID]


@pytest.mark.parametrize(
    ("remote_activated", "activation_ambiguous", "has_prior"),
    [(True, False, True), (False, True, True), (False, False, False)],
)
def test_prior_restart_without_exact_compensated_authority_makes_no_mutation(
    tmp_path: Path,
    remote_activated: bool,
    activation_ambiguous: bool,
    has_prior: bool,
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    slot = ReleaseSlot(
        RELEASE_ID,
        tmp_path / "slot",
        tmp_path / "site",
        metadata,
        prior_metadata=metadata if has_prior else None,
        remote_activated=remote_activated,
        activation_ambiguous=activation_ambiguous,
    )
    calls: list[list[str]] = []
    release = SimpleNamespace(slot=slot, ensure_supported=lambda: None)
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(source=str(config_path)),
        command_runner=lambda argv, **_kwargs: calls.append(list(argv))
        or subprocess.CompletedProcess(list(argv), 0, "", ""),
        release_manager=release,
    )

    assert ops.start_prior_workers(_stage(metadata)).certainty == Certainty.UNKNOWN
    assert calls == []


@pytest.mark.parametrize(
    "certainty",
    [Certainty.SUCCEEDED, Certainty.FAILED, Certainty.UNKNOWN],
)
def test_worker_stop_preserves_release_manager_certainty(
    tmp_path: Path, certainty: Certainty,
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(source=str(config_path)),
        release_manager=SimpleNamespace(stop_prior_workers=lambda: OperationResult(certainty)),
    )

    assert ops.stop_workers().certainty == certainty


def test_worker_stop_adapter_has_no_release_switch_or_restart_side_effects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    release = SimpleNamespace(
        compensate_workers=lambda: pytest.fail("stop must not switch releases"),
        activate_workers=lambda: pytest.fail("stop must not activate a release"),
    )
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(source=str(config_path)),
        release_manager=release,
    )
    events: list[str] = []
    release.stop_prior_workers = lambda: events.append("stop_prior_workers") or OperationResult(Certainty.SUCCEEDED)

    assert ops.stop_workers().certainty == Certainty.SUCCEEDED
    assert events == ["stop_prior_workers"]


def test_started_worker_stop_is_bound_to_exact_active_release_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        slot=ReleaseSlot(
            RELEASE_ID, tmp_path / "slot", tmp_path / "site", metadata,
            remote_activated=True,
        )
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
    )
    generations: list[str] = []
    monkeypatch.setattr(
        lifecycle,
        "down_if_generation",
        lambda _config, generation: generations.append(generation) or True,
    )
    monkeypatch.setattr(
        lifecycle,
        "down",
        lambda _config: pytest.fail("generation settlement must not use generic down"),
    )

    assert ops.stop_started_workers(_stage(metadata)).certainty == Certainty.SUCCEEDED
    assert generations == [RELEASE_ID]


def test_started_worker_stop_refuses_staged_identity_drift_without_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        slot=ReleaseSlot(
            RELEASE_ID, tmp_path / "slot", tmp_path / "site", metadata,
            remote_activated=True,
        )
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
    )
    monkeypatch.setattr(
        lifecycle,
        "down_if_generation",
        lambda *_args: pytest.fail("identity drift grants no stop authority"),
    )

    drifted = _stage(replace(metadata, source_manifest="c" * 64))
    assert ops.stop_started_workers(drifted).certainty == Certainty.UNKNOWN


class _HappyOps:
    def resolve_target(self, _target): return "2" * 40
    def repo_snapshot(self, _target): return RepoSnapshot("1" * 40, True, True)
    def activity_snapshot(self): return ActivitySnapshot(False, False, 0, 0)
    def stage(self, _target):
        return StagedRelease("2" * 40, "0.5.0", "0.7.0", SOURCE, DEPS, True, True, True, True, 1, 1, 1)
    def confirm(self, _stage): return True
    def recheck_dependencies(self): pass
    def stop_workers(self): return OperationResult(Certainty.SUCCEEDED)
    def stop_started_workers(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def activate(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def compensate(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def start_target_workers(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def start_prior_workers(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def doctor(self): return OperationResult(Certainty.SUCCEEDED)
    def cluster_smoke(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def exact_readback(self, stage):
        return ExactReadback(Certainty.SUCCEEDED, 1, 1, stage.target_sha, stage.version, stage.torchmonarch_pin, stage.source_manifest)
    def commit_driver(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def prior_driver_readback(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def finalize(self, _stage): return OperationResult(Certainty.SUCCEEDED)
    def cleanup_stage(self, _stage): return OperationResult(Certainty.SUCCEEDED)


def test_command_publishes_sanitized_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    destination = tmp_path / "receipts" / "update.json"

    rc = update_command.run_verified_update(
        ClusterConfig(), repo=tmp_path, assume_yes=True,
        receipt_path=destination, ops=_HappyOps(),
    )

    assert rc == 0
    receipt = json.loads(destination.read_text(encoding="ascii"))
    assert receipt["operation"] == "update"
    assert receipt["status"] == "succeeded"
    assert receipt["notes"][:2] == ["updated", "verified update completed"]
    assert capsys.readouterr().out == f"verified update completed\nreceipt: {destination}\n"


_FAILED, _UNKNOWN = OperationResult(Certainty.FAILED), OperationResult(Certainty.UNKNOWN)


def _raises(error: BaseException):
    def operation(*_args):
        raise error

    return operation


@pytest.mark.parametrize(("code", "operation", "answer"), [
    ("cancelled", "confirm", lambda _stage: False),
    *((code, "recheck_dependencies", _raises(UpdatePreconditionError(code, "a check before the first stop"))) for code in (
        "worker_address_taken", "worker_address_unread", "worker_start_refused", "worker_start_unread")),
    ("stop_unknown", "stop_workers", lambda: _UNKNOWN),
    ("activation_not_sent", "activate", lambda _stage: activation_not_sent("config_changed", 1)),
    ("activation_unknown", "activate", lambda _stage: _UNKNOWN),
    ("start_failed", "start_target_workers", lambda _stage: _FAILED),
    ("start_unknown", "start_target_workers", lambda _stage: _UNKNOWN),
    ("cluster_smoke_unknown", "cluster_smoke", lambda _stage: _UNKNOWN),
    ("finalize_unknown", "finalize", lambda _stage: _UNKNOWN),
    ("operation_exception", "activate", _raises(RuntimeError("a fault"))),
])
def test_an_update_that_ends_short_shows_its_code_beside_the_message_and_in_the_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], code: str, operation: str, answer
):
    """TROUBLESHOOTING entry 118 sorts its cases by this code, and the end sentence points there "for this code"."""
    destination = tmp_path / "receipts" / "update.json"
    ops = _HappyOps()
    setattr(ops, operation, answer)

    assert update_command.run_verified_update(
        ClusterConfig(), repo=tmp_path, assume_yes=False, receipt_path=destination, ops=ops) != 0

    notes = json.loads(destination.read_text(encoding="ascii"))["notes"]
    printed = capsys.readouterr().err.splitlines()
    assert notes[0] == code
    assert printed[-2].startswith(f"{code}: {notes[1]}") and printed[-1] == f"receipt: {destination}"
    entries = (Path(__file__).parents[1] / "docs" / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
    entry = entries.split("\n## 118. ", 1)[1].split("\n## ", 1)[0]
    assert code == "cancelled" or f"`{code}`" in entry


def _every_code_in_the_source() -> set[str]:
    """The first argument of every refusal in the updater's files, and what they assign to ``code``."""
    parts = {"name": ("doctor", "cluster_smoke"), "cause": tuple(FAILURE_CAUSES), "suffix": ("failed", "unknown")}
    # What the source passes on by another name: its values, asked where they come from.
    codes = {activation_stop(cause)[0] for cause in ("", *NOT_SENT)} | {
        blocker for values in itertools.product((True, False, None), (True, False, None), (1, 0, None), (1, 0, None))
        for blocker in ActivitySnapshot(*values).blockers()}
    for path in Path(update_command.__file__).parent.glob("update_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            code = None
            if isinstance(node, ast.Call) and node.args and getattr(node.func, "id", "") in (
                    "UpdatePreconditionError", "_Abort", "StageFailure"):
                code = node.args[0]
            elif isinstance(node, ast.Assign):
                target, value = node.targets[0], node.value
                if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
                    target, value = target.elts[0], value.elts[0]
                code = value if getattr(target, "id", "") == "code" else None
            if isinstance(code, ast.Constant):
                codes.add(code.value)
            elif isinstance(code, ast.JoinedStr):
                pieces = [(piece.value,) if isinstance(piece, ast.Constant) else parts[piece.value.id]
                          for piece in code.values]
                codes.update(map("".join, itertools.product(*pieces)))
    return codes


def test_the_receipt_keeps_every_code_that_an_update_can_end_with_and_still_hides_a_host():
    codes = _every_code_in_the_source()
    assert {"updated", "worker_start_refused", "comfy_running", "activation_not_sent", "stop_unknown",
            "cluster_smoke_timed_out", "operation_interrupted", "stage_failed"} <= codes and len(codes) > 50
    assert {code: sanitize_note(code) for code in codes} == {code: code for code in codes}
    for host in ("worker_1", "worker_start", "worker_start_refused_2", "worker_start_refused.lan", "Worker_Start_Refused",
                 "node_worker_start_refused", "spark-worker_start_refused"):
        assert sanitize_note(f"no answer from {host}") == "no answer from [network identity redacted]"


class _TakenDuringUpdate(_HappyOps):
    def __init__(self, path: Path) -> None:
        self.path = path

    def finalize(self, _stage):
        self.path.write_text("keep", encoding="utf-8")
        return OperationResult(Certainty.SUCCEEDED)


def test_command_returns_failure_when_receipt_is_taken_during_the_update(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """A path taken after the early check still never loses its file; the update says so."""
    destination = tmp_path / "receipt.json"

    rc = update_command.run_verified_update(
        ClusterConfig(), repo=tmp_path, assume_yes=True,
        receipt_path=destination, ops=_TakenDuringUpdate(destination),
    )

    assert rc == 1
    assert destination.read_text(encoding="utf-8") == "keep"
    assert capsys.readouterr().err == "verified update completed; receipt publication failed: FileExistsError\n"


def test_command_says_a_receipt_whose_folder_close_failed_may_be_on_disk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """The receipt was published before its folder's close failed: not 'failed', but check before retrying."""
    from dgx_monarch.cli import operator_receipt

    destination = tmp_path / "receipts" / "update.json"
    real_close = os.close
    failed = {"close": False}

    def failing_close(fd: int) -> None:
        if not failed["close"] and destination.exists() and os.path.samefile(f"/proc/self/fd/{fd}", destination.parent):
            failed["close"] = True
            real_close(fd)
            raise OSError(5, "simulated close EIO")
        real_close(fd)

    monkeypatch.setattr(operator_receipt.os, "close", failing_close)
    rc = update_command.run_verified_update(
        ClusterConfig(), repo=tmp_path, assume_yes=True,
        receipt_path=destination, ops=_HappyOps(),
    )

    err = capsys.readouterr().err
    assert failed["close"] and rc == 1 and destination.is_file()
    assert f"the receipt may be on disk at {destination}; check it before you try again" in err
    assert "receipt publication failed" not in err


class _RecordingOps(_HappyOps):
    """Every operation the transaction reaches, in order."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattribute__(self, name: str):
        value = super().__getattribute__(name)
        if name.startswith("_") or name == "calls" or not callable(value):
            return value

        def record(*args, **kwargs):
            self.calls.append(name)
            return value(*args, **kwargs)

        return record


@pytest.mark.parametrize(
    ("receipt_path", "refusal"),
    [("receipt.json", "operator receipt path must be absolute"),
     ("/", "operator receipt path needs a filename")],
    ids=["relative", "nameless"],
)
def test_command_refuses_a_bad_receipt_path_before_any_operation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    receipt_path: str, refusal: str,
):
    """A bad --receipt path is refused before the update lock and any operation.

    The check needs only the argument. If it runs only where the receipt is
    written, `dgxm update --verify --yes --receipt receipt.json` fetches, stages
    on every host, stops and restarts the workers and commits the driver, then
    exits 1 with no receipt (fixed 2026-10-05).
    """
    monkeypatch.chdir(tmp_path)
    ops = _RecordingOps()
    lock_root = tmp_path / "locks"
    monkeypatch.setattr(
        update_entrypoint, "UpdateLock",
        lambda repo: UpdateLock(repo, state_root=lock_root),
    )

    rc = update_command.run_verified_update(
        ClusterConfig(), repo=tmp_path, assume_yes=True, receipt_path=receipt_path, ops=ops,
    )

    assert rc == 2
    assert ops.calls == []
    assert not (tmp_path / "receipt.json").exists()
    assert not lock_root.exists()
    captured = capsys.readouterr()
    assert captured.err == f"error: --receipt: {refusal}\n"
    assert captured.out == ""


NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root writes and reads whatever the mode says")


def _occupied(tmp_path: Path) -> Path:
    path = tmp_path / "receipt.json"
    path.write_text("keep", encoding="utf-8")
    return path


def _dangling_link(tmp_path: Path) -> Path:
    path = tmp_path / "receipt.json"
    path.symlink_to(tmp_path / "elsewhere.json")
    return path


def _read_only_parent(tmp_path: Path) -> Path:
    parent = tmp_path / "read-only"
    parent.mkdir(mode=0o500)
    return parent / "receipt.json"


def _file_parent(tmp_path: Path) -> Path:
    (tmp_path / "plain-file").write_text("", encoding="utf-8")
    return tmp_path / "plain-file" / "receipt.json"


def _shared_ancestor(tmp_path: Path) -> Path:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    return shared / "receipts" / "receipt.json"


def _symlink_parent(tmp_path: Path) -> Path:
    (tmp_path / "real").mkdir(mode=0o700)
    (tmp_path / "linked").symlink_to(tmp_path / "real")
    return tmp_path / "linked" / "receipt.json"


@pytest.mark.parametrize(
    ("make_path", "refusal"),
    [(_occupied, "already exists"), (_dangling_link, "already exists"),
     pytest.param(_read_only_parent, "not writable", marks=NOT_ROOT), (_file_parent, "real directory"),
     (_shared_ancestor, "shared has mode 0777, so its group or others can write in it"), (_symlink_parent, "real directory")],
    ids=["occupied", "dangling-link", "read-only-parent", "file-parent", "shared-ancestor", "symlink-parent"],
)
def test_command_refuses_an_unusable_receipt_path_before_any_operation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    make_path, refusal: str,
):
    """An occupied or unwritable --receipt is found before the lock and any operation.

    Found only at publication, the update ran on every host and then exited 1
    with no receipt. The check reads and creates nothing.
    """
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    path = make_path(root)
    before = sorted(str(item.relative_to(root)) for item in root.rglob("*"))
    ops = _RecordingOps()
    lock_root = tmp_path / "locks"
    monkeypatch.setattr(update_entrypoint, "UpdateLock", lambda repo: UpdateLock(repo, state_root=lock_root))

    rc = update_command.run_verified_update(
        ClusterConfig(), repo=tmp_path, assume_yes=True, receipt_path=path, ops=ops,
    )

    assert rc == 2
    assert ops.calls == []
    assert not lock_root.exists()
    assert sorted(str(item.relative_to(root)) for item in root.rglob("*")) == before
    err = capsys.readouterr().err
    assert err.startswith("error: --receipt: ") and refusal in err


@NOT_ROOT
def test_command_refuses_a_receipt_under_an_unreadable_folder_before_any_operation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
):
    """Publication flushes the receipt's own folder, so one it can write but not read refuses first."""
    gate = tmp_path / "gate"
    gate.mkdir(mode=0o700)
    ops = _RecordingOps()
    lock_root = tmp_path / "locks"
    monkeypatch.setattr(update_entrypoint, "UpdateLock", lambda repo: UpdateLock(repo, state_root=lock_root))
    gate.chmod(0o311)
    try:
        rc = update_command.run_verified_update(
            ClusterConfig(), repo=tmp_path, assume_yes=True,
            receipt_path=gate / "update.json", ops=ops,
        )
    finally:
        gate.chmod(0o700)
    assert rc == 2 and ops.calls == [] and not lock_root.exists()
    assert "cannot be opened" in capsys.readouterr().err


def test_command_refuses_concurrent_verified_update_before_any_operation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    ops = _HappyOps()
    ops.resolve_target = lambda _target: pytest.fail("operation ran without lock")  # type: ignore[method-assign]
    lock_root = tmp_path / "locks"
    monkeypatch.setattr(
        update_entrypoint, "UpdateLock",
        lambda repo: UpdateLock(repo, state_root=lock_root),
    )

    with UpdateLock(tmp_path, state_root=lock_root):
        rc = update_command.run_verified_update(
            ClusterConfig(), repo=tmp_path, assume_yes=True, ops=ops,
        )

    assert rc == 2
    assert capsys.readouterr().err == "another dgxm update is already active\n"


def test_command_names_why_its_lock_was_not_taken(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    ops = _HappyOps()
    ops.resolve_target = lambda _target: pytest.fail("operation ran without lock")  # type: ignore[method-assign]
    lock_root = tmp_path / "locks"
    lock_root.write_text("")
    monkeypatch.setattr(update_entrypoint, "UpdateLock", lambda repo: UpdateLock(repo, state_root=lock_root))

    rc = update_command.run_verified_update(ClusterConfig(), repo=tmp_path, assume_yes=True, ops=ops)

    assert rc == 2
    assert capsys.readouterr().err == "the update lock could not be taken safely: update lock root is unsafe\n"


def test_command_publishes_partial_receipt_and_preserves_interrupt_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    destination = tmp_path / "receipts" / "interrupted-update.json"
    interrupt = KeyboardInterrupt()
    ops = _HappyOps()
    def interrupted_doctor():
        raise interrupt
    ops.doctor = interrupted_doctor  # type: ignore[method-assign]

    with pytest.raises(KeyboardInterrupt) as raised:
        update_command.run_verified_update(
            ClusterConfig(), repo=tmp_path, assume_yes=True,
            receipt_path=destination, ops=ops,
        )

    assert raised.value is interrupt
    receipt = json.loads(destination.read_text(encoding="ascii"))
    assert receipt["status"] == "partial"
    assert receipt["notes"][:2] == [
        "operation_interrupted", "verified update was interrupted; fail-closed settlement was attempted"]
    assert capsys.readouterr().err.splitlines()[-2:] == [
        f"{receipt['notes'][0]}: {receipt['notes'][1]}. {END_STATES['new_stopped']}", f"receipt: {destination}"]


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt(), SystemExit(130)], ids=["ctrl-c", "exit"])
@pytest.mark.parametrize(("operation", "said"), [
    ("stage", "verified update was interrupted before any live change"),
    ("stop_workers", f"verified update was interrupted. {END_STATES['old_some_stopped']}"),
    ("activate", f"verified update was interrupted. {END_STATES['split']}"),
])
def test_an_interrupted_update_says_where_the_hosts_are_and_names_its_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], operation: str, said: str, interrupt: BaseException
):
    destination = tmp_path / "receipts" / "update.json"
    ops = _HappyOps()
    setattr(ops, operation, _raises(interrupt))

    with pytest.raises(type(interrupt)) as raised:
        update_command.run_verified_update(
            ClusterConfig(), repo=tmp_path, assume_yes=True, receipt_path=destination, ops=ops)

    assert raised.value is interrupt and destination.is_file()
    assert capsys.readouterr().err == f"operation_interrupted: {said}\nreceipt: {destination}\n"


def test_an_interrupted_update_says_when_its_receipt_was_not_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    destination = tmp_path / "receipt.json"
    interrupt = KeyboardInterrupt()
    ops = _HappyOps()

    def taken_then_interrupted(_stage):
        destination.write_text("keep", encoding="utf-8")
        raise interrupt

    ops.activate = taken_then_interrupted  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt) as raised:
        update_command.run_verified_update(
            ClusterConfig(), repo=tmp_path, assume_yes=True, receipt_path=destination, ops=ops)

    assert raised.value is interrupt and destination.read_text(encoding="utf-8") == "keep"
    assert capsys.readouterr().err == (
        f"operation_interrupted: verified update was interrupted. {END_STATES['split']}\n"
        "receipt publication failed: FileExistsError\n")


@pytest.mark.parametrize("phase", ["fsync", "link"])
def test_an_interrupt_during_the_receipt_write_still_leaves_the_receipt_and_the_end_sentence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, phase: str
):
    """The update has ended by then: only its last two lines and its receipt can still be lost."""
    from dgx_monarch.cli import operator_receipt

    destination = tmp_path / "receipts" / "update.json"
    interrupt = KeyboardInterrupt()
    real, calls = getattr(os, phase), []

    def interrupted_once(*args, **kwargs):
        calls.append(phase)
        done = real(*args, **kwargs)
        if len(calls) == 1:
            raise interrupt
        return done

    ops = _HappyOps()
    ops.start_target_workers = lambda _stage: _UNKNOWN  # type: ignore[method-assign]
    monkeypatch.setattr(operator_receipt.os, phase, interrupted_once)
    with pytest.raises(KeyboardInterrupt) as raised:
        update_command.run_verified_update(
            ClusterConfig(), repo=tmp_path, assume_yes=True, receipt_path=destination, ops=ops)

    assert raised.value is interrupt and len(calls) > 1
    assert interrupted_result(interrupt).code == "start_unknown"  # by which the controller knows that its end was said
    assert json.loads(destination.read_text(encoding="ascii"))["notes"][0] == "start_unknown"
    assert [item.name for item in destination.parent.iterdir()] == [destination.name]
    printed = capsys.readouterr().err.splitlines()
    assert printed[-2].startswith("start_unknown: ") and printed[-2].endswith(END_STATES["new_unconfirmed"])
    assert printed[-1] == f"receipt: {destination}"


def test_stage_cleanup_runs_both_finalizers_and_keeps_first_cancellation(
    tmp_path: Path,
):
    ops = object.__new__(update_command.SystemUpdateOps)
    first, second = KeyboardInterrupt(), SystemExit(130)
    calls: list[str] = []
    def release_cleanup():
        calls.append("release")
        raise first
    def worktree_cleanup(_checkout):
        calls.append("worktree")
        raise second
    ops._releases = SimpleNamespace(cleanup=release_cleanup)
    ops._checkout = tmp_path / "checkout"
    ops._remove_worktree = worktree_cleanup  # type: ignore[method-assign]

    with pytest.raises(KeyboardInterrupt) as raised:
        ops.cleanup_stage(_HappyOps().stage(""))

    assert raised.value is first
    assert calls == ["release", "worktree"]


def test_start_target_main_never_exits_1_on_a_fault_it_did_not_observe():
    """Exit 1 must mean that `up` returned False or that the config did not load.

    Python exits 1 when a traceback escapes the host loop uncaught, and exit 1
    is the update transaction's authority to restore the prior release over
    hosts that may already run the target.
    """
    from dgx_monarch.cli import update_worker_lifecycle as lifecycle_ops

    seen: list[dict] = []

    def up(config, **kwargs):
        seen.append({"source": config, **kwargs})
        return outcome() if callable(outcome) else outcome

    outcome: object = True
    lifecycle_ops.lifecycle.up  # noqa: B018 - the name the child rebinds
    import dgx_monarch.cli.lifecycle as real_lifecycle

    original_up, original_load = real_lifecycle.up, None
    import dgx_monarch.config as config_mod

    original_load = config_mod.load_cluster_config
    real_lifecycle.up = up
    config_mod.load_cluster_config = lambda path: f"config:{path}"
    try:
        assert lifecycle_ops.start_target_main("/c.toml", "gen-1") == 0
        # The child must never resync: the release it starts is already staged.
        assert seen[0] == {
            "source": "config:/c.toml", "sync": False, "generation": "gen-1"}

        outcome = None
        assert lifecycle_ops.start_target_main("/c.toml", None) == 75
        outcome = False
        assert lifecycle_ops.start_target_main("/c.toml", None) == 1

        def explode():
            raise RuntimeError("half the hosts are already up")

        outcome = explode
        assert lifecycle_ops.start_target_main("/c.toml", None) == 75

        def cancelled():
            raise KeyboardInterrupt

        outcome = cancelled
        assert lifecycle_ops.start_target_main("/c.toml", None) == 75
    finally:
        real_lifecycle.up = original_up
        config_mod.load_cluster_config = original_load


def test_a_smoke_that_lost_its_transport_is_unknown_not_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A smoke child that lost its transport reads UNKNOWN; a definite refusal reads FAILED.

    The child's own 60 s status timeout is the smoke reporting that it lost its
    evidence. A smoke that never reports (killed, or stopped at the parent's
    600 s limit) and one that could not confirm its own cleanup are named
    failures that restore the prior release; they have their own test below.
    """
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        slot=SimpleNamespace(site=target_site, remote_activated=True),
    )

    def ops_exiting(returncode: int, stdout: str):
        ops = update_command.SystemUpdateOps(
            repo,
            ClusterConfig(source=str(config_path)),
            command_runner=lambda argv, **_kwargs: subprocess.CompletedProcess(
                list(argv), returncode, stdout, ""),
            release_manager=release,
        )
        monkeypatch.setattr(ops, "_target_site", lambda: target_site)
        return ops

    blind = '{"error": "status_unknown", "result": "FAIL"}\n'
    assert ops_exiting(75, blind).cluster_smoke(
        _stage(metadata)).certainty == Certainty.UNKNOWN
    refused = '{"error": "status_topology_invalid", "result": "FAIL"}\n'
    assert ops_exiting(1, refused).cluster_smoke(
        _stage(metadata)).certainty == Certainty.FAILED


def test_an_unconfirmed_smoke_cleanup_or_a_killed_smoke_is_a_named_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Both settle by the restore of the prior release, and the result names why.

    The restore runs only once the stop of every new Worker is confirmed. The
    Worker unit stops its whole control group, so that stop ends every actor
    the smoke left on a Worker host, and the smoke process itself has already
    exited. A smoke that lost its evidence stays unknown.
    """
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    stage = _stage(ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS))
    release = SimpleNamespace(ensure_supported=lambda: None,
                              slot=SimpleNamespace(site=target_site, remote_activated=True))

    def ops_running(runner):
        ops = update_command.SystemUpdateOps(
            repo, ClusterConfig(source=str(config_path)), release_manager=release, command_runner=runner,
        )
        monkeypatch.setattr(ops, "_target_site", lambda: target_site)
        return ops

    def smoke_exiting(returncode: int, stdout: str) -> OperationResult:
        return ops_running(lambda argv, **_kwargs: subprocess.CompletedProcess(
            list(argv), returncode, stdout, "")).cluster_smoke(stage)

    def stopped_at_the_limit(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))

    for code in ("cleanup_not_confirmed", "cleanup_recycle_failed"):
        unconfirmed = json.dumps({"error": code, "result": "FAIL"}) + "\n"
        assert smoke_exiting(75, unconfirmed) == OperationResult(Certainty.FAILED, "cleanup_unconfirmed")
    assert smoke_exiting(-9, "") == OperationResult(Certainty.FAILED, "killed")
    assert smoke_exiting(-15, '{"result": "PASS"}\n') == OperationResult(Certainty.FAILED, "killed")
    assert ops_running(stopped_at_the_limit).cluster_smoke(stage) == OperationResult(Certainty.FAILED, "timed_out")
    assert smoke_exiting(75, "a line that is not JSON\n") == OperationResult(Certainty.UNKNOWN)
    assert smoke_exiting(75, "") == OperationResult(Certainty.UNKNOWN)
    # Doctor follows the same rule: no verdict at all is a named failure, its own unknown stays unknown.
    doctor = ops_running(lambda argv, **_kwargs: subprocess.CompletedProcess(list(argv), -9, "", ""))
    assert doctor.doctor() == OperationResult(Certainty.FAILED, "killed")
    assert ops_running(stopped_at_the_limit).doctor() == OperationResult(Certainty.FAILED, "timed_out")


def test_the_update_unit_stops_its_whole_control_group():
    """The restore after a named smoke failure relies on this: a confirmed stop ends every actor.

    The unit a verified update writes takes systemd's default kill mode,
    control-group, and kills what survives the stop signal.
    """
    from dgx_monarch.cli.lifecycle_systemd import systemd_worker_unit
    from dgx_monarch.config import HostConfig

    config = ClusterConfig(hosts=(HostConfig("remote", "tcp://192.0.2.10:26600", gpus=2),))
    unit = systemd_worker_unit(config, config.hosts[0], managed_source=True, update_token=RELEASE_ID)
    lines = unit.splitlines()
    assert [line for line in lines if line.startswith("KillMode=")] in ([], ["KillMode=control-group"])
    assert not [line for line in lines if line.startswith(("SendSIGKILL=", "KillSignal=", "Delegate="))]


def test_doctor_carries_the_unknown_exit_through_to_certainty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Doctor exit 75 (a critical probe never answered) reads UNKNOWN, so it cannot authorize a restore."""
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        slot=SimpleNamespace(site=target_site, remote_activated=True),
    )
    for returncode, certainty in (
        (0, Certainty.SUCCEEDED),
        (75, Certainty.UNKNOWN),
        (1, Certainty.FAILED),
    ):
        ops = update_command.SystemUpdateOps(
            repo,
            ClusterConfig(source=str(config_path)),
            command_runner=lambda argv, _rc=returncode, **_kwargs:
                subprocess.CompletedProcess(list(argv), _rc, "", ""),
            release_manager=release,
        )
        monkeypatch.setattr(ops, "_target_site", lambda: target_site)
        assert ops.doctor().certainty == certainty


@pytest.mark.parametrize("inspection", [False, True])
def test_verified_update_default_uses_isolated_bootstrap(monkeypatch, tmp_path, inspection):
    from dgx_monarch.cli import update_bootstrap
    calls = []
    config = ClusterConfig(source=str(tmp_path / "cluster.toml"))
    receipt = tmp_path / "receipt.json"

    def launch(supplied, **kwargs):
        calls.append((supplied, kwargs))
        return 17

    monkeypatch.setattr(update_bootstrap, "launch_verified_update", launch)
    monkeypatch.setattr(update_command, "SystemUpdateOps", lambda *_a, **_k: pytest.fail("parent must not create update operations"))
    assert update_command.run_verified_update(
        config, repo=tmp_path, target_ref="origin/master", assume_yes=True,
        driver_host="controller", receipt_path=receipt,
        privileged_process_inspection=inspection,
    ) == 17
    assert calls == [(config, {
        "repo": tmp_path, "target_ref": "origin/master", "assume_yes": True,
        "driver_host": "controller", "receipt_path": receipt,
        "privileged_process_inspection": inspection,
    })]
