"""Driver-pin staging, promotion and compensation regressions."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import update_command
from dgx_monarch.cli.update_release import ReleaseMetadata, ReleaseSlot
from dgx_monarch.cli.update_repository import git_said
from dgx_monarch.cli.update_stage_failure import StageFailure
from dgx_monarch.cli.update_transaction import Certainty, ExactReadback, OperationResult, execute_verified_update
from dgx_monarch.cli.update_types import ActivitySnapshot, UpdateRequest
from dgx_monarch.config import ClusterConfig, HostConfig
from update_command_helpers import (  # noqa: F401  # autouse fixture import.
    DEPS,
    RELEASE_ID,
    SOURCE,
    _checkout,
    _isolated_update_locks,
    _metadata,
    _PinHarness,
    _run,
    _stage,
    _target,
)


def test_relative_config_is_bound_once_for_lifecycle_checks_and_readback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "configs" / "cluster.toml"
    config_path.parent.mkdir()
    config_path.write_text("[cluster]\n", encoding="utf-8")
    decoy = repo / "configs" / "cluster.toml"
    decoy.parent.mkdir()
    decoy.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    metadata = ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        slot=ReleaseSlot(RELEASE_ID, tmp_path / "slot", target_site, metadata, remote_activated=True),
    )
    calls: list[list[str]] = []

    def runner(argv, **_kwargs):
        calls.append(list(argv))
        output = '{"result":"PASS"}\n' if "smoke_main" in " ".join(argv) else ""
        return subprocess.CompletedProcess(list(argv), 0, output, "")

    monkeypatch.chdir(tmp_path)
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source="configs/cluster.toml"), command_runner=runner,
        release_manager=release,
    )
    stopped_with: list[str] = []
    release.stop_prior_workers = lambda: stopped_with.append(ops.config.source) or OperationResult(Certainty.SUCCEEDED)
    monkeypatch.setattr(ops, "_target_site", lambda: target_site)

    assert ops.stop_workers().certainty == Certainty.SUCCEEDED
    assert ops.start_target_workers(_stage(metadata)).certainty == Certainty.SUCCEEDED
    assert ops.doctor().certainty == Certainty.SUCCEEDED
    assert ops.cluster_smoke(_stage(ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS))).certainty == Certainty.SUCCEEDED
    canonical = str(config_path.resolve())
    assert ops.config.source == canonical
    assert stopped_with == [canonical]
    assert all(canonical in argv for argv in calls)
    decoy.write_text("[cluster]\n", encoding="utf-8")
    assert ops._config_current()
    config_path.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")
    assert not ops._config_current()


@pytest.mark.parametrize("candidate_ready", [True, False])
def test_target_pin_transition_is_fully_staged_before_live_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, candidate_ready: bool,
):
    repo, prior = _checkout(tmp_path)
    target = _target(repo, pin="0.7.0")
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    root = tmp_path / "release"
    site = root / "site"
    site.mkdir(parents=True)
    cleaned: list[bool] = []
    release = SimpleNamespace(
        ensure_supported=lambda: None,
        prepare=lambda *_args: SimpleNamespace(root=root, site=site, remote_staged=1),
        attest_prior=lambda *_args: True,
        cleanup=lambda: cleaned.append(True) or OperationResult(Certainty.SUCCEEDED),
    )
    pins = _PinHarness()
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(
            hosts=(HostConfig("remote", "tcp://192.0.2.10:26600", gpus=2),),
            transport_security="trusted_fabric", source=str(config_path),
        ),
        release_manager=release, pin_transition=pins,  # type: ignore[arg-type]
        worktree_root=tmp_path / "worktrees",
    )
    ops.repo_snapshot(target)
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: candidate_ready)

    if not candidate_ready:
        with pytest.raises(StageFailure, match="dependency closure") as failure:
            ops.stage(target)
        assert failure.value.code == "target_dependencies_unsatisfied"
        assert failure.value.cleanup_status == "succeeded"
        assert cleaned == [True]
        assert pins.live == "prior"
        assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior
        return

    staged = ops.stage(target)

    assert staged.torchmonarch_pin == "0.7.0"
    assert pins.prepared == (root, "0.6.0", "0.7.0")
    assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior
    assert ops.cleanup_stage(staged).certainty == Certainty.SUCCEEDED
    assert cleaned == [True]


@pytest.mark.parametrize(("loader", "code", "said"), [
    ("raise ClusterConfigError(f'{path}: a rule of the new release')", "target_config_refused",
     "config error: {path}: a rule of the new release\n"),
    ("raise RuntimeError('broken')", "target_config_unread", ""),
])
def test_a_config_the_target_refuses_ends_the_update_while_staging(
    tmp_path: Path, capsys, loader: str, code: str, said: str,
):
    """The running release took this file; read for the first time after the switch, it left every Worker down."""
    repo, prior = _checkout(tmp_path)
    config = repo / "src" / "dgx_monarch" / "config.py"
    config.write_text(config.read_text().replace("return path", loader), encoding="utf-8")
    target = _target(repo)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    release = SimpleNamespace(ensure_supported=lambda: None,
                              prepare=lambda *_args: pytest.fail("a release was built for a refused config"),
                              cleanup=lambda: pytest.fail("there is no release to clean up"))
    ops = update_command.SystemUpdateOps(repo, ClusterConfig(source=str(config_path)), release_manager=release,
                                         worktree_root=tmp_path / "worktrees")
    ops.repo_snapshot(target)
    with pytest.raises(StageFailure, match=r"cluster\.toml") as failure:
        ops.stage(target)
    assert (failure.value.code, failure.value.cleanup_status) == (code, "succeeded")
    assert capsys.readouterr().err == said.format(path=config_path)
    assert list((tmp_path / "worktrees").iterdir()) == []
    assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior


def test_post_build_git_status_query_failure_cleans_owned_stage(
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
        attest_prior=lambda *_args: True,
        cleanup=lambda: cleaned.append(True) or OperationResult(Certainty.SUCCEEDED),
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=_PinHarness(),  # type: ignore[arg-type]
        worktree_root=tmp_path / "worktrees",
    )
    ops.repo_snapshot(sha)
    monkeypatch.setattr(update_command, "_dependencies_available", lambda *_args: True)
    monkeypatch.setattr(update_command, "_candidate_dependencies_available", lambda *_args: True)
    real_git = ops._git
    def broken_status(*args, cwd=None, timeout=60):
        result = real_git(*args, cwd=cwd, timeout=timeout)
        if args[:1] == ("status",) and cwd is not None:
            return subprocess.CompletedProcess(result.args, 1, "", "query failed")
        return result
    monkeypatch.setattr(ops, "_git", broken_status)

    with pytest.raises(RuntimeError, match="release staging failed"):
        ops.stage(sha)

    assert cleaned == [True]
    assert not list((tmp_path / "worktrees").glob("update-*"))


def test_activation_switches_only_remote_slots_before_proof(tmp_path: Path):
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    activated: list[bool] = []
    release = SimpleNamespace(
        activate_workers=lambda: activated.append(True)
        or OperationResult(Certainty.SUCCEEDED)
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release
    )
    ops.repo_snapshot(target)

    result = ops.activate(_stage(metadata))

    assert result.certainty == Certainty.SUCCEEDED
    assert activated == [True]
    assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior


def test_target_checks_run_from_private_staged_site(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    target_site = tmp_path / "target-site"
    target_site.mkdir()
    release = SimpleNamespace(
        slot=SimpleNamespace(site=target_site, remote_activated=True, prior_metadata=None)
    )
    environments: list[dict[str, str]] = []

    def runner(argv, **kwargs):
        environments.append(kwargs["env"])
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), command_runner=runner,
        release_manager=release,
    )
    monkeypatch.setattr(ops, "_target_site", lambda: target_site)
    assert ops.doctor().certainty == Certainty.SUCCEEDED
    # Give the smoke parser its final JSON line without importing target code.
    def smoke_runner(argv, **kwargs):
        environments.append(kwargs["env"])
        return subprocess.CompletedProcess(list(argv), 0, '{"result":"PASS"}\n', "")
    ops._run = smoke_runner
    assert ops.cluster_smoke(_stage(ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS))).certainty == Certainty.SUCCEEDED
    assert [env["PYTHONPATH"] for env in environments] == [str(target_site)] * 2


def test_exact_readback_proves_staged_target_while_checkout_remains_prior(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    checkout = tmp_path / "detached-target"
    _run("git", "worktree", "add", "--detach", str(checkout), target, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    site = tmp_path / "target-site"
    site.mkdir()
    release = SimpleNamespace(
        slot=SimpleNamespace(site=site, remote_activated=True, prior_metadata=None),
        readback_hosts=lambda: True,
    )
    pins = _PinHarness()
    ops = update_command.SystemUpdateOps(
        repo,
        ClusterConfig(
            hosts=(HostConfig("remote", "tcp://192.0.2.10:26600", gpus=2),),
            transport_security="trusted_fabric", source=str(config_path),
        ),
        release_manager=release, pin_transition=pins,  # type: ignore[arg-type]
    )
    ops.repo_snapshot(target)
    ops._checkout = checkout
    ops._smoke = {
        "result": "PASS",
        "world": 2,
        "data_parallel": 2,
        "nccl": True,
        "status_rank_coverage": 2,
        "source_rank_coverage": 2,
        "source_manifest_sha256": metadata.source_manifest,
        "source_cohort_boundaries": 2,
        "owned_procmeshes": 1,
        "teardown_confirmed": True,
    }
    monkeypatch.setattr(ops, "_site_matches", lambda *_args: True)

    readback = ops.exact_readback(_stage(metadata))

    assert readback.certainty == Certainty.SUCCEEDED
    assert readback.target_sha == target
    assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior
    look = ops._config_current

    def saved_after_the_look():
        current = look()
        config_path.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")
        return current

    with monkeypatch.context() as patch:
        patch.setattr(ops, "_config_current", saved_after_the_look)
        # One question for cluster.toml, not two that can differ: the driver commit asks the next one.
        assert ops.exact_readback(_stage(metadata)).certainty == Certainty.SUCCEEDED
    changed = ops.exact_readback(_stage(metadata))
    assert (changed.certainty, changed.cause) == (Certainty.FAILED, "config_changed")
    config_path.write_text("[cluster]\n", encoding="utf-8")
    (repo / "left-over.txt").write_text("not in the commit", encoding="utf-8")
    changed = ops.exact_readback(_stage(metadata))
    assert (changed.certainty, changed.cause) == (Certainty.FAILED, "checkout_changed")
    pins.target_site_ok = False
    changed = ops.exact_readback(_stage(metadata))
    assert (changed.certainty, changed.cause) == (Certainty.FAILED, "")  # the checkout is not all that differs
    pins.target_site_ok = True
    (repo / "left-over.txt").unlink()
    assert ops.exact_readback(_stage(metadata)).certainty == Certainty.SUCCEEDED
    pins.target_site_ok = False
    assert ops.exact_readback(_stage(metadata)).certainty == Certainty.FAILED


@pytest.mark.parametrize("merge_mode", ["success", "failed", "false_success"])
def test_driver_commit_classifies_only_exact_clean_outcomes(
    merge_mode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")

    def runner(argv, **kwargs):
        if "merge" not in argv or merge_mode == "success":
            return subprocess.run(list(argv), **kwargs)
        if merge_mode == "failed":
            return subprocess.CompletedProcess(list(argv), 1, "", "refused")
        completed = subprocess.run(list(argv), **kwargs)
        return subprocess.CompletedProcess(list(argv), 1, completed.stdout, completed.stderr)

    pins = _PinHarness()
    site = tmp_path / "target-site"
    site.mkdir()
    release = SimpleNamespace(
        slot=SimpleNamespace(site=site, remote_activated=True, prior_metadata=None),
        readback_hosts=lambda: True,
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), command_runner=runner,
        release_manager=release, pin_transition=pins,  # type: ignore[arg-type]
    )
    ops.repo_snapshot(target)
    monkeypatch.setattr(ops, "_site_matches", lambda *_args: True)

    result = ops.commit_driver(_stage(metadata))

    expected = {
        "success": Certainty.SUCCEEDED,
        "failed": Certainty.FAILED,
        "false_success": Certainty.UNKNOWN,
    }
    assert result.certainty == expected[merge_mode]
    head = _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip()
    assert head == (prior if merge_mode == "failed" else target)
    assert pins.live == ("prior" if merge_mode == "failed" else "target")


@pytest.mark.parametrize("certainty", [Certainty.FAILED, Certainty.UNKNOWN])
def test_pin_promotion_failure_never_touches_driver_source(
    certainty: Certainty, tmp_path: Path
):
    repo, prior = _checkout(tmp_path)
    target = _target(repo, pin="0.7.0")
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    pins = _PinHarness()
    pins.promote_result = OperationResult(certainty)
    site = tmp_path / "target-site"
    site.mkdir()
    release = SimpleNamespace(
        slot=SimpleNamespace(site=site, remote_activated=True, prior_metadata=None),
        readback_hosts=lambda: True,
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=pins,  # type: ignore[arg-type]
    )
    ops.repo_snapshot(target)

    result = ops.commit_driver(_stage(metadata))

    assert result.certainty == certainty
    assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior


def test_failed_source_commit_with_unconfirmed_prior_pin_is_ambiguous(tmp_path: Path):
    repo, prior = _checkout(tmp_path)
    target = _target(repo, pin="0.7.0")
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    pins = _PinHarness()
    pins.restore_result = OperationResult(Certainty.UNKNOWN)
    site = tmp_path / "target-site"
    site.mkdir()
    release = SimpleNamespace(
        slot=SimpleNamespace(site=site, remote_activated=True, prior_metadata=None),
        readback_hosts=lambda: True,
    )

    def runner(argv, **kwargs):
        if "merge" in argv:
            return subprocess.CompletedProcess(list(argv), 1, "", "refused")
        return subprocess.run(list(argv), **kwargs)

    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), command_runner=runner,
        release_manager=release, pin_transition=pins,  # type: ignore[arg-type]
    )
    ops.repo_snapshot(target)

    assert ops.commit_driver(_stage(metadata)).certainty == Certainty.UNKNOWN
    assert pins.live == "target"
    assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior


@pytest.mark.parametrize(("moved", "goes_on"), [("the commit", False), ("a file of the checkout", True)])
def test_compensation_asks_for_the_drivers_commit_and_not_for_a_clean_checkout(
    tmp_path: Path, moved: str, goes_on: bool,
):
    """It changes only the hosts, so a file saved in the checkout must not leave every Worker stopped."""
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    restored = []
    release = SimpleNamespace(
        compensate_workers=lambda: restored.append(True) or OperationResult(Certainty.SUCCEEDED)
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=_PinHarness(),  # type: ignore[arg-type]  # the driver's pin is the prior one throughout
    )
    ops.repo_snapshot(target)
    assert ops.compensate(_stage(metadata)).certainty == Certainty.SUCCEEDED
    assert restored == [True]
    if moved == "the commit":
        _run("git", "merge", "--ff-only", target, cwd=repo)
    else:
        (repo / "left-over.txt").write_text("not in the commit", encoding="utf-8")

    assert ops.compensate(_stage(metadata)).certainty == (Certainty.SUCCEEDED if goes_on else Certainty.UNKNOWN)
    assert restored == [True] * (2 if goes_on else 1)


@pytest.mark.parametrize("saved", ["repo/left-over.txt", "cluster.toml"])
@pytest.mark.parametrize("beside", [None, "the commit moved", "the pin moved", "the target site differs", "a Worker differs"])
def test_a_file_saved_right_before_the_driver_commit_brings_the_old_release_back(
        tmp_path: Path, beside: str | None, saved: str):
    """Nothing on the driver has changed then, so the failure is definite; beside any other difference it is not."""
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    pins, answers, restored = _PinHarness(), [True], []

    def readback_hosts():
        if answers:  # for the target site
            return answers.pop(0)
        # For the commit itself: the last question to the hosts, so the latest moment that takes time.
        (tmp_path / saved).write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")
        return beside != "a Worker differs"

    release = SimpleNamespace(
        slot=SimpleNamespace(site=tmp_path, remote_activated=True, prior_metadata=None), readback_hosts=readback_hosts,
        compensate_workers=lambda: restored.append(True) or OperationResult(Certainty.SUCCEEDED))
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=pins)  # type: ignore[arg-type]
    ops.repo_snapshot(target)
    if beside == "the commit moved":
        _run("git", "merge", "--ff-only", target, cwd=repo)
    elif beside == "the pin moved":
        pins.live = "target"
    elif beside == "the target site differs":
        pins.target_site_ok = False
    live = pins.live

    cause = "config_changed" if saved == "cluster.toml" else "checkout_changed"
    assert ops.commit_driver(_stage(metadata)) == (
        OperationResult(Certainty.UNKNOWN) if beside else OperationResult(Certainty.FAILED, cause))
    assert pins.live == live and (_run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == prior) is (
        beside != "the commit moved")
    moved = beside in ("the commit moved", "the pin moved")
    assert ops.prior_driver_readback(_stage(metadata)).certainty == (Certainty.UNKNOWN if moved else Certainty.SUCCEEDED)
    assert ops.compensate(_stage(metadata)).certainty == (Certainty.UNKNOWN if moved else Certainty.SUCCEEDED)
    assert restored == ([] if moved else [True])


def test_compensation_is_suppressed_when_driver_pin_is_not_prior(tmp_path: Path):
    repo, prior = _checkout(tmp_path)
    target = _target(repo, pin="0.7.0")
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    pins = _PinHarness()
    pins.live = "target"
    release = SimpleNamespace(
        compensate_workers=lambda: pytest.fail("unsafe remote rollback")
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release,
        pin_transition=pins,  # type: ignore[arg-type]
    )
    ops.repo_snapshot(target)

    assert ops.compensate(_stage(metadata)).certainty == Certainty.UNKNOWN


@pytest.mark.parametrize(("why", "certainty", "said"), [
    ("a folder it may not write", Certainty.UNKNOWN, "error: unable to "),
    ("a lock and an unrelated new file", Certainty.UNKNOWN, "error: Unable to create "),
    ("a lock", Certainty.FAILED, "error: Unable to create "),
    ("no end in time", Certainty.UNKNOWN, "git merge did not end within 120 s"),
    ("no words", Certainty.FAILED, "nothing\n"),
    ("an old file it cannot read", Certainty.UNKNOWN, "fatal: unable to read "),
    ("no look afterwards", Certainty.UNKNOWN, "nothing\n"),
])
def test_a_merge_that_failed_shows_gits_own_reason_and_names_no_other_cause(
        tmp_path: Path, capfd, why: str, certainty: Certainty, said: str):
    """A merge that stops half way leaves changed files of its own, which nobody else saved."""
    repo, prior = _checkout(tmp_path)
    (repo / "aaa.txt").write_text("written before the merge stops", encoding="utf-8")
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    shut = repo / "src" / "dgx_monarch"
    old = _run("git", "rev-parse", f"{prior}:src/dgx_monarch/worker.py", cwd=repo).stdout.strip()
    ended = []

    def runner(argv, **kwargs):
        if ended and why == "no look afterwards":
            raise OSError("no more processes")
        if "merge" in argv:
            ended.append(argv)
            if why == "no end in time":
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
            if why in ("no words", "no look afterwards"):
                return subprocess.CompletedProcess(list(argv), 1, "", "")
            if why == "a folder it may not write":
                shut.chmod(0o500)
            elif why == "an old file it cannot read":  # Git moves HEAD, then fails at its summary of the changes
                (repo / ".git" / "objects" / old[:2] / old[2:]).unlink()
            else:
                (repo / ".git" / "index.lock").touch()
            if "new file" in why:
                (repo / "left-over.txt").write_text("not in the commit", encoding="utf-8")
        return subprocess.run(list(argv), **kwargs)

    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), command_runner=runner,  # type: ignore[arg-type]
        pin_transition=_PinHarness(), release_manager=SimpleNamespace(  # type: ignore[arg-type]
            slot=SimpleNamespace(site=tmp_path, remote_activated=True, prior_metadata=None), readback_hosts=lambda: True))
    ops.repo_snapshot(target)
    try:
        assert ops.commit_driver(_stage(metadata)) == OperationResult(certainty)
    finally:
        shut.chmod(0o755)
    if why == "a folder it may not write":
        assert _run("git", "status", "--porcelain", cwd=repo).stdout.strip()  # what the merge itself left
    shown = capfd.readouterr().err
    moved = {"no end in time": "may not have been moved", "no look afterwards": "may not have been moved",
             "an old file it cannot read": "was moved"}.get(why, "was not moved")
    assert f"the driver's checkout {moved} to the new release's commit; git said: {said}" in shown
    if moved != "may not have been moved":
        assert _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip() == (target if moved == "was moved" else prior)


def test_what_git_said_is_shown_from_its_first_word_without_a_login_or_a_control_character():
    text = "error: Unable to create 'x.lock'\x1b[31m\n\nfetch https://me:pw@example.invalid/r token=abc\nAborting\n"
    shown = git_said(text)
    assert shown.startswith("error: Unable to create 'x.lock'?[31m fetch https://example.invalid/r ")
    assert shown.endswith("Aborting") and "pw" not in shown and "abc" not in shown
    assert (git_said(None), git_said(" \n"), len(git_said("word " * 200))) == ("nothing", "nothing", 400)


def test_a_file_saved_after_the_promotion_is_named_as_the_cause(tmp_path: Path):
    """The driver has begun to change, so the end stays unknown, and says what the person has to look at."""
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")

    def runner(argv, **kwargs):
        if "merge" in argv:
            (repo / "left-over.txt").write_text("not in the commit", encoding="utf-8")
        return subprocess.run(list(argv), **kwargs)

    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), command_runner=runner,  # type: ignore[arg-type]
        pin_transition=_PinHarness(), release_manager=SimpleNamespace(  # type: ignore[arg-type]
            slot=SimpleNamespace(site=tmp_path, remote_activated=True, prior_metadata=None),
            readback_hosts=lambda: True, finalize=lambda: OperationResult(Certainty.SUCCEEDED)))
    ops._site_matches = lambda *_: True  # type: ignore[method-assign]
    ops.repo_snapshot(target)
    changed = OperationResult(Certainty.UNKNOWN, "checkout_changed")

    assert ops.commit_driver(_stage(metadata)) == changed
    assert ops.finalize(_stage(metadata)) == changed
    (repo / "left-over.txt").unlink()
    assert ops.finalize(_stage(metadata)).certainty == Certainty.SUCCEEDED


@pytest.mark.parametrize(("saved", "code"), [
    ("before the promotion", "driver_commit_failed"), ("during the merge", "updated"),
    ("during a merge that fails", "driver_commit_failed"), ("before finalize", "updated"),
])
def test_a_cluster_toml_saved_around_the_driver_commit_never_leaves_the_workers_stopped(
        tmp_path: Path, capfd, saved: str, code: str):
    """Before the driver changed, the old release comes back; once the new one is in, it stays and runs."""
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    pins, done, ok = _PinHarness(), [], OperationResult(Certainty.SUCCEEDED)
    slot = ReleaseSlot(RELEASE_ID, tmp_path, tmp_path, metadata, prior_metadata=metadata, remote_activated=True)

    def save(moment):
        if moment == saved:
            config_path.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")

    def runner(argv, **kwargs):
        if "merge" in argv:
            save("during the merge")
            save("during a merge that fails")
            if saved == "during a merge that fails":
                return subprocess.CompletedProcess(list(argv), 1, "", "refused")
        return subprocess.run(list(argv), **kwargs)

    def step(name):
        return lambda *_: done.append(name) or ok

    def compensate():
        slot.remote_activated = False
        return step("old release back")()

    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), command_runner=runner, pin_transition=pins,  # type: ignore[arg-type]
        release_manager=SimpleNamespace(  # type: ignore[arg-type]
            slot=slot, readback_hosts=lambda: True, prior_hosts_match=lambda: True, compensate_workers=compensate,
            start_prior_workers=step("old Workers started"), finalize=step("finalized"),
            retire_releases=lambda: ok))
    ops._site_matches = lambda *_: True  # type: ignore[method-assign]
    staged = _stage(metadata)

    def readback(_staged):
        save("before the promotion")
        return ExactReadback(Certainty.SUCCEEDED, 2, 2, target, metadata.version, metadata.torchmonarch_pin,
                             metadata.source_manifest)

    def commit(_staged):
        committed = ops.commit_driver(staged)
        save("before finalize")
        return committed

    result = execute_verified_update(UpdateRequest(assume_yes=True), SimpleNamespace(  # type: ignore[arg-type]
        resolve_target=lambda _ref: target, repo_snapshot=ops.repo_snapshot, stage=lambda _sha: staged,
        activity_snapshot=lambda: ActivitySnapshot(False, False, 0, 0), recheck_dependencies=lambda: None,
        stop_workers=lambda: ok, activate=lambda _s: ok, start_target_workers=lambda _s: ok, doctor=lambda: ok,
        cluster_smoke=lambda _s: ok, exact_readback=readback, commit_driver=commit, finalize=ops.finalize,
        stop_started_workers=step("new Workers stopped"), prior_driver_readback=ops.prior_driver_readback,
        compensate=ops.compensate, start_prior_workers=ops.start_prior_workers,
        retire_releases=ops.retire_releases, cleanup_stage=lambda _s: ok))
    assert (result.code, result.receipt["status"]) == (code, "succeeded" if code == "updated" else "failed"), result
    assert done == (["finalized"] if code == "updated" else [
        "new Workers stopped", "old release back", "old Workers started"])
    head = _run("git", "rev-parse", "HEAD", cwd=repo).stdout.strip()
    assert (head, pins.live) == ((target, "target") if code == "updated" else (prior, "prior"))
    assert ("because the cluster config file changed" in result.message) is (saved == "before the promotion")
    workers = "the new release's Workers run" if code == "updated" else "the old release's Workers start"
    assert f"{workers} with the settings from before the update. " in capfd.readouterr().err


def test_config_drift_blocks_the_new_release_but_not_fail_closed_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    site = tmp_path / "target-site"
    site.mkdir()
    release = SimpleNamespace(
        slot=ReleaseSlot(RELEASE_ID, tmp_path / "slot", site, metadata, remote_activated=True),
        ensure_supported=lambda: None,
        activate_workers=lambda: pytest.fail("activation after config drift"),
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release
    )
    ops.repo_snapshot(target)
    config_path.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")
    stops: list[bool] = []
    release.stop_prior_workers = lambda: stops.append(True) or OperationResult(Certainty.SUCCEEDED)

    assert ops.stop_workers().certainty == Certainty.SUCCEEDED
    assert stops == [True]
    assert ops.activate(_stage(metadata)).certainty == Certainty.UNKNOWN
    assert ops.start_target_workers(_stage(metadata)).certainty == Certainty.FAILED


@pytest.mark.parametrize("cause", [
    "config_changed", "release_changed", "checkout_unread", "checkout_changed", "commit_moved",
])
def test_an_activation_blocked_before_any_host_names_its_cause(
    cause: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, prior = _checkout(tmp_path)
    target = _target(repo)
    metadata = _metadata(repo, target)
    _run("git", "checkout", "-q", prior, cwd=repo)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    slot = SimpleNamespace(remote_activated=False, prior_metadata=None)
    release = SimpleNamespace(
        slot=slot, prior_hosts_match=lambda: cause != "release_changed",
        activate_workers=lambda: pytest.fail("a blocked activation reached the hosts"),
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path), hosts=(
            HostConfig("one", "tcp://127.0.0.1:26600"), HostConfig("two", "tcp://127.0.0.2:26600"))),
        release_manager=release)
    ops.repo_snapshot(target)
    slot.prior_metadata = object()
    if cause == "config_changed":
        config_path.write_text("[cluster]\nauto_heal = false\n", encoding="utf-8")
    elif cause == "checkout_unread":
        monkeypatch.setattr(ops, "_git", lambda *args, **_k: subprocess.CompletedProcess(args, 128, "", "fatal"))
    elif cause == "checkout_changed":
        (repo / "untracked.txt").write_text("left over", encoding="utf-8")
    elif cause == "commit_moved":
        _run("git", "checkout", "-q", target, cwd=repo)

    blocked = ops.activate(_stage(metadata))

    assert blocked == OperationResult(
        Certainty.UNKNOWN, "checkout_changed" if cause == "commit_moved" else cause,
        {"hosts_switched": 0, "hosts_not_reached": 2})


def test_release_cleanup_exception_cannot_skip_worktree_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    repo, _sha = _checkout(tmp_path)
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n", encoding="utf-8")
    release = SimpleNamespace(
        cleanup=lambda: (_ for _ in ()).throw(RuntimeError("cleanup failed"))
    )
    ops = update_command.SystemUpdateOps(
        repo, ClusterConfig(source=str(config_path)), release_manager=release
    )
    removed: list[Path | None] = []
    monkeypatch.setattr(
        ops, "_remove_worktree",
        lambda path: removed.append(path) or OperationResult(Certainty.SUCCEEDED),
    )
    checkout = tmp_path / "update-owned"
    ops._checkout = checkout

    with pytest.raises(RuntimeError, match="cleanup failed"):
        ops.cleanup_stage(_stage(ReleaseMetadata("2" * 40, "0.5.0", "0.6.0", SOURCE, DEPS)))

    assert removed == [checkout]
