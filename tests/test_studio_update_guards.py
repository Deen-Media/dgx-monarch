"""Studio update guards against scratch git checkouts; no Worker, unit, GPU or network is used.

The end-to-end cases run Studio's real review and execution, the real frozen
controller preparation and child admission, and the real verified transaction
with its real repository and activity guards against a scratch checkout and a
local bare origin. Only Worker staging and lifecycle steps are scripted,
because they need real Worker hosts.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import tempfile
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import comfy_ports, legacy_update, update_activity, update_command
from dgx_monarch.cli.receipt_sanitize import sanitize_note
from dgx_monarch.cli.update_end_state import END_STATES, RESTORE_UNCONFIRMED, find_end_sentence
from dgx_monarch.cli.update_inspect import inspect_checkout
from dgx_monarch.cli.update_lock import UpdateLock
from dgx_monarch.cli.update_release import ReleaseMetadata
from dgx_monarch.cli.update_repository import git_command, repository_snapshot
from dgx_monarch.cli.update_target import resolve_target
from dgx_monarch.cli.update_types import (
    Certainty,
    ExactReadback,
    OperationResult,
    RepoSnapshot,
    StagedRelease,
    UpdatePreconditionError,
    UpdateResult,
)
from dgx_monarch.cli.update_worktree import remove_worktree
from dgx_monarch.config import render_cluster_toml
from dgx_monarch.studio import management_update, update_controller
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.management_fields import parse

ORIGIN = "http://127.0.0.1:8188"
GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PATH": os.defpath, "LANG": "C", "LC_ALL": "C"}
OK = OperationResult(Certainty.SUCCEEDED)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           "-c", "commit.gpgsign=false", "-C", str(cwd), *args],
                          check=True, capture_output=True, text=True, env=GIT_ENV, timeout=60).stdout.strip()


def write_package(root: Path, version: str) -> None:
    (root / "src/dgx_monarch").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text('[project]\nname = "dgx-monarch"\ndependencies = ["torchmonarch==0.6.0"]\n')
    (root / "requirements.txt").write_text("torchmonarch==0.6.0\n")
    (root / "src/dgx_monarch/__init__.py").write_text(f'__version__ = "{version}"\nTORCHMONARCH_PIN = "0.6.0"\n')


@pytest.fixture
def scratch(tmp_path):
    """A driver checkout one commit behind a local bare origin, imported by a scratch ComfyUI."""
    origin, seed, checkout = tmp_path / "origin.git", tmp_path / "seed", tmp_path / "checkout"
    subprocess.run(["git", "init", "--bare", "-q", "-b", "main", str(origin)], check=True, env=GIT_ENV, timeout=60)
    subprocess.run(["git", "clone", "-q", str(origin), str(seed)], check=True, env=GIT_ENV, timeout=60, capture_output=True)
    git(seed, "checkout", "-q", "-b", "main")
    write_package(seed, "1.0.0")
    git(seed, "add", "-A")
    git(seed, "commit", "-q", "-m", "prior")
    git(seed, "push", "-q", "origin", "main")
    subprocess.run(["git", "clone", "-q", str(origin), str(checkout)], check=True, env=GIT_ENV, timeout=60, capture_output=True)
    checkout.chmod(0o755)
    write_package(seed, "1.0.1")
    git(seed, "commit", "-q", "-am", "target")
    git(seed, "push", "-q", "origin", "main")
    comfy = tmp_path / "comfy"
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "custom_nodes/dgx-monarch").symlink_to(checkout)
    python = tmp_path / "driver-venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("synthetic interpreter identity; never executed")
    python.chmod(0o755)
    config = tmp_path / "cluster.toml"
    config.write_text(render_cluster_toml([("worker-a", "127.0.0.1", 1)], "127.0.0.1", "single-node", "127.0.0.1",
                                          transport_security="trusted_fabric"))
    config.chmod(0o600)
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    identity = {"schema_version": 1, "state": "active", "config_digest": "driver-config",
                "config": {"executable": str(python), "source_files": [{"path": str(comfy / "main.py")}],
                           "listen": {"scheme": "http", "addresses": ["127.0.0.1"], "port": 8188}}}
    return SimpleNamespace(root=tmp_path, checkout=checkout.resolve(), config=config, state=state, python=python,
                           identity=identity, prior=git(checkout, "rev-parse", "HEAD"), target=git(seed, "rev-parse", "HEAD"))


IDLE = {"queue_running": [], "queue_pending": []}


class Queue:
    """The driver client: it answers only ComfyUI's queue, with what the test sets."""

    origin = ORIGIN

    @asynccontextmanager
    async def update_queue(self):
        yield await self.request("GET", "/queue")

    def __init__(self, answer=None):
        self.answer, self.asked = IDLE if answer is None else answer, 0

    async def request(self, method, path, data=None):
        assert (method, path, data) == ("GET", "/queue", None)
        self.asked += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class OwnerDriver:
    """A scripted owner unit: Studio's stop and start change only its reported state."""

    def __init__(self, identity):
        self.identity, self.state, self.calls = identity, identity["state"], []

    def inspect(self):
        return {**self.identity, "state": self.state}

    async def stop_for_update(self, reviewed, origin):
        assert origin == ORIGIN
        return await self.perform("stop", reviewed)

    async def perform(self, action, reviewed):
        assert reviewed == self.inspect()
        self.calls.append(action)
        self.state = "inactive" if action == "stop" else "active"
        return "succeeded", {"observed_identity": self.inspect()}


def closed_port() -> int:
    """A loopback port nothing listens on: a stopped driver refuses the connection.

    Another process could take the port between close and probe; that would make
    the guard tests flaky in one run, never silently pass a broken guard.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def stopped_driver_ports(monkeypatch):
    port = closed_port()
    # Local discovery finds only the stopped driver's port and no ComfyUI process,
    # whatever else runs on this machine. The probe itself stays real.
    monkeypatch.setattr(comfy_ports, "find_comfy_ports", lambda: {f"127.0.0.1:{port}": None})
    return port


@pytest.mark.parametrize(("host", "blockers"), [(None, ()), ("named", ("activity_unknown",))])
def test_real_activity_guard_passes_a_stopped_driver_only_without_an_explicit_host(stopped_driver_ports, host, blockers):
    named = f"127.0.0.1:{stopped_driver_ports}" if host else None
    assert comfy_ports.driver_probe(named, comfy_ports.find_comfy_ports()) == (None, True)
    snapshot = update_activity.activity_snapshot(named, 0, comfy_ports, lambda: 0)
    assert snapshot.blockers() == blockers


@pytest.mark.parametrize(("origin", "expected"), [
    ("http://127.0.0.1:8188", "127.0.0.1:8188"), ("https://studio-driver.invalid:8443", None)])
def test_legacy_gets_only_a_plain_http_origin(origin, expected):
    # comfy_ports dials http://host; an https origin would be probed under the wrong scheme.
    assert management_update.legacy_driver_host(origin) == expected


class ScratchOps:
    """The verified transaction's backend for a scratch checkout.

    Repository, target and activity observations and the driver commit are
    real. Worker staging, stop, start, Doctor and smoke are scripted.
    """

    def __init__(self, repo, config, *, driver_host, privileged_process_inspection, refuse_stage=False, log=None):
        self.repo, self.driver_host, self.refuse_stage, self.log = repo, driver_host, refuse_stage, log
        self.privileged_process_inspection = privileged_process_inspection
        self.root = Path(tempfile.mkdtemp(prefix="stage-", dir=repo.parent))
        self.staged_checkout: Path | None = None
        log.append(("driver_host", driver_host))

    def _git(self, *args, cwd=None, timeout=60):
        return git_command(self.repo, subprocess.run, *args, cwd=cwd, timeout=timeout)

    def resolve_target(self, target_ref):
        return resolve_target(target_ref, self._git)

    def repo_snapshot(self, target_sha):
        return repository_snapshot(target_sha, self._git)

    def activity_snapshot(self):
        return update_activity.activity_snapshot(self.driver_host, 0, comfy_ports, lambda: 0)

    def stage(self, target_sha):
        if self.refuse_stage:
            raise UpdatePreconditionError("release_layout_unsupported", "verified update could not prove a supported Worker installation")
        self.staged_checkout = self.root / "update-target"
        assert self._git("worktree", "add", "--detach", str(self.staged_checkout), target_sha).returncode == 0
        metadata, _ = inspect_checkout(self.staged_checkout, target_sha)
        return StagedRelease(metadata.target_sha, metadata.version, metadata.torchmonarch_pin, metadata.source_manifest,
                             metadata.dependency_manifest, True, True, True, True, 1, 1, 1)

    def recheck_dependencies(self):
        return None

    def _step(self, name):
        self.log.append(name)
        return OK

    def stop_workers(self):
        return self._step("stop_workers")

    def activate(self, staged):
        return self._step("activate")

    def start_target_workers(self, staged):
        return self._step("start_target_workers")

    def doctor(self):
        return self._step("doctor")

    def cluster_smoke(self, staged):
        return self._step("cluster_smoke")

    def exact_readback(self, staged):
        return ExactReadback(Certainty.SUCCEEDED, 1, 1, staged.target_sha, staged.version, staged.torchmonarch_pin,
                             staged.source_manifest)

    def commit_driver(self, staged):
        merged = self._git("merge", "--ff-only", staged.target_sha)
        return OK if merged.returncode == 0 else OperationResult(Certainty.UNKNOWN)

    def finalize(self, staged):
        return self._step("finalize")

    def cleanup_stage(self, staged):
        return remove_worktree(self.staged_checkout, self.root, self._git)


def wire_scratch_update(scratch, monkeypatch, *, refuse_stage=False):
    log: list = []
    monkeypatch.setattr(update_controller, "SOURCE", scratch.checkout / "src/dgx_monarch")
    monkeypatch.setattr(update_controller, "sys", SimpleNamespace(executable=str(scratch.python)))
    monkeypatch.setattr(update_controller.signal, "signal", lambda *args: None)
    monkeypatch.setattr(update_controller, "make_output_optional", lambda: None)  # it replaces this process's streams for good
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: UpdateLock(path, state_root=scratch.root / "locks"))
    monkeypatch.setattr(update_command, "SystemUpdateOps", lambda repo, config, **kwargs:
                        ScratchOps(repo, config, refuse_stage=refuse_stage, log=log, **kwargs))

    def run_in_process(prepared):
        # The same frozen manifest and child entrypoint, without a second interpreter.
        root = Path(prepared["path"])
        return update_controller.settled_result(root, update_controller.child(root, json.loads((root / "manifest.json").read_text())))
    monkeypatch.setattr(update_controller, "run", run_in_process)
    return log


@pytest.mark.parametrize("refuse_stage", [False, True])
def test_studio_verified_apply_on_scratch_checkout_and_bare_origin(scratch, monkeypatch, stopped_driver_ports, refuse_stage):
    log = wire_scratch_update(scratch, monkeypatch, refuse_stage=refuse_stage)
    driver = OwnerDriver(scratch.identity)
    updates = management_update.Updates(scratch.config, driver, ORIGIN, scratch.state, Queue())
    parameters = parse("update", {"repo": str(scratch.checkout), "stop_driver": True, "restore_driver": True})
    plan = updates.preview(parameters)
    assert plan["mode"] == "verified" and plan["release"]["target_sha"] == scratch.target
    assert plan["driver_checkout"]["resolved"] == str(scratch.checkout) and "activity" in plan["review_scope"]
    checkpoints: list = []
    state, receipt = asyncio.run(updates.execute(parameters, plan, checkpoints.append))
    head = git(scratch.checkout, "rev-parse", "HEAD")
    # The guard saw the stopped driver with no explicit host and let the transaction run.
    assert log[0] == ("driver_host", None)
    assert [step["name"] for step in receipt["update"]["steps"]][:3] == ["target_resolution", "repository_guard", "activity_guard"]
    if refuse_stage:
        # A definite refusal before any Worker change restores the reviewed driver.
        assert (state, receipt["settlement"], head) == ("failed", "refused", scratch.prior)
        assert receipt["update"]["status"] == "failed" and "worker_stop" not in json.dumps(receipt["update"]["steps"])
        assert "could not prove a supported Worker installation" in json.dumps(receipt["update"]["notes"])
    else:
        assert (state, receipt["settlement"], head) == ("succeeded", "succeeded", scratch.target)
        assert receipt["update"]["status"] == "succeeded" and "stop_workers" in log and "finalize" in log
    assert driver.calls == ["stop", "start"] and receipt["controller_cleaned"] is True
    assert not Path(receipt["controller"]["path"]).exists()
    assert [entry.get("phase") for entry in checkpoints if entry.get("phase")][:3] == [
        "controller_prepared", "driver_stop_requested", "verified_update_requested"]


def test_scratch_apply_with_a_named_host_is_refused_by_the_real_guard(scratch, monkeypatch, stopped_driver_ports):
    """The pre-fix shape: naming the stopped driver makes the activity guard refuse, so ComfyUI must not stay down."""
    log = wire_scratch_update(scratch, monkeypatch)
    scratch_ops = update_command.SystemUpdateOps
    monkeypatch.setattr(update_command, "SystemUpdateOps", lambda repo, config, **kwargs:
                        scratch_ops(repo, config, **{**kwargs, "driver_host": f"127.0.0.1:{stopped_driver_ports}"}))
    driver = OwnerDriver(scratch.identity)
    updates = management_update.Updates(scratch.config, driver, ORIGIN, scratch.state, Queue())
    parameters = parse("update", {"repo": str(scratch.checkout), "stop_driver": True, "restore_driver": True})
    state, receipt = asyncio.run(updates.execute(parameters, updates.preview(parameters), lambda value: None))
    assert log[0] == ("driver_host", f"127.0.0.1:{stopped_driver_ports}")
    assert (state, receipt["settlement"], receipt["result_code"]) == ("failed", "refused", "activity_unknown")
    assert driver.calls == ["stop", "start"] and git(scratch.checkout, "rev-parse", "HEAD") == scratch.prior


@pytest.fixture
def mocked_execution(tmp_path, monkeypatch):
    """Studio execution with every backend effect scripted, to pin the restore policy."""
    repo = tmp_path / "repo"
    repo.mkdir()
    comfy = tmp_path / "comfy"
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "custom_nodes/dgx-monarch").symlink_to(repo)
    identity = {"state": "active", "config_digest": "driver-config",
                "config": {"source_files": [{"path": str(comfy / "main.py")}],
                           "listen": {"scheme": "http", "addresses": ["127.0.0.1"], "port": 8188}}}
    prior = ReleaseMetadata("a" * 40, "1.0", "0.6.0", "f" * 64, "d" * 64)
    reviewed = {"token": "token", "mode": "verified", "prior_commit": "a" * 40, "prior_release": asdict(prior),
                "checkout": {"path": "reviewed"}, "release": {"target_sha": "b" * 40}, "driver_identity": identity,
                "driver_checkout": {"link": str(comfy / "custom_nodes/dgx-monarch"), "resolved": str(repo.resolve())},
                "controller": {"executable": "bound"}}
    driver = OwnerDriver(identity)
    ops = SimpleNamespace(repo=repo.resolve(), repo_snapshot=lambda target: RepoSnapshot("a" * 40, True, True))
    queue = Queue()
    updates = management_update.Updates(tmp_path / "cluster.toml", driver, ORIGIN, tmp_path, queue)
    monkeypatch.setattr(updates, "operations", lambda parameters: ops)
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: nullcontext(SimpleNamespace(fileno=lambda: 123)))
    monkeypatch.setattr(management_update, "checkout_identity", lambda path: reviewed["checkout"])
    monkeypatch.setattr(management_update, "inspect_checkout", lambda *args: (prior, ()))
    monkeypatch.setattr(update_controller, "binding", lambda driver: reviewed["controller"])
    monkeypatch.setattr(update_controller, "cleanup", lambda prepared: driver.calls.append("cleanup"))
    monkeypatch.setattr(update_controller, "stderr_tail", lambda prepared: ["refusing to update (release_slot_worker)"])
    hosts: list = []
    def prepare(directory, config, repo, plan, host, privileged, lock_fd):
        hosts.append(host)
        return {"private": "controller"}
    monkeypatch.setattr(update_controller, "prepare", prepare)
    return SimpleNamespace(updates=updates, reviewed=reviewed, driver=driver, hosts=hosts, queue=queue)


def verified(status, *names, code="refused"):
    return {"status": status, "steps": [{"name": name, "status": "succeeded"} for name in names], "notes": [code]}


@pytest.mark.parametrize(("mode", "result", "expected", "calls"), [
    ("verified", UpdateResult(0, "updated", "done", verified("succeeded", "activity_guard", "worker_stop")), "succeeded",
     ["stop", "start", "cleanup"]),
    ("verified", UpdateResult(2, "activity_unknown", "blocked", verified("failed", "target_resolution", "repository_guard")),
     "failed", ["stop", "start", "cleanup"]),
    ("verified", UpdateResult(1, "start_failed", "rolled back", verified("failed", "activity_guard", "worker_stop", "activation")),
     "failed", ["stop"]),
    ("verified", UpdateResult(1, "start_unknown", "unknown", verified("partial", "activity_guard", "worker_stop")), "unknown",
     ["stop"]),
    ("legacy", UpdateResult(2, "legacy_refused", "refused", {"mode": "legacy"}), "failed", ["stop", "start", "cleanup"]),
    ("legacy", UpdateResult(75, "legacy_refused", "refused", {"mode": "legacy"}), "failed", ["stop", "start", "cleanup"]),
    ("legacy", UpdateResult(1, "legacy_incomplete", "incomplete", {"mode": "legacy"}), "unknown", ["stop"]),
    ("legacy", UpdateResult(0, "legacy_updated", "done", {"mode": "legacy"}), "succeeded", ["stop", "start", "cleanup"]),
    ("verified", UpdateResult(2, "controller_refused", "changed", {"mutation_started": False}), "failed",
     ["stop", "start", "cleanup"]),
    ("verified", UpdateResult(1, "controller_unsettled", "missing", {}), "unknown", ["stop"]),
])
def test_restoration_follows_the_classified_receipt(mocked_execution, monkeypatch, mode, result, expected, calls):
    case = mocked_execution
    case.reviewed["mode"] = mode
    monkeypatch.setattr(update_controller, "run", lambda prepared: result)
    parameters = {"mode": mode, "stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert (state, case.driver.calls) == (expected, calls)
    assert case.hosts == [None if mode == "verified" else "127.0.0.1:8188"]
    # The child's own reason is kept, bounded and sanitized, in place of a constant message.
    assert receipt["controller_stderr"] == ["refusing to update (release_slot_worker)"]
    assert receipt["result_message"] == result.message and receipt["result_code"] == result.code
    if receipt["settlement"] == "settled_after_change":
        assert "Driver restoration was not attempted" in receipt["recovery"]


def test_refusal_before_any_change_is_failed_and_never_stops_the_driver(mocked_execution, monkeypatch):
    case = mocked_execution
    monkeypatch.setattr(management_update, "checkout_identity", lambda path: {"path": "changed"})
    monkeypatch.setattr(update_controller, "run", lambda prepared: pytest.fail("controller ran after a refusal"))
    parameters = {"mode": "verified", "stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert state == "failed" and receipt["refusal"]["code"] == "update_changed"
    assert case.driver.calls == [] and case.hosts == []


def test_unauthorized_stop_is_refused_before_the_controller_is_frozen(mocked_execution):
    case = mocked_execution
    parameters = {"mode": "verified", "stop_driver": False, "restore_driver": False, "privileged_process_inspection": False}
    state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert (state, receipt["refusal"]["code"]) == ("failed", "update_driver") and case.hosts == [] and case.driver.calls == []


@pytest.mark.parametrize(("slots", "code"), [(2, "update_release_slot"), (75, "update_release_slot_unknown"), (None, None)])
def test_legacy_review_runs_the_release_slot_check_before_any_fetch_or_stop(scratch, monkeypatch, slots, code):
    order: list = []
    monkeypatch.setattr(legacy_update, "_release_slot_refusal", lambda config: order.append(("slots", len(config.hosts))) or slots)
    monkeypatch.setattr(legacy_update, "_contract_edited", lambda repo: order.append("contract") or False)
    monkeypatch.setattr(legacy_update, "_fetch_candidate", lambda repo: order.append("fetch"))
    monkeypatch.setattr(update_controller, "SOURCE", scratch.checkout / "src/dgx_monarch")
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: UpdateLock(path, state_root=scratch.root / "locks"))
    driver = OwnerDriver(scratch.identity)
    updates = management_update.Updates(scratch.config, driver, ORIGIN, scratch.state)
    parameters = parse("update", {"repo": str(scratch.checkout), "mode": "legacy", "stop_driver": True, "restore_driver": True})
    with pytest.raises(StudioError) as refused:
        updates.preview(parameters)
    assert driver.calls == []
    if code:
        assert refused.value.code == code and order == [("slots", 1)]
        assert "Nothing was fetched or changed" in str(refused.value)
    else:
        # The slot check passed, so review continued to the fetch, which then refused.
        assert order == [("slots", 1), "contract", "fetch"]
        assert "candidate could not be established" in str(refused.value)
        assert "The companion's own output names the cause" in str(refused.value)


@pytest.mark.parametrize("silent", [False, True])
def test_an_origin_that_cannot_be_read_is_told_at_review_before_the_driver_stops(scratch, monkeypatch, silent):
    wire_scratch_update(scratch, monkeypatch)
    git(scratch.checkout, "remote", "set-url", "origin", str(scratch.root / "gone.git"))
    if silent:
        def resolve(self, target_ref):
            def run(*args, **kwargs):
                raise subprocess.TimeoutExpired(args, kwargs["timeout"])

            return resolve_target(target_ref, lambda *args, timeout=60: git_command(self.repo, run, *args, timeout=timeout))

        monkeypatch.setattr(management_update.SystemUpdateOps, "resolve_target", resolve)
    driver = OwnerDriver(scratch.identity)
    updates = management_update.Updates(scratch.config, driver, ORIGIN, scratch.state, Queue())
    with pytest.raises(StudioError) as refused:
        updates.preview(parse("update", {"repo": str(scratch.checkout), "stop_driver": True, "restore_driver": True}))
    said = str(refused.value)
    assert refused.value.code == "update_target" and "nothing was changed" in said and "`git fetch origin`" in said
    assert ("did not end within 180 s" if silent else "does not appear to be a git repository") in said
    assert driver.calls == []


def test_preview_refuses_a_companion_running_other_source_than_the_checkout(scratch, monkeypatch):
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: UpdateLock(path, state_root=scratch.root / "locks"))
    # SOURCE stays the companion's own package, which differs from the scratch checkout.
    updates = management_update.Updates(scratch.config, OwnerDriver(scratch.identity), ORIGIN, scratch.state)
    parameters = parse("update", {"repo": str(scratch.checkout), "stop_driver": True})
    with pytest.raises(StudioError, match="differs from the selected checkout") as refused:
        updates.preview(parameters)
    assert refused.value.code == "update_controller_source"


def receipts_folder(scratch):
    folder = scratch.root / "receipts"
    folder.mkdir(mode=0o700)
    return folder


def test_a_taken_receipt_path_refuses_at_review_and_again_before_the_driver_stops(scratch, monkeypatch, stopped_driver_ports):
    log = wire_scratch_update(scratch, monkeypatch)
    driver = OwnerDriver(scratch.identity)
    updates = management_update.Updates(scratch.config, driver, ORIGIN, scratch.state, Queue())
    folder = receipts_folder(scratch)
    (folder / "earlier.json").write_text("an earlier receipt\n")
    with pytest.raises(StudioError) as refused:
        updates.preview(parse("update", {"repo": str(scratch.checkout), "stop_driver": True, "restore_driver": True,
                                         "receipt": str(folder / "earlier.json")}))
    assert refused.value.code == "update_receipt" and "already exists" in str(refused.value)
    parameters = parse("update", {"repo": str(scratch.checkout), "stop_driver": True, "restore_driver": True,
                                  "receipt": str(folder / "update.json")})
    plan = updates.preview(parameters)
    assert plan["receipt_path"] == str(folder / "update.json")
    (folder / "update.json").write_text("taken after the review\n")
    state, receipt = asyncio.run(updates.execute(parameters, plan, lambda value: None))
    # Refused before the stop: ComfyUI keeps running and nothing moved.
    assert (state, receipt["refusal"]["code"]) == ("failed", "update_receipt")
    assert driver.calls == [] and "stop_workers" not in log
    assert git(scratch.checkout, "rev-parse", "HEAD") == scratch.prior
    assert (folder / "update.json").read_text() == "taken after the review\n"


@pytest.mark.parametrize("taken", [False, True])
def test_a_finished_update_stays_finished_when_its_receipt_cannot_be_written(scratch, monkeypatch, stopped_driver_ports,
                                                                           taken):
    from dgx_monarch.cli import update_transaction

    wire_scratch_update(scratch, monkeypatch)
    destination = receipts_folder(scratch) / "update.json"
    real = update_transaction.execute_verified_update

    def execute(request, ops):
        result = real(request, ops)
        if taken:
            destination.write_text("another writer took the path after every check\n")
        return result
    monkeypatch.setattr(update_transaction, "execute_verified_update", execute)
    driver = OwnerDriver(scratch.identity)
    updates = management_update.Updates(scratch.config, driver, ORIGIN, scratch.state, Queue())
    parameters = parse("update", {"repo": str(scratch.checkout), "stop_driver": True, "restore_driver": True,
                                  "receipt": str(destination)})
    state, receipt = asyncio.run(updates.execute(parameters, updates.preview(parameters), lambda value: None))
    # The update finished, so it reads finished and ComfyUI starts again, receipt file or not.
    assert (state, receipt["settlement"], receipt["update"]["status"]) == ("succeeded", "succeeded", "succeeded")
    assert driver.calls == ["stop", "start"] and git(scratch.checkout, "rev-parse", "HEAD") == scratch.target
    if taken:
        assert receipt["receipt_publication"] == {"state": "failed", "path": str(destination),
                                                  "reason": "FileExistsError",
                                                  "note": management_update.RECEIPT_NOT_WRITTEN}
        assert destination.read_text() == "another writer took the path after every check\n"
    else:
        assert receipt["receipt_publication"] == {"state": "published", "path": str(destination)}
        assert json.loads(destination.read_text())["status"] == "succeeded"


@pytest.mark.parametrize(("result", "expected"), [
    # Refused at admission: no update ran, so there was no receipt to publish and no claim is made.
    (UpdateResult(2, "controller_refused", "taken", {"mutation_started": False}), None),
    # No settlement: whether the child reached the receipt is unknown, and the record says so.
    (UpdateResult(1, "controller_unsettled", "missing", {}),
     {"state": "unknown", "note": management_update.RECEIPT_UNKNOWN}),
    # Settled, but no publication record: the file may exist, so it is unknown, never "not written".
    (UpdateResult(0, "updated", "done", verified("succeeded", "activity_guard", "worker_stop")),
     {"state": "unknown", "note": management_update.RECEIPT_UNKNOWN}),
])
def test_the_receipt_publication_claims_only_what_the_controller_shows(mocked_execution, monkeypatch, tmp_path,
                                                                     result, expected):
    case = mocked_execution
    folder = tmp_path / "receipts"
    folder.mkdir(mode=0o700)
    case.reviewed["receipt_path"] = str(folder / "update.json")
    monkeypatch.setattr(update_controller, "run", lambda prepared: result)
    parameters = {"mode": "verified", "stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    _state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    if expected is None:
        assert "receipt_publication" not in receipt
    else:
        assert receipt["receipt_publication"] == {**expected, "path": str(folder / "update.json")}


def test_every_end_state_sentence_is_found_with_and_without_its_prefix():
    for sentence in END_STATES.values():
        for whole in (sentence, RESTORE_UNCONFIRMED + sentence):
            assert find_end_sentence(["code", whole, "a later note"]) == whole
        assert find_end_sentence([sentence[:-1], f"note: {sentence}", 7]) is None
    assert find_end_sentence(None) is None and find_end_sentence("not a list of notes") is None
    for sentence in END_STATES.values():
        # The receipt keeps each sentence as a sanitized note, so the note matches only if sanitizing keeps it whole.
        for whole in (sentence, RESTORE_UNCONFIRMED + sentence):
            assert sanitize_note(whole) == whole


@pytest.mark.parametrize("prefix", ["", RESTORE_UNCONFIRMED])
@pytest.mark.parametrize("key", sorted(END_STATES))
def test_the_end_state_sentence_is_shown_whole(mocked_execution, monkeypatch, key, prefix):
    case = mocked_execution
    sentence = prefix + END_STATES[key]
    head = "worker start was not confirmed after the new release was activated; services remain fail-closed"
    receipt = verified("failed", "activity_guard", "worker_stop", "activation")
    receipt["notes"] = ["start_failed", sentence, "a later note"]
    monkeypatch.setattr(update_controller, "run", lambda prepared: UpdateResult(1, "start_failed", f"{head}. {sentence}",
                                                                                receipt))
    parameters = {"mode": "verified", "stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    state, kept = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert (state, kept["settlement"]) == ("failed", "settled_after_change")
    assert kept["result_message"] == head and kept["end_state"] == sentence
    # The recovery names where the hosts were left, not a restore the steps never confirmed.
    assert sentence in kept["recovery"] and "Driver restoration was not attempted" in kept["recovery"]


@pytest.mark.parametrize(("answer", "reason"), [
    ({"queue_running": [[1, "prompt-a", {}, {}, []]], "queue_pending": []}, "1 running and 0 queued"),
    ({"queue_running": [], "queue_pending": [[2, "prompt-b"], [3, "prompt-c"]]}, "0 running and 2 queued"),
    (StudioError("driver_unavailable", "The driver did not answer.", 502), "could not read"),
    (StudioError("driver_response_limit", "The driver answer is too large.", 502), "could not read"),
    ({"queue_running": []}, "could not read"),
    (["not", "a", "queue"], "could not read"),
])
def test_a_busy_or_unread_driver_queue_refuses_before_the_driver_stops(mocked_execution, monkeypatch, answer, reason):
    case = mocked_execution
    case.queue.answer = answer
    monkeypatch.setattr(update_controller, "run", lambda prepared: pytest.fail("the update ran"))
    parameters = {"mode": "verified", "stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert (state, receipt["refusal"]["code"]) == ("failed", "update_driver_busy")
    assert reason in receipt["refusal"]["message"]
    # Nothing was stopped, so ComfyUI keeps running; only the frozen controller is removed.
    assert case.driver.calls == ["cleanup"] and case.queue.asked == 1 and receipt["controller_cleaned"] is True


def test_a_stopped_driver_needs_no_queue_answer(mocked_execution, monkeypatch):
    case = mocked_execution
    case.reviewed["driver_identity"]["state"] = case.driver.state = "inactive"
    case.queue.answer = StudioError("driver_unavailable", "The driver did not answer.", 502)
    result = UpdateResult(0, "updated", "done", verified("succeeded", "activity_guard", "worker_stop"))
    monkeypatch.setattr(update_controller, "run", lambda prepared: result)
    parameters = {"mode": "verified", "stop_driver": False, "restore_driver": False, "privileged_process_inspection": False}
    state, _receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert state == "succeeded" and case.queue.asked == 0 and case.driver.calls == ["cleanup"]


def test_an_update_lock_held_elsewhere_refuses_before_any_change(mocked_execution, monkeypatch, tmp_path):
    case = mocked_execution
    root = tmp_path / "locks"
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: UpdateLock(path, state_root=root))
    monkeypatch.setattr(update_controller, "run", lambda prepared: pytest.fail("the update ran"))
    parameters = {"mode": "verified", "stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    with UpdateLock(case.updates.operations(parameters).repo, state_root=root):
        state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert (state, receipt["refusal"]["code"]) == ("failed", "update_lock")
    assert "nothing changed" in receipt["refusal"]["message"]
    assert case.driver.calls == [] and case.hosts == [] and case.queue.asked == 0


def test_review_refuses_while_another_update_holds_the_lock(scratch, monkeypatch):
    root = scratch.root / "locks"
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: UpdateLock(path, state_root=root))
    updates = management_update.Updates(scratch.config, OwnerDriver(scratch.identity), ORIGIN, scratch.state, Queue())
    parameters = parse("update", {"repo": str(scratch.checkout), "stop_driver": True})
    with UpdateLock(scratch.checkout, state_root=root), pytest.raises(StudioError) as refused:
        updates.preview(parameters)
    assert refused.value.code == "update_lock"


@pytest.mark.parametrize("mode", ["verified", "legacy"])
@pytest.mark.parametrize("scenario", [
    "missing_client", "missing_running", "missing_pending", "null", "invalid_json",
    "non_list", "both_busy", "pending_cleanup", "running", "oversize", "redirect", "timeout",
    "limit", "unverified", "cancel", "process_drift", "inactive", "stop_timeout",
    "coupling", "first_running", "checkpoint_pending",
    "partial", "duplicate", "origin_drift", "unit_drift", "checkpoint_failure",
    "cancel_first", "stop_interrupted", "unreadable_readback",
    "response_teardown",
    "closed_first", "closed_final", "cancel_final", "prepared_failure", "prepared_inactive",
    "before_update_inactive", "after_stop_failure", "after_stop_closed", "after_stop_cancel",
])
def test_update_stop_observes_the_bound_queue_at_dispatch(mocked_execution, monkeypatch, mode, scenario):
    import logging
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    from dgx_monarch.studio import comfy, driver_service

    def deny(*args, **kwargs):
        pytest.fail("unexpected process or transport")

    for target, attributes in (
        (subprocess, ("Popen",)), (os, ("kill", "killpg", "system")),
        (socket, ("getaddrinfo", "create_connection")),
        (socket.socket, ("connect", "connect_ex", "sendto")),
    ):
        for name in attributes:
            monkeypatch.setattr(target, name, deny)

    case = mocked_execution
    active = scenario not in ("inactive", "prepared_inactive", "before_update_inactive")
    identity = case.reviewed["driver_identity"]
    identity["config"]["listen"] = {"scheme": "http", "addresses": ["192.0.2.15"], "port": 8421}
    identity.update(process={"pid": 901, "start_ticks": 7} if active else None,
                    invocation_id="reviewed", state="active" if active else "inactive")
    case.reviewed["mode"] = mode
    origin = "http://192.0.2.15:8421"
    service = object.__new__(driver_service.DriverService)
    service.unit, service.origin = "driver.service", origin
    case.updates.driver, case.updates.origin = service, origin
    params = {"mode": mode, "stop_driver": active, "restore_driver": active, "privileged_process_inspection": False}
    trace, sessions = [], []
    local = threading.local()
    submit = ThreadPoolExecutor.submit

    # A pool can reuse the same thread for two distinct submissions.
    def record_submit(pool, fn, *args, **kwargs):
        def job():
            local.job = object()
            return fn(*args, **kwargs)
        return submit(pool, job)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", record_submit)

    def record(name):
        trace.append((name, threading.current_thread(), getattr(local, "job", None)))

    def names():
        return [row[0] for row in trace]

    handle = logging.Logger.handle

    def observe(logger, message):
        if logger.name.startswith("dgx_monarch") and "answer" in names() and "stop" not in names():
            record("log")
        return handle(logger, message)

    monkeypatch.setattr(logging.Logger, "handle", observe)

    @contextmanager
    def lock(repo):
        try:
            yield SimpleNamespace(fileno=lambda: 123)
        finally:
            record("unlock")

    monkeypatch.setattr(management_update, "update_lock", lock)
    prepared = None

    def checkpoint(value):
        nonlocal prepared
        if value.get("phase") == "controller_prepared":
            prepared = value["controller"]
            if scenario in ("prepared_failure", "prepared_inactive"):
                raise OSError("prepared checkpoint failed")
        if scenario == "after_stop_failure" and "driver_stop" in value:
            raise OSError("receipt checkpoint failed")
        if scenario == "before_update_inactive" and value.get("phase") == mode + "_update_requested":
            raise OSError("request checkpoint failed")
        record(value.get("phase", "receipt"))
        if scenario == "checkpoint_failure" and value.get("phase") == "driver_stop_requested":
            raise OSError("checkpoint failed")

    def inspect():
        if "stop" in names() and "start" not in names():
            record("readback")
            if scenario == "unreadable_readback":
                raise StudioError("driver_service_identity", "Readback failed.", 409)
            return dict(identity, state="inactive", process=None)
        if "driver_stop_requested" in names() and "stop" not in names():
            record("final_inspect")
            if scenario == "coupling":
                raise StudioError("driver_service_identity", "Coupled to another service.", 409)
            if scenario == "process_drift":
                return dict(identity, process={"pid": 901, "start_ticks": 8})
        else:
            record("inspect")
        return dict(identity)

    monkeypatch.setattr(service, "inspect", inspect)
    monkeypatch.setattr(comfy, "MAX_BODY_BYTES", 128)

    @asynccontextmanager
    async def queue_request(session, method, url, **options):
        assert not session.closed and session.loop is asyncio.get_running_loop()
        assert (method, url) == ("GET", origin + "/api/queue")
        assert options["allow_redirects"] is False
        assert options["timeout"].total == comfy.REQUEST_TIMEOUT_S
        sessions.append(session)
        final = len(sessions) > 1
        record("second" if final else "first")
        if scenario == ("closed_final" if final else "closed_first"):
            raise RuntimeError("Session is closed")
        if scenario == "cancel_final" and final:
            raise asyncio.CancelledError
        if scenario == "cancel_first" and not final:
            raise asyncio.CancelledError
        kind = scenario if "final_inspect" in names() else "idle"
        if scenario == "checkpoint_pending" and "driver_stop_requested" in names():
            kind = "pending"
        if scenario == "first_running" and not final:
            kind = "running"
        if kind == "timeout":
            raise TimeoutError
        data = {"queue_running": [], "queue_pending": []}
        if kind in ("missing_running", "missing_pending"):
            del data[kind.replace("missing_", "queue_")]
        if kind in ("running", "both_busy"):
            data["queue_running"].append([1, "running"])
        if kind in ("pending_cleanup", "pending", "both_busy"):
            data["queue_pending"].append([2, "pending"])
        if kind == "null":
            data["queue_running"] = None
        if kind == "non_list":
            data["queue_pending"] = {}
        body = b"{" if kind == "invalid_json" else json.dumps(data).encode()
        if kind == "duplicate":
            body = b'{"queue_running":[[1]],"queue_running":[],"queue_pending":[]}'

        async def chunks(size):
            yield body
            if kind in ("limit", "oversize"):
                yield b" " * (128 - len(body))
            if kind == "oversize":
                record("over_limit")
                yield b" "
                pytest.fail("reader continued past the byte limit")

            if kind == "origin_drift":
                service.origin = "http://192.0.2.16:8421"
            if kind == "unit_drift":
                service.unit = "replacement.service"
            record("answer" if final else "first_reply")

        yield SimpleNamespace(status={"redirect": 302, "partial": 206}.get(kind, 200),
                              content=SimpleNamespace(iter_chunked=chunks))
        if final and kind in ("limit", "unverified", "cancel", "stop_timeout"):
            assert "stop" in names(), "response teardown delayed dispatch"
        if kind == "response_teardown":
            assert "stop" in names()
            raise OSError("response teardown failed")
        if kind in ("after_stop_closed", "after_stop_cancel"):
            assert "stop" in names()
            raise RuntimeError("Session is closed") if kind == "after_stop_closed" else asyncio.CancelledError()

    class Session:
        request = queue_request

        def __init__(self, **kwargs):
            self.loop = asyncio.get_running_loop()
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            await self.close()

        async def close(self):
            assert self.loop is asyncio.get_running_loop()
            self.closed = True

    monkeypatch.setattr(comfy.aiohttp, "ClientSession", Session)

    def cleanup(controller):
        assert controller is prepared and prepared is not None
        record("cleanup")
        # Inject failure only on the refusal path, never after an update.
        if scenario == "pending_cleanup" and "stop" not in names():
            raise OSError("cleanup failed")

    def update(controller):
        assert controller is prepared
        record("update")
        if mode == "legacy":
            return UpdateResult(0, "legacy_updated", "done", {"mode": "legacy"})
        return UpdateResult(0, "updated", "done", verified("succeeded", "activity_guard", "worker_stop"))

    monkeypatch.setattr(update_controller, "run", update)
    monkeypatch.setattr(update_controller, "cleanup", cleanup)
    monkeypatch.setattr(update_controller, "receipt_publication", lambda *args: None)

    async def execute():
        loop = asyncio.get_running_loop()
        release = threading.Event()

        def command(argv, **kwargs):
            assert threading.current_thread() is not trace[2][1]
            assert argv == ["systemctl", "--user", argv[2], "--", service.unit]
            assert argv[2] in ("stop", "start") and kwargs["timeout"] == 30
            record(argv[2])
            if scenario == "stop_timeout":
                raise subprocess.TimeoutExpired(argv, 30)
            if scenario == "stop_interrupted":
                raise InterruptedError
            if scenario == "cancel" and argv[2] == "stop":
                def cancel():
                    task.cancel()
                    loop.call_soon(release.set)
                loop.call_soon_threadsafe(cancel)
                assert release.wait(5)
                record("command_done")
            return SimpleNamespace(returncode=1 if scenario == "unverified" else 0)

        monkeypatch.setattr(subprocess, "run", command)
        client = comfy.ComfyClient(origin)
        async with comfy.aiohttp.ClientSession() as parent:
            client.session = parent
            case.updates.client = None if scenario == "missing_client" else client
            task = asyncio.create_task(case.updates.execute(params, case.reviewed, checkpoint))
            try:
                return await task
            finally:
                release.set()
                if sessions:
                    assert sessions[0] is parent and not parent.closed

    if scenario == "after_stop_failure":
        with pytest.raises(OSError, match="receipt checkpoint"):
            asyncio.run(execute())
        assert names()[-3:] == ["stop", "readback", "unlock"]
        assert not {"cleanup", "start", "update"}.intersection(names())
        return
    if scenario in ("cancel_first", "checkpoint_failure", "prepared_failure", "prepared_inactive", "before_update_inactive"):
        with pytest.raises(asyncio.CancelledError if scenario == "cancel_first" else OSError):
            asyncio.run(execute())
        assert names()[-2:] == ["cleanup", "unlock"] and names().count("cleanup") == 1
        assert not {"stop", "start", "update", "second"}.intersection(names())
        return
    if scenario in ("process_drift", "coupling", "origin_drift", "unit_drift"):
        state, receipt = asyncio.run(execute())
        assert (state, receipt["refusal"]["code"], receipt["controller_cleaned"]) == ("failed", "driver_service_identity", True)
        assert "final_inspect" in names() and names()[-1] == "unlock"
        assert len(sessions) == (2 if scenario in ("origin_drift", "unit_drift") else 1)
        assert names()[-2] == "cleanup" and names().count("cleanup") == 1
        assert not {"stop", "start", "update"}.intersection(names())
        return
    if scenario == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(execute())
    else:
        state, receipt = asyncio.run(execute())
        assert receipt["source"] == mode + "_update"
    events = names()
    assert case.hosts == [None if mode == "verified" else "192.0.2.15:8421"]
    assert events[-1] == "unlock" and events.count("unlock") == 1
    if not active:
        assert events == ["inspect", "controller_prepared", mode + "_update_requested",
                          "update", "receipt", "cleanup", "unlock"]
        assert state == "succeeded"
        return
    if scenario == "first_running":
        assert events == ["inspect", "controller_prepared", "first", "first_reply", "cleanup", "unlock"]
    elif scenario == "missing_client":
        assert events == ["inspect", "controller_prepared", "cleanup", "unlock"]
    elif scenario == "closed_first":
        assert events == ["inspect", "controller_prepared", "first", "cleanup", "unlock"]
    else:
        assert events[:7] == ["inspect", "controller_prepared", "first", "first_reply",
                              "driver_stop_requested", "final_inspect", "second"]
        assert len(sessions) == 2 and sessions[0] is not sessions[1] and sessions[1].closed
        assert trace[6][1] is not trace[2][1] and trace[6][2] is not None
        assert sessions[0].loop is not sessions[1].loop
    uncertain = {"unverified": 1, "stop_timeout": None, "stop_interrupted": None, "unreadable_readback": 0,
                 "response_teardown": None, "after_stop_closed": None, "after_stop_cancel": None}
    if scenario in ("limit", "cancel") or scenario in uncertain:
        assert events[7:10] == ["answer", "stop", "command_done" if scenario == "cancel" else "readback"]
        assert events.count("stop") == 1
        assert trace[6][1:] == trace[7][1:] == trace[8][1:]
        if scenario == "cancel":
            assert events[10:] == ["readback", "unlock"]
        elif scenario in uncertain:
            assert events[10:] == ["receipt", "unlock"] and state == "unknown"
            stop = receipt["driver_stop"]
            assert stop["verification"] == "unknown" and "refusal" not in receipt
            assert stop["exit_code"] == uncertain[scenario]
        else:
            assert state == "succeeded"
            assert [e for e in events if e in ("update", "start", "cleanup")] == ["update", "start", "cleanup"]
        return
    assert state == "failed" and receipt["refusal"]["code"] == "update_driver_busy"
    assert "driver_stop" not in receipt and "driver_restore" not in receipt
    assert events[-2:] == ["cleanup", "unlock"] and events.count("cleanup") == 1
    assert not {"stop", "start", "update", mode + "_update_requested", "driver_restore_requested"}.intersection(events)
    assert receipt["controller_cleaned"] is (scenario != "pending_cleanup")
    expected = {"checkpoint_pending": "0 running and 1 queued", "first_running": "1 running and 0 queued",
                "pending_cleanup": "0 running and 1 queued", "running": "1 running and 0 queued",
                "both_busy": "1 running and 1 queued"}.get(scenario, "could not read")
    assert expected in receipt["refusal"]["message"]
    if scenario == "oversize":
        assert "over_limit" in events


SIMULATED_IPV4_WILDCARD = "0.0.0.0"  # noqa: S104 - This is a simulated listener. No socket binds to it.


@pytest.mark.parametrize("mode", ["legacy", "verified"])
@pytest.mark.parametrize(("authority", "listeners", "peer", "answer"), [
    ("localhost", ["127.0.0.1"], "127.0.0.1", "busy_first"),
    ("localhost", ["::1"], "::1", "busy_final"),
    ("localhost", ["::1"], "::1", "idle"),
    ("localhost", ["127.0.0.1"], "127.0.0.1", "idle"),
    ("localhost", [SIMULATED_IPV4_WILDCARD], "127.0.0.1", "busy_final"),
    ("localhost", ["::"], "::1", "busy_first"),
    ("localhost", ["::1", "127.0.0.1"], "127.0.0.1", "idle"),
    ("localhost", [SIMULATED_IPV4_WILDCARD, "::"], "127.0.0.1", "redirect"),
    ("localhost", ["localhost"], None, "unknown"),
    ("driver.example", ["driver.example"], None, "unknown"),
    ("[::1]", ["::"], "::1", "idle"),
    ("192.0.2.15", ["192.0.2.15"], "192.0.2.15", "idle"),
])
def test_update_reads_only_the_reviewed_peer(mocked_execution, monkeypatch, mode, authority, listeners, peer, answer):
    from dgx_monarch.studio import comfy, driver_service

    case = mocked_execution
    identity = case.reviewed["driver_identity"]
    identity["config"]["listen"] = {"scheme": "https", "addresses": listeners, "port": 8421}
    origin = "https://" + authority + ":8421"
    driver = object.__new__(driver_service.DriverService)
    driver.unit, driver.origin = "driver.service", origin
    driver.inspect = lambda: identity
    case.reviewed["mode"] = mode
    case.updates.driver, case.updates.origin = driver, origin
    actions, requests = case.driver.calls, []

    def deny(*args, **kwargs):
        pytest.fail("unexpected process or transport")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(subprocess, "Popen", deny)
    monkeypatch.setattr(update_controller, "run", deny)
    monkeypatch.setattr(driver, "_issue", lambda action, unit: actions.append(action))
    monkeypatch.setattr(comfy.aiohttp, "TCPConnector", lambda **options: SimpleNamespace(**options))

    class Session:
        def __init__(self, *, connector=None, **kwargs):
            self.connector, self.closed = connector, False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            self.closed = True

        @asynccontextmanager
        async def request(self, method, url, **options):
            assert (method, url) == ("GET", origin + "/api/queue")
            assert options["allow_redirects"] is False
            assert "server_hostname" not in options and "headers" not in options
            assert options.get("ssl", True) is True
            assert peer is not None, "unproven listener received a request"
            if authority == "localhost":
                family = socket.AF_INET6 if peer == "::1" else socket.AF_INET
                assert self.connector is not None and self.connector.family == family
                addresses = await self.connector.resolver.resolve(authority, 8421, family)
                assert [(a["hostname"], a["host"], a["port"], a["family"]) for a in addresses] == [
                    (authority, peer, 8421, family)]
            else:
                assert authority.strip("[]") == peer
            requests.append(self)
            busy = answer == ("busy_first" if len(requests) == 1 else "busy_final")

            async def chunks(size):
                yield json.dumps(dict(IDLE, queue_pending=[[1]] if busy else [])).encode()

            redirect = answer == "redirect" and len(requests) == 2
            yield SimpleNamespace(status=302 if redirect else 200, headers={"Location": origin + "/queue"},
                                  content=SimpleNamespace(iter_chunked=chunks))

    monkeypatch.setattr(comfy.aiohttp, "ClientSession", Session)
    client = comfy.ComfyClient(origin)
    client.session = Session()
    case.updates.client = client
    parameters = {"stop_driver": True, "restore_driver": True, "privileged_process_inspection": False}
    state, receipt = asyncio.run(case.updates.execute(parameters, case.reviewed, lambda value: None))
    assert len(requests) == {"unknown": 0, "busy_first": 1}.get(answer, 2)
    assert not client.session.closed and all(s.closed for s in requests if s is not client.session)
    if answer == "idle":
        assert state == "unknown" and actions == ["stop"]
    else:
        assert state == "failed" and receipt["refusal"]["code"] == "update_driver_busy"
        assert actions == ["cleanup"] and receipt["controller_cleaned"] is True
        if answer.startswith("busy"):
            assert "1 queued" in receipt["refusal"]["message"]
