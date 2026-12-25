"""A verified update restores the prior release although nobody can read what it prints.

``dgxm update --verify`` runs its controller in a session of its own, so it
lives on when the SSH session, the pipe or the log it prints to is gone. Each
case runs the controller's real entry, the real transaction, the real release
manager and the real generation-bound stop; only the hosts are played.
"""
from __future__ import annotations

import hashlib
import json
import os
import pty
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import lifecycle, update_command, update_entrypoint
from dgx_monarch.cli import update_bootstrap as bootstrap
from dgx_monarch.cli.update_lock import UpdateLock
from dgx_monarch.cli.update_release import ReleaseManager, ReleaseMetadata, ReleaseSlot
from dgx_monarch.cli.update_types import ActivitySnapshot, Certainty, OperationResult, RepoSnapshot, StagedRelease
from dgx_monarch.config import ClusterConfig, HostConfig

OK = OperationResult(Certainty.SUCCEEDED)
FAILED = OperationResult(Certainty.FAILED)
OLD, NEW, DIGEST = "1" * 40, "2" * 40, "a" * 64
TOKEN = "u-222222222222-0123456789abcdef"  # noqa: S105 - fixture release identifier


def _lost_terminal():
    controller, terminal = pty.openpty()
    os.close(controller)
    return terminal


def _lost_pipe():
    reader, writer = os.pipe()
    os.close(reader)
    return writer


OUTPUTS = {
    "readable": lambda: os.open(os.devnull, os.O_WRONLY),
    "terminal": _lost_terminal,
    "pipe": _lost_pipe,
    "full disk": lambda: os.open("/dev/full", os.O_WRONLY),
}


class PlayedOps(update_command.SystemUpdateOps):
    """The real operations, with the checkout, the staging and the target's own checks played."""

    doctor_result = FAILED

    def resolve_target(self, target_ref): return NEW
    def repo_snapshot(self, target_sha): return RepoSnapshot(OLD, True, True)
    def activity_snapshot(self): return ActivitySnapshot(False, False, 0, 0)
    def recheck_dependencies(self): return None
    def stop_workers(self): return OK
    def compensate(self, staged): return self._releases.compensate_workers()
    def start_target_workers(self, staged): return OK
    def doctor(self): return self.doctor_result
    def cleanup_stage(self, staged): return OK

    def stage(self, target_sha):
        metadata = ReleaseMetadata(NEW, "1.5.0", "0.6.0", DIGEST, DIGEST)
        self._prior_sha = OLD
        self._releases.slot = ReleaseSlot(
            token=TOKEN, root=self.repo / "slot", site=self.repo / "slot/site", metadata=metadata,
            verifier_digest=DIGEST, prior_metadata=metadata, prior_pin_payload_digest=DIGEST,
            installations={host.name: {"unit": "", "site": "/srv/prior", "live": {"kind": "absent", "target": ""}}
                           for host in self.config.hosts})
        hosts = len(self.config.hosts)
        return StagedRelease(NEW, "1.5.0", "0.6.0", DIGEST, DIGEST, True, True, True, True, hosts, hosts, hosts)


@pytest.fixture
def controller(tmp_path, monkeypatch):
    """Run the controller's entry with these streams; return its exit code, the receipt and what each host was sent."""
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("")
    config = ClusterConfig(hosts=(HostConfig("one", "tcp://192.0.2.10:26600"), HostConfig("two", "tcp://192.0.2.11:26600")),
                           source=str(config_path))
    repo = tmp_path / "repo"
    repo.mkdir()
    sent = []
    activation = {"one": "ACTIVATED", "two": "ACTIVATED"}

    def host_run(_config, host, script, _timeout):
        for operation, word in (("activate", activation[host.name]), ("compensate", "COMPENSATED"),
                                ("start_prior", "STARTED_PRIOR")):
            if f"# DGXM_INSTALLATION_OPERATION={operation}\n" in script:
                sent.append((operation, host.name))
                return subprocess.CompletedProcess([], 0, word + "\n", "")
        return subprocess.CompletedProcess([], 0, "RELEASE_MATCH\n", "")

    def stop(_config, host, _script, timeout=60, **_kwargs):
        sent.append(("stop", host.name))
        return subprocess.CompletedProcess([], 0, "DONE_SYSTEMD\n", "")

    def operations(repo, config, **_kwargs):
        return PlayedOps(repo, config, release_manager=ReleaseManager(
            config, host_runner=host_run, state_root=tmp_path / "staging"))

    monkeypatch.setattr(lifecycle, "run_on_host", stop)
    monkeypatch.setattr(lifecycle, "refuse_local_other_account", lambda _config: False)
    monkeypatch.setattr(update_command, "SystemUpdateOps", operations)
    monkeypatch.setattr(update_entrypoint, "UpdateLock", lambda path: UpdateLock(path, state_root=tmp_path / "locks"))
    monkeypatch.setattr(bootstrap, "load_cluster_config", lambda _path: config)
    monkeypatch.setattr(bootstrap, "dgx_source_manifest_sha256", lambda _path: DIGEST)
    monkeypatch.setattr(bootstrap.signal, "signal", lambda *_args: None)
    opened = []

    def run(output, *, assume_yes=True, read_from=None):
        root = tmp_path / "controller"
        root.mkdir()
        for name in ("stdout", "stderr"):
            stream = os.fdopen(OUTPUTS[output](), "w", buffering=1)
            opened.append(stream)
            monkeypatch.setattr(sys, name, stream)
        if read_from is not None:
            stream = os.fdopen(read_from(), "r")
            opened.append(stream)
            monkeypatch.setattr(sys, "stdin", stream)
        receipt = tmp_path / "receipts/update.json"
        info = repo.stat()
        code = bootstrap._child(root, {"source_manifest": DIGEST, "request": {
            "config": str(config_path), "config_sha256": hashlib.sha256(b"").hexdigest(), "repo": str(repo),
            "repo_identity": [info.st_dev, info.st_ino], "target_ref": "HEAD", "assume_yes": assume_yes,
            "driver_host": None, "receipt_path": str(receipt)}})
        assert json.loads((root / "settled.json").read_text()) == {"exit_code": code}
        written = json.loads(receipt.read_text())
        return code, {step["name"]: step["status"] for step in written["steps"]}, written, sent

    yield SimpleNamespace(run=run, activation=activation)
    monkeypatch.undo()
    for stream in opened:
        try:
            stream.close()
        except OSError:
            pass  # the bytes a lost stream still held


@pytest.mark.parametrize("output", OUTPUTS)
def test_a_failed_check_stops_the_new_workers_and_restores_the_prior_release(controller, output):
    code, steps, receipt, sent = controller.run(output)
    assert steps["doctor"] == "failed"
    assert (steps["fail_closed_stop"], steps["post_activation_compensation"], steps["prior_release_start"]) == (
        "succeeded", "succeeded", "succeeded")
    assert sent == [(operation, host) for operation in ("activate", "stop", "compensate", "start_prior")
                    for host in ("one", "two")]
    assert code == 1 and receipt["status"] == "failed"


@pytest.mark.parametrize("output", OUTPUTS)
def test_a_failed_activation_restores_the_hosts_it_reached(controller, output):
    controller.activation["two"] = "ACTIVATION_PROBE_PRIOR"
    code, steps, receipt, sent = controller.run(output)
    assert (steps["activation"], steps["compensation"], steps["prior_release_start"]) == (
        "failed", "succeeded", "succeeded")
    assert sent == [(operation, host) for operation in ("activate", "compensate", "start_prior")
                    for host in ("one", "two")]
    assert code == 1 and receipt["status"] == "failed"


def test_a_question_that_a_lost_terminal_cannot_answer_changes_nothing(controller):
    """No answer is a no: the update ends as cancelled, and not as an operation that failed."""
    code, steps, receipt, sent = controller.run("terminal", assume_yes=False, read_from=_lost_terminal)
    assert code == 2 and receipt["status"] == "planned" and sent == []
    assert steps["confirmation"] == "planned" and "worker_stop" not in steps


def test_an_answer_on_a_live_terminal_counts_after_the_output_pipe_is_lost(controller):
    keyboard, terminal = pty.openpty()
    try:
        os.write(keyboard, b"y\n")
        _code, steps, _receipt, sent = controller.run("pipe", assume_yes=False, read_from=lambda: terminal)
    finally:
        os.close(keyboard)
    assert steps["confirmation"] == "succeeded" and ("activate", "one") in sent


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("code", [0, 1])
def test_the_controllers_exit_code_survives_output_it_cannot_flush(output, code):
    """Python exits 120 when its last flush of a standard stream fails, and the launcher reads the code."""
    script = ("from dgx_monarch.cli.update_bootstrap import make_output_optional; import sys; make_output_optional(); "
              f"print('one'); print('two', file=sys.stderr); raise SystemExit({code})")
    descriptor = OUTPUTS[output]()
    try:
        assert subprocess.run([sys.executable, "-B", "-c", script], stdout=descriptor, stderr=descriptor).returncode == code
    finally:
        os.close(descriptor)
