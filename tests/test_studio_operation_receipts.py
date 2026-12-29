"""What Studio's operation receipts keep: a refusal's reason, a failure's cause and a command's own lines.

An action that a check refused before it changed anything is failed, with the
reason. An action whose outcome nobody saw stays unknown, with the cause that
is known. A command without a report of its own leaves the last lines it
printed, cleaned. No real command, host or driver is reached.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli.probe_certainty import UNKNOWN_EXIT
from dgx_monarch.cli.setup_config_lock import SetupConfigLock
from dgx_monarch.config import format_tcp_address
from dgx_monarch.gate_ledger import GateLedger
from dgx_monarch.studio import management_config, management_reports
from dgx_monarch.studio.comfy import transport_failure
from dgx_monarch.studio.contracts import StudioError, digest
from dgx_monarch.studio.management_fields import parse
from dgx_monarch.studio.operation_receipts import printed_lines
from dgx_monarch.studio.operations import Operations
from dgx_monarch.studio.store import Store

REFUSED = "Refused before any change; review again."
HOSTS = [{"name": "alpha", "fabric_ip": "192.0.2.1", "gpus": 1}, {"name": "spark-b", "fabric_ip": "192.0.2.2", "gpus": 1}]


class Driver:
    origin = "http://127.0.0.1:8188"

    def __init__(self):
        self.calls, self.answers = [], {}

    async def request(self, method, path, data=None):
        self.calls.append((method, path))
        answer = self.answers.get((method, path), {})
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def no_live_commands(monkeypatch, tmp_path):
    def denied(*args, **kwargs):
        raise AssertionError("a test reached a live command")
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", denied)
    monkeypatch.setattr(management_config, "SetupConfigLock",
                        lambda path: SetupConfigLock(path, state_root=tmp_path / "locks"))


@pytest.fixture
def store(tmp_path):
    with closing(Store(tmp_path / "state")) as value:
        yield value


def initial(**values):
    return parse("init", {"hosts": HOSTS, "client_ip": "192.0.2.1", "fabric_profile": "generic-roce",
                          "transport_security": "trusted_fabric", **values})


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "cluster.toml"
    parameters = initial()
    state, _ = management_config.execute("init", path, parameters, management_config.preview("init", path, parameters))
    assert state == "succeeded"
    return path


@pytest.fixture
def ops(store, config):
    return Operations(store, Driver(), config=config, allow_management=True)


def apply(ops, review, change=lambda: None):
    """Apply a review through the operations path, with ``change`` made after it was accepted; the stored result."""
    async def scenario():
        await ops.execution_lock.acquire()
        accepted = ops.apply(review["id"], {"digest": review["digest"], "idempotency_key": "apply", "confirmed": True})
        change()
        ops.execution_lock.release()
        await asyncio.gather(*ops.tasks)
        return ops.store.get("operations", accepted["id"])
    return asyncio.run(scenario())


def refusal(result, code):
    """The operator's sentence of an action that ended as refused before any change."""
    assert result["state"] == "failed", result["receipt"]
    assert result["receipt"]["refusal"]["code"] == code and result["receipt"]["recovery"] == REFUSED
    return result["receipt"]["refusal"]["message"]


# Refusals before any change


def removable(monkeypatch, answers):
    """Stand in for the unit check of every host: ``answers`` by host name, True for the others."""
    def check(config):
        given = [answers.get(host.name, True) for host in config.hosts]
        return None if None in given else all(given)
    monkeypatch.setattr(management_config.lifecycle, "units_are_removable", check)
    for name in ("down", "uninstall_systemd"):
        monkeypatch.setattr(management_config.lifecycle, name, lambda config: pytest.fail("a refused uninstall acted"))


@pytest.mark.parametrize(("answers", "words"), [
    ({"spark-b": None}, "host 2 did not answer the unit check"),
    ({"alpha": False}, "host 1 has a Worker unit or an account that dgxm does not manage"),
    ({"alpha": False, "spark-b": None}, "dgxm does not manage; host 2 did not answer the unit check"),
])
def test_an_uninstall_review_names_the_host_that_holds_it_back(ops, monkeypatch, answers, words):
    removable(monkeypatch, answers)
    review = ops.preview({"action": "uninstall"})
    assert review["available"] is False
    assert words in review["reason"] and "companion's own output" in review["reason"]
    assert [row["host"] for row in review["adapter_plan"]["units"]] == [1, 2]
    with pytest.raises(StudioError, match="ownership cannot be established"):
        ops.apply(review["id"], {"digest": review["digest"], "idempotency_key": "apply", "confirmed": True})


def test_an_uninstall_review_sends_the_cause_of_each_host_to_the_companions_output_at_once(ops, monkeypatch):
    """A service's output is held back in blocks, and the review tells the operator to read it now."""
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BufferedWriter(written)))
    monkeypatch.setattr(management_config.lifecycle, "units_are_removable",
                        lambda config: print(f"  {config.hosts[0].name}: the cause"))
    assert "companion's own output" in ops.preview({"action": "uninstall"})["reason"]
    assert written.getvalue() == b"  alpha: the cause\n  spark-b: the cause\n"


def test_an_uninstall_whose_host_went_away_after_the_review_is_failed_with_the_reason(ops, monkeypatch, config):
    removable(monkeypatch, {})
    review = ops.preview({"action": "uninstall"})
    assert review["available"], review["reason"]
    result = apply(ops, review, lambda: removable(monkeypatch, {"spark-b": None}))
    assert "host 2 did not answer the unit check" in refusal(result, "uninstall_ownership")
    assert config.exists()


def test_a_config_lock_held_by_another_command_refuses_before_any_change(ops, monkeypatch, config, tmp_path):
    removable(monkeypatch, {})
    review = ops.preview({"action": "uninstall"})
    with SetupConfigLock(config, state_root=tmp_path / "locks"):
        result = apply(ops, review)
    assert "Another dgxm command holds" in refusal(result, "config_locked")


def test_a_config_lock_folder_open_to_others_is_named_with_a_command_that_can_be_copied(ops, monkeypatch, tmp_path):
    """The command ends the sentence, so a full stop behind it would become a part of the folder's name."""
    removable(monkeypatch, {})
    review = ops.preview({"action": "uninstall"})
    (tmp_path / "open").mkdir()
    (tmp_path / "open").chmod(0o777)
    monkeypatch.setattr(management_config, "SetupConfigLock",
                        lambda path: SetupConfigLock(path, state_root=tmp_path / "open" / "locks"))
    message = refusal(apply(ops, review), "config_locked")
    assert message.startswith("The folder of the config lock") and message.endswith(f"run chmod go-w {tmp_path / 'open'}")


def link(path, target):
    """Put a link where the configuration was, as a move into a folder of settings leaves it."""
    if path.exists():
        path.rename(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


def test_an_uninstall_whose_config_moved_during_the_unit_check_is_failed_with_the_reason(ops, monkeypatch, config, tmp_path):
    removable(monkeypatch, {})
    review = ops.preview({"action": "uninstall"})
    monkeypatch.setattr(management_config.lifecycle, "units_are_removable",
                        lambda hosts: config.is_symlink() or link(config, tmp_path / "moved.toml") is None)
    assert "regular file, not a symlink" in refusal(apply(ops, review), "operation_changed")


def test_an_uninstall_whose_unit_check_ends_in_a_runtime_error_is_failed_with_the_reason(ops, monkeypatch):
    """pathlib answers a missing home folder with a RuntimeError."""
    removable(monkeypatch, {})
    review = ops.preview({"action": "uninstall"})

    def no_home(_hosts):
        raise RuntimeError("Could not determine home directory.")
    monkeypatch.setattr(management_config.lifecycle, "units_are_removable", no_home)
    assert "Could not determine home directory" in refusal(apply(ops, review), "operation_changed")


def test_an_init_whose_destination_became_a_link_after_the_review_is_failed_with_the_reason(store, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))  # a companion without a configuration writes the default one
    ops = Operations(store, Driver(), allow_management=True)
    review = ops.preview({"action": "init", "parameters": initial()})
    path = tmp_path / ".config/dgx-monarch/cluster.toml"
    result = apply(ops, review, lambda: link(path, tmp_path / "moved.toml"))
    assert "regular file, not a symlink" in refusal(result, "operation_changed")
    assert not (tmp_path / "moved.toml").exists()


def another_command(program, command):
    command.parent.mkdir(mode=0o755)
    command.write_text("#!/bin/sh\nexit 1\n")
    command.chmod(0o755)


@pytest.mark.parametrize(("change", "words"), [
    (lambda program, command: program.write_text("#!/bin/sh\nexit 1\n"), "identity changed after review"),
    (lambda program, command: program.unlink(), "executable is missing or not executable"),
    (lambda program, command: program.chmod(0o644), "executable is missing or not executable"),
    (another_command, "refusing to replace an unmanaged command"),
])
def test_a_launcher_whose_files_changed_after_the_review_is_failed_with_the_reason(ops, tmp_path, change, words):
    program, command = tmp_path / "dgxm-real", tmp_path / "bin/dgxm"
    program.write_text("#!/bin/sh\nexit 0\n")
    program.chmod(0o755)
    review = ops.preview({"action": "launcher", "parameters": {"executable": str(program), "destination": str(command)}})
    assert review["available"], review["reason"]
    result = apply(ops, review, lambda: change(program, command))
    assert words in refusal(result, "operation_changed")
    assert not command.exists() or command.read_text() == "#!/bin/sh\nexit 1\n"


def test_a_launcher_that_failed_while_it_was_installed_is_unknown_and_keeps_the_cause(ops, tmp_path, monkeypatch):
    """The install can fail after the launcher is in place, so its own errors are no refusal."""
    program = tmp_path / "dgxm-real"
    program.write_text("#!/bin/sh\nexit 0\n")
    program.chmod(0o755)
    review = ops.preview({"action": "launcher", "parameters": {
        "executable": str(program), "destination": str(tmp_path / "bin/dgxm")}})
    real = management_config.launcher.install

    def install(*args, apply):
        if apply:
            raise ValueError("launcher publication could not be verified")
        return real(*args, apply=apply)
    monkeypatch.setattr(management_config.launcher, "install", install)
    result = apply(ops, review)
    assert result["state"] == "unknown" and "refusal" not in result["receipt"]
    assert result["receipt"]["reason"] == "launcher publication could not be verified"


@pytest.mark.parametrize(("second", "words"), [
    ({"ready": True, "probe": "new"}, "plan changed; review again"),
    (OSError("cluster config target must be a regular file, not a symlink"), "regular file, not a symlink"),
])
def test_a_setup_whose_plan_changed_after_the_review_is_failed_with_the_reason(ops, monkeypatch, second, words):
    plans = iter([{"ready": True, "probe": "old"}, second])

    def build(request):
        plan = next(plans)
        if isinstance(plan, Exception):
            raise plan
        return plan
    monkeypatch.setattr(management_config, "build_setup_plan", build)
    monkeypatch.setattr(management_config, "setup_view", lambda plan: plan)
    monkeypatch.setattr(management_config, "run_setup", lambda *args, **kwargs: pytest.fail("a refused setup acted"))
    parameters = {key: value for key, value in initial().items() if key in {"hosts", "client_ip", "transport_security"}}
    review = ops.preview({"action": "setup", "parameters": parameters})
    assert words in refusal(apply(ops, review), "operation_changed")


@pytest.mark.parametrize("failure", ["config_lock_unavailable", "live_readiness_changed"])
def test_a_setup_that_its_own_checks_refuse_is_failed_and_names_the_reason_as_its_failure(monkeypatch, tmp_path, failure):
    from dgx_monarch.cli import setup_command
    from test_setup_command import _ops, _payload, _runner

    def held(path):
        raise OSError("another command holds it")
    # The probes of the review, of the plan at apply, and of setup's own last look at the hosts.
    runner, _calls = _runner([_payload(), _payload(), _payload(dirty=failure == "live_readiness_changed")])
    hosts = _ops(runner, **({"config_lock": held} if failure == "config_lock_unavailable" else {}))
    monkeypatch.setattr(management_config, "build_setup_plan", lambda request: setup_command.build_setup_plan(request, ops=hosts))
    monkeypatch.setattr(management_config, "run_setup", lambda request, *, plan, ops: setup_command.run_setup(
        request, plan=plan, ops=replace(hosts, run_smoke=ops.run_smoke)))
    path = tmp_path / "new.toml"
    parameters = parse("setup", {"hosts": HOSTS[:1], "client_ip": "192.0.2.1", "transport_security": "trusted_fabric"})
    reviewed = management_config.preview("setup", path, parameters)
    assert reviewed["blockers"] == []
    state, receipt = management_config.execute("setup", path, parameters, reviewed)
    assert (state, receipt["failure"], receipt["applied"]) == ("failed", failure, False)
    assert "refusal" not in receipt and not path.exists()


def test_a_gate_repair_whose_ledger_changed_after_the_review_is_failed_with_the_reason(ops, tmp_path, monkeypatch):
    monkeypatch.setattr(management_reports.gate_repair, "repair", lambda *args, **kwargs: pytest.fail("a refused repair acted"))
    ledger = GateLedger(str(tmp_path / "reports"))
    (tmp_path / "reports").mkdir()
    ledger.record("k", "a", "c", "PASS", {}, {"topology_preset": "auto"})
    review = ops.preview({"action": "gate.repair.apply", "parameters": {"report_dir": str(tmp_path / "reports")}})
    result = apply(ops, review, lambda: ledger.record("k", "a", "c", "FAIL", {}, {"topology_preset": "auto"}))
    assert "changed since review" in refusal(result, "gate_changed")


@pytest.mark.parametrize("action", ["gate.inspect", "gate.repair.apply"])
def test_a_gate_ledger_that_cannot_be_read_after_the_review_is_failed_with_the_reason(ops, tmp_path, monkeypatch, action):
    monkeypatch.setattr(management_reports.gate_repair, "repair", lambda *args, **kwargs: pytest.fail("a refused repair acted"))
    (tmp_path / "reports").mkdir()
    review = ops.preview({"action": action, "parameters": {"report_dir": str(tmp_path / "reports")}})
    result = apply(ops, review, lambda: Path(GateLedger(str(tmp_path / "reports")).path).mkdir())
    assert "could not read identity-gate ledger" in refusal(result, "operation_changed")


@pytest.mark.parametrize(("action", "change", "code", "words"), [
    ("top.replay", lambda path: path.unlink(), "operation_changed", "No such file"),
    ("top.record", lambda path: path.write_text("not JSON\n"), "operation_changed", "Expecting value"),
    ("top.replay", lambda path: path.chmod(0o644), "recording", "owner-private regular file"),
    ("top.record", lambda path: path.chmod(0o644), "recording", "owner-private regular file"),
])
def test_a_recording_that_cannot_be_read_after_the_review_is_failed_with_the_reason(ops, tmp_path, action, change, code, words):
    path = tmp_path / "ticks.jsonl"
    path.write_text('{"t":1}\n')
    path.chmod(0o600)
    review = ops.preview({"action": action, "parameters": {"path": str(path)}})
    assert words in refusal(apply(ops, review, lambda: change(path)), code)
    assert ops.client.calls == []


@pytest.mark.parametrize(("error", "words"), [
    (FileNotFoundError(2, "No such file or directory"), "No such file"),
    (subprocess.TimeoutExpired(["git", "status"], 60), "timed out after 60 seconds"),
])
@pytest.mark.parametrize("kept", [None, {"phase": "driver_stop_requested"}])
def test_an_update_that_could_not_read_its_checkout_is_a_refusal_only_before_its_first_receipt(ops, kept, error, words):
    async def execute(parameters, reviewed, checkpoint):
        if kept:
            checkpoint(kept)
        raise error
    ops.management.updates.execute = execute
    operation = ops.store.create("operations", {"id": "update", "action": "update", "parameters": {}, "adapter_plan": {}})
    if kept:
        with pytest.raises(type(error)):
            asyncio.run(ops.management.execute(operation))
        return
    state, receipt = asyncio.run(ops.management.execute(operation))
    assert words in refusal({"state": state, "receipt": receipt}, "operation_changed")


@pytest.mark.parametrize("action", ["top.replay", "top.record"])
def test_a_recording_that_changed_after_the_review_is_failed_with_the_reason(ops, tmp_path, action):
    path = tmp_path / "ticks.jsonl"
    path.write_text('{"t":1}\n')
    path.chmod(0o600)
    review = ops.preview({"action": action, "parameters": {"path": str(path)}})
    result = apply(ops, review, lambda: path.write_text('{"t":2}\n'))
    assert "changed after review" in refusal(result, "recording_changed")
    assert path.read_text() == '{"t":2}\n' and ops.client.calls == []


def gate_review(ops):
    schema = {"node": "schema"}
    ops.client.answers[("GET", "/object_info")] = schema
    plan = {"source_prompt_id": "p", "prompt": {}, "run_id": "run", "schema_digest": digest(schema)}
    return ops.preview({"action": "gate.last"}, plan)


def test_a_gate_refused_before_its_prompt_was_sent_is_failed_with_the_reason(ops):
    review = gate_review(ops)
    ops.client.answers[("GET", "/object_info")] = {"node": "another schema"}
    assert "schema changed after review" in refusal(apply(ops, review), "gate_schema")
    assert ("POST", "/prompt") not in ops.client.calls


@pytest.mark.parametrize(("error", "code", "words"), [
    (transport_failure(TimeoutError()), "driver_unknown", "did not return a complete response"),
    (RuntimeError("Session is closed"), "operation_changed", "Session is closed"),  # the HTTP library's own words
])
def test_a_gate_whose_driver_did_not_answer_the_schema_read_is_failed_with_the_reason(ops, error, code, words):
    """The schema is read before the prompt goes out, so nothing ran, whatever kind of error ended the read."""
    review = gate_review(ops)
    ops.client.answers[("GET", "/object_info")] = error
    assert words in refusal(apply(ops, review), code)
    assert ("POST", "/prompt") not in ops.client.calls


def test_a_gate_whose_prompt_got_no_answer_is_unknown_and_keeps_the_cause(ops):
    review = gate_review(ops)
    ops.client.answers[("POST", "/prompt")] = lost = transport_failure(TimeoutError())
    result = apply(ops, review)
    assert result["state"] == "unknown" and result["receipt"]["phase"] == "submission_requested"
    assert (result["receipt"]["error"], result["receipt"]["reason"]) == ("driver_unknown", str(lost))


@pytest.mark.parametrize(("change", "code", "words"), [
    (lambda ops: setattr(ops, "allow_management", False), "operation_unavailable", "--allow-management"),
    (lambda ops: ops.config.chmod(0o666), "operation_unavailable", "no other account can write"),
    (lambda ops: ops.config.write_text(ops.config.read_text() + "\n"), "config_changed", "Configuration changed"),
])
def test_an_action_whose_authority_changed_while_it_waited_is_failed_with_the_reason(ops, change, code, words):
    review = ops.preview({"action": "workers.down"})
    assert review["available"], review["reason"]
    assert words in refusal(apply(ops, review, lambda: change(ops)), code)


# Outcomes nobody saw, and plans that could not be made


@pytest.mark.parametrize(("error", "reason"), [
    (PermissionError(13, "Permission denied", "/home/user/private/file"), "[Errno 13] Permission denied: '[path redacted]'"),
    (RuntimeError(), "RuntimeError"),
    (KeyError("adapter bug"), "KeyError"),  # an unexpected error's text is in the log only
])
def test_an_action_that_ended_without_an_outcome_keeps_the_cause_beside_the_code(ops, error, reason):
    async def broken(operation):
        raise error
    review = ops.preview({"action": "top.record"})
    ops.management.execute = broken
    result = apply(ops, review)
    assert result["state"] == "unknown" and result["receipt"]["reason"] == reason
    assert "requires reconciliation" in result["receipt"]["message"]


def test_a_driver_answer_that_leaves_the_outcome_open_keeps_what_the_driver_said(ops):
    answer = StudioError("driver_request", "Driver returned HTTP 503.", 502)
    answer.upstream_status, answer.upstream_detail = 503, "mesh reset\nstill running"
    ops.client.answers[("POST", "/dgxm/recycle")] = answer
    result = apply(ops, ops.preview({"action": "actors.recycle"}))
    assert result["state"] == "unknown"
    assert (result["receipt"]["reason"], result["receipt"]["detail"]) == (
        "Driver returned HTTP 503.", "mesh reset still running")


@pytest.mark.parametrize(("status", "detail"), [
    ("no_live_mesh", "no attached mesh to reset; worker services are unchanged"),
    ("poisoned", "a failed bring-up left processes on a host"),
])
def test_a_reset_the_driver_says_did_not_happen_is_failed_in_the_drivers_words(ops, status, detail):
    answer = {"ok": False, "status": status, "retryable": False, "detail": detail}
    ops.client.answers[("POST", "/dgxm/recycle")] = answer
    result = apply(ops, ops.preview({"action": "actors.recycle"}))
    assert (result["state"], result["receipt"]["detail"], result["receipt"]["result"]) == ("failed", detail, answer)


@pytest.mark.parametrize("answer", [{"ok": False}, {"ok": False, "status": "proc_stop_timed_out"}, {"status": "no_live_mesh"}, []])
def test_a_reset_answer_that_says_nothing_definite_stays_unknown(ops, answer):
    ops.client.answers[("POST", "/dgxm/recycle")] = answer
    assert apply(ops, ops.preview({"action": "actors.recycle"}))["state"] == "unknown"


def test_a_plan_whose_command_ran_out_of_time_names_the_cause(ops, monkeypatch):
    def preview(action, parameters):
        raise subprocess.TimeoutExpired(["git", "status"], 60)
    monkeypatch.setattr(ops.management, "preview", preview)
    with pytest.raises(StudioError, match="timed out after 60 seconds") as caught:
        ops.preview({"action": "top.replay", "parameters": {"path": "/recording.jsonl"}})
    assert (caught.value.code, caught.value.status) == ("operation_plan", 409)


def test_a_plan_that_cannot_be_made_names_the_cause(ops, tmp_path):
    with pytest.raises(StudioError, match="selected dgxm executable is missing or not executable") as caught:
        ops.preview({"action": "launcher", "parameters": {"executable": str(tmp_path / "missing")}})
    assert (caught.value.code, caught.value.status) == ("operation_plan", 409)


# The printed lines of a command


def child(monkeypatch, code, output, errors=None):
    """A stand-in for the spawned command: its exit code and what it prints on each stream."""
    def stream(data):
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return reader

    async def spawn(*argv, **kwargs):
        async def wait():
            return code
        apart = kwargs["stderr"] == asyncio.subprocess.PIPE
        return SimpleNamespace(pid=4321, stdout=stream(output), stderr=stream(errors or b"") if apart else None, wait=wait)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)


def test_a_reap_preview_leaves_its_list_in_the_receipt(ops, monkeypatch):
    printed = ("    alpha: actor sweep reaped=0 killed=0 left=2 tracked=2 gib=1.0 pids=11,12\n"
               "    spark-b: actor sweep reaped=0 killed=0 left=1 tracked=1 gib=0.5 pids=13\n")
    child(monkeypatch, 0, printed.encode())
    result = apply(ops, ops.preview({"action": "reap.preview"}))
    assert result["state"] == "succeeded" and result["receipt"]["output_retained"] is True
    # The cleaner redacts a name such as spark-b, so that host is named by its place in cluster.toml.
    assert result["receipt"]["output"] == {"complete": True, "lines": [
        "alpha: actor sweep reaped=0 killed=0 left=2 tracked=2 gib=1.0 pids=11,12",
        "host 2: actor sweep reaped=0 killed=0 left=1 tracked=1 gib=0.5 pids=13"]}


@pytest.mark.parametrize(("action", "code", "state"), [
    ("workers.up", 1, "failed"), ("workers.restart", 1, "failed"), ("workers.down", UNKNOWN_EXIT, "unknown"),
    ("service.install", 1, "failed"), ("doctor.repair", 1, "failed"), ("reap.apply", 1, "failed"),
])
def test_a_failed_worker_action_names_the_host_and_the_cause_without_an_address(ops, monkeypatch, action, code, state):
    child(monkeypatch, code, (
        b"  alpha: up (tcp://192.0.2.1:26600, systemd)\n\n"
        b"  spark-b: FAILED (connect to host 192.0.2.2 port 22: No route to host)\n"
        b"    spark-b: stop it with systemctl --user stop dgxm-worker.service, or read /home/user/log\n"))
    result = apply(ops, ops.preview({"action": action}))
    assert result["state"] == state and result["receipt"]["exit_code"] == code
    assert result["receipt"]["output"]["lines"] == [
        "alpha: up ([url redacted] systemd)",
        "host 2: FAILED (connect to host [network identity redacted] port 22: No route to host)",
        "host 2: stop it with systemctl --user stop dgxm-worker, or read [path redacted]"]


@pytest.mark.parametrize("address", ["192.0.2.", "2001:db8::"])
def test_hosts_named_by_address_are_told_apart_by_their_place_in_cluster_toml(ops, config, monkeypatch, address):
    # The first name is the start of the second, and the last address is not in the file.
    names = [f"{address}1", f"{address}17"]
    config.write_text(config.read_text().replace('"alpha"', f'"{names[0]}"').replace('"spark-b"', f'"{names[1]}"'))
    assert ops.host_names() == names
    child(monkeypatch, 1, (
        f"  {address}17: FAILED (No route to host)\n"
        f"  {address}1: up ({format_tcp_address(names[0], 26600)}, systemd)\n"
        f"  {address}170: no answer\n").encode())
    result = apply(ops, ops.preview({"action": "workers.up"}))
    assert result["receipt"]["output"] == {"complete": True, "lines": [
        "host 2: FAILED (No route to host)",
        "host 1: up ([url redacted] systemd)",
        "[network identity redacted]: no answer"]}


@pytest.mark.parametrize("name", ["spark-b", "192.0.2.1", "2001:db8::1"])
def test_a_host_name_after_one_slash_or_inside_a_worker_address_does_not_show(name):
    host = f"[{name}]" if ":" in name else name
    path, address = printed_lines(f"logs/{name}: up\nup (tcp://{host}:26600, systemd)\n".encode(), ["alpha", name])["lines"]
    assert name not in path and path.endswith(": up")
    assert address == "up ([url redacted] systemd)"


def test_a_long_output_keeps_its_end_and_says_that_it_is_not_whole(ops, monkeypatch):
    lines = [f"  alpha: line {index} {'x' * 100}" for index in range(5000)]
    child(monkeypatch, 1, "\n".join(lines).encode())
    receipt = apply(ops, ops.preview({"action": "workers.up"}))["receipt"]
    assert receipt["output_bytes"] == len("\n".join(lines))
    kept = receipt["output"]["lines"]
    assert receipt["output"]["complete"] is False and len(kept) == 200
    assert kept[-1].startswith("alpha: line 4999 ") and kept[0].startswith("alpha: line 4800 ")


@pytest.mark.parametrize("action", ["status", "doctor"])
def test_a_report_that_never_came_leaves_what_the_command_said_of_it(ops, monkeypatch, action):
    child(monkeypatch, 2, b"", b"error: /home/user/cluster.toml: unknown fabric_profile 'other'\n")
    receipt = apply(ops, ops.preview({"action": action}))["receipt"]
    assert receipt["report"]["state"] == "unavailable" and receipt["output_retained"] is True
    assert receipt["output"]["lines"][0].endswith("unknown fabric_profile 'other'")
    assert "/home/user" not in json.dumps(receipt)
    # A command that gave its report leaves that alone; what a package printed beside it is not kept.
    child(monkeypatch, 0, json.dumps({"readiness": {"state": "ready"}}).encode(), b"FutureWarning: old\n")
    store = ops.store
    store.create("operations", {"id": "whole", "action": action})
    state, receipt = asyncio.run(ops.execute_owned({"id": "whole", "action": action, "parameters": {}}))
    assert state == "succeeded" and receipt["report"] == {"readiness": {"state": "ready"}}
    assert receipt["output_retained"] is False and "output" not in receipt


def test_a_real_child_that_fills_its_error_output_still_ends(store, monkeypatch):
    """Both pipes are read at once: a child that fills one that nobody reads never ends."""
    monkeypatch.undo()
    real = asyncio.create_subprocess_exec
    script = "import sys\nsys.stderr.write('noise\\n' * 200000)\nsys.stderr.write('the cause\\n')\nsys.exit(2)\n"

    async def spawn(*argv, **kwargs):
        return await real(sys.executable, "-I", "-B", "-c", script, **kwargs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    store.create("operations", {"id": "noisy", "action": "status"})
    ops = Operations(store, Driver())
    state, receipt = asyncio.run(ops.execute_owned({"id": "noisy", "action": "status", "parameters": {}}))
    assert state == "failed" and receipt["output"]["lines"][-1] == "the cause" and receipt["output"]["complete"] is False


# The setup smoke


PASS = {"result": "PASS", "world": 2, "status_rank_coverage": 2, "source_rank_coverage": 2, "teardown_confirmed": True,
        "source_manifest_sha256": "c" * 64}


@pytest.fixture
def setup(monkeypatch, config):
    """Run Studio's guided setup with only its verification left real; each run gives the state and the receipt."""
    from dgx_monarch.cli import cluster_smoke, setup_verification
    from dgx_monarch.cli.setup_models import SetupOps
    from dgx_monarch.config import load_cluster_config

    here = []

    def in_this_process(*args, **kwargs):
        # The first attach fails, and the process refuses every later one until it restarts.
        here.append(args)
        raise cluster_smoke.ClusterSmokeError("attach_unknown", unknown=True)

    def run_setup(request, *, plan, ops=None):
        verdict = setup_verification.verify_setup(
            load_cluster_config(config), config, "", "c" * 64, doctor=lambda config: True, smoke=(ops or SetupOps()).run_smoke)
        status = "partial" if verdict.unknown else "succeeded" if verdict.smoke_ok else "failed"
        return SimpleNamespace(status=status, as_dict=lambda: {"status": status})

    monkeypatch.setattr(cluster_smoke, "run_cluster_smoke", in_this_process)
    monkeypatch.setattr(management_config, "build_setup_plan", lambda request: object())
    monkeypatch.setattr(management_config, "setup_view", lambda plan: {})
    monkeypatch.setattr(management_config, "run_setup", run_setup)
    parameters = parse("setup", {"hosts": HOSTS, "client_ip": "192.0.2.1", "transport_security": "trusted_fabric",
                                 "install_service": True, "start_workers": True, "verify": True})
    return SimpleNamespace(run=lambda: management_config.execute("setup", config, parameters, {}), here=here)


def smoke_children(monkeypatch, *answers):
    calls, waiting = [], list(answers)

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        answer = waiting.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return subprocess.CompletedProcess(argv, *answer)
    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_a_setup_smoke_gets_a_process_of_its_own_so_a_failed_attach_spoils_no_later_one(setup, monkeypatch, config):
    unknown = {"result": "FAIL", "error": "attach_unknown"}
    calls = smoke_children(monkeypatch, (0, json.dumps(unknown).encode(), b""),
                           (0, b"a library's line\n" + json.dumps(PASS).encode() + b"\nanother line\n", b""))
    first, second = setup.run(), setup.run()
    assert setup.here == [], "the companion became a client of the Workers"
    assert (first[0], second[0]) == ("unknown", "succeeded")
    # The receipt says what the smoke said, which the setup's own outcome drops.
    assert (first[1]["smoke"], second[1]["smoke"]) == (unknown, PASS)
    for argv, kwargs in calls:
        assert argv[:4] == [sys.executable, "-P", "-s", "-B"] and argv[-2:] == [str(config), ""]
        assert kwargs["timeout"] == 600


@pytest.mark.parametrize(("answer", "reason", "said"), [
    ((-9, json.dumps(PASS).encode(), b"spark-b: killed by /home/user/x\n"), "gave no result (exit -9)", ["host 2: killed by [path redacted]"]),
    ((0, b"no result here\n[1]\n", b""), "gave no result (exit 0)", []),
    (subprocess.TimeoutExpired("smoke", 600), "did not end within 600 seconds", None),
    (OSError(12, "Cannot allocate memory"), "could not start: [Errno 12] Cannot allocate memory", None),
])
def test_a_setup_smoke_without_a_result_is_unknown_and_says_why(setup, monkeypatch, answer, reason, said):
    smoke_children(monkeypatch, answer)
    state, receipt = setup.run()
    assert setup.here == [] and state == "unknown"
    assert receipt["smoke"]["result"] == "UNKNOWN" and reason in receipt["smoke"]["reason"]
    assert receipt["smoke"].get("output", {}).get("lines") == said


def test_the_real_smoke_child_runs_the_command_lines_smoke_and_prints_its_result(setup, monkeypatch, tmp_path):
    """The child is real; it refuses a missing configuration file before it loads anything of a cluster."""
    from dgx_monarch.studio.setup_smoke import SetupSmoke

    monkeypatch.undo()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(management_config.__file__).parents[2]),
                                                     os.environ.get("PYTHONPATH", "")]))
    smoke = SetupSmoke()
    assert smoke(tmp_path / "missing.toml", "") == smoke.evidence == {"result": "FAIL", "error": "config_path_invalid"}
