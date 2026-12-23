"""Doctor diagnostics expose fixed categories without affecting updater outcomes."""
from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from io import StringIO
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import doctor, doctor_probes, probe_certainty, transport_security_row
from dgx_monarch.cli import update_doctor_diagnostics as diagnostics
from dgx_monarch.cli.json_report import doctor_payload
from dgx_monarch.cli.update_command import SystemUpdateOps
from dgx_monarch.cli.update_worker_lifecycle import operation_from_exit
from dgx_monarch.config import ClusterConfig, HostConfig


def report(rows):
    return json.dumps({"checks": rows, "summary": {"failures": 1}})


def test_private_host_names_and_probe_details_never_reach_diagnostics(capsys):
    private = "private-node /private/path credential=secret 192.0.2.4"
    diagnostics.report_doctor_result(1, report([
        {"check": private + " env", "state": "fail", "detail": private},
        {"check": private + " worker service", "state": "warn", "detail": private},
        {"check": private, "state": "fail", "detail": private},
        {"check": "torchmonarch", "state": "ok", "detail": private},
    ]), (private,))
    output = capsys.readouterr()
    assert not output.out and private not in output.err
    assert set(output.err.splitlines()) == {
        "doctor diagnostics: worker_environment fail (1)",
        "doctor diagnostics: worker_service warn (1)",
        "doctor diagnostics: other fail (1)",
    }


def test_release_slot_version_row_has_its_own_category(capsys):
    """A verified update whose Doctor step fails on a slot left behind names the row, not "other"."""
    diagnostics.report_doctor_result(1, report([
        {"check": "secret-host worker release version", "state": "fail", "detail": "secret slot path"},
        {"check": "secret-host worker policy", "state": "warn", "detail": "secret"},
    ]), ("secret-host",))
    output = capsys.readouterr()
    assert "secret" not in output.err
    assert output.err.splitlines() == [
        "doctor diagnostics: worker_release_version fail (1)",
        "doctor diagnostics: worker_policy warn (1)",
    ]


def _reported(rows, capsys):
    """The updater's lines for these doctor rows, through the real JSON payload."""
    payload = doctor_payload([{"name": name, "status": status, "detail": detail}
                              for status, name, detail in rows], len(rows))
    diagnostics.report_doctor_result(1, json.dumps(payload), ("secret-host",))
    return capsys.readouterr().err.splitlines()


def test_a_sageattention_build_that_cannot_import_is_named(tmp_path, monkeypatch, capsys):
    """This failure restores the prior release, whose own doctor can read the same build as OK."""
    import torch

    package = tmp_path / "sageattention"
    package.mkdir()
    (package / "__init__.py").write_text("raise ImportError('undefined symbol: secret')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sageattention", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    row = doctor_probes.sage_kernel_row(sys.executable)
    assert row[0] == probe_certainty.FAIL
    assert _reported([row], capsys) == ["doctor diagnostics: sageattention fail (1)"]


def test_the_transport_python_and_skew_rows_have_a_category(monkeypatch, capsys):
    """The row names come from the functions that build them."""
    host = HostConfig(name="secret-host", address="tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), client_bind="tcp://192.0.2.1:0", transport_security="unset")
    monkeypatch.setattr(doctor, "_find_comfy_ports", dict)
    transport = transport_security_row.doctor_row(config)
    python = doctor_probes.system_python_row(
        config, host, lambda *_args, **_kwargs: subprocess.CompletedProcess([], 1, "", "secret"))
    assert transport["status"] == python[0] == probe_certainty.FAIL
    skew = doctor._frontend_skew_row()["name"]
    capsys.readouterr()
    assert _reported([("FAIL", transport["name"], "secret"), python, ("FAIL", skew, "secret")], capsys) == [
        "doctor diagnostics: frontend_skew fail (1)",
        "doctor diagnostics: transport_security fail (1)",
        "doctor diagnostics: worker_system_python fail (1)",
    ]


def test_every_row_doctor_py_can_fail_has_a_category():
    """A failing row with no category reads as "other", which names no cause.

    Every row doctor.py writes out counts, unless its status can be nothing but OK or
    WARN. A row another module builds, `_row(*...)`, is not read here."""
    def never_fails(status):
        if isinstance(status, ast.IfExp):
            return never_fails(status.body) and never_fails(status.orelse)
        return ast.unparse(status) in ("_OK", "_WARN")

    plain, per_host, computed = set(), set(), set()
    for node in ast.walk(ast.parse(inspect.getsource(doctor))):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "_row" or isinstance(node.args[0], ast.Starred):
            continue
        status, name = node.args[:2]
        if never_fails(status):
            continue
        if isinstance(name, ast.JoinedStr):  # f"{host.name} env": the suffix is the host check
            per_host.add("".join(part.value for part in name.values if isinstance(part, ast.Constant)).strip())
        elif isinstance(name, ast.Constant):
            plain.add(name.value)
        else:
            computed.add(ast.unparse(name))
    assert {"torch CUDA", "Worker host account", "frontend/backend skew"} <= plain and {"fabric", "env"} <= per_host
    assert plain - set(diagnostics._CHECKS) == set()
    assert per_host - set(diagnostics._HOST_CHECKS) == set()
    assert computed == {"permissions['name']"}  # doctor_permissions writes "config permissions"
    assert "config permissions" in diagnostics._CHECKS


@pytest.mark.parametrize("payload", [None, "secret raw traceback", "x" * (128 * 1024 + 1),
    "[", "[]", '{"checks":{}}', '{"checks":[null]}',
    '{"checks":[{"check":"torch CUDA","state":"secret"}]}',
    json.dumps({"checks": [{}] * 257}), "[" * 10000])
def test_invalid_or_excessive_report_is_fixed_unavailable(payload, capsys):
    diagnostics.report_doctor_result(75, payload, ())
    assert capsys.readouterr().err == "doctor diagnostics: unavailable\n"


def test_many_rows_aggregate_and_output_is_bounded(capsys):
    checks = [{"check": "torch CUDA", "state": "fail", "detail": "private"}] * 256
    diagnostics.report_doctor_result(1, report(checks), ())
    assert capsys.readouterr().err == "doctor diagnostics: torch_cuda fail (256)\n"
    checks = [{"check": name, "state": state} for name in diagnostics._CHECKS
              for state in ("fail", "warn", "unknown")]
    diagnostics.report_doctor_result(1, report(checks), ())
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 21 and lines[-1].endswith("additional categories omitted")
    assert all(" fail " in line for line in lines[:16])


@pytest.mark.parametrize("returncode", [0, 1, 2, 75])
def test_actual_doctor_call_reports_categories_and_preserves_certainty(tmp_path, monkeypatch, capsys, returncode):
    ops = object.__new__(SystemUpdateOps)
    ops.config = SimpleNamespace(hosts=[SimpleNamespace(name="secret-host")])
    ops.repo = tmp_path
    ops._config_path = tmp_path / "private.toml"
    monkeypatch.setattr(ops, "_config_current", lambda: True)
    monkeypatch.setattr(ops, "_target_site", lambda: tmp_path)
    calls = []
    payload = json.dumps(doctor_payload([
        {"name": "secret-host env", "status": "FAIL", "detail": "secret path"},
    ], 1))

    def runner(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, returncode, payload, "secret traceback")

    ops._run = runner
    assert ops.doctor() == operation_from_exit(returncode)
    output = capsys.readouterr()
    assert output.err == ("" if returncode == 0 else "doctor diagnostics: worker_environment fail (1)\n")
    assert len(calls) == 1 and calls[0][1]["env"]["PYTHONPATH"] == str(tmp_path)


@pytest.mark.parametrize("error", [BrokenPipeError, ValueError])
def test_diagnostic_stream_failure_does_not_escape(monkeypatch, error):
    class BrokenStream(StringIO):
        def write(self, text):
            raise error("private pipe")

    monkeypatch.setattr(diagnostics.sys, "stderr", BrokenStream())
    diagnostics.report_doctor_result(75, "bad", ())
