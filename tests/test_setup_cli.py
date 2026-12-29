"""User-facing contracts for the guided setup CLI adapter."""
from __future__ import annotations

import json
import shlex
from argparse import Namespace
from pathlib import Path

import pytest

from dgx_monarch import TORCHMONARCH_PIN
from dgx_monarch.cli import arguments, setup_cli, setup_command, setup_services_report
from dgx_monarch.operator_profiles import ProfileRefusal


class FakePlan:
    def __init__(self, diff: str = "", blockers=()) -> None:
        self.diff = diff
        self.blockers = list(blockers)

    def as_dict(self):
        return {
            "host_count": 2,
            "profile": {"name": "safe"},
            "ready": not self.blockers,
            "blockers": self.blockers,
            "warnings": [],
        }


class FakeOutcome:
    def __init__(
        self,
        plan,
        *,
        status="planned",
        failure=None,
        receipt_written=False,
        unanswered=(),
    ) -> None:
        self.plan = plan
        self.unanswered = unanswered
        self.status = status
        self.failure = failure
        self.receipt_written = receipt_written

    def as_dict(self):
        return {
            "status": self.status,
            "plan": self.plan.as_dict(),
            "applied": self.status != "planned",
            "config_changed": self.status != "planned",
            "services_changed": False,
            "verified": False,
            "failure": self.failure,
            "receipt": {"schema_version": 1},
            "receipt_written": self.receipt_written,
        }


def _args(**changes) -> Namespace:
    values = {
        "host": ["spark-a,192.0.2.2,1", "spark-b,192.0.2.3,1,alice,/srv/ComfyUI"],
        "client_ip": "192.0.2.1",
        "setup_config_path": "/operator/config/cluster.toml",
        "profile": "safe",
        "fabric_profile": "generic-roce",
        "python_bin": "python3",
        "ssh_key": "",
        "comfy_dir": "/srv/ComfyUI",
        "acknowledge_trusted_fabric": True,
        "artifact": [],
        "apply": False,
        "yes": False,
        "install_service": False,
        "start_worker_service": False,
        "verify": False,
        "privileged_process_inspection": False,
        "receipt": None,
        "json": False,
    }
    values.update(changes)
    return Namespace(**values)


def _wire(monkeypatch, *, plan=None, outcome=None, build_error=None):
    plan = plan or FakePlan()
    outcome = outcome or FakeOutcome(plan)
    calls = []

    def build(request):
        calls.append(("build", request))
        print("backend planning prose")
        if build_error is not None:
            raise build_error
        return plan

    def execute(request, *, plan):
        calls.append(("run", request, plan))
        print("backend execution prose")
        return outcome

    monkeypatch.setattr(setup_cli.setup_command, "build_setup_plan", build)
    monkeypatch.setattr(setup_cli.setup_command, "run_setup", execute)
    return plan, outcome, calls


def test_full_host_spec_is_parsed_without_discovery():
    host = setup_cli.parse_host_spec("spark-a,2001:db8::2,4,alice,/srv/ComfyUI")
    assert host == setup_command.CandidateHost(
        "spark-a", "2001:db8::2", 4, "alice", "/srv/ComfyUI")


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "only-a-name",
        "name,not-an-ip",
        "name,0.0.0.0",
        "name,224.0.0.1",
        # IPv4-mapped literals fail even when the plain form passes (127.0.0.1); see setup_cli._literal_ip.
        "name,::ffff:0.0.0.0",
        "name,::ffff:127.0.0.1",
        "name,::ffff:224.0.0.1",
        "name,192.0.2.2,0",
        "name,192.0.2.2,65",
        "name,192.0.2.2,one",
        "-oProxy,192.0.2.2",
        "name,192.0.2.2,1,-root",
        "name,192.0.2.2,1,user,path,extra",
    ],
)
def test_invalid_host_specs_fail_at_the_input_boundary(spec):
    with pytest.raises(setup_cli.SetupCliInputError):
        setup_cli.parse_host_spec(spec)


def test_hosts_are_collected_from_an_explicit_count_and_fields():
    responses = iter([
        "2",
        "spark-a", "192.0.2.2", "", "", "/srv/a",
        "spark-b", "192.0.2.3", "2", "alice", "",
    ])
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return next(responses)

    hosts = setup_cli.collect_hosts(None, ask=ask)
    assert hosts == (
        setup_command.CandidateHost("spark-a", "192.0.2.2", 1, "", "/srv/a"),
        setup_command.CandidateHost("spark-b", "192.0.2.3", 2, "alice", ""),
    )
    assert prompts[0].startswith("Host count")
    assert len(prompts) == 11


def test_interactive_inventory_never_calls_a_discovery_helper(monkeypatch):
    # Setup never scans the LAN for hosts: every host is operator input (docs/INSTALL.md).
    assert not hasattr(setup_cli, "discover_hosts")
    responses = iter(["1", "spark", "192.0.2.2", "1", "", ""])
    hosts = setup_cli.collect_hosts([], ask=lambda _prompt: next(responses))
    assert len(hosts) == 1


def test_request_maps_every_namespace_field_and_boolean_acknowledgement(tmp_path: Path):
    receipt = tmp_path / "receipt.json"
    request = setup_cli.request_from_args(_args(
        host=["spark-a,192.0.2.2,2,alice,/comfy/a"],
        setup_config_path=tmp_path / "cluster.toml",
        profile="advanced",
        fabric_profile="generic-ib",
        python_bin="/venv/bin/python",
        ssh_key="/keys/id_ed25519",
        comfy_dir="/comfy/default",
        acknowledge_trusted_fabric=True,
        artifact=["models/a.safetensors", "text/b.safetensors"],
        apply=True,
        yes=True,
        install_service=True,
        start_worker_service=True,
        verify=True,
        privileged_process_inspection=True,
        receipt=receipt,
    ))
    assert request.hosts == (
        setup_command.CandidateHost("spark-a", "192.0.2.2", 2, "alice", "/comfy/a"),)
    assert request.client_ip == "192.0.2.1"
    assert request.config_path == tmp_path / "cluster.toml"
    assert request.profile == "advanced"
    assert request.fabric_profile == "generic-ib"
    assert request.python_bin == "/venv/bin/python"
    assert request.ssh_key == "/keys/id_ed25519"
    assert request.comfy_dir == "/comfy/default"
    assert request.transport_security == "trusted_fabric"
    assert request.artifacts == ("models/a.safetensors", "text/b.safetensors")
    assert request.apply and request.assume_yes and request.install_service
    assert request.start_workers and request.verify
    assert request.privileged_process_inspection is True
    assert request.receipt_path == receipt


def test_output_path_precedes_global_config_and_global_precedes_default():
    output = setup_cli.request_from_args(_args(
        setup_config_path="/operator/output.toml", config="/operator/global.toml"))
    assert output.config_path == Path("/operator/output.toml")

    global_config = setup_cli.request_from_args(_args(
        setup_config_path=None, config="/operator/global.toml"))
    assert global_config.config_path == Path("/operator/global.toml")

    default = setup_cli.request_from_args(_args(setup_config_path=None, config=None))
    assert default.config_path == Path("~/.config/dgx-monarch/cluster.toml")


def test_real_parser_namespace_maps_opt_in_setup_selections():
    names = (
        "version", "diagnostics", "launcher", "sol_install", "sol_smoke", "doctor", "init", "setup", "up", "down", "reap", "top",
        "gate", "restart", "status", "install_service", "update", "uninstall", "studio",
    )
    parser = arguments.build_parser({name: lambda _args: 0 for name in names})
    namespace = parser.parse_args([
        "--config", "/operator/global.toml",
        "setup",
        "--host", "spark-a,192.0.2.2",
        "--client-ip", "192.0.2.1",
        "--acknowledge-trusted-fabric",
        "--privileged-process-inspection",
    ])
    request = setup_cli.request_from_args(namespace)
    assert request.transport_security == "trusted_fabric"
    assert request.privileged_process_inspection is True
    assert request.config_path == Path("/operator/global.toml")

    namespace = parser.parse_args([
        "setup", "--host", "spark-a,192.0.2.2", "--client-ip", "192.0.2.1"])
    default_request = setup_cli.request_from_args(namespace)
    assert default_request.transport_security == ""
    assert default_request.privileged_process_inspection is False


def test_an_unwired_transport_string_cannot_forge_the_acknowledgement():
    request = setup_cli.request_from_args(_args(
        acknowledge_trusted_fabric=False,
        transport_security="trusted_fabric",
    ))
    assert request.transport_security == ""


def test_missing_explicit_client_ip_is_input_error_not_an_interface_scan():
    with pytest.raises(setup_cli.SetupCliInputError):
        setup_cli.request_from_args(_args(client_ip=None))


def test_interactive_inventory_also_asks_for_explicit_client_ip():
    responses = iter(["1", "spark", "192.0.2.2", "1", "", "", "192.0.2.1"])
    request = setup_cli.request_from_args(
        _args(host=None, client_ip=None), ask=lambda _prompt: next(responses))
    assert request.client_ip == "192.0.2.1"


@pytest.mark.parametrize(
    "changes",
    [
        {"profile": "fast"},
        {"acknowledge_trusted_fabric": "yes"},
        {"apply": "false"},
        {"artifact": [object()]},
        {"receipt": "relative.json"},
        {"host": ["same,192.0.2.2", "same,192.0.2.3"]},
    ],
)
def test_namespace_values_are_strict(changes):
    with pytest.raises((setup_cli.SetupCliInputError, ValueError)):
        setup_cli.request_from_args(_args(**changes))


@pytest.mark.parametrize("as_json", [False, True])
def test_a_receipt_that_could_not_be_written_ends_setup_before_a_host_is_read(monkeypatch, tmp_path, capsys, as_json):
    """Found out only at the write, the hosts would be set up and the run would still end as partial."""
    taken = tmp_path / "receipt.json"
    taken.write_text("{}")
    _plan, _outcome, calls = _wire(monkeypatch)
    assert setup_cli.run(_args(apply=True, yes=True, json=as_json, receipt=str(taken))) == 2
    assert calls == [] and taken.read_text() == "{}"
    said = "".join(capsys.readouterr())
    assert "setup changed nothing, because no receipt can be written at --receipt" in said
    assert "(operator receipt destination already exists)" in said
    assert str(tmp_path) not in said


def test_a_receipt_refused_for_a_folder_above_it_names_that_rule(monkeypatch, tmp_path, capsys):
    """The folder of the receipt meets the rule here, so advice on that folder alone could not be followed."""
    work = tmp_path / "work"
    (work / "receipts").mkdir(parents=True)
    work.chmod(0o775)
    _plan, _outcome, calls = _wire(monkeypatch)
    assert setup_cli.run(_args(receipt=str(work / "receipts" / "r.json"))) == 2
    said = "".join(capsys.readouterr())
    assert calls == [] and "no folder above" in said
    assert "(the folder 2 levels above the receipt file has mode 0775, so its group or others can write in it; " in said
    assert str(tmp_path) not in said


def test_terminal_builds_once_prints_exact_diff_then_applies_same_plan(monkeypatch, capsys):
    diff = "--- current/cluster.toml\n+++ planned/cluster.toml\n+host = secret-spark\n"
    plan = FakePlan(diff)
    outcome = FakeOutcome(plan, status="succeeded", receipt_written=True)
    plan, _outcome, calls = _wire(monkeypatch, plan=plan, outcome=outcome)
    monkeypatch.setattr(setup_cli.sys, "executable", "/selected env/bin/python")

    assert setup_cli.run(_args(apply=True, yes=True)) == 0

    assert [call[0] for call in calls] == ["build", "run"]
    assert calls[1][2] is plan
    output = capsys.readouterr().out
    assert output.count("setup plan (sanitized)") == 1
    assert diff in output
    assert output.index(diff) < output.index("backend execution prose")
    assert "  receipt: written\n" in output
    command = output.split("optional normal-terminal access: ", 1)[1].strip()
    assert shlex.split(command) == ["/selected env/bin/python", "-m", "dgx_monarch", "launcher", "--help"]


def test_json_is_one_object_and_never_contains_diff_paths_hosts_or_backend_prose(
    monkeypatch, capsys,
):
    private = "/private/path secret-spark 192.0.2.2"
    plan = FakePlan(f"--- {private}\n+++ planned\n")
    outcome = FakeOutcome(plan, status="succeeded", receipt_written=True)
    _wire(monkeypatch, plan=plan, outcome=outcome)

    assert setup_cli.run(_args(apply=True, yes=True, json=True)) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["operation"] == "setup"
    assert payload["status"] == "succeeded"
    assert "diff" not in captured.out
    assert private not in captured.out
    assert "backend planning prose" not in captured.out
    assert "backend execution prose" not in captured.out
    assert "normal-terminal" not in captured.out


@pytest.mark.parametrize("status", ["planned", "failed", "partial"])
def test_launcher_handoff_waits_for_successful_setup(monkeypatch, capsys, status):
    plan = FakePlan()
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(plan, status=status))
    setup_cli.run(_args(apply=True, yes=True))
    assert "normal-terminal" not in capsys.readouterr().out


def test_blocked_plan_includes_bounded_actions_in_terminal_and_json(monkeypatch, capsys):
    blockers = [
        "host_1_comfy_missing",
        "host_2_python_version_unsupported",
        "host_2_cuda_torch_unavailable",
        "host_2_torchmonarch_pin_mismatch",
        "unmapped_internal_blocker",
    ]
    plan = FakePlan(blockers=blockers)
    outcome = FakeOutcome(plan)
    _wire(monkeypatch, plan=plan, outcome=outcome)

    assert setup_cli.run(_args()) == 0
    terminal = capsys.readouterr().out
    assert "Install ComfyUI separately" in terminal
    assert "--python-bin" in terminal
    assert "CUDA-enabled PyTorch" in terminal
    assert f"torchmonarch=={TORCHMONARCH_PIN}" in terminal

    _wire(monkeypatch, plan=plan, outcome=outcome)
    assert setup_cli.run(_args(json=True)) == 0
    payload = json.loads(capsys.readouterr().out)
    actions = payload["plan"]["remediations"]
    assert [item["blocker"] for item in actions] == blockers[:-1]
    assert all(set(item) == {"blocker", "action"} for item in actions)


def test_these_host_file_and_folder_blockers_say_what_to_do(monkeypatch, capsys):
    """The blockers named here have an action that fits them; not every blocker has one,
    and a blocker without one is left out of the list."""
    expected = {
        "artifact_2_unreadable": "could not read all of it",
        "config_folder_linked": "symbolic link",
        "config_folder_unusable": "must own the folder",
        "config_folder_writable_by_others": "chmod g-w,o-w",
        "fabric_profile_not_inferred": "each has an active RDMA port",
        "host_1_rdma_port_not_active": "RDMA port",
        "host_1_location_unknown": "/etc/hosts",
        "host_2_other_account": "run setup as that user",
        "host_2_probe_failed": "SSH session",
        "host_3_transport_unavailable": "SSH session",
        "profile_hardware_not_observed": "--profile balanced",
    }
    plan = FakePlan(blockers=[*expected, "artifact_1_mismatch"])
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(plan))

    assert setup_cli.run(_args(json=True)) == 0

    actions = {item["blocker"]: item["action"] for item in json.loads(capsys.readouterr().out)["plan"]["remediations"]}
    assert set(actions) == set(expected)
    for blocker, words in expected.items():
        assert words in actions[blocker]


@pytest.mark.parametrize("fabric", ["dgx-spark-pare", "single-node"])
def test_a_fabric_profile_setup_cannot_use_is_named_before_planning(monkeypatch, capsys, fabric):
    _plan, _outcome, calls = _wire(monkeypatch)
    assert setup_cli.run(_args(fabric_profile=fabric)) == 2
    message = capsys.readouterr().err
    assert "--fabric-profile must be one of dgx-spark-pair, generic-ib, generic-roce, single-node" in message
    assert "single-node takes one host only" in message and "dgx-spark-pare" not in message
    assert calls == []
    one = setup_cli.request_from_args(_args(host=["spark-a,192.0.2.2"], fabric_profile="single-node"))
    assert one.fabric_profile == "single-node"


def test_an_unverified_setup_names_the_probe_and_the_command_that_asks_again(monkeypatch, tmp_path, capsys):
    plan = FakePlan()
    plan.config_path = tmp_path / "own place" / "cluster.toml"
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(
        plan, status="partial", failure="verification_unknown", receipt_written=True, unanswered=("host 2 env",)))
    assert setup_cli.run(_args(apply=True, yes=True)) == 1
    said = capsys.readouterr().out
    assert "not verified: the doctor got no answer to: host 2 env" in said and "nothing was undone" in said
    assert f"run `dgxm --config '{plan.config_path}' doctor` to ask again" in said


@pytest.mark.parametrize("field", ["setup_config_path", "receipt"])
def test_a_path_below_an_unknown_home_folder_is_refused_before_planning(monkeypatch, capsys, field):
    """The shell leaves ~name as typed when no account has that name."""
    _plan, _outcome, calls = _wire(monkeypatch)
    assert setup_cli.run(_args(**{field: "~no-such-account/file"})) == 2
    assert "home folder of an account that this host does not have" in capsys.readouterr().err
    assert calls == []


def test_json_apply_without_yes_refuses_before_planning(monkeypatch, capsys):
    _plan, _outcome, calls = _wire(monkeypatch)
    assert setup_cli.run(_args(apply=True, yes=False, json=True)) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "input_invalid"
    assert calls == []


@pytest.mark.parametrize(
    ("status", "failure", "receipt", "requested_receipt", "expected"),
    [
        ("planned", None, False, False, 0),
        ("planned", "confirmation_declined", False, False, 2),
        ("failed", "readiness_blocked", True, False, 2),
        ("failed", "verification_failed", True, False, 1),
        ("partial", "worker_start_failed", True, False, 1),
        ("succeeded", None, True, False, 0),
        ("planned", None, False, True, 1),
    ],
)
def test_exit_codes_distinguish_success_refusal_failure_and_receipt_loss(
    monkeypatch, tmp_path, status, failure, receipt, requested_receipt, expected,
):
    plan = FakePlan()
    outcome = FakeOutcome(plan, status=status, failure=failure, receipt_written=receipt)
    _wire(monkeypatch, plan=plan, outcome=outcome)
    receipt_path = str(tmp_path / "receipt.json") if requested_receipt else None
    assert setup_cli.run(_args(receipt=receipt_path)) == expected


@pytest.mark.parametrize(
    ("error", "expected", "code"),
    [
        (ValueError("/private/path token=secret"), 2, "input_invalid"),
        (OSError("/private/path token=secret"), 1, "setup_failed"),
        (RuntimeError("/private/path token=secret"), 1, "setup_failed"),
        (
            ProfileRefusal("advanced", "unknown", "/private/path token=secret"),
            2,
            "profile_refused",
        ),
    ],
)
def test_planning_failures_have_stable_non_disclosing_json(
    monkeypatch, capsys, error, expected, code,
):
    _wire(monkeypatch, build_error=error)
    assert setup_cli.run(_args(json=True)) == expected
    output = capsys.readouterr().out
    assert json.loads(output)["error"]["code"] == code
    assert "/private/path" not in output
    assert "token=secret" not in output


@pytest.mark.parametrize("error", [
    EOFError(), RuntimeError("input(): lost sys.stdin"), OSError(9, "Bad file descriptor"),
], ids=["at its end", "closed", "write only, as nohup gives it"])
def test_cancelled_interactive_input_is_a_refusal(monkeypatch, capsys, error):
    monkeypatch.setattr("builtins.input", lambda: (_ for _ in ()).throw(error))
    assert setup_cli.run(_args(host=None, client_ip=None, json=True)) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "cancelled"


def test_keyboard_interrupt_keeps_cancellation_identity(monkeypatch, capsys):
    monkeypatch.setattr(
        "builtins.input", lambda: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    with pytest.raises(KeyboardInterrupt):
        setup_cli.run(_args(host=None, client_ip=None, json=True))
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "cancelled"


def test_requested_receipt_failure_is_called_out_in_terminal(monkeypatch, tmp_path, capsys):
    plan = FakePlan()
    outcome = FakeOutcome(plan, status="planned", receipt_written=False)
    _wire(monkeypatch, plan=plan, outcome=outcome)
    assert setup_cli.run(_args(receipt=tmp_path / "receipt.json")) == 1
    output = capsys.readouterr().out
    assert "setup: failed" in output
    assert "receipt: FAILED" in output


def test_requested_receipt_failure_is_failed_in_json(monkeypatch, tmp_path, capsys):
    plan = FakePlan()
    outcome = FakeOutcome(plan, status="planned", receipt_written=False)
    _wire(monkeypatch, plan=plan, outcome=outcome)
    assert setup_cli.run(_args(json=True, receipt=tmp_path / "receipt.json")) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert payload["failure"] == "receipt_write_failed"


def test_the_json_answer_names_the_drop_ins_that_stopped_setup(monkeypatch, capsys):
    """The person reads the sentence on the terminal; a program that reads the answer needs the names too."""
    plan = FakePlan()
    outcome = FakeOutcome(plan, status="failed")
    _wire(monkeypatch, plan=plan, outcome=outcome)

    def execute(request, *, plan):
        setup_services_report.say_dropins("worker", 2, "drop-ins found", ["~/old.conf", "/etc/site.conf"], {"/etc/site.conf"})
        return outcome

    monkeypatch.setattr(setup_cli.setup_command, "run_setup", execute)
    setup_cli.run(_args(json=True))
    out, err = capsys.readouterr()
    assert json.loads(out)["dropins"] == [{"ordinal": 2, "path": "~/old.conf", "owned": True},
                                          {"ordinal": 2, "path": "/etc/site.conf", "owned": False}]
    assert "worker: drop-ins found: ~/old.conf, /etc/site.conf; " in err
    _wire(monkeypatch, plan=plan, outcome=outcome)
    setup_cli.run(_args(json=True))
    assert "dropins" not in json.loads(capsys.readouterr().out)


def test_a_receipt_that_may_be_on_disk_is_named_with_its_path(monkeypatch, tmp_path, capsys):
    plan = FakePlan()
    receipt = tmp_path / "receipt.json"
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(plan, status="succeeded", receipt_written=None))
    assert setup_cli.run(_args(receipt=receipt)) == 1
    output = capsys.readouterr().out
    assert f"receipt: UNKNOWN (it may be on disk at {receipt}; check it before you run setup again)" in output
    assert "receipt: FAILED" not in output
    assert setup_cli.run(_args(json=True, receipt=receipt)) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "partial" and payload["receipt_written"] is None
    assert payload["failure"] == "receipt_write_unknown"


class TablePlan(FakePlan):
    """A plan that keeps or refuses tables of the existing config."""

    def __init__(self, kept=(), refused=(), blockers=()) -> None:
        super().__init__(blockers=blockers)
        self.kept = list(kept)
        self.refused = list(refused)

    def as_dict(self):
        return {**super().as_dict(), "kept_tables": self.kept, "refused_tables": self.refused}


def test_terminal_summary_names_the_existing_tables_kept_and_refused(monkeypatch, capsys):
    plan = TablePlan(
        kept=["fabric.dgx-spark-pair", "worker_args"],
        refused=["monarch.rdma.host_targets"],
        blockers=["existing_config_monarch_invalid"],
    )
    outcome = FakeOutcome(plan, status="failed", failure="readiness_blocked", receipt_written=True)
    _wire(monkeypatch, plan=plan, outcome=outcome)

    assert setup_cli.run(_args(apply=True, yes=True)) == 2

    output = capsys.readouterr().out
    summary = output[output.index("setup: failed"):]
    assert "  existing config tables kept: [fabric.dgx-spark-pair], [worker_args]\n" in summary
    assert (
        "  existing config tables refused: [monarch.rdma.host_targets]; correct or remove them in that "
        "file, then run setup again\n"
    ) in summary
    assert "each host_targets entry must name a host this setup lists" in output


def test_summary_stays_quiet_without_existing_tables_and_json_keeps_them_in_the_plan(monkeypatch, capsys):
    plan = TablePlan()
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(plan, status="succeeded", receipt_written=True))
    assert setup_cli.run(_args(apply=True, yes=True)) == 0
    assert "existing config tables" not in capsys.readouterr().out

    plan = TablePlan(kept=["studio"])
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(plan, status="succeeded", receipt_written=True))
    assert setup_cli.run(_args(apply=True, yes=True, json=True)) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["plan"]["kept_tables"] == ["studio"]
    assert "existing config tables" not in output


def test_existing_config_blockers_name_their_table_in_the_remediation(monkeypatch, capsys):
    expected = {
        "existing_config_fabric_invalid": "[fabric.<name>]",
        "existing_config_invalid_toml": "TOML syntax",
        "existing_config_monarch_invalid": "[monarch]",
        "existing_config_studio_invalid": "[studio]",
        "existing_config_unknown_table": "refused_tables",
        "existing_config_worker_args_invalid": "[worker_args]",
    }
    plan = FakePlan(blockers=sorted(expected))
    _wire(monkeypatch, plan=plan, outcome=FakeOutcome(plan))

    assert setup_cli.run(_args(json=True)) == 0

    actions = {item["blocker"]: item["action"] for item in json.loads(capsys.readouterr().out)["plan"]["remediations"]}
    assert set(actions) == set(expected)
    for blocker, table in expected.items():
        assert table in actions[blocker]
