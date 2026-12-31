"""dgxm CLI surface: help, version, config plumbing (no cluster needed)."""
import contextlib
import http.server
import json
import select
import signal
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch import TORCHMONARCH_PIN, __version__
from dgx_monarch.cli import main as cli
from dgx_monarch.cli.main import _find_gate_report, _prompt_input, main
from dgx_monarch.config import ClusterConfig, HostConfig


def test_version(capsys):
    assert main(["version"]) == 0
    out = capsys.readouterr().out
    assert __version__ in out


def test_doctor_runs_without_config(capsys, monkeypatch, tmp_path):
    # No cluster.toml anywhere: driver-only checks must run and not crash.
    monkeypatch.delenv("DGXM_CLUSTER_TOML", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert "driver checks" in out
    assert rc in (0, 1)  # environment-dependent, but it must complete


def test_doctor_repair_is_allowlisted_and_reruns_doctor(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    config_path = tmp_path / "cluster.toml"
    config_path.write_text("[cluster]\n")
    config_path.chmod(0o644)
    monkeypatch.setattr(
        cli,
        "_load_config",
        lambda _args: ClusterConfig(source=str(config_path)),
    )
    ran: list[bool] = []
    monkeypatch.setattr(
        cli.doctor_mod,
        "doctor_exit",
        lambda _config, as_json=False: ran.append(as_json) or 0,
    )
    receipt = tmp_path / "repair.json"
    assert main(["doctor", "--repair", "--yes", "--receipt", str(receipt)]) == 0
    assert config_path.stat().st_mode & 0o777 == 0o600
    assert receipt.is_file()
    assert ran == [False]
    assert "no services, processes, network" in capsys.readouterr().out


def test_doctor_repair_refuses_json_and_configless_modes(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_config", lambda _args: None)
    assert main(["doctor", "--repair"]) == 2
    assert main(["doctor", "--repair", "--json"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_explicit_missing_config_is_a_hard_error(capsys):
    # A typo'd --config must not silently degrade to driver-only checks.
    try:
        rc = main(["--config", "/nonexistent/cluster.toml", "doctor"])
    except SystemExit as e:
        rc = e.code
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err


def test_lifecycle_commands_require_config(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv("DGXM_CLUSTER_TOML", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for cmd in ("up", "down", "status", "restart"):
        try:
            rc = main([cmd])
        except SystemExit as e:
            rc = e.code
        assert rc == 2


def test_module_entrypoint():
    for module in ("dgx_monarch.cli.main", "dgx_monarch"):
        result = subprocess.run(
            [sys.executable, "-m", module, "version"],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, f"-m {module}: {result.stderr}"
        assert __version__ in result.stdout


def test_gate_report_is_correlated_by_run_id(tmp_path):
    report = tmp_path / "dgxm_gate_reports.jsonl"
    report.write_text(
        '{"run_id":"wanted","verdict":"PASS"}\n'
        'not-json\n'
        '{"run_id":"other","verdict":"FAIL"}\n'
    )
    assert _find_gate_report(str(tmp_path), "wanted")["verdict"] == "PASS"
    assert _find_gate_report(str(tmp_path), "missing") is None


def test_gate_prompt_values_preserve_links_and_zero_literals():
    link = ["node-id", 0]
    assert _prompt_input(link, 42, int) is link
    assert _prompt_input(0, 42, int) == 0
    assert _prompt_input(0.0, 1.0, float) == 0.0


def test_gate_actions_are_explicit_defaulted_and_mutually_exclusive(
    monkeypatch, capsys
):
    seen: list[str] = []
    monkeypatch.setattr(
        cli,
        "cmd_gate",
        lambda args: seen.append(args.gate_action) or 0,
    )

    assert main(["gate"]) == 0
    assert main(["gate", "--last"]) == 0
    assert main(["gate", "--list"]) == 0
    with pytest.raises(SystemExit) as raised:
        main(["gate", "--last", "--list"])

    assert raised.value.code == 2
    assert seen == ["last", "last", "list"]
    capsys.readouterr()


@pytest.mark.parametrize("argv", [
    ["gate", "--timeout", "86401"],
    ["gate", "--timeout", "0"],
    ["reap", "--grace", "86401"],
    ["reap", "--grace", "-1"],
    ["reap", "--grace", "nan"],
    ["reap", "--grace", "inf"],
], ids=["gate-past-a-day", "gate-zero", "reap-past-a-day", "reap-negative", "reap-nan", "reap-inf"])
def test_gate_timeout_and_reap_grace_are_bounded_at_a_day(monkeypatch, capsys, argv):
    from dgx_monarch.cli import actor_sweep

    monkeypatch.setattr(cli, "_cmd_gate_impl", lambda _args: pytest.fail("the gate ran"))
    monkeypatch.setattr(actor_sweep, "reap_command", lambda *_a, **_kw: pytest.fail("the reap ran"))
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "86400" in err and "a day" in err


def test_a_day_is_still_accepted(monkeypatch):
    from dgx_monarch.cli import actor_sweep

    seen = []
    monkeypatch.setattr(cli, "_cmd_gate_impl", lambda args: seen.append(args.timeout) or 0)
    monkeypatch.setattr(actor_sweep, "reap_command",
                        lambda _config, **kwargs: seen.append(kwargs["grace_s"]) or True)
    assert main(["gate", "--timeout", "86400"]) == 0
    assert main(["reap", "--grace", "86400"]) == 0
    assert seen == [86400, 86400.0]


@pytest.mark.parametrize("host", [
    "user@127.0.0.1:8188", "127.0.0.1:8188/prompt", "127.0.0.1:8188?x=1", "127.0.0.1:8188#x",
    "127.0.0.1:99999", "127.0.0.1:port", "a b:8188", "",
    # One rule for every caller: the port is required, and only an IPv6 literal
    # goes in brackets.
    "127.0.0.1", "localhost", "[1.2.3.4]:8188", "[:]:8188", "[::1]",
    "[::1%?q]:80", "[::1%a b]:8188", "[::1%x@y]:8188", "[::1%]:8188",
])
@pytest.mark.parametrize("command", [
    ["gate"], ["top"], ["update"], ["update", "--verify"], ["diagnostics", "--output", "capture.json"]])
def test_an_explicit_host_must_be_host_and_port(monkeypatch, capsys, command, host):
    from dgx_monarch.cli import diagnostics_command, legacy_update, loopback_http

    monkeypatch.setattr(loopback_http, "urlopen", lambda *_a, **_kw: pytest.fail("a request was sent"))
    monkeypatch.setattr(legacy_update, "run", lambda *_a, **_kw: pytest.fail("the update ran"))
    monkeypatch.setattr(cli, "_require_config", lambda _args: pytest.fail("the update read its config"))
    monkeypatch.setattr(diagnostics_command, "run", lambda *_a, **_kw: pytest.fail("the capture ran"))
    assert main([*command, "--host", host]) == 2
    assert "--host must be HOST:PORT" in capsys.readouterr().err


@pytest.mark.parametrize("host", [
    "127.0.0.1:8188", "[::1]:8188", "[::ffff:1.2.3.4]:80", "[" + "fe80" + "::1%enp1s0f0.100]:8188", "driver-box.local:8191",
    "localhost:8188"])
def test_a_well_formed_host_passes(host):
    from dgx_monarch.cli import comfy_ports

    assert comfy_ports.checked_host(host) == host


@pytest.mark.parametrize("zone", ["10", "30", "fab0", "be1"])
def test_a_zone_that_a_request_would_change_is_refused_with_the_form_to_write(zone):
    """urllib reads the percent sign and two hex digits of a host as one character."""
    from urllib.request import Request

    from dgx_monarch.cli import comfy_ports

    address = "fe80" + "::1"
    with pytest.raises(ValueError, match="Write %25 before a zone"):
        comfy_ports.checked_host(f"[{address}%{zone}]:8188")
    host = comfy_ports.checked_host(f"[{address}%25{zone}]:8188")
    assert Request(f"http://{host}/history").host == f"[{address}%{zone}]:8188"


@pytest.mark.parametrize("zone", ["25fab0", "2510", "2525", "eth0", "eth0.100"])
def test_diagnostics_asks_the_zone_that_the_other_commands_ask(monkeypatch, zone):
    """gate, top and update go through urllib; diagnostics has its own connection and must read %25 alike."""
    from urllib.request import Request

    from dgx_monarch.cli import comfy_ports, diagnostics_command

    host = comfy_ports.checked_host("[" + "fe80" + f"::1%{zone}]:8188")
    asked = []

    def lookup(name, port, _deadline):
        asked.append(f"[{name}]:{port}")
        raise OSError("no address")

    monkeypatch.setattr(diagnostics_command, "_resolve_addresses", lookup)
    with pytest.raises(OSError, match="no address"):
        diagnostics_command.fetch_telemetry(host, 1.0)
    assert asked == [Request(f"http://{host}/").host]


def test_the_gate_closes_every_response_and_times_its_wait_on_the_monotonic_clock(
        monkeypatch, tmp_path, capsys):
    import io
    import json
    import time

    from dgx_monarch.cli import gate_last, loopback_http

    opened: list[io.BytesIO] = []
    polls = 0
    now = [0.0]

    def urlopen(target, timeout=None):
        nonlocal polls
        url = getattr(target, "full_url", target)
        if url.endswith("/api/history?max_items=200"):
            body = {"p": {"prompt": [0, "p", {}]}}
        elif url.endswith("/api/prompt"):
            body = {"prompt_id": "gate-run"}
        else:
            polls += 1
            if polls > 5:
                raise OSError("the wait ignored its deadline")
            now[0] += 60.0  # each poll moves the monotonic clock a minute
            body = {}
        stream = io.BytesIO(json.dumps(body).encode())
        opened.append(stream)
        return stream

    monkeypatch.setattr(loopback_http, "urlopen", urlopen)
    monkeypatch.setattr(gate_last, "latest_entry", lambda _history: ("p", {}))
    monkeypatch.setattr(gate_last, "source_graph", lambda _entry: {})
    monkeypatch.setattr(gate_last, "identity_gate", lambda _graph, _run: ({}, {"1": {}}))
    monkeypatch.setattr(time, "time", lambda: 0.0)  # a wall clock stepped back never ends the wait
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    args = SimpleNamespace(gate_action="last", host="127.0.0.1:8195", report_dir=str(tmp_path),
                           timeout=150, apply=False)
    assert cli._cmd_gate_impl(args) == 2
    assert "gate timed out" in capsys.readouterr().out
    assert polls == 3
    assert opened and all(stream.closed for stream in opened)


def test_gate_list_uses_the_public_ledger_diagnostic_api(monkeypatch, tmp_path):
    from dgx_monarch import gate_ledger

    calls: list[str] = []
    monkeypatch.setattr(
        gate_ledger.GateLedger,
        "entries",
        lambda self: calls.append(self.path) or [],
    )
    monkeypatch.setattr(
        gate_ledger.GateLedger,
        "_entries",
        lambda _self: pytest.fail("CLI must not call the private compatibility alias"),
    )

    args = SimpleNamespace(
        gate_action="list",
        report_dir=str(tmp_path),
        timeout=1,
    )
    assert cli._cmd_gate_impl(args) == 0
    assert calls and calls[0].endswith("dgxm_gate_ledger.jsonl")


def test_verified_update_default_tracks_the_remote_default_branch(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        cli,
        "cmd_update",
        lambda args: seen.append(args.target) or 0,
    )

    assert main(["update"]) == 0
    assert seen == ["origin/HEAD"]


@pytest.mark.parametrize(("outcome", "code"), [(False, 1), (None, 75)])
def test_init_propagates_worker_setup_failure(monkeypatch, tmp_path, outcome, code):
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    answers = iter([
        "worker", "192.0.2.2", "1", "",  # one host
        "", "", "", "",                 # profile, client, python, ssh key
        "trusted_fabric", "y",            # security acknowledgement, install
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setattr(cli.lifecycle, "install_systemd", lambda _config: outcome)
    dest = tmp_path / "cluster.toml"
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == code
    assert dest.is_file()
    assert dest.stat().st_mode & 0o777 == 0o600


NO_ANSWER = [
    pytest.param(EOFError(), id="at its end"),
    pytest.param(RuntimeError("input(): lost sys.stdin"), id="closed"),
    pytest.param(OSError(9, "Bad file descriptor"), id="write only, as nohup gives it"),
]


def _answers(monkeypatch, *given, then):
    """Answer the questions in order; the one after the last gets the error that ``input`` raises."""
    answers = iter(given)

    def read(_prompt=""):
        for answer in answers:
            return answer
        raise then

    monkeypatch.setattr("builtins.input", read)


@pytest.mark.parametrize("error", NO_ANSWER)
@pytest.mark.parametrize("given", [
    (), ("worker", "192.0.2.2", "1", "", "", "", "", ""),
    ("worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric"),
], ids=["first question", "acknowledgement", "overwrite"])
def test_init_that_can_read_no_answer_writes_nothing_and_says_so(monkeypatch, tmp_path, capsys, given, error):
    dest = tmp_path / "cluster.toml"
    dest.write_text("# the earlier good config\n")
    _answers(monkeypatch, *given, then=error)
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 2
    assert dest.read_text() == "# the earlier good config\n"
    assert "aborted: no answer could be read, so nothing was written" in capsys.readouterr().out


@pytest.mark.parametrize("error", NO_ANSWER)
@pytest.mark.parametrize("last", [(), ("n",)], ids=["install", "start"])
def test_init_that_can_read_no_answer_after_writing_keeps_the_config_and_starts_nothing(
        monkeypatch, tmp_path, capsys, last, error):
    for name in ("install_systemd", "up"):
        monkeypatch.setattr(cli.lifecycle, name, lambda _config: pytest.fail("nobody asked for a Worker"))
    dest = tmp_path / "cluster.toml"
    _answers(monkeypatch, "worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric", *last, then=error)
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 2
    from dgx_monarch.config import load_cluster_config

    assert [host.name for host in load_cluster_config(dest).hosts] == ["worker"]
    out = capsys.readouterr().out
    assert f"no answer could be read: {dest} is written, and no worker service was installed or started" in out
    assert "nothing was written" not in out


@pytest.mark.parametrize("error", NO_ANSWER)
def test_a_question_that_yes_answers_beforehand_reads_no_answer_as_no(monkeypatch, tmp_path, capsys, error):
    """The verified update, guided setup and the config repair. The update said "an operation failed"."""
    from dgx_monarch.cli import doctor_repair, setup_config_io, update_command

    _answers(monkeypatch, then=error)
    staged = SimpleNamespace(target_sha="a" * 40, version=__version__, torchmonarch_pin=TORCHMONARCH_PIN,
                             worker_releases_staged=2)
    config = tmp_path / "cluster.toml"
    config.write_text('[cluster]\ntransport_security = "trusted_fabric"\n\n'
                      '[[hosts]]\nname = "worker"\naddress = "tcp://192.0.2.2:26600"\n')
    config.chmod(0o644)
    for ask in (
        lambda: update_command.SystemUpdateOps.confirm(None, staged),
        lambda: setup_config_io.confirm_setup("apply? "),
        lambda: doctor_repair.run_config_permission_repair(
            config, receipt_path=tmp_path / "receipt.json", output=sys.stdout)[0],
    ):
        assert ask() is False
        assert "no answer could be read, which counts as no" in capsys.readouterr().err
    assert config.stat().st_mode & 0o777 == 0o644


def test_every_question_is_asked_where_a_missing_answer_is_handled():
    """A bare ``input`` ends in a traceback, or in a text about something else, when stdin gives no answer."""
    import ast

    folder = Path(cli.__file__).resolve().parent
    asking = {path.name for path in folder.glob("*.py") for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
              if isinstance(node, ast.Name) and node.id == "input"}
    assert asking == {"ask.py"}


def test_init_does_not_self_attest_an_unconfirmed_trusted_fabric(monkeypatch, tmp_path):
    answers = iter([
        "worker", "192.0.2.2", "1", "",  # one host
        "", "", "", "",                 # profile, client, python, ssh key
        "",                                # no security acknowledgement
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    dest = tmp_path / "cluster.toml"
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 2
    assert not dest.exists()


def test_legacy_init_asks_again_for_a_host_name_the_loader_refuses(monkeypatch, tmp_path, capsys):
    answers = iter([
        "user@worker", "worker", "192.0.2.2", "1", "",
        "", "", "", "",
        "trusted_fabric", "n", "n",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    dest = tmp_path / "cluster.toml"
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 0
    from dgx_monarch.config import load_cluster_config

    assert "must not contain '@'" in capsys.readouterr().out
    assert [host.name for host in load_cluster_config(dest).hosts] == ["worker"]


@pytest.mark.parametrize(("where", "named"), [
    ("found", False), ("found, asked for by name", False), ("another file is found first", True)])
def test_init_names_the_config_in_its_next_step_only_where_a_plain_command_reads_another(
        monkeypatch, tmp_path, capsys, where, named):
    import shlex

    home = tmp_path / "ho me"
    dest = home / ".config/dgx-monarch/cluster.toml"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    monkeypatch.delenv("DGXM_CLUSTER_TOML", raising=False)
    monkeypatch.chdir(tmp_path)
    home.mkdir(mode=0o700)
    if where == "another file is found first":
        (tmp_path / "other.toml").write_text("")
        monkeypatch.setenv("DGXM_CLUSTER_TOML", str(tmp_path / "other.toml"))
    _answers(monkeypatch, "worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric", "n", "n", then=EOFError)
    assert cli.cmd_init(SimpleNamespace(config=str(dest) if "name" in where else None)) == 0
    dgxm = shlex.join(["dgxm", "--config", str(dest)]) if named else "dgxm"
    assert capsys.readouterr().out.splitlines()[-1] == f"next: {dgxm} up && {dgxm} doctor && {dgxm} status"


FULL_CONFIG = '''[cluster]
fabric_profile = "generic-roce"
client_bind = "192.0.2.1"
nccl_master_addr = "192.0.2.2"
transport_security = "trusted_fabric"

[[hosts]]
name = "old-worker"
address = "tcp://192.0.2.2:26600"
gpus = 1

[worker_args]
reserve_vram_gb = 2.5

[fabric.lab-roce]
NCCL_IB_HCA = "mlx5_0"

[monarch.rdma]
allow_tcp_fallback = false

[studio]
port = 8190
'''


def _init_over(monkeypatch, dest, *answers):
    monkeypatch.setattr("builtins.input", lambda _prompt="", given=iter([
        "worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric", *answers]): next(given))
    return cli.cmd_init(SimpleNamespace(config=str(dest)))


def test_init_over_a_full_config_shows_the_difference_and_keeps_the_tables_it_does_not_ask_about(
        monkeypatch, tmp_path, capsys):
    import tomllib

    dest = tmp_path / "cluster.toml"
    dest.write_text(FULL_CONFIG)
    dest.chmod(0o600)
    assert _init_over(monkeypatch, dest, "n") == 1
    said = capsys.readouterr().out
    assert dest.read_text() == FULL_CONFIG and [path.name for path in tmp_path.iterdir()] == ["cluster.toml"]
    assert '-name = "old-worker"' in said and '+name = "worker"' in said
    assert "Kept from the file that is there now: [worker_args], [fabric.lab-roce], [monarch.rdma], [studio]." in said
    assert "Goes" not in said

    assert _init_over(monkeypatch, dest, "y", "n", "n") == 0
    old, new = tomllib.loads(FULL_CONFIG), tomllib.loads(dest.read_text())
    assert [host["name"] for host in new["hosts"]] == ["worker"]
    assert {name: new[name] for name in ("worker_args", "fabric", "monarch", "studio")} == {
        name: old[name] for name in ("worker_args", "fabric", "monarch", "studio")}
    kept, = (path for path in tmp_path.iterdir() if path != dest and "backup" in path.name)
    assert kept.read_text() == FULL_CONFIG and kept.stat().st_mode & 0o777 == 0o600
    assert f"wrote {dest}; the earlier file is kept as {kept}" in capsys.readouterr().out


@pytest.mark.parametrize(("earlier", "said"), [
    (FULL_CONFIG.replace("8190", '"8190"'), "Goes, because it would not load in the new file: [studio]."),
    (FULL_CONFIG + "\n[colours]\nred = 1\n", "Goes, because it would not load in the new file: [colours]."),
    ("[cluster\n", "is not valid TOML, so none of its tables can be kept"),
    ("# \udcff\n", "is not valid TOML, so none of its tables can be kept"),
    (FULL_CONFIG + '\n[monarch.rdma.host_targets]\nold-worker = "nic:mlx5_0"\n',
     "Goes, because it would not load in the new file: [monarch], [monarch.rdma.host_targets]."),
    (FULL_CONFIG.rstrip("\n"), "\n\\ No newline at end of file\n"),
], ids=["a bad value", "an unknown table", "not TOML", "not UTF-8", "a target of a host that is gone", "no last newline"])
def test_init_names_each_table_that_goes_before_it_asks(monkeypatch, tmp_path, capsys, earlier, said):
    from dgx_monarch.config import load_cluster_config

    dest = tmp_path / "cluster.toml"
    dest.write_bytes(earlier.encode("utf-8", "surrogateescape"))
    dest.chmod(0o600)
    assert _init_over(monkeypatch, dest, "y", "n", "n") == 0
    assert said in capsys.readouterr().out
    assert [host.name for host in load_cluster_config(dest).hosts] == ["worker"]
    kept, = (path for path in tmp_path.iterdir() if path != dest and "backup" in path.name)
    assert kept.read_bytes() == earlier.encode("utf-8", "surrogateescape")


def test_init_says_why_it_does_not_read_the_file_that_is_there(monkeypatch, tmp_path, capsys):
    dest = tmp_path / "cluster.toml"
    (tmp_path / "elsewhere.toml").write_text(FULL_CONFIG)
    dest.symlink_to("elsewhere.toml")
    assert _init_over(monkeypatch, dest) == 1
    asked = []
    answers = iter(["worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": (asked.append(prompt), next(answers))[1])
    said = capsys.readouterr().out
    assert "aborted: the existing cluster config must be a regular file, not a symlink" in said
    last = said.splitlines()[-1]
    assert last.endswith("not a symlink; put the file itself there, then run dgxm init again, "
                         "or run `dgxm --config PATH init` with its real path") and str(tmp_path) not in last

    given = last.split("`")[1].split()[1:]  # the command of the remedy goes through the real parser and finds the file
    config = str(tmp_path / "elsewhere.toml")
    assert main([config if word == "PATH" else word for word in given]) == 1
    assert f"{config} exists. Overwrite? [y/N] " in asked


@pytest.mark.parametrize("way", ["up", "install"])
@pytest.mark.parametrize("started", [False, None, True, "not asked"])
@pytest.mark.parametrize("earlier", [False, True])
def test_legacy_init_ends_with_the_next_step_that_fits(monkeypatch, tmp_path, capsys, earlier, started, way):
    """A new installation has no Worker to end. Behind an earlier config some may run, and `dgxm up` restarts them.

    When init has just started the Workers itself, it advises no second start. A start that did
    not confirm its end (None) may still finish, so init calls it neither done nor failed, and
    exits as `dgxm up` does.
    """
    from dgx_monarch.restart_words import OTHERS_FIRST

    dest = tmp_path / "cluster.toml"
    if earlier:
        dest.write_text("# the earlier config\n")
        dest.chmod(0o600)
    answers = iter([
        "worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric", *(["y"] if earlier else []),
        *(["n", "n"] if started == "not asked" else ["y"] if way == "install" else ["n", "y"]),
    ])
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt="": (asked.append(prompt), next(answers))[1])
    monkeypatch.setattr(cli.lifecycle, "up" if way == "up" else "install_systemd", lambda _config: started)
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == {False: 1, None: 75}.get(started, 0)
    last = capsys.readouterr().out.splitlines()[-1]
    first = f"{OTHERS_FIRST}, then " if earlier else ""
    active = "worker services already run" if way == "up" else "systemd worker units are already active"
    # The file stands where no search finds it, so a plain `dgxm` would read another cluster's config or none.
    dgxm = f"dgxm --config {dest}"
    assert last == {
        False: f"worker setup failed; fix the error above, then {first}run `{dgxm} install-service` or `{dgxm} up`",
        None: f"the worker start is not confirmed and may still finish; read `{dgxm} status` before you start it again",
        "not asked": f"next: {first}{dgxm} up && {dgxm} doctor && {dgxm} status",
        True: f"next: {dgxm} doctor && {dgxm} status (the {active})",
    }[started]
    # Either yes starts a loop that already runs again, whichever config it came from.
    questions = [prompt for prompt in asked if "now" in prompt]
    assert len(questions) == (1 if way == "install" and started != "not asked" else 2)
    assert all("a Worker that already runs is restarted, which ends every render on it" in prompt
               for prompt in questions)


def test_legacy_init_checks_the_whole_config_before_replacing_a_good_one(monkeypatch, tmp_path, capsys):
    # Each answer passes its own prompt, but the loader refuses the second
    # host's IPv4-mapped address: nothing may be published, and the earlier
    # config must survive byte for byte.
    answers = iter([
        "worker", "192.0.2.2", "1",
        "worker2", "::ffff:192.0.2.3", "1", "",
        "", "", "", "",
        "trusted_fabric", "y",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    dest = tmp_path / "cluster.toml"
    dest.write_text("# the earlier good config\n")
    dest.chmod(0o600)
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 2
    assert dest.read_text() == "# the earlier good config\n"
    out = capsys.readouterr().out
    assert "aborted: the config would not load, so nothing was written" in out
    assert "IPv4-mapped" in out


def test_legacy_init_restores_the_earlier_config_when_the_written_one_does_not_load(
        monkeypatch, tmp_path, capsys):
    from dgx_monarch.cli import legacy_init
    from dgx_monarch.config import ClusterConfigError

    answers = iter([
        "worker", "192.0.2.2", "1", "",
        "", "", "", "",
        "trusted_fabric", "y",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    dest = tmp_path / "cluster.toml"
    dest.write_text("# the earlier good config\n")
    dest.chmod(0o600)

    def changed_after_the_check(path):
        raise ClusterConfigError(f"{path}: invalid TOML")

    monkeypatch.setattr(legacy_init, "load_cluster_config", changed_after_the_check)
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 1
    assert dest.read_text() == "# the earlier good config\n"
    assert "aborted: the written config did not load (invalid TOML); the earlier state is restored" in (
        capsys.readouterr().out)


def test_legacy_init_refuses_a_contended_config_destination(monkeypatch, tmp_path):
    answers = iter([
        "worker", "192.0.2.2", "1", "",
        "", "", "", "",
        "trusted_fabric",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setenv("HOME", str(tmp_path))
    dest = tmp_path / "cluster.toml"
    from dgx_monarch.cli.setup_config_lock import SetupConfigLock

    with SetupConfigLock(dest):
        assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 1

    assert not dest.exists()


def test_init_names_the_folder_that_keeps_it_from_taking_the_config_lock(monkeypatch, tmp_path, capsys):
    """It said that another config operation was active, which no wait would end."""
    answers = iter(["worker", "192.0.2.2", "1", "", "", "", "", "", "trusted_fabric"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setenv("HOME", str(tmp_path))
    shared = tmp_path / ".local"
    shared.mkdir()
    shared.chmod(0o775)
    dest = tmp_path / "cluster.toml"
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 1
    assert f"{shared} (mode 0775) can be written by its group or others; run chmod go-w {shared}" in capsys.readouterr().out
    assert not dest.exists()


def test_legacy_init_holds_config_lock_through_optional_lifecycle(monkeypatch, tmp_path):
    answers = iter([
        "worker", "192.0.2.2", "1", "",
        "", "", "", "",
        "trusted_fabric", "n", "",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    monkeypatch.setenv("HOME", str(tmp_path))
    dest = tmp_path / "cluster.toml"
    from dgx_monarch.cli.setup_config_lock import (
        SetupConfigLock,
        SetupConfigLockUnavailable,
    )

    def assert_locked(_config):
        with pytest.raises(SetupConfigLockUnavailable):
            with SetupConfigLock(dest):
                pass
        return True

    monkeypatch.setattr(cli.lifecycle, "up", assert_locked)
    assert cli.cmd_init(SimpleNamespace(config=str(dest))) == 0


def test_cmd_up_warns_but_proceeds_on_torchmonarch_pin_mismatch(monkeypatch, capsys):
    host = HostConfig(name="worker", address="tcp://192.0.2.2:26600")
    reported_pin = "unexpected-test-pin"
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric")
    monkeypatch.setattr(cli, "_load_config", lambda _args: config)
    monkeypatch.setattr(cli.lifecycle, "up", lambda _config, sync=True: True)
    monkeypatch.setattr(
        cli.pincheck, "run_on_host",
        lambda *_a, **_k: subprocess.CompletedProcess([], 0, f"{reported_pin}\n", ""))

    rc = main(["up"])

    assert rc == 0  # a pin mismatch must never block the recovery command
    err = capsys.readouterr().err
    assert "worker" in err
    assert reported_pin in err
    assert TORCHMONARCH_PIN in err


def test_cmd_restart_silent_when_every_host_matches_the_pin(monkeypatch, capsys):
    host = HostConfig(name="worker", address="tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric")
    monkeypatch.setattr(cli, "_load_config", lambda _args: config)
    monkeypatch.setattr(cli.lifecycle, "restart", lambda _config, sync=True: True)
    monkeypatch.setattr(
        cli.pincheck, "run_on_host",
        lambda *_a, **_k: subprocess.CompletedProcess([], 0, f"{TORCHMONARCH_PIN}\n", ""))

    rc = main(["restart"])

    assert rc == 0
    assert capsys.readouterr().err == ""


def _run_pin_probe_locally(home: Path):
    """Run the probe script with bash in a scratch home instead of over SSH."""
    import os

    def run(_config, _host, script, timeout):
        env = {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True,
                              text=True, timeout=timeout, check=False)
    return run


def test_pin_probe_reads_the_worker_release_the_way_doctor_does(monkeypatch, capsys, tmp_path):
    """The probe runs Doctor's release selection, then reports the release's version.

    A managed Worker imports its release, so a base interpreter that still has an
    older torchmonarch must not warn while the release carries the pin, and a
    stale release must name the release and only the fix that reaches it.
    """
    from dgx_monarch.cli import pincheck
    from dgx_monarch.cli.doctor_worker_context import worker_context

    host = HostConfig(name="worker", address="tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric",
                           python_bin=sys.executable)
    scripts: list[str] = []
    monkeypatch.setattr(pincheck, "run_on_host", lambda *a, **k: scripts.append(a[2]) or (
        subprocess.CompletedProcess([], 0, f"{TORCHMONARCH_PIN}\n", "")))
    pincheck.warn_on_pin_mismatch(config, TORCHMONARCH_PIN)
    assert worker_context(config, host) in scripts[0]
    assert scripts[0].index(worker_context(config, host)) < scripts[0].index("importlib.metadata")

    # The real script, with only the release selection replaced by a managed
    # release whose metadata differs from the base interpreter's.
    release = tmp_path / "release"
    for version in (TORCHMONARCH_PIN, "0.0.0rc0"):
        dist = release / "torchmonarch-x.dist-info"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: torchmonarch\nVersion: {version}\n")
        monkeypatch.setattr(pincheck, "worker_context", lambda *_a: (
            f'export PYTHONPATH="{release}"\necho dgxm_worker_policy=MANAGED\n'))
        monkeypatch.setattr(pincheck, "run_on_host", _run_pin_probe_locally(tmp_path))
        pincheck.warn_on_pin_mismatch(config, TORCHMONARCH_PIN)
        err = capsys.readouterr().err
        if version == TORCHMONARCH_PIN:
            assert err == ""
            continue
        assert "the managed Worker release on worker carries torchmonarch 0.0.0rc0" in err
        assert "dgxm update" in err and "pip install" not in err


def test_pin_probe_runs_doctors_real_release_selection_on_a_plain_host(monkeypatch, capsys, tmp_path):
    import importlib.metadata

    from dgx_monarch.cli import pincheck

    host = HostConfig(name="worker", address="tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric",
                           python_bin=sys.executable)
    monkeypatch.setattr(pincheck, "run_on_host", _run_pin_probe_locally(tmp_path))
    pincheck.warn_on_pin_mismatch(config, "not-the-installed-pin")
    err = capsys.readouterr().err
    # No release link in this home: the plain path probes the base interpreter.
    installed = importlib.metadata.version("torchmonarch")
    assert f"WARNING: worker has torchmonarch {installed} installed" in err
    assert "pip install --no-deps torchmonarch==not-the-installed-pin" in err


@pytest.mark.parametrize("command", ["up", "restart"])
def test_recovery_commands_refuse_an_unacknowledged_transport_before_the_pin_probe(
    monkeypatch, capsys, command,
):
    """A start the config refuses must refuse before the pin probe, which costs
    each host a locality lookup and each remote host an SSH command."""
    host = HostConfig(name="worker", address="tcp://192.0.2.2:26600")
    monkeypatch.setattr(cli, "_load_config", lambda _args: ClusterConfig(hosts=(host,)))
    touched: list[str] = []
    monkeypatch.setattr(
        cli.pincheck, "run_on_host",
        lambda *_a, **_k: touched.append("pin probe") or subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(cli.lifecycle, command, lambda *_a, **_k: touched.append(command) or True)

    rc = main([command])

    assert rc == 1
    assert touched == []
    captured = capsys.readouterr()
    assert captured.out.startswith("refusing to start the worker service: peer authentication is unavailable")
    assert captured.err == ""


def test_package_version_has_one_source_of_truth():
    repo = Path(__file__).resolve().parents[1]
    data = tomllib.loads((repo / "pyproject.toml").read_text())
    assert __version__ == "1.5.1"
    assert "version" not in data["project"]
    assert data["project"]["dynamic"] == ["version"]
    assert data["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "dgx_monarch.__version__"
    }


@pytest.mark.parametrize("command", ["up", "down", "restart"])
@pytest.mark.parametrize(("outcome", "code"), [(True, 0), (False, 1), (None, 75)])
def test_a_worker_command_exits_75_when_its_outcome_is_unknown(monkeypatch, command, outcome, code):
    """An unconfirmed start or stop is neither a success nor a plain failure, as in `dgxm status`."""
    config = ClusterConfig(hosts=(HostConfig("w1", "tcp://192.0.2.2:26600"),))
    monkeypatch.setattr(cli, "_require_config", lambda _args: config)
    monkeypatch.setattr(cli.lifecycle, "start_preflight", lambda _config: True)
    monkeypatch.setattr(cli.pincheck, "warn_on_pin_mismatch", lambda *_args: None)
    monkeypatch.setattr(cli.lifecycle, command, lambda *_args, **_kwargs: outcome)
    assert getattr(cli, f"cmd_{command}")(SimpleNamespace(no_sync=True)) == code


@pytest.mark.parametrize("said", [True, False], ids=["update-said-its-end", "nothing-said"])
def test_an_interrupted_update_that_said_its_own_end_gets_no_vaguer_line_below_it(monkeypatch, capsys, said):
    from dgx_monarch.cli.update_cancellation import mark_end_said

    interrupt = KeyboardInterrupt()
    if said:
        mark_end_said(interrupt)

    def update(_args):
        print("receipt: /its/path", file=sys.stderr)
        raise interrupt

    monkeypatch.setattr(cli, "cmd_update", update)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    with pytest.raises(KeyboardInterrupt) as raised:
        cli.main(["update", "--verify"])
    assert raised.value is interrupt
    below = capsys.readouterr().err.removeprefix("receipt: /its/path\n")
    assert below == "" if said else below.startswith("\ninterrupted before it finished; ")


def test_ctrl_c_ends_a_command_with_one_line_and_by_the_signal_itself():
    """A command cut short may have left its last step half done: say where to look, and print no stack.

    It ends by SIGINT, not with an exit code of its own: a shell script then
    stops too, and Studio records an outcome it does not know, not a failure.
    """
    from dgx_monarch.studio.operations import exit_state

    child = subprocess.run([sys.executable, "-c", (
        "import os, signal\n"
        "from dgx_monarch.cli import main as cli\n"
        "def restart(_args):\n"
        "    print('stopping one', end='')\n"
        "    os.kill(os.getpid(), signal.SIGINT)\n"
        "cli.cmd_restart = restart\n"
        "raise SystemExit(cli.main(['restart']))\n")], capture_output=True, text=True, timeout=60,
        # A suite in the background of a script hands an ignored Ctrl+C on.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    assert child.returncode == -signal.SIGINT and exit_state(child.returncode) == "unknown"
    assert child.stdout == "stopping one"
    assert child.stderr == ("\ninterrupted before it finished; if it was changing something, its last step may be "
                            "half done, and dgxm status shows which Workers run\n")


@pytest.mark.parametrize(
    ("timeout_s", "polls", "code", "poll_timeouts", "poll_ends", "sleeps"),
    [
        # An empty poll leaves 0.2 s of a 1 s budget: one short sleep and no later request.
        (1, [(0.8, False)], 2, [1.0], [1.0], [0.2]),
        # A success that arrives after the budget does not count.
        (1, [(1.05, True)], 2, [1.0], [1.0], []),
        # The second poll waits only for what is left.
        (5, [(0.4, False), (0.5, True)], 0, [5.0, 1.6], [5.0, 1.6], [3.0]),
        # The last poll still waits for its answer when the budget ends: that is the timeout, not a lost driver.
        (4, [(0.6, False), (0.6, True)], 2, [4.0, 0.4], [4.0, 0.4], [3.0]),
        # A silent driver is noticed after 15 s; a whole answer has all the time that is left at its poll, and no more.
        (60, [(1.0, False), (1.0, True)], 0, [15.0, 15.0], [60.0, 56.0], [3.0]),
    ],
)
def test_a_gate_wait_stays_inside_its_timeout(
    monkeypatch, tmp_path, capsys, timeout_s, polls, code, poll_timeouts, poll_ends, sleeps,
):
    import io
    import json
    import time

    from dgx_monarch.cli import gate_last, loopback_http

    monkeypatch.setattr(gate_last, "latest_entry", lambda _history: ("p", {}))
    monkeypatch.setattr(gate_last, "source_graph", lambda _entry: {})
    monkeypatch.setattr(gate_last, "identity_gate", lambda _graph, _run: ({}, {"1": {}}))
    monkeypatch.setattr(cli, "_find_gate_report", lambda _dir, _run: {"verdict": "PASS"})
    now = [0.0]
    asked: list[float] = []
    ends: list[float] = []
    slept: list[float] = []
    steps = iter(polls)

    def urlopen(target, timeout=None):
        url = getattr(target, "full_url", target)
        body: dict = {"prompt_id": "gate-run"}
        if "/history/" in url:
            asked.append(timeout)
            ends.append(target.ends - now[0])
            cost, done = next(steps)
            if cost > timeout + 0.1:  # as a socket does; the 1.05 s answer above arrives just in time to be read
                now[0] += timeout
                raise TimeoutError("timed out")
            now[0] += cost
            body = {"gate-run": {"status": {"status_str": "success"}}} if done else {}
        return io.BytesIO(json.dumps(body).encode())

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(loopback_http, "urlopen", urlopen)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", sleep)
    args = SimpleNamespace(gate_action="last", host="127.0.0.1:8195", report_dir=str(tmp_path),
                           timeout=timeout_s, apply=False)
    assert cli.cmd_gate(args) == code
    assert asked == pytest.approx(poll_timeouts) and ends == pytest.approx(poll_ends)
    assert slept == pytest.approx(sleeps)
    said = capsys.readouterr()
    assert ("gate timed out" in said.out) is (code == 2) and "could not reach ComfyUI" not in said.err


@contextlib.contextmanager
def _slow_driver(where: str, pieces: int):
    """A ComfyUI on a free loopback port whose answer about the gate's own run comes in ``pieces``, 50 ms apart.

    ``where`` is the part of that answer that is slow, or "cut" for one whose connection ends in the middle.
    Yields its HOST:PORT and the list of the pieces that went out before the reader left.
    """
    sent: list[bytes] = []
    done = json.dumps({"gate-run": {"status": {"status_str": "success"}}}).encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def trickle(self, piece: bytes) -> None:
            while len(sent) < pieces and not select.select([self.connection], [], [], 0.05)[0]:
                self.wfile.write(piece)
                sent.append(piece)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.wfile.write(b'HTTP/1.0 200 OK\r\n\r\n{"prompt_id": "gate-run"}')

        def do_GET(self):
            if self.path.startswith("/api/history?"):
                self.wfile.write(b'HTTP/1.0 200 OK\r\n\r\n{"p": {}}')
                return
            self.wfile.write(b"HTTP/1.0 200 OK\r\nX-Slow: ")
            if where == "headers":
                self.trickle(b"a")
            spaces = pieces if where == "body" else 0
            self.wfile.write(b"\r\nContent-Length: %d\r\n\r\n" % (spaces + len(done)))
            if where == "body":
                self.trickle(b" ")
            self.wfile.write(done[:10] if where == "cut" else done)

        def log_message(self, *_args):
            pass

    class Server(http.server.HTTPServer):
        def handle_error(self, *_args):
            pass  # the reader left before the end

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"127.0.0.1:{server.server_port}", sent
    finally:
        server.shutdown()  # waits for the answer that is still going out
        thread.join()
        server.server_close()


@pytest.mark.parametrize(("where", "pieces", "timeout_s", "code"), [
    # The whole answer would take ten seconds: the command leaves at its own limit.
    ("body", 200, 1, 2), ("headers", 200, 1, 2),
    # A slow answer that ends in time is read to its end.
    ("body", 10, 120, 0), ("headers", 10, 120, 0),
])
def test_a_reply_in_slow_pieces_does_not_outlast_the_gates_timeout(
    monkeypatch, tmp_path, capsys, where, pieces, timeout_s, code,
):
    from dgx_monarch.cli import gate_last

    monkeypatch.setattr(gate_last, "source_graph", lambda _entry: {})
    monkeypatch.setattr(gate_last, "identity_gate", lambda _graph, _run: ({}, {"1": {}}))
    monkeypatch.setattr(cli, "_find_gate_report", lambda _dir, _run: {"verdict": "PASS"})
    with _slow_driver(where, pieces) as (address, sent):
        args = SimpleNamespace(gate_action="last", host=address, report_dir=str(tmp_path),
                               timeout=timeout_s, apply=False)
        assert cli.cmd_gate(args) == code
    said = capsys.readouterr()
    assert ("gate timed out" in said.out) is (code == 2) and said.err == ""
    assert (len(sent) < pieces) is (code == 2)


def test_a_reply_that_is_cut_off_is_one_error_line_and_no_stack(monkeypatch, tmp_path, capsys):
    from dgx_monarch.cli import gate_last

    monkeypatch.setattr(gate_last, "source_graph", lambda _entry: {})
    monkeypatch.setattr(gate_last, "identity_gate", lambda _graph, _run: ({}, {"1": {}}))
    with _slow_driver("cut", 0) as (address, _sent):
        args = SimpleNamespace(gate_action="last", host=address, report_dir=str(tmp_path),
                               timeout=120, apply=False)
        assert cli.cmd_gate(args) == 2
    said = capsys.readouterr().err
    assert said.startswith("gate could not reach ComfyUI, or could not read its response") and said.count("\n") == 1


def test_a_gate_poll_that_fails_before_the_timeout_is_a_connection_fault():
    from dgx_monarch.cli import gate_last

    def refused(_left):
        raise ConnectionRefusedError("refused")

    with pytest.raises(ConnectionRefusedError):
        gate_last.wait_for_run(refused, 60)
