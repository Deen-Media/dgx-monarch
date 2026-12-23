"""Where dgxm asks for a ComfyUI on this box, and what a scan that missed a process says.

Plain ``dgxm update`` promises to refuse while ComfyUI runs, and this list is all it goes by. A ComfyUI
that listens on one address of the box, a psutil with the older method name, or a process this account
may not read must therefore end in the right address or in an unknown, never in "no driver".
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.error
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import comfy_ports, doctor, driver_memory_row, legacy_update, mesh_health_row, probe_certainty
from dgx_monarch.cli import main as cli
from dgx_monarch.cli.update_lock import UpdateLock

ALWAYS = ["127.0.0.1:8188", "127.0.0.1:8191"]
ANY = "0.0.0.0"  # noqa: S104 (what a stand-in socket reports, never bound)


class Denied(Exception):
    """psutil.AccessDenied."""


def comfy(pid, sockets, *flags, method="net_connections", uid=None):
    """A ComfyUI process whose LISTEN sockets are ``(ip, port)`` pairs, or an error to raise on the read.

    One that denies its sockets is another account's, unless ``uid`` says whose it is.
    """
    argv = ["python", "/srv/ComfyUI/main.py", *flags]
    owner = os.geteuid() + isinstance(sockets, Exception) if uid is None else uid

    def read(kind):
        assert kind == "tcp"
        if isinstance(sockets, Exception):
            raise sockets
        return [SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(ip=ip, port=port)) for ip, port in sockets]

    return SimpleNamespace(info={"pid": pid, "cmdline": argv}, cmdline=lambda: argv,
                           uids=lambda: SimpleNamespace(effective=owner), **{method: read})


@pytest.fixture
def running(monkeypatch):
    """Put these processes on the box, and nothing else."""
    def install(*processes, scan=None):
        def process_iter(attrs, ad_value=None):
            if scan is not None:
                raise scan
            for process in processes:
                command = process.info["cmdline"]
                yield SimpleNamespace(**{**vars(process), "info": {
                    **process.info, "cmdline": ad_value if command is None else command}})

        monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
            CONN_LISTEN="LISTEN", Error=Denied, AccessDenied=Denied, process_iter=process_iter))

    return install


@pytest.fixture
def plain_update(monkeypatch, tmp_path):
    """Run plain ``dgxm update`` with only the named addresses confirming; it may touch nothing."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the update went past its driver check")

    monkeypatch.setattr(legacy_update, "UpdateLock",
                        lambda repo: UpdateLock(repo, state_root=tmp_path / "update-locks"))
    monkeypatch.setattr(cli, "_load_config", forbidden)
    monkeypatch.setattr(legacy_update.subprocess, "run", forbidden)

    def run(*drivers, args=()):
        monkeypatch.setattr(comfy_ports, "_confirmed_driver", lambda address: address in drivers)
        return cli.main(["update", *args])

    return run


@pytest.fixture
def serving(monkeypatch):
    """Let the real reads of ComfyUI meet only these drivers, given as address to live Workers; return what was asked.

    ``dirty`` names the ones whose attached mesh no further attach can use."""
    def install(drivers, dirty=()):
        asked = []

        def urlopen(target, timeout):
            address, _, path = getattr(target, "full_url", target).removeprefix("http://").partition("/")
            asked.append((address, path))
            if address not in drivers:
                raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))
            return io.BytesIO(json.dumps({
                "object_info/DGXMonarchInit": {"DGXMonarchInit": {
                    "name": "DGXMonarchInit", "category": "DGX Monarch", "output": ["DGXM_MESH"]}},
                "dgxm/telemetry": {"workers": [{}] * drivers[address],
                                   "mesh": {"state": "dirty" if address in dirty else "ok"}},
                "system_stats": {"system": {
                    "required_frontend_version": "1.45.20", "argv": ["/srv/ComfyUI/main.py"],
                    "comfy_package_versions": [{"name": "comfyui-frontend-package", "installed": "1.45.20"}]}},
            }.get(path, {})).encode())

        monkeypatch.setattr(comfy_ports.loopback_http, "urlopen", urlopen)
        return asked

    return install


@pytest.mark.parametrize(("ip", "address"), [
    ("192.0.2.10", "192.0.2.10:8195"), ("127.0.0.2", "127.0.0.2:8195"),
    ("::1", "[::1]:8195"), ("2001:db8::10", "[2001:db8::10]:8195"),
    ("::", "[::1]:8195"),  # asyncio binds :: for IPv6 alone
])
def test_plain_update_refuses_under_a_driver_that_listens_on_one_other_address(
        running, plain_update, capsys, ip, address):
    running(comfy(4321, [(ip, 8195)], "--listen", ip, "--port", "8195"))
    assert plain_update(address) == 2
    assert f"while ComfyUI is running at {address}" in capsys.readouterr().err


@pytest.mark.parametrize("sockets", [
    [("127.0.0.1", 8195)], [(ANY, 8195)], [(ANY, 8195), ("::", 8195)],
    [("192.0.2.10", 8195), ("127.0.0.1", 8195)],
])
def test_a_driver_that_127_0_0_1_reaches_is_asked_there_once(running, sockets):
    running(comfy(4321, sockets, "--port", "8195"))
    assert dict(comfy_ports.find_comfy_ports()) == {**dict.fromkeys(ALWAYS), "127.0.0.1:8195": 4321}
    assert comfy_ports.driver_candidates() == (*ALWAYS, "127.0.0.1:8195")


@pytest.mark.parametrize("other", ["192.0.2.11", "127.0.0.1", ANY])
@pytest.mark.parametrize("listen", ["192.0.2.11", "127.0.0.1"])
def test_only_the_port_comfyui_serves_is_asked(running, serving, listen, other):
    """A driver with an attached mesh also listens on its client_bind address, and a custom node may open a server.

    Nothing there answers HTTP for ComfyUI, so doctor called a healthy ComfyUI unobserved."""
    address = f"{listen}:8195"
    running(comfy(4321, [(listen, 8195), (other, 45001)], "--listen", listen, "--port=8195"))
    asked = serving({address: 1})
    assert comfy_ports.driver_candidates() == (*ALWAYS, address)
    row = doctor._frontend_skew_row()
    assert (row["status"], row["detail"].partition(": ")[0]) == (doctor._OK, address)
    assert {host for host, _path in asked} == {*ALWAYS, address}


def test_a_process_that_does_not_listen_on_the_port_of_its_flags_is_asked_where_it_does(running):
    running(comfy(4321, [("127.0.0.1", 9000)], "--port", "8195"))
    assert comfy_ports.driver_candidates() == (*ALWAYS, "127.0.0.1:9000")


def test_two_drivers_on_one_port_are_both_asked(running):
    running(comfy(1, [("127.0.0.1", 8188)]), comfy(2, [("192.0.2.10", 8188)], "--listen=192.0.2.10"))
    assert dict(comfy_ports.find_comfy_ports()) == {
        "127.0.0.1:8188": 1, "192.0.2.10:8188": 2, "127.0.0.1:8191": None}


def test_the_older_psutil_method_name_finds_a_custom_port(running, plain_update, monkeypatch):
    """psutil before 6.0 has Process.connections and no net_connections."""
    process = comfy(4321, [("127.0.0.1", 8195)], "--port", "8195", method="connections")
    running(process)
    assert plain_update("127.0.0.1:8195") == 2
    assert comfy_ports.find_comfy_ports()["127.0.0.1:8195"] == 4321
    monkeypatch.setattr(sys.modules["psutil"], "Process", lambda _pid: process, raising=False)
    assert comfy_ports.process_listens_on(4321, 8195) is True


@pytest.mark.parametrize(("flags", "address"), [
    ((), "127.0.0.1:8188"),
    (("--port", "8195"), "127.0.0.1:8195"),
    (("--listen", "--port", "8195"), "127.0.0.1:8195"),
    (("--listen", "192.0.2.10", "--port=8195"), "192.0.2.10:8195"),
    (("--listen=192.0.2.10,::1", "--port", "8195"), "192.0.2.10:8195"),
])
def test_another_accounts_comfyui_is_asked_where_its_flags_say(running, plain_update, flags, address):
    """Its sockets may not be read; its command line can."""
    running(comfy(4321, Denied(), *flags))
    assert plain_update(address) == 2
    assert comfy_ports.find_comfy_ports()[address] == 4321


THEIRS = comfy(77, Denied(), "--port", "8189")


@pytest.mark.parametrize(("processes", "drivers", "chosen"), [
    ([comfy(1, [("127.0.0.1", 8195)], "--port", "8195"), THEIRS], {8195: 1, 8189: 1}, 8195),
    ([comfy(1, [("127.0.0.1", 8188)]), THEIRS], {8188: 0, 8189: 1}, 8188),  # mine has no mesh yet
    ([THEIRS], {8189: 1}, 8188),  # mine is stopped: the default, where nothing answers
    # Theirs on a port that is always asked comes after mine, and is still found, as a container's ComfyUI is.
    ([comfy(1, [("127.0.0.1", 8195)], "--port", "8195"), comfy(77, Denied())], {8195: 0, 8188: 1}, 8195),
    ([comfy(77, Denied(), "--port", "8191")], {8191: 0}, 8191),
    # My own process may deny its sockets too, and one address can be named by both.
    ([comfy(1, Denied(), "--port", "8195", uid=os.geteuid())], {8195: 0}, 8195),
    ([comfy(1, [("127.0.0.1", 8189)], "--port", "8189"), THEIRS], {8189: 0}, 8189),
], ids=["both live", "mine idle", "mine stopped", "theirs on 8188", "a container on 8191", "mine denied", "one address"])
def test_gate_takes_the_driver_of_this_account(running, serving, processes, drivers, chosen):
    running(*processes)
    asked = serving({f"127.0.0.1:{port}": workers for port, workers in drivers.items()})
    assert cli.main(["gate"]) == 2  # an empty history, or no answer: it stops before it posts
    assert [address for address, path in asked if path.startswith("history")] == [f"127.0.0.1:{chosen}"]
    assert chosen == 8189 or not [path for address, path in asked if address == "127.0.0.1:8189"]


@pytest.mark.parametrize("command", ["gate", "top"])
def test_the_help_gives_the_order_a_driver_is_chosen_in(capsys, command):
    with pytest.raises(SystemExit):
        cli.main([command, "--help"])
    assert "a local driver, your account's first, then one with a live mesh; else" in " ".join(
        capsys.readouterr().out.split())


def test_another_accounts_driver_is_still_gated_by_name_and_still_stops_an_update(running, serving, plain_update):
    running(comfy(1, [("127.0.0.1", 8195)], "--port", "8195"), THEIRS)
    asked = serving({"127.0.0.1:8195": 1, "127.0.0.1:8189": 1})
    assert cli.main(["gate", "--host", "127.0.0.1:8189"]) == 2
    assert asked == [("127.0.0.1:8189", "history?max_items=1")]
    assert plain_update("127.0.0.1:8189") == 2


@pytest.mark.parametrize(("theirs", "read"), [
    (THEIRS, False),
    (comfy(77, Denied(), "--port", "8191"), True),  # always asked, where a ComfyUI in a container can be
], ids=["custom port", "8191"])
def test_status_and_doctor_judge_the_drivers_of_this_account(running, serving, theirs, read):
    """Another account's dirty mesh failed `dgxm status` and doctor here, and nothing this account can do clears it."""
    running(comfy(1, [("127.0.0.1", 8195)], "--port", "8195"), theirs)
    address = f"127.0.0.1:{8191 if read else 8189}"
    asked = serving({"127.0.0.1:8195": 1, address: 1}, dirty={address})
    line = mesh_health_row.status_line(mesh_health_row.fetch_mesh_block())
    assert line.startswith("DIRTY" if read else "ok"), line
    assert doctor._mesh_health_row()["status"] == (doctor._FAIL if read else doctor._OK)
    assert doctor._frontend_skew_row()["status"] == doctor._OK
    answers = driver_memory_row.fetch(comfy_ports.driver_candidates())
    assert [driver for driver, _answer in answers] == [*([address] if read else []), "127.0.0.1:8195"]
    assert {host for host, _path in asked} == {*ALWAYS, "127.0.0.1:8195"}


def test_the_pid_of_an_address_is_the_one_that_was_seen_to_listen_there(running):
    mine = comfy(1, [("127.0.0.1", 8189)], "--port", "8189")
    for processes in ([mine, THEIRS], [THEIRS, mine]):
        running(*processes)
        assert comfy_ports.find_comfy_ports()["127.0.0.1:8189"] == 1


UNREADABLE = SimpleNamespace(info={"pid": 77, "cmdline": None}, cmdline=lambda: (_ for _ in ()).throw(Denied()))


@pytest.mark.parametrize("box", [
    lambda running, monkeypatch: running(scan=RuntimeError("proc is not mounted")),
    lambda running, monkeypatch: monkeypatch.setitem(sys.modules, "psutil", None),  # import psutil fails
    lambda running, monkeypatch: running(UNREADABLE, comfy(4321, [("127.0.0.1", 8195)], "--port", "8195")),
], ids=["scan failed", "no psutil", "a command line was denied"])
def test_a_scan_that_may_have_missed_a_comfyui_never_proves_there_is_none(
        running, plain_update, monkeypatch, capsys, box):
    box(running, monkeypatch)
    assert plain_update() == probe_certainty.UNKNOWN_EXIT
    said = capsys.readouterr().err
    assert "note: " in said and "--host" in said and "activity_unknown" in said
    # A driver that answers is still named, whatever the scan missed.
    assert plain_update("127.0.0.1:8188") == 2
    # The way on: the operator names the address the scan could not find.
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(args=("--host", "127.0.0.1:8195"))
    addresses = comfy_ports.find_comfy_ports()
    assert set(ALWAYS) <= set(addresses) and comfy_ports.scan_gap(addresses)


def test_a_full_scan_leaves_no_gap(running):
    """A process that ended during the scan, or a zombie, is no gap."""
    class NoSuchProcess(Exception):
        pass

    def gone():
        raise NoSuchProcess

    running(SimpleNamespace(info={"pid": 5, "cmdline": None}, cmdline=gone))
    sys.modules["psutil"].NoSuchProcess = NoSuchProcess
    assert comfy_ports.scan_gap(comfy_ports.find_comfy_ports()) == ""


def test_doctor_reads_the_served_frontend_at_the_drivers_own_address(monkeypatch):
    """And a scan with a gap is unobserved there, not "no running ComfyUI found"."""
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        if "192.0.2.10" not in url:
            raise ConnectionRefusedError
        return io.BytesIO(json.dumps({"system": {
            "required_frontend_version": "1.45.20", "argv": ["main.py"], "comfy_package_versions": [
                {"name": "comfyui-frontend-package", "installed": "1.48.0"}]}}).encode())

    monkeypatch.setattr(doctor.loopback_http, "urlopen", urlopen)
    monkeypatch.setattr(doctor, "_starting_comfy_processes", tuple)
    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: comfy_ports.ComfyAddresses(
        {"127.0.0.1:8188": None, "192.0.2.10:8195": 4321}))
    row = doctor._frontend_skew_row()
    assert row["status"] == doctor._FAIL and row["detail"].startswith("192.0.2.10:8195: serving frontend 1.48.0")
    assert asked == ["http://127.0.0.1:8188/system_stats", "http://192.0.2.10:8195/system_stats"]

    missed = comfy_ports.ComfyAddresses({"127.0.0.1:8188": None})
    missed.gap = "the process list could not be read (ImportError)"
    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: missed)
    row = doctor._frontend_skew_row()
    assert row["status"] == doctor._WARN and probe_certainty.unobserved(row)
    assert missed.gap in row["detail"]
