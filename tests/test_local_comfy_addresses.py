"""Where dgxm asks for a ComfyUI on this box, and what a scan that missed a process says.

Plain ``dgxm update`` promises to refuse while ComfyUI runs, and this list is all it goes by. A ComfyUI
that listens on one address of the box, a psutil with the older method name, a process this account
may not read, or one that runs and does not answer yet must therefore end in the right address or in an
unknown, never in "no driver".
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import urllib.error
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import (
    comfy_ports,
    comfy_processes,
    doctor,
    driver_memory_row,
    legacy_update,
    mesh_health_row,
    probe_certainty,
    setup_services_platform,
    update_activity,
)
from dgx_monarch.cli import main as cli
from dgx_monarch.cli.update_lock import UpdateLock

ALWAYS = ["127.0.0.1:8188", "127.0.0.1:8191"]
ANY = "0.0.0.0"  # noqa: S104 (what a stand-in socket reports, never bound)


class Denied(Exception):
    """psutil.AccessDenied."""


class Gone(Denied):
    """psutil.NoSuchProcess."""


def comfy(pid, sockets, *flags, method="net_connections", uid=None, argv=("python", "/srv/ComfyUI/main.py"),
          cwd="/", parents=()):
    """A ComfyUI process whose LISTEN sockets are ``(ip, port)`` pairs, or an error to raise on the read.

    One that denies its sockets is another account's, unless ``uid`` says whose it is. So is its folder.
    """
    argv = [*argv, *flags]
    owner = os.geteuid() + isinstance(sockets, Exception) if uid is None else uid

    def read(kind):
        assert kind == "tcp"
        if isinstance(sockets, Exception):
            raise sockets
        return [SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(ip=ip, port=port)) for ip, port in sockets]

    def folder():
        if isinstance(sockets, Exception):
            raise sockets
        return str(cwd)

    return SimpleNamespace(pid=pid, info={"pid": pid, "cmdline": argv}, cmdline=lambda: argv, cwd=folder,
                           parents=lambda: list(parents), children=lambda recursive: [],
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
            CONN_LISTEN="LISTEN", Error=Denied, AccessDenied=Denied, NoSuchProcess=Gone, process_iter=process_iter,
            Process=lambda pid: next(process for process in processes if process.info["pid"] == pid)))

    return install


@pytest.fixture
def plain_update(monkeypatch, tmp_path):
    """Run plain ``dgxm update`` with only the named addresses confirming; it may touch nothing.

    ``without_pack`` names those where a server without this pack answers. Every other one refuses the connection."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the update went past its driver check")

    monkeypatch.setattr(legacy_update, "UpdateLock",
                        lambda repo: UpdateLock(repo, state_root=tmp_path / "update-locks"))
    monkeypatch.setattr(cli, "_load_config", forbidden)
    monkeypatch.setattr(legacy_update.subprocess, "run", forbidden)

    def run(*drivers, args=(), without_pack=()):
        monkeypatch.setattr(comfy_ports, "_confirmed_driver", lambda address, refused=False: (
            address in drivers or (False if address in without_pack else refused)))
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
                "api/object_info/DGXMonarchInit": {"DGXMonarchInit": {
                    "name": "DGXMonarchInit", "category": "DGX Monarch", "output": ["DGXM_MESH"]}},
                "api/dgxm/telemetry": {"workers": [{}] * drivers[address],
                                       "mesh": {"state": "dirty" if address in dirty else "ok"}},
                "api/system_stats": {"system": {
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


def test_a_process_that_does_not_listen_on_the_port_of_its_flags_is_asked_where_it_does(
        running, plain_update, checkout):
    """And at that port, where ComfyUI comes up: a custom node can open a server of its own before that."""
    running(comfy(4321, [("127.0.0.1", 9000)], "--port", "8195", cwd=checkout))
    assert comfy_ports.driver_candidates() == (*ALWAYS, "127.0.0.1:8195", "127.0.0.1:9000")
    assert plain_update(without_pack=("127.0.0.1:9000",)) == probe_certainty.UNKNOWN_EXIT


def test_two_drivers_on_one_port_are_both_asked(running):
    running(comfy(1, [("127.0.0.1", 8188)]), comfy(2, [("192.0.2.10", 8188)], "--listen=192.0.2.10"))
    assert dict(comfy_ports.find_comfy_ports()) == {
        "127.0.0.1:8188": 1, "192.0.2.10:8188": 2, "127.0.0.1:8191": None}


def test_the_older_psutil_method_name_finds_a_custom_port(running, plain_update):
    """psutil before 6.0 has Process.connections and no net_connections."""
    running(comfy(4321, [("127.0.0.1", 8195)], "--port", "8195", method="connections"))
    assert plain_update("127.0.0.1:8195") == 2
    assert comfy_ports.find_comfy_ports()["127.0.0.1:8195"] == 4321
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


ANOTHER = os.geteuid() + 1
THEIRS = comfy(77, Denied(), "--port", "8189")
# The same for root, which may read the sockets of every account.
READ = comfy(77, [("127.0.0.1", 8189)], "--port", "8189", uid=ANOTHER)


def mine_on(port, uid=None):
    return comfy(1, [("127.0.0.1", port)], "--port", str(port), uid=uid)


def nobody_knows():
    raise Denied


def contained(uid):
    """A ComfyUI in a container: neither its open port nor its folder shows from here."""
    return SimpleNamespace(**{**vars(comfy(77, [], "--port", "8189", uid=uid)), "cwd": nobody_knows})


def account(real, effective):
    """A process whose real and effective account differ, as after a change of one of them."""
    return SimpleNamespace(**{**vars(READ), "uids": lambda: SimpleNamespace(real=real, effective=effective)})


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
    # Whose process it is decides, and not whether its sockets can be read.
    ([mine_on(8195), READ], {8195: 0, 8189: 1}, 8195),
    ([mine_on(8195), READ], {8195: 0, 8189: 0}, 8195),
    ([mine_on(8195), comfy(77, [("127.0.0.1", 8188)], uid=ANOTHER)], {8195: 0, 8188: 1}, 8195),
    ([READ], {8189: 1}, 8189),
    ([mine_on(8195), READ], {8189: 0}, 8189),
    # The effective account counts, and one that cannot be read is not shown to be mine.
    ([mine_on(8195), account(os.geteuid(), ANOTHER)], {8195: 0, 8189: 1}, 8195),
    ([mine_on(8195), account(ANOTHER, os.geteuid())], {8195: 0, 8189: 1}, 8189),
    ([mine_on(8195), SimpleNamespace(**{**vars(READ), "uids": nobody_knows})], {8195: 0, 8189: 1}, 8195),
    ([SimpleNamespace(**{**vars(READ), "uids": nobody_knows})], {8189: 1}, 8189),
    # In a container: its own network shows no open port here, and its root is this account only for root itself.
    ([mine_on(8195), contained(ANOTHER)], {8195: 0, 8189: 1}, 8195),
    ([mine_on(8195), contained(os.geteuid())], {8195: 0, 8189: 1}, 8189),
    # The one seen to serve an address owns it, whoever else is set to it or has its number open elsewhere.
    ([mine_on(8195), READ, SimpleNamespace(**{**vars(contained(None)), "pid": 2, "info": {
        **contained(None).info, "pid": 2}})], {8195: 0, 8189: 1}, 8195),
    ([mine_on(8189), mine_on(8191), comfy(77, [("192.0.2.9", 8189)], "--port", "9000", uid=ANOTHER)],
     {8189: 1, 8191: 0}, 8189),
    # A launcher of mine that waits for the other account's ComfyUI, as sudo -u does, serves nothing itself.
    ([mine_on(8195), contained(ANOTHER),
      comfy(2, [], "--port", "8189", argv=("sudo", "-u", "them", "python", "/srv/ComfyUI/main.py"))],
     {8195: 0, 8189: 1}, 8195),
], ids=["both live", "mine idle", "mine stopped", "theirs on 8188", "a container on 8191", "mine denied", "one address",
        "read, theirs live", "read, both idle", "read on 8188", "read, alone", "read, mine silent",
        "now another account", "now this account", "account unknown", "account unknown, alone",
        "a container of another account", "a container of this account", "mine set to their address",
        "their other port has my number", "my launcher"])
def test_gate_takes_the_driver_of_this_account(running, serving, processes, drivers, chosen):
    running(*processes)
    asked = serving({f"127.0.0.1:{port}": workers for port, workers in drivers.items()})
    assert cli.main(["gate"]) == 2  # an empty history, or no answer: it stops before it posts
    assert [address for address, path in asked if path.startswith("api/history")] == [f"127.0.0.1:{chosen}"]
    unread = any(process is THEIRS for process in processes)
    assert chosen == 8189 or not unread or not [path for address, path in asked if address == "127.0.0.1:8189"]


def gated(running, serving, processes, drivers):
    """The port of the driver that ``dgxm gate`` takes, with these ports answering, each with its live Workers."""
    running(*processes)
    asked = serving({f"127.0.0.1:{port}": workers for port, workers in drivers.items()})
    assert cli.main(["gate"]) == 2
    return [int(address.rpartition(":")[2]) for address, path in asked if path.startswith("api/history")]


@pytest.mark.parametrize("make", [
    lambda pid, uid: comfy(pid, [("127.0.0.1", 8189)], "--port", "8189", uid=uid),
    lambda pid, uid: comfy(pid, [("127.0.0.1", 8189)], "--port", "9000", uid=uid),
    lambda pid, uid: SimpleNamespace(**{**vars(contained(uid)), "pid": pid, "info": {**contained(uid).info, "pid": pid}}),
], ids=["served", "another open port", "in a container"])
@pytest.mark.parametrize("owners", [(os.geteuid(), ANOTHER), (ANOTHER, os.geteuid())], ids=["mine first", "theirs first"])
def test_an_address_that_two_accounts_name_is_mine_in_either_order(running, serving, make, owners):
    named = [make(pid, uid) for pid, uid in enumerate(owners, 2)]
    assert gated(running, serving, [mine_on(8195), *named], {8195: 0, 8189: 1}) == [8189]


PLAIN = ("python", "main.py")
IN_APP = ("python", "/app/main.py")


@pytest.mark.parametrize(("argv", "flags", "port"), [
    (PLAIN, (), 8188), (PLAIN, ("--lowvram",), 8188), (IN_APP, (), 8188), (IN_APP, ("--listen", ANY), 8188),
    (IN_APP, ("--port", "8191"), 8191),
    # One that a debugger starts: its command line names ComfyUI, but it does not show as ComfyUI itself.
    (("python", "-m", "pdb", "/srv/ComfyUI/main.py"), ("--port", "8191"), 8191),
])
def test_another_accounts_comfyui_that_shows_a_command_line_alone_comes_after_mine(running, serving, argv, flags, port):
    theirs = comfy(77, Denied(), *flags, argv=argv)
    assert gated(running, serving, [mine_on(8195), theirs], {8195: 0, port: 1}) == [8195]
    assert gated(running, serving, [theirs], {port: 0}) == [port]
    if argv in (PLAIN, IN_APP):  # it names no ComfyUI, so it sets the order alone
        found = comfy_ports.find_comfy_ports()
        assert found[f"127.0.0.1:{port}"] is None and not found.others
    assert gated(running, serving, [mine_on(8195), mine_on(port), theirs], {8195: 0, port: 1}) == [port]


@pytest.mark.parametrize("order", [1, -1], ids=["mine first", "theirs first"])
def test_a_container_of_mine_keeps_its_address_beside_such_a_command_line(running, serving, order):
    mine = SimpleNamespace(**{**vars(comfy(2, [])), "cwd": nobody_knows})
    there = [mine, comfy(77, Denied(), argv=PLAIN)][::order]
    assert gated(running, serving, [mine_on(8195), *there], {8195: 0, 8188: 1}) == [8188]


@pytest.mark.parametrize("beside", [
    comfy(77, Denied(), "--port", "9000", argv=IN_APP),
    comfy(77, Denied(), "--port", "0", argv=IN_APP),
    comfy(77, Denied(), "--listen", "192.0.2.10", argv=IN_APP),
    comfy(77, Denied(), argv=("vim", "main.py")),
    comfy(77, Denied(), argv=PLAIN, uid=os.geteuid()),
    comfy(77, [], argv=PLAIN, uid=ANOTHER),  # its folder can be read, and holds no ComfyUI
], ids=["another port", "any free port", "another address", "an editor", "mine", "another program"])
def test_a_process_that_is_not_the_one_on_8188_leaves_it_mine(running, serving, beside):
    """No process shows for the driver on 8188, as for one in a container of mine."""
    assert gated(running, serving, [mine_on(8195), beside], {8195: 0, 8188: 1}) == [8188]
    found = comfy_ports.find_comfy_ports()
    assert found.foreign <= set(found)


def ending(process, reads):
    """The same process, which ends after that many reads of its account and its sockets."""
    left = [reads]

    def alive(read):
        def answer(*args, **kwargs):
            left[0] -= 1
            if left[0] < 0:
                raise Gone
            return read(*args, **kwargs)
        return answer

    return SimpleNamespace(**{**vars(process), "uids": alive(process.uids),
                              "net_connections": alive(process.net_connections)})


@pytest.mark.parametrize("reads", [0, 1, 2])
@pytest.mark.parametrize(("argv", "port"), [(("python", "/srv/ComfyUI/main.py"), 8195), (PLAIN, 8188)])
def test_a_process_of_mine_that_ends_during_the_scan_makes_no_address_foreign(running, serving, reads, argv, port):
    """A helper that ComfyUI forked has its command line and its open port. A plain one names no ComfyUI."""
    flags = () if port == 8188 else ("--port", str(port))
    served = [mine_on(8195)]

    def helper():
        return ending(comfy(2, [("127.0.0.1", port)], *flags, argv=argv, parents=served), reads)

    running(helper())
    assert not comfy_ports.find_comfy_ports().foreign
    other = 8188 if port == 8195 else 8195
    theirs = [comfy(77, Denied())] if other == 8188 else []
    assert gated(running, serving, [*served, helper(), *theirs], {port: int(port == 8188), other: int(other == 8188)}) == [port]


@pytest.mark.parametrize("theirs", [READ, contained(ANOTHER)], ids=["served", "in a container"])
def test_status_and_doctor_still_see_a_driver_of_another_account_that_can_be_read(running, serving, theirs):
    """`sudo dgxm status` and doctor show the user's driver on a custom port. Only the order of gate and top looks at
    the account."""
    running(mine_on(8195), theirs)
    asked = serving({"127.0.0.1:8195": 0, "127.0.0.1:8189": 1}, dirty={"127.0.0.1:8189"})
    assert comfy_ports.driver_candidates() == ("127.0.0.1:8188", "127.0.0.1:8189", "127.0.0.1:8191", "127.0.0.1:8195")
    assert mesh_health_row.status_line(mesh_health_row.fetch_mesh_block()).startswith("DIRTY")
    assert doctor._mesh_health_row()["status"] == doctor._FAIL
    assert "127.0.0.1:8189" in {host for host, path in asked if path == "api/dgxm/telemetry"}
    doctor._frontend_skew_row()
    assert ("127.0.0.1:8189", "api/system_stats") in asked


@pytest.mark.parametrize("make", [
    lambda uid: [mine_on(8189, uid)],
    lambda uid: [contained(uid)],
    lambda uid: [mine_on(8195), mine_on(8189, uid)],
    lambda uid: [comfy(1, [("127.0.0.1", 9000)], "--port", "8195", uid=uid)],
    lambda uid: [comfy(1, [("192.0.2.10", 8195)], "--listen", "192.0.2.10", "--port", "8195", uid=uid)],
    lambda uid: [SimpleNamespace(**{**vars(comfy(1, [], "--port", "0", uid=uid)), "cwd": nobody_knows})],
], ids=["served", "in a container", "beside mine", "another port", "another address", "any free port"])
def test_the_account_of_a_process_that_can_be_read_changes_the_order_alone(running, plain_update, make):
    """What an update and guided setup go by stays: the addresses, the gap, the claimed ones, and each answer."""
    def updated(*drivers, **answers):
        try:
            return plain_update(*drivers, **answers)
        except AssertionError as past:
            return str(past)

    seen = []
    for uid in (os.geteuid(), ANOTHER):
        running(*make(uid))
        found = comfy_ports.find_comfy_ports()
        plain = [updated("127.0.0.1:8189"), updated(), updated(without_pack=tuple(found))]
        verified = update_activity.activity_snapshot(None, 0, comfy_ports, comfy_ports.comfy_candidate_count)
        setup = setup_services_platform.SystemSetupServiceOps.activity_snapshot(SimpleNamespace(_activity_probe=None))
        seen.append((dict(found), found.gap, found.claimed, found.others, comfy_ports.driver_candidates(found), plain,
                     verified.blockers(), setup.verdict()))
    assert seen[0] == seen[1] and not seen[0][3]


@pytest.mark.parametrize("command", ["gate", "top", "diagnostics"])
def test_the_help_gives_the_order_a_driver_is_chosen_in(capsys, command):
    with pytest.raises(SystemExit):
        cli.main([command, "--help"])
    assert "a local driver, your account's first, then one with a live mesh; else" in " ".join(
        capsys.readouterr().out.split())


def test_another_accounts_driver_is_still_gated_by_name_and_still_stops_an_update(running, serving, plain_update):
    running(comfy(1, [("127.0.0.1", 8195)], "--port", "8195"), THEIRS)
    asked = serving({"127.0.0.1:8195": 1, "127.0.0.1:8189": 1})
    assert cli.main(["gate", "--host", "127.0.0.1:8189"]) == 2
    assert asked == [("127.0.0.1:8189", "api/history?max_items=200")]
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
        plain_update(args=("--host", "127.0.0.1:8195"), without_pack=("127.0.0.1:8195",))
    addresses = comfy_ports.find_comfy_ports()
    assert set(ALWAYS) <= set(addresses) and comfy_ports.scan_gap(addresses)


@pytest.mark.parametrize(("processes", "stopping_helps"), [
    ([UNREADABLE], False),
    ([comfy(76, Denied(), "--listen", ANY), comfy(77, Denied(), "--listen", ANY)], True),
    ([comfy(4321, Denied(), "--port", "0")], True),
], ids=["a command line was denied", "two at one address", "any free port"])
def test_the_advice_of_the_note_works_whether_comfyui_runs_or_not(
        running, plain_update, capsys, processes, stopping_helps):
    """To stop ComfyUI is no way on for a scan that still cannot read a process, and --host is one while it runs."""
    running(*processes)
    host = ("--host", "127.0.0.1:8195")
    without_pack = ("127.0.0.1:8188", "127.0.0.1:8195")
    assert plain_update(without_pack=without_pack) == probe_certainty.UNKNOWN_EXIT
    note = next(line for line in capsys.readouterr().err.splitlines() if line.startswith("note: "))
    assert note.endswith(" Run this again with --host and the address it uses, whether it runs or is stopped")
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(args=host, without_pack=without_pack)
    assert plain_update("127.0.0.1:8195", args=host, without_pack=without_pack) == 2
    # Stopped, as far as the scan can tell: every process that it can read is gone.
    running(*(process for process in processes if process is UNREADABLE))
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(args=host)
    if stopping_helps:
        with pytest.raises(AssertionError, match="went past its driver check"):
            plain_update()
    else:
        assert plain_update() == probe_certainty.UNKNOWN_EXIT


def test_a_full_scan_leaves_no_gap(running):
    """A process that ended during the scan, or a zombie, is no gap."""
    class NoSuchProcess(Exception):
        pass

    def gone():
        raise NoSuchProcess

    running(SimpleNamespace(info={"pid": 5, "cmdline": None}, cmdline=gone), comfy(6, NoSuchProcess(), "--port", "8195"))
    sys.modules["psutil"].NoSuchProcess = NoSuchProcess
    found = comfy_ports.find_comfy_ports()
    assert comfy_ports.scan_gap(found) == "" and dict(found) == dict.fromkeys(ALWAYS) and not found.claimed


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
    assert asked == ["http://127.0.0.1:8188/api/system_stats", "http://192.0.2.10:8195/api/system_stats"]

    missed = comfy_ports.ComfyAddresses({"127.0.0.1:8188": None})
    missed.gap = "the process list could not be read (ImportError)"
    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: missed)
    row = doctor._frontend_skew_row()
    assert row["status"] == doctor._WARN and probe_certainty.unobserved(row)
    assert missed.gap in row["detail"]


@pytest.fixture
def checkout(tmp_path):
    folder = tmp_path / "checkout"
    (folder / "comfy").mkdir(parents=True)
    (folder / "nodes.py").write_text("", encoding="utf-8")
    return folder


BARE = ("python", "main.py")
TOOK_ANY_PORT = "ComfyUI (pid 4321) takes any free port, and the one it serves on is not known"


@pytest.mark.parametrize(("argv", "flags", "address"), [
    (("python", "/srv/ComfyUI/main.py"), ("--port", "8195"), "127.0.0.1:8195"),
    (("python", "/srv/ComfyUI/main.py"), ("--listen", "192.0.2.10", "--po=8195"), "192.0.2.10:8195"),
    (BARE, (), "127.0.0.1:8188"),
    (BARE, ("--listen",), "127.0.0.1:8188"),
    (("/venv/bin/python3", "-u", "./main.py"), ("--port", "8195"), "127.0.0.1:8195"),
])
def test_an_update_refuses_while_comfyui_is_starting(running, plain_update, capsys, checkout, argv, flags, address):
    """It has no open port yet, and the restarted Workers would meet a driver with the old modules."""
    running(comfy(4321, [], *flags, argv=argv, cwd=checkout))
    assert plain_update() == probe_certainty.UNKNOWN_EXIT
    said = capsys.readouterr().err
    assert "activity_unknown" in said and "still starting" in said
    # A port named by hand says nothing about this one.
    assert plain_update(args=("--host", "127.0.0.1:9000")) == probe_certainty.UNKNOWN_EXIT
    # Nobody listens there, so no pid is given, and every command asks there.
    assert comfy_ports.find_comfy_ports()[address] is None and address in comfy_ports.driver_candidates()
    # The verified update and guided setup judge the same scan, and count the processes whose path names ComfyUI.
    counted = comfy_ports.comfy_candidate_count()
    assert counted == ("ComfyUI" in argv[1])
    verified = update_activity.activity_snapshot(None, 0, comfy_ports, comfy_ports.comfy_candidate_count)
    assert verified.blockers() == (("comfy_running",) if counted else ("activity_unknown",))
    setup = setup_services_platform.SystemSetupServiceOps.activity_snapshot(SimpleNamespace(_activity_probe=None))
    assert setup.verdict().name == ("FAILED" if counted else "UNKNOWN")
    assert plain_update(address) == 2  # it came up between the scan and the question


@pytest.mark.parametrize(("argv", "flags"), [
    (("python", "/app/ComfyUI/main.py"), ("--listen", ANY)),
    (("python3", "./main.py"), ("--listen", ANY)),
    (BARE, ("--listen", ANY, "--port", "8188")),
])
def test_an_update_refuses_under_a_container_that_publishes_another_port(running, plain_update, argv, flags):
    """The port of its flags is the one inside. From here a connection there is refused."""
    running(comfy(77, Denied(), *flags, argv=argv))
    assert plain_update() == probe_certainty.UNKNOWN_EXIT
    # The published port, named by hand, settles it when the driver is there.
    assert plain_update("127.0.0.1:8288", args=("--host", "127.0.0.1:8288")) == 2
    # Published under the same number, it answers like any other.
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(without_pack=("127.0.0.1:8188",))


@pytest.mark.parametrize("process", [
    comfy(5, [], argv=("vim", "/srv/ComfyUI/main.py")),
    comfy(5, Denied(), argv=("vim", "/srv/ComfyUI/main.py")),
    comfy(5, [], argv=("uv", "run", "python", "/srv/ComfyUI/main.py")),
    comfy(5, [], "--port", "29500", argv=BARE),
    comfy(5, Denied(), argv=BARE),
    comfy(5, Denied(), "--port", "8000", argv=("python", "/app/main.py")),
    # The folder decides where it can be read, whatever word the command line holds.
    comfy(5, [], argv=("python", "/srv/comfy-bot/main.py")),
    comfy(5, [("127.0.0.1", 8000)], argv=("python", "/srv/comfy-bot/main.py")),
    comfy(5, [], argv=("/srv/venvs/comfy/bin/python", "main.py")),
    comfy(5, [], "--port", "0", argv=("python", "/srv/comfy-bot/main.py")),
    # ComfyUI refuses these flags, which fit --preview-method and --lowvram as well.
    comfy(5, Denied(), "--p", "4", argv=BARE),
    comfy(5, Denied(), "--l", "3", argv=BARE),
    comfy(5, Denied(), "--port", "not-a-port"),
], ids=["editor", "their editor", "launcher", "other program", "their other program", "their other path",
        "comfy in the path", "comfy in the path, serving", "comfy in the environment", "comfy in the path, any port",
        "their --p", "their --l", "bad port"])
def test_a_process_that_is_not_comfyui_itself_holds_no_update_back(running, plain_update, process):
    running(process)
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update()


def test_an_update_goes_on_beside_a_comfyui_that_answers_without_the_pack(running, plain_update, checkout):
    """Neither the one that serves nor a helper it forked, which has the same command line, is unknown."""
    def process(pid, sockets, port, *parents):
        return comfy(pid, sockets, "--port", port, cwd=checkout, parents=parents)

    server, theirs = process(1, [("127.0.0.1", 8195)], "8195"), process(4, Denied(), "8196")
    anywhere = process(7, [("127.0.0.1", 40001)], "0")
    running(server, process(2, [], "8195", server), process(3, [("127.0.0.1", 9000)], "8195", server),
            theirs, process(5, Denied(), "8196", theirs), process(6, Denied(), "8196", theirs),
            anywhere, process(8, [], "0", anywhere))
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(without_pack=("127.0.0.1:8195", "127.0.0.1:8196"))
    assert plain_update("127.0.0.1:40001") == 2


@pytest.mark.parametrize("container", [True, False])
def test_a_second_comfyui_set_to_a_port_that_is_taken_is_unknown(running, plain_update, capsys, checkout, container):
    """The answer there is the first one's. A container is often published elsewhere because its port was taken."""
    second = comfy(77, Denied(), "--listen", ANY) if container else comfy(2, [], cwd=checkout)
    running(comfy(1, [("127.0.0.1", 8188)]), second)
    assert plain_update(without_pack=("127.0.0.1:8188",)) == probe_certainty.UNKNOWN_EXIT
    pid = second.info["pid"]
    assert f"ComfyUI (pid {pid}) is set to 127.0.0.1:8188, where another ComfyUI listens" in capsys.readouterr().err
    assert plain_update("127.0.0.1:8288", args=("--host", "127.0.0.1:8288")) == 2


@pytest.mark.parametrize("flags", [("--listen", ANY), ()], ids=["container", "another account"])
def test_two_comfyui_set_to_one_address_are_unknown_when_neither_is_seen_there(running, plain_update, capsys, flags):
    """One of them answers and the other is elsewhere. Two containers often have the same port inside."""
    running(comfy(76, Denied(), *flags), comfy(77, Denied(), "--listen", ANY))
    assert plain_update(without_pack=("127.0.0.1:8188",)) == probe_certainty.UNKNOWN_EXIT
    assert ("ComfyUI (pid 76) and ComfyUI (pid 77) are both set to 127.0.0.1:8188, where only one can answer"
            in capsys.readouterr().err)
    # The published port of the other one, named by hand, settles it either way.
    args = ("--host", "127.0.0.1:8189")
    assert plain_update("127.0.0.1:8189", args=args, without_pack=("127.0.0.1:8188",)) == 2
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(args=args, without_pack=("127.0.0.1:8188", "127.0.0.1:8189"))


@pytest.mark.parametrize("mine", [True, False])
def test_a_comfyui_that_takes_any_free_port_is_unknown_until_that_port_is_seen(
        running, serving, plain_update, capsys, checkout, mine):
    """``--port 0`` names no address to ask, and ComfyUI tells nobody which one it took."""
    running(comfy(4321, [] if mine else Denied(), "--port", "0", argv=BARE, cwd=checkout))
    assert plain_update() == probe_certainty.UNKNOWN_EXIT
    assert TOOK_ANY_PORT in capsys.readouterr().err
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(args=("--host", "127.0.0.1:40001"), without_pack=("127.0.0.1:40001",))
    serving({})
    row = doctor._frontend_skew_row()
    assert row["status"] == doctor._WARN and probe_certainty.unobserved(row) and "(pid 4321)" in row["detail"]


@pytest.mark.parametrize(("flags", "sockets"), [
    ((), [("192.0.2.10", 9000)]),
    (("--listen", "192.0.2.10,127.0.0.1"), [("192.0.2.10", 40002)]),
], ids=["a custom node's server", "the first of two addresses"])
def test_an_open_port_that_127_0_0_1_does_not_reach_is_not_the_one_a_comfyui_took(
        running, plain_update, capsys, checkout, flags, sockets):
    """ComfyUI may still open the port at 127.0.0.1, so an update waits."""
    running(comfy(4321, sockets, *flags, "--port", "0", argv=BARE, cwd=checkout))
    assert plain_update() == probe_certainty.UNKNOWN_EXIT
    assert TOOK_ANY_PORT in capsys.readouterr().err


@pytest.mark.parametrize(("listen", "sockets"), [
    ("192.0.2.10", [("192.0.2.10", 40001)]),
    ("::", [("::", 40001)]),
    ("192.0.2.10", [("192.0.2.10", 40001), ("127.0.0.1", 9000)]),
    ("192.0.2.10", [("127.0.0.1", 9000)]),
], ids=["one address", "IPv6 alone", "beside a server of a custom node", "starting, with a server of a custom node"])
def test_a_comfyui_on_any_free_port_is_unknown_where_127_0_0_1_does_not_reach_it(
        running, plain_update, capsys, checkout, listen, sockets):
    """Its other open ports can be Monarch's, which must not be sent HTTP, so none of them is asked at that address."""
    running(comfy(4321, sockets, "--listen", listen, "--port", "0", argv=BARE, cwd=checkout))
    assert not [address for address in comfy_ports.find_comfy_ports() if not address.startswith("127.0.0.1:")]
    refusing = tuple(f"127.0.0.1:{port}" for _ip, port in sockets)
    assert plain_update(without_pack=refusing) == probe_certainty.UNKNOWN_EXIT
    assert TOOK_ANY_PORT in capsys.readouterr().err
    # Neither the verified update nor guided setup counts a bare main.py without a port.
    verified = update_activity.activity_snapshot(None, 0, comfy_ports, comfy_ports.comfy_candidate_count)
    assert verified.blockers() == ("activity_unknown",)
    setup = setup_services_platform.SystemSetupServiceOps.activity_snapshot(SimpleNamespace(_activity_probe=None))
    assert setup.verdict().name == "UNKNOWN"
    # The address named by hand settles it either way.
    args = ("--host", "192.0.2.10:40001")
    assert plain_update("192.0.2.10:40001", args=args) == 2
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update(args=args)


@pytest.mark.parametrize(("flags", "sockets"), [
    ((), [("127.0.0.1", 40001)]),
    (("--listen",), [(ANY, 40001), ("::", 40002)]),
    (("--listen", "localhost"), [("127.0.0.1", 40001), ("::1", 40002)]),
    (("--listen", "192.0.2.10,127.0.0.1"), [("192.0.2.10", 40002), ("127.0.0.1", 40001)]),
])
def test_a_comfyui_on_any_free_port_is_asked_where_127_0_0_1_reaches_it(
        running, plain_update, checkout, flags, sockets):
    running(comfy(4321, sockets, *flags, "--port", "0", argv=BARE, cwd=checkout))
    assert plain_update("127.0.0.1:40001") == 2
    with pytest.raises(AssertionError, match="went past its driver check"):
        plain_update()


def test_a_comfyui_that_listens_on_localhost_is_asked_at_127_0_0_1(running, plain_update):
    """One address has one spelling, so another ComfyUI that already listens there is seen to hold it."""
    second = comfy(77, Denied(), "--listen", "localhost")
    running(second)
    assert dict(comfy_ports.find_comfy_ports()) == {"127.0.0.1:8188": 77, "127.0.0.1:8191": None}
    running(comfy(1, [("127.0.0.1", 8188)]), second)
    assert plain_update(without_pack=("127.0.0.1:8188",)) == probe_certainty.UNKNOWN_EXIT


def test_a_checkout_inside_a_container_is_read_through_proc(running, monkeypatch, tmp_path, checkout):
    """A container of this account names folders that this command does not see at that path."""
    container = tmp_path / "container"
    (container / "app").mkdir(parents=True)
    checkout.rename(container / "app" / "ui")
    (tmp_path / "proc" / "5").mkdir(parents=True)
    (tmp_path / "proc" / "5" / "root").symlink_to(container)
    monkeypatch.setattr(comfy_processes, "_PROC", str(tmp_path / "proc"))
    for number, inside in ((5, True), (6, False)):
        running(comfy(number, [], argv=BARE, cwd="/app/ui"))
        assert comfy_processes.comfy_tree(number) is inside
        assert comfy_ports.find_comfy_ports().claimed == ({"127.0.0.1:8188"} if inside else set())


@pytest.mark.parametrize("published", [True, False])
def test_doctor_tells_a_container_that_answers_from_one_that_does_not(running, serving, checkout, published):
    running(comfy(4321, [], argv=BARE, cwd=checkout))
    serving({"127.0.0.1:8188": 1} if published else {})
    row = doctor._frontend_skew_row()
    assert row["status"] == (doctor._OK if published else doctor._WARN)
    if not published:
        assert "unobserved: ComfyUI (pid 4321) runs" in row["detail"]
        assert "still starting, or it is in a container that publishes another port" in row["detail"]
    line = mesh_health_row.status_line(mesh_health_row.fetch_mesh_block())
    assert line.startswith("ok" if published else "no driver reachable"), line


def test_doctor_keeps_a_starting_comfyui_apart_from_the_answer_of_another(running, serving, checkout):
    """The one that answers can be at another address of the same port."""
    for flags, address in (((), "127.0.0.1:8188"), (("--listen", "192.0.2.10"), "192.0.2.10:8188")):
        running(comfy(1, [(address.rpartition(":")[0], 8188)], *flags), comfy(2, [], argv=BARE, cwd=checkout))
        serving({address: 1})
        row = doctor._frontend_skew_row()
        assert row["status"] == doctor._WARN and "ComfyUI (pid 2) runs" in row["detail"]


def test_a_real_comfyui_process_with_no_open_port_is_unknown(checkout):
    (checkout / "main.py").write_text("print('up', flush=True)\ninput()\n", encoding="utf-8")
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))  # bound and never listening, so a connection is refused as long as this is open
        address = f"127.0.0.1:{held.getsockname()[1]}"
        main = subprocess.Popen([sys.executable, "main.py", "--port", address.rpartition(":")[2]], cwd=checkout,
                                text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            assert main.stdout.readline() == "up\n"
            scan = comfy_ports.find_comfy_ports()
            assert address in scan and address in scan.claimed
            alone = comfy_ports.ComfyAddresses({address: scan[address]})  # nothing else that runs on this box
            assert comfy_ports.driver_probe(None, alone) == (None, True)
            alone.claimed = scan.claimed & {address}
            assert comfy_ports.driver_probe(None, alone) == (None, False)
        finally:
            main.communicate("\n", timeout=30)
