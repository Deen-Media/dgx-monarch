"""Classify frontend/backend skew from /system_stats with an injected resolver.

A frontend newer than the backend supports can blank the canvas while API
requests still return 200 (docs/TROUBLESHOOTING.md #19).
"""
import os
import signal
import socket
import subprocess
import sys
import time
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest

from dgx_monarch.cli.comfy_processes import argv_flag
from dgx_monarch.cli.doctor import _FAIL, _OK, _WARN, classify_frontend_skew


def _system(required="1.45.20", argv=None, installed=None):
    pkgs = ([{"name": "comfyui-frontend-package", "installed": installed}]
            if installed else [])
    return {"required_frontend_version": required,
            "argv": argv or ["main.py"],
            "comfy_package_versions": pkgs}


def test_latest_resolved_ahead_fails_with_pin_fix():
    """The reported case: @latest served 1.48.0 on a 0.27.0 backend requiring
    1.45.20, and the canvas went blank."""
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version",
                      "Comfy-Org/ComfyUI_frontend@latest"]),
        resolve_latest=lambda repo: "1.48.0")
    assert status == _FAIL
    assert "@1.45.20" in detail            # copy-pasteable pin
    assert "@latest" in detail             # moving-target callout
    assert "blank" in detail


def test_pinned_flag_ahead_fails_without_latest_note():
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version",
                      "Comfy-Org/ComfyUI_frontend@1.48.0"]))
    assert status == _FAIL
    assert "re-downloads the newest" not in detail


def test_package_match_is_ok():
    status, _detail = classify_frontend_skew(_system(installed="1.45.20"))
    assert status == _OK


def test_package_older_warns_with_upgrade_fix():
    status, detail = classify_frontend_skew(_system(installed="1.40.0"))
    assert status == _WARN
    assert "comfyui-frontend-package==1.45.20" in detail


def test_latest_matching_today_still_warns_moving_target():
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version",
                      "Comfy-Org/ComfyUI_frontend@latest"]),
        resolve_latest=lambda repo: "1.45.20")
    assert status == _WARN
    assert "re-downloads the newest" in detail


def test_unresolvable_served_version_warns():
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version",
                      "Comfy-Org/ComfyUI_frontend@latest"]),
        resolve_latest=lambda repo: None)
    assert status == _WARN
    assert "TROUBLESHOOTING" in detail


def test_missing_required_version_warns():
    status, _ = classify_frontend_skew(_system(required=None, installed="1.45.20"))
    assert status == _WARN


@pytest.mark.parametrize("served,required,expected", [
    ("1.45.20", "1.45.20", _OK),
    ("1.48.0", "1.45.20", _FAIL),   # numeric compare, not lexicographic
    ("1.45.2", "1.45.20", _WARN),
])
def test_version_comparison_is_numeric(served, required, expected):
    status, _ = classify_frontend_skew(
        _system(required=required,
                argv=["main.py", "--front-end-version", f"o/r@{served}"]))
    assert status == expected


def test_incomparable_versions_warn_not_fail(monkeypatch):
    """Versions that cannot be compared must never read as FAIL: 'different'
    is not 'newer'."""
    from dgx_monarch.cli import doctor

    def boom(v):
        raise ValueError(v)

    monkeypatch.setattr(doctor, "_parse_version", boom)
    status, detail = classify_frontend_skew(
        _system(required="1.45.20.rc1",
                argv=["main.py", "--front-end-version", "o/r@1.45.20.rc2"]))
    assert status == _WARN
    assert "cannot be compared" in detail
    # equal strings stay OK even when unparseable
    status, _ = classify_frontend_skew(
        _system(required="weird", argv=["main.py", "--front-end-version", "o/r@weird"]))
    assert status == _OK


@pytest.mark.parametrize("argv", [
    ["main.py", "--front-end-version=Comfy-Org/ComfyUI_frontend@1.48.0"],
    ["main.py", "--front-end-version", "o/r@1.45.20", "--front-end-version=o/r@1.48.0"],
    ["main.py", "--front-end-version=o/r@1.45.20", "--front-end-version", "o/r@1.48.0"],
    ["main.py", "--front-end-v", "o/r@1.48.0"], ["main.py", "--front-end-version", "o/r@1.45.20", "--front-end-v=o/r@1.48.0"],
], ids=["equals form", "equals form last", "two words last", "short", "short equals form last"])
def test_the_flag_is_read_as_comfyui_reads_it(argv):
    """argparse takes both spellings and a shortened name, and the last one given; the package beside it is not served."""
    status, detail = classify_frontend_skew(_system(argv=argv, installed="1.45.20"))
    assert status == _FAIL and detail.startswith("serving frontend 1.48.0")


def test_the_equals_form_of_latest_is_a_moving_target_too():
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version=Comfy-Org/ComfyUI_frontend@latest"], installed="1.45.20"),
        resolve_latest=lambda repo: {"Comfy-Org/ComfyUI_frontend": "1.45.20"}[repo])
    assert status == _WARN and "re-downloads the newest" in detail


@pytest.mark.parametrize("flags", [
    ["--front-end-root", "/srv/frontend"], ["--front-end-root=/srv/frontend"],
    ["--front-end-root", "/srv/frontend", "--front-end-version", "o/r@1.45.20"], ["--front-end-r", "/srv/frontend"],
])
def test_a_frontend_folder_is_never_read_as_the_installed_package(flags):
    """ComfyUI serves the folder whatever the version flag says, and the folder names no version."""
    status, detail = classify_frontend_skew(_system(argv=["main.py", *flags], installed="1.45.20"))
    assert status == _WARN
    assert detail.startswith("could not determine served frontend version (served source: --front-end-root)")


def _as_argparse_reads(args):
    """What ComfyUI's flags mean to argparse, by name. SystemExit where it refuses them."""
    parser = ArgumentParser()
    parser.add_argument("--listen", nargs="?", const="")
    for name in ("--port", "--preview-method", "--front-end-version", "--front-end-root"):
        parser.add_argument(name)
    for name in ("--list-feature-flags", "--cpu", "--lowvram"):
        parser.add_argument(name, action="store_true")
    return {"--" + name.replace("_", "-"): value for name, value in vars(parser.parse_args(args)).items()}


@pytest.mark.parametrize("line", [
    "", "--port 8195", "--po 8195", "--po=8195 --port 8196", "--port 8196 --po 8195", "--liste", "--liste 192.0.2.10 --cpu",
    "--listen=192.0.2.10,::1", "--list-feature-flags --port 8195", "--preview-method auto --front-end-v o/r@1.2.3",
    "--front-end-r /srv/frontend --front-end-version=o/r@latest", "--listen --front-end-ro=/srv/frontend",
])
def test_every_flag_is_read_as_argparse_reads_it(line):
    """Beside the other flags of ComfyUI that begin with the same letters."""
    read = _as_argparse_reads(line.split())
    for name in ("--listen", "--port", "--front-end-version", "--front-end-root"):
        assert argv_flag(["python", "main.py", *line.split()], name) == read[name], name


@pytest.mark.parametrize("name", ["--listen", "--port", "--front-end-version", "--front-end-root"])
def test_a_start_of_a_flag_that_comfyui_refuses_is_not_read(name):
    """It fits two flags, so ComfyUI does not start with it and the command line is another program's."""
    refused = []
    for end in range(3, len(name) + 1):
        try:
            value = _as_argparse_reads([name[:end], "4"])[name]
        except SystemExit:
            value = None
            refused.append(name[:end])
        assert argv_flag(["python", "main.py", name[:end], "4"], name) == value, name[:end]
    assert refused and value == "4"


def test_the_newest_prerelease_is_not_read_as_a_version():
    """The reply does not say which one ComfyUI took, and the installed package is not it."""
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version", "o/r@prerelease"], installed="1.45.20"),
        resolve_latest=lambda repo: "1.45.20")
    assert status == _WARN
    assert detail.startswith("could not determine served frontend version (served source: o/r@prerelease)")


def test_comfyuis_own_default_spelled_out_is_the_installed_package():
    """"comfyanonymous/ComfyUI@latest" downloads nothing: it is the flag's default."""
    status, detail = classify_frontend_skew(
        _system(argv=["main.py", "--front-end-version", "comfyanonymous/ComfyUI@latest"], installed="1.45.20"))
    assert status == _OK and "comfyui-frontend-package" in detail


def test_looks_like_comfy_filter():
    from dgx_monarch.cli.comfy_processes import looks_like_comfy as _looks_like_comfy

    assert _looks_like_comfy(["python", "/home/u/ComfyUI/main.py", "--port", "8195"])
    assert _looks_like_comfy(["python", "main.py", "--front-end-version",
                              "Comfy-Org/ComfyUI_frontend@latest"])
    # The opening of the argv scripts/comfy-driver.sh runs after it cd's into
    # ComfyUI. This is a discovery candidate; HTTP endpoints confirm it in callers.
    assert _looks_like_comfy([
        "python", "main.py", "--listen", "127.0.0.1", "--port", "8195",
        "--disable-pinned-memory", "--disable-async-offload",
    ])
    assert not _looks_like_comfy(["python", "main.py"])
    assert not _looks_like_comfy(["python", "main.py", "--port", "not-a-port"])
    assert not _looks_like_comfy(["python", "src/app/main.py"])   # FastAPI etc.
    assert not _looks_like_comfy(["python", "-m", "comfy_thing"])  # no main.py
    assert not _looks_like_comfy([])


def test_process_discovery_includes_shipped_bare_main_custom_port(monkeypatch):
    from dgx_monarch.cli.comfy_ports import find_comfy_ports

    connection = SimpleNamespace(
        status="LISTEN", laddr=SimpleNamespace(ip="127.0.0.1", port=8195)
    )
    process = SimpleNamespace(
        info={
            "pid": 4321,
            "cmdline": [
                "python", "main.py", "--listen", "127.0.0.1",
                "--port", "8195", "--disable-pinned-memory",
            ],
        },
        net_connections=lambda kind: [connection],
    )
    psutil = SimpleNamespace(
        CONN_LISTEN="LISTEN",
        Error=RuntimeError,
        process_iter=lambda attrs, ad_value=None: [process],
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)

    assert find_comfy_ports()["127.0.0.1:8195"] == 4321


def test_pack_confirmation_requires_the_stock_init_object_info_schema():
    from dgx_monarch.cli.comfy_ports import _init_schema

    valid = {"DGXMonarchInit": {
        "name": "DGXMonarchInit",
        "category": "DGX Monarch",
        "output": ["DGXM_MESH"],
    }}
    assert _init_schema(valid) is True
    assert _init_schema({}) is False
    assert _init_schema({"DGXMonarchInit": {**valid["DGXMonarchInit"],
                                            "category": "unrelated"}}) is False
    assert _init_schema({**valid, "SomeCatchAll": {}}) is False


@pytest.mark.parametrize("system", [
    {"required_frontend_version": "1.45.20", "comfy_package_versions": {"comfyui-frontend-package": "1.45.20"}},
    {"required_frontend_version": "1.45.20", "comfy_package_versions": ["comfyui-frontend-package", None]},
    {"required_frontend_version": "1.45.20", "argv": 5},
    {"required_frontend_version": ["1.45.20"], "argv": ["main.py", "--front-end-version", "o/r@1.45.20"]},
    ["not", "a", "mapping"],
], ids=["packages-mapping", "package-not-mapping", "argv-number", "required-list", "system-list"])
def test_a_malformed_system_stats_reply_warns_and_never_raises(system):
    status, detail = classify_frontend_skew(system)
    assert status == _WARN
    assert detail.startswith("could not determine")


@pytest.mark.parametrize("reply", [{"system": ["x"]}, {"system": "x"}])
def test_a_system_field_doctor_cannot_read_is_an_unobserved_row(monkeypatch, reply):
    # A malformed reply must give a row, not end doctor (and with it a
    # verified update's doctor step) with a traceback.
    import io
    import json

    from dgx_monarch.cli import doctor, loopback_http

    class _Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: {"127.0.0.1:8188": None})
    monkeypatch.setattr(loopback_http, "urlopen",
                        lambda *_a, **_kw: _Reply(json.dumps(reply).encode()))
    row = doctor._frontend_skew_row()
    assert (row["status"], row["name"]) == (_WARN, "frontend/backend skew")
    assert row["detail"].startswith("127.0.0.1:8188: unobserved: /system_stats answered with a "
                                    "`system` field doctor cannot read")


def _answers(monkeypatch, replies):
    """urlopen that answers each port from ``replies`` (an exception is raised)."""
    import io
    import json

    from dgx_monarch.cli import loopback_http

    class _Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def urlopen(url, timeout=None):
        port = int(url.split(":")[2].split("/")[0])
        reply = replies[port]
        if isinstance(reply, BaseException):
            raise reply
        return _Reply(json.dumps(reply).encode())

    monkeypatch.setattr(loopback_http, "urlopen", urlopen)


def test_a_comfyui_that_does_not_answer_is_unobserved_not_absent(monkeypatch):
    # Reading "no running ComfyUI found" and OK for a ComfyUI that is there
    # but silent would show an unknown as healthy.
    from dgx_monarch.cli import doctor

    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: {"127.0.0.1:8188": None, "127.0.0.1:8195": 4321})
    monkeypatch.setattr(doctor, "_comfy_tree", lambda pid: pid == 4321)
    for reply, error in ((TimeoutError("timed out"), "TimeoutError"), ({"devices": []}, "no system field")):
        _answers(monkeypatch, {8188: OSError("refused"), 8195: reply})
        row = doctor._frontend_skew_row()
        assert row["status"] == _WARN
        assert row["detail"] == (
            f"127.0.0.1:8195: unobserved: ComfyUI (pid 4321) on port 8195 gave no readable "
            f"/system_stats reply within 2 s ({error}), so its served frontend is unknown; re-run "
            "doctor once it answers (docs/TROUBLESHOOTING.md #19)")


def test_a_silent_main_py_that_is_not_a_comfyui_tree_stays_out_of_the_row(monkeypatch):
    from dgx_monarch.cli import doctor

    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: {"127.0.0.1:8195": 4321})
    monkeypatch.setattr(doctor, "_comfy_tree", lambda _pid: False)
    for reply in (TimeoutError("timed out"), {"devices": []}):
        _answers(monkeypatch, {8195: reply})
        row = doctor._frontend_skew_row()
        assert row["status"] == _OK and row["detail"].startswith("no running ComfyUI found")


@pytest.mark.parametrize("tree", [False, None, True])
def test_a_comfyui_that_answers_is_classified_whatever_the_folder_rule_says(monkeypatch, tree):
    # A real ComfyUI can fail the folder rule (a symlinked main.py, a working
    # folder in another mount namespace); its own reply still decides the row.
    from dgx_monarch.cli import doctor

    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: {"127.0.0.1:8195": 4321})
    monkeypatch.setattr(doctor, "_comfy_tree", lambda _pid: tree)
    skewed = {"system": {"required_frontend_version": "1.45.20", "argv": ["main.py"],
                         "comfy_package_versions": [{"name": "comfyui-frontend-package",
                                                     "installed": "1.30.0"}]}}
    _answers(monkeypatch, {8195: skewed})
    row = doctor._frontend_skew_row()
    assert row["status"] == _WARN
    assert row["detail"].startswith("127.0.0.1:8195: serving frontend 1.30.0, older than the "
                                    "backend's required 1.45.20")
    _answers(monkeypatch, {8195: {"system": ["x"]}})
    assert doctor._frontend_skew_row()["detail"].startswith(
        "127.0.0.1:8195: unobserved: /system_stats answered with a `system` field")


@pytest.mark.parametrize("pid", [None, 4321])
def test_a_relative_main_py_is_never_looked_up_in_doctors_own_folder(monkeypatch, tmp_path, pid):
    """No process seen, or one whose cwd may not be read: the frontend it serves is unknown."""
    import psutil

    from dgx_monarch.cli import doctor

    (tmp_path / "web_custom_versions/Comfy-Org_ComfyUI_frontend/9.9.9").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    def denied(asked):
        assert asked == pid
        raise psutil.AccessDenied(asked)

    monkeypatch.setattr(psutil, "Process", denied)
    monkeypatch.setattr(doctor, "_find_comfy_ports", lambda: {"127.0.0.1:8188": pid})
    monkeypatch.setattr(doctor, "_starting_comfy_processes", list)
    _answers(monkeypatch, {8188: {"system": _system(
        argv=["main.py", "--front-end-version", "Comfy-Org/ComfyUI_frontend@latest"])}})

    row = doctor._frontend_skew_row()
    assert row["status"] == _WARN and "could not determine served" in row["detail"]
    assert "9.9.9" not in row["detail"]


def test_a_comfyui_tree_is_read_from_the_process(monkeypatch, tmp_path):
    from dgx_monarch.cli import comfy_processes

    tree, other = tmp_path / "ComfyUI", tmp_path / "app"
    for folder in (tree, other):
        folder.mkdir()
        (folder / "main.py").write_text("")
    (tree / "comfy").mkdir()
    (tree / "nodes.py").write_text("")
    processes = {
        1: SimpleNamespace(cmdline=lambda: ["python", "main.py", "--port", "8195"], cwd=lambda: str(tree)),
        2: SimpleNamespace(cmdline=lambda: ["python", str(tree / "main.py")], cwd=lambda: "/"),
        3: SimpleNamespace(cmdline=lambda: ["python", "main.py", "--port", "8195"], cwd=lambda: str(other)),
    }

    def unreadable():
        raise PermissionError("denied")

    processes[4] = SimpleNamespace(cmdline=unreadable, cwd=unreadable)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda pid: processes[pid]))
    assert [comfy_processes.comfy_tree(pid) for pid in (1, 2, 3, 4)] == [True, True, False, None]


def test_a_comfyui_that_has_not_opened_its_port_is_unobserved_not_absent(monkeypatch, tmp_path):
    """This account's ComfyUI still loading warns with its pid and port, never "no running ComfyUI"."""
    import os

    from dgx_monarch.cli import comfy_processes, doctor

    comfy_dir, other_dir = tmp_path / "ComfyUI", tmp_path / "other"
    for folder in (comfy_dir, other_dir):
        folder.mkdir()
        (folder / "main.py").write_text("", encoding="utf-8")
    (comfy_dir / "comfy").mkdir()
    (comfy_dir / "nodes.py").write_text("", encoding="utf-8")
    script = str(comfy_dir / "main.py")
    me = os.geteuid()
    refused = OSError("refused")

    def denied(*_args, **_kwargs):
        raise PermissionError("denied")

    def process(pid, args, cwd, *, uid=me, ports=()):
        argv = ["python", *args]
        return SimpleNamespace(
            info={"pid": pid, "cmdline": argv}, cmdline=lambda: argv, cwd=lambda: str(cwd),
            uids=lambda: SimpleNamespace(real=uid, effective=uid, saved=uid),
            net_connections=lambda kind="tcp": [
                SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(ip="127.0.0.1", port=port)) for port in ports],
        )

    def row_for(processes, answers=()):
        by_pid = {proc.info["pid"]: proc for proc in processes}
        monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
            CONN_LISTEN="LISTEN", Error=RuntimeError,
            process_iter=lambda _attrs, ad_value=None: list(processes), Process=lambda pid: by_pid[pid]))
        _answers(monkeypatch, {8188: refused, 8191: refused, 8195: refused, **dict(answers)})
        return doctor._frontend_skew_row()

    # The default port, by path and by a bare script name; then both spellings of --port.
    for args, port in (([script], 8188), (["main.py"], 8188), (["main.py", "--port", "8195"], 8195),
                       (["main.py", "--port=8195"], 8195)):
        row = row_for([process(101, args, comfy_dir)])
        assert row["status"] == _WARN, args
        assert "unobserved" in row["detail"] and "pid 101" in row["detail"] and str(port) in row["detail"]
        assert "start the driver" not in row["detail"]

    # Another program's main.py, another account's ComfyUI and an unreadable process stay out.
    unreadable = SimpleNamespace(info={"pid": 102, "cmdline": ["python", "main.py", "--port", "8197"]},
                                 cmdline=denied, cwd=denied, uids=denied, net_connections=denied)
    outsiders = [unreadable, process(103, [script, "--port", "8198"], comfy_dir, uid=me + 1),
                 process(104, ["main.py", "--port", "8196"], other_dir)]
    row = row_for(outsiders)
    assert row["status"] == _OK and row["detail"].startswith("no running ComfyUI found")
    assert comfy_processes.starting_comfy_processes() == ((8196, 104),)

    # A healthy instance hides neither a starting one on another port nor one on its own port.
    healthy = process(200, [script], comfy_dir, ports=(8188,))
    for args, port in ((["main.py", "--port", "8195"], 8195), ([script], 8188)):
        row = row_for([healthy, process(201, args, comfy_dir)],
                      {8188: {"system": _system(installed="1.45.20")}})
        assert row["status"] == _WARN
        assert "pid 201" in row["detail"] and str(port) in row["detail"]
        assert "also probed 127.0.0.1:8188: ok" in row["detail"]


@pytest.fixture
def comfy_folder(tmp_path):
    folder = tmp_path / "ComfyUI"
    (folder / "comfy").mkdir(parents=True)
    (folder / "nodes.py").write_text("", encoding="utf-8")
    return folder


@pytest.mark.parametrize("beside", [
    # What scripts/comfy-driver.sh --with-top keeps running above ComfyUI.
    ["python", "-m", "dgx_monarch.cli.comfy_top", "--socket", "s", "--", "python", "main.py", "--port", "8188"],
    ["uv", "run", "python", "main.py", "--port", "8188"],
    ["timeout", "60", "python", "main.py"],
    ["vim", "main.py"], ["tail", "-f", "main.py"],
    ["python", "-c", "pass", "main.py"], ["python", "-Im", "pytest", "main.py"], ["python", "-", "main.py"],
    ["python", "tool.py", "main.py"],
], ids=lambda argv: argv[0] + argv[1])
@pytest.mark.parametrize("serving", [True, False])
def test_a_launcher_or_an_editor_that_names_main_py_is_not_a_starting_comfyui(
    monkeypatch, comfy_folder, beside, serving,
):
    from dgx_monarch.cli import doctor

    def process(pid, argv, ports=()):
        return SimpleNamespace(
            info={"pid": pid, "cmdline": argv}, cmdline=lambda: argv, cwd=lambda: str(comfy_folder),
            uids=lambda: SimpleNamespace(real=1, effective=os.geteuid(), saved=1), parents=lambda: [],
            children=lambda recursive=False: [], net_connections=lambda kind="tcp": [
                SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(ip="127.0.0.1", port=port)) for port in ports])

    processes = {101: process(101, beside)}
    if serving:
        processes[102] = process(102, ["python", "main.py", "--port", "8188"], ports=(8188,))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        CONN_LISTEN="LISTEN", Error=RuntimeError, process_iter=lambda _attrs, ad_value=None: list(processes.values()),
        Process=processes.__getitem__))
    refused = OSError("refused")
    _answers(monkeypatch, {8188: {"system": _system(installed="1.45.20")} if serving else refused, 8191: refused})
    row = doctor._frontend_skew_row()
    assert row["status"] == _OK, row["detail"]
    assert "starting" not in row["detail"]


def test_a_python_whose_own_script_is_main_py_is_the_only_starting_comfyui():
    from dgx_monarch.cli.comfy_processes import _starting_comfy_candidate

    for argv in (["python", "main.py"], ["/venv/bin/python3.12", "-u", "-X", "dev", "-Wignore", "/x/ComfyUI/main.py"],
                 ["python3", "-s", "-W", "error", "main.py", "--port", "8195", "-m", "-c"],
                 ["python", "--check-hash-based-pycs", "always", "main.py"]):
        assert _starting_comfy_candidate(argv) is True, argv
    for argv in ([], None, ["python"], ["python", "-X"], ["main.py"], ["python", "/x/ComfyUI/main.py.bak"]):
        assert _starting_comfy_candidate(argv) is False, argv


@pytest.mark.parametrize("shape", ["alone", "launcher", "forked"])
def test_a_process_above_or_below_a_listening_comfyui_is_not_starting(tmp_path, comfy_folder, shape):
    """Real processes: only the one that nothing of its family listens for is starting."""
    import psutil

    from dgx_monarch.cli import comfy_processes

    go = tmp_path / "go"
    (comfy_folder / "main.py").write_text(
        "import os, signal, socket, sys, time\n"
        "port, shape, go = int(sys.argv[2]), sys.argv[3], sys.argv[4]\n"
        "signal.alarm(60)\n"
        "child = 0 if shape == 'alone' else os.fork()\n"
        "if not child: signal.alarm(60)\n"
        "print(os.getpid(), flush=True)\n"
        "if (shape == 'launcher') != bool(child) and shape != 'alone':\n"
        "    server = socket.create_server(('127.0.0.1', port))\n"
        "    open(go, 'w').close()\n"
        "time.sleep(60)\n", encoding="utf-8")
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    main = subprocess.Popen([sys.executable, "main.py", "--port", str(port), shape, str(go)], cwd=comfy_folder,
                            stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        own = {int(main.stdout.readline()) for _ in range(1 if shape == "alone" else 2)}
        assert main.pid in own
        deadline = time.monotonic() + 30
        while shape != "alone" and not go.exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert all(psutil.Process(pid).cmdline()[1] == "main.py" for pid in own)
        starting = {pid for _port, pid in comfy_processes.starting_comfy_processes()} & own
        assert starting == (own if shape == "alone" else set())
    finally:
        os.killpg(main.pid, signal.SIGKILL)
        main.wait(timeout=10)
        main.stdout.close()
