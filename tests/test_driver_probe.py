"""dgxm --host probe: prefer the instance with a live mesh, and never read a
probe that got no answer as "no driver"."""
import errno
import io
import json
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

_INIT_INFO = {"DGXMonarchInit": {
    "name": "DGXMonarchInit",
    "category": "DGX Monarch",
    "output": ["DGXM_MESH"],
}}


def _driver(telemetry=None, *, init=_INIT_INFO):
    return {"init": init, "telemetry": telemetry or {"workers": []}}


def _probe_with(monkeypatch, answers, ports=(8188, 8191), calls=None):
    """Map hosts to init and telemetry answers; other hosts refuse."""
    from dgx_monarch.cli import loopback_http
    from dgx_monarch.cli import main as cli

    monkeypatch.setattr(
        cli.doctor_mod, "_find_comfy_ports", lambda: {f"127.0.0.1:{port}": None for port in ports}
    )

    def fake_urlopen(url, timeout=1):
        target = getattr(url, "full_url", url)
        if calls is not None:
            calls.append((target, timeout))
        for host, answer in answers.items():
            if host in target:
                value = (answer.get("init") if "/object_info/" in target
                         else answer.get("telemetry"))
                if isinstance(value, BaseException):
                    raise value
                class _Resp(io.BytesIO):
                    def __enter__(self): return self
                    def __exit__(self, *a): return False
                return _Resp(json.dumps(value).encode())
        raise OSError("refused")

    monkeypatch.setattr(loopback_http, "urlopen", fake_urlopen)
    return cli._resolve_driver_host


def test_explicit_host_wins(monkeypatch):
    resolve = _probe_with(monkeypatch, {})

    def unexpected_discovery():
        raise AssertionError("an explicit host must bypass local discovery")

    from dgx_monarch.cli import main as cli

    monkeypatch.setattr(cli.doctor_mod, "_find_comfy_ports", unexpected_discovery)
    assert resolve("192.0.2.5:9000") == "192.0.2.5:9000"


def test_prefers_the_instance_with_a_mesh(monkeypatch):
    resolve = _probe_with(monkeypatch, {
        "8188": _driver({"workers": []}),
        "8191": _driver({"workers": [{"host": {"host": "a"}}]}),
    })
    assert resolve(None) == "127.0.0.1:8191"


def test_falls_back_to_first_responder_then_default(monkeypatch):
    resolve = _probe_with(monkeypatch, {"8191": _driver()})
    assert resolve(None) == "127.0.0.1:8191"
    resolve = _probe_with(monkeypatch, {}, ports=())
    assert resolve(None) == "127.0.0.1:8188"


def test_implicit_gate_top_resolution_discovers_custom_comfy_port(monkeypatch):
    resolve = _probe_with(
        monkeypatch,
        {"8195": _driver({"workers": [{"host": {"host": "driver"}}]})},
        ports=(8188, 8191, 8195),
    )
    assert resolve(None) == "127.0.0.1:8195"


def test_invalid_200_from_unrelated_main_candidate_is_not_confirmation(monkeypatch):
    resolve = _probe_with(
        monkeypatch, {"8123": _driver(init={})}, ports=(8123,))
    from dgx_monarch.cli import main as cli

    assert resolve(None) == "127.0.0.1:8188"
    assert cli._driver_probe()[0] is None


def test_driver_probe_detects_loaded_local_instance(monkeypatch):
    _probe_with(monkeypatch, {"8191": _driver()})
    from dgx_monarch.cli import main as cli

    assert cli._driver_probe()[0] == "127.0.0.1:8191"


def test_driver_probe_discovers_custom_comfy_port(monkeypatch):
    _probe_with(monkeypatch, {"8189": _driver()}, ports=(8189,))
    from dgx_monarch.cli import main as cli

    assert cli._driver_probe()[0] == "127.0.0.1:8189"


def test_slow_telemetry_does_not_erase_pack_confirmation(monkeypatch):
    resolve = _probe_with(
        monkeypatch,
        {"8189": _driver(TimeoutError("cold telemetry exceeded ranking budget"))},
        ports=(8189,),
    )
    from dgx_monarch.cli import main as cli

    assert resolve(None) == "127.0.0.1:8189"
    assert cli._driver_probe()[0] == "127.0.0.1:8189"


def test_rich_telemetry_probe_no_longer_uses_the_unsafe_one_second_budget(monkeypatch):
    calls = []
    resolve = _probe_with(
        monkeypatch, {"8195": _driver()}, ports=(8195,), calls=calls)

    assert resolve(None) == "127.0.0.1:8195"
    timeouts = {url.rsplit("/", 1)[-1]: timeout for url, timeout in calls}
    assert timeouts["DGXMonarchInit"] > 1
    assert timeouts["telemetry"] > 1


def test_telemetry_503_does_not_erase_pack_confirmation(monkeypatch):
    import urllib.error

    cold = urllib.error.HTTPError(
        "http://127.0.0.1:8195/api/dgxm/telemetry", 503, "cold", {},
        io.BytesIO(b'{"t": 1, "workers": [], "telemetry_error": "TimeoutError"}'),
    )
    resolve = _probe_with(monkeypatch, {"8195": _driver(cold)}, ports=(8195,))
    from dgx_monarch.cli import main as cli

    assert resolve(None) == "127.0.0.1:8195"
    assert cli._driver_probe()[0] == "127.0.0.1:8195"


def test_arbitrary_503_without_valid_init_schema_is_not_confirmation(monkeypatch):
    resolve = _probe_with(
        monkeypatch,
        {"8123": _driver(init=OSError("HTTP 503"))},
        ports=(8123,),
    )
    from dgx_monarch.cli import main as cli

    assert resolve(None) == "127.0.0.1:8188"
    assert cli._driver_probe()[0] is None


def test_update_refuses_responding_custom_port_driver(monkeypatch, capsys, tmp_path):
    calls = []
    _probe_with(
        monkeypatch,
        {"8195": _driver(TimeoutError("telemetry cold during update guard"))},
        ports=(8195,),
        calls=calls,
    )
    from dgx_monarch.cli import legacy_update
    from dgx_monarch.cli import main as cli
    from dgx_monarch.cli.update_lock import UpdateLock

    def unexpected_subprocess(*_args, **_kwargs):
        raise AssertionError("update must refuse before git or pip runs")

    monkeypatch.setattr(
        legacy_update,
        "UpdateLock",
        lambda repo: UpdateLock(repo, state_root=tmp_path / "update-locks"),
    )
    monkeypatch.setattr(legacy_update.subprocess, "run", unexpected_subprocess)
    assert cli.main(["update"]) == 2
    detail = capsys.readouterr().err
    assert "refusing to update" in detail
    assert "127.0.0.1:8195" in detail
    assert all("/dgxm/telemetry" not in url for url, _timeout in calls)


def test_legacy_update_refuses_while_verified_update_holds_checkout_lock(
    tmp_path, capsys
):
    from dgx_monarch.cli import legacy_update
    from dgx_monarch.cli.update_lock import UpdateLock

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='dgx-monarch'\n")
    lock_root = tmp_path / "update-locks"

    def lock_factory(checkout):
        return UpdateLock(checkout, state_root=lock_root)

    with UpdateLock(repo, state_root=lock_root):
        result = legacy_update.run(
            SimpleNamespace(host=None),
            load_config=lambda _args: None,
            driver_probe=lambda _host: (None, True),
            repo=repo,
            lock_factory=lock_factory,
        )

    assert result == 2
    assert capsys.readouterr().err == "another dgxm update is already active\n"


def _plain_update(tmp_path, lock_root):
    from dgx_monarch.cli import legacy_update
    from dgx_monarch.cli.update_lock import UpdateLock

    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "pyproject.toml").write_text("[project]\nname='dgx-monarch'\n")
    return legacy_update.run(
        SimpleNamespace(host=None), load_config=lambda _args: None, driver_probe=lambda _host: (None, True),
        repo=repo, lock_factory=lambda checkout: UpdateLock(checkout, state_root=lock_root))


@pytest.mark.parametrize("fault", ["link", "file", "owner", "full"])
def test_plain_update_names_why_its_lock_was_not_taken(tmp_path, capsys, monkeypatch, fault):
    """No other update runs in any of these, so none is named; each cause is."""
    from dgx_monarch.cli import update_lock

    root = tmp_path / "update-locks"
    if fault == "link":
        (tmp_path / "elsewhere").mkdir()
        root.symlink_to(tmp_path / "elsewhere")
        cause = "update lock root is unsafe"
    elif fault == "file":
        root.write_text("")
        cause = "update lock root is unsafe"
    elif fault == "owner":
        monkeypatch.setattr(update_lock.os, "geteuid", lambda uid=os.geteuid(): uid + 1)
        cause = "update lock root has the wrong owner"
    else:
        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")
        monkeypatch.setattr(update_lock.os, "open", full)
        cause = "No space left on device"
    assert _plain_update(tmp_path, root) == 2
    err = capsys.readouterr().err
    assert "the update lock could not be taken safely" in err and cause in err
    assert "already active" not in err


def test_plain_update_without_git_names_git(tmp_path, capsys, monkeypatch):
    """Only the lock tells of another update: a fault in the update itself is reported as what it is."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    (tmp_path / "repo/.git").mkdir(parents=True)
    assert _plain_update(tmp_path, tmp_path / "update-locks") == 1
    err = capsys.readouterr().err
    assert "'git'" in err and "already active" not in err


def test_gate_uses_discovered_custom_port(monkeypatch):
    from dgx_monarch.cli import loopback_http
    from dgx_monarch.cli import main as cli

    monkeypatch.setattr(cli.doctor_mod, "_find_comfy_ports", lambda: {"127.0.0.1:8195": 123})
    requested = []

    def urlopen(url, timeout=1):
        target = getattr(url, "full_url", url)
        requested.append(target)
        if target == "http://127.0.0.1:8195/api/object_info/DGXMonarchInit":
            return io.BytesIO(json.dumps(_INIT_INFO).encode())
        if target == "http://127.0.0.1:8195/api/dgxm/telemetry":
            return io.BytesIO(b'{"workers": []}')
        if target == "http://127.0.0.1:8195/api/history?max_items=200":
            return io.BytesIO(b"{}")
        raise OSError("refused")

    monkeypatch.setattr(loopback_http, "urlopen", urlopen)
    args = SimpleNamespace(
        host=None, list=False, report_dir="unused", timeout=10, last=True
    )
    assert cli.cmd_gate(args) == 2
    assert "http://127.0.0.1:8195/api/history?max_items=200" in requested


def test_top_uses_discovered_custom_port(monkeypatch):
    from dgx_monarch.cli import loopback_http
    from dgx_monarch.cli import main as cli

    monkeypatch.setattr(cli.doctor_mod, "_find_comfy_ports", lambda: {"127.0.0.1:8195": 123})
    monkeypatch.setattr(
        loopback_http,
        "urlopen",
        lambda url, timeout=1: io.BytesIO(
            json.dumps(_INIT_INFO).encode()
            if "/object_info/" in getattr(url, "full_url", url)
            else b'{"workers": []}'),
    )
    called = {}
    app = ModuleType("dgx_monarch.tui.app")

    def run(**kwargs):
        called.update(kwargs)

    app.run = run
    monkeypatch.setitem(sys.modules, "dgx_monarch.tui.app", app)
    args = SimpleNamespace(
        host=None,
        interval=1.0,
        replay=None,
        record=None,
        theme="spark",
        config=None,
    )
    assert cli.cmd_top(args) == 0
    assert called["driver"] == "127.0.0.1:8195"


_PROBED = "http://127.0.0.1:8188/api/object_info/DGXMonarchInit"  # the address _confirm_raising probes


def _confirm_raising(monkeypatch, error, **refused):
    from dgx_monarch.cli import comfy_ports, loopback_http

    def fake_urlopen(_url, timeout=1):
        raise error

    monkeypatch.setattr(loopback_http, "urlopen", fake_urlopen)
    return comfy_ports._confirmed_driver("127.0.0.1:8188", **refused)


def test_a_refused_port_is_a_definite_answer_and_a_timeout_is_not(monkeypatch):
    """The probe answers three ways, because "no driver" gets published.

    Setup and verified update turn "no confirmed driver" into
    `render_active=False, active_leases=0`. A timed-out probe is not evidence
    for that; a refused connection is, except at the address of a ComfyUI that
    runs. A missing route is evidence there too.
    """
    import urllib.error

    refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    missing = urllib.error.HTTPError(_PROBED, 404, "Not Found", {}, None)
    assert _confirm_raising(monkeypatch, refused) is False
    assert _confirm_raising(monkeypatch, refused, refused=None) is None
    assert _confirm_raising(monkeypatch, missing) is False
    assert _confirm_raising(monkeypatch, missing, refused=None) is False

    # A body that cannot be read (a login page served as success, a cut answer) proves nothing.
    assert _confirm_raising(monkeypatch, ValueError("not json")) is None
    assert _confirm_raising(monkeypatch, TimeoutError("slow")) is None
    assert _confirm_raising(monkeypatch, urllib.error.URLError(
        TimeoutError("slow"))) is None
    assert _confirm_raising(monkeypatch, OSError("network is down")) is None


def test_a_denied_or_failing_answer_is_unknown_and_only_a_missing_route_is_absent(monkeypatch):
    """A login layer or a busy server in front of a live driver answers with an error.

    Only a route that is not there (404, 410) says this pack is not loaded.
    """
    import urllib.error

    for status in (400, 401, 403, 405, 407, 408, 429, 500, 502, 503, 504):
        error = urllib.error.HTTPError(_PROBED, status, "error", {}, None)
        assert _confirm_raising(monkeypatch, error) is None, status
    for status in (404, 410):
        error = urllib.error.HTTPError(_PROBED, status, "gone", {}, None)
        assert _confirm_raising(monkeypatch, error) is False, status
        # The same answer from a page a redirect reached is not the route answering.
        error = urllib.error.HTTPError("http://127.0.0.1:8188/login", status, "gone", {}, None)
        assert _confirm_raising(monkeypatch, error) is None, status


def test_an_answer_from_another_address_is_unknown(monkeypatch):
    """A redirect, such as to a login page, is not the object-info route answering."""
    from dgx_monarch.cli import comfy_ports, loopback_http

    class _Redirected(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def geturl(self): return "http://127.0.0.1:8188/login"

    monkeypatch.setattr(loopback_http, "urlopen", lambda _url, timeout=1: _Redirected(b"<html>sign in</html>"))
    assert comfy_ports._confirmed_driver("127.0.0.1:8188") is None


def test_the_pack_check_reads_a_real_loopback_server(monkeypatch):
    """The real urllib path: an answer at the route confirms, a redirect does not."""
    import http.server
    import threading

    from dgx_monarch.cli import comfy_ports

    routes: dict[str, tuple[int, dict[str, str], bytes]] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            status, headers, body = routes.get(self.path, (404, {}, b"{}"))
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    candidate = f"127.0.0.1:{server.server_address[1]}"
    route = "/api/object_info/DGXMonarchInit"
    try:
        routes[route] = (200, {"Content-Type": "application/json"}, json.dumps(_INIT_INFO).encode())
        assert comfy_ports._confirmed_driver(candidate) is True
        routes[route] = (200, {"Content-Type": "application/json"}, b"{}")
        assert comfy_ports._confirmed_driver(candidate) is False
        # A page served as success that is not JSON (a login form) shows neither the pack nor its absence.
        routes[route] = (200, {"Content-Type": "text/html"}, b"<html><form>sign in</form></html>")
        assert comfy_ports._confirmed_driver(candidate) is None
        assert comfy_ports.driver_probe(candidate, ()) == (None, False)
        routes.pop(route)
        assert comfy_ports._confirmed_driver(candidate) is False
        for status in (401, 403, 503):
            routes[route] = (status, {}, b"")
            assert comfy_ports._confirmed_driver(candidate) is None, status
        routes[route] = (302, {"Location": "/login"}, b"")
        routes["/login"] = (200, {"Content-Type": "application/json"}, json.dumps(_INIT_INFO).encode())
        assert comfy_ports._confirmed_driver(candidate) is None
        # A login layer that redirects to a page answering a missing route says
        # nothing about this route: only the probed address itself can.
        for status in (404, 410):
            routes["/login"] = (status, {}, b"")
            assert comfy_ports._confirmed_driver(candidate) is None, status
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_the_verified_update_refuses_activity_unknown_when_a_port_answers_401(monkeypatch):
    """The same pack check gates the verified update's activity guard, even with no ComfyUI process seen."""
    import urllib.error

    from dgx_monarch.cli import comfy_ports, loopback_http, update_activity

    def denied(url, timeout=None):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(loopback_http, "urlopen", denied)
    monkeypatch.setattr(
        comfy_ports, "find_comfy_ports", lambda: {"127.0.0.1:8188": None, "127.0.0.1:8191": None})
    snapshot = update_activity.activity_snapshot(None, 0, comfy_ports, lambda: 0)
    assert snapshot.blockers() == ("activity_unknown",)


def test_legacy_update_refuses_a_server_error_even_when_every_other_port_is_closed(
    monkeypatch, tmp_path, capsys
):
    import urllib.error

    from dgx_monarch.cli import loopback_http, probe_certainty
    from dgx_monarch.cli import main as cli

    busy = urllib.error.HTTPError("http://127.0.0.1:8188/api/object_info/DGXMonarchInit", 503, "busy", {}, None)
    _probe_with(monkeypatch, {"8188": _driver(init=busy)})
    refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    real = loopback_http.urlopen

    def closed_elsewhere(url, timeout=1):
        if "8188" not in getattr(url, "full_url", url):
            raise refused
        return real(url, timeout=timeout)

    monkeypatch.setattr(loopback_http, "urlopen", closed_elsewhere)
    assert cli._driver_probe() == (None, False)
    assert _legacy_update_with(monkeypatch, tmp_path, cli._driver_probe) == probe_certainty.UNKNOWN_EXIT
    assert "activity_unknown" in capsys.readouterr().err


def test_driver_probe_reports_whether_every_candidate_answered(monkeypatch):
    from dgx_monarch.cli import comfy_ports

    verdicts = {"127.0.0.1:8188": False, "127.0.0.1:8191": None}
    monkeypatch.setattr(
        comfy_ports, "_confirmed_driver", lambda candidate, refused: verdicts[candidate])
    assert comfy_ports.driver_probe(None, tuple(verdicts)) == (None, False)

    verdicts["127.0.0.1:8191"] = False
    assert comfy_ports.driver_probe(None, tuple(verdicts)) == (None, True)

    verdicts["127.0.0.1:8191"] = True
    assert comfy_ports.driver_probe(None, tuple(verdicts)) == ("127.0.0.1:8191", True)


def _legacy_update_with(monkeypatch, tmp_path, probe):
    """Run the legacy update against a probe answer, with mutation forbidden."""
    from dgx_monarch.cli import legacy_update
    from dgx_monarch.cli.update_lock import UpdateLock

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='dgx-monarch'\n")

    def unexpected_subprocess(*_args, **_kwargs):
        raise AssertionError("update must refuse before git or pip runs")

    monkeypatch.setattr(legacy_update.subprocess, "run", unexpected_subprocess)
    return legacy_update.run(
        SimpleNamespace(host=None),
        load_config=lambda _args: None,
        driver_probe=probe,
        repo=repo,
        lock_factory=lambda checkout: UpdateLock(
            checkout, state_root=tmp_path / "update-locks"),
    )


def test_legacy_update_refuses_an_unobserved_driver_probe(monkeypatch, tmp_path, capsys):
    """A probe that never answered is not permission to pull, pin and restart.

    Setup and verified update refuse this case as `activity_unknown`. Read as
    "ComfyUI is not running", a 2 s `/object_info` timeout would let the
    legacy command change the release in the checkout.
    """
    from dgx_monarch.cli import probe_certainty

    exit_code = _legacy_update_with(
        monkeypatch, tmp_path, lambda _host: (None, False))

    assert exit_code == probe_certainty.UNKNOWN_EXIT
    detail = capsys.readouterr().err
    assert "activity_unknown" in detail
    assert "never answered" in detail


def test_legacy_update_proceeds_past_an_observed_miss(monkeypatch, tmp_path, capsys):
    """An observed "no driver" still updates: only the unknown answer refuses."""
    from dgx_monarch.cli import probe_certainty

    exit_code = _legacy_update_with(
        monkeypatch, tmp_path, lambda _host: (None, True))

    # The stub checkout carries no dependency table, so the run stops at the
    # pin read. Reaching that line proves it cleared the guard.
    assert exit_code not in (2, probe_certainty.UNKNOWN_EXIT)
    assert "cannot determine the exact torchmonarch pin" in capsys.readouterr().err


def test_the_argparse_equals_form_of_the_port_flag_is_a_comfy_candidate():
    from dgx_monarch.cli.comfy_ports import looks_like_comfy

    # scripts/comfy-driver.sh cds into the checkout, so the path carries no
    # "comfy" and the port flag is all that is left to recognize.
    assert looks_like_comfy(["python", "main.py", "--port=8199"])
    assert looks_like_comfy(["python", "main.py", "--port", "8199"])
    assert not looks_like_comfy(["python", "main.py", "--port="])
    assert not looks_like_comfy(["python", "main.py", "--port=0"])
    assert not looks_like_comfy(["python", "main.py", "--portable"])
    # A shortened flag that ComfyUI takes, and one that it refuses because --preview-method fits as well.
    assert looks_like_comfy(["python", "main.py", "--po", "8199"])
    assert not looks_like_comfy(["python", "main.py", "--p", "4"])
