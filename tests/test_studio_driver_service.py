"""Driver unit tests use only mocked service-manager and process observations."""

import asyncio
import os
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.driver_service import _MARKERS, _PROPERTIES, DriverService
from dgx_monarch.studio.operations import Operations
from dgx_monarch.studio.store import Store


@pytest.fixture(autouse=True)
def no_live_service_manager(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("A test attempted a live subprocess")
    monkeypatch.setattr(subprocess, "run", denied)


@pytest.fixture
def driver(tmp_path, monkeypatch):
    unit_root = tmp_path / "units"
    unit_root.mkdir()
    unit = unit_root / "comfyui.service"
    unit.write_text("[Service]\nExecStart=/python /comfy/main.py\n")
    unit.chmod(0o644)
    source_root = tmp_path / "ComfyUI"
    source_root.mkdir()
    for name, markers in _MARKERS.items():
        (source_root / name).write_text("\n".join(markers))
        (source_root / name).chmod(0o644)
    executable = tmp_path / "python3"
    executable.write_bytes(b"fake executable never invoked")
    executable.chmod(0o755)
    service = DriverService(unit.name)
    service.owner_roots = (unit_root,)
    argv = [str(executable), str(source_root / "main.py"), "--listen", "127.0.0.1"]
    fields = dict.fromkeys(_PROPERTIES, "")
    fields.update(Id=unit.name, LoadState="loaded", Transient="no", NeedDaemonReload="no", FragmentPath=str(unit),
                  ExecStart=f"{{ path={executable} ; argv[]={' '.join(argv)} ; ignore_errors=no ; pid=0 ; }}",
                  ActiveState="inactive", SubState="dead", MainPID="0", UnitFileState="disabled", Restart="no", KillMode="control-group")
    monkeypatch.setattr(service, "_show", lambda: deepcopy(fields))
    return service, fields, unit, source_root


def test_owner_unit_and_source_identity_is_serializable(driver):
    service, _, unit, _ = driver
    identity = service.inspect()
    assert identity["role"] == "comfyui_driver"
    assert identity["state"] == "inactive" and identity["process"] is None
    assert identity["config"]["owner_uid"] == os.getuid()
    assert identity["config"]["unit_files"][0]["path"] == str(unit)
    assert len(identity["config"]["source_files"]) == 5
    assert "argv" not in str(identity)


def test_service_manager_read_uses_fixed_property_allowlist(driver, monkeypatch):
    service, fields, _, _ = driver
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="\n".join(f"{key}={value}" for key, value in fields.items()).encode())

    monkeypatch.setattr(subprocess, "run", run)
    assert DriverService._show(service) == fields
    assert calls[0][:4] == ["systemctl", "--user", "show", "--no-pager"]
    assert calls[0][-2:] == ["--", "comfyui.service"]
    fields.pop("MainPID")
    with pytest.raises(StudioError, match="omitted required"):
        DriverService._show(service)


def test_the_service_manager_answer_is_read_by_name_never_by_position(driver, monkeypatch):
    # systemd 255 prints the properties in its own order, not the order asked for.
    service, fields, _, _ = driver
    fields.update(RequiredBy="", RequisiteOf="", TriggeredBy="", KillMode="control-group")
    answer = list(reversed(fields.items()))
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: SimpleNamespace(
        returncode=0, stdout="\n".join(f"{key}={value}" for key, value in answer).encode()))
    assert DriverService._show(service) == fields
    for missing in ("TriggeredBy", "OnFailureOf", "OnSuccessOf", "ConflictedBy", "UpheldBy"):
        answer = [(key, value) for key, value in reversed(fields.items()) if key != missing]
        with pytest.raises(StudioError, match="omitted required"):
            DriverService._show(service)
    answer = [*reversed(fields.items()), ("Unasked", "x")]
    with pytest.raises(StudioError, match="omitted required"):
        DriverService._show(service)


@pytest.mark.parametrize(("name", "unit"), [
    ("TriggeredBy", "comfyui.socket"), ("TriggeredBy", "comfyui-nightly.timer"), ("TriggeredBy", "comfyui.path"),
    ("OnFailureOf", "watchdog.service"), ("OnSuccessOf", "nightly-render.service"), ("OnFailureOf", "alert.target"),
])
def test_a_driver_unit_another_unit_can_start_again_is_refused(driver, name, unit):
    # A trigger, or another unit's OnFailure= or OnSuccess=, would start the driver again after Studio stops it.
    service, fields, _, _ = driver
    fields[name] = unit
    with pytest.raises(StudioError, match="start the driver again"):
        service.inspect()


@pytest.mark.parametrize("name", ["dgxm-worker.service", "--bad.service", "comfy.service;reboot", "../comfy.service"])
def test_worker_and_invalid_unit_names_refused(name):
    with pytest.raises(StudioError):
        DriverService(name)


@pytest.mark.parametrize("name", ["monarch-worker.service", "dgxm-workers.service"])
def test_a_unit_name_of_the_users_own_with_worker_in_it_is_accepted(name):
    # Only the Worker unit the product installs is refused; the command check still refuses the
    # Worker service's own command behind any unit name.
    assert DriverService(name).unit == name


@pytest.mark.parametrize("field,value", [
    ("LoadState", "not-found"), ("Transient", "yes"), ("NeedDaemonReload", "yes"), ("User", "another-owner"),
    ("ActiveState", "failed"), ("SubState", "start"), ("MainPID", "unknown"),
    ("ExecStop", "{ path=/bin/sh ; }"), ("ExecCondition", "{ path=/bin/sh ; }"),
    ("Wants", "monarch-worker.service"), ("PartOf", "other.service"), ("Id", "other.service"),
    ("EnvironmentFiles", "/owner/unbound.env"), ("KillMode", "process"),
    # Another service's PartOf=, BindsTo=, Requires=, Requisite=, Upholds= or Conflicts= naming the driver.
    ("ConsistsOf", "other.service"), ("BoundBy", "other.service"), ("RequiredBy", "other.service"),
    ("RequisiteOf", "other.service"), ("UpheldBy", "other.service"), ("ConflictedBy", "other.service"),
])
def test_foreign_coupled_or_unknown_service_refused(driver, field, value):
    service, fields, _, _ = driver
    fields[field] = value
    with pytest.raises(StudioError):
        service.inspect()


def test_arbitrary_main_script_cannot_claim_comfy_role(driver):
    service, _, _, source_root = driver
    (source_root / "main.py").write_text("print('not ComfyUI')")
    with pytest.raises(StudioError, match="source identity"):
        service.inspect()


def test_unit_outside_owner_directory_and_writable_unit_refused(driver):
    service, fields, unit, _ = driver
    fields["FragmentPath"] = "/etc/systemd/user/comfyui.service"
    with pytest.raises(StudioError, match="current owner"):
        service.inspect()
    fields["FragmentPath"] = str(unit)
    unit.chmod(0o666)
    with pytest.raises(StudioError, match="owner-controlled"):
        service.inspect()


def test_a_reverse_coupling_to_a_target_is_not_a_service_to_protect(driver):
    # An [Install] RequiredBy=default.target names a target, which the adapter leaves alone as before.
    service, fields, _, _ = driver
    fields["RequiredBy"] = "default.target"
    assert service.inspect()["state"] == "inactive"


def test_vendor_dropins_are_recorded_and_other_system_dropins_refused(driver, monkeypatch, tmp_path):
    from dgx_monarch.studio import driver_service

    service, fields, unit, _ = driver
    vendor = tmp_path / "usr-lib-systemd-user" / "service.d"
    vendor.mkdir(parents=True)
    dropin = vendor / "10-timeout-abort.conf"
    dropin.write_text("[Service]\nTimeoutStopFailureMode=abort\n")
    dropin.chmod(0o644)
    monkeypatch.setattr(driver_service, "VENDOR_DIRECTORIES", (tmp_path / "usr-lib-systemd-user",))
    fields["DropInPaths"] = str(dropin)
    identity = service.inspect()
    assert [record["path"] for record in identity["config"]["unit_files"]] == [str(unit), str(dropin)]
    # A changed vendor drop-in invalidates the review like any other unit file.
    dropin.write_text("[Service]\nTimeoutStopFailureMode=kill\n")
    assert service.inspect() != identity
    for elsewhere in ("/etc/systemd/user/service.d/override.conf", "/run/systemd/user/service.d/override.conf"):
        fields["DropInPaths"] = elsewhere
        with pytest.raises(StudioError, match="current owner"):
            service.inspect()
    # Only a drop-in may sit there: the driver's own unit file under a vendor directory is not the owner's.
    vendor_unit = tmp_path / "usr-lib-systemd-user" / unit.name
    vendor_unit.write_text(unit.read_text())
    vendor_unit.chmod(0o644)
    fields.update(DropInPaths="", FragmentPath=str(vendor_unit))
    with pytest.raises(StudioError, match="current owner"):
        service.inspect()


def test_a_unit_under_xdg_config_home_is_the_owner_s_own(tmp_path, monkeypatch):
    from dgx_monarch.studio import driver_service

    config = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    roots = DriverService("comfyui.service").owner_roots
    assert roots[0] == config / "systemd" / "user" and roots[-1].parts[-3:] == (".config", "systemd", "user")
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/config")
    assert DriverService("comfyui.service").owner_roots == roots[-1:]
    assert driver_service.VENDOR_DIRECTORIES[0].as_posix() == "/usr/lib/systemd/user"


def test_a_unit_path_with_parent_parts_is_refused(driver):
    service, fields, unit, _ = driver
    fields["FragmentPath"] = str(unit.parent / "sub" / ".." / unit.name)
    (unit.parent / "sub").mkdir()
    with pytest.raises(StudioError, match="current owner"):
        service.inspect()


def test_each_identity_file_is_read_once_through_its_descriptor(driver, monkeypatch):
    # The markers are checked in the very bytes the review digests; nothing reads the files a second time.
    from pathlib import Path

    service, _, _, _ = driver
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: pytest.fail("a second read by name"))
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: pytest.fail("a read that follows links"))
    assert len(service.inspect()["config"]["source_files"]) == len(_MARKERS)


def test_unit_symlink_refused(driver, tmp_path):
    service, fields, unit, _ = driver
    alias = unit.with_name("alias.service")
    alias.symlink_to(unit)
    fields["FragmentPath"] = str(alias)
    with pytest.raises(StudioError, match="Symlinked"):
        service.inspect()


def test_dropin_and_source_changes_invalidate_review_before_action(driver):
    service, fields, unit, source = driver
    before = service.inspect()
    dropin = unit.parent / "override.conf"
    dropin.write_text("[Service]\nRestart=always\n")
    dropin.chmod(0o644)
    fields["DropInPaths"] = str(dropin)
    with pytest.raises(StudioError, match="changed after review"):
        asyncio.run(service.perform("start", before))
    fields["DropInPaths"] = ""
    (source / "main.py").write_text((source / "main.py").read_text() + "\n# changed\n")
    with pytest.raises(StudioError, match="changed after review"):
        asyncio.run(service.perform("start", before))


def test_start_requires_verified_post_state_and_fixed_argv(driver, monkeypatch):
    service, fields, _, _ = driver
    before = service.inspect()
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["stdin"] == subprocess.DEVNULL
        fields.update(ActiveState="active", SubState="running", MainPID="123", InvocationID="new")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(service, "_process", lambda *args: {"pid": 123, "start_ticks": "111"})
    state, receipt = asyncio.run(service.perform("start", before))
    assert calls == [["systemctl", "--user", "start", "--", "comfyui.service"]]
    assert state == "succeeded" and receipt["verification"] == "verified"
    assert receipt["observed_identity"]["process"]["pid"] == 123


@pytest.mark.parametrize("result", ["unchanged", "timeout", "failed", "changed-unit"])
def test_command_success_alone_is_not_terminal_success(driver, monkeypatch, result):
    service, fields, unit, _ = driver
    before = service.inspect()

    def run(argv, **kwargs):
        if result == "timeout":
            raise subprocess.TimeoutExpired(argv, 30)
        if result == "failed":
            fields.update(ActiveState="failed", SubState="failed")
        if result == "changed-unit":
            unit.write_text(unit.read_text() + "# changed\n")
            fields.update(ActiveState="active", SubState="running", MainPID="123")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(service, "_process", lambda *args: {"pid": 123})
    state, receipt = asyncio.run(service.perform("start", before))
    assert state == "unknown" and receipt["verification"] == "unknown"


def test_restart_requires_new_process_identity(driver, monkeypatch):
    service, fields, _, _ = driver
    fields.update(ActiveState="active", SubState="running", MainPID="123", InvocationID="old")
    monkeypatch.setattr(service, "_process", lambda *args: {"pid": 123, "start_ticks": "same"})
    before = service.inspect()
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    state, _ = asyncio.run(service.perform("restart", before))
    assert state == "unknown"


def test_stop_verifies_stopped_state(driver, monkeypatch):
    service, fields, _, _ = driver
    fields.update(ActiveState="active", SubState="running", MainPID="123", InvocationID="old")
    monkeypatch.setattr(service, "_process", lambda *args: {"pid": 123, "start_ticks": "old"})
    before = service.inspect()

    def run(argv, **kwargs):
        assert argv == ["systemctl", "--user", "stop", "--", "comfyui.service"]
        fields.update(ActiveState="inactive", SubState="dead", MainPID="0", InvocationID="")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    state, receipt = asyncio.run(service.perform("stop", before))
    assert state == "succeeded"
    assert receipt["observed_identity"]["process"] is None


def test_running_process_must_match_command_and_owner_cgroup(driver, monkeypatch):
    service, fields, _, _ = driver
    fields.update(ActiveState="active", SubState="running", MainPID="999999999", ControlGroup="/fake")
    with pytest.raises(StudioError, match="process identity"):
        service.inspect()


def test_operations_persist_review_identity_and_recheck_under_lock(driver, monkeypatch, tmp_path):
    service, _fields, unit, _ = driver
    store = Store(tmp_path / "state")
    operations = Operations(store, object(), allow_management=True, driver_service=service.unit)
    operations.driver_binding = service
    review = operations.preview({"action": "driver.start"})
    assert review["available"] and review["driver_identity"]["config"]["unit"] == service.unit
    unit.write_text(unit.read_text() + "# edited after review\n")

    async def apply():
        operation = operations.apply(review["id"], {"digest": review["digest"], "confirmed": True,
                                                   "idempotency_key": "review-stale-unit"})
        await asyncio.gather(*operations.tasks)
        return store.get("operations", operation["id"])

    result = asyncio.run(apply())
    assert result["state"] == "unknown"
    assert result["receipt"]["error"] == "driver_service_identity"
    store.close()


def test_unconfigured_driver_unavailable(tmp_path):
    store = Store(tmp_path / "state")
    operations = Operations(store, object(), allow_management=True)
    assert all(not row["available"] for row in operations.capabilities() if row["id"].startswith("driver.") and row["id"] != "driver.free")
    store.close()


def exec_start(fields, executable, arguments):
    argv = [str(executable), *arguments]
    fields["ExecStart"] = f"{{ path={executable} ; argv[]={' '.join(argv)} ; ignore_errors=no ; pid=0 ; }}"


def bound(driver, origin, arguments=None):
    """The fixture's recorded unit, read again for a companion that tracks this origin."""
    service, fields, _, source_root = driver
    if arguments is not None:
        exec_start(fields, fields["ExecStart"].split("path=", 1)[1].split(" ;", 1)[0],
                   [str(source_root / "main.py"), *arguments])
    service.origin = origin
    return service


@pytest.mark.parametrize(("arguments", "origin"), [
    (["--listen", "127.0.0.1"], "http://127.0.0.1:8188"),
    ([], "http://127.0.0.1:8188"),
    ([], "http://localhost:8188"),
    (["--listen"], "http://127.0.0.1:8188"),
    (["--listen"], "http://[::1]:8188"),
    (["--listen=0.0.0.0", "--port=8190"], "http://127.0.0.1:8190"),
    (["--listen=127.0.0.1,::1", "--port", "8191"], "http://[::1]:8191"),
    (["--tls-keyfile", "/k.pem", "--tls-certfile", "/c.pem"], "https://127.0.0.1:8188"),
])
def test_driver_unit_serving_the_driver_origin_is_accepted(driver, arguments, origin):
    identity = bound(driver, origin, arguments).inspect()
    assert identity["config"]["listen"]["port"] == int(origin.rsplit(":", 1)[1])


@pytest.mark.parametrize(("arguments", "origin"), [
    (["--listen", "127.0.0.1"], "http://127.0.0.1:8189"),
    (["--listen", "127.0.0.1"], "http://192.0.2.10:8188"),
    (["--listen", "127.0.0.1"], "http://comfy.example:8188"),
    (["--listen"], "http://192.0.2.10:8188"),
    (["--listen=0.0.0.0"], "http://[::1]:8188"),
    ([], "https://127.0.0.1:8188"),
    (["--tls-keyfile", "/k.pem", "--tls-certfile", "/c.pem"], "http://127.0.0.1:8188"),
])
def test_driver_unit_that_serves_another_origin_is_refused(driver, arguments, origin):
    with pytest.raises(StudioError) as caught:
        bound(driver, origin, arguments).inspect()
    assert caught.value.code == "driver_service_identity" and "not the --driver origin" in str(caught.value)


@pytest.mark.parametrize("arguments", [["--lis=0.0.0.0"], ["--po", "8188"], ["--port"], ["--port", "--listen"],
                                       ["--port", "http"], ["--port=0"], ["--listen="]])
def test_ambiguous_or_malformed_listen_options_are_refused(driver, arguments):
    with pytest.raises(StudioError) as caught:
        bound(driver, "http://127.0.0.1:8188", arguments).inspect()
    assert caught.value.code == "driver_service_identity"


def test_operations_tie_the_driver_service_to_the_companion_origin(tmp_path):
    store = Store(tmp_path / "state")
    operations = Operations(store, SimpleNamespace(origin="http://127.0.0.1:8190"), allow_management=True,
                            driver_service="comfyui.service")
    assert operations.driver_binding.origin == "http://127.0.0.1:8190"
    store.close()


def test_listen_change_after_review_invalidates_the_driver_review(driver, monkeypatch):
    service = bound(driver, "http://127.0.0.1:8188", ["--listen", "127.0.0.1"])
    before = service.inspect()
    _, fields, _, source_root = driver
    exec_start(fields, before["config"]["executable"], [str(source_root / "main.py"), "--listen", "127.0.0.1", "--port", "8188"])
    with pytest.raises(StudioError, match="changed after review"):
        asyncio.run(service.perform("start", before))


def test_group_write_counts_only_when_the_group_holds_another_user(driver, monkeypatch):
    import pwd

    from dgx_monarch.studio import driver_service

    service, _, unit, source_root = driver
    service.origin = "http://127.0.0.1:8188"
    for path in (unit, *(source_root / name for name in _MARKERS)):
        path.chmod(0o664)  # A umask 002 install with a group of just the owner.
    owner = pwd.getpwuid(os.getuid()).pw_name
    group_id = unit.stat().st_gid
    monkeypatch.setattr(driver_service.pwd, "getpwall", lambda: [SimpleNamespace(pw_name=owner, pw_gid=group_id)])
    monkeypatch.setattr(driver_service.grp, "getgrgid", lambda gid: SimpleNamespace(gr_mem=[]))
    assert service.inspect()["config"]["unit_files"][0]["mode"] & 0o020
    monkeypatch.setattr(driver_service.grp, "getgrgid", lambda gid: SimpleNamespace(gr_mem=[owner, "another-user"]))
    with pytest.raises(StudioError, match="owner-controlled"):
        service.inspect()
    monkeypatch.setattr(driver_service.grp, "getgrgid", lambda gid: (_ for _ in ()).throw(KeyError(gid)))
    with pytest.raises(StudioError, match="owner-controlled"):
        service.inspect()


@pytest.mark.parametrize("change", ["origin", "coupling", "unchanged"])
def test_manual_stop_rechecks_the_active_binding_without_a_queue_request(driver, monkeypatch, change):
    import socket

    from dgx_monarch.studio import comfy

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected transport or process")

    monkeypatch.setattr(comfy.aiohttp.ClientSession, "request", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    for name in ("kill", "killpg", "system"):
        monkeypatch.setattr(os, name, unexpected)
    address = "192.0.2.15"
    service = bound(driver, f"http://{address}:8421", ["--listen", address, "--port", "8421"])
    _, fields, _, root = driver
    fields.update(ActiveState="active", SubState="running", MainPID="901", InvocationID="reviewed")
    monkeypatch.setattr(service, "_process", lambda *args: {"pid": 901, "start_ticks": 7})
    reviewed = service.inspect()
    commands = []

    def command(argv, **kwargs):
        commands.append(argv)
        fields.update(ActiveState="inactive", SubState="dead", MainPID="0", InvocationID="")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", command)
    if change == "origin":
        exec_start(fields, reviewed["config"]["executable"],
                   [str(root / "main.py"), "--listen", address, "--port", "8422"])
    elif change == "coupling":
        fields["RequiredBy"] = "dependent.service"
    else:
        state, receipt = asyncio.run(service.perform("stop", reviewed))
        assert commands == [["systemctl", "--user", "stop", "--", service.unit]]
        assert state == "succeeded" and receipt["verification"] == "verified"
        return
    with pytest.raises(StudioError) as refused:
        asyncio.run(service.perform("stop", reviewed))
    assert refused.value.code == "driver_service_identity" and not commands
    assert ("not the --driver origin" if change == "origin" else "coupled") in str(refused.value)


def test_driver_service_refuses_writable_interpreter_ancestors_and_untrusted_symlink_hop(driver, tmp_path, monkeypatch):
    """DriverService.inspect walks interpreter symlinks and refuses writable pyvenv parents or non-sticky ancestors."""
    service, fields, _, source_root = driver
    anc = tmp_path / "anc"
    venv_bin = anc / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    real_py = tmp_path / "real-driver-python"
    real_py.write_text("synthetic interpreter")
    real_py.chmod(0o755)
    link_py = venv_bin / "python"
    link_py.symlink_to(real_py)
    exec_start(fields, str(link_py), [str(source_root / "main.py"), "--listen", "127.0.0.1"])

    assert service.inspect()["config"]["interpreter"] == str(real_py)

    for target_dir in (venv_bin, venv_bin.parent):
        for bad_mode in (0o777, 0o1777):
            target_dir.chmod(bad_mode)
            try:
                with pytest.raises(StudioError, match="Driver Python interpreter is not owner-controlled"):
                    service.inspect()
            finally:
                target_dir.chmod(0o755)

    anc.chmod(0o777)
    try:
        with pytest.raises(StudioError, match="Driver Python interpreter is not owner-controlled"):
            service.inspect()
    finally:
        anc.chmod(0o755)

    from pathlib import Path

    orig_lstat = Path.lstat

    def _foreign_symlink(self: Path):
        st = orig_lstat(self)
        if self == link_py:
            return os.stat_result((
                st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 65534, st.st_gid,
                st.st_size, st.st_atime, st.st_mtime, st.st_ctime,
            ))
        return st

    monkeypatch.setattr(Path, "lstat", _foreign_symlink)
    with pytest.raises(StudioError, match="Driver Python interpreter is not owner-controlled"):
        service.inspect()
    monkeypatch.setattr(Path, "lstat", orig_lstat)

    # DriverService validates pyvenv.cfg (writable, symlinked, untrusted home) and binds it in config_digest.
    good_home = tmp_path / "driver-base" / "bin"
    good_home.mkdir(parents=True)
    cfg = venv_bin.parent / "pyvenv.cfg"
    cfg.write_text(f"home = {good_home}\n")
    cfg.chmod(0o644)
    reviewed = service.inspect()
    assert reviewed["config"]["interpreter_environment"][1]["sha256"]

    cfg.write_text(f"home = {good_home}\ninclude-system-site-packages = true\n")
    with pytest.raises(StudioError, match="changed after review"):
        asyncio.run(service.perform("start", reviewed))

    cfg.chmod(0o666)
    with pytest.raises(StudioError, match="not owner-controlled"):
        service.inspect()
    cfg.chmod(0o644)

    bad_home = tmp_path / "driver-bad-base" / "bin"
    bad_home.mkdir(parents=True)
    bad_home.chmod(0o777)
    try:
        cfg.write_text(f"home = {bad_home}\n")
        with pytest.raises(StudioError, match="not owner-controlled"):
            service.inspect()
    finally:
        bad_home.chmod(0o755)

    cfg.write_text(f"home = {good_home.parent}/./bin\n")
    with pytest.raises(StudioError, match="invalid path"):
        service.inspect()

    cfg.unlink()
    alt_cfg = tmp_path / "alt-pyvenv.cfg"
    alt_cfg.write_text(f"home = {good_home}\n")
    alt_cfg.chmod(0o644)
    cfg.symlink_to(alt_cfg)
    with pytest.raises(StudioError, match="not owner-controlled"):
        service.inspect()
