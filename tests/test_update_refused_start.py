"""A target release whose Workers do not start, under this updater and that of 1.4.0.

Either updater stops by this update's record before it puts the old release back, and the stop of the old
Workers removed the record that was there. A refused start must therefore leave one on every host, or every
Worker stays stopped.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import dgx_monarch
from dgx_monarch.cli import lifecycle, lifecycle_generation, update_release, update_worker_lifecycle
from dgx_monarch.cli.update_command import SystemUpdateOps
from dgx_monarch.cli.update_release_types import ReleaseMetadata, ReleaseSlot
from dgx_monarch.cli.update_transaction import execute_verified_update
from dgx_monarch.cli.update_types import (
    ActivitySnapshot,
    Certainty,
    OperationResult,
    RepoSnapshot,
    StagedRelease,
    UpdatePreconditionError,
    UpdateRequest,
)
from dgx_monarch.config import ClusterConfig, HostConfig, load_cluster_config

HERE = Path(dgx_monarch.__file__).parents[1]
RELEASE_1_4_0 = "46749f09c9090cc83611a7571b2893b4cdaf689e"  # the commit of the tag v1.4.0
GENERATION = "u-222222222222-0123456789abcdef"
ADDRESS = "tcp://127.0.0.1:26691"
MARKER = Path(".local/state/dgx-monarch/worker-generation")

# The updater's own transaction and its own stop by record. What it does to a release slot or to a unit that
# systemd runs is only written down: argv is the target's source, the updater's config and the target's config.
UPDATER = r"""
import json, os, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from dgx_monarch.cli import update_transaction, update_worker_lifecycle as life
from dgx_monarch.cli.update_release_types import ReleaseMetadata, ReleaseSlot
from dgx_monarch.cli.update_types import ActivitySnapshot, Certainty, OperationResult, RepoSnapshot, StagedRelease, UpdateRequest
from dgx_monarch.config import load_cluster_config
target, own_config, target_config, token = sys.argv[1:]
sha, source, deps = "2" * 40, "3" * 64, "4" * 64
config = load_cluster_config(own_config)
meta = ReleaseMetadata(sha, "9.9.9", "0.8.0", source, deps)
staged = StagedRelease(sha, "9.9.9", "0.8.0", source, deps, True, True, True, True, 1, 1, 1)
releases = SimpleNamespace(slot=ReleaseSlot(token, Path.home(), Path(target), meta, prior_metadata=meta, remote_activated=True))
done, child = [], []
def step(name):
    done.append(name)
    return OperationResult(Certainty.SUCCEEDED)
def stop_old():
    (Path.home() / ".local/state/dgx-monarch/worker-generation").unlink()  # as the updater's stop on the host does
    return step("old Workers stopped")
def start_target(_staged):
    ran = subprocess.run([sys.executable, "-c", life.start_script(), target_config, token],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": target})
    child.extend([ran.returncode, ran.stdout + ran.stderr])
    return life.operation_from_exit(ran.returncode)
ops = SimpleNamespace(
    resolve_target=lambda _ref: sha, repo_snapshot=lambda _sha: RepoSnapshot("1" * 40, True, True),
    activity_snapshot=lambda: ActivitySnapshot(False, False, 0, 0), stage=lambda _sha: staged,
    recheck_dependencies=lambda: None, stop_workers=stop_old, activate=lambda _s: step("target active"),
    start_target_workers=start_target, stop_started_workers=lambda s: life.stop_active_generation(config, releases, s),
    compensate=lambda _s: step("old release back"), start_prior_workers=lambda _s: step("old Workers started"),
    cleanup_stage=lambda _s: step("stage removed"))
result = update_transaction.execute_verified_update(UpdateRequest(assume_yes=True), ops)
print(json.dumps({"code": result.code, "exit": result.exit_code, "done": done, "child": child}))
"""


@pytest.fixture(scope="module")
def release_1_4_0(tmp_path_factory) -> Path:
    repo = Path(__file__).resolve().parents[1]
    packed = subprocess.run(["git", "-C", str(repo), "archive", RELEASE_1_4_0, "src/dgx_monarch"],
                            capture_output=True, timeout=60)
    if packed.returncode != 0:
        assert not os.environ.get("CI"), "the CI checkout needs the full history (fetch-depth: 0)"
        pytest.skip("this source tree does not hold the commit of 1.4.0")
    root = tmp_path_factory.mktemp("release-1-4-0")
    with tarfile.open(fileobj=io.BytesIO(packed.stdout)) as tar:
        tar.extractall(root, filter="data")
    return root / "src"


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """This machine as a Worker host with a home of its own, no systemd and no actor sweep."""
    home, tools = tmp_path / "home", tmp_path / "tools"
    (home / MARKER.parent).mkdir(parents=True, mode=0o700)
    for folder in (home / ".local", home / ".local/state"):
        folder.chmod(0o700)
    (home / MARKER).write_text("the old Workers' record\n", encoding="utf-8")
    tools.mkdir()
    for name, body in {
        "systemctl": "exit 0",
        # The sweep looks at every process of this account: here it finds a package without one.
        "python": f'case " $* " in *" dgx_monarch.cli.actor_reaper "*) exit 0;; esac\nexec "{sys.executable}" "$@"',
    }.items():
        (tools / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (tools / name).chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    return home


def _toml(host: Path, *, cluster: str = 'transport_security = "trusted_fabric"', entry: str = "", more: str = "") -> str:
    return (f'[cluster]\n{cluster}\npython = "{host.parent / "tools/python"}"\n\n'
            f'[[hosts]]\nname = "localhost"\naddress = "{ADDRESS}"\n{entry}\n{more}')


def _another_accounts_loop(host: Path) -> None:
    """A process of another account answers for the address, before, during and after the start."""
    tools = host.parent / "tools"
    for name, answer in {
        "pgrep": 'case " $* " in *" -u "*) ;; *) echo 1; exit 0;; esac\nexec /usr/bin/pgrep "$@"',
        "awk": 'case "$*" in *Uid:*/proc/1/status*) echo 4242; exit 0;; esac\nexec /usr/bin/awk "$@"',
    }.items():
        (tools / name).write_text(f"#!/bin/sh\n{answer}\n", encoding="utf-8")
        (tools / name).chmod(0o700)


def _foreign_source(host: Path) -> None:
    live = host / ".local/share/dgx-monarch/src"
    live.parent.mkdir(parents=True)
    live.symlink_to(host / "elsewhere")


REFUSED = {
    # The updater's config, the target's, what is on the host, and what the target says.
    "a file the target does not load": (
        {}, {"more": "[fabric.own]\nNCCL_IB_TIMEOUT = inf\n"}, None, "NCCL_IB_TIMEOUT must be a finite number"),
    "a host field the target does not take": (
        {}, {"entry": "gpus = 0"}, None, "gpus must be a positive integer"),
    "a fabric that is not acknowledged": (
        {"cluster": ""}, {"cluster": ""}, None, "refusing to start the worker service"),
    "a source link that is not ours": ({}, {}, _foreign_source, "FAILED_SOURCE_LAYOUT"),
    "another account's loop on the address": ({}, {}, _another_accounts_loop, "REFUSED_FOREIGN_ACCOUNT_LOOP"),
}


@pytest.mark.parametrize("updater", ["1.4.0", "this release"])
@pytest.mark.parametrize("why", REFUSED)
def test_a_refused_start_puts_the_old_release_back(request, tmp_path: Path, host: Path, updater: str, why: str):
    own, target, prepare, said = REFUSED[why]
    source = request.getfixturevalue("release_1_4_0") if updater == "1.4.0" else HERE
    for name, fields in (("own.toml", own), ("target.toml", target)):
        (tmp_path / name).write_text(_toml(host, **fields), encoding="utf-8")
    if prepare is not None:
        prepare(host)
    ran = subprocess.run(
        [sys.executable, "-c", UPDATER, str(HERE), str(tmp_path / "own.toml"), str(tmp_path / "target.toml"), GENERATION],
        capture_output=True, text=True, timeout=120, cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(source)})
    assert ran.returncode == 0, ran.stderr
    ended = json.loads(ran.stdout.splitlines()[-1])
    assert (ended["code"], ended["exit"]) == ("start_failed", 1), ended
    # The stop of 1.4.0 counts the loops of every account, so while another account's loop runs it proves nothing.
    restored = not (updater == "1.4.0" and prepare is _another_accounts_loop)
    assert ended["done"] == ["old Workers stopped", "target active", *(
        ["old release back", "old Workers started", "stage removed"] if restored else [])], (ended, ran.stdout)
    assert ended["child"][0] == 1 and said in ended["child"][1]


@pytest.mark.parametrize(("fields", "said"), [
    ({"more": "[fabric.own]\nNCCL_IB_TIMEOUT = inf\n"}, "config error: "),
    ({"cluster": ""}, "refusing to start the worker service"),
    ({"entry": 'ssh_user = "someone-else"'}, "names SSH user someone-else"),
], ids=["file", "fabric", "other-account"])
def test_this_updater_asks_the_same_while_nothing_has_changed(tmp_path: Path, host: Path, capfd, fields: dict, said: str):
    config = tmp_path / "cluster.toml"
    config.write_text(_toml(host, **fields), encoding="utf-8")
    with pytest.raises(UpdatePreconditionError) as refused:
        update_worker_lifecycle.require_target_config(HERE, config, tmp_path, subprocess.run)
    assert refused.value.code == "target_config_refused" and said in capfd.readouterr().err
    config.write_text(_toml(host), encoding="utf-8")
    update_worker_lifecycle.require_target_config(HERE, config, tmp_path, subprocess.run)
    assert (host / MARKER).read_text() == "the old Workers' record\n"


@pytest.mark.parametrize(("entry", "cluster"), [
    ("", 'python = ""'), ("", 'ssh_key = "~nobody_here/key"'), ('ssh_user = "-oProxyCommand=x"', ""),
], ids=["python", "ssh_key", "ssh_user"])
def test_a_refused_file_whose_way_to_the_hosts_is_bad_too_ends_unknown(
        tmp_path: Path, host: Path, capsys, entry: str, cluster: str):
    config = tmp_path / "cluster.toml"
    text = _toml(host, entry=entry, cluster=cluster)
    if "python" in cluster:
        text = text.replace(f'python = "{host.parent / "tools/python"}"\n', "")
    config.write_text(text, encoding="utf-8")
    assert update_worker_lifecycle.start_target_main(str(config), GENERATION) == 75
    said = capsys.readouterr().out
    assert "no Worker was started" in said and "the hosts in cluster.toml: UNKNOWN" in said
    assert (host / MARKER).read_text() == "the old Workers' record\n"


@pytest.mark.parametrize("lost", ["exit 255", "exit 1", "no answer", "a name that does not resolve"])
def test_a_host_without_the_record_leaves_a_refused_start_unknown(monkeypatch, tmp_path: Path, capsys, lost: str):
    """The other host has its record; for this one the updater must not go on to the old release."""
    hosts = (HostConfig("worker-a", "tcp://192.0.2.2:26600"), HostConfig("worker-b", "tcp://192.0.2.3:26600"))
    asked = []

    def run(argv, **_kwargs):
        asked.append(argv)
        if argv[-3] == "worker-a":
            return subprocess.CompletedProcess(argv, 0, "GENERATION_SETTLED\n", "")
        if lost == "no answer":
            raise subprocess.TimeoutExpired("ssh", 30)
        return subprocess.CompletedProcess(argv, 255 if lost == "exit 255" else 1, "", "")

    unresolved = lost.startswith("a name")
    monkeypatch.setattr(lifecycle, "_is_local", lambda host: None if unresolved and host.name == "worker-b" else False)
    monkeypatch.setattr(lifecycle, "_ssh_base", lambda _config, host: ["ssh", host.name])
    monkeypatch.setattr(lifecycle.subprocess, "run", run)
    config = ClusterConfig(hosts=hosts)  # no acknowledged fabric, so `up` refuses before its first host
    monkeypatch.setattr("dgx_monarch.config.load_cluster_config", lambda _path: config)
    assert update_worker_lifecycle.start_target_main(str(tmp_path / "cluster.toml"), GENERATION) == 75
    said = capsys.readouterr().out
    assert "refusing to start" in said and "worker-b: UNKNOWN" in said and "worker-a" not in said
    assert len(asked) == (1 if unresolved else 2)


def _running_loop() -> tuple[subprocess.Popen, str]:
    """A process that reads as this account's Worker loop on ADDRESS, and the record of this update for it."""
    loop = subprocess.Popen([sys.executable, "-c", "import time; print(flush=True); time.sleep(60)",
                             "-m", "dgx_monarch.cli.worker_loop", "--address", ADDRESS], stdout=subprocess.PIPE)
    loop.stdout.readline()
    born = Path(f"/proc/{loop.pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return loop, f"{lifecycle_generation.GENERATION_FORMAT}\n{GENERATION}\n{boot}\n{loop.pid}:{born}\n"


@pytest.mark.parametrize("ours", [True, False], ids=["started-by-this-update", "another-loop"])
def test_the_record_of_a_running_worker_is_never_replaced(tmp_path: Path, host: Path, ours: bool):
    """One host can be up when another refuses: its record names its loop, by which the updater stops it."""
    entry = HostConfig("localhost", ADDRESS)
    loop, record = _running_loop()
    try:
        if ours:
            (host / MARKER).write_text(record, encoding="utf-8")
            (host / MARKER).chmod(0o600)
        config = ClusterConfig(hosts=(entry,), python_bin=str(host.parent / "tools/python"))
        code = update_worker_lifecycle._refused_start(lambda: config, GENERATION)
        assert code == (1 if ours else 75)
        assert (host / MARKER).read_text() == (record if ours else "the old Workers' record\n")
        assert loop.poll() is None
    finally:
        loop.kill()
        loop.wait()


def test_one_host_that_refuses_beside_one_that_started_leaves_both_to_the_updaters_stop(
        monkeypatch, tmp_path: Path, host: Path):
    second = tmp_path / "second"
    (second / "home" / MARKER.parent).mkdir(parents=True, mode=0o700)
    for folder in (second / "home/.local", second / "home/.local/state"):
        folder.chmod(0o700)
    (second / "tools").mkdir()
    for name in ("systemctl", "python"):
        (second / "tools" / name).symlink_to(host.parent / "tools" / name)
    _another_accounts_loop(second / "home")
    config = ClusterConfig(
        hosts=(HostConfig("localhost", ADDRESS), HostConfig("worker-b", "tcp://192.0.2.3:26691")),
        python_bin=str(host.parent / "tools/python"), transport_security="trusted_fabric")
    monkeypatch.setattr(lifecycle, "_is_local", lambda entry: entry.name == "localhost")
    monkeypatch.setattr(lifecycle, "_ssh_base", lambda *_: [
        "env", f"HOME={second / 'home'}", f"PATH={second / 'tools'}{os.pathsep}{os.environ['PATH']}"])
    monkeypatch.setattr("dgx_monarch.config.load_cluster_config", lambda _path: config)
    monkeypatch.setattr(lifecycle, "up", lambda *_args, **_kwargs: False)
    loop, record = _running_loop()
    try:
        (host / MARKER).write_text(record, encoding="utf-8")
        (host / MARKER).chmod(0o600)
        assert update_worker_lifecycle.start_target_main(str(tmp_path / "cluster.toml"), GENERATION) == 1
        assert (second / "home" / MARKER).read_text().splitlines()[1::2] == [GENERATION, "0:0"]
        assert lifecycle.down_if_generation(config, GENERATION) is True
        assert loop.wait(timeout=10) != 0
    finally:
        loop.kill()
        loop.wait()


@pytest.mark.parametrize(("when", "code"), [
    ("the hosts are switched", "start_failed"), ("the doctor runs", "doctor_failed"),
    ("the smoke begins", "cluster_smoke_failed"), ("the smoke runs", "readback_mismatch"),
])
def test_a_saved_cluster_toml_still_lets_the_old_workers_start_when(
        tmp_path: Path, host: Path, capfd, when: str, code: str):
    """The old Workers need only their own units and the config in memory, so the save does not leave them stopped."""
    path = tmp_path / "cluster.toml"
    path.write_text(_toml(host), encoding="utf-8")
    sha, source, deps = "2" * 40, "3" * 64, "4" * 64
    meta = ReleaseMetadata(sha, "9.9.9", "0.8.0", source, deps)
    slot = ReleaseSlot(GENERATION, tmp_path, tmp_path, meta, prior_metadata=meta, remote_activated=True)
    ok, stops, prior = OperationResult(Certainty.SUCCEEDED), [], []
    releases = SimpleNamespace(slot=slot, start_prior_workers=lambda generation: prior.append(generation) or ok)
    real = SystemUpdateOps(tmp_path, load_cluster_config(path), release_manager=releases,
                           pin_transition=SimpleNamespace())

    def save():
        path.write_text(_toml(host) + "# saved while the update runs\n", encoding="utf-8")

    def stop_old():
        (host / MARKER).unlink()
        return ok

    def activate(_staged):
        if when == "the hosts are switched":
            save()
        return ok

    def start(staged):
        if when == "the hosts are switched":
            return real.start_target_workers(staged)
        assert update_worker_lifecycle._refused_start(lambda: real.config, GENERATION) == 1  # the record, and no loop
        return ok

    def doctor():
        if when == "the doctor runs":
            save()
            return real.doctor()
        return ok

    def smoke(staged):
        save()
        # Saved later, it changes nothing for the smoke, which asked before it began, and passes.
        return real.cluster_smoke(staged) if when == "the smoke begins" else ok

    def compensate(_staged):
        slot.remote_activated = False
        return ok

    def stop(staged):
        stops.append(real.stop_started_workers(staged))
        return stops[-1]

    result = execute_verified_update(UpdateRequest(assume_yes=True), SimpleNamespace(
        resolve_target=lambda _ref: sha, repo_snapshot=lambda _sha: RepoSnapshot("1" * 40, True, True),
        activity_snapshot=lambda: ActivitySnapshot(False, False, 0, 0), recheck_dependencies=lambda: None,
        stage=lambda _sha: StagedRelease(sha, "9.9.9", "0.8.0", source, deps, True, True, True, True, 1, 1, 1),
        stop_workers=stop_old, activate=activate, start_target_workers=start, doctor=doctor,
        cluster_smoke=smoke, exact_readback=real.exact_readback, stop_started_workers=stop, compensate=compensate, start_prior_workers=real.start_prior_workers,
        cleanup_stage=lambda _staged: ok))
    assert result.code == code
    assert "Every host runs the old release again with its Worker" in result.message
    assert ", because the cluster config file changed or could not be read. " in result.message
    assert [stopped.certainty for stopped in stops] == [Certainty.SUCCEEDED] and prior == [GENERATION]
    said = capfd.readouterr()
    assert ("localhost: the new release's Worker was not started, because cluster.toml changed" in said.err) is (
        code == "start_failed")
    assert "the old release's Workers start with the settings from before the update. " in said.err
    assert "UNKNOWN" not in said.out


@pytest.mark.parametrize("fault", [BrokenPipeError(), ValueError("I/O operation on closed file")], ids=["gone", "closed"])
def test_a_lost_terminal_does_not_keep_the_old_workers_stopped(monkeypatch, tmp_path: Path, host: Path, fault):
    """The lines about a changed cluster.toml come before the record and before the old Workers' start."""
    path = tmp_path / "cluster.toml"
    path.write_text(_toml(host), encoding="utf-8")
    meta = ReleaseMetadata("2" * 40, "9.9.9", "0.8.0", "3" * 64, "4" * 64)
    slot = ReleaseSlot(GENERATION, tmp_path, tmp_path, meta, prior_metadata=meta, remote_activated=True)
    releases = SimpleNamespace(slot=slot, start_prior_workers=lambda _generation: OperationResult(Certainty.SUCCEEDED))
    real = SystemUpdateOps(tmp_path, load_cluster_config(path), release_manager=releases,
                           pin_transition=SimpleNamespace())
    staged = StagedRelease(meta.target_sha, meta.version, meta.torchmonarch_pin, meta.source_manifest,
                           meta.dependency_manifest, True, True, True, True, 1, 1, 1)
    path.write_text(_toml(host) + "# saved while the update runs\n", encoding="utf-8")
    (host / MARKER).unlink()

    class Lost(io.TextIOBase):
        def write(self, _text):
            raise fault

    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", Lost())
        assert real.start_target_workers(staged).certainty is Certainty.FAILED
        slot.remote_activated = False
        assert real.start_prior_workers(staged).certainty is Certainty.SUCCEEDED


@pytest.mark.parametrize("fault", [OSError("no route"), KeyboardInterrupt()], ids=["no-answer", "ctrl-c"])
def test_a_record_the_updater_cannot_write_is_unknown_and_ctrl_c_still_ends_it(monkeypatch, fault: BaseException):
    def run(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(lifecycle, "run_on_host", run)
    config = ClusterConfig(hosts=(HostConfig("localhost", ADDRESS),))
    if isinstance(fault, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            update_worker_lifecycle.refused_by_changed_config(config, GENERATION)
    else:
        assert update_worker_lifecycle.refused_by_changed_config(config, GENERATION).certainty is Certainty.UNKNOWN


@pytest.mark.parametrize(("answer", "code"), [
    ("another account", "worker_address_taken"), ("no lookup", "worker_address_unread"), ("nothing", None),
    ("silence", None),
])
def test_staging_asks_for_another_accounts_loop_before_it_builds_or_stops_anything(
        monkeypatch, tmp_path: Path, host: Path, capsys, answer: str, code: str | None):
    if answer == "another account":
        _another_accounts_loop(host)
    elif answer == "no lookup":
        (host.parent / "tools/pgrep").write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
        (host.parent / "tools/pgrep").chmod(0o700)
    elif answer == "silence":
        def silent(*_args, **_kwargs):
            raise subprocess.TimeoutExpired("ssh", 30)
        monkeypatch.setattr(lifecycle, "run_on_host", silent)

    def built(argv, **_kwargs):
        raise RuntimeError("the build began")

    path = tmp_path / "cluster.toml"
    path.write_text(_toml(host), encoding="utf-8")
    manager = update_release.ReleaseManager(load_cluster_config(path), command_runner=built, state_root=tmp_path / "state")
    with pytest.raises(RuntimeError) as ended:
        manager.prepare(tmp_path, ReleaseMetadata("2" * 40, "9.9.9", "0.8.0", "3" * 64, "4" * 64))
    said = capsys.readouterr().err
    if code is None:
        assert str(ended.value) == "the build began" and said == ""
    else:
        assert isinstance(ended.value, UpdatePreconditionError) and ended.value.code == code
        assert "localhost: " in said and "no Worker was stopped" in ended.value.message
    assert manager.cleanup().certainty is Certainty.SUCCEEDED  # so the update ends as failed, not partial
    assert (host / MARKER).read_text() == "the old Workers' record\n"


def _systemctl(host: Path, body: str) -> None:
    unit = host / ".config/systemd/user/dgxm-worker.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("# dgxm-managed-unit-v1\n", encoding="utf-8")
    (host.parent / "tools/systemctl").write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    (host.parent / "tools/systemctl").chmod(0o700)


def _drop_in(host: Path) -> None:
    shown = f"LoadState=loaded\\nFragmentPath={host}/.config/systemd/user/dgxm-worker.service\\nDropInPaths={host}/a.conf"
    _systemctl(host, f'case " $* " in *" show "*) printf "{shown}\\n";; esac')


@pytest.mark.parametrize(("change", "code", "said"), [
    (_another_accounts_loop, "worker_address_taken", "REFUSED_FOREIGN_ACCOUNT_LOOP"),
    (_drop_in, "worker_start_refused", "a.conf"),
    (lambda host: _systemctl(host, "exit 1"), "worker_start_unread", "the systemd user manager did not answer"),
    (subprocess.TimeoutExpired("ssh", 30), "worker_start_unread", "no answer (TimeoutExpired)"),
    (OSError("no route"), "worker_start_unread", "no answer (OSError)"),
    (None, "stop_failed", ""),
], ids=["another-account", "drop-in", "no-manager", "timeout", "no-route", "nothing"])
def test_what_a_start_refuses_is_asked_again_right_before_the_first_stop(
        monkeypatch, tmp_path: Path, host: Path, capfd, change, code: str, said: str):
    """The user can answer the question to go on much later than the staging looked."""
    path = tmp_path / "cluster.toml"
    path.write_text(_toml(host), encoding="utf-8")
    sha, source, deps = "2" * 40, "3" * 64, "4" * 64
    config = load_cluster_config(path)
    real = SystemUpdateOps(tmp_path, config, release_manager=update_release.ReleaseManager(config, state_root=tmp_path / "state"),
                           pin_transition=SimpleNamespace(target_dependency_contract={}))
    real._dependency_roots = ()
    monkeypatch.setattr("dgx_monarch.cli.update_command._candidate_dependencies_available", lambda *_: True)
    done = []

    def confirm(_staged):
        if isinstance(change, Exception):
            def silent(*_args, **_kwargs):
                raise change
            monkeypatch.setattr(lifecycle, "run_on_host", silent)
        elif change is not None:
            change(host)
        return True

    def step(name, certainty=Certainty.SUCCEEDED):
        return lambda *_: done.append(name) or OperationResult(certainty)

    result = execute_verified_update(UpdateRequest(), SimpleNamespace(
        resolve_target=lambda _ref: sha, repo_snapshot=lambda _sha: RepoSnapshot("1" * 40, True, True),
        activity_snapshot=lambda: ActivitySnapshot(False, False, 0, 0), confirm=confirm,
        stage=lambda _sha: StagedRelease(sha, "9.9.9", "0.8.0", source, deps, True, True, True, True, 1, 1, 1),
        recheck_dependencies=real.recheck_dependencies, stop_workers=step("old Workers stopped", Certainty.FAILED),
        cleanup_stage=step("stage removed")))
    assert (result.code, result.receipt["status"]) == (code, "failed"), result
    assert done == [*(["old Workers stopped"] if change is None else []), "stage removed"]
    shown = capfd.readouterr().err
    assert said in shown and ("localhost: " in shown) is (change is not None)
    assert (host / MARKER).read_text() == "the old Workers' record\n"


def test_the_question_before_the_first_stop_goes_to_every_host(tmp_path: Path):
    hosts = tuple(HostConfig(f"worker-{n}", f"tcp://192.0.2.{n}:26600") for n in (1, 2, 3))
    asked = []

    def run(_config, entry, script, _timeout):
        asked.append(entry.name)
        assert "daemon-reload" in script and "lifecycle.lock" in script
        return subprocess.CompletedProcess([], 255 if entry.name == "worker-3" else 0, "", "")

    manager = update_release.ReleaseManager(ClusterConfig(hosts=hosts), host_runner=run, state_root=tmp_path)
    with pytest.raises(UpdatePreconditionError) as refused:
        manager.require_start_checks()
    assert refused.value.code == "worker_start_unread" and asked == ["worker-1", "worker-2", "worker-3"]
