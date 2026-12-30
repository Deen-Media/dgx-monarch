from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dgx_monarch.cli import lifecycle
from dgx_monarch.cli import setup_services_platform as platform
from dgx_monarch.cli import setup_services_scripts as scripts
from dgx_monarch.cli.lifecycle_generation import GENERATION_FORMAT, GENERATION_MARKER_REL
from dgx_monarch.cli.lifecycle_lock import locked_script
from dgx_monarch.cli.lifecycle_managed import managed_source_probe
from dgx_monarch.cli.setup_services import ActivitySnapshot, SetupServiceRequest
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.runtime_provenance import dgx_source_manifest_sha256

TOKEN = "s-" + "c" * 16
UPDATE_TOKEN = "u-" + "b" * 12 + "-" + "e" * 16
BOOT_ID = "11111111-2222-3333-4444-555555555555"
SOURCE = (Path(__file__).parents[1] / "src/dgx_monarch").resolve()


def _run(script: str, env: dict[str, str], *, timeout: int = 40) -> subprocess.CompletedProcess[str]:
    proc = env.get("DGXM_TEST_PROC")
    if proc:
        script = script.replace("pathlib.Path('/proc')", f"pathlib.Path({proc!r})")
        script = script.replace("'/proc/net/tcp6'", repr(f"{proc}/net/tcp6"))
        script = script.replace("'/proc/net/tcp'", repr(f"{proc}/net/tcp"))
    return subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, env=env, timeout=timeout)


def _fake_commands(root: Path) -> Path:
    binary = root / "bin"
    binary.mkdir()
    systemctl = binary / "systemctl"
    systemctl.write_text(
        """#!/bin/sh
unit="$HOME/.config/systemd/user/dgxm-worker.service"
[ "$1" = --user ] && shift
umask 077
generation="$HOME/.local/state/dgx-monarch/worker-generation"
generation_lock="$HOME/.local/state/dgx-monarch/worker-generation.lock"
[ -d "$DGXM_TEST_PROC/123" ] && alive=true || alive=false
case "$1" in
 show)
  [ -z "${DGXM_TEST_SHOW_HOOK:-}" ] || "$DGXM_TEST_SHOW_HOOK"
  if [ -f "$unit" ]; then echo LoadState="${DGXM_TEST_LOAD_STATE:-loaded}"; echo FragmentPath="${DGXM_TEST_FRAGMENT:-$unit}"
  else echo LoadState=not-found; echo FragmentPath=; fi
  echo DropInPaths="${DGXM_TEST_DROPIN_PATHS:-}"
  if [ -e "$HOME/.unit-changed-since-load" ]; then echo NeedDaemonReload=yes; else echo NeedDaemonReload=no; fi
  state=""; [ -z "${DGXM_TEST_STATE_FILE:-}" ] || [ ! -f "$DGXM_TEST_STATE_FILE" ] || state=$(cat "$DGXM_TEST_STATE_FILE")
  if [ "$state" = activating ]; then echo ActiveState=activating; echo SubState=start-pre; echo MainPID=0
  elif $alive; then echo ActiveState=active; echo SubState=running; echo MainPID=123
  else echo ActiveState=inactive; echo SubState=dead; echo MainPID=${DGXM_TEST_MAIN_PID-0}; fi
  if [ "$state" = activating ]; then echo Job=77; else echo Job="${DGXM_TEST_JOB:-0}"; fi;;
 is-enabled)
  if [ ! -f "$unit" ] && [ -n "${DGXM_TEST_IS_ENABLED_RC:-}" ]; then echo "${DGXM_TEST_IS_ENABLED_TEXT:-}"; echo "${DGXM_TEST_IS_ENABLED_ERROR:-}" >&2; exit "$DGXM_TEST_IS_ENABLED_RC"
  elif [ -L "$HOME/.config/systemd/user/default.target.wants/dgxm-worker.service" ]; then echo enabled; exit 0
  else echo disabled; exit 1; fi;;
 show-environment|daemon-reload) exit 0;;
 start)
  /usr/bin/flock --nonblock "$generation_lock" /usr/bin/rm -f -- "$generation" || exit 1
  "$DGXM_TEST_HELPER" start
  (sleep .5; "$DGXM_TEST_HELPER" listen) >/dev/null 2>&1 &
  if [ -n "${DGXM_TEST_START_FENCE_READY:-}" ]; then
   (exec 9<> "$generation_lock"; /usr/bin/flock --exclusive 9; touch "$DGXM_TEST_START_FENCE_READY"
    held=0; while [ ! -f "$DGXM_TEST_START_FENCE_READY.over" ] && [ $held -lt 1200 ]; do sleep .05; held=$((held + 1)); done) >/dev/null 2>&1 &
   while [ ! -f "$DGXM_TEST_START_FENCE_READY" ]; do sleep .01; done
  fi;;
 stop)
  [ -z "${DGXM_TEST_STOP_COUNT:-}" ] || printf x >> "$DGXM_TEST_STOP_COUNT"
  [ -z "${DGXM_TEST_STATE_FILE:-}" ] || rm -f -- "$DGXM_TEST_STATE_FILE"
  if [ -n "${DGXM_TEST_RACE_RESULT:-}" ]; then
   if /usr/bin/flock --nonblock "$generation_lock" /usr/bin/rm -f -- "$generation"; then
    printf won > "$DGXM_TEST_RACE_RESULT"
   else
    printf blocked > "$DGXM_TEST_RACE_RESULT"
   fi
  fi
  [ "${DGXM_TEST_RETAIN_STOP:-}" = 1 ] || "$DGXM_TEST_HELPER" stop
  [ "${DGXM_TEST_STOP_NONZERO:-}" != 1 ] || exit 1
  [ -z "${DGXM_TEST_STOP_DELAY:-}" ] || sleep "$DGXM_TEST_STOP_DELAY";;
 *) exit 1;;
esac
""",
        encoding="utf-8",
    )
    systemctl.chmod(0o700)
    loginctl = binary / "loginctl"
    loginctl.write_text("#!/bin/sh\necho yes\n", encoding="utf-8")
    loginctl.chmod(0o700)
    helper = binary / "fake-proc-state"
    helper.write_text(
        f"""#!{sys.executable}
import os,pathlib,shutil,sys
root=pathlib.Path(os.environ['DGXM_TEST_PROC']); pid=root/'123'; tcp=root/'net/tcp'
if sys.argv[1]=='stop':
 shutil.rmtree(pid,ignore_errors=True); tcp.write_text('header\\n'); raise SystemExit
if sys.argv[1]=='listen':
 port=int(os.environ['DGXM_TEST_ADDRESS'].rsplit(':',1)[1]); tcp.write_text(f'header\\n 0: 0100007F:{{port:04X}} 00000000:0000 0A 0 0 0 0 0 42\\n'); raise SystemExit
(pid/'fd').mkdir(parents=True); (pid/'cmdline').write_bytes(b'python\\0-m\\0dgx_monarch.cli.worker_loop\\0--address\\0'+os.environ['DGXM_TEST_ADDRESS'].encode()+b'\\0')
(pid/'environ').write_bytes(b''); (pid/'fd/7').symlink_to('socket:[42]')
(pid/'stat').write_text('123 (fake) S '+' '.join(['0']*18+['777']))
""",
        encoding="utf-8",
    )
    helper.chmod(0o700)
    return binary


def _generation_path(env: dict[str, str]) -> Path:
    return Path(env["HOME"]) / GENERATION_MARKER_REL


def _generation_payload(token: str, pid: int, birth: int) -> str:
    return f"{GENERATION_FORMAT}\n{token}\n{BOOT_ID}\n{pid}:{birth}\n"


def _machine(root: Path, *, local: bool) -> tuple[dict[str, str], str, str, Path]:
    """A host of its own: home folder, process list and service commands; setup did nothing there yet."""
    home = root / "home"
    home.mkdir(mode=0o700)
    binary = _fake_commands(root)
    candidate = SOURCE
    if local:
        candidate = root / "checkout/dgx_monarch"
        shutil.copytree(SOURCE, candidate, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    digest = dgx_source_manifest_sha256(candidate)
    address = "tcp://127.0.0.1:28651"
    proc = root / "proc"
    (proc / "net").mkdir(parents=True)
    (proc / "sys/kernel/random").mkdir(parents=True)
    (proc / "sys/kernel/random/boot_id").write_text(BOOT_ID + "\n", encoding="ascii")
    (proc / "net/tcp").write_text("header\n", encoding="ascii")
    (proc / "net/tcp6").write_text("header\n", encoding="ascii")
    env = dict(
        os.environ,
        HOME=str(home),
        PATH=f"{binary}:{os.environ['PATH']}",
        DGXM_TEST_HELPER=str(binary / "fake-proc-state"),
        DGXM_TEST_ADDRESS=address,
        DGXM_TEST_PROC=str(proc),
    )
    return env, digest, address, candidate


def _prepare(root: Path, *, local: bool) -> tuple[dict[str, str], str, str, Path]:
    env, digest, address, candidate = _machine(root, local=local)
    home = Path(env["HOME"])
    reserved = _run(scripts.build_reserve_script(sys.executable, TOKEN, 1, digest), env)
    assert reserved.returncode == 0 and reserved.stdout.strip() == "RESERVED"
    package = home / scripts.release_rel(TOKEN, 1) / "site/dgx_monarch"
    if not local:
        shutil.copytree(SOURCE, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        for directory in (package, *tuple(path for path in package.rglob("*") if path.is_dir())):
            directory.chmod(0o700)
    verified = _run(
        scripts.build_verify_stage_script(
            sys.executable, TOKEN, 1, digest, source_root=str(candidate) if local else None
        ),
        env,
    )
    assert verified.returncode == 0 and verified.stdout.strip() == "MATCH"
    return env, digest, address, candidate


def _activate(
    prepared: tuple[dict[str, str], str, str, Path], *, start: bool, local: bool
) -> subprocess.CompletedProcess[str]:
    env, digest, address, candidate = prepared
    unit = "[Unit]\nDescription=test\n[Service]\nExecStart=/bin/true\n"
    return _run(
        scripts.build_activate_script(
            sys.executable,
            TOKEN,
            1,
            digest,
            unit,
            address,
            start_service=start,
            source_site=str(candidate.parent) if local else None,
        ),
        env,
    )


def _stage(root: Path, *, start: bool, local: bool) -> tuple[dict[str, str], str, str, Path]:
    prepared = _prepare(root, local=local)
    env, digest, address, candidate = prepared
    marker = _generation_path(env)
    marker.write_text(_generation_payload(UPDATE_TOKEN, 999, 999), encoding="ascii")
    marker.chmod(0o600)
    published = _activate(prepared, start=start, local=local)
    assert published.returncode == 0 and published.stdout.strip() == "PUBLISHED"
    identity = (123, 777) if start else (0, 0)
    assert marker.read_text(encoding="ascii") == _generation_payload(TOKEN, *identity)
    return env, digest, address, candidate


@pytest.mark.parametrize(("start", "local"), [(False, False), (True, False), (False, True)])
def test_generated_service_transaction_round_trips_exact_owned_state(tmp_path: Path, start: bool, local: bool) -> None:
    env, digest, _address, candidate = _stage(tmp_path, start=start, local=local)
    marker = _generation_path(env)
    probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest), env)
    assert probe.returncode == 0 and probe.stdout.strip() == "NEW"
    if local:
        link = Path(env["HOME"]) / ".local/share/dgx-monarch/src"
        archive = Path(env["HOME"]) / f".local/state/dgx-monarch/setup/{TOKEN}-1/local-slot"
        assert os.readlink(link) == str(candidate.parent)
        assert not (Path(env["HOME"]) / scripts.release_rel(TOKEN, 1)).exists()
        assert archive.is_dir() and (archive / "setup.json").is_file()
        (candidate / "__init__.py").write_text("# simulated local update\n", encoding="utf-8")
    if not start and not local:
        holder = subprocess.Popen(["bash", "-s"], stdin=subprocess.PIPE, env=env)
        assert holder.stdin is not None
        holder.stdin.write(locked_script(
            sys.executable, 'touch "$HOME/lock-ready"; held=0; while [ ! -f "$HOME/lock-ready.over" ] && '
            '[ $held -lt 1200 ]; do sleep .05; held=$((held + 1)); done').encode())
        holder.stdin.close()
        ready = Path(env["HOME"]) / "lock-ready"
        try:
            deadline = time.monotonic() + 30
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            blocked = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
        finally:
            Path(f"{ready}.over").touch()  # the lock is held until the compensation has ended
        assert blocked.stdout.strip() == "UNKNOWN"
        assert marker.is_file()
        assert holder.wait(timeout=30) == 0
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
    assert compensated.returncode == 0 and compensated.stdout.strip() == "COMPENSATED"
    assert not marker.exists()
    if not start and not local:
        slot = Path(env["HOME"]) / scripts.release_rel(TOKEN, 1)
        quarantine = slot.parent / f".cleanup-{TOKEN}-1"
        slot.rename(quarantine)
        (quarantine / "setup.json").unlink()
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.returncode == 0 and cleaned.stdout.strip() == "CLEANED"
    assert not (Path(env["HOME"]) / scripts.release_rel(TOKEN, 1)).exists()
    if local:
        assert (candidate / "__init__.py").read_text(encoding="utf-8") == "# simulated local update\n"


def test_a_home_below_a_linked_folder_starts_the_slot_setup_published(tmp_path: Path) -> None:
    """/home may be a link to another disk: the start's source check accepts what setup itself wrote there."""
    (tmp_path / "disk").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path / "disk")
    env, digest, address, _candidate = _prepare(tmp_path / "linked", local=False)
    host = HostConfig("worker", address)
    config = ClusterConfig(hosts=(host,), python_bin=sys.executable)
    ops = platform.SystemSetupServiceOps(
        SetupServiceRequest(config, SOURCE, digest, True, False), local_detector=lambda _host: False,
        token_factory=lambda: TOKEN)
    published = _run(scripts.build_activate_script(
        sys.executable, TOKEN, 1, digest, ops._unit(host, 1), address, start_service=False, source_site=None), env)
    assert published.returncode == 0 and published.stdout.strip() == "PUBLISHED", published.stderr
    probe = _run(managed_source_probe(config, host), env)
    assert (probe.returncode, probe.stdout.strip()) == (0, "MANAGED")


def test_rc4_not_found_allows_activation_and_owned_cleanup(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path, local=False)
    env, digest, _address, _candidate = prepared
    env.update(DGXM_TEST_IS_ENABLED_RC="4", DGXM_TEST_IS_ENABLED_TEXT="not-found")
    published = _activate(prepared, start=False, local=False)
    assert published.returncode == 0 and published.stdout.strip() == "PUBLISHED"
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
    assert compensated.returncode == 0 and compensated.stdout.strip() == "COMPENSATED"
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.returncode == 0 and cleaned.stdout.strip() == "CLEANED"


@pytest.mark.parametrize("tamper", ["extra", "changed", "symlink", "source"])
def test_cleanup_preserves_unverified_studio_payload(tmp_path: Path, tamper: str) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
    assert compensated.returncode == 0 and compensated.stdout.strip() == "COMPENSATED"
    package = Path(env["HOME"]) / scripts.release_rel(TOKEN, 1) / "site/dgx_monarch"
    target = package / "studio/data/presentation.json"
    if tamper == "extra":
        (package / "studio/data/user-owned.txt").write_text("must remain")
    elif tamper == "changed":
        target.write_text("{}")
    elif tamper == "source":
        source = package / "__init__.py"
        source.write_text(source.read_text() + "\n# changed after review\n")
    else:
        external = tmp_path / "external.json"
        external.write_text("must remain")
        target.unlink()
        target.symlink_to(external)
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.returncode == 0 and cleaned.stdout.strip() == "UNKNOWN"
    assert package.is_dir()
    if tamper == "symlink":
        assert external.read_text() == "must remain"


@pytest.mark.parametrize("sibling", ["file", "directory"])
def test_cleanup_keeps_a_slot_whose_site_holds_a_foreign_sibling_beside_the_package(
    tmp_path: Path, sibling: str
) -> None:
    """The private site holds only the package, so anything beside it is foreign.

    Cleanup used to validate the package and then remove the whole slot,
    sibling included. It must answer unknown and leave the slot in place.
    """
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
    assert compensated.returncode == 0 and compensated.stdout.strip() == "COMPENSATED"
    site = Path(env["HOME"]) / scripts.release_rel(TOKEN, 1) / "site"
    foreign = site / "user-notes"
    if sibling == "file":
        foreign.write_text("must remain")
    else:
        foreign.mkdir(mode=0o700)
        (foreign / "kept.txt").write_text("must remain")
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.returncode == 0 and cleaned.stdout.strip() == "UNKNOWN"
    assert (site / "dgx_monarch").is_dir()
    assert (foreign if sibling == "file" else foreign / "kept.txt").read_text() == "must remain"


def test_verify_stage_refuses_altered_studio_resources(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _prepare(tmp_path, local=False)
    package = Path(env["HOME"]) / scripts.release_rel(TOKEN, 1) / "site/dgx_monarch"
    (package / "studio/data/presentation.json").write_text("{}")
    checked = _run(scripts.build_verify_stage_script(sys.executable, TOKEN, 1, digest), env)
    assert checked.returncode == 0 and checked.stdout.strip() == "UNKNOWN"


def test_activation_refuses_when_stale_generation_cannot_be_replaced(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path, local=False)
    env, _digest, _address, _candidate = prepared
    marker = _generation_path(env)
    marker.mkdir()

    published = _activate(prepared, start=False, local=False)

    home = Path(env["HOME"])
    assert published.returncode != 0
    assert marker.is_dir()
    assert not (home / ".local/share/dgx-monarch/src").exists()
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()


def test_active_generation_publication_loses_to_a_busy_start_fence(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path, local=False)
    env, _digest, _address, _candidate = prepared
    ready = tmp_path / "start-fence-ready"
    guarded = dict(env, DGXM_TEST_START_FENCE_READY=str(ready))
    prepared = (guarded, *prepared[1:])

    try:
        published = _activate(prepared, start=True, local=False)
    finally:
        Path(f"{ready}.over").touch()  # the fence is held until the activation has ended

    home = Path(env["HOME"])
    assert published.returncode != 0 and ready.is_file()
    assert not _generation_path(env).exists()
    assert (Path(env["DGXM_TEST_PROC"]) / "123").is_dir()
    assert (home / ".local/share/dgx-monarch/src").is_symlink()
    assert (home / ".config/systemd/user/dgxm-worker.service").is_file()


@pytest.mark.parametrize("start", [False, True])
def test_compensation_fence_blocks_concurrent_systemd_prestart(tmp_path: Path, start: bool) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=start, local=False)
    raced = tmp_path / "prestart-result"
    guarded = dict(env, DGXM_TEST_RACE_RESULT=str(raced))

    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), guarded)

    home = Path(env["HOME"])
    assert compensated.stdout.strip() == "COMPENSATED"
    assert raced.read_text(encoding="ascii") == "blocked"
    assert not (Path(env["DGXM_TEST_PROC"]) / "123").exists()
    assert not (home / ".local/share/dgx-monarch/src").exists()
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()


def test_install_only_compensation_cancels_start_queued_after_stop_intent(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    count = tmp_path / "stop-count"
    calls = tmp_path / "show-count"
    state = tmp_path / "manager-state"
    hook = tmp_path / "show-hook"
    hook.write_text(
        "#!/bin/sh\n"
        f'calls={str(calls)!r}\nstate={str(state)!r}\n'
        'value=0; [ ! -f "$calls" ] || value=$(cat "$calls")\n'
        'value=$((value+1)); printf %s "$value" > "$calls"\n'
        '[ "$value" -ne 2 ] || printf activating > "$state"\n',
        encoding="utf-8",
    )
    hook.chmod(0o700)
    guarded = dict(
        env,
        DGXM_TEST_SHOW_HOOK=str(hook),
        DGXM_TEST_STATE_FILE=str(state),
        DGXM_TEST_STOP_COUNT=str(count),
    )

    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), guarded)

    home = Path(env["HOME"])
    assert compensated.stdout.strip() == "COMPENSATED"
    assert count.read_text(encoding="ascii") == "x"
    assert not _generation_path(env).exists()
    assert not (home / ".local/share/dgx-monarch/src").exists()
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()


def test_install_only_compensation_cancels_start_already_queued_at_recheck(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    count = tmp_path / "stop-count"
    state = tmp_path / "manager-state"
    state.write_text("activating", encoding="ascii")
    guarded = dict(
        env,
        DGXM_TEST_STATE_FILE=str(state),
        DGXM_TEST_STOP_COUNT=str(count),
    )

    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), guarded)

    home = Path(env["HOME"])
    assert compensated.stdout.strip() == "COMPENSATED"
    assert count.read_text(encoding="ascii") == "x"
    assert not _generation_path(env).exists()
    assert not (home / ".local/share/dgx-monarch/src").exists()
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()


def _with_fake_clock(script: str, *, sleep_step: float = 5.0) -> str:
    """Replace wall-clock monotonic/sleep in a generated script with deterministic fake time."""
    hook = (
        f"_dgxm_now=[0.0]\n"
        f"time.monotonic=lambda:_dgxm_now[0]\n"
        f"time.sleep=lambda _s:_dgxm_now.__setitem__(0,_dgxm_now[0]+{sleep_step!r})\n"
        "def clear_failed(fields):"
    )
    patched = script.replace("def clear_failed(fields):", hook, 1)
    assert patched != script
    return patched


def test_ambiguous_stop_is_dispatched_once_and_retry_is_readback_only(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=True, local=False)
    count = tmp_path / "stop-count"
    guarded = dict(env, DGXM_TEST_RETAIN_STOP="1", DGXM_TEST_STOP_COUNT=str(count))
    script = scripts.build_compensate_script(sys.executable, TOKEN, 1, digest)
    fake_clock_script = _with_fake_clock(script)

    # First run: stop is dispatched once, delayed convergence expires against fake time -> UNKNOWN.
    first = _run(fake_clock_script, guarded)
    intent = Path(env["HOME"]) / f".local/state/dgx-monarch/setup/{TOKEN}-1/stop-intent.json"
    assert first.stdout.strip() == "UNKNOWN"
    assert count.read_text(encoding="ascii") == "x" and intent.is_file()

    # Second run (stop-intent already present): readback-only retry while worker is still active -> UNKNOWN, no 2nd stop.
    second_active = _run(fake_clock_script, guarded)
    assert second_active.stdout.strip() == "UNKNOWN"
    assert count.read_text(encoding="ascii") == "x" and intent.is_file()

    # Third run: unit reports inactive, but listener still lingers during delayed readback -> UNKNOWN, still 1 stop.
    (Path(env["DGXM_TEST_PROC"]) / "123").rename(Path(env["DGXM_TEST_PROC"]) / "123-parked")
    try:
        second_readback = _run(fake_clock_script, dict(env, DGXM_TEST_STOP_COUNT=str(count)))
        assert second_readback.stdout.strip() == "UNKNOWN"
        assert count.read_text(encoding="ascii") == "x" and intent.is_file()
    finally:
        (Path(env["DGXM_TEST_PROC"]) / "123-parked").rename(Path(env["DGXM_TEST_PROC"]) / "123")

    # After worker and listener actually stop, readback-only retry settles without another stop dispatch.
    subprocess.run([env["DGXM_TEST_HELPER"], "stop"], env=env, check=True)
    settled = _run(fake_clock_script, dict(env, DGXM_TEST_STOP_COUNT=str(count)))
    assert settled.stdout.strip() == "COMPENSATED"
    assert count.read_text(encoding="ascii") == "x"


def test_pending_systemd_job_retains_artifacts_until_stable_readback(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=True, local=False)
    count = tmp_path / "stop-count"
    script = scripts.build_compensate_script(sys.executable, TOKEN, 1, digest)
    pending = dict(env, DGXM_TEST_JOB="77", DGXM_TEST_STOP_COUNT=str(count))

    first = _run(script, pending)
    second = _run(script, pending)

    home = Path(env["HOME"])
    assert first.stdout.strip() == second.stdout.strip() == "UNKNOWN"
    assert count.read_text(encoding="ascii") == "x"
    assert (home / ".local/share/dgx-monarch/src").is_symlink()
    assert (home / ".config/systemd/user/dgxm-worker.service").is_file()
    settled = _run(script, dict(env, DGXM_TEST_STOP_COUNT=str(count)))
    assert settled.stdout.strip() == "COMPENSATED"
    assert count.read_text(encoding="ascii") == "x"


@pytest.mark.parametrize("stop_outcome", ["nonzero", "timeout"])
def test_lost_stop_result_settles_only_after_complete_stable_readback(
    tmp_path: Path, stop_outcome: str
) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=True, local=False)
    count = tmp_path / "stop-count"
    guarded = dict(env, DGXM_TEST_STOP_COUNT=str(count))
    script = scripts.build_compensate_script(sys.executable, TOKEN, 1, digest)
    if stop_outcome == "nonzero":
        guarded["DGXM_TEST_STOP_NONZERO"] = "1"
    else:
        guarded["DGXM_TEST_STOP_DELAY"] = ".2"
        shortened = script.replace(
            "run(['systemctl','--user','stop','dgxm-worker.service'],30)",
            "run(['systemctl','--user','stop','dgxm-worker.service'],.05)",
        )
        assert shortened != script
        script = shortened

    compensated = _run(script, guarded)

    assert compensated.stdout.strip() == "COMPENSATED"
    assert count.read_text(encoding="ascii") == "x"


def test_late_generation_unlink_failure_retains_stop_intent_for_safe_retry(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=True, local=False)
    count = tmp_path / "stop-count"
    guarded = dict(env, DGXM_TEST_STOP_COUNT=str(count))
    script = scripts.build_compensate_script(sys.executable, TOKEN, 1, digest)
    failed_script = script.replace(
        " try: generation.unlink()\n except OSError",
        " try: raise OSError\n except OSError",
    )
    assert failed_script != script

    failed = _run(failed_script, guarded)

    home = Path(env["HOME"])
    txn = home / f".local/state/dgx-monarch/setup/{TOKEN}-1"
    assert failed.stdout.strip() == "UNKNOWN"
    assert count.read_text(encoding="ascii") == "x"
    assert _generation_path(env).is_file() and (txn / "stop-intent.json").is_file()
    assert not (home / ".local/share/dgx-monarch/src").exists()
    cleanup = scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest)
    replacement = _generation_payload(TOKEN, 456, 888)
    _generation_path(env).write_text(replacement, encoding="ascii")
    mismatched = _run(cleanup, env)
    assert mismatched.stdout.strip() == "UNKNOWN"
    assert _generation_path(env).read_text(encoding="ascii") == replacement
    assert (txn / "stop-intent.json").is_file() and not (txn / "closed.json").exists()
    _generation_path(env).write_text(_generation_payload(TOKEN, 123, 777), encoding="ascii")
    failed_cleanup = cleanup.replace(
        "  generation.unlink()\n  parent=os.open(generation.parent",
        "  raise OSError\n  parent=os.open(generation.parent",
    )
    assert failed_cleanup != cleanup
    retained = _run(failed_cleanup, env)
    assert retained.stdout.strip() == "RETAINED"
    assert (txn / "stop-intent.json").is_file() and not (txn / "closed.json").exists()

    _generation_path(env).unlink()  # unlink completed but the prior result was lost
    settled = _run(script, guarded)
    assert settled.stdout.strip() == "COMPENSATED"
    assert count.read_text(encoding="ascii") == "x"
    cleaned = _run(cleanup, env)
    assert cleaned.stdout.strip() == "CLEANED" and not txn.exists()


def test_install_only_compensation_refuses_a_later_ordinary_start(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    marker = _generation_path(env)
    marker.unlink()  # ordinary lifecycle up invalidates setup authority before start
    helper = env["DGXM_TEST_HELPER"]
    subprocess.run([helper, "start"], env=env, check=True)
    subprocess.run([helper, "listen"], env=env, check=True)

    probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest), env)
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)

    home = Path(env["HOME"])
    assert probe.stdout.strip() == "UNKNOWN"
    assert compensated.stdout.strip() == "UNKNOWN"
    assert (Path(env["DGXM_TEST_PROC"]) / "123").is_dir()
    assert (home / ".local/share/dgx-monarch/src").is_symlink()
    assert (home / ".config/systemd/user/dgxm-worker.service").is_file()


def test_replaced_worker_birth_refuses_stale_probe_and_compensation(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=True, local=False)
    probe_script = scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest)
    assert _run(probe_script, env).stdout.strip() == "NEW"
    process = Path(env["DGXM_TEST_PROC"]) / "123"
    (process / "stat").write_text(
        "123 (replacement) S " + " ".join(["0"] * 18 + ["888"]), encoding="ascii"
    )

    probe = _run(probe_script, env)
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)

    home = Path(env["HOME"])
    assert probe.stdout.strip() == "UNKNOWN"
    assert compensated.stdout.strip() == "UNKNOWN"
    assert process.is_dir()
    assert (home / ".local/share/dgx-monarch/src").is_symlink()
    assert (home / ".config/systemd/user/dgxm-worker.service").is_file()
    assert _generation_path(env).read_text(encoding="ascii") == _generation_payload(TOKEN, 123, 777)


def test_explicit_other_user_local_target_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "dgx_monarch"
    source.mkdir()
    request = SetupServiceRequest(
        ClusterConfig(
            hosts=(HostConfig("localhost", "tcp://127.0.0.1:26600", ssh_user="definitely-other"),),
            transport_security="trusted_fabric",
        ),
        source,
        "d" * 64,
        True,
        False,
    )
    with pytest.raises(ValueError, match="names another SSH user"):
        platform.SystemSetupServiceOps(request, activity_probe=lambda: ActivitySnapshot(False, False, 0))


def test_managed_install_readback_rejects_a_replaced_source_site(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    slot = Path(env["HOME"]) / scripts.release_rel(TOKEN, 1)
    site = slot / "site"
    site.rename(slot / "displaced-site")
    site.mkdir(mode=0o700)
    replacement = site / "dgx_monarch"
    shutil.copytree(SOURCE, replacement, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    (replacement / "_replacement_marker.py").write_text("REPLACED = True\n", encoding="ascii")
    for directory in (replacement, *tuple(path for path in replacement.rglob("*") if path.is_dir())):
        directory.chmod(0o700)
    assert dgx_source_manifest_sha256(replacement) != digest
    probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest), env)
    assert probe.stdout.strip() == "UNKNOWN"


def test_install_only_final_bracket_rejects_an_actor_that_appears_mid_probe(tmp_path: Path) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    hook = tmp_path / "bin/show-hook"
    hook.write_text(
        f"""#!{sys.executable}
import os,pathlib
root=pathlib.Path(os.environ['DGXM_TEST_PROC']); count=root/'show-count'
value=int(count.read_text())+1 if count.exists() else 1; count.write_text(str(value))
if value==2:
 pid=root/'456'; (pid/'fd').mkdir(parents=True)
 (pid/'cmdline').write_bytes(b'python\\0-m\\0monarch._src.actor.bootstrap_main\\0')
 (pid/'environ').write_bytes(b''); (pid/'stat').write_text('456 (actor) S '+' '.join(['0']*19))
""",
        encoding="utf-8",
    )
    hook.chmod(0o700)
    guarded_env = dict(env, DGXM_TEST_SHOW_HOOK=str(hook))
    probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest), guarded_env)
    assert probe.stdout.strip() == "UNKNOWN"


def _zombie_leader_actor(env: dict[str, str], pid: int = 456) -> None:
    """An actor whose first thread has ended: the leader is a zombie with an empty command line, and
    a thread that still runs holds the actor's arguments."""
    leader = Path(env["DGXM_TEST_PROC"]) / str(pid)
    (leader / "fd").mkdir(parents=True)
    (leader / "cmdline").write_bytes(b"")
    (leader / "environ").write_bytes(b"")
    (leader / "stat").write_text(f"{pid} (python) Z " + " ".join(["0"] * 19), encoding="ascii")
    (leader / "task" / str(pid)).mkdir(parents=True)
    thread = leader / "task" / str(pid + 1)
    thread.mkdir()
    (thread / "cmdline").write_bytes(b"python\0-m\0monarch._src.actor.bootstrap_main\0")
    (thread / "environ").write_bytes(b"HOME=/nowhere\0")


@pytest.mark.parametrize("script", ["ownership", "activation", "probe"])
def test_each_setup_process_scan_sees_an_actor_behind_a_zombie_leader(tmp_path: Path, script: str) -> None:
    """The three generated scans (setup's ownership check, the activation before it publishes, and the
    readback after it) read a zombie leader's live thread, so its actor is never read as absent."""
    if script == "ownership":
        env, _digest, address, _site = _prepare(tmp_path, local=True)
        _zombie_leader_actor(env)
        result = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=True), env)
        payload = json.loads(next(line.removeprefix(scripts.STATE_MARKER) for line in result.stdout.splitlines()
                                  if line.startswith(scripts.STATE_MARKER)))
        assert payload["actors_absent"] is False
    elif script == "activation":
        prepared = _prepare(tmp_path, local=False)
        _zombie_leader_actor(prepared[0])
        published = _activate(prepared, start=False, local=False)
        assert published.returncode == 34 and "PUBLISHED" not in published.stdout
    else:
        env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
        _zombie_leader_actor(env)
        probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest), env)
        assert probe.stdout.strip() == "UNKNOWN"


@pytest.mark.parametrize("script", ["ownership", "activation", "probe"])
@pytest.mark.parametrize("fault", ["unreadable-status", "no-thread-folder"])
def test_a_process_setup_cannot_read_is_unknown_and_never_absent(tmp_path: Path, script: str, fault: str) -> None:
    """The process is there, with an empty command line: what cannot be read may be a Worker or an actor."""
    def add(env: dict[str, str]) -> None:
        _zombie_leader_actor(env)
        leader = Path(env["DGXM_TEST_PROC"]) / "456"
        if fault == "unreadable-status":
            (leader / "stat").unlink()
        else:
            shutil.rmtree(leader / "task")

    if script == "ownership":
        env, _digest, address, _site = _prepare(tmp_path, local=True)
        add(env)
        result = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=True), env)
        payload = json.loads(next(line.removeprefix(scripts.STATE_MARKER) for line in result.stdout.splitlines()
                                  if line.startswith(scripts.STATE_MARKER)))
        assert payload["worker_absent"] is None and payload["actors_absent"] is None
    elif script == "activation":
        prepared = _prepare(tmp_path, local=False)
        add(prepared[0])
        published = _activate(prepared, start=False, local=False)
        assert published.returncode == 34 and "PUBLISHED" not in published.stdout
    else:
        env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
        add(env)
        probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest), env)
        assert probe.stdout.strip() == "UNKNOWN"


@pytest.mark.parametrize("answer", ["", "none"])
def test_a_manager_that_names_no_process_id_leaves_the_readback_unknown(tmp_path: Path, answer: str) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    probe = _run(scripts.build_probe_activation_script(sys.executable, TOKEN, 1, digest),
                 dict(env, DGXM_TEST_MAIN_PID=answer))
    assert (probe.returncode, probe.stdout.strip(), probe.stderr) == (0, "UNKNOWN", "")


@pytest.mark.parametrize("record", ["site marker", "reservation", "slot record"])
def test_a_stage_record_that_is_no_plain_file_is_unknown(tmp_path: Path, record: str) -> None:
    env, digest, _address, _candidate = _prepare(tmp_path, local=False)
    home = Path(env["HOME"])
    probe = scripts.build_stage_probe_script(sys.executable, TOKEN, 1, digest)
    assert _run(probe, env).stdout.strip() == "OWNED"
    transaction = home / f".local/state/dgx-monarch/setup/{TOKEN}-1"
    path = {"site marker": home / scripts.release_rel(TOKEN, 1) / "setup.json",
            "reservation": transaction / "reservation.json", "slot record": transaction / "slot.json"}[record]
    path.unlink()
    path.mkdir()
    result = _run(probe, env)
    assert (result.returncode, result.stdout.strip(), result.stderr) == (0, "UNKNOWN", "")


def test_only_a_process_that_is_gone_reads_as_gone(tmp_path: Path) -> None:
    """The scans skip FileNotFoundError as an exited process and count any other error as unknown."""
    from dgx_monarch.cli.setup_process_inspection import _proc_identity_bytes

    entry = tmp_path / "456"
    with pytest.raises(FileNotFoundError):
        _proc_identity_bytes(entry, "cmdline")
    entry.mkdir()
    with pytest.raises(OSError) as raised:
        _proc_identity_bytes(entry, "cmdline")
    assert not isinstance(raised.value, FileNotFoundError)
    (entry / "cmdline").write_bytes(b"")
    # A status that says nothing does not make the empty command line a kernel thread's.
    (entry / "stat").write_text("", encoding="ascii")
    with pytest.raises(OSError, match="incomplete process status"):
        _proc_identity_bytes(entry, "cmdline")
    (entry / "stat").write_text("456 (kworker) S 2 0", encoding="ascii")
    assert _proc_identity_bytes(entry, "cmdline") == b""


def test_status_parser_rejects_noise_around_an_allowlisted_word() -> None:
    result = subprocess.CompletedProcess(["fake"], 0, "sensitive-path\nMATCH\n", "")
    assert platform._word(result, frozenset({"MATCH"})) is None


def test_locked_shell_does_not_delegate_its_flock_to_long_lived_children() -> None:
    payload = locked_script(sys.executable, "nohup /bin/true &")
    assert "pass_fds" not in payload
    assert "set_inheritable(fd,True)" not in payload


def test_pin_install_uses_the_same_full_mutation_lifecycle_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    scripts_seen: list[str] = []
    config = ClusterConfig(
        hosts=(HostConfig("worker", "tcp://192.0.2.2:26600"),),
        transport_security="trusted_fabric",
    )

    def run_host(_config: object, _host: object, script: str, timeout: int = 60) -> object:
        scripts_seen.append(script)
        return subprocess.CompletedProcess([], 0, "PIN_OK\n", "")

    monkeypatch.setattr(lifecycle, "run_on_host", run_host)
    assert lifecycle.ensure_torchmonarch_pin(config, "0.7.0")
    assert len(scripts_seen) == 1
    assert "DGXM_LIFECYCLE_LOCKED_PAYLOAD" in scripts_seen[0]
    assert "pip install --no-deps" in scripts_seen[0]


def test_reserve_exception_removes_only_exact_owned_bootstrap_state(tmp_path: Path) -> None:
    home = tmp_path / "home"
    foreign = home / scripts.release_rel(TOKEN, 1)
    foreign.mkdir(parents=True)
    for folder in (home, *home.rglob("*")):
        folder.chmod(0o700)  # under umask 0002 the refusal would be about the mode
    env = dict(os.environ, HOME=str(home))
    failed = _run(scripts.build_reserve_script(sys.executable, TOKEN, 1, "d" * 64), env)
    assert failed.returncode == 23 and foreign.exists()  # after the transaction folder was made
    assert not (home / f".local/state/dgx-monarch/setup/{TOKEN}-1").exists()


@pytest.mark.parametrize(("folder", "mode", "reserved"), [
    (".config", 0o775, True),   # made under a 0002 umask, writable only by the account's own group
    (".config", 0o757, False),  # other accounts can write it
    (".local", 0o775, False),   # a Worker lock folder stays strictly private
])
def test_reserve_takes_a_private_group_folder_but_not_a_shared_or_lock_one(
    tmp_path: Path, folder: str, mode: int, reserved: bool,
) -> None:
    from dgx_monarch.cli.private_group import others_can_write

    home = tmp_path / "home"
    (home / folder).mkdir(parents=True)
    home.chmod(0o700)
    (home / folder).chmod(mode)
    if mode == 0o775 and others_can_write((home / folder).stat(), str(home / folder)):
        pytest.skip("this account's group has other members here, so 0775 is shared")
    env = dict(os.environ, HOME=str(home))
    result = _run(scripts.build_reserve_script(sys.executable, TOKEN, 1, "d" * 64), env)
    assert (result.returncode == 0 and result.stdout.strip() == "RESERVED") is reserved
    if not reserved:
        assert result.returncode == 21
        assert result.stdout == f"REFUSED folder {mode:04o} {home / folder}\n"
        assert sorted(home.rglob("*")) == [home / folder]


@pytest.mark.parametrize(("code", "text", "expected"), [
    (1, "disabled", True), (1, "not-found", True), (4, "not-found", True),
    (4, "", None), (4, "disabled", None), (5, "not-found", None),
])
def test_ownership_rc4_requires_literal_not_found(
    tmp_path: Path, code: int, text: str, expected: bool | None,
) -> None:
    env, _digest, address, _site = _prepare(tmp_path, local=True)
    env.update(DGXM_TEST_IS_ENABLED_RC=str(code), DGXM_TEST_IS_ENABLED_TEXT=text)
    result = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=True), env)
    assert result.returncode == 0
    payload = json.loads(next(
        line.removeprefix(scripts.STATE_MARKER) for line in result.stdout.splitlines()
        if line.startswith(scripts.STATE_MARKER)
    ))
    assert payload["enablement_absent"] is expected


@pytest.mark.parametrize(("folder", "listed", "expected"), [
    (None, "", True),
    (".config/systemd/user/dgxm-worker.service.d", "", False),
    (".config/systemd/user/service.d", "", False),
    (".local/share/systemd/user/dgxm-.service.d", "", False),
    (None, "/etc/systemd/user/dgxm-worker.service.d/old.conf", False),
    # An empty drop-in folder, as the head of the pair has, holds no override.
    ("empty:.config/systemd/user/dgxm-worker.service.d", "", True),
    # A drop-in the distribution ships is no leftover and cannot be removed here.
    (None, "/usr/lib/systemd/user/service.d/10-timeout-abort.conf", True),
], ids=["none", "own-folder", "shared-folder", "dash-folder", "manager-lists-one", "empty-own-folder", "vendor"])
def test_ownership_sees_a_leftover_drop_in_before_setup_changes_anything(
    tmp_path: Path, folder: str | None, listed: str, expected: bool,
) -> None:
    env, _digest, address, _site = _prepare(tmp_path, local=True)
    env.update(DGXM_TEST_DROPIN_PATHS=listed, XDG_RUNTIME_DIR=str(tmp_path / "no-runtime"))
    if folder is not None and folder.startswith("empty:"):
        (Path(env["HOME"]) / folder.removeprefix("empty:")).mkdir(parents=True)
    elif folder is not None:
        (Path(env["HOME"]) / folder).mkdir(parents=True)
        (Path(env["HOME"]) / folder / "old.conf").write_text("[Service]\nEnvironment=PYTHONPATH=/old\n")
    result = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=True), env)
    assert result.returncode == 0
    payload = json.loads(next(
        line.removeprefix(scripts.STATE_MARKER) for line in result.stdout.splitlines()
        if line.startswith(scripts.STATE_MARKER)
    ))
    assert payload["overrides_absent"] is expected
    # Every refusal names what it found.
    if expected is False:
        named = f"~/{folder}/old.conf" if folder else listed
        assert payload["override_paths"] == [named]
        # A file this account wrote is its own to remove; one the manager lists
        # elsewhere that does not exist here, as in this test, is not.
        assert payload["override_not_owned"] == ([] if folder else [listed])


def test_the_ownership_reply_names_the_drop_ins_that_block_setup(capsys) -> None:
    from dgx_monarch.cli.setup_services_evidence import ownership_from_reply
    from dgx_monarch.cli.setup_services_report import dropins_named

    names = ("unit_absent", "systemd_inactive", "worker_absent", "listener_absent", "actors_absent",
             "source_absent", "systemd_available", "enablement_absent")
    payload = {"ordinal": 1, **dict.fromkeys(names, True), "overrides_absent": False,
               "override_paths": ["~/.config/systemd/user/service.d/old.conf", "/etc/systemd/user/service.d/site.conf"],
               "override_not_owned": ["/etc/systemd/user/service.d/site.conf"]}
    with dropins_named() as rows:
        for _look in range(2):  # setup looks before and after it stages
            owned = ownership_from_reply(
                scripts.STATE_MARKER + json.dumps(payload) + "\n", 1, "worker", scripts.STATE_MARKER)
    assert rows == [{"ordinal": 1, "path": "~/.config/systemd/user/service.d/old.conf", "owned": True},
                    {"ordinal": 1, "path": "/etc/systemd/user/service.d/site.conf", "owned": False}]
    assert owned.overrides_absent is False
    out = capsys.readouterr().err
    assert "worker: drop-ins systemd would read" in out
    assert "remove it with: rm -- ~/.config/systemd/user/service.d/old.conf" in out
    assert ("only the machine's administrator can remove /etc/systemd/user/service.d/site.conf, "
            "which this account does not own") in out


def test_an_ownership_reply_whose_not_owned_list_strays_is_unknown(capsys) -> None:
    from dgx_monarch.cli.setup_services_evidence import ownership_from_reply

    names = ("unit_absent", "systemd_inactive", "worker_absent", "listener_absent", "actors_absent",
             "source_absent", "systemd_available", "enablement_absent")
    payload = {"ordinal": 1, **dict.fromkeys(names, True), "overrides_absent": False,
               "override_paths": [], "override_not_owned": ["/etc/elsewhere.conf"]}
    owned = ownership_from_reply(scripts.STATE_MARKER + json.dumps(payload) + "\n", 1, "worker", scripts.STATE_MARKER)
    assert owned.overrides_absent is None and capsys.readouterr() == ("", "")


@pytest.mark.parametrize(("listed", "started"), [
    ("/etc/systemd/user/service.d/old.conf", False),
    ("/usr/lib/systemd/user/service.d/10-timeout-abort.conf", True),
], ids=["administrator-drop-in", "vendor-drop-in"])
def test_activation_starts_nothing_when_the_manager_lists_a_drop_in_after_the_reload(
    tmp_path: Path, listed: str, started: bool,
) -> None:
    """A drop-in only the manager can see stops the start and is named; a vendor one does not stop it."""
    prepared = _prepare(tmp_path, local=False)
    env = prepared[0]
    env["DGXM_TEST_DROPIN_PATHS"] = listed
    published = _activate(prepared, start=True, local=False)
    if started:
        assert published.returncode == 0 and published.stdout.strip() == "PUBLISHED"
        return
    assert published.returncode == 42 and "PUBLISHED" not in published.stdout
    # The manager lists a file this account does not own (here, none at that path).
    assert f"FOUND_NOT_OWNED {listed}" in published.stdout.splitlines()
    assert not (Path(env["DGXM_TEST_PROC"]) / "123").exists()


@pytest.mark.parametrize(("variable", "value"), [("DGXM_TEST_FRAGMENT", "/elsewhere/dgxm-worker.service"),
                                                 ("DGXM_TEST_LOAD_STATE", "bad-setting")],
                         ids=["another-file", "not-loaded"])
def test_activation_starts_nothing_when_the_manager_would_run_another_unit_after_the_reload(
    tmp_path: Path, variable: str, value: str,
) -> None:
    """After the reload the manager must hold the unit just published, loaded, before anything starts."""
    prepared = _prepare(tmp_path, local=False)
    env = prepared[0]
    env[variable] = value
    published = _activate(prepared, start=True, local=False)
    assert published.returncode == 35 and "PUBLISHED" not in published.stdout
    assert not (Path(env["DGXM_TEST_PROC"]) / "123").exists()


@pytest.mark.parametrize(("code", "text"), [(4, ""), (4, "disabled"), (5, "not-found")])
def test_ambiguous_absent_unit_never_publishes_or_cleans_a_reserved_slot(
    tmp_path: Path, code: int, text: str,
) -> None:
    prepared = _prepare(tmp_path, local=False)
    env, digest, _address, _candidate = prepared
    env.update(DGXM_TEST_IS_ENABLED_RC=str(code), DGXM_TEST_IS_ENABLED_TEXT=text)
    published = _activate(prepared, start=False, local=False)
    assert published.returncode != 0
    home = Path(env["HOME"])
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()
    assert not (home / ".local/share/dgx-monarch/src").is_symlink()
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.stdout.strip() == "RETAINED"
    assert (home / scripts.release_rel(TOKEN, 1)).is_dir()


@pytest.mark.parametrize(("code", "text"), [(4, ""), (4, "disabled"), (5, "not-found")])
def test_compensation_retains_recovery_after_ambiguous_unit_removal(
    tmp_path: Path, code: int, text: str,
) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    home = Path(env["HOME"])
    live = home / ".local/share/dgx-monarch/src"
    marker = _generation_path(env)
    txn = home / f".local/state/dgx-monarch/setup/{TOKEN}-1"
    link_target = os.readlink(live)
    marker_bytes = marker.read_bytes()
    recovery = {name: (txn / name).read_bytes() for name in (
        "reservation.json", "slot.json", "transaction.json",
    )}
    count = tmp_path / "stop-count"
    guarded = dict(env, DGXM_TEST_IS_ENABLED_RC=str(code), DGXM_TEST_IS_ENABLED_TEXT=text,
                   DGXM_TEST_STOP_COUNT=str(count))
    script = scripts.build_compensate_script(sys.executable, TOKEN, 1, digest)

    result = _run(script, guarded)

    assert result.returncode == 0 and result.stdout.strip() == "UNKNOWN"
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()
    assert live.is_symlink() and os.readlink(live) == link_target
    assert marker.read_bytes() == marker_bytes
    assert all((txn / name).read_bytes() == data for name, data in recovery.items())
    assert (txn / "stop-intent.json").is_file()
    assert (home / scripts.release_rel(TOKEN, 1)).is_dir()
    again = _run(script, guarded)
    assert again.stdout.strip() == "UNKNOWN"
    assert count.read_text() == "x"


def test_an_older_systemds_words_for_an_absent_unit_and_a_kernel_without_ipv6_let_setup_install(tmp_path: Path) -> None:
    """systemd before 253 exits 1 with only an error; without IPv6 there is no tcp6 table, so nothing listens on it."""
    prepared = _prepare(tmp_path, local=False)
    env, digest, address, _candidate = prepared
    (Path(env["DGXM_TEST_PROC"]) / "net/tcp6").unlink()
    env.update(DGXM_TEST_IS_ENABLED_RC="1", DGXM_TEST_IS_ENABLED_ERROR=(
        "Failed to get unit file state for dgxm-worker.service: No such file or directory"))
    seen = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=False), env)
    payload = json.loads(seen.stdout.partition(scripts.STATE_MARKER)[2])
    assert payload["enablement_absent"] is True and payload["listener_absent"] is True
    published = _activate(prepared, start=False, local=False)
    assert published.returncode == 0 and published.stdout.strip() == "PUBLISHED"
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
    assert compensated.stdout.strip() == "COMPENSATED"
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.stdout.strip() == "CLEANED"


def test_a_manager_that_does_not_answer_or_a_closed_table_stays_unknown(tmp_path: Path) -> None:
    env, _digest, address, _candidate = _prepare(tmp_path, local=False)
    net = Path(env["DGXM_TEST_PROC"]) / "net"
    (net / "tcp6").unlink()
    (net / "tcp6").mkdir()  # a table that is there and cannot be read
    env.update(DGXM_TEST_IS_ENABLED_RC="1", DGXM_TEST_IS_ENABLED_ERROR="Failed to connect to bus: No medium found")
    seen = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=False), env)
    payload = json.loads(seen.stdout.partition(scripts.STATE_MARKER)[2])
    assert payload["enablement_absent"] is None and payload["listener_absent"] is None
    (net / "tcp6").rmdir()
    (net / "tcp").unlink()
    seen = _run(scripts.build_ownership_script(sys.executable, address, 1, local_source=False), env)
    assert json.loads(seen.stdout.partition(scripts.STATE_MARKER)[2])["listener_absent"] is None


def _failing_stop_systemctl(root: Path, env: dict[str, str]) -> dict[str, str]:
    """Put a systemctl in front that leaves the unit ``failed`` after its stop.

    A stop that runs past its timeout ends that way under systemd; only
    ``reset-failed`` clears it. Every other call goes to the usual stand-in.
    """
    front = root / "front"
    front.mkdir()
    wrapper = front / "systemctl"
    wrapper.write_text(
        f"""#!/bin/sh
flag="$DGXM_TEST_FAILED_FLAG"
case " $* " in
 *" reset-failed "*) printf r >> "$DGXM_TEST_RESETS"; rm -f -- "$flag"; exit 0;;
 *" stop "*) {root / 'bin' / 'systemctl'} "$@"; status=$?; : > "$flag"; exit $status;;
 *" show "*)
  if [ -f "$flag" ]; then
   {root / 'bin' / 'systemctl'} "$@" | sed -e 's/^ActiveState=inactive$/ActiveState=failed/' -e 's/^SubState=dead$/SubState=failed/'
  else
   {root / 'bin' / 'systemctl'} "$@"
  fi;;
 *) exec {root / 'bin' / 'systemctl'} "$@";;
esac
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o700)
    return dict(env, PATH=f"{front}:{env['PATH']}", DGXM_TEST_FAILED_FLAG=str(root / "failed"),
                DGXM_TEST_RESETS=str(root / "resets"))


@pytest.mark.parametrize("cut", ["after-the-first-record", "before-the-folder-goes"])
def test_a_cleanup_cut_off_part_way_is_finished_by_the_next(tmp_path: Path, cut: str) -> None:
    """A power loss or a kill in the middle of a cleanup leaves nothing a later cleanup cannot finish."""
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env)
    assert compensated.stdout.strip() == "COMPENSATED"
    home = Path(env["HOME"])
    script = scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest)
    stop_here = {
        # The transaction is renamed, then the run dies after its first unlink.
        "after-the-first-record": "(tomb/'slot.json').unlink(); raise SystemExit(9)",
        # Everything but the emptied folder itself is gone when the run dies.
        "before-the-folder-goes": ("[(tomb/name).unlink() for name in sorted(allowed_names - {'reservation.json'}) "
                                   "if os.path.lexists(tomb/name)]; remove_created(created); "
                                   "(tomb/'reservation.json').unlink(); raise SystemExit(9)"),
    }[cut]
    cut_off = _run(script.replace("print(finish(created))\nPY", stop_here + "\nPY"), env)
    assert cut_off.returncode == 9
    tomb = home / f".local/state/dgx-monarch/.setup-cleanup-{TOKEN}-1"
    assert tomb.is_dir() and not (home / f".local/state/dgx-monarch/setup/{TOKEN}-1").exists()

    finished = _run(script, env)

    assert finished.returncode == 0 and finished.stdout.strip() == "CLEANED", finished.stderr
    assert not tomb.exists()
    assert not (home / scripts.release_rel(TOKEN, 1)).exists()
    again = _run(script, env)
    assert again.stdout.strip() == "UNKNOWN"


def test_a_later_setup_run_neither_finishes_nor_trips_over_a_cleanup_another_run_left(tmp_path: Path) -> None:
    """The folder is named by its run's token, so only a cleanup of that same run finishes it."""
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    assert _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env).stdout.strip() == "COMPENSATED"
    script = scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest)
    cut_off = _run(script.replace("print(finish(created))\nPY", "raise SystemExit(9)\nPY"), env)
    assert cut_off.returncode == 9
    left = Path(env["HOME"]) / f".local/state/dgx-monarch/.setup-cleanup-{TOKEN}-1"
    held = sorted(entry.name for entry in left.iterdir())

    later = "s-" + "f" * 16
    assert later != TOKEN
    assert _run(scripts.build_reserve_script(sys.executable, later, 1, digest), env).stdout.strip() == "RESERVED"
    cleaned = _run(scripts.build_cleanup_script(sys.executable, later, 1, digest), env)

    assert cleaned.stdout.strip() == "CLEANED", cleaned.stderr
    assert held and sorted(entry.name for entry in left.iterdir()) == held


def test_compensation_clears_a_unit_its_stop_left_failed(tmp_path: Path) -> None:
    """A unit left failed by the stop holds nothing; compensation clears it and completes."""
    env, digest, _address, _candidate = _stage(tmp_path, start=True, local=False)
    failing = _failing_stop_systemctl(tmp_path, env)

    compensated = _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), failing)

    assert compensated.returncode == 0 and compensated.stdout.strip() == "COMPENSATED"
    assert (tmp_path / "resets").read_text() == "r"
    assert not _generation_path(env).exists()
