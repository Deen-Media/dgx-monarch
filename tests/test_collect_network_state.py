"""Network collection tests use synthetic commands, never inspect the host network."""
import datetime
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

SPEC = importlib.util.spec_from_file_location('network_collector', Path(__file__).parents[1] / 'tools' / 'collect_network_state.py')
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


def normal_user(monkeypatch):
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    monkeypatch.setattr(collector.os, 'getuid', lambda: 1000)


def test_starts_on_a_python_without_datetime_utc(monkeypatch):
    """The documented command is plain ``python3``, which may be 3.9 on a host; ``datetime.UTC`` is new in 3.11."""
    older = ModuleType('datetime')
    vars(older).update({name: value for name, value in vars(datetime).items() if name != 'UTC'})
    monkeypatch.setitem(sys.modules, 'datetime', older)
    module = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(module)
    assert module.utc_now().endswith('+00:00')


def test_private_report_and_summary(tmp_path, monkeypatch, capsys):
    # Keep real ownership for output validation; only root rejection is stubbed.
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    report = {'reads': {'synthetic': {'status': 'ok', 'stdout': 'PRIVATE RAW'}}, 'isolation_verified': False}
    monkeypatch.setattr(collector, 'collect', lambda sudo: report)
    directory = tmp_path / 'new'
    assert collector.main(['--output-dir', str(directory)]) == 0
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    output = directory / 'report.json'
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert json.loads(output.read_text()) == report
    assert 'PRIVATE RAW' not in capsys.readouterr().out


def test_a_group_shared_parent_does_not_make_the_new_directory_look_open(tmp_path, monkeypatch):
    """Below a set-group-ID parent the new directory has that bit too, which gives nobody access."""
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    monkeypatch.setattr(collector, 'collect', lambda sudo: {'reads': {}, 'isolation_verified': False})
    parent = tmp_path / 'shared'
    parent.mkdir()
    os.chmod(parent, 0o2775)  # noqa: S103 - the shared parent under test
    probe = parent / 'probe'
    probe.mkdir()
    if not probe.stat().st_mode & stat.S_ISGID:
        pytest.skip('this file system does not pass the set-group-ID bit on')
    directory = parent / 'report'
    assert collector.main(['--output-dir', str(directory)]) == 0
    assert directory.stat().st_mode & 0o777 == 0o700
    assert stat.S_IMODE((directory / 'report.json').stat().st_mode) == 0o600


@pytest.mark.parametrize('mode', [0o750, 0o705, 0o2770])
def test_a_directory_others_can_enter_is_refused_before_collection(tmp_path, monkeypatch, capsys, mode):
    """As on a mount that sets its own modes, whatever mkdir asked for."""
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    collect = Mock(side_effect=AssertionError('must not collect'))
    monkeypatch.setattr(collector, 'collect', collect)
    make = os.mkdir

    def open_mkdir(path, _mode):
        make(path)
        os.chmod(path, mode)

    directory = tmp_path / 'open'
    with monkeypatch.context() as patch:
        patch.setattr(collector.os, 'mkdir', open_mkdir)
        assert collector.main(['--output-dir', str(directory)]) == 2
    assert 'must be private' in capsys.readouterr().err
    collect.assert_not_called()
    assert not list(directory.iterdir())


def test_existing_output_refused_before_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    collect = Mock(side_effect=AssertionError('must not collect'))
    monkeypatch.setattr(collector, 'collect', collect)
    assert collector.main(['--output-dir', str(tmp_path)]) == 2
    collect.assert_not_called()


def test_root_rejected(monkeypatch):
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 0)
    with pytest.raises(SystemExit):
        collector.main([])


def test_sudo_requires_terminal(monkeypatch):
    normal_user(monkeypatch)
    monkeypatch.setattr(collector.sys.stdin, 'isatty', lambda: False)
    with pytest.raises(SystemExit):
        collector.main(['--sudo'])


def test_default_never_uses_sudo(monkeypatch):
    resolver = Mock(side_effect=lambda tool: '/usr/bin/' + tool)
    runner = Mock(return_value={'status': 'ok', 'stdout': '{}', 'stderr': ''})
    monkeypatch.setattr(collector, 'trusted_tool', resolver)
    monkeypatch.setattr(collector, 'run_read', runner)
    assert collector.command_read('nft', ['--json', 'list', 'ruleset'])['status'] == 'ok'
    resolver.assert_called_once_with('nft')
    assert runner.call_args.args[0] == ['/usr/bin/nft', '--json', 'list', 'ruleset']


def test_sudo_shape_and_restricted_command(monkeypatch):
    monkeypatch.setattr(collector, 'trusted_tool', lambda tool: '/usr/bin/' + tool)
    runner = Mock(return_value={'status': 'ok', 'stdout': '{}'})
    monkeypatch.setattr(collector, 'run_read', runner)
    collector.command_read('nft', ['--json', 'list', 'ruleset'], True)
    assert runner.call_args.args[0] == ['/usr/bin/sudo', '--', '/usr/bin/nft', '--json', 'list', 'ruleset']
    assert runner.call_args.kwargs['interactive'] is True
    runner.reset_mock()
    assert collector.command_read('nft', ['flush', 'ruleset'], True)['status'] == 'unavailable'
    runner.assert_not_called()


def test_permission_failure_not_success(monkeypatch):
    monkeypatch.setattr(collector, 'trusted_tool', lambda tool: '/usr/bin/' + tool)
    monkeypatch.setattr(collector, 'run_read', lambda *a, **kw: {'status': 'failed', 'returncode': 1, 'stderr': 'Operation not permitted'})
    assert collector.command_read('nft', ['--json', 'list', 'ruleset'])['status'] == 'failed'


def test_missing_tool_explicit(monkeypatch):
    monkeypatch.setattr(collector, 'trusted_tool', Mock(side_effect=FileNotFoundError('Missing system tool: nft')))
    assert collector.command_read('nft', [])['status'] == 'unavailable'


def test_invalid_json_refused(monkeypatch):
    monkeypatch.setattr(collector, 'trusted_tool', lambda tool: '/usr/bin/' + tool)
    monkeypatch.setattr(collector, 'run_read', lambda *a, **kw: {'status': 'ok', 'stdout': 'not json'})
    assert collector.command_read('nft', [])['status'] == 'invalid_json'


def test_output_bound():
    result = collector.run_read([sys.executable, '-c', 'print("x" * 100000)'], limit=1000)
    assert result['status'] == 'output_limit'
    assert len(result['stdout']) + len(result['stderr']) <= 1000


def test_timeout():
    result = collector.run_read([sys.executable, '-c', 'import time; time.sleep(5)'], timeout=0.05)
    assert result['status'] == 'timeout'


def test_successful_synthetic_command():
    result = collector.run_read([sys.executable, '-c', 'print("synthetic")'])
    assert result['status'] == 'ok'
    assert result['stdout'] == 'synthetic\n'


def test_symlink_output_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    destination = tmp_path / 'destination'
    destination.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(destination, target_is_directory=True)
    monkeypatch.setattr(collector, 'collect', Mock(side_effect=AssertionError('must not collect')))
    assert collector.main(['--output-dir', str(link)]) == 2
    assert not list(destination.iterdir())


def test_partial_report_returns_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    monkeypatch.setattr(collector, 'collect', lambda sudo: {
        'reads': {'nft_ruleset': {'status': 'failed', 'stderr': 'private details'}},
        'isolation_verified': False,
    })
    assert collector.main(['--output-dir', str(tmp_path / 'partial')]) == 2
    summary = capsys.readouterr().out
    assert 'Incomplete: nft_ruleset' in summary
    assert 'private details' not in summary


def test_identity_and_times_are_private(tmp_path, monkeypatch, capsys):
    import io

    def fake_open(path, mode):
        values = {
            '/proc/sys/kernel/hostname': b'private-host\n',
            '/proc/sys/kernel/random/boot_id': b'private-boot\n',
            '/proc/sys/net/ipv4/ip_forward': b'0\n',
            '/proc/sys/net/ipv6/conf/all/forwarding': b'0\n',
        }
        return io.BytesIO(values[path])

    monkeypatch.setattr(collector, 'open', fake_open, raising=False)
    monkeypatch.setattr(collector, 'command_read', lambda *a: {'status': 'ok', 'stdout': '[]'})
    monkeypatch.setattr(collector.os, 'geteuid', lambda: 1000)
    clock = iter(['2026-10-09T10:00:00+00:00', '2026-10-09T10:00:01+00:00'])
    monkeypatch.setattr(collector, 'utc_now', lambda: next(clock))
    directory = tmp_path / 'identity'
    assert collector.main(['--output-dir', str(directory)]) == 0
    report = json.loads((directory / 'report.json').read_text())
    assert report['identity']['hostname']['value'] == 'private-host'
    assert report['identity']['boot_id']['value'] == 'private-boot'
    assert report['started_at'] < report['finished_at']
    stdout = capsys.readouterr().out
    for private in ('private-host', 'private-boot', '2026-10-09'):
        assert private not in stdout


def test_unknown_identity_does_not_prevent_command_reads(monkeypatch):
    monkeypatch.setattr(collector, 'open', Mock(side_effect=PermissionError('denied')), raising=False)
    command = Mock(return_value={'status': 'ok', 'stdout': '[]'})
    monkeypatch.setattr(collector, 'command_read', command)
    report = collector.collect()
    assert command.call_count == 7
    assert all(item['status'] == 'unknown' for item in report['identity'].values())


def _exercise_interactive_pty():
    import os
    import pty
    import select
    import signal
    import time

    pid, master = pty.fork()
    if pid == 0:
        try:
            fake = (
                'import os; f=os.open("/dev/tty", os.O_RDWR); '
                'os.write(f,b"VISIBLE_PROMPT:"); '
                'answer=os.read(f,128); print("accepted="+answer.decode().strip())'
            )
            result = collector.run_read([sys.executable, '-c', fake], timeout=3, interactive=True)
            os.write(1, ('RESULT=' + json.dumps(result) + '\n').encode())
            os._exit(0)
        except BaseException:
            os._exit(1)
    received = bytearray()
    sent = False
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.1)
            if not ready:
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            received.extend(chunk)
            if b'VISIBLE_PROMPT:' in received and not sent:
                os.write(master, b'synthetic-reply\n')
                sent = True
            if b'RESULT=' in received and b'\n' in received.split(b'RESULT=', 1)[1]:
                break
        assert sent, received.decode(errors='replace')
        payload = received.split(b'RESULT=', 1)[1].splitlines()[0]
        result = json.loads(payload)
        assert result['status'] == 'ok'
        assert result['stdout'] == 'accepted=synthetic-reply\n'
        assert 'VISIBLE_PROMPT' not in result['stdout'] + result['stderr']
    finally:
        os.close(master)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)


def _refusing_popen(spawned):
    """A child this user may not signal, as kill(2) answers for a root-owned one."""
    import subprocess

    class Refusing(subprocess.Popen):
        def send_signal(self, sig):
            spawned.append(self)
            raise PermissionError(1, 'Operation not permitted')

    return Refusing


def _reap(spawned):
    """End the test's own children, which the fake refused to signal."""
    import os
    import signal

    for process in {id(process): process for process in spawned}.values():
        # The collector may already have waited after the simulated refusal.
        # Once reaped, this numeric ID can belong to a different process.
        if process.returncode is None:
            try:
                os.kill(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=10)


def test_refused_read_cleanup_signals_each_unreaped_child_only_once(monkeypatch):
    import os
    import signal

    # Objects cannot designate actual processes, even if a stub is removed.
    children = [Mock(pid=object(), returncode=code) for code in (0, 7, -signal.SIGTERM, None, None)]
    missing, running = children[-2:]
    attempts = []

    def record(pid, sig):
        attempts.append((pid, sig))
        if pid is missing.pid:
            raise ProcessLookupError

    with monkeypatch.context() as patch:
        patch.setattr(os, "kill", record)
        _reap([*children, *children])

    assert attempts == [(missing.pid, signal.SIGKILL), (running.pid, signal.SIGKILL)]
    for child in children:
        child.poll.assert_not_called()
    for child in (running, missing):
        child.wait.assert_called_once()
        assert 0 < child.wait.call_args.kwargs["timeout"] <= 20


@pytest.mark.parametrize("outcome", ["normal", "terminated", "killed", "refused"])
def test_interactive_escalation_reports_the_observed_exit(monkeypatch, outcome):
    """send_signal can silently find the child gone after the grace wait."""
    import signal
    import subprocess
    from contextlib import nullcontext
    from unittest.mock import call

    final = {"normal": 0, "terminated": -signal.SIGTERM, "killed": -signal.SIGKILL,
             "refused": None}[outcome]
    child = Mock(pid=object(), returncode=None)
    signals = []

    def send(sig):
        signals.append(sig)
        if sig == signal.SIGKILL:
            if outcome == "refused":
                raise PermissionError
            if outcome != "killed":
                child.returncode = final

    def wait(timeout=None):
        if timeout is not None and child.returncode is None and (
                outcome == "refused" or signal.SIGKILL not in signals):
            raise subprocess.TimeoutExpired("synthetic", timeout)
        assert final is not None
        child.returncode = final
        return final

    child.send_signal.side_effect = send
    child.wait.side_effect = wait
    child.poll.side_effect = lambda: child.returncode
    fake = Mock(TimeoutExpired=subprocess.TimeoutExpired)
    fake.Popen.return_value = child
    monkeypatch.setattr(collector, "subprocess", fake)
    read = object()
    selector = Mock(spec=["register", "get_map", "select"])
    selector.get_map.return_value = {child.stdout: "stdout", child.stderr: "stderr"}
    selector.select.side_effect = AssertionError("a zero timeout must not poll")
    selectors = Mock(EVENT_READ=read)
    selectors.DefaultSelector.return_value = nullcontext(selector)
    monkeypatch.setattr(collector, "selectors", selectors)
    clock = Mock()
    clock.monotonic.return_value = 1.0
    monkeypatch.setattr(collector, "time", clock)
    monkeypatch.setattr(collector, "os", Mock())
    terminal = (object(), object())
    monkeypatch.setattr(collector, "_terminal_settings", lambda: terminal)
    restore = Mock()
    monkeypatch.setattr(collector, "_restore_terminal", restore)
    result = collector.run_read(["synthetic"], timeout=0, interactive=True)
    assert selector.register.call_args_list == [
        call(child.stdout, read, "stdout"), call(child.stderr, read, "stderr")]
    selector.get_map.assert_called_once_with()
    selector.select.assert_not_called()
    child.stdout.close.assert_called_once_with()
    child.stderr.close.assert_called_once_with()
    assert result["status"] == "timeout" and result["returncode"] == final
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert result["stop"] == (outcome if outcome in ("killed", "refused") else "ended")
    collector.os.killpg.assert_not_called()
    if outcome == "refused":
        restore.assert_not_called()
        collector.os.close.assert_called_once_with(terminal[0])
    else:
        restore.assert_called_once_with(terminal)


def test_a_stop_the_kernel_refuses_still_reads_as_a_timeout(monkeypatch):
    import time

    monkeypatch.setattr(collector, '_terminal_settings', lambda: None)
    spawned = []
    monkeypatch.setattr(collector.subprocess, 'Popen', _refusing_popen(spawned))
    monkeypatch.setattr(collector, 'STOP_GRACE', 0.2)
    started = time.monotonic()
    try:
        result = collector.run_read([sys.executable, '-c', 'import time; time.sleep(30)'],
                                    timeout=0.2, interactive=True)
    finally:
        _reap(spawned)
    assert result['status'] == 'timeout', result
    assert result['stop'] == 'refused' and result['returncode'] is None
    # The read gives up on a child it may not stop; it never waits it out.
    assert time.monotonic() - started < 10


def test_the_sudo_read_reports_a_timeout_when_the_stop_is_refused(monkeypatch):
    monkeypatch.setattr(collector, '_terminal_settings', lambda: None)
    spawned = []
    real_run_read = collector.run_read
    monkeypatch.setattr(collector.subprocess, 'Popen', _refusing_popen(spawned))
    monkeypatch.setattr(collector, 'STOP_GRACE', 0.2)
    monkeypatch.setattr(collector, 'trusted_tool', lambda tool: '/usr/bin/' + tool)
    # Stands in for `sudo -- nft ...` that outlives its limit.
    monkeypatch.setattr(collector, 'run_read', lambda argv, timeout, interactive: real_run_read(
        [sys.executable, '-c', 'import time; time.sleep(30)'], timeout=0.2, interactive=interactive))
    try:
        result = collector.command_read('nft', ['--json', 'list', 'ruleset'], use_sudo=True)
    finally:
        _reap(spawned)
    assert result['status'] == 'timeout', result


def test_an_interactive_read_is_asked_to_end_before_it_is_killed(tmp_path, monkeypatch):
    """A prompt cut off by SIGKILL cannot put the terminal back; SIGTERM lets it."""
    monkeypatch.setattr(collector, '_terminal_settings', lambda: None)
    marker = tmp_path / 'ended-cleanly'
    child = ('import signal, sys, time, pathlib\n'
             'def end(*_):\n'
             '    pathlib.Path(sys.argv[1]).write_text("restored")\n'
             '    sys.exit(0)\n'
             'signal.signal(signal.SIGTERM, end)\n'
             'print("ready", flush=True)\n'
             'time.sleep(30)\n')
    result = collector.run_read([sys.executable, '-c', child, str(marker)], timeout=1.5, interactive=True)
    assert result['status'] == 'timeout', result
    assert marker.read_text() == 'restored'
    assert result['stop'] == 'ended'


def _exercise_cut_off_prompt():
    """A prompt that turned echo off and ignores SIGTERM is killed; echo comes back."""
    import os
    import pty
    import select
    import signal
    import termios
    import time

    pid, master = pty.fork()
    if pid == 0:
        try:
            fake = (
                'import os, signal, termios, time\n'
                'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
                'f = os.open("/dev/tty", os.O_RDWR)\n'
                'state = termios.tcgetattr(f)\n'
                'state[3] &= ~termios.ECHO\n'
                'termios.tcsetattr(f, termios.TCSANOW, state)\n'
                'os.write(f, b"Password:")\n'
                'time.sleep(30)\n'
            )
            collector.STOP_GRACE = 0.3
            result = collector.run_read([sys.executable, '-c', fake], timeout=1.5, interactive=True)
            tty = os.open('/dev/tty', os.O_RDWR)
            echo = bool(termios.tcgetattr(tty)[3] & termios.ECHO)
            os.write(1, ('RESULT=' + json.dumps({'status': result['status'], 'stop': result.get('stop'),
                                                 'echo': echo}) + '\n').encode())
            os._exit(0)
        except BaseException:
            os._exit(1)
    received = bytearray()
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.1)
            if not ready:
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            received.extend(chunk)
            if b'RESULT=' in received and b'\n' in received.split(b'RESULT=', 1)[1]:
                break
        assert b'Password:' in received, received.decode(errors='replace')
        result = json.loads(received.split(b'RESULT=', 1)[1].splitlines()[0])
        assert result == {'status': 'timeout', 'stop': 'killed', 'echo': True}, result
    finally:
        os.close(master)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)


@pytest.mark.parametrize("case", ["no terminal", "no snapshot", "echo off", "restore fails"])
def test_only_saved_terminal_settings_are_ever_requested(monkeypatch, case):
    terminal = Mock(O_RDWR=collector.os.O_RDWR, O_NOCTTY=collector.os.O_NOCTTY)
    monkeypatch.setattr(collector, "os", terminal)
    terminal.open.return_value = 19
    settings = [0, 0, 0, 0, 0, 0, []]  # ECHO was already clear.
    read = Mock(return_value=settings)
    write = Mock()
    monkeypatch.setattr(collector.termios, "tcgetattr", read)
    monkeypatch.setattr(collector.termios, "tcsetattr", write)
    if case == "no terminal":
        terminal.open.side_effect = OSError()
    elif case == "no snapshot":
        read.side_effect = collector.termios.error()
    elif case == "restore fails":
        write.side_effect = OSError()
    collector._restore_terminal(collector._terminal_settings())
    if case in ("no terminal", "no snapshot"):
        write.assert_not_called()
    else:
        write.assert_called_once_with(19, collector.termios.TCSANOW, settings)
        assert not settings[3] & collector.termios.ECHO
    if case == "no terminal":
        terminal.close.assert_not_called()
    else:
        terminal.close.assert_called_once_with(19)


def test_a_killed_prompt_leaves_the_terminal_echoing():
    import subprocess

    done = subprocess.run(
        [sys.executable, '-c',
         'import runpy, sys; runpy.run_path(sys.argv[1])["_exercise_cut_off_prompt"]()',
         str(Path(__file__).resolve())],
        timeout=30, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_interactive_read_uses_controlling_terminal():
    import subprocess

    # Fork the PTY in a fresh process, outside pytest plugin background threads.
    subprocess.run(
        [sys.executable, '-c',
         'import runpy, sys; runpy.run_path(sys.argv[1])["_exercise_interactive_pty"]()',
         str(Path(__file__).resolve())],
        check=True, timeout=10, capture_output=True,
    )
