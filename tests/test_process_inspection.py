"""Synthetic access checks and mocked foreground launch; no privileged server."""
import errno
import importlib.util
import inspect
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from account_helpers import only_group
from dgx_monarch.cli import private_group

SPEC = importlib.util.spec_from_file_location('inspection_tool', Path(__file__).parents[1] / 'tools/process_inspection.py')
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def process(root, pid='123'):
    directory = root / pid
    directory.mkdir()
    (directory / 'stat').write_text('123 (synthetic) ' + ' '.join(['0'] * 19 + ['42']))
    (directory / 'status').write_text('Uid: ' + ' '.join([str(os.geteuid())] * 4) + '\n')
    (directory / 'cmdline').write_text('PRIVATE COMMAND')
    (directory / 'environ').write_text('PRIVATE TOKEN')
    return directory


def test_check_readable_without_content(tmp_path):
    process(tmp_path)
    result = tool.check_access(tmp_path)
    assert result == {'status': 'readable', 'checked': 1, 'denied': 0, 'changed_or_unknown': 0}
    assert 'PRIVATE' not in str(result)


def test_permission_denied_stays_unknown(tmp_path, monkeypatch):
    process(tmp_path)
    original = Path.open

    def denied(path, *args, **kwargs):
        if path.name == 'environ':
            raise PermissionError('denied')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', denied)
    result = tool.check_access(tmp_path)
    assert result['status'] == 'unknown'
    assert result['denied'] == 1


def test_changed_identity_stays_unknown(tmp_path, monkeypatch):
    process(tmp_path)
    monkeypatch.setattr(tool, 'starttime', Mock(side_effect=[42, 43]))
    assert tool.check_access(tmp_path)['changed_or_unknown'] == 1


def test_scan_bounds(tmp_path):
    process(tmp_path)
    assert tool.check_access(tmp_path, limit=0)['status'] == 'incomplete'
    assert tool.check_access(tmp_path, timeout=0)['status'] == 'incomplete'


def test_empty_is_unknown(tmp_path):
    assert tool.check_access(tmp_path)['status'] == 'unknown'


def test_malformed_stat(tmp_path):
    directory = process(tmp_path)
    (directory / 'stat').write_text('invalid')
    assert tool.check_access(tmp_path)['status'] == 'unknown'


def test_root_rejected(monkeypatch):
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 0)
    with pytest.raises(SystemExit):
        tool.main(['--check'])


def test_no_sudo_during_check(monkeypatch, capsys):
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 1000)
    monkeypatch.setattr(tool.os, 'getuid', lambda: 1000)
    monkeypatch.setattr(tool, 'check_access', lambda: {'status': 'readable', 'checked': 1, 'denied': 0, 'changed_or_unknown': 0})
    runner = Mock(side_effect=AssertionError('No subprocess needed'))
    monkeypatch.setattr(tool.subprocess, 'Popen', runner)
    assert tool.main([]) == 0
    runner.assert_not_called()
    assert 'does not establish process ownership or absence' in capsys.readouterr().out


def test_serve_requires_terminal(monkeypatch):
    monkeypatch.setattr(tool.sys.stdin, 'isatty', lambda: False)
    with pytest.raises(ValueError, match='interactive terminal'):
        tool.serve()


@pytest.mark.parametrize("lifetime", [1800, 14400])
def test_foreground_sudo_shape(monkeypatch, lifetime):
    monkeypatch.setattr(tool.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(tool.sys.stderr, 'isatty', lambda: True)
    monkeypatch.setattr(tool, 'source_hash', lambda: (Path('/reviewed/process_inspector.py'), 'a' * 64))
    # Synthetic metadata; never launch sudo or a privileged server.
    monkeypatch.setattr(Path, 'resolve', lambda self, **kwargs: self)
    monkeypatch.setattr(Path, 'stat', lambda self: SimpleNamespace(st_uid=0, st_mode=0o100755))
    child = Mock(returncode=0)
    runner = Mock(return_value=child)
    monkeypatch.setattr(tool.subprocess, 'Popen', runner)
    assert tool.serve(lifetime) == 0
    argv = runner.call_args.args[0]
    assert argv == ['/usr/bin/sudo', '/bin/bash', '-s', '--', '/reviewed/process_inspector.py', 'a' * 64, str(lifetime)]
    kwargs = runner.call_args.kwargs
    assert kwargs['env'] == {'PATH': '/usr/bin:/bin', 'TERM': 'dumb'}
    (script,) = child.communicate.call_args.args
    assert 'sha256sum --check --status' in script
    assert '--lifetime "$3"' in script
    assert '10#$3 <= 14400' in script
    assert 'install -o root -g root -m 0600' in script
    assert "trap 'rm -f" in script
    assert 'env -i' in script
    assert 'stdout' not in kwargs and 'stderr' not in kwargs


@pytest.mark.parametrize('accounts, shared', [
    ({}, False), ({'listed': False}, False), ({'members': ('other',)}, True), ({'others': ('other',)}, True),
    ({'group': 'domain users', 'listed': False}, True), ({'primary': 7}, True),
], ids=['private', 'private, a database that lists nobody', 'another member', 'primary group of another account',
        'a group of another name, nobody listed', 'not the primary group'])
def test_group_membership_checks(monkeypatch, accounts, shared):
    accounts = dict(accounts)
    only_group(monkeypatch, 4242, *accounts.pop('members', ()), **accounts)
    assert tool.shared_group(4242, os.geteuid()) is shared


@pytest.mark.parametrize('name', ['shared_group', 'has_access_list'])
def test_the_group_rule_is_the_packages_own(name):
    assert inspect.getsource(getattr(tool, name)) == inspect.getsource(getattr(private_group, name))


def test_a_group_without_a_name_ends_serve_in_a_refusal_line(tmp_path, monkeypatch, capsys):
    source = tmp_path / 'inspector.py'
    source.write_text('pass\n')
    source.chmod(0o664)
    monkeypatch.setattr(tool, 'SOURCE', source)
    monkeypatch.setattr('grp.getgrgid', Mock(side_effect=KeyError('getgrgid(): gid not found')))
    monkeypatch.setattr(tool.os, 'getuid', lambda: os.stat(source).st_uid or 1000)
    monkeypatch.setattr(tool.os, 'geteuid', tool.os.getuid)
    monkeypatch.setattr(tool.sys.stdin, 'isatty', lambda: True, raising=False)
    monkeypatch.setattr(tool.sys.stderr, 'isatty', lambda: True, raising=False)
    assert tool.main(['--serve']) == 2
    assert 'Inspector not started: Source or parent is writable by a shared group' in capsys.readouterr().err


def test_source_write_permission(tmp_path, monkeypatch):
    source = tmp_path / 'source.py'
    source.write_text('pass\n')
    source.chmod(0o666)
    with pytest.raises(ValueError, match='unsafe'):
        tool.validate_path(source, os.getuid())
    source.chmod(0o664)
    monkeypatch.setattr(tool, 'shared_group', lambda gid, uid: True)
    with pytest.raises(ValueError, match='shared group'):
        tool.validate_path(source, os.getuid())
    monkeypatch.setattr(tool, 'shared_group', lambda gid, uid: False)
    monkeypatch.setattr(tool, 'has_access_list', lambda where: where == source)
    with pytest.raises(ValueError, match='access list'):
        tool.validate_path(source, os.getuid())
    monkeypatch.setattr(tool, 'has_access_list', lambda where: False)
    tool.validate_path(source, os.getuid())
    source.chmod(0o644)
    monkeypatch.setattr(tool, 'has_access_list', lambda where: True)
    tool.validate_path(source, os.getuid())


def _let_an_account_write(path, uid):
    """A real access list: owner rwx, account ``uid`` rwx, group r-x, mask rwx, others r-x."""
    nobody = 0xFFFFFFFF
    entries = ((0x01, 7, nobody), (0x02, 7, uid), (0x04, 5, nobody), (0x10, 7, nobody), (0x20, 5, nobody))
    os.setxattr(path, 'system.posix_acl_access',
                struct.pack('<I', 2) + b''.join(struct.pack('<HHI', *entry) for entry in entries))


@pytest.mark.parametrize('kind', ['file', 'folder'])
def test_a_source_that_an_access_list_opens_to_another_account_is_refused(tmp_path, monkeypatch, kind):
    source = tmp_path / 'source'
    source.mkdir() if kind == 'folder' else source.write_text('pass\n')
    source.chmod(0o775)
    only_group(monkeypatch, source.stat().st_gid)
    tool.validate_path(source, os.getuid())
    try:
        _let_an_account_write(source, 65534)
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
            pytest.skip('this filesystem takes no access list')
        # A container may know no other account; the list is as real with this one named.
        _let_an_account_write(source, os.getuid())
    assert source.stat().st_mode & 0o777 == 0o775  # the mode reads as before
    with pytest.raises(ValueError, match='access list'):
        tool.validate_path(source, os.getuid())


def test_source_hash_is_bounded_and_covers_exact_bytes(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / 'inspector.py'
    source.write_bytes(b'# reviewed source\n')
    monkeypatch.setattr(tool, 'SOURCE', source)
    validations = Mock()
    monkeypatch.setattr(tool, 'validate_path', validations)
    selected, digest = tool.source_hash()
    assert selected == source
    assert digest == hashlib.sha256(source.read_bytes()).hexdigest()
    assert validations.call_args_list[0].args[0] == source
    assert validations.call_count == len(source.parents) + 1
    monkeypatch.setattr(tool, 'MAX_SOURCE', 2)
    with pytest.raises(ValueError, match='size'):
        tool.source_hash()


def test_no_arbitrary_source_argument(monkeypatch):
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 1000)
    with pytest.raises(SystemExit):
        tool.main(['--serve', '--source', '/unreviewed.py'])


def test_mixed_uids_rejected(monkeypatch):
    monkeypatch.setattr(tool.os, 'getuid', lambda: 1000)
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 1001)
    with pytest.raises(SystemExit):
        tool.main(['--check'])


_INTERRUPTED = """
import importlib.util, subprocess, sys
spec = importlib.util.spec_from_file_location('inspection_tool', sys.argv[1])
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
tool.os.getuid = tool.os.geteuid = lambda: 1000
# Stands for sudo: a signal cannot kill it, and it ends by itself after the interrupt.
child = '''import pathlib, signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
sys.stdin.read()
print("started", flush=True)
time.sleep(1.2)
pathlib.Path(sys.argv[1]).write_text("ended")
'''
class Child(subprocess.Popen):
    def send_signal(self, number):
        raise PermissionError(1, 'Operation not permitted')
subprocess.Popen = Child
tool.serve = lambda lifetime: tool.run_to_its_end([sys.executable, '-c', child, sys.argv[2]], 'script', None)
sys.exit(tool.main(['--serve']))
"""


@pytest.mark.parametrize('presses', [1, 3])
def test_ctrl_c_ends_with_130_however_long_the_root_side_needs(tmp_path, presses):
    ended = tmp_path / 'ended'
    with subprocess.Popen([sys.executable, '-c', _INTERRUPTED, SPEC.origin, str(ended)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          # A suite in the background of a script hands an ignored Ctrl+C on.
                          preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)) as launcher:
        assert launcher.stdout.readline() == 'started\n'
        for _ in range(presses):
            launcher.send_signal(signal.SIGINT)
            time.sleep(0.05)
        _, error = launcher.communicate(timeout=60)
    assert launcher.returncode == 130, error
    assert ended.read_text() == 'ended'
    assert 'interrupted' in error
    assert 'not started' not in error and 'Traceback' not in error


@pytest.mark.parametrize('limits, reason', [
    ({'limit': 0}, 'Process limit reached'), ({'timeout': 0}, 'Inspection deadline reached')])
def test_a_check_that_stops_early_says_why(tmp_path, monkeypatch, capsys, limits, reason):
    process(tmp_path)
    monkeypatch.setattr(tool.os, 'getuid', lambda: 1000)
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 1000)
    result = tool.check_access(tmp_path, **limits)
    monkeypatch.setattr(tool, 'check_access', lambda: result)
    assert tool.main([]) == 2
    assert f'The check stopped before the end: {reason}.' in capsys.readouterr().out


def test_ctrl_c_has_no_traceback_or_cleanup_claim(monkeypatch, capsys):
    monkeypatch.setattr(tool.os, 'getuid', lambda: 1000)
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 1000)
    monkeypatch.setattr(tool, 'serve', Mock(side_effect=KeyboardInterrupt))
    assert tool.main(['--serve']) == 130
    error = capsys.readouterr().err
    assert 'interrupted' in error
    assert 'Traceback' not in error and 'cleaned' not in error


def test_vanished_directory_is_dropped(tmp_path, monkeypatch):
    import shutil

    directory = process(tmp_path)
    process(tmp_path, '124')
    original = tool.process_identity

    def disappear(path):
        if path == directory:
            shutil.rmtree(directory)
            raise FileNotFoundError('gone')
        return original(path)

    monkeypatch.setattr(tool, 'process_identity', disappear)
    result = tool.check_access(tmp_path)
    assert result['status'] == 'readable'
    assert result['changed_or_unknown'] == 0
    assert result['checked'] == 1


def test_missing_file_in_present_directory_is_unknown(tmp_path):
    directory = process(tmp_path)
    (directory / 'environ').unlink()
    result = tool.check_access(tmp_path)
    assert result['status'] == 'unknown'
    assert result['changed_or_unknown'] == 1


def test_root_owned_same_user_process_is_checked(tmp_path, monkeypatch):
    process(tmp_path)
    uid = os.geteuid()
    original = tool.process_identity
    monkeypatch.setattr(tool, 'process_identity', lambda path: (0, original(path)[1]))
    assert uid != 0
    assert tool.check_access(tmp_path)['checked'] == 1


def test_unrelated_root_process_is_skipped(tmp_path, monkeypatch):
    process(tmp_path)
    monkeypatch.setattr(tool, 'process_identity', lambda path: (0, (0, 0, 0, 0)))
    result = tool.check_access(tmp_path)
    assert result['checked'] == 0 and result['denied'] == 0


def test_changed_uid_tuple_stays_unknown(tmp_path, monkeypatch):
    process(tmp_path)
    uid = os.geteuid()
    monkeypatch.setattr(tool, 'process_identity', Mock(side_effect=[(uid, (uid,) * 4), (uid, (uid, uid, 0, uid))]))
    assert tool.check_access(tmp_path)['changed_or_unknown'] == 1


@pytest.mark.parametrize('value', [0, -1, 14401, True, 1.5, '14400'])
def test_invalid_lifetime_never_reaches_sudo(monkeypatch, value):
    runner = Mock(side_effect=AssertionError('No subprocess'))
    monkeypatch.setattr(tool.subprocess, 'Popen', runner)
    with pytest.raises(ValueError, match='Lifetime'):
        tool.serve(value)
    runner.assert_not_called()


@pytest.mark.parametrize('argv', [['--lifetime', '14400'], ['--serve', '--lifetime', '14401'], ['--serve', '--lifetime', '0']])
def test_lifetime_cli_refuses_invalid_use(monkeypatch, argv):
    monkeypatch.setattr(tool, 'serve', Mock(side_effect=AssertionError('No launch')))
    with pytest.raises(SystemExit) as exc:
        tool.main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize('argv, expected', [(['--serve'], 1800), (['--serve', '--lifetime', '14400'], 14400)])
def test_lifetime_cli_dispatch(monkeypatch, argv, expected):
    monkeypatch.setattr(tool.os, 'getuid', lambda: 1000)
    monkeypatch.setattr(tool.os, 'geteuid', lambda: 1000)
    launch = Mock(return_value=0)
    monkeypatch.setattr(tool, 'serve', launch)
    assert tool.main(argv) == 0
    launch.assert_called_once_with(expected)


@pytest.mark.parametrize('lifetime', ['0', '-1', '14401', '999999999999', 'abc', '1;echo unsafe', '014400'])
def test_root_shell_rejects_lifetime_before_mutation(lifetime):
    prefix = tool.ROOT_SCRIPT.split('inspector_dir=$(mktemp', 1)[0]
    result = subprocess.run(
        ['/bin/bash', '-s', '--', '/unused', 'a' * 64, lifetime],
        input=prefix + '\nprintf MUTATION_REACHED\n', text=True, capture_output=True,
        env={'PATH': '/usr/bin:/bin', 'SUDO_UID': '1000'}, check=False,
    )
    assert result.returncode != 0
    assert not result.stdout


@pytest.mark.parametrize('lifetime', ['1', '1800', '14400'])
def test_root_shell_accepts_bounded_lifetime(lifetime):
    prefix = tool.ROOT_SCRIPT.split('inspector_dir=$(mktemp', 1)[0]
    result = subprocess.run(
        ['/bin/bash', '-s', '--', '/unused', 'a' * 64, lifetime],
        input=prefix + '\nprintf VALIDATED\n', text=True, capture_output=True,
        env={'PATH': '/usr/bin:/bin', 'SUDO_UID': '1000'}, check=False,
    )
    assert result.returncode == 0
    assert result.stdout == 'VALIDATED'
