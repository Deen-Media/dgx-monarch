"""A Worker unit rendered for an earlier policy is stale, not foreign.

Every case runs the generated source probe against a private fake HOME. No
test here starts systemd, contacts a host, or executes a start or stop script;
restart's preflight meets a fake systemctl (``_quiet_user_manager``).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from dgx_monarch.cli import doctor, lifecycle, lifecycle_managed, update_installation
from dgx_monarch.cli.doctor_worker_context import worker_policy_row
from dgx_monarch.cli.lifecycle_managed import (
    POLICY_REMEDY,
    POLICY_STALE,
    POLICY_STALE_EXIT,
    legacy_policy_is_current,
    managed_source_probe,
    managed_start_guard,
    prepare_source_sync,
)
from dgx_monarch.cli.lifecycle_scripts import build_start_script
from dgx_monarch.cli.lifecycle_systemd import systemd_worker_unit
from dgx_monarch.cli.probe_certainty import FAIL, OK, WARN
from dgx_monarch.cli.systemd_unit import quote
from dgx_monarch.cli.update_transaction import Certainty, RepoSnapshot, UpdateRequest, execute_verified_update
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.monarch_launch import worker_policy_args
from dgx_monarch.monarch_policy import MonarchPolicy, encode_policy, parse_policy, policy_dict
from test_doctor_listener_generation import _config, cluster_rig  # noqa: F401  (fixture re-exported)
from test_update_transaction import TARGET, FakeOps

TOKEN = 'u-123456789abc-0123456789abcdef'  # noqa: S105 - fixture release identifier
NEW_TOKEN = 'u-abcdefabcdef-0011223344556677'  # noqa: S105 - fixture release identifier
SETUP = 's-0123456789abcdef-1'
SITE_PACKAGES = '/opt/worker/lib/python3.12/site-packages'
HOST = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
BASE = ClusterConfig(hosts=(HOST,), python_bin=sys.executable, transport_security='trusted_fabric')
KINDS = ('canonical', 'hardened', 'tokenless', 'setup')
EDITS = {
    'metrics_on': lambda config: replace(config, monarch=parse_policy({'diagnostics': {'metrics': True}})),
    'target_nic': lambda config: replace(config, monarch=parse_policy({'rdma': {'target': 'nic:mlx5_0'}})),
    'latent_on': lambda config: replace(config, rdma_latent_return=True),
}
# Only the driver reads the readiness budget, so the Worker token leaves it at its default.
DRIVER_ONLY = replace(BASE, monarch=parse_policy({'startup_timeout_s': 240}))


def _token(payload: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).decode()


OUT_OF_RANGE = _token({**policy_dict(MonarchPolicy()), 'startup_timeout_s': 1})
STALE_TOKEN = worker_policy_args(EDITS['metrics_on'](BASE), HOST)[1]
_DEFAULT = policy_dict(MonarchPolicy())
TAMPER = {
    'garbage_token': lambda text, token: text.replace(token, 'tampered-policy'),
    'default_not_canonical': lambda text, token: text.replace(token, 'e30='),
    'partial_payload': lambda text, token: text.replace(token, _token({'startup_timeout_s': 180})),
    'list_payload': lambda text, token: text.replace(token, 'W10='),
    'extra_key': lambda text, token: text.replace(token, _token({**_DEFAULT, 'extra': 1})),
    'string_for_int': lambda text, token: text.replace(token, _token({**_DEFAULT, 'startup_timeout_s': '180'})),
    'bool_for_int': lambda text, token: text.replace(token, _token({**_DEFAULT, 'startup_timeout_s': True})),
    'host_targets_entry': lambda text, token: text.replace(token, _token(
        {**_DEFAULT, 'rdma': {**_DEFAULT['rdma'], 'host_targets': {'worker': 'nic:mlx5_0'}}})),
    'spaced_encoding': lambda text, token: text.replace(token, base64.urlsafe_b64encode(
        json.dumps(_DEFAULT, sort_keys=True).encode()).decode()),
    'deep_nesting': lambda text, token: text.replace(token, base64.urlsafe_b64encode(
        ('[' * 6000 + ']' * 6000).encode()).decode()),
    'extra_argument': lambda text, token: text.replace(f'"{token}"', f'"{token}" "--unknown"'),
    'misordered_native': lambda text, token: text.replace(' "--runtime-policy"', ' "--native-rdma" "--runtime-policy"'),
    'stale_policy_and_body': lambda text, token: text.replace(token, STALE_TOKEN).replace('RestartSec=3', 'RestartSec=4'),
}


def suffix(config: ClusterConfig) -> str:
    return ' ' + ' '.join(quote(arg) for arg in worker_policy_args(config, HOST))


def render(kind: str, config: ClusterConfig = BASE, token: str = TOKEN) -> str:
    """The unit setup or a verified update writes for ``config``."""
    if kind == 'setup':
        lines = systemd_worker_unit(config, HOST, managed_source=True).splitlines()[1:]
        fence = next(line for line in lines if line.startswith('ExecStartPre='))
        lines.remove(fence)
        lines.insert(next(i for i, line in enumerate(lines) if line.startswith('ExecStart=')), fence)
        lines.insert(lines.index('RestartSec=3') + 1, 'TimeoutStopSec=20')
        text = '\n'.join([f'# dgxm-setup-token={SETUP.rsplit("-", 1)[0]} ordinal=1 source={"0" * 64}', *lines]) + '\n'
        return text.replace('PYTHONPATH=%h/.local/share/dgx-monarch/src',
                            f'PYTHONPATH=%h/.local/share/dgx-monarch/releases/{SETUP}/site')
    text = systemd_worker_unit(config, HOST, managed_source=True, update_token=token,
                               site_packages=SITE_PACKAGES if kind == 'hardened' else None)
    return text.replace(suffix(config) + '\n', '\n') if kind == 'tokenless' else text


@pytest.fixture(autouse=True)
def _quiet_user_manager(monkeypatch, tmp_path_factory):
    """An explicit fake systemctl, ahead of the battery's guard, for every script these tests run.

    Restart's preflight runs the start's own checks, which reload the user
    manager and ask it about the unit. The fake answers the reload with exit 0
    and the question as a real manager does: ``loaded`` from the unit file
    while there is one, else ``not-found`` and no file. The scripts run in a
    shell the lifecycle lock starts, which inherits PATH but no shell function,
    so the fake is a file first on PATH.
    """
    bindir = tmp_path_factory.mktemp('fake-systemctl')
    (bindir / 'systemctl').write_text('#!/bin/sh\ncase " $* " in *" show "*)\n'
                                      '  unit="$HOME/.config/systemd/user/dgxm-worker.service"; load=loaded\n'
                                      '  [ -f "$unit" ] || { load=not-found; unit=; }\n'
                                      '  printf "LoadState=%s\\nFragmentPath=%s\\nDropInPaths=\\n" "$load" "$unit";;\n'
                                      'esac\nexit 0\n')
    (bindir / 'systemctl').chmod(0o700)
    monkeypatch.setenv('PATH', f"{bindir}:{os.environ['PATH']}")


def run(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(['bash', '-s'], input=script, text=True, capture_output=True)


def probe_only(_config, _host, script, timeout=60):
    """Run a read-only probe; refuse to execute anything that starts or stops a Worker.

    Restart's preflight runs the start's own checks, which reload the user
    manager and ask it about the unit; the fake systemctl on PATH answers
    them (``_quiet_user_manager``).
    """
    for verb in ('start', 'stop', 'restart', 'enable', 'disable'):
        assert f'systemctl --user {verb} ' not in script, 'a start or stop script reached the test runner'
    return run(script)


def verdict(config: ClusterConfig) -> tuple[int, str]:
    result = run(managed_source_probe(config, HOST))
    return result.returncode, result.stdout.strip()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Publish one managed release link and its unit under a fake HOME."""
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'no-runtime'))

    def install(kind: str = 'canonical', text: str | None = None, token: str = TOKEN) -> Path:
        slot = SETUP if kind == 'setup' else token
        base = tmp_path / '.local/share/dgx-monarch'
        (base / 'releases' / slot / 'site').mkdir(parents=True, exist_ok=True)
        link = base / 'src'
        if link.is_symlink():
            link.unlink()
        link.symlink_to(f'releases/{slot}/site')
        unit = tmp_path / '.config/systemd/user/dgxm-worker.service'
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(render(kind) if text is None else text)
        for path in tmp_path.rglob('*'):
            if not path.is_symlink():
                path.chmod(0o700 if path.is_dir() else 0o600)
        return unit

    return install


class LogRecorder:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def warning(self, message: str, *args: object) -> None:
        self.lines.append(message % args)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('edit', sorted(EDITS))
def test_a_policy_edit_reads_stale_and_its_revert_reads_managed(installed, kind, edit):
    installed(kind)
    assert verdict(BASE) == (0, 'MANAGED')
    assert verdict(EDITS[edit](BASE)) == (POLICY_STALE_EXIT, POLICY_STALE)
    if kind != 'tokenless':  # a tokenless unit cannot carry the edited policy
        installed(kind, render(kind, EDITS[edit](BASE)))
        assert verdict(EDITS[edit](BASE)) == (0, 'MANAGED')
        assert verdict(BASE) == (POLICY_STALE_EXIT, POLICY_STALE)


@pytest.mark.parametrize('kind', KINDS)
def test_a_driver_only_budget_edit_keeps_the_unit_managed(installed, kind):
    installed(kind)
    assert worker_policy_args(DRIVER_ONLY, HOST) == worker_policy_args(BASE, HOST)
    assert legacy_policy_is_current(DRIVER_ONLY, HOST)
    assert verdict(DRIVER_ONLY) == (0, 'MANAGED')
    metrics = parse_policy({'startup_timeout_s': 240, 'diagnostics': {'metrics': True}})
    assert verdict(replace(DRIVER_ONLY, monarch=metrics)) == (POLICY_STALE_EXIT, POLICY_STALE)


def test_a_unit_written_with_a_custom_budget_reads_stale_once(installed):
    """A unit an older controller rendered with the budget in its token re-renders once."""
    old = encode_policy(parse_policy({'startup_timeout_s': 240}), HOST.name)
    installed('canonical', render('canonical').replace(worker_policy_args(BASE, HOST)[1], old))
    assert verdict(DRIVER_ONLY) == (POLICY_STALE_EXIT, POLICY_STALE)
    installed('canonical', render('canonical', DRIVER_ONLY))
    assert verdict(DRIVER_ONLY) == (0, 'MANAGED')


def test_an_external_setup_checkout_reads_stale_too(tmp_path, monkeypatch):
    from test_lifecycle_managed import external_setup_layout

    config, host, _package, _unit, _txn = external_setup_layout(tmp_path, monkeypatch)
    assert run(managed_source_probe(config, host)).stdout.strip() == 'MANAGED'
    result = run(managed_source_probe(replace(config, rdma_latent_return=True), host))
    assert (result.returncode, result.stdout.strip()) == (POLICY_STALE_EXIT, POLICY_STALE)


@pytest.mark.parametrize('damage', sorted(TAMPER))
def test_a_malformed_policy_stays_failed_source_layout(installed, damage):
    installed('canonical', TAMPER[damage](render('canonical'), worker_policy_args(BASE, HOST)[1]))
    for config in (BASE, EDITS['metrics_on'](BASE)):
        assert verdict(config) == (1, 'FAILED_SOURCE_LAYOUT')


def test_a_tokenless_unit_is_current_only_under_the_default_policy(installed):
    installed('tokenless')
    assert legacy_policy_is_current(BASE, HOST)
    assert verdict(BASE) == (0, 'MANAGED')
    elsewhere = replace(BASE, monarch=parse_policy({'rdma': {'host_targets': {'other': 'nic:mlx5_0'}}}))
    assert legacy_policy_is_current(elsewhere, HOST)
    assert verdict(elsewhere) == (0, 'MANAGED')
    for edit in EDITS.values():
        assert not legacy_policy_is_current(edit(BASE), HOST)
        assert verdict(edit(BASE)) == (POLICY_STALE_EXIT, POLICY_STALE)


def _row(text: str, kind: str) -> dict:
    home = '/home/user'
    site = f'{home}/.local/share/dgx-monarch/' + (f'releases/{SETUP}/site' if kind == 'setup' else 'src')
    return {'unit': base64.b64encode(text.encode()).decode(), 'sha256': hashlib.sha256(text.encode()).hexdigest(),
            'site': site, 'site_packages': SITE_PACKAGES if kind == 'hardened' else '', 'home': home,
            'user': 'user', 'live': {'kind': 'symlink', 'target': f'{home}/.local/share/dgx-monarch/releases/{TOKEN}/site'}}


@pytest.mark.parametrize('kind', KINDS)
def test_update_capture_accepts_a_stale_unit_for_rerendering(monkeypatch, kind):
    monkeypatch.setattr(update_installation.lifecycle, '_is_local', lambda _host: False)
    row = _row(render(kind), kind)
    for config in (BASE, DRIVER_ONLY, *(edit(BASE) for edit in EDITS.values())):
        assert update_installation.recognized_unit(config, HOST, row)


@pytest.mark.parametrize('damage', sorted(TAMPER))
def test_update_capture_refuses_a_malformed_policy(monkeypatch, damage):
    monkeypatch.setattr(update_installation.lifecycle, '_is_local', lambda _host: False)
    text = TAMPER[damage](render('canonical'), worker_policy_args(BASE, HOST)[1])
    for config in (BASE, EDITS['metrics_on'](BASE)):
        assert not update_installation.recognized_unit(config, HOST, _row(text, 'canonical'))


# Values an earlier release accepted and this one refuses: shape and encoding are valid.
REFUSED_VALUES = {
    'out_of_range': lambda: OUT_OF_RANGE,
    'single_group': lambda: _token({**_DEFAULT, 'rdma': {**_DEFAULT['rdma'], 'peer_device_affinity': 'groups:a,b'}}),
    'leading_zero': lambda: _token({**_DEFAULT, 'rdma': {**_DEFAULT['rdma'], 'target': 'gpu:07'}}),
    'otlp_path': lambda: _token({**_DEFAULT, 'diagnostics': {
        'metrics': False, 'otlp_endpoint': 'http://collector:4318/otlp', 'otlp_logs': True}}),
}


@pytest.mark.parametrize('value', sorted(REFUSED_VALUES))
def test_probe_and_update_both_take_a_now_refused_value_as_stale(installed, monkeypatch, value):
    """rev-pr-c 2 and rev-pr-a 3: the probe names the update as the remedy, so the update must
    accept the unit it names; it re-renders the policy from the fixed cluster.toml."""
    monkeypatch.setattr(update_installation.lifecycle, '_is_local', lambda _host: False)
    text = render('canonical').replace(worker_policy_args(BASE, HOST)[1], REFUSED_VALUES[value]())
    installed('canonical', text)
    for config in (BASE, EDITS['metrics_on'](BASE)):
        assert verdict(config) == (POLICY_STALE_EXIT, POLICY_STALE)
        assert update_installation.recognized_unit(config, HOST, _row(text, 'canonical'))


def test_source_sync_warns_with_host_verdict_and_remedy(installed, monkeypatch):
    installed('canonical')
    recorder = LogRecorder()
    monkeypatch.setattr(lifecycle_managed, 'log', recorder)
    assert prepare_source_sync(BASE, HOST, False, probe_only) == (False, True)
    assert recorder.lines == []
    assert prepare_source_sync(EDITS['latent_on'](BASE), HOST, False, probe_only) == (False, False)
    [line] = recorder.lines
    assert line.startswith('worker: POLICY_STALE: ')
    assert POLICY_REMEDY in line and 'TROUBLESHOOTING.md #113' in line


def test_every_failed_source_probe_is_logged(installed, monkeypatch):
    unit = installed('canonical')
    unit.write_text(unit.read_text().replace('RestartSec=3', 'RestartSec=4'))
    recorder = LogRecorder()
    monkeypatch.setattr(lifecycle_managed, 'log', recorder)
    assert prepare_source_sync(BASE, HOST, False, probe_only) == (False, False)
    assert prepare_source_sync(BASE, HOST, False, lambda *_a: subprocess.CompletedProcess([], 255, '', '')) == (False, None)
    assert recorder.lines[0].startswith('worker: FAILED_SOURCE_LAYOUT: ')
    assert 'not observed' in recorder.lines[1]


PROBE_ANSWERS = {
    'layout': (1, 'FAILED_SOURCE_LAYOUT\n', '', 'FAILED_SOURCE_LAYOUT', 'is not one dgx-monarch wrote'),
    'interpreter_missing': (127, '', 'bash: line 2: /home/user/monarch-env/bin/python: No such file or directory',
                            'FAILED_WORKER_INTERPRETER', 'could not run cluster.python'),
    'interpreter_not_executable': (126, '', 'bash: line 2: /opt/env/bin/python: Permission denied',
                                   'FAILED_WORKER_INTERPRETER', 'missing or not executable'),
    'lock_wrapper': (1, '', 'Traceback (most recent call last):\n  File "<string>", line 22\nRuntimeError: unsafe lock parent\n',
                     'FAILED_LIFECYCLE_LOCK', 'lifecycle lock wrapper failed'),
    'other_exit': (2, '', '', 'FAILED_SOURCE_PROBE', 'exited without a verdict'),
    # A clean exit whose last line is not the probe's one word is no verdict;
    # it never reads as PLAIN.
    'noise_after_word': (0, 'MANAGED\nsomething else\n', '', 'FAILED_SOURCE_PROBE', 'exited without a verdict'),
    'banner_only': (0, 'Welcome to the host\n', '', 'FAILED_SOURCE_PROBE', 'exited without a verdict'),
    'empty_clean_exit': (0, '', '', 'FAILED_SOURCE_PROBE', 'exited without a verdict'),
}


@pytest.mark.parametrize(('stdout', 'kind'), [
    ('Welcome to the host\nMANAGED\n', 'MANAGED'),
    ('Last login: today\n\nPLAIN\n', 'PLAIN'),
])
def test_a_banner_a_shell_prints_before_the_probe_word_changes_nothing(stdout, kind):
    """A start-up file may print first; the probe's word is last, and only it decides."""
    assert lifecycle_managed.probe_kind(subprocess.CompletedProcess([], 0, stdout, '')) == kind


@pytest.mark.parametrize('case', sorted(PROBE_ANSWERS))
def test_each_probe_failure_names_its_own_cause(case):
    code, stdout, stderr, kind, phrase = PROBE_ANSWERS[case]
    result = subprocess.CompletedProcess([], code, stdout, stderr)
    assert lifecycle_managed.probe_kind(result) == kind
    text = lifecycle_managed.probe_refusal('worker', kind, result)
    assert text.startswith(f'worker: {kind}: ') and phrase in text
    assert 'nothing was synced or started there' in text
    assert '/home/user' not in text and '/opt/env' not in text
    if case == 'layout':
        assert 'exit' not in text and 'stderr' not in text
    else:
        assert f'(exit {code})' in text
    if case == 'interpreter_missing':
        assert text.endswith('stderr: bash: line 2: ~/monarch-env/bin/python: No such file or directory')
    if case == 'interpreter_not_executable':
        assert text.endswith('stderr: bash: line 2: <path>: Permission denied')
    if case == 'lock_wrapper':
        assert text.endswith('stderr: RuntimeError: unsafe lock parent')
    if kind != 'FAILED_SOURCE_LAYOUT':
        assert 'not one dgx-monarch wrote' not in text


def test_stderr_tail_is_bounded_printable_and_home_relative():
    tail = lifecycle_managed.stderr_tail('first\n' + 'x\x1b[31m' + '/home/user/a ' * 60 + '\n\n')
    assert len(tail) == 200 and '\x1b' not in tail
    assert tail.startswith('x?[31m~/a ~/a')
    assert lifecycle_managed.stderr_tail('') == '' and lifecycle_managed.stderr_tail(None) == ''
    assert lifecycle_managed.stderr_tail("denied: '/Users/user/x' and /srv/data") == "denied: '~/x' and <path>"
    assert lifecycle_managed.stderr_tail('bash: /' + 'root/env/bin/python: No such file') == (
        'bash: ~/env/bin/python: No such file')
    assert lifecycle_managed.stderr_tail('bash: /rootless/x: No such file') == 'bash: <path>: No such file'


@pytest.mark.parametrize(('line', 'expected'), [
    pytest.param('bash: line 3: /srv/Client Name/venv/bin/python: No such file or directory',
                 'bash: line 3: <path>: No such file or directory', id='bash_space'),
    pytest.param("python: can't open file '/data/acme,inc/x': [Errno 2] No such file or directory",
                 "python: can't open file '<path>': [Errno 2] No such file or directory", id='quoted_comma'),
    pytest.param("PermissionError: [Errno 13] Permission denied: '/opt/a:b/secret'",
                 "PermissionError: [Errno 13] Permission denied: '<path>'", id='quoted_colon'),
    pytest.param('FileNotFoundError: "/srv/it\'s here/x"', 'FileNotFoundError: "<path>"', id='double_quoted'),
    pytest.param('bash: line 1: /path: No such file', 'bash: line 1: <path>: No such file', id='bash_plain'),
    pytest.param('bash: line 1: /a b/x: cannot execute: required file not found',
                 'bash: line 1: <path>: cannot execute: required file not found', id='bash_error_colon'),
])
def test_stderr_tail_redacts_a_whole_path_with_spaces_commas_or_colons(line, expected):
    """rev-pr-c 3: a fragment after a space, comma or colon must not survive."""
    assert lifecycle_managed.stderr_tail(line) == expected


def test_a_missing_interpreter_path_with_a_space_and_comma_is_redacted_whole(installed, tmp_path, monkeypatch):
    installed('canonical')
    recorder = LogRecorder()
    monkeypatch.setattr(lifecycle_managed, 'log', recorder)
    missing = replace(BASE, python_bin=str(tmp_path / 'Client Name,inc' / 'bin' / 'python'))
    assert prepare_source_sync(missing, HOST, False, probe_only) == (False, False)
    [line] = recorder.lines
    assert line.startswith('worker: FAILED_WORKER_INTERPRETER: ') and '(exit 127)' in line
    tail = line.rsplit('; stderr: ', 1)[1]
    assert tail.startswith('bash: line ') and tail.endswith(': <path>: No such file or directory')
    assert 'Client' not in line and 'Name' not in line and 'inc/' not in line


def test_a_missing_worker_interpreter_is_not_reported_as_foreign_layout(installed, tmp_path, monkeypatch):
    installed('canonical')
    recorder = LogRecorder()
    monkeypatch.setattr(lifecycle_managed, 'log', recorder)
    missing = replace(BASE, python_bin=str(tmp_path / 'absent-env' / 'bin' / 'python'))
    assert prepare_source_sync(missing, HOST, False, probe_only) == (False, False)
    [line] = recorder.lines
    assert line.startswith('worker: FAILED_WORKER_INTERPRETER: ') and '(exit 127)' in line
    assert 'stderr: ' in line and str(tmp_path) not in line


def test_an_unsafe_lock_directory_is_named_as_the_lock_wrapper(installed, tmp_path, monkeypatch):
    installed('canonical')
    state = tmp_path / '.local' / 'state' / 'dgx-monarch'
    state.mkdir(parents=True)
    state.chmod(0o777)
    recorder = LogRecorder()
    monkeypatch.setattr(lifecycle_managed, 'log', recorder)
    assert prepare_source_sync(BASE, HOST, False, probe_only) == (False, False)
    [line] = recorder.lines
    assert line.startswith('worker: FAILED_LIFECYCLE_LOCK: ') and '(exit 1)' in line
    assert line.endswith('stderr: RuntimeError: unsafe lock parent')


@pytest.mark.parametrize('code', [1, 126, 127, 2])
def test_restart_refuses_any_definite_probe_failure_before_stopping(monkeypatch, capsys, code):
    def runner(_config, _host, _script, timeout=60):
        return subprocess.CompletedProcess([], code, '', 'RuntimeError: unsafe lock parent')

    events = _record_lifecycle(monkeypatch, runner)
    assert lifecycle.restart(BASE, sync=False) is False
    assert events == []
    out = capsys.readouterr().out
    assert f'(exit {code})' in out
    assert out.rstrip().endswith('restart refused before stopping any Worker service')


def _record_lifecycle(monkeypatch, runner=probe_only) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(lifecycle, 'run_on_host', runner)
    monkeypatch.setattr(lifecycle, 'down', lambda _config, **_kwargs: events.append('down') or True)
    monkeypatch.setattr(lifecycle, 'up', lambda _config, *, sync, **_kwargs: events.append(f'up:{sync}') or True)
    monkeypatch.setattr(lifecycle.time, 'sleep', lambda _seconds: None)
    return events


@pytest.mark.parametrize('sync', [False, True])
def test_restart_refuses_a_stale_host_before_stopping_any_worker(installed, monkeypatch, capsys, sync):
    installed('canonical')
    events = _record_lifecycle(monkeypatch)
    assert lifecycle.restart(EDITS['metrics_on'](BASE), sync=sync) is False
    assert events == []
    out = capsys.readouterr().out
    assert '  worker: POLICY_STALE: ' in out and POLICY_REMEDY in out
    assert out.rstrip().endswith('restart refused before stopping any Worker service')
    # The package, when restart copies it, goes out before the stop; the start then copies nothing.
    # A managed release slot needs no copy, so the sync answers at its source check.
    monkeypatch.setattr(lifecycle, '_is_local', lambda _host: False)
    assert lifecycle.restart(BASE, sync=sync) is True
    assert events == ['down', 'up:False']


def test_restart_refuses_a_foreign_unit_before_stopping_any_worker(installed, monkeypatch, capsys):
    unit = installed('canonical')
    unit.write_text(unit.read_text().replace('RestartSec=3', 'RestartSec=4'))
    events = _record_lifecycle(monkeypatch)
    assert lifecycle.restart(BASE, sync=False) is False
    assert events == []
    assert 'worker: FAILED_SOURCE_LAYOUT: ' in capsys.readouterr().out


@pytest.mark.parametrize('answer', [OSError('no route'), subprocess.TimeoutExpired('ssh', 60), 255])
def test_an_unanswered_source_probe_refuses_the_restart_before_any_stop(monkeypatch, capsys, answer):
    """A host that gives no answer cannot be stopped either: stopping the rest would leave them down."""
    def runner(_config, _host, _script, timeout=60):
        if isinstance(answer, BaseException):
            raise answer
        return subprocess.CompletedProcess([], answer, '', '')

    events = _record_lifecycle(monkeypatch, runner)
    assert lifecycle.restart(BASE, sync=False) is None
    assert events == []
    out = capsys.readouterr().out
    assert 'could not be stopped either' in out
    assert out.rstrip().endswith('restart refused before stopping any Worker service')


@pytest.mark.parametrize('stop', [None, False])
def test_a_restart_whose_stop_did_not_finish_everywhere_starts_again_what_it_stopped(monkeypatch, capsys, stop):
    """The reachable Worker is never left down: only the hosts whose loop stopped start again."""
    second = HostConfig(name='worker-b', address='tcp://192.0.2.3:26600')
    config = ClusterConfig(hosts=(HOST, second), python_bin=sys.executable, transport_security='trusted_fabric')
    started: list[tuple[str, ...]] = []

    def down(_config, *, stopped):
        stopped.append(HOST)
        return stop

    monkeypatch.setattr(lifecycle_managed, 'restart_preflight', lambda *_a: True)
    monkeypatch.setattr(lifecycle, 'restart_preflight', lambda *_a: True)
    monkeypatch.setattr(lifecycle, 'down', down)
    monkeypatch.setattr(lifecycle, 'up', lambda _config, *, sync, only=None: started.append(
        tuple(sorted(only)) if only is not None else ('all',)) or True)
    monkeypatch.setattr(lifecycle.time, 'sleep', lambda _seconds: None)

    assert lifecycle.restart(config, sync=False) is stop
    assert started == [(HOST.address,)]
    assert 'starting again the Worker services it stopped or began to stop (worker)' in capsys.readouterr().out


def test_up_refuses_a_stale_host_at_its_source_check(installed, monkeypatch, capsys):
    installed('canonical')
    scripts: list[str] = []
    recorder = LogRecorder()
    monkeypatch.setattr(lifecycle_managed, 'log', recorder)
    monkeypatch.setattr(lifecycle, '_is_local', lambda _host: False)
    monkeypatch.setattr(lifecycle, 'run_on_host', lambda *args, **kwargs: scripts.append(args[2]) or probe_only(*args))
    assert lifecycle.up(EDITS['latent_on'](BASE)) is False
    # The start's own checks run before the copy and name the stale policy there.
    assert len(scripts) == 1
    out = capsys.readouterr().out
    assert '  worker: POLICY_STALE: ' in out and POLICY_REMEDY in out
    assert 'worker: nothing was copied, stopped or started there' in out
    assert recorder.lines == []


def test_up_without_sync_prints_the_stale_remedy_from_its_start_guard(installed, monkeypatch, capsys):
    installed('canonical')
    edited = EDITS['metrics_on'](BASE)

    def guard_only(config, host, script, timeout=60):
        # Execute only the guard the start payload opens with, never the payload.
        assert managed_start_guard(config, host, f'"$HOME/{lifecycle._MANAGED_SRC_REL}"') in script
        return run(managed_start_guard(config, host, '"$HOME/unused"') + 'echo GUARD_PASSED\n')

    monkeypatch.setattr(lifecycle, '_is_local', lambda _host: False)
    monkeypatch.setattr(lifecycle, 'run_on_host', guard_only)
    assert lifecycle.up(edited, sync=False) is False
    out = capsys.readouterr().out
    # The guard stops the start before it chooses systemd or nohup, so neither is named.
    assert 'worker: FAILED (tcp://192.0.2.2:26600)' in out
    assert '    worker: POLICY_STALE: ' in out and POLICY_REMEDY in out and 'stdout:' not in out


def test_only_an_update_owned_start_accepts_a_stale_unit(installed):
    installed('canonical')
    edited = EDITS['metrics_on'](BASE)
    refused = run(managed_start_guard(edited, HOST, '/plain') + 'echo GUARD_PASSED\n')
    assert (refused.returncode, refused.stdout.strip()) == (1, POLICY_STALE)
    accepted = run(managed_start_guard(edited, HOST, '/plain', allow_stale=True) + 'echo "$DGXM_START_SOURCE"\n')
    assert accepted.returncode == 0
    assert accepted.stdout.strip().endswith('/.local/share/dgx-monarch/src')
    arguments = {'pattern': 'worker_loop', 'pythonpath': '"$HOME/src"', 'unit_name': 'dgxm-worker.service',
                 'log_path': '$HOME/log', 'pybin_shell': '', 'loop_args': ''}
    plain_start = build_start_script(edited, HOST, generation=None, **arguments)
    update_start = build_start_script(edited, HOST, generation=TOKEN, **arguments)
    assert f'{POLICY_STALE_EXIT}:{POLICY_STALE}) echo {POLICY_STALE}; exit 1;;' in plain_start
    assert f'echo {POLICY_STALE}; exit 1' not in update_start


def test_doctor_policy_row_names_each_verdict():
    assert worker_policy_row('h1', ['torchmonarch=x', 'dgxm_worker_policy=MANAGED'])[:2] == (OK, 'h1 worker policy')
    assert worker_policy_row('h1', ['dgxm_worker_policy=PLAIN'])[:2] == (OK, 'h1 worker policy')
    status, name, detail = worker_policy_row('h1', ['dgxm_worker_policy=POLICY_STALE'])
    assert (status, name) == (FAIL, 'h1 worker policy')
    assert detail.startswith('STALE: ') and POLICY_REMEDY in detail and 'TROUBLESHOOTING.md #113' in detail
    status, _name, detail = worker_policy_row('h1', ['torchmonarch=x'])
    assert status == WARN and detail.startswith('unobserved:')


@pytest.mark.parametrize(('verdict_line', 'status'), [('MANAGED', OK), ('POLICY_STALE', FAIL)])
def test_doctor_reports_the_policy_row_from_the_host_probe(cluster_rig, capsys, verdict_line, status):  # noqa: F811
    from dgx_monarch import TORCHMONARCH_PIN

    stdout = (f'torchmonarch={TORCHMONARCH_PIN} torch=2.test comfy=True nccl_proto=unset\n'
              f'fabric_iface=up rdma_active=2\ndgxm_worker_policy={verdict_line}\n')
    cluster_rig.setattr(doctor, 'run_on_host', lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout, ''))
    rows = doctor._doctor_rows(_config('tcp://192.0.2.1:26600'))
    capsys.readouterr()
    [row] = [row for row in rows if row['name'] == 'h1 worker policy']
    assert row['status'] == status
    assert (row in doctor._failures(rows)) is (status == FAIL)


def test_update_activation_renders_the_current_policy_through_the_attested_writer(installed, monkeypatch):
    edited = EDITS['metrics_on'](BASE)
    prior = render('canonical')
    requests: list[dict] = []
    monkeypatch.setattr(update_installation, 'installation_script', lambda request: requests.append(request) or 'true')

    def runner(_config, _host, script, _timeout):
        assert 'true' in script  # the request never executes here
        return subprocess.CompletedProcess([], 0, 'ACTIVATED\n', '')

    snapshot = {'unit': base64.b64encode(prior.encode()).decode(), 'site_packages': ''}
    assert update_installation.change_installation(edited, HOST, NEW_TOKEN, snapshot, runner) is Certainty.SUCCEEDED
    [request] = requests
    assert request['operation'] == 'activate' and request['prior'] is snapshot and request['token'] == NEW_TOKEN
    unit = base64.b64decode(request['unit']).decode()
    assert unit == render('canonical', edited, NEW_TOKEN)
    assert suffix(edited) + '\n' in unit
    installed('canonical', unit, NEW_TOKEN)
    assert verdict(edited) == (0, 'MANAGED')
    assert verdict(BASE) == (POLICY_STALE_EXIT, POLICY_STALE)


def _same_target_ops() -> FakeOps:
    ops = FakeOps()
    ops.snapshots = [RepoSnapshot(TARGET, True, True), RepoSnapshot(TARGET, True, True)]
    return ops


def test_a_same_target_verified_update_runs_the_whole_transaction():
    ops = _same_target_ops()
    result = execute_verified_update(UpdateRequest('HEAD', assume_yes=True), ops)
    assert result.code == 'updated'
    assert ops.events == [
        'resolve:HEAD', f'repo:{TARGET}', 'activity', f'stage:{TARGET}', f'repo:{TARGET}', 'activity',
        'stop', 'activate', 'start_no_sync', 'doctor', 'cluster_smoke', 'readback', 'commit_driver',
        'finalize', 'retire', 'cleanup',
    ]


def test_a_same_target_update_restores_the_prior_units_when_doctor_fails():
    from test_update_transaction import FAIL as FAILED

    ops = _same_target_ops()
    ops.doctor_result = FAILED
    result = execute_verified_update(UpdateRequest('HEAD', assume_yes=True), ops)
    assert result.code == 'doctor_failed'
    assert ops.events[-5:] == ['doctor', 'stop', 'compensate', 'start_no_sync', 'cleanup']
    assert result.receipt['status'] == 'failed'


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(['git', '-C', str(repo), '-c', 'user.name=Test',
                                    '-c', 'user.email=test@example.test', *args], text=True).strip()


def test_head_target_resolves_to_the_installed_commit_even_ahead_of_origin(tmp_path):
    from dgx_monarch.cli.update_command import SystemUpdateOps

    remote = tmp_path / 'origin'
    remote.mkdir()
    _git(remote, 'init', '-b', 'main')
    _git(remote, 'commit', '--allow-empty', '-m', 'published')
    local = tmp_path / 'local'
    subprocess.run(['git', 'clone', str(remote), str(local)], check=True, capture_output=True)
    _git(local, 'commit', '--allow-empty', '-m', 'installed but unpublished')
    config_file = tmp_path / 'cluster.toml'
    config_file.write_text('# fixture\n')
    ops = SystemUpdateOps(local, ClusterConfig(source=str(config_file)))
    head = _git(local, 'rev-parse', 'HEAD')
    assert ops.resolve_target('HEAD') == head
    assert ops.repo_snapshot(head) == RepoSnapshot(head, True, True)
