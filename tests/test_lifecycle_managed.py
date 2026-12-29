"""Immutable release slots survive ordinary lifecycle operations."""
from __future__ import annotations

import os
import pwd
import subprocess
import sys

import pytest

from account_helpers import only_group
from dgx_monarch.cli import lifecycle, lifecycle_host, lifecycle_managed, lifecycle_systemd
from dgx_monarch.cli.lifecycle_managed import managed_source_probe, managed_start_guard, probe_kind, probe_refusal
from dgx_monarch.config import ClusterConfig, HostConfig

TOKEN = 'u-123456789abc-0123456789abcdef'  # noqa: S105 - fixture release identifier


def layout(tmp_path, monkeypatch, *, absolute=False):
    monkeypatch.setenv('HOME', str(tmp_path))
    host = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
    config = ClusterConfig(hosts=(host,), python_bin=sys.executable)
    base = tmp_path / '.local/share/dgx-monarch'
    site = base / 'releases' / TOKEN / 'site'
    site.mkdir(parents=True)
    (site / 'keep.py').write_text('original release\n')
    (base / 'src').symlink_to(site if absolute else f'releases/{TOKEN}/site')
    unit = tmp_path / '.config/systemd/user/dgxm-worker.service'
    unit.parent.mkdir(parents=True)
    unit.write_text(lifecycle_systemd.systemd_worker_unit(
        config, host, managed_source=True, update_token=TOKEN))
    for path in tmp_path.rglob('*'):
        if not path.is_symlink():
            path.chmod(0o700 if path.is_dir() else 0o600)
    return config, host, base, site, unit


def run(script):
    return subprocess.run(['bash', '-s'], input=script, text=True, capture_output=True)


@pytest.mark.parametrize('absolute', [False, True])
def test_sync_preserves_update_slot(tmp_path, monkeypatch, absolute):
    config, host, base, site, _unit = layout(tmp_path, monkeypatch, absolute=absolute)
    monkeypatch.setattr(lifecycle, '_is_local', lambda host: False)
    calls = []
    def runner(config, host, script, timeout=60):
        calls.append(script)
        return run(script)
    monkeypatch.setattr(lifecycle, 'run_on_host', runner)
    assert lifecycle.sync_package(config, host) is True
    assert len(calls) == 1
    assert (site / 'keep.py').read_text() == 'original release\n'
    assert (base / 'src').is_symlink()


@pytest.mark.parametrize('damage', ['unit', 'token', 'outside', 'dropin', 'missing', 'parent'])
def test_foreign_layout_refused_before_sync(tmp_path, monkeypatch, damage):
    config, host, base, site, unit = layout(tmp_path, monkeypatch)
    if damage == 'unit':
        unit.write_text(unit.read_text().replace('RestartSec=3', 'RestartSec=4'))
    elif damage == 'token':
        unit.write_text(unit.read_text().replace(TOKEN, 'u-ffffffffffff-ffffffffffffffff'))
    elif damage == 'outside':
        (base / 'src').unlink()
        (base / 'src').symlink_to(tmp_path)
    elif damage == 'dropin':
        directory = unit.parent / 'dgxm-worker.service.d'
        directory.mkdir()
        (directory / 'foreign.conf').write_text('[Service]\n')
    elif damage == 'missing':
        unit.unlink()
    else:
        site.rename(base / 'saved')
        site.symlink_to(base / 'saved')
    result = run(managed_source_probe(config, host))
    # A refusal names what the operator has to remove before its verdict: the
    # drop-in, or the link that an uninstall leaves when it removes the unit.
    found = {'dropin': ['FOUND ~/.config/systemd/user/dgxm-worker.service.d/foreign.conf'],
             'missing': ['FOUND ~/.local/share/dgx-monarch/src']}.get(damage, [])
    assert result.returncode != 0 and result.stdout.splitlines() == [*found, 'FAILED_SOURCE_LAYOUT']
    monkeypatch.setattr(lifecycle, '_is_local', lambda host: False)
    monkeypatch.setattr(lifecycle, 'run_on_host', lambda c, h, script, timeout=60: run(script))
    assert lifecycle.sync_package(config, host) is False
    assert (base / 'src').is_symlink()


def test_managed_start_uses_installed_slot_not_checkout(tmp_path, monkeypatch):
    config, host, base, _site, unit = layout(tmp_path, monkeypatch, absolute=True)
    result = run(managed_start_guard(config, host, '/unrelated/checkout') + '\nprintf "%s" "$DGXM_START_SOURCE"')
    assert result.returncode == 0
    assert result.stdout == str(base / 'src')
    unit.unlink()
    result = run(managed_start_guard(config, host, '/unrelated/checkout') + '\necho STARTED')
    assert result.returncode != 0 and 'STARTED' not in result.stdout


@pytest.fixture
def linked_home(tmp_path):
    """A home whose parent folder is a link, as when /home is a link to a data disk."""
    (tmp_path / 'disk/user').mkdir(parents=True)
    (tmp_path / 'home').symlink_to(tmp_path / 'disk')
    return tmp_path / 'home/user'


@pytest.mark.parametrize('absolute', [False, True])
def test_a_home_below_a_linked_folder_keeps_its_release_slot(linked_home, monkeypatch, absolute):
    config, host, base, site, _unit = layout(linked_home, monkeypatch, absolute=absolute)
    assert site.resolve() != site  # the layout under test: only a folder above the home is a link
    result = run(managed_source_probe(config, host))
    assert (result.returncode, result.stdout.strip()) == (0, 'MANAGED')
    started = run(managed_start_guard(config, host, '/unrelated/checkout', allow_stale=True)
                  + '\nprintf "%s" "$DGXM_START_SOURCE"')
    assert (started.returncode, started.stdout) == (0, str(base / 'src'))


@pytest.mark.parametrize('level', ['.local', '.local/share/dgx-monarch', '.local/share/dgx-monarch/releases',
                                   f'.local/share/dgx-monarch/releases/{TOKEN}',
                                   f'.local/share/dgx-monarch/releases/{TOKEN}/site'])
@pytest.mark.parametrize('above', ['plain', 'linked'])
def test_a_link_from_the_home_down_is_still_refused(tmp_path, linked_home, monkeypatch, above, level):
    home = linked_home if above == 'linked' else tmp_path / 'disk/user'
    config, host, _base, _site, _unit = layout(home, monkeypatch)
    moved = home / 'moved'
    (home / level).rename(moved)
    (home / level).symlink_to(moved)
    result = run(managed_source_probe(config, host))
    assert (result.returncode, result.stdout.strip()) == (1, 'FAILED_SOURCE_LAYOUT')


def test_a_link_left_without_its_unit_is_named_with_a_true_cause(tmp_path, monkeypatch):
    """dgxm uninstall removes the unit and leaves the link: the next start has to name the link."""
    config, host, base, _site, unit = layout(tmp_path, monkeypatch)
    unit.unlink()
    result = run(managed_source_probe(config, host))
    refusal = probe_refusal('worker', probe_kind(result), result)
    assert 'or the link was left behind when its unit was removed;' in refusal
    assert refusal.endswith('found: ~/.local/share/dgx-monarch/src (remove or move it, then rerun)')
    # What the text asks for is enough.
    (base / 'src').unlink()
    assert run(managed_source_probe(config, host)).stdout.strip() == 'PLAIN'


def test_plain_source_is_still_syncable(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    host = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
    config = ClusterConfig(hosts=(host,), python_bin=sys.executable)
    assert run(managed_source_probe(config, host)).stdout.strip() == 'PLAIN'


def test_managed_renderer_needs_no_locality(monkeypatch):
    monkeypatch.setattr(lifecycle_systemd, 'is_local', lambda h: pytest.fail('no lookup'))
    host = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
    text = lifecycle_systemd.systemd_worker_unit(ClusterConfig(), host, managed_source=True, update_token=TOKEN)
    assert text.startswith(f'# dgxm-update-token={TOKEN}\n')
    assert 'ExecStartPre=' in text
    assert 'PYTHONPATH=%h/.local/share/dgx-monarch/src' in text


def test_unknown_locality_never_ssh_falls_back(monkeypatch):
    monkeypatch.setattr(lifecycle, '_is_local', lambda h: None)
    monkeypatch.setattr(lifecycle.subprocess, 'run', lambda *a, **kw: pytest.fail('no transport'))
    host = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
    with pytest.raises(OSError, match='locality'):
        lifecycle.run_on_host(ClusterConfig(), host, 'echo mutation', require_known_locality=True)
    assert lifecycle.sync_package(ClusterConfig(), host) is None


def test_verified_pair_allows_local_but_refuses_other_user_and_aliases(monkeypatch):
    monkeypatch.setattr(lifecycle_host.socket, 'getaddrinfo', lambda *a: [])
    local = HostConfig(name='local', address='tcp://192.0.2.1:26600')
    remote = HostConfig(name='remote', address='tcp://192.0.2.2:26600')
    def probe(host):
        return host.name == 'local'
    assert lifecycle_host.remote_colocation_error((local, remote), probe) is None
    alias = HostConfig(name='alias', address='tcp://192.0.2.2:26601')
    assert 'duplicate' in lifecycle_host.remote_colocation_error((remote, alias), probe)
    other = HostConfig(name='local', address=local.address, ssh_user=pwd.getpwuid(os.geteuid()).pw_name + '-other')
    assert 'different SSH user' in lifecycle_host.remote_colocation_error((other, remote), probe)


def test_hardened_update_unit_preserves_isolation(tmp_path, monkeypatch):
    config, host, _base, _site, unit = layout(tmp_path, monkeypatch)
    text = lifecycle_systemd.systemd_worker_unit(
        config, host, managed_source=True, update_token=TOKEN,
        site_packages='/opt/worker/lib/python3.12/site-packages')
    unit.write_text(text)
    assert '"-i"' in text and '"-S" "-P" "-s" "-B"' in text
    assert 'UnsetEnvironment=' in text and 'KillMode=control-group' in text
    assert run(managed_source_probe(config, host)).stdout.strip() == 'MANAGED'
    unit.write_text(text.replace('"-S" ', ''))
    assert run(managed_source_probe(config, host)).returncode != 0


def test_setup_slot_is_authenticated(tmp_path, monkeypatch):
    config, host, base, site, unit = layout(tmp_path, monkeypatch)
    setup = 's-0123456789abcdef-1'
    new = base / 'releases' / setup
    site.parent.rename(new)
    (base / 'src').unlink()
    (base / 'src').symlink_to(f'releases/{setup}/site')
    text = lifecycle_systemd.systemd_worker_unit(config, host, managed_source=True)
    lines = text.splitlines()[1:]
    fence = next(line for line in lines if line.startswith('ExecStartPre='))
    lines.remove(fence)
    index = next(i for i, line in enumerate(lines) if line.startswith('ExecStart='))
    lines.insert(index, fence)
    lines.insert(lines.index('RestartSec=3') + 1, 'TimeoutStopSec=20')
    text = '\n'.join([f'# dgxm-setup-token=s-0123456789abcdef ordinal=1 source={"0" * 64}', *lines]) + '\n'
    text = text.replace('PYTHONPATH=%h/.local/share/dgx-monarch/src', f'PYTHONPATH=%h/.local/share/dgx-monarch/releases/{setup}/site')
    unit.write_text(text)
    assert run(managed_source_probe(config, host)).stdout.strip() == 'MANAGED'
    unit.write_text(text.replace('RestartSec=3', 'RestartSec=99'))
    assert run(managed_source_probe(config, host)).returncode != 0


def test_unknown_aliases_and_multiple_local_hosts_are_refused(monkeypatch):
    first = HostConfig(name='first', address='tcp://192.0.2.1:26600')
    second = HostConfig(name='second', address='tcp://192.0.2.2:26600')
    assert 'definite' in lifecycle_host.remote_colocation_error((first, second), lambda h: None)
    assert 'duplicate' in lifecycle_host.remote_colocation_error((first, second), lambda h: True)
    monkeypatch.setattr(lifecycle_host.socket, 'getaddrinfo', lambda *a: [(0, 0, 0, '', ('198.51.100.4', 0))])
    assert 'duplicate' in lifecycle_host.remote_colocation_error((first, second), lambda h: False)


@pytest.mark.parametrize('address, local', [
    ('192.0.2.1', True), ('192.0.2.255', False), ('198.51.100.1', True), ('198.51.100.2', False),
    ('2001:db8::1', True), ('2001:db8:1::1', True), ('2001:db8:1::2', False), ('192.0.2.9', False),
])
def test_only_this_end_of_a_link_is_an_address_of_this_machine(monkeypatch, address, local):
    printed = (
        '2: eth0    inet 192.0.2.1/24 brd 192.0.2.255 scope global eth0\\       valid_lft forever\n'
        '2: eth0    inet6 2001:db8::1/64 scope global \\       valid_lft forever\n'
        '3: cable0    inet 198.51.100.1 peer 198.51.100.2/32 scope global cable0\\       valid_lft forever\n'
        '3: cable0    inet6 2001:db8:1::1 peer 2001:db8:1::2/128 scope global \\       valid_lft forever\n')
    monkeypatch.setattr(lifecycle_host.subprocess, 'run',
                        lambda command, **_kw: subprocess.CompletedProcess(command, 0, printed, ''))
    assert lifecycle_host.is_local(HostConfig(name=address, address='tcp://192.0.2.7:26600')) is local


def test_ordinary_up_keeps_release_slot(tmp_path, monkeypatch):
    config, _host, _base, site, _unit = layout(tmp_path, monkeypatch)
    from dataclasses import replace
    config = replace(config, transport_security='trusted_fabric')
    monkeypatch.setattr(lifecycle, '_is_local', lambda host: True)
    scripts = []
    def runner(config, host, script, timeout=60):
        scripts.append(script)
        if len(scripts) == 1:
            return run(script)
        assert 'DGXM_START_SOURCE=' in script
        return subprocess.CompletedProcess([], 0, 'STARTED_SYSTEMD\n', '')
    monkeypatch.setattr(lifecycle, 'run_on_host', runner)
    monkeypatch.setattr(lifecycle, 'start_check_refusal', lambda *_a, **_k: None)  # the start may go on
    monkeypatch.setattr(lifecycle.actor_sweep, 'report_result', lambda *a: True)
    assert lifecycle.up(config) is True
    assert len(scripts) == 2
    assert (site / 'keep.py').read_text() == 'original release\n'


def external_setup_layout(tmp_path, monkeypatch):
    import hashlib
    import json

    from dgx_monarch.cli.setup_services import SetupServiceRequest
    from dgx_monarch.cli.setup_services_platform import SystemSetupServiceOps

    config, host, base, _site, unit = layout(tmp_path, monkeypatch)
    package = tmp_path / 'checkout with % and space/src/dgx_monarch'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('# fixture\n')
    token = 's-0123456789abcdef'  # noqa: S105 - fixture release identifier
    digest = '0' * 64
    request = SetupServiceRequest(config, package, digest, True, True)
    ops = SystemSetupServiceOps(request, local_detector=lambda h: True, token_factory=lambda: token)
    text = ops._unit(host, 1)
    unit.write_text(text)
    (base / 'src').unlink()
    (base / 'src').symlink_to(package.parent)
    txn = tmp_path / '.local/state/dgx-monarch/setup' / f'{token}-1'
    txn.mkdir(parents=True)
    info = txn.stat()
    common = {'token': token, 'ordinal': 1, 'source_manifest': digest,
              'txn_dev': info.st_dev, 'txn_ino': info.st_ino, 'managed_source': False}
    transaction = {**common, 'link_target': str(package.parent),
                   'unit_sha256': hashlib.sha256(text.encode()).hexdigest()}
    proof = {**common, 'site_dev': package.parent.stat().st_dev, 'site_ino': package.parent.stat().st_ino,
             'package_dev': package.stat().st_dev, 'package_ino': package.stat().st_ino}
    (txn / 'transaction.json').write_text(json.dumps(transaction))
    (txn / 'verified.json').write_text(json.dumps(proof))
    for path in tmp_path.rglob('*'):
        if not path.is_symlink():
            path.chmod(0o700 if path.is_dir() else 0o600)
    return config, host, package, unit, txn


def test_local_setup_external_checkout_remains_usable(tmp_path, monkeypatch):
    config, host, package, _unit, _txn = external_setup_layout(tmp_path, monkeypatch)
    result = run(managed_source_probe(config, host))
    assert result.returncode == 0 and result.stdout.strip() == 'MANAGED'
    monkeypatch.setattr(lifecycle, '_is_local', lambda h: True)
    monkeypatch.setattr(lifecycle, 'run_on_host', lambda c, h, script, timeout=60: run(script))
    assert lifecycle.sync_package(config, host) is True
    assert (package / '__init__.py').read_text() == '# fixture\n'


def test_local_setup_external_checkout_survives_a_disk_that_got_another_device_number(tmp_path, monkeypatch):
    """NFS and btrfs number a mount when it is made, so the numbers setup recorded can differ after a reboot."""
    import json

    config, host, _package, _unit, txn = external_setup_layout(tmp_path, monkeypatch)
    renumbered = 0
    for name in ('transaction.json', 'verified.json'):
        record = json.loads((txn / name).read_text())
        for key in [key for key in record if key.endswith('_dev')]:
            record[key] += 1
            renumbered += 1
        (txn / name).write_text(json.dumps(record))
    assert renumbered == 4
    result = run(managed_source_probe(config, host))
    assert (result.returncode, result.stdout.strip()) == (0, 'MANAGED')


@pytest.mark.parametrize('damage', ['record', 'inode', 'transaction', 'unit', 'link', 'missing', 'symlink_record'])
def test_local_setup_external_checkout_needs_exact_proof(tmp_path, monkeypatch, damage):
    import json

    config, host, package, unit, txn = external_setup_layout(tmp_path, monkeypatch)
    if damage == 'record':
        proof = json.loads((txn / 'verified.json').read_text())
        proof['managed_source'] = True
        (txn / 'verified.json').write_text(json.dumps(proof))
    elif damage == 'inode':
        package.rename(package.with_name('old_package'))
        package.mkdir(mode=0o700)
    elif damage == 'transaction':
        old = txn.rename(txn.with_name('old_transaction'))
        txn.mkdir(mode=0o700)
        for name in ('transaction.json', 'verified.json'):
            (old / name).rename(txn / name)
    elif damage == 'unit':
        unit.write_text(unit.read_text().replace('RestartSec=3', 'RestartSec=4'))
    elif damage == 'link':
        link = tmp_path / '.local/share/dgx-monarch/src'
        link.unlink()
        link.symlink_to(tmp_path)
    elif damage == 'missing':
        (txn / 'transaction.json').unlink()
    else:
        path = txn / 'verified.json'
        path.rename(txn / 'saved.json')
        path.symlink_to(txn / 'saved.json')
    result = run(managed_source_probe(config, host))
    assert result.returncode != 0 and result.stdout.strip() == 'FAILED_SOURCE_LAYOUT'


@pytest.mark.parametrize(
    'directory,permissions,owner,gid,group_name,members,other_primary,accepted',
    [
        (True, 0o775, 1000, 1000, 'alice', (), False, True),
        (True, 0o775, 1000, 1000, 'alice', ('alice',), False, True),
        (True, 0o775, 1000, 1000, 'alice', ('bob',), False, False),
        (True, 0o775, 1000, 1000, 'alice', (), True, False),
        (True, 0o775, 1000, 1000, 'shared', (), False, False),
        (True, 0o775, 1000, 1001, 'alice', (), False, False),
        (True, 0o775, 1001, 1000, 'alice', (), False, False),
        (True, 0o777, 1000, 1000, 'alice', (), False, False),
        (False, 0o660, 1000, 1000, 'alice', (), False, False),
        (False, 0o600, 1000, 1000, 'alice', (), False, True),
    ],
)
def test_managed_ownership_private_primary_group_only(
    monkeypatch, directory, permissions, owner, gid, group_name, members, other_primary, accepted,
):
    import shlex
    import stat
    from types import SimpleNamespace

    host = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
    script = managed_source_probe(ClusterConfig(python_bin=sys.executable), host)
    code = shlex.split(script.partition(' -c ')[2])[0]
    namespace = {}
    exec(compile(code.partition('try: verdict()')[0], '<fixture ownership probe>', 'exec', dont_inherit=True), namespace)  # noqa: S102 - definitions from our generated probe
    namespace['has_access_list'] = lambda _where: False  # these fake paths carry no access list
    namespace['os'] = SimpleNamespace(geteuid=lambda: 1000)
    only_group(monkeypatch, gid, *members, name='alice', group=group_name, primary=1000,
               others=('bob',) if other_primary else ())
    info = SimpleNamespace(st_uid=owner, st_gid=gid,
                           st_mode=(stat.S_IFDIR if directory else stat.S_IFREG) | permissions)
    path = SimpleNamespace(lstat=lambda: info)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if accepted:
        namespace['safe'](path, kind)
    else:
        with pytest.raises(ValueError, match='ownership'):
            namespace['safe'](path, kind)
    info.st_uid = 1000
    info.st_mode = stat.S_IFLNK | 0o700
    with pytest.raises(ValueError, match='file type'):
        namespace['safe'](path, kind)


def test_managed_slot_with_private_group_parent_is_usable(tmp_path, monkeypatch):
    import grp

    user = pwd.getpwuid(os.geteuid()).pw_name
    group = grp.getgrgid(os.getegid())
    if group.gr_name != user or set(group.gr_mem) - {user} or any(
        entry.pw_uid != os.geteuid() for entry in pwd.getpwall() if entry.pw_gid == os.getegid()
    ):
        pytest.skip('integration fixture needs a private primary group')
    config, host, base, _site, _unit = layout(tmp_path, monkeypatch)
    base.chmod(0o775)
    result = run(managed_source_probe(config, host))
    assert result.returncode == 0 and result.stdout.strip() == 'MANAGED'
    base.chmod(0o777)
    assert run(managed_source_probe(config, host)).returncode != 0


def test_strict_managed_directory_needs_no_group_lookup():
    import shlex
    import stat
    from types import SimpleNamespace

    host = HostConfig(name='worker', address='tcp://192.0.2.2:26600')
    script = managed_source_probe(ClusterConfig(python_bin=sys.executable), host)
    code = shlex.split(script.partition(' -c ')[2])[0]
    namespace = {}
    exec(compile(code.partition('try: verdict()')[0], '<fixture ownership probe>', 'exec', dont_inherit=True), namespace)  # noqa: S102 - definitions from our generated probe
    def unexpected(*args):
        pytest.fail('strict directories must not depend on group lookup')
    namespace['os'] = SimpleNamespace(geteuid=lambda: 1000)
    namespace['shared_group'] = namespace['others_can_write'] = unexpected
    for permissions in (0o755, 0o700):
        info = SimpleNamespace(st_uid=1000, st_gid=1000, st_mode=stat.S_IFDIR | permissions)
        namespace['safe'](SimpleNamespace(lstat=lambda info=info: info), stat.S_ISDIR)


@pytest.mark.parametrize('hardened', [False, True])
def test_exact_legacy_unit_remains_owned_during_policy_migration(tmp_path, monkeypatch, hardened):
    from dgx_monarch.cli.systemd_unit import quote
    from dgx_monarch.monarch_launch import worker_policy_args

    config, host, _base, _site, unit = layout(tmp_path, monkeypatch)
    text = lifecycle_systemd.systemd_worker_unit(
        config, host, managed_source=True, update_token=TOKEN,
        site_packages='/worker/site-packages' if hardened else None)
    suffix = ' ' + ' '.join(quote(arg) for arg in worker_policy_args(config, host))
    assert suffix in text
    unit.write_text(text.replace(suffix + '\n', '\n'))
    assert run(managed_source_probe(config, host)).stdout.strip() == 'MANAGED'
    # The migration exception recognizes a complete old template only.
    unit.write_text(unit.read_text().replace('--address', '--foreign-argument'))
    assert run(managed_source_probe(config, host)).stdout.strip() == 'FAILED_SOURCE_LAYOUT'


@pytest.mark.parametrize('replacement', ['tampered-policy', 'e30=', 'W10='])
def test_managed_policy_tampering_is_neither_legacy_nor_stale(tmp_path, monkeypatch, replacement):
    """A token that is not the canonical encoding of a whole policy is foreign.

    ``e30=`` is ``{}``, which parses as the default policy but is not how any
    renderer writes it; ``W10=`` is a JSON list.
    """
    from dgx_monarch.monarch_launch import worker_policy_args

    config, host, _base, _site, unit = layout(tmp_path, monkeypatch)
    token = worker_policy_args(config, host)[1]
    unit.write_text(unit.read_text().replace(token, replacement))
    result = run(managed_source_probe(config, host))
    assert result.returncode == 1 and result.stdout.strip() == 'FAILED_SOURCE_LAYOUT'


def test_managed_policy_change_reads_stale_not_tampered(tmp_path, monkeypatch):
    from dataclasses import replace

    from dgx_monarch.cli.lifecycle_managed import POLICY_STALE, POLICY_STALE_EXIT

    config, host, _base, _site, unit = layout(tmp_path, monkeypatch)
    edited = replace(config, rdma_latent_return=True)
    result = run(managed_source_probe(edited, host))
    assert result.returncode == POLICY_STALE_EXIT and result.stdout.strip() == POLICY_STALE
    unit.write_text(lifecycle_systemd.systemd_worker_unit(edited, host, managed_source=True, update_token=TOKEN))
    assert run(managed_source_probe(edited, host)).stdout.strip() == 'MANAGED'
    result = run(managed_source_probe(config, host))
    assert result.returncode == POLICY_STALE_EXIT and result.stdout.strip() == POLICY_STALE


@pytest.mark.parametrize(("fault", "busy"), [(subprocess.TimeoutExpired("ssh", 60), True), (OSError("no route"), False)])
def test_a_source_probe_that_runs_out_of_time_names_the_other_command_as_a_cause(fault, busy):
    """The probe waits for the lock that a start or a stop from another terminal holds on that host."""
    def runner(*_args, **_kwargs):
        raise fault

    host = HostConfig("worker", "tcp://192.0.2.2:26600")
    verdict, line = lifecycle_managed.start_check_refusal(ClusterConfig(hosts=(host,)), host, runner)
    assert verdict is None and "fix the host or SSH fault, then rerun" in line
    assert ("wait for any other Worker command there to end" in line) is busy
