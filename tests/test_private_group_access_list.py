"""A POSIX access list on a 0775 folder of the account's private group lets another account write.

The group bits then show the list's mask, so the mode alone reads "private
group only". Every place that admits group write by a private group also
asks for ``system.posix_acl_access``. The list is built with ``os.setxattr``,
no ``setfacl``: version 2, owner rwx, named user 65534 rwx, owning group rwx,
mask rwx, other r-x.
"""
from __future__ import annotations

import errno
import grp
import inspect
import os
import pwd
import shlex
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from account_helpers import only_group
from dgx_monarch.cli import private_group, update_installation_remote
from dgx_monarch.cli import sol_install_payload as payload
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.studio import driver_service, management_update

TOKEN = "s-0123456789abcdef"  # noqa: S105 - a setup token shape, not a secret
_NONE = 0xFFFFFFFF


def _access_list() -> bytes:
    entries = ((0x01, 7, _NONE), (0x02, 7, 65534), (0x04, 7, _NONE), (0x10, 7, _NONE), (0x20, 5, _NONE))
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", tag, perm, ident) for tag, perm, ident in entries)


def _private_group_or_skip() -> None:
    user = pwd.getpwuid(os.geteuid()).pw_name
    group = grp.getgrgid(os.getegid())
    if group.gr_name != user or set(group.gr_mem) - {user} or any(
            entry.pw_uid != os.geteuid() for entry in pwd.getpwall() if entry.pw_gid == os.getegid()):
        pytest.skip("this account's primary group is not private here")


def _grant_another_account_write(path: Path) -> None:
    """0775 by this account's private group, with a named entry that gives uid 65534 write."""
    _private_group_or_skip()
    os.chown(path, -1, os.getegid())
    try:
        os.setxattr(str(path), "system.posix_acl_access", _access_list())
    except OSError as exc:
        pytest.skip(f"this filesystem takes no POSIX access list ({exc.strerror})")
    assert os.stat(path).st_mode & 0o777 == 0o775  # the group bits show the mask


def test_the_rule_reads_the_access_list_beside_the_mode(tmp_path):
    plain, listed = tmp_path / "plain", tmp_path / "listed"
    plain.mkdir()
    listed.mkdir()
    _private_group_or_skip()
    plain.chmod(0o775)
    os.chown(plain, -1, os.getegid())
    _grant_another_account_write(listed)
    assert private_group.others_can_write(plain.stat(), str(plain)) is False
    assert private_group.others_can_write(listed.stat(), str(listed)) is True
    fd = os.open(listed, os.O_RDONLY)
    try:
        assert private_group.others_can_write(os.fstat(fd), fd) is True
    finally:
        os.close(fd)


@pytest.mark.parametrize(("code", "listed"), [
    (errno.ENODATA, False), (errno.ENOTSUP, False), (errno.EACCES, True), (errno.EIO, True),
], ids=["no-list", "no-extended-attributes", "unreadable", "io-error"])
def test_a_list_that_cannot_be_read_counts_as_one(monkeypatch, code, listed):
    def getxattr(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "getxattr", getxattr)
    assert private_group.has_access_list("/anywhere") is listed
    assert update_installation_remote.has_access_list("/anywhere") is listed


@pytest.mark.parametrize("name", ["has_access_list", "shared_group"])
def test_the_update_s_copy_of_the_check_is_the_same_text(name):
    """The update's host module travels as its own text; it keeps a copy, held equal here."""
    assert inspect.getsource(getattr(update_installation_remote, name)) == inspect.getsource(getattr(private_group, name))


@pytest.mark.parametrize(("accounts", "shared"), [
    ({}, False),
    ({"name": "root"}, False),
    ({"listed": False}, False),  # a directory that gives each account a private group and lists none of them
    ({"group": "domain users", "listed": False}, True),  # both lists empty: nobody is named, everybody may be in it
    ({"group": "domain users"}, True),
    ({"primary": 77}, True),  # a second group, even one of the account's name
    ({"others": ("alice",)}, True),
], ids=["private", "root", "directory-private", "directory-shared", "shared-none-known", "secondary", "other-primary"])
def test_a_group_is_private_only_by_name_primary_group_and_members(monkeypatch, tmp_path, accounts, shared):
    only_group(monkeypatch, 4242, **accounts)
    monkeypatch.setattr(private_group, "has_access_list", lambda _where: False)
    info = os.stat_result((0o040775, 0, 0, 0, os.geteuid(), 4242, 0, 0, 0, 0))
    for module in (private_group, update_installation_remote):
        assert module.shared_group(4242, os.geteuid()) is shared
    assert private_group.others_can_write(info, str(tmp_path)) is shared
    monkeypatch.setattr(management_update, "has_access_list", lambda _where: False)
    monkeypatch.setattr(driver_service, "has_access_list", lambda _where: False)
    assert driver_service._others_can_write(info, tmp_path) is shared
    assert management_update.writers_trusted(info, tmp_path) is not shared


def test_a_listed_member_or_an_account_nobody_knows_makes_a_group_shared(monkeypatch):
    only_group(monkeypatch, 4242, "alice")
    assert private_group.shared_group(4242, os.geteuid()) is True

    def unknown(_id):
        raise KeyError

    only_group(monkeypatch, 4242)
    monkeypatch.setattr("pwd.getpwuid", unknown)
    assert private_group.shared_group(4242, os.geteuid()) is True


def _venv(tmp_path, monkeypatch) -> Path:
    prefix = tmp_path / "venv"
    site = prefix / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (prefix / "bin").mkdir()
    for path in (prefix, *prefix.rglob("*")):
        path.chmod(0o755)
    monkeypatch.setattr(payload.sys, "prefix", str(prefix))
    monkeypatch.setattr(payload.sys, "base_prefix", "/system-python")
    monkeypatch.setattr(payload.sysconfig, "get_path", lambda key: str(prefix / "bin" if key == "scripts" else site))
    return prefix


def test_the_sol_install_refuses_a_venv_folder_another_account_can_write(tmp_path, monkeypatch):
    prefix = _venv(tmp_path, monkeypatch)
    payload.scheme_roots()
    _grant_another_account_write(prefix / "lib")
    with pytest.raises(RuntimeError, match="unsafe virtual environment scheme"):
        payload.scheme_roots()


def _reserve(home: Path) -> subprocess.CompletedProcess[str]:
    from dgx_monarch.cli import setup_services_scripts as scripts

    return subprocess.run(["bash", "-s"], input=scripts.build_reserve_script(sys.executable, TOKEN, 1, "d" * 64),
                          text=True, capture_output=True, env={**os.environ, "HOME": str(home)}, timeout=60)


def test_guided_setup_refuses_a_folder_another_account_can_write(tmp_path):
    home = tmp_path / "home"
    (home / ".config").mkdir(parents=True)
    home.chmod(0o700)
    _grant_another_account_write(home / ".config")
    result = _reserve(home)
    assert result.returncode == 21, result.stdout + result.stderr


def test_the_update_refuses_a_folder_another_account_can_write(tmp_path):
    folder = tmp_path / "releases"
    folder.mkdir()
    _private_group_or_skip()
    folder.chmod(0o775)
    os.chown(folder, -1, os.getegid())
    update_installation_remote.checked(folder, directory=True)
    _grant_another_account_write(folder)
    with pytest.raises(ValueError, match="ownership"):
        update_installation_remote.checked(folder, directory=True)


def test_the_source_manifest_refuses_a_root_another_account_can_write(tmp_path):
    from dgx_monarch.cli.setup_services_manifest_script import trusted_manifest_source

    namespace: dict = {}
    exec(compile(trusted_manifest_source(), "<manifest>", "exec", dont_inherit=True), namespace)  # noqa: S102 - our generated helper
    root = tmp_path / "site"
    root.mkdir()
    _grant_another_account_write(root)
    with pytest.raises(RuntimeError, match="unsafe source root"):
        namespace["trusted_manifest"](root)


def test_the_managed_source_check_refuses_a_parent_another_account_can_write(tmp_path):
    from dgx_monarch.cli.lifecycle_managed import managed_source_probe

    host = HostConfig(name="worker", address="tcp://192.0.2.2:26600")
    code = shlex.split(managed_source_probe(ClusterConfig(python_bin=sys.executable), host).partition(" -c ")[2])[0]
    namespace: dict = {}
    exec(compile(code.partition("try: verdict()")[0], "<managed probe>", "exec", dont_inherit=True), namespace)  # noqa: S102
    folder = tmp_path / "share"
    folder.mkdir()
    _private_group_or_skip()
    folder.chmod(0o775)
    os.chown(folder, -1, os.getegid())
    namespace["safe"](folder, namespace["stat"].S_ISDIR)
    _grant_another_account_write(folder)
    with pytest.raises(ValueError, match="ownership"):
        namespace["safe"](folder, namespace["stat"].S_ISDIR)


def test_activation_refuses_a_folder_another_account_can_write(tmp_path):
    """The activation and its probe ask the same rule."""
    from dgx_monarch.cli import setup_services_activation_scripts as activation

    # The activation's own check, and the shared header the probe and the compensation use.
    for builder in (activation.build_activate_script, activation._header):
        source = inspect.getsource(builder)
        assert "or others_can_write(info,where)" in source
    folder = tmp_path / "units"
    folder.mkdir()
    _grant_another_account_write(folder)
    namespace: dict = {"os": os, "pwd": pwd, "grp": grp}
    exec(compile(private_group.SOURCE, "<rule>", "exec", dont_inherit=True), namespace)  # noqa: S102
    body = inspect.getsource(activation._header)
    unsafe = body[body.index("def unsafe(info,where):"):body.index("home=pathlib.Path.home()")]
    exec(compile(unsafe.replace("{{", "{").replace("}}", "}"), "<unsafe>", "exec", dont_inherit=True), namespace)  # noqa: S102
    assert namespace["unsafe"](folder.stat(), str(folder)) is True
    plain = tmp_path / "plain"
    plain.mkdir()
    plain.chmod(0o775)
    os.chown(plain, -1, os.getegid())
    assert namespace["unsafe"](plain.stat(), str(plain)) is False


def test_the_managed_source_check_refuses_an_external_checkout_another_account_can_write(tmp_path, monkeypatch):
    """Guided setup's external checkout: its package folder with such a list is a shared checkout."""
    from dgx_monarch.cli.lifecycle_managed import managed_source_probe
    from test_lifecycle_managed import external_setup_layout, run

    config, host, package, _unit, _txn = external_setup_layout(tmp_path, monkeypatch)
    assert run(managed_source_probe(config, host)).stdout.strip() == "MANAGED"
    _grant_another_account_write(package)
    result = run(managed_source_probe(config, host))
    assert result.stdout.strip().splitlines()[-1] != "MANAGED", result.stdout + result.stderr


def test_activation_refuses_its_units_folder_when_another_account_can_write_it(tmp_path):
    """The folder the activation checks carries the list, not the home: the check must read the folder."""
    from test_setup_services_scripts import _activate, _prepare

    prepared = _prepare(tmp_path, local=False)
    units = Path(prepared[0]["HOME"]) / ".config/systemd/user"
    _grant_another_account_write(units)
    published = _activate(prepared, start=False, local=False)
    assert published.returncode == 30, published.stdout + published.stderr
    assert not (units / "dgxm-worker.service").exists()


def test_setup_s_manifest_refuses_a_studio_resource_another_account_can_write(tmp_path):
    """A served file under studio/static with such a list passes the hash, then can be changed: refused."""
    import shutil

    from dgx_monarch.cli.setup_services_manifest_script import trusted_manifest_source
    from dgx_monarch.studio_resource_validation import validate_studio_resources

    source = Path(__file__).resolve().parents[1] / "src/dgx_monarch"
    package = tmp_path / "site/dgx_monarch"
    shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    for path in (package, *package.rglob("*")):
        path.chmod(0o700 if path.is_dir() else 0o600)
    namespace: dict = {}
    exec(compile(trusted_manifest_source(), "<manifest>", "exec", dont_inherit=True), namespace)  # noqa: S102 - our generated helper
    namespace["trusted_manifest"](package)
    resource = package / "studio/static/index.html"
    _grant_another_account_write(resource)
    with pytest.raises(RuntimeError, match="writable by another owner"):
        namespace["trusted_manifest"](package)
    with pytest.raises(RuntimeError, match="writable by another owner"):
        validate_studio_resources(str(package))


def test_a_fake_where_is_never_read_as_a_list(monkeypatch):
    """The rule asks the list only when the mode admits group write by a private group."""
    calls: list[object] = []
    monkeypatch.setattr(private_group, "has_access_list", lambda where: calls.append(where) or True)
    assert private_group.others_can_write(os.stat_result((0o040755, 0, 0, 0, 0, 0, 0, 0, 0, 0)), "/x") is False
    assert private_group.others_can_write(os.stat_result((0o040757, 0, 0, 0, 0, 0, 0, 0, 0, 0)), "/x") is True
    assert calls == []
