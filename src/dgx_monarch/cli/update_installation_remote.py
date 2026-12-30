"""Isolated host-side journal operations for verified Worker installation changes."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
from pathlib import Path


# Copies of private_group.has_access_list and shared_group (a test holds the texts equal):
# this module travels to the host as its own text and imports nothing of the package.
def has_access_list(where):
    """True when ``where`` (a path, not followed, or a descriptor) carries a POSIX access list, or that cannot be read."""
    import errno
    import os
    try:
        if isinstance(where, int):
            os.getxattr(where, 'system.posix_acl_access')
        else:
            os.getxattr(where, 'system.posix_acl_access', follow_symlinks=False)
    except AttributeError:
        return True
    except OSError as exc:
        return exc.errno not in (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP)
    return True


def shared_group(gid, uid):
    """True unless ``gid`` is the private group of account ``uid``: its primary group, of its name, with nobody else in it."""
    import grp
    import pwd
    try:
        user = pwd.getpwuid(uid)
        group = grp.getgrgid(gid)
    except KeyError:
        return True
    members = {entry.pw_name for entry in pwd.getpwall() if entry.pw_gid == gid} | set(group.gr_mem)
    return user.pw_gid != gid or group.gr_name != user.pw_name or bool(members - {user.pw_name})


def checked(path: Path, *, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    forbidden = 0o022
    # An access list's mask shows as the group bits, and a named entry may give
    # another account write: the private group passes only with no list.
    if directory and info.st_mode & 0o020 and not shared_group(info.st_gid, os.geteuid()) and not has_access_list(str(path)):
        forbidden = 0o002
    if not kind(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & forbidden:
        raise ValueError("installation ownership changed")
    return info


def read(path: Path) -> bytes:
    before = checked(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    after = os.fstat(fd)
    if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        os.close(fd)
        raise ValueError("installation file changed while opening")
    with os.fdopen(fd, "rb") as source:
        return source.read()


def sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable(path: Path, content: bytes, mode: int = 0o600) -> None:
    """Replace ``path`` through a temporary of its own; a failed write removes it.

    Each write takes a fresh name, so a temporary that a crash left behind can
    never refuse the next write of the same file, such as the rollback's.
    """
    checked(path.parent, directory=True)
    temporary = path.with_name("." + path.name + "." + os.urandom(8).hex() + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as output:
            os.fchmod(output.fileno(), mode)
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    sync(path.parent)


def mkdir(path: Path) -> None:
    if not path.exists():
        mkdir(path.parent)
        path.mkdir(mode=0o700)
        sync(path.parent)
    checked(path, directory=True)


# A drop-in the distribution ships for every user service is no leftover of an
# install and this account cannot remove it: the update accepts it, as dgxm up,
# install-service and guided setup do (they share this tuple). Any other refuses.
VENDOR_DROPIN_DIRS = ("/usr/lib/systemd/user/", "/usr/local/lib/systemd/user/")


def unit_state(unit: Path, *, allow_stale: bool = False) -> dict[str, str]:
    properties = ("FragmentPath", "DropInPaths", "MainPID", "ActiveState", "SubState", "Job", "NeedDaemonReload", "ControlGroup")
    command = ["systemctl", "--user", "show", unit.name, "--no-pager"]
    result = subprocess.run([*command, *("--property=" + key for key in properties)], capture_output=True, text=True,
                            errors="replace", timeout=10)
    if result.returncode:
        raise NotReady("unit state unavailable")
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    listed = fields.get("DropInPaths")
    if fields.get("FragmentPath") != str(unit) or listed is None or any(not path.startswith(VENDOR_DROPIN_DIRS) for path in listed.split()) or fields.get("NeedDaemonReload") not in (("no", "yes") if allow_stale else ("no",)):
        raise ValueError("unit overrides or stale manager state")
    paths = (unit.parent, Path.home() / ".local/share/systemd/user", Path(os.environ.get("XDG_RUNTIME_DIR", "/nonexistent")) / "systemd/user")
    for directory in paths:
        for name in (unit.name + ".d", "dgxm-.service.d", "service.d"):
            dropins = directory / name
            if dropins.exists() and any(dropins.iterdir()):
                raise ValueError("unit drop-ins exist")
    return fields


def link_state(live: Path) -> dict[str, str]:
    if live.is_symlink():
        if live.lstat().st_uid != os.geteuid():
            raise ValueError("source link ownership changed")
        return {"kind": "symlink", "target": os.readlink(live)}
    if live.exists():
        checked(live, directory=True)
        return {"kind": "directory", "target": ""}
    return {"kind": "absent", "target": ""}


def worker_suffix(unit: bytes, address: str) -> list[str]:
    """Bind optional policy arguments to the captured unit, not arbitrary argv.

    The controller separately recognizes every byte of this unit against its
    configured template. Recovery uses the same captured unit after restoring it.
    """
    commands = [line for line in unit.decode().splitlines() if line.startswith("ExecStart=")]
    if len(commands) != 1:
        raise ValueError("Worker unit command is ambiguous")
    command = commands[0]
    suffix = ["-m", "dgx_monarch.cli.worker_loop", "--address", address]
    if "--runtime-policy" not in command and "--native-rdma" not in command:
        return suffix
    match = re.search(r' "--runtime-policy" "([A-Za-z0-9_=-]{1,16384})"( "--native-rdma")?$', command)
    if match is None or command.count("--runtime-policy") != 1 or command.count("--native-rdma") != bool(match[2]):
        raise ValueError("Worker unit policy arguments are invalid")
    return suffix + ["--runtime-policy", match[1]] + (["--native-rdma"] if match[2] else [])


def has_child_processes(process: Path) -> bool:
    """Whether any thread of the process has a child, from /proc/<pid>/task/*/children.

    A thread that exits between the listing and the read is skipped: its
    children, if any, pass to a thread that remains. A process that is gone
    raises, as its task listing does.
    """
    for task in (process / "task").iterdir():
        try:
            children = (task / "children").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if children.strip():
            return True
    return False


class NotReady(ValueError):
    """The Worker cannot be described yet, and a later read may differ without any fault.

    A read that contradicts the installation (another unit file or a drop-in,
    another owner, source or dependency path) is a plain ValueError: waiting
    must never turn it into a success.
    """


def snapshot(unit: Path, live: Path, python_bin: str, address: str) -> dict[str, object]:
    for parent in (unit.parent, unit.parent.parent, unit.parent.parent.parent):
        checked(parent, directory=True)
    state = unit_state(unit)
    pid = state.get("MainPID", "")
    if not pid.isdigit() or int(pid) <= 0 or state.get("ActiveState") != "active" or state.get("SubState") != "running" or state.get("Job") not in ("", "0"):
        raise NotReady("Worker must be observed running before update")
    process = Path("/proc") / pid
    if process.stat().st_uid != os.geteuid():
        raise ValueError("Worker owner differs")
    interpreter = Path(python_bin).expanduser()
    argv = [value.decode() for value in (process / "cmdline").read_bytes().split(b"\0") if value]
    data = read(unit)
    suffix = worker_suffix(data, address)
    if not argv or argv[-len(suffix):] != suffix or argv[1:-len(suffix)] not in ([], ["-S", "-P", "-s", "-B"]) or Path(argv[0]).resolve() != interpreter.resolve() or (process / "exe").resolve() != interpreter.resolve():
        # A process systemd has only just forked still shows systemd's own command.
        raise NotReady("Worker command differs from configured installation")
    birth = (process / "stat").read_text().rsplit(") ", 1)[1].split()[19]
    paths = [value.removeprefix(b"PYTHONPATH=").decode() for value in (process / "environ").read_bytes().split(b"\0") if value.startswith(b"PYTHONPATH=")]
    if len(paths) != 1 or not paths[0].startswith("/"):
        raise ValueError("Worker source path is ambiguous")
    parts = paths[0].split(":")
    if len(parts) not in (1, 2):
        raise ValueError("Worker source path is ambiguous")
    source = Path(parts[0])
    site_packages = ""
    if len(parts) == 2:
        interpreter = Path(python_bin).expanduser()
        version = subprocess.run([str(interpreter), "-I", "-S", "-c", "import sys;print(str(sys.version_info.major)+chr(46)+str(sys.version_info.minor))"], capture_output=True, text=True, timeout=10)
        if version.returncode or not re.fullmatch(r"[0-9]+\.[0-9]+\n", version.stdout):
            raise ValueError("configured Python version unavailable")
        site_packages = str(interpreter.parent.parent / "lib" / ("python" + version.stdout.strip()) / "site-packages")
        if parts[1] != site_packages:
            raise ValueError("Worker dependency path differs from configured Python")
    if not (source / "dgx_monarch").is_dir():
        raise ValueError("Worker source missing")
    group = state.get("ControlGroup", "")
    if not group.startswith("/user.slice/") or ".." in Path(group).parts:
        raise ValueError("Worker cgroup unavailable")
    members = (Path("/sys/fs/cgroup") / group.lstrip("/") / "cgroup.procs").read_text().split()
    if members != [pid]:
        raise NotReady("Worker cgroup contains other processes")
    if has_child_processes(process):
        raise NotReady("Worker has child actors")
    result: dict[str, object] = {"unit": base64.b64encode(data).decode(), "mode": stat.S_IMODE(unit.lstat().st_mode), "sha256": hashlib.sha256(data).hexdigest(), "site": str(source), "site_packages": site_packages, "user": pwd.getpwuid(os.geteuid()).pw_name, "home": str(Path.home()), "live": link_state(live), "pid": pid, "birth": birth}
    if read(unit) != data or unit_state(unit) != state or (process / "stat").read_text().rsplit(") ", 1)[1].split()[19] != birth:
        raise NotReady("Worker changed during capture")
    return result


def stopped(unit: Path, *, allow_stale: bool = False) -> None:
    fields = unit_state(unit, allow_stale=True) if allow_stale else unit_state(unit)
    if fields.get("ActiveState") == "failed" and fields.get("MainPID") == "0" and fields.get("Job") in ("", "0"):
        # A stop that ran past its timeout leaves the unit failed with nothing
        # running. Clear that state and read the unit again.
        if subprocess.run(["systemctl", "--user", "reset-failed", unit.name], capture_output=True, timeout=10).returncode:
            raise ValueError("Worker unit stays failed")
        fields = unit_state(unit, allow_stale=True) if allow_stale else unit_state(unit)
    if fields.get("MainPID") != "0" or fields.get("ActiveState") != "inactive" or fields.get("SubState") != "dead" or fields.get("Job") not in ("", "0"):
        raise ValueError("Worker stop was not confirmed")


def reload() -> None:
    result = subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, timeout=15)
    if result.returncode:
        raise ValueError("unit reload failed")


def switch_link(live: Path, target: str) -> None:
    """Point ``live`` at ``target`` through a temporary link of its own; a failed switch removes it.

    Each switch takes a fresh name, as ``durable`` does, so a link that a
    stopped switch left behind can never refuse a later one.
    """
    temporary = live.with_name(".src-update-" + os.urandom(8).hex())
    temporary.symlink_to(target)
    try:
        os.replace(temporary, live)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    sync(live.parent)


def known(unit: Path, live: Path, backup: Path, prior: dict, new: bytes, target: str) -> bool:
    if read(unit) not in (base64.b64decode(prior["unit"], validate=True), new):
        return False
    current = link_state(live)
    return current in (prior["live"], {"kind": "symlink", "target": target}) or (current["kind"] == "absent" and prior["live"]["kind"] == "directory" and backup.is_dir())


def settle(unit: Path, live: Path, journal: Path, backup: Path, request: dict, old: bytes, new: bytes, target: str) -> str:
    """Read back an activation whose reply was lost, under the activation's own locks.

    It switches nothing. Without the activation's record the activation never
    began: a cancel mark then stops any copy of it still queued on the lock,
    so the answer given here stays true. An activation that finished all its
    file changes gets the service-manager reload it would have run itself.
    """
    prior = request["prior"]
    record = journal / "installation.json"
    if not record.exists():
        mkdir(journal)
        if not (journal / "cancelled").exists():
            durable(journal / "cancelled", b"CANCELLED\n")
        untouched = read(unit) == old and link_state(live) == prior["live"] and not backup.exists() and not backup.is_symlink()
        return "ACTIVATION_PROBE_PRIOR" if untouched else "ACTIVATION_PROBE_UNKNOWN"
    if json.loads(read(record)) != {**request, "operation": "activate"}:
        return "ACTIVATION_PROBE_UNKNOWN"
    if read(unit) == new and link_state(live) == {"kind": "symlink", "target": target}:
        reload()
        stopped(unit)
        return "ACTIVATED"
    return "ACTIVATION_PROBE_PRIOR" if known(unit, live, backup, prior, new, target) else "ACTIVATION_PROBE_UNKNOWN"


def main(request: dict) -> None:
    base = Path.home() / ".local/share/dgx-monarch"
    unit = Path.home() / ".config/systemd/user/dgxm-worker.service"
    live = base / "src"
    operation = request["operation"]
    if operation == "snapshot":
        print(json.dumps(snapshot(unit, live, request["python_bin"], request["address"]), sort_keys=True))
        return
    if operation == "stop":
        if snapshot(unit, live, request["python_bin"], request["address"]) != request["prior"]:
            raise ValueError("Worker changed since preflight")
        marker = Path.home() / ".local/state/dgx-monarch/worker-generation"
        if marker.exists() or marker.is_symlink():
            marker.unlink()
            sync(marker.parent)
        result = subprocess.run(["systemctl", "--user", "stop", unit.name], capture_output=True, timeout=40)
        if result.returncode:
            raise ValueError("Worker stop failed")
        stopped(unit)
        print("STOPPED")
        return
    token = request["token"]
    if not re.fullmatch(r"u-[0-9a-f]{12}-[0-9a-f]{16}", token):
        raise ValueError("invalid token")
    if operation == "cleanup":
        root = base / "releases" / token
        journal = base / "transactions" / token
        # Both sides resolved: a folder above the home may be a link.
        if live.is_symlink() and live.resolve() == (root / "site").resolve():
            raise ValueError("release is still active")
        if journal.exists():
            if read(journal / "compensated") != b"COMPENSATED\n":
                raise ValueError("unsettled installation journal")
            print("CLEANED")
            return
        if root.exists() or root.is_symlink():
            if read(root / ".reservation").decode("ascii") != request["reservation"]:
                raise ValueError("release reservation belongs to another attempt")
            checked(root.parent, directory=True)
            checked(root, directory=True)
            shutil.rmtree(root)
            sync(root.parent)
        print("CLEANED")
        return
    if operation == "reserve":
        root = base / "releases" / token
        mkdir(root.parent)
        root.mkdir(mode=0o700)
        sync(root.parent)
        reservation = request["reservation"]
        if not re.fullmatch(r"[0-9a-f]{32}", reservation):
            raise ValueError("invalid reservation")
        durable(root / ".reservation", reservation.encode("ascii"))
        (root / "site").mkdir(mode=0o700)
        sync(root)
        print("RESERVED")
        return
    prior = request["prior"]
    old = base64.b64decode(prior["unit"], validate=True)
    new = base64.b64decode(request["unit"], validate=True)
    target = str(base / "releases" / token / "site")
    journal = base / "transactions" / token
    backup = base / "backups" / token / "src"
    if operation == "finalize":
        recorded = json.loads(read(journal / "installation.json"))
        if recorded != {**request, "operation": "activate"} or read(unit) != new or link_state(live) != {"kind": "symlink", "target": target}:
            raise ValueError("final release differs from journal")
        unit_state(unit)
        durable(journal / "finalized", b"FINALIZED\n")
        print("FINALIZED")
        return
    stopped(unit, allow_stale=operation in ("compensate", "settle"))
    if operation == "settle":
        print(settle(unit, live, journal, backup, request, old, new, target))
        return
    if operation == "activate":
        if read(unit) != old or link_state(live) != prior["live"]:
            print("ACTIVATION_PROBE_UNKNOWN")
            return
        checked(Path(target), directory=True)
        mkdir(journal)
        mkdir(backup.parent)
        if (journal / "cancelled").exists():
            raise ValueError("transaction was cancelled by its readback")
        if (journal / "installation.json").exists() or backup.exists():
            raise ValueError("transaction already exists")
        durable(journal / "installation.json", json.dumps(request, sort_keys=True).encode())
        try:
            if prior["live"]["kind"] == "directory":
                os.rename(live, backup)
                sync(base)
                sync(backup.parent)
            switch_link(live, target)
            durable(unit, new)
            reload()
            stopped(unit)
            if read(unit) != new or link_state(live) != {"kind": "symlink", "target": target}:
                raise ValueError("activation readback differs")
            print("ACTIVATED")
        except (OSError, ValueError, subprocess.SubprocessError):
            print("ACTIVATION_PROBE_PRIOR" if known(unit, live, backup, prior, new, target) else "ACTIVATION_PROBE_UNKNOWN")
        return
    if operation == "compensate" and not (journal / "installation.json").exists():
        # Only a readback's cancel mark leaves a journal with no record: the
        # activation never began, so restoring means proving nothing changed.
        if read(journal / "cancelled") != b"CANCELLED\n":
            raise ValueError("installation journal is missing")
        if read(unit) != old or link_state(live) != prior["live"] or backup.exists() or backup.is_symlink():
            raise ValueError("installation changed outside transaction")
        durable(journal / "compensated", b"COMPENSATED\n")
        print("COMPENSATED")
        return
    recorded = json.loads(read(journal / "installation.json"))
    if recorded != {**request, "operation": "activate"}:
        raise ValueError("journal differs from captured installation")
    if not known(unit, live, backup, prior, new, target):
        raise ValueError("installation changed outside transaction")
    if operation == "compensate":
        state = link_state(live)
        if state != prior["live"]:
            if prior["live"]["kind"] == "symlink":
                switch_link(live, prior["live"]["target"])
            else:
                if live.is_symlink():
                    live.unlink()
                if prior["live"]["kind"] == "directory":
                    os.rename(backup, live)
                sync(base)
        durable(unit, old, int(prior.get("mode", 0o600)))
        reload()
        stopped(unit)
        if read(unit) != old or link_state(live) != prior["live"]:
            raise ValueError("restoration readback differs")
        durable(journal / "compensated", b"COMPENSATED\n")
        print("COMPENSATED")
        return
    raise ValueError("invalid operation")
