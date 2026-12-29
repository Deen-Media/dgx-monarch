#!/usr/bin/env python3
"""Check local inspection access or launch the reviewed foreground inspector."""
import argparse
import contextlib
import hashlib
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

MAX_PIDS = 65536
DEADLINE = 10
MAX_SOURCE = 256 * 1024
DEFAULT_LIFETIME = 1800
MAX_LIFETIME = 14400
SOURCE = Path(__file__).resolve().parents[1] / 'src/dgx_monarch/cli/process_inspector.py'
ROOT_SCRIPT = r'''set -euo pipefail
export PATH=/usr/bin:/bin
[[ "${SUDO_UID:-}" =~ ^[1-9][0-9]*$ ]]
[[ "$2" =~ ^[0-9a-f]{64}$ ]]
[[ "$3" =~ ^[1-9][0-9]{0,4}$ ]]
(( 10#$3 <= 14400 ))
inspector_dir=$(mktemp -d /run/dgxm-inspector.XXXXXX)
trap 'rm -f -- "$inspector_dir/inspector.py"; rmdir -- "$inspector_dir"' EXIT
install -o root -g root -m 0600 -- "$1" "$inspector_dir/inspector.py"
printf '%s  %s\n' "$2" "$inspector_dir/inspector.py" | sha256sum --check --status
env -i PATH=/usr/bin:/bin SUDO_UID="$SUDO_UID" \
  /usr/bin/python3 -I -S "$inspector_dir/inspector.py" --lifetime "$3"
'''


def starttime(path):
    with path.open('rb') as stream:
        value = stream.read(8193)
    if len(value) > 8192:
        raise ValueError('Oversized process stat')
    tail = value.rsplit(b')', 1)
    if len(tail) != 2:
        raise ValueError('Invalid process stat')
    value = int(tail[1].split()[19])
    if value <= 0:
        raise ValueError('Invalid start time')
    return value


def process_identity(path):
    owner = path.stat().st_uid
    with (path / 'status').open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('Oversized process status')
    for line in raw.splitlines():
        if line.startswith(b'Uid:'):
            values = tuple(int(value) for value in line.split()[1:])
            if len(values) == 4 and all(value >= 0 for value in values):
                return owner, values
            break
    raise ValueError('Missing or malformed process UID information')


def confirmed_gone(path):
    try:
        path.stat()
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


def check_access(proc=Path('/proc'), limit=MAX_PIDS, timeout=DEADLINE):
    uid = os.geteuid()
    counts = {'checked': 0, 'denied': 0, 'changed_or_unknown': 0}
    deadline = time.monotonic() + timeout
    scanned = 0
    try:
        with os.scandir(proc) as entries:
            for item in entries:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Inspection deadline reached')
                if not item.name.isdecimal():
                    continue
                scanned += 1
                if scanned > limit:
                    raise ValueError('Process limit reached')
                path = Path(item.path)
                try:
                    identity = process_identity(path)
                    if uid != identity[0] and uid not in identity[1]:
                        continue
                    before = starttime(path / 'stat')
                    for name in ('cmdline', 'environ'):
                        with (path / name).open('rb') as stream:
                            stream.read(1)
                    if starttime(path / 'stat') != before or process_identity(path) != identity:
                        counts['changed_or_unknown'] += 1
                    else:
                        counts['checked'] += 1
                except FileNotFoundError:
                    if not confirmed_gone(path):
                        counts['changed_or_unknown'] += 1
                except PermissionError:
                    counts['denied'] += 1
                except (OSError, ValueError, IndexError):
                    counts['changed_or_unknown'] += 1
    except (OSError, ValueError) as exc:
        return {'status': 'incomplete', 'reason': str(exc), **counts}
    status = 'readable' if counts['checked'] and not counts['denied'] and not counts['changed_or_unknown'] else 'unknown'
    return {'status': status, **counts}


# This tool runs on the system Python with nothing to import, so it carries the text of
# has_access_list and shared_group from dgx_monarch.cli.private_group; a test holds each equal.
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


def validate_path(path, uid):
    metadata = path.stat()
    if metadata.st_uid not in (0, uid) or metadata.st_mode & stat.S_IWOTH:
        raise ValueError('Source or parent has unsafe ownership or write access')
    if metadata.st_mode & stat.S_IWGRP and shared_group(metadata.st_gid, uid):
        raise ValueError('Source or parent is writable by a shared group')
    if metadata.st_mode & stat.S_IWGRP and has_access_list(path):
        raise ValueError('Source or parent has an access list, which may let another account write')


def source_hash():
    source = SOURCE.resolve(strict=True)
    for path in (source, *source.parents):
        validate_path(path, os.getuid())
    if not source.is_file():
        raise ValueError('Inspector source is not a regular file')
    with source.open('rb') as stream:
        data = stream.read(MAX_SOURCE + 1)
    if not data or len(data) > MAX_SOURCE:
        raise ValueError('Inspector source size is invalid')
    return source, hashlib.sha256(data).hexdigest()


def run_to_its_end(command, text, env):
    """The exit code of a command that Ctrl-C reaches by itself, once it has ended.

    ``subprocess.run`` waits 0.25 s after a Ctrl-C and then kills the child, which
    a user may not do to sudo. The inspector ends by itself, at its lifetime at
    the latest, so wait for it and raise the interrupt afterwards.
    """
    process = subprocess.Popen(command, stdin=subprocess.PIPE, text=True, env=env)
    interrupted = False
    while True:
        try:
            if interrupted:
                process.wait()
            else:
                process.communicate(text)
            break
        except KeyboardInterrupt:
            if not interrupted:
                print('Waiting for the inspector to end.', file=sys.stderr, flush=True)
            interrupted = True
            with contextlib.suppress(OSError):
                process.stdin.close()
    if interrupted:
        raise KeyboardInterrupt
    return process.returncode


def serve(lifetime=DEFAULT_LIFETIME):
    if type(lifetime) is not int or not 1 <= lifetime <= MAX_LIFETIME:
        raise ValueError('Lifetime must be 1..14400 seconds')
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise ValueError('--serve requires a foreground interactive terminal')
    source, digest = source_hash()
    # Fixed system tools only. No caller PATH or shell startup environment.
    for name in ('/usr/bin/sudo', '/bin/bash', '/usr/bin/python3'):
        path = Path(name).resolve(strict=True)
        for component in (path, *path.parents):
            metadata = component.stat()
            if metadata.st_uid != 0 or metadata.st_mode & 0o022:
                raise ValueError('Unsafe system executable')
    duration = 'four hours' if lifetime == MAX_LIFETIME else f'{lifetime // 60} minutes' if lifetime % 60 == 0 else f'{lifetime} seconds'
    print(f'Starting the read-only inspector for up to {duration}. Keep this terminal open.', flush=True)
    return run_to_its_end(
        ['/usr/bin/sudo', '/bin/bash', '-s', '--', str(source), digest, str(lifetime)],
        ROOT_SCRIPT, {'PATH': '/usr/bin:/bin', 'TERM': 'dumb'},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Check access only; this is the default')
    mode.add_argument('--serve', action='store_true', help='Run the reviewed inspector in this terminal with sudo')
    parser.add_argument('--lifetime', type=int, help='With --serve: 1..14400 seconds (default: 1800)')
    args = parser.parse_args(argv)
    if args.lifetime is not None and (not args.serve or not 1 <= args.lifetime <= MAX_LIFETIME):
        parser.error('--lifetime requires --serve and a value from 1 to 14400 seconds')
    if os.geteuid() == 0 or os.getuid() != os.geteuid():
        parser.error('Run as a normal user with matching real and effective UIDs, not with sudo')
    if args.serve:
        try:
            return serve(DEFAULT_LIFETIME if args.lifetime is None else args.lifetime)
        except KeyboardInterrupt:
            print('Inspector launch interrupted. Check its terminal state before continuing.', file=sys.stderr)
            return 130
        except (OSError, ValueError) as exc:
            print(f'Inspector not started: {exc}', file=sys.stderr)
            return 2
    result = check_access()
    print(f'Process inspection access: {result["status"]}.')
    if 'reason' in result:
        print(f'The check stopped before the end: {result["reason"]}.')
    print(f'Readable: {result["checked"]}; denied: {result["denied"]}; changed or unknown: {result["changed_or_unknown"]}.')
    print('This checks access only. It does not establish process ownership or absence.')
    return 0 if result['status'] == 'readable' else 2


if __name__ == '__main__':
    raise SystemExit(main())
