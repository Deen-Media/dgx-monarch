"""Data-only validation of Studio files bound by the Python source inventory."""

from __future__ import annotations

import inspect
from typing import Any

from .cli.private_group import ACCESS_LIST_SOURCE, has_access_list


def validate_studio_resources(root: str, require_all: bool = True) -> dict[str, str]:
    """Read literal hashes, without importing or executing candidate Python code.

    The caller must first bind the candidate Python source digest to its reviewed
    expected source digest. Empty legacy packages have no Studio resource table.
    """
    import ast
    import grp
    import hashlib
    import os
    import pathlib
    import pwd
    import re
    import stat

    package = pathlib.Path(root)
    manifest = package / "studio/resource_hashes.py"
    resource_roots = [package / "studio/data", package / "studio/static"]

    def read(path: pathlib.Path) -> bytes:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid() or before.st_size > 32 * 1024 * 1024:
                raise RuntimeError("unsafe Studio resource")
            if before.st_mode & 0o002:
                raise RuntimeError("world-writable Studio resource")
            if before.st_mode & 0o020:
                try:
                    owner = pwd.getpwuid(os.geteuid()).pw_name
                    group = grp.getgrgid(before.st_gid)
                    members = {entry.pw_name for entry in pwd.getpwall() if entry.pw_gid == before.st_gid} | set(group.gr_mem)
                except KeyError as exc:
                    raise RuntimeError("unknown Studio resource group ownership") from exc
                # An access list's mask shows as the group bits: with one, a named entry
                # may let another account write though the group is private.
                if members - {owner} or has_access_list(descriptor):
                    raise RuntimeError("Studio resource is writable by another owner")
            chunks, total = [], 0
            while chunk := os.read(descriptor, 1024 * 1024):
                total += len(chunk)
                if total > before.st_size:  # it grew: refuse now, never read on
                    raise RuntimeError("Studio resource changed during validation")
                chunks.append(chunk)
            after = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        final = path.lstat()
        identities = [(item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
                      for item in (before, after, final)]
        if identities[0] != identities[1] or identities[1] != identities[2]:
            raise RuntimeError("Studio resource changed during validation")
        return b"".join(chunks)

    found: dict[str, pathlib.Path] = {}
    for directory in resource_roots:
        if not os.path.lexists(directory):
            continue
        if directory.is_symlink() or not directory.is_dir():
            raise RuntimeError("unsafe Studio resource directory")
        for current, directories, files in os.walk(directory, followlinks=False):
            base = pathlib.Path(current)
            if any((base / name).is_symlink() for name in directories):
                raise RuntimeError("symlinked Studio resource directory")
            for name in files:
                path = base / name
                found[path.relative_to(package).as_posix()] = path
    if not os.path.lexists(manifest):
        if found:
            raise RuntimeError("Studio resources lack their source-bound hash manifest")
        return {}
    try:
        tree = ast.parse(read(manifest).decode("utf-8"), filename="resource_hashes.py")
    except (SyntaxError, UnicodeError) as exc:
        raise RuntimeError("Studio resource manifest is not valid literal Python") from exc
    statements = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                                                    and isinstance(node.value.value, str))]
    if len(statements) != 1 or not isinstance(statements[0], ast.Assign):
        raise RuntimeError("Studio resource manifest must contain one literal assignment")
    assignment = statements[0]
    if len(assignment.targets) != 1 or not isinstance(assignment.targets[0], ast.Name) or assignment.targets[0].id != "RESOURCE_SHA256":
        raise RuntimeError("Studio resource manifest has an unsupported declaration")
    try:
        table = ast.literal_eval(assignment.value)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RuntimeError("Studio resource manifest contains nonliteral data") from exc
    exact = {"studio/data/parity.json", "studio/data/presentation.json", "studio/data/workflows.json", "studio/static/index.html"}
    if not isinstance(table, dict) or len(table) > 2048 or not exact <= set(table):
        raise RuntimeError("Studio resource manifest has an incomplete inventory")
    for relative, expected in table.items():
        if (not isinstance(relative, str) or not isinstance(expected, str)
                or re.fullmatch(r"[a-f0-9]{64}", expected) is None
                or (relative not in exact and re.fullmatch(r"studio/static/assets/[A-Za-z0-9_.-]+-[A-Za-z0-9_-]{8,}\.(?:js|css)", relative) is None)):
            raise RuntimeError("Studio resource manifest contains an unsupported path or hash")
    if set(found) - set(table) or (require_all and set(found) != set(table)):
        raise RuntimeError("Studio resource inventory differs from its source-bound manifest")
    for relative, path in found.items():
        if hashlib.sha256(read(path)).hexdigest() != table[relative]:
            raise RuntimeError("Studio resource content differs from its source-bound manifest")
    return table


def studio_resource_validation_source() -> str:
    """Embed this fixed validator in isolated scripts, never candidate imports.

    The text also defines ``has_access_list`` (cli/private_group), after the
    validator, which calls it only when it runs.
    """
    return inspect.getsource(validate_studio_resources) + "\n\n" + ACCESS_LIST_SOURCE


# The manifest rules validate_studio_resources applies, repeated here because that
# function must stay self-contained: isolated scripts embed its source text.
_REQUIRED_RESOURCES = frozenset({"studio/data/parity.json", "studio/data/presentation.json",
                                 "studio/data/workflows.json", "studio/static/index.html"})
_ASSET_PATH = r"studio/static/assets/[A-Za-z0-9_.-]+-[A-Za-z0-9_-]{8,}\.(?:js|css)"
_RESOURCE_LIMIT = 2048
_RESOURCE_BYTES = 32 * 1024 * 1024  # the strict reader's per-file cap
_MANIFEST_BYTES = 1024 * 1024  # packaged resource_hashes.py cap before parsing


def _capped_read(entry: Any, name: str, limit: int) -> bytes:
    """Read one packaged file up to ``limit`` bytes, refusing oversize or in-read growth."""
    import os

    chunks: list[bytes] = []
    total = 0
    with entry.open("rb") as handle:
        fd: int | None = None
        before: os.stat_result | None = None
        try:
            raw_fd = handle.fileno()
            if isinstance(raw_fd, int):
                fd = raw_fd
                before = os.fstat(raw_fd)
        except (AttributeError, OSError):
            fd, before = None, None
        if before is not None and before.st_size > limit:
            raise RuntimeError(f"{name} is larger than {limit} bytes")
        while True:
            step = min(65536, limit - total + 1)
            chunk = handle.read(step)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"{name} is larger than {limit} bytes")
            if before is not None and total > before.st_size:
                raise RuntimeError(f"{name} changed during validation")
            chunks.append(chunk)
        if fd is not None and before is not None:
            after = os.fstat(fd)
            if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
                before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns
            ):
                raise RuntimeError(f"{name} changed during validation")
    return b"".join(chunks)


def _capped_sha256(entry: Any, name: str) -> str:
    """Hash one packaged file, refusing it once it passes ``_RESOURCE_BYTES``."""
    import hashlib

    digest, total = hashlib.sha256(), 0
    with entry.open("rb") as handle:
        while chunk := handle.read(min(1024 * 1024, _RESOURCE_BYTES - total + 1)):
            total += len(chunk)
            if total > _RESOURCE_BYTES:
                raise RuntimeError(f"{name} is larger than {_RESOURCE_BYTES} bytes")
            digest.update(chunk)
    return digest.hexdigest()


def check_packaged_studio_resources(root: Any = None) -> dict[str, str]:
    """Hash every manifest entry through importlib.resources for ``dgxm-studio --check``.

    This check-only reader applies no ownership policy, so a correct install that
    root or another account owns passes. Reviewed update and setup paths keep
    validate_studio_resources, which also refuses files the caller does not own.
    ``root`` is the installed ``dgx_monarch`` package unless a test supplies a
    directory with the same layout.
    """
    import ast
    import re
    from importlib.resources import files

    package = files("dgx_monarch") if root is None else root
    manifest = package.joinpath("studio", "resource_hashes.py")
    if not manifest.is_file():
        raise RuntimeError("the manifest studio/resource_hashes.py is missing")
    raw_manifest = _capped_read(manifest, "studio/resource_hashes.py", min(_MANIFEST_BYTES, _RESOURCE_BYTES))
    try:
        tree = ast.parse(raw_manifest.decode("utf-8"), filename="resource_hashes.py")
    except (SyntaxError, UnicodeError) as exc:
        raise RuntimeError("the manifest is not valid literal Python") from exc
    statements = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                                                    and isinstance(node.value.value, str))]
    if (len(statements) != 1 or not isinstance(statements[0], ast.Assign) or len(statements[0].targets) != 1
            or not isinstance(statements[0].targets[0], ast.Name) or statements[0].targets[0].id != "RESOURCE_SHA256"):
        raise RuntimeError("the manifest must contain only the RESOURCE_SHA256 literal")
    try:
        table = ast.literal_eval(statements[0].value)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RuntimeError("the manifest contains nonliteral data") from exc
    if not isinstance(table, dict) or len(table) > _RESOURCE_LIMIT or not _REQUIRED_RESOURCES <= set(table):
        raise RuntimeError("the manifest has an incomplete inventory")
    for relative, expected in table.items():
        if (not isinstance(relative, str) or not isinstance(expected, str)
                or re.fullmatch(r"[a-f0-9]{64}", expected) is None
                or (relative not in _REQUIRED_RESOURCES and re.fullmatch(_ASSET_PATH, relative) is None)):
            raise RuntimeError("the manifest contains an unsupported path or hash")
    found: set[str] = set()

    def walk(directory: Any, prefix: str, depth: int) -> None:
        for entry in directory.iterdir():
            name = f"{prefix}/{entry.name}"
            if entry.is_dir():
                if depth >= 8:
                    raise RuntimeError(f"{name} is nested too deeply")
                walk(entry, name, depth + 1)
            else:
                found.add(name)
                if len(found) > _RESOURCE_LIMIT:
                    raise RuntimeError("the packaged resource directories hold too many files")

    for relative in ("studio/data", "studio/static"):
        directory = package.joinpath(*relative.split("/"))
        if directory.is_dir():
            walk(directory, relative, 0)
    missing, extra = sorted(set(table) - found), sorted(found - set(table))
    if missing or extra:
        problems = [f"missing {name}" for name in missing[:5]] + [f"unexpected {name}" for name in extra[:5]]
        raise RuntimeError("the packaged files differ from the manifest: " + ", ".join(problems))
    changed = sorted(relative for relative in table
                     if _capped_sha256(package.joinpath(*relative.split("/")), relative) != table[relative])
    if changed:
        raise RuntimeError("these files differ from their manifest hash: " + ", ".join(changed[:5]))
    return table
