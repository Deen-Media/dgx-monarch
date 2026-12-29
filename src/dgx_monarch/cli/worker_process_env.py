"""Least-privilege environment boundary for the long-lived worker loop.

Actor launchers inherit this environment, so it is filtered before Monarch is
imported. Both ``nohup`` and systemd execute
:mod:`dgx_monarch.cli.worker_loop`; systemd ``PassEnvironment=`` entries remain
subject to the same filter.

The loop also installs the host allocator policy actors inherit: torch's
wheels allocate host memory through a bundled mimalloc, and the Workers purge
at free time (``HOST_ALLOCATOR_PURGE_ENV``) so a dropped model's memory is back
before the next price reads MemAvailable.
"""
from __future__ import annotations

import os
import re
import stat
from collections.abc import MutableMapping
from pathlib import Path

# Allow only runtime identity, locale, interpreter lookup, caches, and private
# scratch. Cloud, SSH, registry, and proxy settings must not reach actor launch
# options through service inheritance.
_SAFE_EXACT = frozenset({
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "TMP",
    "TEMP",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    # An operator's own torch inductor cache directory wins over the default
    # below. TRITON_CACHE_DIR stays filtered: with it unset, inductor keeps its
    # Triton kernels under this directory too.
    "TORCHINDUCTOR_CACHE_DIR",
    # CUDA, PyTorch, thread-count and xfuser controls the project or its
    # dependencies read. Device assignment and executable or library selectors
    # are actor-owned and must stay absent.
    "CUDA_DEVICE_ORDER",
    "CUDA_MODULE_LOADING",
    "CUDA_CACHE_DISABLE",
    "CUDA_CACHE_MAXSIZE",
    "CUDA_CACHE_PATH",
    "CUDA_LAUNCH_BLOCKING",
    "PYTORCH_CUDA_ALLOC_CONF",
    # An operator's own mimalloc purge delay stands; the loop defaults it below.
    "MIMALLOC_PURGE_DELAY",
    "CUBLAS_WORKSPACE_CONFIG",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "XDIT_LOGGING_LEVEL",
    # Project controls consumed by worker or bootstrap code. Do not allow
    # the whole DGXM_ namespace: DGXM_SSH_KEY is a launcher-only credential.
    "DGXM_RDMA_QP_SPLIT",
    "DGXM_RDMA_MIN_BYTES",
    "DGXM_NUM_THREADS",
    "DGXM_NO_CUSTOM_NODES",
    "DGXM_SKIP_NODE_PACKS",
    "DGXM_SLAB_CERTIFY",
    # Fault injection requires both names and can only refuse a rank's load.
    # Neither carries credentials or enables extra operations. An incomplete pair logs a
    # warning and leaves loading unchanged (actor/load_fault.py).
    "DGXM_FAULT_LOAD_RANK",
    "DGXM_ACCEPTANCE",
    # One rank reads its model as wrong after the pair's backup free, to drive the fleet's refusal through the
    # second exchange (actor/backup_agreement.py); needs DGXM_ACCEPTANCE=1 too, as the load fault does.
    "DGXM_FAULT_BACKUP_RANK",
    # Restores the drop through ComfyUI's global unload (actor/resident_ledger.py).
    # It can only make a drop slower and withhold a swap credit.
    "DGXM_DISABLE_COPY_FREE_DROP",
    # Turns off the make-room step before a Worker's CUDA context
    # (actor/context_room.py). It can only leave a start as it was before.
    "DGXM_DISABLE_CONTEXT_ROOM",
    # Keeps ComfyUI's weight backup after a whole classic LoRA bake however little room is
    # left (actor/lora_partial_load.py). It can only leave a render as it was before.
    "DGXM_DISABLE_BACKUP_FREE",
    # Prints one line per wrapped layer for the first step (adapters/shared_scale_switch.py). It adds no
    # collective and changes no number, so it may be set on one box alone. Its neighbour
    # DGXM_SHARED_ACT_SCALE decides whether a rank joins a collective and stays filtered.
    "DGXM_LOG_ACT_SCALE",
})

# Locale is the only inherited namespace. Fabric settings come from validated
# cluster configuration and are installed inside each actor rather than
# inherited from the worker loop's ambient environment.
_SAFE_PREFIXES = ("LC_",)

_SECRET_MARKERS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "CREDENTIAL",
    "CREDENTIALS",
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "ACCESSKEY",
    "PRIVATE_KEY",
    "PRIVATEKEY",
    "PRESHARED_KEY",
    "PSK",
    "LICENSE_KEY",
    "TLS_KEY",
    "SIGNING_KEY",
    "ENCRYPTION_KEY",
    "SSH_KEY",
    "AUTH",
    "AUTHORIZATION",
    "COOKIE",
    "SESSION",
    "BEARER",
)

_DANGEROUS_EXACT = frozenset({
    "LD_PRELOAD",
    "LD_AUDIT",
    "PYTHONSTARTUP",
    "PYTHONINSPECT",
    "PYTHONBREAKPOINT",
    # NCCL settings owned by project invariants or the topology: they must stay
    # unset until the validated actor setup decides whether to install them.
    "NCCL_PROTO",
    "NCCL_P2P_DISABLE",
    "NCCL_LAUNCH_ORDER_IMPLICIT",
})
# Last-resort base when neither systemd nor a login shell supplied a usable
# runtime or home directory. The child path is UID-specific, atomically created,
# ownership-checked, symlink-rejected, and forced to 0700 before use.
_FALLBACK_RUNTIME_ROOT = Path("/tmp")  # noqa: S108
INDUCTOR_CACHE_ENV = "TORCHINDUCTOR_CACHE_DIR"
# torch's wheels allocate host memory through a bundled mimalloc (2.12.0 carries
# 2.2.6, 2.15.0 carries 2.5.2), which gives freed pages back to the box only at
# a purge, and a purge runs only when the owning thread allocates again after
# the delay. A stock load frees its host copy as it places weights and nothing
# allocates before the next price reads MemAvailable, so no positive delay
# fires in that window: on torch 2.15.0 an actor kept 15 to 18 GiB of a placed
# stock load (2026-11-06). Purge at free time instead. A value the loop
# inherits stands. The driver's launcher also sets MIMALLOC_PURGE_DECOMMITS=0,
# which leaves purged pages in place until the kernel needs them. That name is
# not allowed above, so no actor gets it (docs/DESIGN.md, "Freed host memory
# goes back at once").
HOST_ALLOCATOR_PURGE_ENV = "MIMALLOC_PURGE_DELAY"
HOST_ALLOCATOR_PURGE_DEFAULT = "0"
# Monarch appends a temporary directory and a proc id for each Unix socket.
# Leave at least 39 bytes below macOS's 104-byte sockaddr_un limit (108 on
# Linux), including separators and the terminating NUL. Count encoded bytes,
# since a short-looking non-ASCII home can still exceed the socket limit.
_MAX_RUNTIME_PATH_BYTES = 64


def _has_marker(name: str, marker: str) -> bool:
    padded = f"_{name}_"
    # Providers use both delimited (NGC_API_KEY) and compact (NGC_APIKEY)
    # suffixes. Suffix matching covers the latter without treating unrelated
    # words containing e.g. "AUTH" or "SESSION" as credentials.
    return f"_{marker}_" in padded or name.endswith(marker)


def worker_environment_key_allowed(name: str) -> bool:
    """Return whether *name* may be inherited by worker actor processes.

    Decisions use names only. Values of rejected variables are never read,
    copied, rendered, or logged.
    """
    if not name or name != name.upper() or name in _DANGEROUS_EXACT:
        return False
    if any(_has_marker(name, marker) for marker in _SECRET_MARKERS):
        return False
    return name in _SAFE_EXACT or name.startswith(_SAFE_PREFIXES)


def filter_worker_environment(environ: MutableMapping[str, str]) -> int:
    """Delete disallowed keys in place and return only the removal count."""
    rejected = tuple(name for name in environ if not worker_environment_key_allowed(name))
    for name in rejected:
        del environ[name]
    return len(rejected)


def _make_parents(path: Path) -> None:
    """Create the missing folders above ``path`` one at a time, never through a link.

    A folder that already exists is used as it stands. Each one made here is
    opened without following a link and must be a folder of this account, so
    a link put in its place between the two steps is refused.
    """
    missing: list[Path] = []
    current = path.parent
    while not os.path.lexists(current) and current != current.parent:
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
        try:
            owner = os.fstat(descriptor).st_uid
        finally:
            os.close(descriptor)
        if owner != os.geteuid():
            raise RuntimeError(f"worker runtime parent is not an owned directory: {directory}")


def _private_directory(path: Path, *, create_parents: bool) -> Path:
    if create_parents:
        _make_parents(path)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass

    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise RuntimeError(f"worker runtime path is not an owned directory: {path}")
    path.chmod(0o700, follow_symlinks=False)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise RuntimeError(f"worker runtime directory is not private: {path}")
    return path


def _trusted_runtime_base(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        return None
    try:
        info = path.lstat()
    except OSError:
        return None
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        return None
    return path


def secure_worker_runtime(environ: MutableMapping[str, str]) -> Path:
    """Create a private runtime directory and route child scratch into it."""
    xdg_base = _trusted_runtime_base(environ.get("XDG_RUNTIME_DIR"))
    if (xdg_base is not None
            and len(os.fsencode(xdg_base / "dgx-monarch")) <= _MAX_RUNTIME_PATH_BYTES):
        runtime = _private_directory(xdg_base / "dgx-monarch", create_parents=False)
    else:
        home = environ.get("HOME")
        if home and Path(home).is_absolute():
            candidate = Path(home) / ".local" / "state" / "dgx-monarch" / "runtime"
        else:
            candidate = _FALLBACK_RUNTIME_ROOT / f"dgx-monarch-{os.geteuid()}"
        if len(os.fsencode(candidate)) > _MAX_RUNTIME_PATH_BYTES:
            candidate = _FALLBACK_RUNTIME_ROOT / f"dgx-monarch-{os.geteuid()}"
        try:
            runtime = _private_directory(candidate, create_parents=True)
        except OSError:
            runtime = _private_directory(
                _FALLBACK_RUNTIME_ROOT / f"dgx-monarch-{os.geteuid()}",
                create_parents=False,
            )

    rendered = str(runtime)
    environ["XDG_RUNTIME_DIR"] = rendered
    environ["TMPDIR"] = rendered
    environ["TMP"] = rendered
    environ["TEMP"] = rendered
    return runtime


def _torch_build() -> str:
    """The installed torch version as a path segment, read without importing torch."""
    try:
        from importlib.metadata import version

        raw = version("torch")
    except Exception:
        raw = ""
    return re.sub(r"[^A-Za-z0-9._+-]", "_", raw)[:64] or "unknown"


def inductor_cache_directory(environ: MutableMapping[str, str]) -> Path | None:
    """The default torch inductor cache: ``~/.cache/dgx-monarch/inductor/torch-<version>``.

    It sits beside the pack's other caches and, like them, does not follow
    XDG_CACHE_HOME. Inductor keys every entry on the torch and Triton versions,
    so the version segment only names the directory a torch upgrade leaves
    unused, which is then safe to delete.
    """
    home = environ.get("HOME")
    if not home or not Path(home).is_absolute():
        return None
    return Path(home) / ".cache" / "dgx-monarch" / "inductor" / f"torch-{_torch_build()}"


def route_inductor_cache(environ: MutableMapping[str, str]) -> Path | None:
    """Keep torch inductor's compile cache on disk unless the operator placed it.

    Inductor defaults to ``$TMPDIR/torchinductor_<user>``, and the runtime
    above usually puts TMPDIR on tmpfs, so a reboot recompiled each compile_dit
    block. Return the private 0700 directory installed here, or None when the
    environment already names one or none could be made; torch then keeps its
    default. A cache never stops a Worker from starting.
    """
    if environ.get(INDUCTOR_CACHE_ENV):
        return None
    target = inductor_cache_directory(environ)
    if target is None:
        return None
    try:
        _private_directory(target, create_parents=True)
    except (OSError, RuntimeError):
        return None
    environ[INDUCTOR_CACHE_ENV] = str(target)
    return target


def prepare_worker_process_environment(
    managed_pythonpath: str | os.PathLike[str],
    environ: MutableMapping[str, str] | None = None,
) -> tuple[int, Path]:
    """Install the worker boundary before importing Monarch.

    Never restore the caller's umask: 077 must hold for the worker loop and
    every actor process it launches.
    """
    os.umask(0o077)
    managed = Path(managed_pythonpath)
    if not managed.is_absolute():
        raise ValueError("managed worker Python path must be absolute")
    target = os.environ if environ is None else environ
    removed = filter_worker_environment(target)
    # Never retain ambient import paths. The worker entrypoint supplies the
    # resolved package root, and remote actor bootstrap consumes the same root
    # through DGXM_PYTHONPATH.
    target["PYTHONPATH"] = str(managed)
    target["DGXM_PYTHONPATH"] = str(managed)
    from ..runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX

    target["PYTHONDONTWRITEBYTECODE"] = "1"
    target["PYTHONPYCACHEPREFIX"] = SOURCE_ONLY_PYCACHE_PREFIX
    target.setdefault(HOST_ALLOCATOR_PURGE_ENV, HOST_ALLOCATOR_PURGE_DEFAULT)
    runtime = secure_worker_runtime(target)
    route_inductor_cache(target)
    return removed, runtime
