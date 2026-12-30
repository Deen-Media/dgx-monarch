"""Driver-side runtime primitives shared by the mesh lifecycle.

These helpers cover environment discovery, the creation-wait bound, worker-loop
attachment and the event-loop bridge; ``mesh_helpers.wait_for_mesh_creation``
applies that bound. They own no mesh lifecycle state and no supervision
reconciliation.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
from typing import Any

from .config_schema import MAX_GPUS_PER_HOST, MAX_WORLD_SIZE

_MESH_CREATION_TIMEOUT_ENV = "DGXM_MESH_CREATION_TIMEOUT"
_DEFAULT_MESH_CREATION_TIMEOUT_S = 180.0
_MAX_MESH_CREATION_TIMEOUT_S = 3600.0

# The variable monarch reads for its own config-push budget. dgx_monarch's
# package import setdefaults it, so it is always set by the time this module
# loads; an operator who exports a larger one before launch owns it.
ATTACH_CONFIG_TIMEOUT_ENV = "HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT"
_ATTACH_INIT_FLOOR_S = 70
_ATTACH_INIT_MARGIN_S = 10
# monarch parses this budget with humantime, which spells minutes `3m`,
# milliseconds `500ms` and a compound budget `2m30s`. A reader of bare seconds
# would drop a real three minute budget to the floor and put the wait back
# inside monarch's own window in silence, so this reads every humantime form
# (mesh_stop.duration_seconds), and a bare number as seconds.
_BARE_SECONDS = re.compile(r"[0-9]*\.?[0-9]+")


def _budget_seconds(named: str) -> float | None:
    """A humantime duration, or a bare number of seconds, as seconds; None when unreadable."""
    from .mesh_stop import duration_seconds

    text = named.strip()
    seconds = duration_seconds(text)
    if seconds is None and _BARE_SECONDS.fullmatch(text):
        seconds = float(text)
    return seconds


def _attach_init_wait() -> int:
    """Return a wait bound above the configured Monarch config-push budget.

    The per-host Monarch timeout should surface before a generic join timeout
    (docs/TROUBLESHOOTING.md #1). Read the active budget so operator overrides
    also extend this wait. An unreadable value retains the default floor.
    """
    budget = _budget_seconds(os.environ.get(ATTACH_CONFIG_TIMEOUT_ENV, ""))
    if budget is None or not math.isfinite(budget) or budget <= 0:
        return _ATTACH_INIT_FLOOR_S
    return max(_ATTACH_INIT_FLOOR_S, math.ceil(budget) + _ATTACH_INIT_MARGIN_S)


ATTACH_INIT_WAIT_S = _attach_init_wait()

# The scratch-thread join must outlast the future's own deadline. When both
# bounds are equal, which one fires is a race, and a join TimeoutError would
# replace the future's typed one while a live thread still drives the call
# (transfer_utils.rdma_outer_timeout adds transfer.RDMA_READ_OUTER_MARGIN_S to
# the RDMA read's scratch-thread join for the same reason).
FUTURE_GET_JOIN_MARGIN_S = 15.0


def config_fingerprint(path: str | os.PathLike[str] | None, data: bytes | None = None) -> str:
    """Content identity for a small cluster TOML (mtime alone is lossy).

    ``data``: the file's bytes, where the caller already read them
    (``pinned_cluster_config``); the digest is then of those bytes.
    """
    if not path:
        return "local"
    if data is not None:
        return hashlib.sha256(data).hexdigest()
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return "unreadable"


def local_worker_args_fingerprint(worker_args: dict, monarch_policy=None) -> str:
    """Content identity for the worker and Monarch settings a local mesh consumes.

    Fingerprinting the whole file would rebuild a live local fleet over a `[cluster]` edit that
    cannot reach it. This changes exactly when the knobs the workers run with
    change, whichever file supplied them.

    No knobs reads as the plain `local` the no-config path stores: an empty
    table hands the workers what no file hands them, and a different digest
    would recycle a live fleet over a difference the workers cannot see.
    """
    from .monarch_policy import MonarchPolicy, policy_dict

    if monarch_policy is not None and monarch_policy != MonarchPolicy():
        worker_args = {**worker_args, "monarch": policy_dict(monarch_policy)}
    if not worker_args:
        return "local"
    payload = repr(sorted((str(key), repr(value)) for key, value in worker_args.items()))
    return "local:" + hashlib.sha256(payload.encode()).hexdigest()


def mesh_cache_key(source: str, comfy_dir: str, cluster: bool) -> tuple:
    """Stable per source; mutable host/GPU counts must replace the old fleet."""
    if cluster:
        return ("cluster", os.path.realpath(source))
    return ("local", "local")


def fleet_key(fleet: Any) -> tuple | None:
    """The key this fleet is cached under, from its handle or as given; None
    where there is no handle or it names no configuration. A fresh fleet on
    the same configuration has the key of the one it replaces."""
    if isinstance(fleet, tuple):
        return fleet
    config = getattr(fleet, "config", None)
    source = getattr(config, "source", None)
    return mesh_cache_key(source, "", bool(getattr(config, "hosts", ()))) if isinstance(source, str) else None


def detect_comfy_dir(explicit: str = "") -> str:
    if explicit:
        return explicit
    try:
        import folder_paths

        return os.path.dirname(os.path.abspath(folder_paths.__file__))
    except Exception:
        return os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ComfyUI"))


def src_pythonpath() -> str:
    # .../dgx-monarch/src/dgx_monarch/mesh_runtime.py -> .../dgx-monarch/src
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bootstrap_proc() -> None:
    """Make the driver-advertised dgx_monarch source importable on a worker."""
    import sys

    for path in filter(None, os.environ.get("DGXM_PYTHONPATH", "").split(os.pathsep)):
        if path not in sys.path:
            sys.path.insert(0, path)
    from .monarch_capabilities import assert_supported_runtime
    from .monarch_diagnostics import configure_policy_logged
    from .monarch_launch import NATIVE_ENV
    from .monarch_policy import POLICY_ENV, activate_native_policy, apply_policy, policy_from_token
    from .runtime_provenance import enforce_source_only_imports

    enforce_source_only_imports()
    assert_supported_runtime()
    policy = policy_from_token(os.environ[POLICY_ENV])
    apply_policy(policy, role="actor", native_enabled=os.environ.get(NATIVE_ENV) == "1")
    configure_policy_logged(policy.diagnostics, "actor")  # an ERROR, never a spawn failure
    activate_native_policy()

    # Register the INT8 GEMM import hook before anything imports comfy-kitchen:
    # setup sets the mode from [worker_args] int8_gemm before ensure_comfy
    # imports ComfyUI, and the hook applies it as comfy-kitchen loads. Standard
    # library only, so no torch ahead of CUDA init, and it never raises
    # (kernels/int8_gemm.py).
    from .kernels import int8_gemm

    int8_gemm.install_actor()

    # Arm the actor-side reaper here, the one piece of dgx-monarch that already
    # runs inside every spawned proc. Imported function-locally and after the
    # path insertion above so the driver-advertised source wins, and from a
    # stdlib-only leaf so SetupActor never pulls torch or comfy in ahead of
    # CUDA init. Without any lease it can still end this process: when its parent
    # is lost, and at the first-lease deadline of the start command.
    from . import actor_lifetime

    actor_lifetime.install()


@contextlib.contextmanager
def kept_root_log_level():
    """Put the root Python logger's level back after a Monarch client-creating call.

    The pinned Monarch sets the root logger to INFO when it creates this
    process's client (monarch/_src/actor/logging.py, initialize_local_log_level);
    Monarch 0.7.0 left it alone. Inside ComfyUI that changed the host's verbosity at the
    first ``this_host()`` or ``attach_to_workers()``, the two calls in the pack
    that can be the first to create the client; the prime's ``context()`` only
    ever runs after one of them (tests/test_spawn_contract.py). The level goes
    back only when it reads INFO, so a level another thread set meanwhile stays.
    """
    import logging

    root = logging.getLogger()
    level = root.level
    try:
        yield
    finally:
        if root.level == logging.INFO and level != logging.INFO:
            root.setLevel(level)


def attach_once(addresses: list[str]):
    """Attach the worker loops, timing each half of the handshake."""
    from monarch.actor import attach_to_workers

    from . import attach_trace
    from .log import get_logger

    log = get_logger(__name__)
    from .runtime_diagnostics import phase

    with (phase("attach"), attach_trace.half(log, "attach_to_workers", hosts=len(addresses)),
          kept_root_log_level()):
        hosts = attach_to_workers(
            ca="trust_all_connections", workers=addresses, name="dgxm")
    # Monarch's client, and so its exit hook, exists now; the exit flag's hook,
    # registered after it, runs first, so an exit during this attach stands it down.
    from . import driver_exit

    driver_exit.install()
    with phase("readiness"), attach_trace.half(log, "initialized_get", bound_s=ATTACH_INIT_WAIT_S):
        get_off_loop(hosts.initialized, ATTACH_INIT_WAIT_S, "dgxm-attach-init")
    return hosts


def visible_gpu_count() -> int:
    try:
        import torch

        return max(torch.cuda.device_count(), 1)
    except Exception:
        return 1


def validated_local_gpu_count(requested: object, detected: int) -> int:
    value = detected if requested == 0 and not isinstance(requested, bool) else requested
    if (isinstance(value, bool) or not isinstance(value, int) or value < 1
            or value > MAX_GPUS_PER_HOST or value > MAX_WORLD_SIZE):
        raise ValueError(
            f"local gpus_per_host must be an integer in 1..{min(MAX_GPUS_PER_HOST, MAX_WORLD_SIZE)} "
            f"after auto-detection (got {value!r})")
    return value


def mesh_creation_timeout_s(environ: dict[str, str] | None = None) -> float:
    """Return the finite, positive same-key single-flight wait bound."""
    source = os.environ if environ is None else environ
    raw = source.get(
        _MESH_CREATION_TIMEOUT_ENV, str(_DEFAULT_MESH_CREATION_TIMEOUT_S))
    try:
        timeout_s = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{_MESH_CREATION_TIMEOUT_ENV} must be a number in "
            f"(0, {_MAX_MESH_CREATION_TIMEOUT_S:g}]") from exc
    if (not math.isfinite(timeout_s) or timeout_s <= 0
            or timeout_s > _MAX_MESH_CREATION_TIMEOUT_S):
        raise ValueError(
            f"{_MESH_CREATION_TIMEOUT_ENV} must be a number in "
            f"(0, {_MAX_MESH_CREATION_TIMEOUT_S:g}]")
    return timeout_s


def run_blocking_off_loop(fn, timeout_s: float, thread_name: str):
    """Run a blocking monarch call safely from any context.

    Comfy executes nodes on its event loop, where a blocking monarch
    ``Future.get`` logs a WARNING per call (``get_off_loop`` says why).
    Off-loop, call inline, with no deadline; on-loop, block in a scratch
    thread. A join that times out with the thread alive raises
    ``TimeoutError``: callers must never treat it as success.
    """
    import asyncio
    import threading

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return fn()
    from .driver_exit import carrying_quiet

    holder: list = []
    call = carrying_quiet(fn)  # a quiet caller's stop stays quiet on the scratch thread too

    def _capture():
        try:
            holder.append((call(), None))
        except BaseException as exc:  # re-raised on the calling thread
            holder.append((None, exc))

    worker = threading.Thread(target=_capture, name=thread_name, daemon=True)
    worker.start()
    worker.join(timeout=timeout_s)
    if worker.is_alive() or not holder:
        raise TimeoutError(f"{thread_name} did not complete within {timeout_s:.0f}s")
    result, exc = holder[0]
    if exc is not None:
        raise exc
    return result


def get_off_loop(future, timeout_s: float, thread_name: str = "dgxm-await"):
    """Wait for a Monarch future off the event-loop thread.

    Monarch warns when ``Future.get`` runs on an asyncio event-loop thread.
    ComfyUI calls from that context use a scratch thread; other callers run
    inline. The caller blocks in either case.

    Preserve the future's timeout and add ``FUTURE_GET_JOIN_MARGIN_S`` to the
    thread join, so the join cannot replace the future's typed timeout. RPC
    callers treat that timeout as an ambiguous mutation.

    An operator may set a deadline to inf (``DGXM_SAMPLE_TIMEOUT``), and both
    Monarch and ``Thread.join`` refuse that value. Such a wait is as long as
    the join can be, about 292 years.
    """
    import threading

    timeout_s = min(timeout_s, threading.TIMEOUT_MAX - FUTURE_GET_JOIN_MARGIN_S)
    return run_blocking_off_loop(
        lambda: future.get(timeout=timeout_s), timeout_s + FUTURE_GET_JOIN_MARGIN_S,
        thread_name)


def read_config_bytes(path) -> bytes:
    """cluster.toml's bytes, read once for ``pinned_cluster_config``."""
    from pathlib import Path

    return Path(path).expanduser().read_bytes()


def pinned_cluster_config(path, load, fingerprint, error_type: type[Exception], read=read_config_bytes):
    """cluster.toml's settings from ``load`` and the digest of the very bytes they came from.

    The file is read once (``read``), and both ``load(path, data=raw)`` and
    ``fingerprint(path, data=raw)`` take those bytes, so an edit between two
    reads (A, then B, then A again) cannot stamp B's settings with A's digest
    and miskey the cached fleet. Every caller, test stand-ins included, takes
    this one path.
    """
    try:
        raw = read(path)
    except OSError as exc:
        raise error_type(f"{path} could not be read: {exc}") from exc
    return load(path, data=raw), fingerprint(path, data=raw)
