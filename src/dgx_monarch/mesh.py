"""Driver mesh lifecycle: cache actors, reap procs, surface failed attach/retry."""
from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from . import (
    TORCHMONARCH_PIN,
    __version__,
    client_lease,
    driver_exit,
    failed_bring_up,
    mesh_attach,
    mesh_creation,
    mesh_factory,
    mesh_helpers,
    mesh_lease,
    mesh_liveness,
    mesh_recycle,
    mesh_rpc,
    mesh_safety,
    mesh_setup,
    mesh_setup_transition,
    mesh_submission,
    mesh_teardown,
    residency_doors,
    retired_meshes,
    worker_box,
)
from .config import ClusterConfig, find_config_path, load_cluster_config, local_config
from .config_schema import actor_worker_args
from .log import get_logger
from .mesh_factory import FleetHandoff, WorkerSpawnError, spawn_worker_fleet
from .mesh_runtime import pinned_cluster_config, read_config_bytes
from .topology import Topology

_attach_once = mesh_helpers.attach_once
_bootstrap_proc = mesh_helpers.bootstrap_proc
config_fingerprint = mesh_helpers.config_fingerprint
_detect_comfy_dir = mesh_helpers.detect_comfy_dir
_mesh_cache_key = mesh_helpers.mesh_cache_key
_src_pythonpath = mesh_helpers.src_pythonpath
_visible_gpu_count = mesh_helpers.visible_gpu_count
log = get_logger(__name__)

_nccl_setup_key = mesh_setup.nccl_setup_key
_MESHES: dict[tuple, MeshHandle] = {}
_MESH_PENDING: dict[tuple, MeshHandle] = {}
_MESH_LOCK = threading.Lock()
_MESH_CONDITION = threading.Condition(_MESH_LOCK)
_MESH_CREATING: dict[tuple, mesh_creation.CreationAttempt] = {}
_FAULT_HOOK_INSTALLED = False
# Monarch allows one process transport; local and cluster cannot coexist.
_TRANSPORT_MODE: str | None = None
_TRANSPORT_POISON: str | None = None
_TRANSPORT_BIND: str | None = None
_TRANSPORT_CLAIM_GENERATION = 0
_TRANSPORT_CLAIMS: set[tuple[int, str, object]] = set()
_TRANSPORT_COMMITTED_GENERATION: int | None = None
_TRANSPORT_ENABLE_LOCK = threading.Lock()
class MeshAttachError(RuntimeError):
    pass


RecycleOutcome = mesh_recycle.RecycleOutcome
RecycleStatus = mesh_recycle.RecycleStatus
mark_defunct_on_supervision_failure = mesh_helpers.mark_defunct_on_supervision_failure

def _coherent_lifecycle_verdict(handle) -> str:
    return mesh_safety.coherent_lifecycle_verdict(handle, MeshAttachError)


def _evict_handle_locked(handle: MeshHandle) -> None:
    for registry in (_MESHES, _MESH_PENDING):
        for key, cached in list(registry.items()):
            if cached is handle:
                registry.pop(key, None)


def _teardown_outcome_published(handle) -> bool:
    return mesh_safety.teardown_outcome_published(handle)


def _fault_correlation_state() -> tuple[bool, bool, bool]:
    with _MESH_LOCK:
        return mesh_safety.fault_correlation_state(
            [*_MESHES.values(), *_MESH_PENDING.values()], bool(_MESH_CREATING))


def install_fault_hook() -> None:
    """Install the process-wide Monarch fault routing and teardown filter."""
    global _FAULT_HOOK_INSTALLED
    if _FAULT_HOOK_INSTALLED:
        return
    _FAULT_HOOK_INSTALLED = mesh_helpers.install_unhandled_fault_hook(_fault_correlation_state, lambda: (
        retired_meshes.held_names((_MESHES, _MESH_PENDING), _MESH_LOCK)))


@dataclass
class MeshHandle:
    """A live worker fleet: HostMesh + ProcMesh + GPUWorker actors."""
    config: ClusterConfig
    hosts: Any
    procs: Any
    workers: Any                      # GPUWorker actor mesh
    world: int
    gpus_per_host: int
    n_hosts: int
    comfy_dir: str
    owns_hosts: bool                  # False for this_host(): no external worker loops
    setup_key: tuple | None = None
    worker_args_key: tuple | None = None
    topology: Topology | None = None
    attention: str = "TORCH_FLASH"
    setup_generation: int = 0
    setup_cleanup_state: mesh_setup.SetupCleanupState | None = None
    asked_config_path: str = ""       # config_path as asked; a local config records no source
    config_fingerprint: str = "local"
    dialed_ids: dict[str, str] = field(default_factory=dict, repr=False)  # mesh_attach.dialed_by
    defunct: bool = False             # the fleet died or was retired; evicted from cache
    replacement_blocked: str | None = None
    _replacement_retryable: bool = field(default=False, repr=False)
    teardown_complete: bool = False
    active_worker_args: dict = field(default_factory=dict)
    sample_leases: dict[int, int] = field(default_factory=dict)
    abandoned_sample_leases: dict[int, int] = field(default_factory=dict)
    deferred_supervision_error: BaseException | None = None
    # Unforgeable capability for supervision-only dead-proc reconciliation.
    _supervision_reconcile_token: object | None = field(default=None, repr=False)
    _supervision_reconcile_thread: threading.Thread | None = field(default=None, repr=False)
    _creation_phase: str = field(default="building", init=False, repr=False)
    _selection_claim: object | None = field(default=None, repr=False, compare=False)
    # RLock, not Lock: apply_worker_args is reachable from inside ensure_setup
    # on the same thread while it already holds this lock. Cross-thread it
    # cannot help: eviction's reconcile stop therefore never runs under a
    # held lock (mark_defunct_on_supervision_failure holding_lock=True).
    lock: threading.RLock = field(default_factory=threading.RLock)

    def effective_worker_args(self, worker_args: dict | None = None) -> dict:
        return {**actor_worker_args(self.config.worker_args), **dict(worker_args or {})}

    @staticmethod
    def _worker_args_key(worker_args: dict) -> tuple:
        return tuple(sorted(
            (mesh_factory.safe_failure_message(key),
             mesh_factory.safe_failure_evidence(value))
            for key, value in worker_args.items()))

    def apply_worker_args(self, worker_args: dict, timeout_s: float = 120.0,
                          merge_config: bool = True) -> list[dict]:
        """Broadcast a worker policy; publish its driver key only on success."""
        return mesh_setup_transition.apply_worker_args(self, worker_args, timeout_s, merge_config)

    def temporary_worker_args(self, original: dict, overrides: dict,
                              timeout_s: float = 120.0):
        """Temporarily change a complete policy with unconditional rollback."""
        return mesh_setup_transition.temporary_worker_args(self, original, overrides, timeout_s)

    def ensure_setup(self, topology: Topology, attention: str, sync_ulysses: bool = True,
                     worker_args: dict | None = None, timeout_s: float = 600.0,
                     fleet: bool = False) -> list[dict]:
        """Initialize NCCL/xfuser groups for a topology and worker policy (mesh_setup_transition)."""
        return mesh_setup_transition.ensure_setup(
            self, topology, attention, sync_ulysses, worker_args, timeout_s, fleet)

    def _await_or_evict(self, future, timeout_s: float, *, holding_lock: bool = False):
        """Await off ComfyUI's loop. A supervision failure warns of a lost Worker, then evicts the
        fleet, so the next Init or render respawns; an endpoint error leaves live actors reusable.
        Setup, call_all, collect_one, artifact verification and the split VAE decode await here;
        mesh_lease.collect_sample uses the same rule. A caller holding self.lock must pass
        holding_lock=True: the eviction then stops the fleet on a detached thread, with no deadlock.
        """
        try:
            return mesh_helpers.get_off_loop(future, timeout_s)
        except Exception as exc:
            worker_box.warn_in_wait(exc, self)  # before the eviction, which can wait for the fleet's stop
            mesh_helpers.mark_defunct_preserving_primary(self, exc, holding_lock=holding_lock)
            raise
    def call_all(self, endpoint_name: str, *args, timeout_s: float = 900.0,
                 setup_token: mesh_setup.SetupToken | None = None, watch_delivery: bool = False, **kwargs) -> list:
        return mesh_rpc.call_all(self, endpoint_name, *args, timeout_s=timeout_s, setup_token=setup_token, watch_delivery=watch_delivery, **kwargs)
    def _call_all_bound(self, endpoint_name: str, *args, timeout_s: float = 900.0,
                        setup_token: mesh_setup.SetupToken | None = None, watch_delivery: bool = False, **kwargs) -> list:
        return mesh_rpc.call_all_bound(self, endpoint_name, *args, timeout_s=timeout_s, setup_token=setup_token, watch_delivery=watch_delivery, **kwargs)
    def _latch_ambiguous_mutation(self, endpoint_name: str, timeout_s: float, exc: BaseException) -> None:
        mesh_rpc.latch_ambiguous_mutation(self, endpoint_name, timeout_s, exc, logger=log)
    def _verify_request_artifacts(self, request: dict, worker_index: int | None = None) -> None:
        mesh_rpc.verify_request_artifacts(self, request, worker_index)

    def submit_sample_to(self, index: int, request: dict, progress_port=None,
                         setup_token: mesh_setup.SetupToken | None = None,
                         authority: mesh_setup.SetupBoundFuture | None = None):
        """Eager-send one leased world-1 fleet render."""
        lease = authority if authority is not None else mesh_lease.prepare_sample(self, setup_token)
        try:
            return mesh_setup.dispatch_sample_to_actor(self, index, request, progress_port, setup_token, lease)
        except BaseException as primary:
            mesh_submission.abandon_unreturned(lease, authority, primary)
            raise

    def collect_one(self, future, timeout_s: float = 900.0) -> dict:
        """Await a submit_sample_to future through _await_or_evict."""
        from .runtime_diagnostics import phase

        with phase("collect"):
            return self._await_or_evict(future, timeout_s)

    def _retire_completed(self) -> None:
        """Confirmed teardown: clear any stranded token, settle, evict."""
        mesh_safety.clear_stale_token(id(self))
        self.defunct = True
        self.replacement_blocked = None  # completed outranks spurious blocked
        self._replacement_retryable = False
        with _MESH_LOCK:
            _evict_handle_locked(self)

    def _evict_recycled(self) -> None:
        with _MESH_LOCK:
            _evict_handle_locked(self)

    def recycle(self) -> bool:
        """Boolean compatibility wrapper for :meth:`recycle_detailed`."""
        return self.recycle_detailed().ok

    def recycle_detailed(self) -> RecycleOutcome:
        """Deliberately stop and evict worker procs with a typed outcome."""
        from .runtime_diagnostics import phase

        with phase("recycle"):
            return mesh_recycle.recycle_detailed(
                self, self._retire_completed, self._evict_recycled)

    def _recycle_impl(self, lock_timeout_s: float = 10.0) -> bool:
        """Internal boolean compatibility wrapper used by lifecycle tests."""
        return self._recycle_detailed_impl(lock_timeout_s).ok

    def _recycle_detailed_impl(
        self, lock_timeout_s: float = 10.0,
    ) -> RecycleOutcome:
        return mesh_recycle.recycle_detailed_impl(
            self, self._retire_completed, self._evict_recycled,
            lock_timeout_s=lock_timeout_s)

    def submit_sample(self, request: dict, progress_port=None,
                      setup_token: mesh_setup.SetupToken | None = None,
                      authority: mesh_setup.SetupBoundFuture | None = None):
        """Eager-send one leased collective render without awaiting it."""
        lease = authority if authority is not None else mesh_lease.prepare_sample(self, setup_token)
        try:
            return mesh_setup.dispatch_collective_sample(self, request, progress_port, setup_token, lease)
        except BaseException as primary:
            mesh_submission.abandon_unreturned(lease, authority, primary)
            raise

    def collect_sample(self, future, timeout_s: float = 900.0,
                       activity_fn=None, *, drain_deadline: float | None = None, failures_fn=None) -> list:
        """Await a sample with eviction; ``activity_fn`` arms the stall guard, ``failures_fn`` reads failure reports."""
        from .runtime_diagnostics import phase

        with phase("collect"):
            return mesh_lease.collect_sample(
                self, future, timeout_s, activity_fn, drain_deadline=drain_deadline, failures_fn=failures_fn)

    def cancel_sample(self, render_id: str, timeout_s: float = 10.0,
                      wait: bool = True) -> list:
        """Set the per-rank denoise cancellation event outside the GPU lock."""
        return mesh_rpc.cancel_sample(self, render_id, timeout_s, wait, log)
    _cancel_by_id = cancel_sample  # Preserve the default dispatch identity across overrides.

    def shutdown(
        self, timeout_s: float = 60.0, *, stop_timeout_s: float | None = None, _reconcile_token: object | None = None,
        _refuse_at_exit: bool = False,
    ) -> None:
        """Stop client-owned mesh processes while leaving Worker services available.

        First tear down NCCL/xfuser groups, then stop the ProcMesh to release model
        memory and rendezvous ports. Never call ``hosts.shutdown()`` on attached
        loops: it can kill the coordinator while leaving its listener alive, blocking
        later attaches (docs/TROUBLESHOOTING.md #2).

        Local meshes also require an explicit process stop during eviction.
        ``owns_hosts`` controls only external Worker coordinators; this handle owns
        its ProcMesh in every mode. ``_refuse_at_exit``: the stop for a config
        change (``get_mesh``) and the restart detour's stop of the stale fleet
        (``restart_reattach``), which send nothing once the driver is exiting,
        even after they waited for the lifecycle lock (driver_exit); every other
        stop runs.
        """
        if getattr(self, "teardown_complete", False):
            # A recycle (or an earlier clean detach) already stopped these
            # procs; a second stop can only fail and must not re-block a
            # handle whose teardown succeeded.
            return
        # The group teardown, the actor and proc stops and 30 s stay under TOKEN_AUTHORITY_S.
        envelope = mesh_teardown.shutdown_envelope_s(timeout_s, stop_timeout_s)
        try:
            mesh_helpers.run_blocking_off_loop(
                lambda: self._shutdown_impl(timeout_s, stop_timeout_s=stop_timeout_s, _reconcile_token=_reconcile_token,
                                            refuse_at_exit=_refuse_at_exit),
                envelope, "dgxm-shutdown")
        except TimeoutError as exc:
            raise mesh_safety.PriorTeardownUnknownError(
                "worker ProcMesh stop did not complete within the caller deadline; "
                "its lifecycle thread still publishes the outcome, so starting a "
                "replacement is unsafe until that thread finishes"
            ) from exc

    def _shutdown_impl(self, timeout_s: float = 60.0, *, stop_timeout_s: float | None = None,
                       _reconcile_token: object | None = None,
                       lock_timeout_s: float = 10.0, refuse_at_exit: bool = False) -> None:
        phase, stop_phase = mesh_teardown.shutdown_phases(timeout_s, stop_timeout_s)
        with mesh_setup.lifecycle_lock(self, "shutdown", lock_timeout_s):
            if refuse_at_exit:
                driver_exit.refuse_new_call()  # it waited for the lock: no teardown, no stop
            if getattr(self, "teardown_complete", False):
                return
            expected_reconcile = getattr(self, "_supervision_reconcile_token", None)
            force_reconcile = (
                _reconcile_token is not None
                and _reconcile_token is expected_reconcile
                and bool(getattr(self, "defunct", False))
            )
            if _reconcile_token is not None and not force_reconcile:
                raise RuntimeError(
                    "forced shutdown refused: no matching "
                    "supervision-reconciliation capability is latched on "
                    "this mesh, or the mesh is not defunct")
            mesh_setup.require_no_sample_leases(
                self, "shut down the worker fleet", allow_abandoned=True)
            if not force_reconcile:
                from .mesh_session import require_mutation_authority

                require_mutation_authority(self, "shut down the worker fleet")
            retrying_blocked = mesh_teardown.prepare_stop_attempt(self, "shutdown")
            confirmed = stop_attempted = False
            try:
                # Same pairing + retire-first rules as recycle.
                mesh_safety.begin_deliberate_teardown(id(self))
                destructive = self.setup_key is not None
                if destructive:
                    self.setup_cleanup_state = mesh_setup.cleanup_in_progress(
                        getattr(self, "setup_generation", 0),
                        "shutdown group teardown", float(phase))
                    self.setup_key = None
                    try:
                        self.workers.teardown_group.call(release_models=False).get(timeout=phase)
                    except Exception as exc:
                        log.warning("NCCL teardown on detach: %r", exc)
                    except BaseException as exc:
                        self.setup_cleanup_state = mesh_setup.cleanup_failure(
                            getattr(self, "setup_generation", 0),
                            "shutdown group teardown", float(phase), exc)
                        raise
                try:
                    stop_attempted = True
                    mesh_teardown.enter_stop_boundary(self, retrying_blocked)
                    mesh_teardown.stop_with_reason(self, "dgx-monarch client detach", stop_phase)
                except TimeoutError as exc:
                    log.error("proc stop on detach timed out: %r", exc)
                    mesh_teardown.publish_stop_failure(
                        self, mesh_factory.safe_failure_evidence(exc), exc)
                    raise RuntimeError(
                        "worker ProcMesh stop timed out; its outcome is unknown, "
                        "so starting a replacement or issuing another stop is unsafe"
                    ) from exc
                except Exception as exc:
                    log.error("proc stop on detach failed: %r", exc)
                    mesh_teardown.publish_stop_failure(
                        self, mesh_factory.safe_failure_evidence(exc), exc)
                    raise RuntimeError(
                        "worker ProcMesh stop failed; the old processes may still hold "
                        "models or rendezvous ports, so starting a replacement is unsafe"
                    ) from exc
                confirmed = True
            finally:
                # Same handoff rules as recycle: publish before token clear.
                mesh_teardown.publish_stop_outcome(
                    self, confirmed, stop_attempted,
                    "detach interrupted during the proc stop; process state unknown")
                mesh_safety.end_deliberate_teardown(id(self), stop_confirmed=confirmed)
            self.worker_args_key = None
            self.active_worker_args = {}
            if force_reconcile:
                self._supervision_reconcile_token = None
def get_mesh(
    config_path: str = "",
    mode: str = "auto",              # auto | local | cluster
    gpus_per_host: int = 0,          # local mode: 0 = all visible GPUs
    comfy_dir: str = "", *, _selection_claim: object | None = None,
    mesh_preflight: mesh_helpers.MeshPreflight | None = None,
) -> MeshHandle:
    """Get/create a mesh; a private claim marks only same-call creation."""
    global _TRANSPORT_MODE, _TRANSPORT_POISON
    global _TRANSPORT_CLAIM_GENERATION, _TRANSPORT_COMMITTED_GENERATION
    driver_exit.hold_at_entry()  # at exit: waits for the process to end, before anything
    install_fault_hook()
    failed_bring_up.settle(globals())  # reaps abandoned creations, lifts a proven bring-up's poison
    resolved = find_config_path(config_path or None)
    use_cluster = mode == "cluster" or (mode == "auto" and resolved is not None)
    if use_cluster and resolved is None:
        raise MeshAttachError(
            f"cluster mode requested but no cluster.toml found (looked at {config_path or 'default paths'}). "
            "Write one with `dgxm setup` (`dgxm init` is the legacy writer), or switch the Init node to local mode."
        )
    wanted_transport = "cluster" if use_cluster else "local"
    if _TRANSPORT_POISON is not None:
        raise MeshAttachError(failed_bring_up.refusal(_TRANSPORT_POISON, globals()))
    if _TRANSPORT_MODE is not None and _TRANSPORT_MODE != wanted_transport:
        raise MeshAttachError(
            f"this ComfyUI session already brought up a {_TRANSPORT_MODE} mesh; monarch allows "
            f"one transport per process, so switching to {wanted_transport} mode needs a "
            "ComfyUI restart."
        )
    if use_cluster:  # the digest is the parsed bytes' own (pinned_cluster_config)
        assert resolved is not None  # noqa: S101  # Narrowed for mypy; guarded above.
        config, cluster_digest = pinned_cluster_config(resolved, load_cluster_config, config_fingerprint,
                                                       MeshAttachError, read=read_config_bytes)
    else:
        config, cluster_digest = local_config(resolved), ""
    comfy = _detect_comfy_dir(comfy_dir or config.comfy_dir)
    if use_cluster:
        n_hosts = len(config.hosts)
        gph = config.hosts[0].gpus
        if any(h.gpus != gph for h in config.hosts):
            raise MeshAttachError("heterogeneous gpus-per-host is not supported; give every host the same gpus count")
    else:
        n_hosts = 1
        try:
            detected = (_visible_gpu_count() if gpus_per_host == 0
                        and not isinstance(gpus_per_host, bool) else 0)
            gph = mesh_helpers.validated_local_gpu_count(gpus_per_host, detected)
        except ValueError as exc:
            raise MeshAttachError(str(exc)) from exc
    proposed_world = n_hosts * gph
    mesh_helpers.run_mesh_preflight(mesh_preflight, config, proposed_world)
    config_digest = "local"
    if resolved is not None:
        # A local mesh consumes the [worker_args] its actors read, so it needs a digest of its own.
        config_digest = cluster_digest or mesh_helpers.local_worker_args_fingerprint(actor_worker_args(config.worker_args), config.monarch)
    key = _mesh_cache_key(config.source, comfy, use_cluster)
    # The provisional claim is releasable until the fail-closed publication
    # immediately before the first native transport/fleet call below.
    transport_releasable: bool | None = True
    fleet_handoff, fleet = FleetHandoff(), None
    handle: MeshHandle | None = None
    transport_claim, cleanup_claim, creation_succeeded = None, object(), False
    creation_attempt: mesh_creation.CreationAttempt | None = None
    primary_error: BaseException | None = None
    try:
        try:
            mesh_creation.try_release_all(globals())  # every key's cached and stranded fleet, which admission reads
            with _MESH_CONDITION:
                mesh_helpers.wait_for_mesh_creation(
                    _MESH_CONDITION, _MESH_CREATING, key, MeshAttachError)
                if _MESH_CREATING:
                    raise MeshAttachError(
                        "Monarch transport is not reusable while another mesh "
                        "creation is still in progress")
                if _TRANSPORT_MODE is not None and _TRANSPORT_MODE != wanted_transport:
                    raise MeshAttachError(
                        f"another request initialized {_TRANSPORT_MODE} transport while waiting; "
                        f"switching to {wanted_transport} requires a ComfyUI restart")
                if (_TRANSPORT_POISON is not None
                        or mesh_factory.creation_cleanup_pending()):
                    raise MeshAttachError(
                        f"Monarch transport is not reusable after a creation failure ({_TRANSPORT_POISON or mesh_factory.CREATION_CLEANUP_POISON}); "
                        "restart ComfyUI")
                old = mesh_creation.admission_occupant(globals(), key)
                verdict = _coherent_lifecycle_verdict(old) if old is not None else "live"
                if verdict == "completed":
                    mesh_safety.clear_stale_token(id(old))
                    _MESHES.pop(key, None)
                    old = None
                elif verdict == "blocked":
                    raise MeshAttachError(mesh_teardown.blocked_refusal(old, "get_mesh"))
                elif verdict == "unresolved":
                    raise MeshAttachError(mesh_teardown.unresolved_refusal(old))
                changed = old is not None and (
                    (config_digest != getattr(old, "config_fingerprint", ""))
                    or getattr(old, "n_hosts", n_hosts) != n_hosts
                    or getattr(old, "gpus_per_host", gph) != gph
                    or getattr(old, "comfy_dir", comfy) != comfy)
                if old is not None and not changed:
                    old.asked_config_path = config_path  # the file the last Init names, same settings
                    return old
                new_transport = _TRANSPORT_MODE is None
                generation = (
                    _TRANSPORT_CLAIM_GENERATION + 1
                    if new_transport else _TRANSPORT_CLAIM_GENERATION)
                if (not new_transport and not _TRANSPORT_CLAIMS
                      and _TRANSPORT_COMMITTED_GENERATION != _TRANSPORT_CLAIM_GENERATION):
                    _TRANSPORT_COMMITTED_GENERATION = _TRANSPORT_CLAIM_GENERATION
                transport_claim = (generation, wanted_transport, object())
                creation_attempt = mesh_creation.CreationAttempt(
                    key=key,
                    owner_frame=sys._getframe(),
                    owner_thread_id=threading.get_ident(),
                    handoff=fleet_handoff,
                    cleanup_claim=cleanup_claim,
                    transport_claim=transport_claim,
                    expected_bind=(
                        getattr(config, "client_bind", None) if use_cluster else None),
                )
                _MESH_CREATING[key] = creation_attempt
                _TRANSPORT_CLAIMS.add(transport_claim)
                if new_transport:
                    _TRANSPORT_CLAIM_GENERATION = generation
                    _TRANSPORT_MODE = wanted_transport
                mesh_factory.begin_creation_cleanup(cleanup_claim, fleet_handoff)
            from .monarch_launch import prepare_driver, restore_driver
            # Admit before recycling: a config edit the attach or the driver refuses keeps the working fleet.
            if use_cluster and (refused := mesh_attach.settings_refusal(config, _TRANSPORT_BIND)):
                raise MeshAttachError(refused)
            previous_admission = prepare_driver(config)
            if old is not None:
                driver_exit.refuse_new_call()  # no new stop once the driver is exiting
                log.info("mesh source/config changed; recycling the previous fleet")
                try:
                    old.shutdown(timeout_s=30, stop_timeout_s=mesh_teardown.proc_stop_bound_s(),  # never under _MESH_LOCK
                                 _refuse_at_exit=True)
                except Exception as exc:
                    restore_driver(previous_admission)  # old stays registered and reusable on a revert
                    if isinstance(exc, driver_exit.DriverExitingError):
                        raise  # the stop waited for the lock and the exit began: nothing was stopped
                    raise MeshAttachError(
                        "configuration changed, but old workers could not be stopped safely; reset "
                        "the Attached mesh, or restart ComfyUI once they are confirmed gone") from exc
                with _MESH_LOCK:
                    if _MESHES.get(key) is old:
                        _MESHES.pop(key, None)
            residency_doors.announce(residency_doors.REPLACED if old is not None else residency_doors.UNLOADED, key)
            src = _src_pythonpath()
            os.environ["DGXM_PYTHONPATH"] = src
            client_lease.plant_driver_marker()  # so the CLI sweep can see the owner
            existing = os.environ.get("PYTHONPATH", "")
            if src not in existing.split(os.pathsep):
                os.environ["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
            log.info("dgx-monarch %s (torchmonarch pin %s): bringing up %s mesh (%d x %d)",
                     __version__, TORCHMONARCH_PIN, wanted_transport, n_hosts, gph)
            # Publish non-releasability before entering any native call.  An
            # interruption before this STORE_FAST is still pre-native and safe;
            # every interruption after it must retain the process-global mode.
            transport_releasable = False
            try:
                fleet = spawn_worker_fleet(
                    config, use_cluster, gph, _attach_cluster, _bootstrap_proc, fleet_handoff)
            except WorkerSpawnError as exc:
                spawn_poison = mesh_factory.spawn_failure_poison()
                if _TRANSPORT_POISON is None:
                    _TRANSPORT_POISON = spawn_poison
                transport_releasable = not use_cluster and not exc.local_transport_initialized
                settled = use_cluster and mesh_factory.left_nothing_running(fleet_handoff, exc)
                if (transport_releasable or settled) and _TRANSPORT_POISON is spawn_poison:
                    _TRANSPORT_POISON = None
                elif not (transport_releasable or settled):
                    _TRANSPORT_POISON = f"actor spawn failed: {exc.original_text}" + (f"; rollback failed: {exc.cleanup_text}" if exc.cleanup is not None else "")
                exc.raise_cancellation()
                raise MeshAttachError(
                    f"worker actor bring-up failed ({exc.original_text}); spawned processes were "
                    f"{'rolled back' if exc.rollback_confirmed else 'not safely stopped'}") from exc
            hosts, procs, workers, owns_hosts = fleet
            handle = MeshHandle(
                config=config, hosts=hosts, procs=procs, workers=workers,
                world=proposed_world, gpus_per_host=gph, n_hosts=n_hosts,
                comfy_dir=comfy, owns_hosts=owns_hosts, asked_config_path=config_path,
                config_fingerprint=config_digest, dialed_ids=fleet_handoff.dialed_ids, _selection_claim=_selection_claim)
            if creation_attempt is None:  # defensive: admission publishes it first
                raise MeshAttachError("mesh creation lost its owner-tagged attempt")
            creation_attempt.handle = handle
            handle._creation_phase = "building"
            mesh_creation.publish_pending_handle(globals(), key, handle)
            mesh_helpers.start_client_lease()  # holds the actor-side reaper off
            mesh_creation.publish_ready_handle(globals(), creation_attempt, handle)
            creation_succeeded = True
        except BaseException as primary:
            if fleet_handoff.ready_for_publication:
                primary_error = primary
                creation_succeeded = True
                raise
            fleet_handoff.failure_latched = True
            primary_error = primary
            unsafe_attach = (fleet_handoff.attach_in_progress
                             and not fleet_handoff.transport_failure_safe)
            if _TRANSPORT_POISON is None and (unsafe_attach or fleet_handoff.spawn_in_progress):
                _TRANSPORT_POISON = ("cluster attach result handoff interrupted" if unsafe_attach
                                     else failed_bring_up.spawn_failure_poison(fleet_handoff, primary))
            blocked = handle.replacement_blocked if handle is not None and not handle.teardown_complete else None
            fleet = fleet if fleet is not None else fleet_handoff.fleet
            owned_procs = (
                fleet[1] if fleet is not None
                else mesh_creation.recover_owned_spawned_proc(fleet_handoff, primary))
            if fleet_handoff.cleanup_started and not fleet_handoff.cleanup_confirmed:
                blocked = blocked or "worker spawn rollback outcome is unconfirmed"
            elif fleet_handoff.proc_ownership_unconfirmed:
                blocked = blocked or "spawned ProcMesh ownership is unconfirmed"
            elif owned_procs is not None and not fleet_handoff.cleanup_started and not blocked:
                if _TRANSPORT_POISON is None:
                    _TRANSPORT_POISON = mesh_factory.CREATION_CLEANUP_POISON
                blocked = mesh_factory.reconcile_creation_cleanup(
                    fleet_handoff, handle, owned_procs, primary)
            blocked = blocked or ("ProcMesh spawn callback cleanup is unconfirmed" if fleet_handoff.callback_cleanup_unconfirmed else None)
            if blocked:
                _TRANSPORT_POISON = "mesh creation failed; owned ProcMesh cleanup unconfirmed"
                blocked_text = mesh_teardown.publish_creation_block(
                    handle, mesh_factory.safe_failure_evidence(blocked), config)
                primary_text = mesh_factory.safe_failure_evidence(primary)
                mesh_factory.safe_note(primary, f"owned ProcMesh cleanup after mesh creation failed: {blocked_text}")
                _TRANSPORT_POISON = (f"mesh creation failed ({primary_text}); owned "
                                     f"ProcMesh cleanup unconfirmed ({blocked_text})")
            elif (mesh_factory.creation_cleanup_registered(cleanup_claim)
                  and mesh_factory.confirm_creation_cleanup(cleanup_claim)
                  and _TRANSPORT_POISON is mesh_factory.CREATION_CLEANUP_POISON):
                _TRANSPORT_POISON = None
            if (_TRANSPORT_POISON is not None or _TRANSPORT_BIND is not None
                    or unsafe_attach or fleet_handoff.spawn_in_progress
                    or owned_procs is not None):
                transport_releasable = False
            elif use_cluster and not mesh_factory.creation_cleanup_pending():
                transport_releasable = True
            raise
    finally:
        if creation_attempt is not None:
            mesh_creation.finalize_creation(
                globals(), creation_attempt, handle, transport_releasable,
                creation_succeeded,
                primary_error if primary_error is not None else sys.exception())
    return handle


def ensure_live(
    handle: MeshHandle, *,
    mesh_preflight: mesh_helpers.MeshPreflight | None = None,
) -> MeshHandle:
    """Swap a defunct handle for a fresh mesh on the same config: ComfyUI caches
    node outputs, so a MeshSpec built before a worker death keeps referencing the
    evicted handle, and routing through here heals a re-queue without a restart."""
    driver_exit.hold_at_entry(handle)  # at exit: before the liveness probe and any lock
    mesh_liveness.release_after_cleanup(handle)  # a running cleanup of it ends first
    verdict = _coherent_lifecycle_verdict(handle)
    if verdict in ("blocked", "unresolved"):
        raise MeshAttachError(mesh_teardown.blocked_refusal(handle, "ensure_live"))
    # Re-enter for live cluster handles because cluster config is mutable.
    if handle.config.hosts:
        return get_mesh(
            config_path=handle.config.source,
            mode="cluster",
            gpus_per_host=handle.gpus_per_host,
            comfy_dir="",  # re-read cluster.comfy_dir instead of pinning stale cached output
            mesh_preflight=mesh_preflight,
        )
    if verdict == "live":
        mesh_helpers.run_mesh_preflight(
            mesh_preflight, handle.config, int(handle.world))
        return handle
    log.info("mesh handle is retired (defunct or torn down); respawning on the same config")
    return get_mesh(
        config_path=handle.asked_config_path,  # not config.source, which a local config leaves empty
        mode="local",
        gpus_per_host=handle.gpus_per_host,
        comfy_dir=handle.comfy_dir,
        mesh_preflight=mesh_preflight,
    )


def _attach_cluster(config: ClusterConfig, handoff: FleetHandoff | None = None):
    return mesh_attach.attach_cluster(globals(), config, handoff)


def _heal_dead_loops(config: ClusterConfig, addresses: list[str]) -> None:
    """Restart the Worker service for loops the passive probe reported down."""
    mesh_attach.heal_dead_loops(config, addresses, log)


def _raise_attach(addresses, exc, *, restarted=None, **detail: str):
    mesh_attach.raise_attach(MeshAttachError, addresses, exc, restarted=restarted, **detail)


def _raise_released_attach(addresses, exc, *, auto_heal: bool, restarted=None, **detail: str) -> None:
    mesh_attach.raise_released_attach(
        MeshAttachError, addresses, exc, auto_heal=auto_heal, restarted=restarted, **detail)


# No exit hook of its own: at a normal interpreter exit, Monarch's own hook,
# registered when its client starts and so run first, stops every mesh the
# driver owns, Workers' actors included (meta-pytorch/monarch#5152, #5070). A
# stop of ours after it could only fail against the closed client
# (tests/test_exit_clean.py).
