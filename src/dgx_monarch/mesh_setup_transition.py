"""MeshHandle's setup transitions: worker-policy broadcast and process-group setup.

``MeshHandle.apply_worker_args``, ``temporary_worker_args`` and
``ensure_setup`` delegate here and keep their names, so callers and tests reach
them through the handle as before. Each function calls back through the handle
for ``_await_or_evict``, ``apply_worker_args`` and the worker-args key, so a
patched handle method still takes effect. The logger keeps the
``dgx_monarch.mesh`` name these log lines had before they moved.
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

from . import driver_exit, mesh_helpers, mesh_lease_retirement, mesh_setup, rendezvous_port, residency_doors
from .constants import DEFAULT_NCCL_MASTER_PORT
from .log import get_logger
from .topology import Topology

log = get_logger("dgx_monarch.mesh")

# How long the driver waits on one rank's setup before it asks the later ranks,
# with no wait, whether one of them has already failed.
SETUP_POLL_S = 2.0


def _answer(handle: Any, future: Any, wait: float) -> Any:
    """One rank's setup answer within ``wait`` seconds, or ``TimeoutError`` while it has none.

    Monarch's ``Future.get(timeout)`` leaves an endpoint's future running on a
    timeout, so a later get still reads the answer (every future but a
    ``@returns_future`` one; ``call_one`` returns an endpoint's). A timeout is
    no supervision failure, so ``_await_or_evict`` evicts nothing for it.
    """
    return handle._await_or_evict(future, wait, holding_lock=True)


def _await_setup(handle: Any, futures: list[Any], deadline: float, failed: dict[str, Any]) -> list[dict]:
    """Every rank's setup answer, in rank order, and a later rank's failure as soon as it is seen.

    The ranks are awaited in order, a slice at a time; between slices each
    later rank is asked, with no wait, whether it has answered. A rank that
    cannot start answers at once while its peer waits at the rendezvous for
    it, so without this the driver read the peer's wait to the deadline and
    never the rank's own refusal. ``failed`` receives the rank whose error is
    raised; for one seen ahead of the rank being awaited, that rank
    (``ahead``) and what was left of the setup's wait (``spare``).
    """
    results: list[dict] = []
    for index, future in enumerate(futures):
        failed["rank"] = index
        while True:
            wait = min(SETUP_POLL_S, mesh_setup.remaining(deadline, "distributed setup"))
            try:
                results.append(_answer(handle, future, wait))
                break
            except TimeoutError:
                pass
            for later in range(index + 1, len(futures)):
                try:
                    _answer(handle, futures[later], 0.0)
                except TimeoutError:
                    continue
                except Exception:
                    failed.update(rank=later, ahead=index, spare=max(0.0, deadline - time.monotonic()))
                    raise
    return results


def residency_modes(args: dict, *, integrated: bool, fsdp: bool) -> tuple[bool | str, bool, bool]:
    """The (slab mode, low-RSS LoRA, comfy-managed) a Worker resolves from ``args``.

    The Worker's own chain, read on the driver: comfy-managed turns low-RSS and
    slab off (``actor/comfy_dynamic.apply_policy``); on unified memory an absent
    ``lora_low_rss`` is on, an absent ``slab_weights`` is ``auto``, and slab is
    off where low-RSS is (``actor/comfy_bridge._uma_memory_defaults``); off
    unified memory slab is off whatever was asked
    (``actor/slab_posture.without_slab``); FSDP turns slab off
    (``actor/worker_env.slab_mode_effective``).
    """
    managed = args.get("comfy_managed") is True
    lora = False if managed else args.get("lora_low_rss", True if integrated else None)
    slab = False if managed else args.get("slab_weights", "auto" if integrated else None)
    if not integrated or (slab and not lora):
        slab = False
    mode: bool | str = False if not slab or fsdp else ("auto" if slab == "auto" else True)
    return mode, bool(lora), managed


def _store_drops(previous: dict, new: dict, fsdp: bool) -> bool:
    """Whether the store's residency setters may drop a resident on this change.

    ``set_slab_mode`` drops a resident whose storage class the new mode no
    longer keeps (``store_residency.policy_keeps_resident``): a slab one under
    off, a stock one under on, a comfy-managed one on any change; ``auto``
    keeps slab and stock alike. ``set_lora_mode`` drops one with unbaked LoRA
    patches on any flip. The driver knows neither the class nor the patches,
    so it marks every change but a move to ``auto`` outside comfy-managed. It
    cannot read the Worker's ``is_integrated``, so either reading counts.
    """
    for integrated in (True, False):
        old_slab, old_lora, old_managed = residency_modes(previous, integrated=integrated, fsdp=fsdp)
        new_slab, new_lora, new_managed = residency_modes(new, integrated=integrated, fsdp=fsdp)
        if old_lora is not new_lora:
            return True
        if old_slab != new_slab and (new_slab != "auto" or old_managed or new_managed):
            return True
    return False


def drops_residents(previous: dict | None, new: dict, *, fsdp: bool = False) -> bool:
    """Whether a Worker may drop a resident model on this policy change: the
    driver's inference, which answers only where no reply names the drops
    (``reported_drop``).

    Every Worker drops every resident when ``compile_dit``, the forced family,
    the shared activation scale or the FP8 matmul setting changes, since each
    binds at model load (``actor/worker_env.apply_worker_args_impl``), and it
    drops some on a residency change (``_store_drops``). So the driver reads the
    policy it last published (``previous``) and the new one by the Worker's own
    rule: ``shared_act_scale`` is read from the worker args alone, an absent key
    reading on (``adapters/shared_scale_switch.env_from_worker_args``), so the
    switch changes only where that reading does. Cases it cannot read it marks:
    an unknown last policy (``None``: a failed or torn apply), and a residency
    change that may leave the resident in place. Such a mark may charge a model
    a Worker still holds; an unmarked drop would credit one it lost.
    """
    from .adapters.quant_activation_scale import ENABLE_ARG
    from .family_select import override_from_worker_args
    from .fp8_compute import setting as fp8_setting

    if previous is None:
        return True

    def scale_on(args: dict) -> bool:
        return bool(args[ENABLE_ARG]) if ENABLE_ARG in args else True

    return (bool(previous.get("compile_dit")) is not bool(new.get("compile_dit"))
            or override_from_worker_args(previous) != override_from_worker_args(new)
            or fp8_setting(previous)[0] != fp8_setting(new)[0]
            or scale_on(previous) is not scale_on(new)
            or _store_drops(previous, new, fsdp))


def reported_drop(replies: list, inferred: bool) -> bool:
    """Whether an apply marks the load still to come.

    Each Worker's reply names the slots that apply really dropped
    (``residency_doors.DROPPED``); one rank's drop marks, though another kept
    its model, since the load is then pending on that rank. A reply without
    the key comes from a Worker of an older build (the fleet check compares
    the Workers' builds with each other, not with the driver's:
    ``mesh_builds.refuse_two_builds``), so the inference answers for it.
    """
    if any(isinstance(reply, dict) and reply.get(residency_doors.DROPPED) for reply in replies):
        return True
    named = all(isinstance(reply, dict) and residency_doors.DROPPED in reply for reply in replies)
    return inferred and not named


def _refuse_defunct(handle: Any, operation: str) -> None:
    """A fleet that supervision failed, or a stop retired, takes no new policy and no setup.

    Its cleanup stops it from a thread of its own and needs the handle lock. A
    send to a fleet with a dead rank can hold that lock for its whole timeout,
    and a Gate's policy restore would send one right after the apply failed.
    The refusal is typed (``DefunctFleetError``): a fault of the fleet.
    """
    mesh_setup.refuse_defunct(handle, operation)


def apply_worker_args(handle: Any, worker_args: dict, timeout_s: float = 120.0,
                      merge_config: bool = True) -> list[dict]:
    """Broadcast a worker policy and publish its driver key only on success.

    A failed broadcast may have changed a subset of ranks, so the cached
    key is invalidated. Callers can then compensate or force the next
    render to re-apply the complete policy. Where a Worker's reply names a
    slot it dropped (``reported_drop``), the driver's residency memos are told
    before the policy is published; an apply whose reply is lost marks where
    the inference (``drops_residents``) says a Worker may have dropped one.
    """
    driver_exit.refuse_new_call()  # before the policy marker is retired
    effective = (handle.effective_worker_args(worker_args) if merge_config
                 else dict(worker_args))
    with mesh_lease_retirement.recovery_window(handle), handle.lock:
        from .mesh_session import require_mutation_authority

        driver_exit.refuse_new_call()  # a caller that waited for the lock: nothing cleared, nothing sent
        mesh_setup.require_not_dirty(handle, "apply worker arguments")
        _refuse_defunct(handle, "apply worker arguments")
        if handle.setup_key is None:
            raise RuntimeError("cannot apply worker arguments before setup is READY")
        mesh_setup.require_no_sample_leases(handle, "change worker arguments")
        require_mutation_authority(handle, "change worker arguments")
        known = getattr(handle, "worker_args_key", None) is not None  # the last apply published
        topology = getattr(handle, "topology", None)
        fsdp = bool(topology.get("fsdp") if isinstance(topology, dict)
                    else getattr(topology, "fsdp", False))
        inferred = drops_residents(
            dict(getattr(handle, "active_worker_args", None) or {}) if known else None,
            effective, fsdp=fsdp)
        # Retire the old policy marker and publish DIRTY before the first
        # remote side effect. A timeout, lost dispatch return, or async
        # interruption cannot leave stale READY policy authorization.
        handle.worker_args_key = None
        handle.active_worker_args = {}
        handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(
            int(handle.setup_generation), "apply_worker_args RPC completion",
            float(timeout_s))
        send_started = rpc_complete = False
        future = None
        try:
            send_started = True
            future = handle.workers.apply_worker_args.call(effective)
            value_mesh = handle._await_or_evict(
                future, timeout_s=timeout_s, holding_lock=True)
            rpc_complete = True
            if reported_drop([value for _point, value in value_mesh.items()], inferred):
                residency_doors.announce(residency_doors.UNLOADED, handle)
            mesh_helpers.publish_worker_args(
                handle, effective, handle._worker_args_key(effective))
        except BaseException as exc:
            if not rpc_complete and inferred:  # no reply names the drops: the inference stands
                residency_doors.announce(residency_doors.UNLOADED, handle)
            ambiguous = (
                not rpc_complete
                and send_started
                and (
                    future is None
                    or isinstance(exc, TimeoutError)
                    or not isinstance(exc, Exception)
                )
            )
            handle.setup_cleanup_state = (
                mesh_setup.cleanup_failure(
                    int(handle.setup_generation),
                    "apply_worker_args RPC completion", float(timeout_s), exc)
                if ambiguous else None
            )
            raise
        handle.setup_cleanup_state = None
    return [value for _point, value in value_mesh.items()]


@contextmanager
def temporary_worker_args(handle: Any, original: dict, overrides: dict,
                          timeout_s: float = 120.0) -> Iterator[list[dict]]:
    """Temporarily change a complete policy with unconditional rollback."""
    original_effective = handle.effective_worker_args(original)
    target = {**original_effective, **dict(overrides)}
    body_failed = False
    try:
        applied = handle.apply_worker_args(target, timeout_s=timeout_s, merge_config=False)
        yield applied
    except BaseException:
        body_failed = True
        raise
    finally:
        # This runs even when applying the target partly failed. A
        # restore failure must never mask the body's exception: the
        # operator needs the render or CUDA error, not the cleanup error.
        # A failed restore already cleared worker_args_key, so the next
        # render re-applies the complete policy.
        try:
            handle.apply_worker_args(
                original_effective, timeout_s=timeout_s, merge_config=False)
        except BaseException as restore_exc:
            log.error("temporary worker-args restore failed: %r", restore_exc)
            if not body_failed:
                raise


def ensure_setup(handle: Any, topology: Topology, attention: str, sync_ulysses: bool = True,
                 worker_args: dict | None = None, timeout_s: float = 600.0,
                 fleet: bool = False) -> list[dict]:
    """Initialize NCCL/xfuser groups for the requested topology and worker policy.

    ``fleet=True`` gives each actor its own world-1 group, loopback rendezvous,
    and port, allowing independent ``submit_sample_to`` calls without cross-rank
    NCCL. Fully resident models produced identical pixels for the same prompt and
    seed on the tested pair; dynamic offload differed by about 3e-5 relative
    (read on 2026-07-03; docs/VALIDATION.md holds no entry for it).
    """
    budget = mesh_setup.SetupTransitionBudget.for_setup_timeout(timeout_s)
    # cluster.toml [worker_args] is the base layer; Init-node widgets win.
    worker_args = handle.effective_worker_args(worker_args)
    # The NCCL/xfuser groups depend only on the parallel shape (topology,
    # attention, sync, fleet). worker_args (memory posture, safetensors
    # backend, LoRA residency mode) stay out of this key: tearing the groups
    # down for a memory toggle aborts the live USP communicator the next
    # render needs, and re-bringing up the same topology leaves xfuser
    # pointing at the destroyed group. Changed worker_args go through
    # apply_worker_args, which never touches NCCL.
    key = mesh_setup.nccl_setup_key(topology, attention, sync_ulysses)
    if fleet:
        key = (*key, "fleet")
    wa_key = handle._worker_args_key(worker_args)
    with mesh_lease_retirement.recovery_window(handle), handle.lock:
        from .mesh_session import require_mutation_authority

        mesh_setup.require_not_dirty(handle, "begin distributed setup")
        _refuse_defunct(handle, "begin distributed setup")
        if handle.setup_key == key:
            if handle.worker_args_key != wa_key:
                mesh_setup.require_no_sample_leases(
                    handle, "change worker arguments")
                require_mutation_authority(
                    handle, "change worker arguments")
                handle.apply_worker_args(worker_args, timeout_s=budget.group_cleanup_s, merge_config=False)
            return []

        driver_exit.refuse_new_call()  # no teardown and no setup once the driver is exiting
        mesh_setup.require_no_sample_leases(handle, "change distributed setup")
        require_mutation_authority(handle, "change distributed setup")

        # Consume the setup generation before any destructive work: the
        # published value invalidates old artifact-preflight markers even
        # when teardown or setup fails. When replacing READY groups,
        # publish DIRTY before the generation store too: an interruption
        # after advancing generation must not leave a clean old setup key
        # whose workers still advertise the prior generation.
        attempt = handle.setup_generation
        replacing_setup = handle.setup_key is not None
        if replacing_setup:
            handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(
                attempt + 1, "topology teardown", budget.group_cleanup_s)
        handle.setup_generation = attempt + 1

        if replacing_setup:
            log.info("topology change: tearing down old NCCL groups on live actors")
            # DIRTY precedes the generation store and READY retirement, so
            # every later store is fail-closed and a retry cannot reuse a
            # torn transition.
            handle.setup_key = None
            handle.topology = None
            # The teardown releases every rank's models (actor/worker_env.py).
            residency_doors.announce(residency_doors.UNLOADED, handle)
            try:
                cleaned = handle._await_or_evict(
                    handle.workers.teardown_group.call(),
                    timeout_s=budget.group_cleanup_s, holding_lock=True)
                mesh_setup.validate_cleanup_result(cleaned, handle.world)
            except BaseException as exc:
                state = mesh_setup.cleanup_failure(
                    handle.setup_generation, "topology teardown",
                    budget.group_cleanup_s, exc)
                handle.setup_cleanup_state = state
                if not isinstance(exc, Exception):
                    raise
                raise mesh_setup.TopologyTransitionError(
                    state, "start replacement setup") from exc
            handle.setup_cleanup_state = None

        # The generation counts this fleet's setups alone, and another fleet of
        # this process counts its own from 0, so it does not pick the port.
        fleet_world = handle.world if fleet else 0
        master_port = rendezvous_port.choose(
            handle, handle.config.nccl_master_port or DEFAULT_NCCL_MASTER_PORT, fleet_world)

        # Initial bring-up is destructive too: actors can own partial live
        # groups before dispatch returns or the rollback handler starts.
        # Keep the generation DIRTY from before enqueue until READY is
        # atomically published or every rank confirms rollback.
        driver_exit.refuse_new_call()  # an exit during the teardown above: no mark, no setup
        handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(
            handle.setup_generation, "distributed setup", budget.rank_setup_s)
        fabric_env = handle.config.resolved_fabric_env()
        master_addr = handle.config.resolved_master_addr()
        results: list[dict] = []
        previous_reports = getattr(handle, "worker_capabilities", None)
        # The rank whose error is raised, None once every rank has answered.
        failed: dict[str, Any] = {"rank": None, "ahead": None, "spare": 0.0}
        try:
            deadline = mesh_setup.deadline_after(budget.rank_setup_s)
            futures = mesh_setup.dispatch_setup(
                handle, topology, attention, sync_ulysses, worker_args,
                fabric_env, master_addr, master_port, fleet)
            results = _await_setup(handle, futures, deadline, failed)
            failed["rank"] = None
            rendezvous_port.joined(handle, master_port, fleet_world)
            # READY publication is part of this same rollback transaction.
            # A BaseException at the call boundary after every worker has
            # accepted setup must still tear those groups back down rather
            # than leave a clean key-less driver over live actors.
            # A lock-free price can observe READY as soon as the helper clears
            # DIRTY. Publish the reports first, under the same rollback scope.
            # Direct callers keep the endpoint results and may modify them.
            mesh_setup.publish_worker_capabilities(handle, deepcopy(results))
            mesh_helpers.publish_setup_ready(
                handle, key, wa_key, worker_args, topology, attention,
                budget.rank_setup_s)
        except BaseException as setup_exc:
            # A rank's own setup error says which box it came from (worker_box.py):
            # the rank whose answer failed, in a Fleet too, where every actor is
            # rank 0 of its own world and can mark nothing.
            from . import worker_box

            worker_box.name(setup_exc, handle, failed["rank"])
            if driver_exit.exiting():  # Monarch's exit step stops the actors: no rollback is sent
                raise
            # A failure seen ahead of the rank being awaited leaves that rank in
            # setup, waiting at its rendezvous for a peer that will not come, and
            # the rollback's teardown queues behind it. The rollback keeps what
            # the setup's wait did not spend, so it ends no sooner than it did
            # when the driver waited the setup out before rolling back.
            rollback_s = budget.rollback_cleanup_s + float(failed["spare"])
            if failed["ahead"] is not None:
                log.warning(
                    "distributed setup: rank %d's setup failed while rank %d had not answered; the "
                    "rollback waits until the ranks still in setup end it (up to %.0f s; on a pair "
                    "a rank waits for its peer to join), then this setup raises rank %d's error",
                    failed["rank"], failed["ahead"], rollback_s, failed["rank"])
            # Some ranks may have completed setup before a peer failed.
            # Tear all of them back to the common uninitialized state;
            # otherwise a retry can mix generations of NCCL groups.
            handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(
                handle.setup_generation, "setup rollback", rollback_s)
            handle.setup_key = None
            handle.worker_args_key = None
            handle.topology = None
            # Pre-setup kernel and build checks still need the last good
            # hardware evidence. With no setup key it grants no residency.
            if getattr(handle, "worker_capabilities", None) is not previous_reports:
                handle.worker_capabilities = previous_reports
            residency_doors.announce(residency_doors.UNLOADED, handle)  # the rollback releases them too
            try:
                cleaned = mesh_helpers.get_off_loop(
                    handle.workers.teardown_group.call(), rollback_s)
                mesh_setup.validate_cleanup_result(cleaned, handle.world)
            except BaseException as cleanup_exc:
                handle.setup_cleanup_state = mesh_setup.cleanup_failure(
                    handle.setup_generation, "setup rollback",
                    rollback_s, cleanup_exc)
                handle.defunct = True
                stop_exc = mesh_setup.stop_failed_setup_procs(handle)
                if stop_exc is not None:
                    log.error("failed-setup proc cleanup also failed: %r", stop_exc)
                log.error("failed-setup group rollback failed: %r", cleanup_exc)
            else:
                handle.setup_cleanup_state = (
                    None
                    if isinstance(setup_exc, Exception)
                    else mesh_setup.cleanup_failure(
                        handle.setup_generation,
                        "setup rollback",
                        rollback_s,
                        setup_exc,
                    )
                )
            raise
        return results
