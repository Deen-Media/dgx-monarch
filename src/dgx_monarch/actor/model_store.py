"""Per-actor model store: request reuse, pristine-base LoRA swap, or full load.

The state machine is specified in DESIGN.md §5.5; every transition logs its
class (reuse | hot-swap | load).
"""
from __future__ import annotations

import os
import threading
from contextlib import suppress
from typing import Any

from .. import lora_quant_guard
from ..adapters import fsdp_shard_build
from ..capacity_fit import SLAB_VOUCHED_FAMILIES as SLAB_VOUCHED_FAMILIES
from ..constants import TRANSITION_REUSE
from ..log import get_logger
from ..mesh_safety import stock_load_preflight  # noqa: F401 - read by store_load
from ..residency_mode import normalize_options as normalize_options
from ..transfer_utils import failure_summary, raise_with_distinct_cause, reconcile_error
from . import (
    in_place_fallback,
    lora_shape_guard,
    partial_load_guard,
    resident_ledger,
    slab_lifetime,
    stock_open,
    store_bake,
    store_detect,
    store_family,
    store_identity,
    store_load,
    store_residency,
)
from .comfy_bridge import resolve_model_path

# Re-exports: store_load and store_bake import most of these names from model_store at call
# time, so a test patch on model_store reaches those calls; the rest stay importable here.
from .store_bake import _merge_and_free  # noqa: F401 - compatibility re-export
from .store_detect import (
    _combine_checkpoint_and_live_kinds,  # noqa: F401 - compatibility re-export
    _detect_checkpoint_kind,  # noqa: F401 - compatibility re-export
    _detect_family,  # noqa: F401 - compatibility re-export
    _detect_live_precision,  # noqa: F401 - compatibility re-export
    _detect_quant_kind,  # noqa: F401 - compatibility re-export
    _is_quantized_kind,  # noqa: F401 - compatibility re-export
    _quant_kind_from_options,
    _to_comfy_model_options,  # noqa: F401 - compatibility re-export
)
from .store_load_ownership import FreshLoadOwnership  # noqa: F401 - compatibility re-export
from .stored_model import StoredModel

log = get_logger(__name__)

# Memoize families only after unforced loads, keyed by file identity. New bytes
# load as stock; later loads consult SLAB_VOUCHED_FAMILIES. Evict the oldest row
# from the largest family when full (store_family._eviction_victim). A miss
# requires a stock load or capacity refusal. Tests redirect DGXM_FAMILY_MEMO_PATH.
# The 1024-row limit exceeds the measured 92-row working set while keeping the
# memo below 80 kB. The 1 MiB file-size floor excludes tiny test fixtures.
_FAMILY_MEMO_PATH = os.environ.get("DGXM_FAMILY_MEMO_PATH") or os.path.expanduser("~/.cache/dgx-monarch/family_memo.json")
_FAMILY_MEMO_LOCK = threading.Lock()
_FAMILY_MEMO_LIMIT = 1024
_FAMILY_MEMO_MIN_BYTES = 1 << 20
SWAP_VERIFY_DEFAULT = 2  # lazy-swap keys checked against comfy's bake: 0 disables, -1 checks all


def _slab_capable_path(path: str) -> bool:
    """Whether the checkpoint path is eligible for the safetensors slab loader."""
    return path.lower().endswith((".safetensors", ".sft"))


def _file_identity(path: str) -> str:
    return store_family.file_identity(path)


def memoized_family(path: str) -> str | None:
    """Previously detected family for these exact file bytes, if any."""
    return store_family.memoized_family(
        path, identity=_file_identity, memo_path=_FAMILY_MEMO_PATH, lock=_FAMILY_MEMO_LOCK)


def memoize_family(path: str, family: str) -> None:
    """Record a detected family atomically and best-effort across workers."""
    store_family.memoize_family(
        path, family, identity=_file_identity, memo_path=_FAMILY_MEMO_PATH,
        lock=_FAMILY_MEMO_LOCK, limit=_FAMILY_MEMO_LIMIT, logger=log,
        min_size=_FAMILY_MEMO_MIN_BYTES)


def lora_signature(lora_stack: list[dict] | None) -> tuple:
    """Hashable signature of a lora stack: ((name, strength), ...) in order."""
    if not lora_stack:
        return ()
    return tuple((entry["name"], round(float(entry["strength"]), 6)) for entry in lora_stack)


def request_artifact_identity(unet_name: str, lora_stack: list[dict] | None) -> dict:
    return store_identity.build_request_artifact_identity(
        unet_name, lora_stack, resolve_model_path)


def _best_effort(call: Any, *args: Any) -> None:
    with suppress(BaseException):
        call(*args)


class ModelStore:
    """Owns the resident diffusion model of one GPUWorker."""

    def __init__(self) -> None:
        self.current: StoredModel | None = None
        self.uncond: StoredModel | None = None  # second model slot for the dual-model guider (Ideogram4)
        # comfy's unload_all_models() is global: a quant hot-swap, or the drop of a slab or
        # shard build, evicts the other slot's GPU weights too. Instance lifetime, keyed by
        # slot name; a reload or reuse of that slot clears it, and the reuse log says so.
        self._gpu_evicted: set[str] = set()
        # A failed global unload can leave comfy's process-wide model state partly
        # changed, so the slot keeps its resident and its slab and refuses loads.
        # Same lifetime and keys; a successful unload retry clears it.
        self._drop_failed: set[str] = set()
        # A policy change writes its settings before it drops the residents built under the old
        # ones, so one that failed in between leaves the unload owed. Instance lifetime; set by
        # worker_env.apply_worker_args_impl, settled by a complete unload_all.
        self.unload_owed: bool = False
        self.lora_low_rss: bool = False
        # World size of the mesh this store loads for; the FSDP shard-build
        # price is per rank (actor/store_residency.resolve).
        self.world: int | None = None
        self.swap_verify: int = SWAP_VERIFY_DEFAULT
        self.verify_failures: int = 0
        # Zero-copy slab residency keeps weights in shared memory, with no cudaMalloc
        # copy and no CPU staging, and unload returns memory to the OS at once
        # (actor/slab.py). Set from the Init node's worker_args at setup.
        # False | True | "auto" ("auto" resolves per family at load time
        # against SLAB_VOUCHED_FAMILIES via the family memo).
        self.slab_weights: bool | str = False
        # Why an upstream gate collapsed residency to False, carried forward so
        # the ladder can name the blocker instead of refusing bare (class C).
        self.slab_blocked_reason: str = ""
        # The Init node's family_adapter widget, or None for auto detection.
        # Instance lifetime; every adapter decision reads it, so injection and the
        # render-time reads cannot disagree about the family. No setter: on a
        # change worker_env drops every resident, as it does for the compile policy.
        self.family_override: str | None = None

    def set_slab_mode(self, slab_weights: bool | str, reason: str = "") -> None:
        """Switch weight residency mode.

        A slab-backed model and a cudaMalloc-backed model have different storage
        and are never reused across a flip; store_residency.policy_keeps_resident
        decides whether a policy change keeps the resident.
        """
        mode: bool | str = "auto" if slab_weights == "auto" else bool(slab_weights)
        self.slab_blocked_reason = "" if mode else reason
        if mode == self.slab_weights:
            return
        previous = self.slab_weights
        self.slab_weights = mode
        for slot in ("cond", "uncond"):
            stored = self._stored(slot)
            if stored is None:
                continue
            if not store_residency.policy_keeps_resident(stored, mode):
                self._drop(slot)
                continue
            if mode is False:
                # Explicit stock cannot honour a vouched-auto promotion, and the
                # retry would load these bytes a second time.
                stored.slab_auto_retry = False
            log.info(
                "model store [%s]: adopt resident -- %s (%s residency held across "
                "slab policy %s -> %s)", slot, stored.base_key[0],
                store_residency.describe(stored)["residency"], previous, mode)
        log.info("weight residency mode: %s",
                 "auto (slab for ledger-vouched families)" if mode == "auto"
                 else "slab (zero-copy shared memory)" if mode
                 else "cudaMalloc (stock)")

    def set_lora_mode(self, low_rss: bool) -> None:
        """Switch lora residency mode.

        A resident holding unbaked lora patches also holds ComfyUI's full weight
        backup, so it is dropped rather than carried into low-RSS mode. A
        resident with no lora, or one already baked with its backup freed, has
        the same weights under either mode and stays.
        """
        low_rss = bool(low_rss)
        if low_rss == self.lora_low_rss:
            return
        previous = self.lora_low_rss
        self.lora_low_rss = low_rss
        for slot in ("cond", "uncond"):
            stored = self._stored(slot)
            if stored is None:
                continue
            if stored.lora_sig and not stored.base_baked:
                self._drop(slot)
                continue
            log.info("model store [%s]: adopt resident -- %s (lora residency held "
                     "across low_rss %s -> %s)", slot, stored.base_key[0],
                     previous, low_rss)
        log.info("lora residency mode: %s", "low_rss (merge-free)" if low_rss else "hot_swap (baked)")

    def _stored(self, slot: str) -> StoredModel | None:
        return self.uncond if slot == "uncond" else self.current

    def _mark_other_slot_evicted(self, slot: str) -> None:
        """After a global unload for `slot`: mark the other resident slot evicted (it
        reloads its GPU weights on next use) and clear `slot`, which is being replaced or emptied."""
        other = "cond" if slot == "uncond" else "uncond"
        if self._stored(other) is not None:
            self._gpu_evicted.add(other)
        self._gpu_evicted.discard(slot)

    @staticmethod
    def make_keys(unet_name: str, options: dict | None, lora_stack: list[dict] | None,
                  quant_kind: str) -> tuple[tuple, tuple]:
        base_key = (unet_name, normalize_options(options))
        request_key = (*base_key, lora_signature(lora_stack), quant_kind)
        return base_key, request_key

    def ensure(
        self,
        unet_name: str,
        options: dict | None,
        lora_stack: list[dict] | None,
        slot: str = "cond",
        on_base_loaded=None,
        fsdp_launch: bool = False,
        rescue_consent: dict | None = None,
    ) -> tuple[Any, str]:
        """Make `slot` hold (unet_name, options, loras); return (patcher, transition)."""
        from .fsdp_load_plan import PLAN_RELOAD, PLAN_REUSE, coordinator_scope

        with coordinator_scope(fsdp_launch) as fsdp_plan:
            if slab_lifetime.cleanup_pending():
                raise RuntimeError(
                    f"a previous model load could not be cleaned up; {slab_lifetime.what_clears_it()}")
            if slot in self._drop_failed:
                raise RuntimeError(
                    f"model store [{slot}]: a previous unload failed; retry the unload "
                    "or reset the Attached mesh before loading or reusing a model"
                )

            quant_kind = _quant_kind_from_options(options)
            import comfy.sd as comfy_sd  # noqa: F401

            stock_open.match(self, slot, unet_name, options, lora_stack, fsdp_launch, rescue_consent)
            requested_identity = request_artifact_identity(unet_name, lora_stack)
            stock_open.guard()
            fsdp_preflight_path = None
            fsdp_checkpoint_proof = None
            if fsdp_launch:
                fsdp_preflight_path = resolve_model_path("diffusion_models", unet_name)
                fsdp_checkpoint_proof = store_detect.validate_fsdp_request_checkpoint(
                    fsdp_preflight_path, options, lora_stack)
                store_identity.assert_stable_identity(
                    request_artifact_identity(unet_name, lora_stack),
                    requested_identity,
                    "proving the worker-local FSDP checkpoint header",
                )

            stored = self.uncond if slot == "uncond" else self.current
            base_key, request_key = self.make_keys(unet_name, options, lora_stack, quant_kind)
            authoritative_slab_retry = False

            if in_place_fallback.holds_base(stored, base_key) and (
                store_identity.base_artifact_identity(stored.artifact_identity)
                != store_identity.base_artifact_identity(requested_identity)
                or not store_detect.fsdp_reuse_matches_proof(stored, fsdp_checkpoint_proof)
            ):
                log.warning(
                    "model store [%s]: checkpoint or ComfyUI identity changed for %s; "
                    "discarding the resident base before reuse", slot, unet_name)
                stored = None

            if in_place_fallback.holds_base(stored, base_key):
                request_key = (*base_key, lora_signature(lora_stack), stored.quant_kind)
                if stored.slab_auto_retry:
                    log.info("model store [%s]: reloading the first stock load into slab", slot)
                    authoritative_slab_retry = True
                    stored = None
                elif stock_open.requires_fresh(self, stored, unet_name, options, lora_stack, requested_identity):
                    log.info("model store [%s]: reading %s again -- %s", slot, unet_name, stock_open.why_fresh(self))
                    stored = None

            if stored is not None and stored.request_key == request_key \
                    and stored.artifact_identity == requested_identity \
                    and not in_place_fallback.must_reload(self, stored):
                if fsdp_plan.require_proceed(PLAN_REUSE) == PLAN_RELOAD:
                    stored = None
                else:
                    stock_open.adopted(slot, stored, reuse=True)
                    reload_note = ""
                    if slot in self._gpu_evicted:
                        self._gpu_evicted.discard(slot)
                        reload_note = " (GPU reload: a prior model change unloaded every model's GPU weights)"
                    log.info("model store [%s]: %s%s -- %s", slot, TRANSITION_REUSE, reload_note, unet_name)
                    return stored.active_patcher, TRANSITION_REUSE

            if in_place_fallback.holds_base(stored, base_key):
                lora_quant_guard.assert_lora_quant_supported(stored.family, stored.quant_kind, lora_stack)
            if in_place_fallback.holds_base(stored, base_key) and self.lora_low_rss \
                    and (stored.unbake is not None or not stored.lora_sig):
                stored = None
                result = store_bake.lazy_swap_transition(
                    self, slot, unet_name, lora_stack, base_key, requested_identity,
                    request_artifact_identity=request_artifact_identity, logger=log,
                    fsdp_plan=fsdp_plan if fsdp_launch else None)
                if result is not None:
                    return result

            if in_place_fallback.holds_base(stored, base_key) and not self.lora_low_rss \
                    and not stored.base_baked:
                result = store_bake.hot_swap_transition(
                    self, stored, slot, unet_name, lora_stack, base_key, requested_identity,
                    request_artifact_identity=request_artifact_identity, logger=log)
                if result is not None:
                    return result

            try:
                set_aside, stored = stored is None and self._stored(slot) is not None, None
                result = None if fsdp_launch or set_aside else in_place_fallback.take(
                    self, slot, unet_name, options, lora_stack, base_key, requested_identity, log,
                    request_artifact_identity, lambda: self.ensure(
                        unet_name, options, None, slot, on_base_loaded, fsdp_launch, rescue_consent))
                if result is not None:
                    return result
                fsdp_plan.require_proceed(PLAN_RELOAD)
                return store_load.fresh_load(
                    self, slot, unet_name, options, lora_stack, quant_kind, requested_identity, base_key,
                    on_base_loaded, fsdp_launch, fsdp_preflight_path, fsdp_checkpoint_proof,
                    authoritative_slab_retry, rescue_consent, request_artifact_identity=request_artifact_identity,
                    resolve_model_path=resolve_model_path, logger=log)
            finally:
                in_place_fallback.forget_stack_read(self)

    def _lazy_swap(self, stored, active, unet_name: str, *, before_write: Any = None):
        if getattr(stored.base_patcher, "_dgxm_fsdp", False):
            from . import fsdp_lora

            if before_write is not None:
                return fsdp_lora.lazy_swap(self, stored, active, unet_name, before_write=before_write)
            return fsdp_lora.lazy_swap(self, stored, active, unet_name)
        if before_write is not None:
            before_write()
        return store_bake.lazy_swap(self, stored, active, unet_name)

    _audit_swap_dtypes = staticmethod(store_bake.audit_swap_dtypes)

    def _verify_key(self, active, key: str) -> None:
        return store_bake.verify_key(self, active, key)

    _bake_key = staticmethod(store_bake.bake_key)

    def _build_active(self, base_patcher, lora_stack: list[dict] | None):
        active = stock_open.build_active(self, base_patcher, lora_stack)
        lora_shape_guard.assert_patch_shapes_fit(active)
        return active

    _invalidate_gpu_weights = staticmethod(store_bake.invalidate_gpu_weights)

    def _drop(self, slot: str, everything: bool = False) -> None:
        stored = self.uncond if slot == "uncond" else self.current
        if stored is None:
            self._drop_failed.discard(slot)
            return
        import comfy.model_management as mm
        stock_open.revoke(stored)
        try:
            try:
                if stored.active_patcher is not None:
                    stored.active_patcher.cleanup()
            except Exception as exc:
                _best_effort(
                    log.warning, "model store [%s]: patcher cleanup failed during "
                    "drop: %s", slot, failure_summary(exc))
            fsdp_shard_build.drop_sharded_weights_in_place(
                (stored.base_patcher, stored.active_patcher),
                origin=f"model store [{slot}]")
            stays = self.current if slot == "uncond" else self.uncond
            alone = resident_ledger.unload_dropped(mm, stored, stays, everything)
            self._drop_failed.add(slot)
            stored.base_patcher = stored.active_patcher = stored.unbake = None
            resident_ledger.collect_dropped()
            pinned = stored.fsdp_checkpoint_pin is not None or getattr(stored, "stock_pin", None) is not None
            owner_kind = "slab" if stored.slab is not None else "resource" if pinned else ""
            if owner_kind == "slab":
                slab_lifetime.retain(stored)
            elif owner_kind:
                slab_lifetime._retain_resource(stored)
            setattr(self, "uncond" if slot == "uncond" else "current", None)
        except BaseException as exc:
            setattr(self, "uncond" if slot == "uncond" else "current", stored)
            self._drop_failed.add(slot)
            self._gpu_evicted.add(slot)
            other = "cond" if slot == "uncond" else "uncond"
            if self._stored(other) is not None:
                self._gpu_evicted.add(other)
            if not isinstance(exc, Exception):
                raise
            raise RuntimeError(
                f"model store [{slot}]: discard failed ({failure_summary(exc)}); the store "
                "keeps ownership of the resident and blocks the slot until cleanup succeeds"
            ) from exc
        if owner_kind == "slab":
            slab_lifetime.close_slab_or_retain_after_explicit_unload(stored, "model-store resources")
        elif owner_kind:
            slab_lifetime.close_or_retain_after_explicit_unload(stored, "model-store resources")
        self._drop_failed.discard(slot)
        resident_ledger.mark_after_drop(self, slot, alone)
        resident_ledger.flush_dropped(mm, slot, everything)

    def cleanup_active(self) -> None:
        first_error: BaseException | None = None
        first_cause: BaseException | None = None
        for stored in (self.current, self.uncond):
            if stored is not None:
                try:
                    stored.active_patcher.cleanup()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                    else:
                        first_error, first_cause = reconcile_error(
                            first_error, exc, "second active patcher cleanup also failed",
                        )
        if first_error is not None:
            if first_cause is None:
                raise first_error
            raise_with_distinct_cause(first_error, first_cause)

    def unload_all(self) -> None:
        resident_ledger.pin_store_for_unload(self.current, self.uncond)
        first_error: BaseException | None = None
        first_cause: BaseException | None = None
        for slot in ("uncond", "cond"):  # one slot that fails leaves the other no reason to stay
            try:
                self._drop(slot, True)  # store-wide: ComfyUI's global unload, nothing left loaded
            except Exception as exc:
                first_error, first_cause = (exc, None) if first_error is None else reconcile_error(
                    first_error, exc, "the other slot's discard also failed")
        if first_error is not None:
            if first_cause is None:
                raise first_error
            raise_with_distinct_cause(first_error, first_cause)
        self.release_retained_cleanup()
        self.unload_owed = False

    def release_retained_cleanup(self) -> None:
        """Retry cleanup a failed load could not finish, keeping residents."""
        try:
            slab_lifetime.release_after_explicit_unload()
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise RuntimeError(
                "failed-load cleanup remains blocked; "
                + (slab_lifetime.system_refusal() or "reset the Attached mesh")
            ) from exc

    def snapshot(self) -> dict:
        def describe(stored: StoredModel | None):
            if stored is None:
                return None
            patcher = stored.active_patcher
            model = getattr(patcher, "model", None)
            return {
                "request_key": repr(stored.request_key),
                "family": stored.family,
                "quant": stored.quant_kind,
                **stored.precision_evidence.public(),
                "loras": list(stored.lora_sig),
                "swaps_in_place": store_bake.swaps_in_place(stored, self.lora_low_rss),
                "full_load": (partial_load_guard.local_full_load(model) if model is not None
                              and partial_load_guard.reports_residency(patcher) else None),
                **store_residency.describe(stored),
            }

        return {
            "cond": describe(self.current), "uncond": describe(self.uncond),
            "gpu_evicted": sorted(self._gpu_evicted),  # their weights load again on next use
            "cleanup_failed_slots": sorted(self._drop_failed),
            "failed_load_cleanup_pending": slab_lifetime.cleanup_pending(),
            "retained_failed_load_slabs": slab_lifetime.retained_count(),
            "retained_failed_load_resources": slab_lifetime.retained_resource_count(),
        }
