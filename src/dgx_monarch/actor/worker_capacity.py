"""Return per-rank capacity rows for the driver's load agreement.

The ``worker.capacity_quote`` endpoint delegates here without taking the GPU
lock, touching CUDA, or mutating the store. Read ComfyUI's pinned-staging flag
once and pass it to the ComfyUI-free ``capacity_quote.price``.

Ordinary probes return rows even on refusal. A lost dual bake proof
invalidates the entire quote before a no-claim can admit the load.
"""
from __future__ import annotations

import os
import socket
from dataclasses import replace
from typing import Any

from .. import capacity_classic_bake, capacity_fit, dual_bake_prequote, sigma_price
from ..log import get_logger
from ..lora_file_sizes import QuoteFiles
from ..transfer_utils import failure_summary
from . import actor_footprint, capacity_quote, dm_cfg2_residency, in_place_fallback, resident_ledger, store_fsdp
from .capacity_quote import RankPrice
from .quote_reader import ReaderArtifactBindingError, Readers, _held_base, final_confirmation, take_confirmation
from .stack_read import price as price_stack_read

log = get_logger(__name__)

_NOT_SET_UP = "this rank has not completed setup"


def _host() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return "this host"


def _no_claim(slot: str, reason: str) -> RankPrice:
    return RankPrice(
        verdict=capacity_quote.VERDICT_NO_CLAIM,
        rung="", reason=reason, slot=slot or capacity_quote.SLOT_COND)


def _slot_of(spec: Any) -> str:
    slot = spec.get("slot") if isinstance(spec, dict) else None
    return slot if slot in capacity_quote.SLOTS else capacity_quote.SLOT_COND


def _charged_bytes(row: RankPrice, spec: Any = None) -> int:
    """What this slot takes out of the rank's budget for the next one.

    A reuse places nothing. Otherwise the slot spends the ``required_bytes`` of
    the block its own verdict was taken on, or the file's bytes when that block
    carries no price. The row picks the block: a slab row charged the stock
    block would also spend the stock placement peak above the file
    (``capacity_fit.STOCK_PLACEMENT_RATIO`` times the file), which a slab
    load never reaches, and refuse the next slot for it.

    A row that priced nothing carries no bytes either, so the spec's own file
    is read: a slot this rank could not price still fills the box, and charging
    it nothing admits a second checkpoint against the first one's memory.
    """
    if row.would_load == capacity_quote.WOULD_LOAD_REUSE:
        return 0
    block = row.slab_measured if row.use_slab else row.measured
    required = (block or {}).get("required_bytes")
    if isinstance(required, int):
        return required
    return int(row.checkpoint_bytes) or _spec_bytes(spec)


def _spec_bytes(spec: Any) -> int:
    """The size on disk of the checkpoint a spec names, or nothing."""
    from .model_store import resolve_model_path

    try:
        path = str(resolve_model_path("diffusion_models", str(spec["unet_name"])))
        return os.path.getsize(path) if os.path.exists(path) else 0
    except Exception:
        return 0


def _cast_bytes(spec: Any) -> int:
    """The least a load cast to another weight dtype holds, or nothing.

    A credit and a clear's gain must not exceed what the drop returns, so this
    takes the cast estimate's lower bound (``cast_resident_bytes(lower=True)``):
    every float tensor at the smaller of its stored and cast size, which never
    exceeds the file or the copy, and nothing where the header cannot be read.
    The price's own figure is the upper bound, which ComfyUI can undercut: it
    builds fp32 auxiliaries at the cast's width on a copying load.
    """
    from .. import capacity_fit
    from .model_store import _to_comfy_model_options, resolve_model_path

    try:
        dtype = _to_comfy_model_options(spec.get("options")).get("dtype")
        if dtype is None:
            return _spec_bytes(spec)
        path = str(resolve_model_path("diffusion_models", str(spec["unet_name"])))
        return capacity_fit.cast_resident_bytes(path, dtype, lower=True)
    except Exception:
        return 0


def loaded_copy_bytes(name: str, options: dict | None) -> int:
    """What a copy of ``name`` loaded with ``options`` holds: its cast (``_cast_bytes``) or about its file."""
    opts = dict(options or {})
    spec = {"unet_name": name, "options": opts}
    return _cast_bytes(spec) if opts.get("weight_dtype") else _spec_bytes(spec)


def _resident_bytes(worker: Any, stored: Any, name: str) -> int:
    """What a clear returns for this resident's GPU copy.

    An FSDP shard holds one rank's share, so it is credited nothing and the
    card counts the arena alone, which only ever withholds a card. Any other
    resident holds the figure its load recorded (``StoredModel.resident_bytes``,
    ``loaded_copy_bytes`` at the load): the file now at its name may since have
    been replaced by another size, and the drop returns what was loaded.
    """
    if getattr(stored, "fsdp_checkpoint_pin", None) is not None:
        return 0
    try:
        if store_fsdp.active(worker):
            return 0
        base_key: tuple[Any, ...] = tuple(getattr(stored, "base_key", ()) or ())
        options = dict(base_key[1]) if len(base_key) > 1 else {}
    except Exception:
        return 0
    recorded = getattr(stored, "resident_bytes", None)  # None: no load recorded one, so read the file
    return recorded if isinstance(recorded, int) else loaded_copy_bytes(name, options)


def _backup_bytes(worker: Any, store: Any, stored: Any, slot: str) -> int:
    """The host bytes of ComfyUI's backup of this slot's held stack, or 0.

    ComfyUI keeps each weight a stack patches, as it was, on the host
    (``ModelPatcher.patch_weight_to_device``); every clone of the base shares that
    dict, and an in-place change puts those weights back from it and places again
    only what it lacks: 3.8 MiB of the BF16 Wan-Animate 2 base for its distill LoRA,
    whose 1261 patched weights the headers put at 32,785,804,928 bytes, the file.
    The sum of the tensors' bytes is a lower bound of the memory they hold. It is
    reported only for the state that was measured: classic mode, a stock, uncast,
    full-precision resident placed whole on the GPU, the other slot empty (the
    gates ``store_bake.copies_off_the_gpu`` reads), and a held stack whose every
    patched weight the backup holds. Anything else, or a read that races the
    store, is 0, which credits nothing.
    """
    from . import store_bake, store_residency
    from .store_detect import _is_quantized_kind

    try:
        base, active = stored.base_patcher, stored.active_patcher
        backup, patches, model = base.backup, active.patches, base.model
        other = store.uncond if slot == capacity_quote.SLOT_COND else store.current
        base_key = tuple(stored.base_key or ())
        if (store.lora_low_rss or other is not None or not stored.lora_sig
                or not isinstance(backup, dict) or not isinstance(patches, dict) or not patches
                or store_residency.describe(stored)["residency"] != "stock"
                or getattr(base, "_dgxm_fsdp", False) or store_fsdp.active(worker)
                or (len(base_key) > 1 and dict(base_key[1]).get("weight_dtype"))
                or _is_quantized_kind(stored.quant_kind) or getattr(model, "model_lowvram", False)
                or store_bake._placed_bytes(model) <= 0 or not set(patches) <= set(backup)):
            return 0
        total = 0
        for entry in list(backup.values()):
            weight: Any = getattr(entry, "weight", None)
            if getattr(getattr(weight, "device", None), "type", None) == "cpu":
                total += int(weight.numel()) * int(weight.element_size())
        return total
    except Exception:
        return 0


def _resident_facts(worker: Any, store: Any, keys: dict[str, str | None] | None = None,
                    backups: dict[str, int] | None = None,
                    partials: dict[str, bool] | None = None,
                    drops: dict[str, bool] | None = None) -> dict[str, Any]:
    """What a clear of this actor would return, for the old-model card.

    The name comes from the store itself, never parsed back out of the
    snapshot's repr; the size is the GPU copy the resident holds
    (``_resident_bytes``). The driver decides which residency's bytes a clear
    returns (``old_model.rank_gain``), so every held slot is reported. ``keys``
    receives the request key of each resident read, in the snapshot's form, so
    the caller can bind these figures to the snapshot it prices against;
    ``backups`` receives each slot's ``_backup_bytes`` in the same pass, and
    ``partials`` whether ComfyUI holds the slot's model only partly, and
    ``drops`` whether the slot's drop would copy nothing to the host
    (``resident_ledger.drop_copies_nothing``, the store's own answer).
    """
    names: dict[str, str | None] = {}
    sizes: dict[str, int] = {}
    beside = False  # whether a clear gives back a resident's copy too, so that a small arena can decide
    for slot, attr, peer in ((capacity_quote.SLOT_COND, "current", "uncond"),
                             (capacity_quote.SLOT_UNCOND, "uncond", "current")):
        stored = getattr(store, attr, None)
        if keys is not None:
            key = getattr(stored, "request_key", None)
            keys[slot] = None if key is None else repr(key)
        base_key = getattr(stored, "base_key", ()) or ()
        name = str(base_key[0]) if base_key else None
        names[slot] = name
        sizes[slot] = _resident_bytes(worker, stored, name) if name else 0
        beside = beside or (sizes[slot] > 0 and getattr(stored, "slab", None) is None)
        if backups is not None:
            backups[slot] = _backup_bytes(worker, store, stored, slot) if name else 0
        if partials is not None:
            # Detaching a partial model can copy weights to the host before
            # freeing them. Release this reference before sizing the next slot.
            model = getattr(getattr(stored, "base_patcher", None), "model", None)
            partials[slot] = bool(name) and bool(getattr(model, "model_lowvram", False))
            del model
        if drops is not None:
            drops[slot] = bool(name) and resident_ledger.drop_copies_nothing(stored, getattr(store, peer, None))
        del stored
    return {"resident_names": names, "resident_bytes": sizes,
            "arena_bytes": actor_footprint.arena_bytes() if beside else actor_footprint.arena_alone_bytes()}


def _with_resident_bytes(snapshot: Any, facts: dict[str, Any], keys: dict[str, str | None],
                         backups: dict[str, int] | None = None,
                         partials: dict[str, bool] | None = None,
                         drops: dict[str, bool] | None = None) -> dict:
    """The store snapshot with each held slot's GPU copy and name beside its residency.

    The swap credit reads them (``capacity_lora_bake.credit_stock_swap``): a load
    that replaces a stock resident is priced after the store drops that copy,
    and its refusal names the model dropped. The LoRA credit also reads the
    slot's backup (``capacity_lora_bake.held_backup_credit``). This endpoint runs
    outside the GPU lock, so a slot can change between the facts and the
    snapshot. A slot whose snapshot entry does not carry the request key the
    facts were read from gets none of them, and its facts are cleared too: no
    credit and no old-model figures for a model the snapshot does not describe.
    """
    out = dict(snapshot) if isinstance(snapshot, dict) else {}
    for slot in capacity_quote.SLOTS:
        entry = out.get(slot)
        if not isinstance(entry, dict) or keys.get(slot) is None or keys[slot] != entry.get("request_key"):
            facts["resident_bytes"][slot], facts["resident_names"][slot] = 0, None
            continue
        out[slot] = {**entry, "resident_bytes": int(facts["resident_bytes"].get(slot) or 0),
                     "resident_name": facts["resident_names"].get(slot) or "",
                     "backup_bytes": int((backups or {}).get(slot) or 0),
                     "resident_partial": bool((partials or {}).get(slot)),
                     "drop_copy_free": bool((drops or {}).get(slot))}
    return out


def _request_key(snapshot: dict, slot: str, spec: dict, unet_name: str) -> str:
    """The key ``ModelStore.ensure`` would build for this request.

    ``ensure`` reuses on the whole key and takes the quant kind from the
    resident whenever the name and the options match, so the slot supplies that
    term and no header is read here. A slot holding nothing needs no key, and a
    stack this helper cannot sign states none, which reads as a swap.
    """
    held = snapshot.get(slot)
    if not isinstance(held, dict):
        return ""
    from .model_store import lora_signature, normalize_options

    try:
        return repr((unet_name, normalize_options(spec.get("options")),
                     lora_signature(spec.get("loras")), held.get("quant")))
    except Exception:
        return ""


def _reserve_bytes(worker: Any) -> int:
    """The operator's own co-residency headroom, in bytes.

    ``driver_footprint`` already charges it, so a worker wall that ignores it
    admits on the rank what the driver refuses on the head. Unreadable reads
    as nothing rather than raising: this rank still owes an answer.
    """
    try:
        reserve = float(getattr(worker, "uma_reserve_gb", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0
    return max(int(reserve * (1 << 30)), 0)


def _classic_bake_probe(worker: Any, store: Any, stored: Any, spec: dict, held: bool,
                        in_place_bake_proven: bool | str, *, other_held: bool = False, covered: bool = False,
                        charged: int = 0, files: QuoteFiles | None = None) -> Any:
    """The stock probe for a stack that bakes ComfyUI's classic way in a fresh load; else ``None``.

    Use the store's route and the render's permission to compare a fresh
    bake with its in-place alternative after earlier slots' charges.
    A hot swap that keeps the base needs neither. Both comparisons share
    this slot's file sizes with the read check and a possible clear.
    """
    loras = spec.get("loras")
    if not loras or store_fsdp.active(worker):
        return None
    args = in_place_fallback.route(store, stored, held, in_place_bake_proven)
    if args is None or not in_place_fallback.loads_fresh(stored, held, other_held, covered):
        return None
    return capacity_classic_bake.probe(loras, files or capacity_quote.default_resolve_lora_path,
                                      charged=charged, **args)


def _price(worker: Any, store: Any, spec: dict, *, snapshot: dict,
           pinned_staging: bool | None, rescue_consent: dict | None,
           charged: int, in_place_bake_proven: bool = False,
           other_loads_first: bool = False, more_slots: bool = False, readers: Readers | None = None) -> RankPrice:
    from .model_store import (
        SLAB_VOUCHED_FAMILIES,
        _slab_capable_path,
        _to_comfy_model_options,
        memoized_family,
        resolve_model_path,
    )

    observation = Readers(store) if readers is None else readers
    slot = _slot_of(spec)
    unet_name = str(spec.get("unet_name") or "")
    options = spec.get("options")
    path = str(resolve_model_path("diffusion_models", unet_name))
    with observation.file_reader(store, slot) as reader:
        # A vouched stock discovery retries this checkpoint on slab, overriding the memo.
        base_key = getattr(reader, "base_key", ()) or ()
        retry = bool(getattr(reader, "slab_auto_retry", False) and base_key and base_key[0] == unet_name)
        request_key = _request_key(snapshot, slot, spec, unet_name)
        # A prior load in this pair will occupy the peer even if it is empty now.
        other_held = (store.current if slot == capacity_quote.SLOT_UNCOND else store.uncond) is not None
        other_held = other_held or other_loads_first
        held, set_aside = _held_base(reader, spec, unet_name, path)
        if held and observation.requires_fresh(store, slot, spec):
            held, set_aside = False, True
        # A changed stack file prevents reuse even on the same request key.
        covered = held and in_place_fallback.backup_covers(
            reader, path, spec.get("loras"), capacity_quote.default_resolve_lora_path)
        # A slot ensure sets aside is never offered the in-place bake.
        bake_allowed = in_place_bake_proven and (in_place_fallback.SET_ASIDE if set_aside else True)
        stack_moved = held and in_place_fallback.stack_files_moved(
            reader, spec.get("loras"), capacity_quote.default_resolve_lora_path)
    del reader
    files = QuoteFiles(capacity_quote.default_resolve_lora_path)
    row = capacity_quote.price(
        path=path,
        unet_name=unet_name,
        model_options=_to_comfy_model_options(options),
        slab_weights=store.slab_weights,
        slab_capable_path=_slab_capable_path(path),
        lora_low_rss=store.lora_low_rss,
        reserve_bytes=_reserve_bytes(worker),
        fsdp_launch=store_fsdp.active(worker),
        blocked_reason=store.slab_blocked_reason,
        world=getattr(worker, "world", None),
        authoritative_slab_retry=retry,
        memoized_family=memoized_family,
        vouched_families=SLAB_VOUCHED_FAMILIES,
        rescue_consent=rescue_consent,
        family_override=getattr(store, "family_override", None),
        node_options=options,
        lora_stack=spec.get("loras"),
        resolve_lora_path=files,
        fit_probe=_classic_bake_probe(worker, store, observation.reacquire(store, slot), spec, held, bake_allowed,
                                      other_held=other_held, covered=covered, charged=charged, files=files),
        slot=slot,
        pinned_staging=pinned_staging,
        # A slot ``ensure`` will not reuse for this request (baked in place with no permission, or
        # a file changed on disk) is priced as a load.
        store_snapshot=in_place_fallback.quote_snapshot(
            store, observation.reacquire(store, slot), snapshot, slot, in_place_bake_proven, set_aside,
            stack_moved, covered),
        budget_bytes_already_charged=charged,
        request_key=request_key,
    )
    if held and not retry and not store.lora_low_rss and not store_fsdp.active(worker):
        row = price_stack_read(row, observation.reacquire(store, slot), spec.get("loras"), files)
    row = _with_cleared_price(row, worker, store, spec, path, _to_comfy_model_options(options),
                              in_place_bake_proven, files, more_slots)
    if readers is None:
        observation.confirm(worker)
    return row


def _with_cleared_price(row: RankPrice, worker: Any, store: Any, spec: dict, path: str,
                        model_options: dict, in_place_bake_proven: bool, files: QuoteFiles, more_slots: bool) -> RankPrice:
    """Price a fresh load for the clear card. An earlier slot can change the room left for a later one."""
    loras = spec.get("loras")
    if not loras or row.use_slab or store_fsdp.active(worker):
        return row
    if row.rung == capacity_quote.RUNG_COMFY_MANAGED:  # store_fsdp.ensure refuses this stack even after a reset.
        return replace(row, measured={**(row.measured or {}), "clear_blocked": True})
    if (not more_slots and row.verdict == capacity_quote.VERDICT_FITS) or not row.priced or not row.measured:
        return row
    args = in_place_fallback.route(store, None, False, in_place_bake_proven)
    if args is None:
        return row
    try:
        fit = capacity_fit.stock_load_fit(path, model_options)
        if (fit.applies is not True or type(fit.size_bytes) is not int or fit.size_bytes != row.checkpoint_bytes
                or type(fit.cast_bytes) is not int or fit.cast_bytes != row.measured.get("cast_bytes", 0)):
            raise ValueError("stock load price unavailable or checkpoint changed")
        cleared, classic = capacity_classic_bake.cleared_prices(
            fit, path, loras, files, in_place=args["in_place"],
            comfy_reserve_bytes=args["comfy_reserve_bytes"])
    except Exception as exc:
        log.warning("capacity quote could not price a cleared box (%s)", failure_summary(exc))
        return replace(row, measured={**row.measured, "clear_blocked": True})
    measured = {**row.measured, "cleared_required_bytes": cleared, "cleared_stack_bytes": sum(files.sizes.values())}
    measured["cleared_classic_bytes"] = classic
    return replace(row, measured=measured)


def _pinned_staging() -> bool | None:
    """ComfyUI's pinned-staging flag, or None when it cannot be read."""
    try:
        from . import comfy_dynamic

        return bool(comfy_dynamic.pinned_staging_active())
    except Exception as exc:
        log.warning("capacity quote could not read ComfyUI's pinned-staging flag (%s)",
                    failure_summary(exc))
        return None


def quote(worker: Any, request: Any) -> dict:
    with final_confirmation(_quote) as (price, confirm):
        if isinstance(request, dict) and dual_bake_prequote.BINDING in request:
            return dual_bake_prequote.worker_quote(worker, request, price, before_exit=confirm)
        try:
            if isinstance(request, dict) and "sigma" in request:
                reply = sigma_price.worker_quote(worker, request, price)
            else:
                reply = price(worker, request)
            confirm()
            return reply
        except ReaderArtifactBindingError:
            # The driver refuses a missing price. A no-claim row would admit it.
            return {"host": _host(), "rank": getattr(worker, "rank", None), "world": getattr(worker, "world", None),
                    "setup": getattr(worker, "_setup_key", None) is not None, "quotes": []}


def _quote(worker: Any, request: Any) -> dict:
    """One snapshot and running budget in load order, so two separate fits cannot overbook a pair."""
    checks = take_confirmation()
    permission = isinstance(request, dict) and dual_bake_prequote.quoted_permission(request)
    specs = request.get("specs") if isinstance(request, dict) else None
    specs = [spec for spec in specs if isinstance(spec, dict)] if isinstance(specs, list) else []
    rows: list[dict[str, Any]] = []
    envelope: dict[str, Any] = {
        "host": _host(),
        "rank": getattr(worker, "rank", None),
        "world": getattr(worker, "world", None),
        "setup": getattr(worker, "_setup_key", None) is not None,
        "quotes": rows,
    }
    store = getattr(worker, "store", None)
    if not envelope["setup"] or store is None:
        rows.extend(_no_claim(_slot_of(spec), _NOT_SET_UP).to_row()
                    for spec in specs or [{}])
        return envelope
    consent = request.get("rescue_consent") if isinstance(request, dict) else None
    keys: dict[str, str | None] = {}
    backups: dict[str, int] = {}
    partials: dict[str, bool] = {}
    drops: dict[str, bool] = {}
    readers = Readers(store)
    facts = _resident_facts(worker, store, keys, backups, partials, drops)
    snapshot = _with_resident_bytes(store.snapshot(), facts, keys, backups, partials, drops)
    pinned = _pinned_staging()
    charged = 0
    earlier: set[str] = set()  # the slots this request loads before the one being priced
    priced_specs = dm_cfg2_residency.priced_specs(worker, specs, _slot_of)
    for index, spec in enumerate(priced_specs):
        try:
            row = _price(worker, store, spec, snapshot=snapshot, readers=readers,
                         pinned_staging=pinned,
                         rescue_consent=consent if isinstance(consent, dict) else None,
                         charged=charged,
                         in_place_bake_proven=permission,
                         other_loads_first=bool(earlier - {_slot_of(spec)}), more_slots=index + 1 < len(priced_specs))
        except ReaderArtifactBindingError:
            raise
        except Exception as exc:
            if isinstance(request, dict) and dual_bake_prequote.BINDING in request:
                raise  # A sealed operation requires both prices. Never convert a lost proof to no-claim.
            log.warning("capacity quote made no claim for slot %s (%s)",
                        _slot_of(spec), failure_summary(exc))
            row = _no_claim(_slot_of(spec), failure_summary(exc))
        earlier.add(_slot_of(spec))
        charged += _charged_bytes(row, spec)
        # ``shmem_bytes`` is the ladder's own read and is not touched here: one
        # /proc/meminfo parser, and one read per row.
        rows.append(replace(
            row,
            retained_failed_load_slabs=int(
                snapshot.get("retained_failed_load_slabs", 0) or 0),
            failed_load_cleanup_pending=bool(
                snapshot.get("failed_load_cleanup_pending", False)),
            **facts,
        ).to_row())
    readers.finish(worker, backups, _backup_bytes, checks)
    return envelope


async def quote_off_loop(worker: Any, request: Any) -> dict:
    """``quote`` on the I/O thread; a stalled thread answers no rows and what held it, which the driver
    refuses class C as a rank that could not answer (a no-claim row would admit the load beside a stuck box)."""
    from . import worker_io

    try:
        return await dual_bake_prequote.submit_quote(worker, request, quote)
    except worker_io.IoThreadStalled as exc:
        log.warning("capacity quote could not answer: %s", exc)
        return {"host": _host(), "rank": getattr(worker, "rank", None), "world": getattr(worker, "world", None),
                "setup": getattr(worker, "_setup_key", None) is not None, "quotes": [],
                "stalled": {"held_by": exc.held_by, "held_s": round(float(exc.held_s), 1), "read": exc.read}}
