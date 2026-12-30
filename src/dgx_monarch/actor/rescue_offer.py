"""Build capacity rescue descriptors shared by pricing and load decisions.

``store_residency`` raises the offer; ``capacity_quote`` returns it as data.
Both use the same descriptor and blocker pair, and the descriptor's machine
field carries the local hostname; no sentence a user reads prints it.

The driver compares no descriptor with another rank's. The leanest rank's goes
to the card whole (``capacity_agreement._offer_rescue``), and a Yes is checked
against the driver's own file. ``file_identity`` names a file on one disk, and
``consent_id`` is made from it, so two boxes never give the same ones;
``measured`` and ``human_reason`` describe one rank too.
This module calls no torch or ComfyUI code and reads no GPU state.
"""
from __future__ import annotations

import socket
from collections.abc import Callable

from .. import capacity_fit, consent_descriptor
from ..capacity_fit import SlabFit, StockFit
from ..consent_descriptor import ConsentDescriptor
from ..consent_kinds import KIND_SPECS
from ..log import get_logger
from ..old_model import display_name
from ..transfer_utils import failure_summary, safe_call
from . import slab_posture, store_slab_admit

log = get_logger(__name__)

_RESCUE_SPEC = KIND_SPECS[consent_descriptor.KIND_RESCUE_SLAB]
_PANEL_ACTION = _RESCUE_SPEC.primary_label

_GENERIC_OPTIONS = (
    "use a pruned or quantized artifact, or free unified memory on this host"
)

# A cast under slab: the cast copy sits beside the file in the slab's annex, so
# slab saves nothing, and the slab probe does not price that copy. The stock
# rungs name it as a blocker; explicit slab refuses with the sentence below,
# which the fleet card prints whole (under capacity_agreement's 320 characters).
DISCRETE_WHY = ("slab residency needs unified memory, and this GPU is discrete, so its weights "
                "load on the GPU's own memory whatever slab_weights says")
_CAST_WHY = ("a slab load under a cast keeps the cast copy beside the file, so slab "
             "residency would not save memory")
_CAST_OPTIONS = ("set the loader's weight_dtype to default where the cast makes the copy "
                 "larger than the file, or " + _GENERIC_OPTIONS)
CAST_SLAB_REFUSAL = (
    "slab_weights=on cannot load a checkpoint the loader casts to another weight dtype: "
    "the cast copy sits beside the file in a second arena the slab price does not "
    "measure, so the load cannot be priced and saves nothing. What would fit: set "
    "slab_weights to off, or the loader's weight_dtype to default")

# What blocks a slab for this render, beside the setting itself, each as (why, what a slab needs).
_NOT_SAFETENSORS = ("the checkpoint is not a .safetensors or .sft file, which the zero-copy slab loader requires",
                    "the checkpoint as a .safetensors file")
_COMPILED = ("compile_dit is on, this model is not known to be a family that compile leaves eager, and compiled "
             "fp8 GEMM templates reject slab-resident weights", "compile_dit off for this render")
_LORA_OFF = ("lora_low_rss is off, and slab residency requires it (baked mode keeps comfy's full weight backup, "
             "which would cost another copy)", "lora_low_rss on")
_DTYPE_WHY = "the checkpoint stores a dtype that the zero-copy slab loader cannot wrap"
# What the person does to get it. Read-only after import.
_NEED_REMEDY = {_NOT_SAFETENSORS[1]: "convert or re-stage the checkpoint as safetensors",
                _COMPILED[1]: "turn compile_dit off for this render",
                _LORA_OFF[1]: "turn lora_low_rss on"}
_SLAB_ON = "clear the quarantine with an identity ceremony, or set slab_weights=on when the combination is not quarantined"
# A slab that is off for another reason than its own setting (worker_env.slab_mode_reason).
# Read-only after import.
_REASON_REMEDY = {slab_posture.FSDP_REASON: "run this shape without FSDP",
                  slab_posture.LORA_OFF_REASON: _NEED_REMEDY[_LORA_OFF[1]]}

# The clause a cold box's rescue card carries, set only where the memo was
# read and came back empty. It goes in ``reason`` rather than a seventeenth
# wire field, which every reader of a quote row would have to learn.
COLD_MEMO_CLAUSE = (
    "This host has no record of loading this file, so residency could not be "
    "resolved from the family memo here; another rank that has loaded it may "
    "resolve differently."
)


def host_name() -> str:
    """This box's own name, for machine fields only.

    No rank composes a sentence about a peer, and none names its own host in
    one either: a wall says "here" and the driver names the box (worker_box.py).
    """
    try:
        return socket.gethostname()
    except OSError:
        return "this host"


def memo_context(unet_name: str, node_options: dict | None,
                 lora_stack: list | None) -> dict[str, str]:
    """Build the narrow residency context used by driver consent memos.

    The worker knows which request hit the capacity wall. Matching the loader's
    key format lets the driver find the grant without inferring request details
    from prose. Trust context must stay out of it.
    """
    from ..gate_ledger import combo_key

    options = dict(node_options or {})
    loras = [str(entry.get("name", "")) for entry in (lora_stack or [])
             if isinstance(entry, dict)]
    return {
        "combo_key": combo_key(unet_name, options, loras),
        "weight_dtype": str(options.get("weight_dtype", "default")),
    }


def rescue_blocker(
    *,
    slab_capable_path: bool,
    lora_low_rss: bool,
    fsdp_launch: bool,
    compile_dit: bool,
    explicit_stock: bool,
    blocked_reason: str,
    slab_fit: SlabFit | None = None,
    discrete: bool = False,
) -> tuple[str, str] | None:
    """Return the slab blocker and a fitting alternative, or ``None``.

    A file no slab can wrap comes first: no setting changes that. Then the
    explicit stock, because identity quarantine disables both residency levers
    and a stale consent must not override that stronger decision or suggest
    re-enabling a quarantined lever. Every further cause is named with it, so
    that clearing one does not lead into the next. Capacity is checked last,
    after every policy answer: a rescue no policy allows is refused for that
    reason and not for a price nobody would have paid.
    """
    skipped = slab_fit.skipped_reason if slab_fit is not None else ""
    cast = skipped == capacity_fit.SKIP_SLAB_DTYPE_CAST
    if explicit_stock and discrete:
        # No setting turns slab residency on here (slab_posture.without_slab), so none is named.
        return (DISCRETE_WHY, "use a pruned or quantized artifact, or a GPU with more memory")
    if skipped == capacity_fit.SKIP_SLAB_UNSUPPORTED_DTYPE:
        return (_DTYPE_WHY, _GENERIC_OPTIONS)
    causes = [cause for cause, holds in ((_NOT_SAFETENSORS, not slab_capable_path), (_COMPILED, compile_dit)) if holds]
    if explicit_stock:
        why = blocked_reason or ("slab residency is off for this render: the Init node's slab_weights=off "
                                 "or an identity-gate quarantine turned it off")
        if cast:
            # Never name slab_weights=on for a cast: the slab would not help.
            return (f"{why}, and {_CAST_WHY}", _CAST_OPTIONS)
        # lora_low_rss is not named beside a slab that is off: the driver turns both off
        # with one hand and says so itself (nodes/refusal_lead.py).
        return _named(why, _REASON_REMEDY.get(why, _SLAB_ON), causes)
    if cast:
        return (f"the loader casts this checkpoint's weight dtype, and {_CAST_WHY}", _CAST_OPTIONS)
    if fsdp_launch:
        return ("FSDP is active and reshards weights into DTensors, so a slab would be "
                "an unused extra copy",
                "run this shape without FSDP, or " + _GENERIC_OPTIONS)
    causes += [] if lora_low_rss else [_LORA_OFF]
    if causes:
        (why, needed), *more = causes
        return _named(why, _NEED_REMEDY[needed], more)
    if slab_fit is not None and slab_fit.applies and not slab_fit.fits:
        return store_slab_admit.rescue_blocker(slab_fit)
    return None


def _named(why: str, remedy: str, more: list[tuple[str, str]]) -> tuple[str, str]:
    """One cause with its remedy, and after both what the causes beside it ask for.

    The first cause and remedy stay whole and in front: the driver finds its own
    words for a slab that it turned off by them (nodes/refusal_lead.py).
    """
    also = "".join(f". Also, {cause}" for cause, _needed in more)
    needs = " and ".join(needed for _cause, needed in more)
    return why + also, f"{remedy}, or {_GENERIC_OPTIONS}" + (f". Slab residency also needs {needs}" if needs else "")


def _stock_words(fit: StockFit) -> str:
    """What the card's stock price charges. A swap credit names the model the
    Worker drops first; an in-place LoRA change keeps the hot-swap words."""
    if fit.dropped and fit.credit_bytes > 0:
        return (f"{capacity_fit.stock_terms(fit.size_gib)}, after the Worker drops "
                f"{display_name(fit.dropped)}, which frees at least "
                f"{capacity_fit.gib(fit.credit_bytes)} GiB,")
    return capacity_fit.stock_terms(fit.size_gib, fit.credit_bytes, fit.backup_bytes, fit.stack_bytes)


def build_descriptor(
    *,
    unet_name: str,
    path: str,
    fit: StockFit,
    model_options: dict,
    file_identity: Callable[[str], str],
    family_hint: str | None,
    node_options: dict | None = None,
    lora_stack: list | None = None,
    context: Callable[..., dict[str, str]] = memo_context,
    host: Callable[[], str] = host_name,
) -> ConsentDescriptor:
    """The rescue offer's machine half, for this box's copy of the file.

    ``context`` makes the key that the driver's consent memos are looked up by, and
    ``host`` reads this box's name; a caller can pass its own of either.
    """
    # Preserve the ComfyUI-relative subpath for driver resolution without
    # exposing a host path.
    name = unet_name
    try:
        identity = file_identity(path)
    except OSError:
        identity = ""
    loras = [str(entry.get("name", "")) for entry in (lora_stack or [])
             if isinstance(entry, dict) and str(entry.get("name", ""))]
    dtype = model_options.get("weight_dtype") or model_options.get("dtype")
    fingerprint = consent_descriptor.memo_context_fingerprint(
        unet_name=name, weight_dtype=None if dtype is None else str(dtype), lora_names=loras)
    kind = consent_descriptor.KIND_RESCUE_SLAB
    measured = dict(fit.measured())
    measured["host"] = host()
    try:
        narrow = context(name, node_options, lora_stack)
    except Exception as exc:  # An unkeyed card still communicates the refusal.
        safe_call(log.warning, "consent memo context could not be computed for %s (%s)", name, failure_summary(exc))
        narrow = {}
    return ConsentDescriptor(
        version=consent_descriptor.CONSENT_DESCRIPTOR_VERSION,
        kind=kind,
        consent_id=consent_descriptor.consent_id(kind, identity, fingerprint),
        unet_name=name,
        memo_context=narrow,
        lora_names=loras,
        file_identity=identity or "unreadable",
        context_fingerprint=fingerprint,
        family_hint=family_hint,
        measured=measured,
        human_reason=(
            f"{name} needs {fit.required_gib} GiB of unified memory under stock residency "
            f"{_stock_words(fit)} and only "
            f"{capacity_fit.gib(max(fit.avail_bytes or 0, 0))} GiB is available. Zero-copy slab residency fits it. Image "
            "identity on the slab path is not proven for this family yet, so this load is "
            "availability-only evidence, never an accuracy verdict."
        ),
        evidence=consent_descriptor.EVIDENCE_BYTE_VERIFIED,
        panel_action=_PANEL_ACTION,
        env_fallback=consent_descriptor.ENV_SLAB_RESCUE,
    )
