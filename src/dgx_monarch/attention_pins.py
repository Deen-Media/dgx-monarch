"""Attention kernels a model pins per module: detection, the render record, the waiver.

ComfyUI lets a model file pin an attention kernel for each attention module.
Its ``comfy_attention`` child (a ``ComfyAttention``) reads a uint8 JSON tensor
at ``<module>.comfy_attention.config`` when the checkpoint loads, keeps the JSON
in ``config`` and binds the kernel in ``function``, or leaves ``function`` None
when that kernel is unknown or cannot run on this device. A LoRA can carry the
same key: ComfyUI's patcher stages a new ``ComfyAttention`` as an object patch
at ``diffusion_model.<module>.comfy_attention``, which ``patch_model`` puts in
place before a render. ``wrap_attn`` runs ``function`` unless the call carries
an ``optimized_attention_override``.

Under sequence parallelism no attention call runs a pin (docs/ADAPTERS.md).
Every topology without it (single, cfg2, dp2, cfg2+fsdp and dp2+fsdp) keeps
every stock call, so a pin runs as it does on one GPU, except where the FSDP
shard build cleared it (``note_injected``). This module finds the pins, says in
the render record which it kept, and refuses a render whose pin would run an
approximate kernel until the operator grants the class-K Sol-Attn waiver
(docs/TROUBLESHOOTING.md #117). One case asks nothing: in a world of one GPU,
the checkpoint's own header pins, unchanged (``attention_pins_source``), run as
stock runs them. The record reads the pins from the load and the topology; it
does not count attention calls.

Cost: one ``named_modules`` walk per fresh load (``scan_loaded``), cached on the
loaded model. Each render reads that cache and the patcher's object patches, a
dict of a few entries; nothing runs per step.

Standard library only at import, so the driver reads the record helpers
without loading torch. The record's fields and its one-line wording live in
``attention_pins_record``, re-exported here.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Final

from . import attention_pin_scope as _pin_scope
from .attention_pins_record import MODEL_KEY as MODEL_KEY
from .attention_pins_record import MODELS_FIELD as MODELS_FIELD
from .attention_pins_record import RECORD_FIELDS as RECORD_FIELDS
from .attention_pins_record import RESULT_KEY as RESULT_KEY
from .attention_pins_record import comfy_supports_spark as comfy_supports_spark
from .attention_pins_record import describe as describe
from .attention_pins_record import merge as merge

# The names ComfyUI gives the pin; canary seam 39 holds each against the tree.
PIN_MODULE: Final = "comfy_attention"
CONFIG_ATTR: Final = "config"
FUNCTION_ATTR: Final = "function"
# The kernels ComfyUI's ComfyAttention binds, by the function it binds.
KERNEL_FUNCTIONS: Final = {
    "attention_comfy_kitchen_int8": "comfy_kitchen_int8",
    "attention_comfy_kitchen_sol": "comfy_kitchen_sol",
}
# ComfyUI 834c9a9f (0.48.0) binds a third method through Sol's function, with
# this keyword: the share of key blocks it keeps (keep_percent / 100). An older
# ComfyUI ignores the method, as it ignores any method it does not know.
SPARK: Final = "comfy_kitchen_spark"
SPARK_KEYWORD: Final = "spark_topk_ratio"
KNOWN_KERNELS: Final = frozenset((*KERNEL_FUNCTIONS.values(), SPARK))
# Kernels known to compute exact attention. Every ComfyUI kernel is
# approximate by construction: comfy_kitchen_sol attends a routed subset of key
# blocks exactly and pools the rest, comfy_kitchen_spark attends only the top
# share of key blocks, and comfy_kitchen_int8 rounds q, k and v to signed 8-bit
# integers and the softmax weights to unsigned ones
# (comfy_kitchen/sage_attention.py, int8_attention). A kernel not listed here
# counts as approximate, so a new one cannot run unasked.
EXACT_KERNELS: frozenset[str] = frozenset()
# Approximate kernels no waiver may cover yet: Spark has no card, risk framing,
# rank agreement, stamp, or use evidence wired yet, so it refuses with no card.
UNWAIVABLE_KERNELS: Final = frozenset({SPARK})

# The cached load scan, set on the loaded model so every clone of its patcher
# reads the same one.
_SCAN_ATTR: Final = "_dgxm_attention_pin_scan"
# One guard for the pin route, under the Sol-Attn waiver kind. The refusal
# ledger reads it from this constant.
SOL_ATTN_PIN_GUARD = "sol_attn:checkpoint_pin"

DROPPED_SEQUENCE_PARALLEL: Final = "sequence parallelism"
DROPPED_FSDP: Final = "FSDP shard build"
DROPPED_UNBOUND: Final = "kernel unavailable on this host"

_KERNEL_RISK: Final = {
    "comfy_kitchen_sol": ("comfy_kitchen_sol attends a routed subset of key blocks exactly "
                          "and pools the rest, so it is not identity preserving"),
    "comfy_kitchen_int8": ("comfy_kitchen_int8 rounds q, k, v and the attention weights "
                           "to 8-bit integers"),
    SPARK: ("comfy_kitchen_spark attends only its kept share of key blocks and skips the "
            "rest, so it is not identity preserving"),
}


@dataclass(frozen=True, slots=True)
class BlockPin:
    """One attention module's pin: the kernel, its parameter, and whether it can run.

    ``tau`` is Sol's; ``keep`` is the percent of key blocks spark keeps.
    ``spark_ratio`` retains the exact unrounded ratio for authority scoping.
    """

    kernel: str
    tau: float | None = None
    bound: bool = False
    cleared: bool = False
    keep: float | None = None
    spark_ratio: float | None = field(default=None, compare=False)

    @property
    def label(self) -> str:
        if self.keep is not None:
            return f"{self.kernel} keep={self.keep:g}%"
        return self.kernel if self.tau is None else f"{self.kernel} tau={self.tau:g}"

    @property
    def scope_token(self) -> str:
        return _pin_scope.block_pin_scope(self)


def _tau(value: Any) -> float | None:
    """A kernel parameter as a finite float, or None for a value that is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _declared(config: Any) -> list[tuple[str, float | None, float | None]]:
    """Every kernel a config names with its tau and keep, in ComfyUI's order."""
    out: list[tuple[str, float | None, float | None]] = []
    for entry in config if isinstance(config, list) else [config]:
        method = entry.get("attention") if isinstance(entry, Mapping) else None
        if isinstance(method, str) and method:
            tau = _tau(entry.get("tau", 1.0)) if method == "comfy_kitchen_sol" else None
            keep = _tau(entry.get("keep_percent", 20.0)) if method == SPARK else None
            out.append((method, tau, keep))
    return out


def _comfy_binds_spark(module: Any) -> bool | None:
    """Whether the ComfyUI that built ``module`` knows spark, or None when unavailable."""
    import inspect
    import sys

    sol = getattr(sys.modules.get(type(module).__module__), "attention_comfy_kitchen_sol", None)
    if sol is None:
        return None
    try:
        return SPARK_KEYWORD in inspect.signature(sol).parameters
    except (TypeError, ValueError):
        return None


def block_pin(module: Any, *, _spark_check: Any = None, binds_spark: bool | None = None) -> BlockPin | None:
    """Read one ``comfy_attention`` module, or None when it pins nothing."""
    config = getattr(module, CONFIG_ATTR, None)
    if config is None:
        return None
    declared = _declared(config)
    function = getattr(module, FUNCTION_ATTR, None)
    if function is not None:
        target = getattr(function, "func", function)
        kernel = KERNEL_FUNCTIONS.get(getattr(target, "__name__", ""))
        if kernel is not None:
            keywords = getattr(function, "keywords", None)
            keywords = keywords if isinstance(keywords, Mapping) else {}
            if SPARK_KEYWORD in keywords:  # spark, bound through Sol's function
                ratio = _tau(keywords[SPARK_KEYWORD])
                keep = (None if ratio is None else
                        (r if (r := round(ratio * 100, 6)) / 100.0 == ratio else ratio * 100.0))
                return BlockPin(SPARK, bound=True, keep=keep, spark_ratio=ratio)
            return BlockPin(kernel, _tau(keywords.get("tau")), bound=True)
        name, tau, keep = (declared[0] if declared
                           else (getattr(target, "__name__", "unknown"), None, None))
        return BlockPin(name, tau, bound=True, keep=keep)
    for name, tau, keep in declared:
        if name not in KNOWN_KERNELS:
            continue
        if name == SPARK:
            known = (binds_spark if binds_spark is not None
                     else (_comfy_binds_spark(module) if _spark_check is None else _spark_check()))
            if known is False:
                continue
        return BlockPin(name, tau, bound=False, keep=keep)
    return None


def header_block_pin(config: Any, *, _spark_check: Any = None) -> BlockPin | None:
    """Predict one header pin against the installed ComfyUI's Spark support."""
    from .attention_pins_source import installed_comfy_binds_spark

    check = installed_comfy_binds_spark if _spark_check is None else _spark_check
    return block_pin(SimpleNamespace(config=config, function=None), _spark_check=check)


def scan(root: Any, prefix: str = "diffusion_model") -> dict[str, BlockPin]:
    """Walk ``root`` once and return every pinned ``comfy_attention`` by path."""
    walk = getattr(root, "named_modules", None)
    if walk is None:
        return {}
    pins: dict[str, BlockPin] = {}
    for name, module in walk(prefix=prefix):
        if name.rpartition(".")[2] == PIN_MODULE:
            pin = block_pin(module)
            if pin is not None:
                pins[name] = pin
    return pins


def scan_loaded(base_patcher: Any) -> dict[str, BlockPin]:
    """Cache the checkpoint's pins on a freshly loaded model, before injection.

    It runs before any LoRA is staged or baked, so it reads the checkpoint
    alone, and before the FSDP shard build, which can clear a pin.
    """
    model = getattr(base_patcher, "model", None)
    if model is None:
        return {}
    pins = scan(getattr(model, "diffusion_model", None))
    _cache(model, pins)
    return pins


def _cache(model: Any, pins: dict[str, BlockPin]) -> None:
    """Keep the scan on the model, which every clone of its patcher shares.

    A ComfyUI model is a torch module and takes the attribute; a stand-in
    that cannot is scanned again at each read instead.
    """
    try:
        setattr(model, _SCAN_ATTR, pins)
    except (AttributeError, TypeError):
        pass


def _resolve(model: Any, path: str) -> Any:
    """The module at a dotted path under ``model``, or None."""
    node = model
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node


def note_injected(base_patcher: Any) -> None:
    """Mark the pins injection cleared. Reads nothing when the checkpoint pins nothing.

    The FSDP shard build of a bf16 or fp16 checkpoint (``build_shards``)
    reloads the sharded weights through ``load_state_dict``, and
    ``ComfyAttention`` clears its config on every load whose state dict lacks
    the key, so those pins no longer run. An fp8 or int8 checkpoint takes the
    direct wrap, which reloads nothing, so its pins stay and run. This rereads
    each live config rather than assume either path.
    """
    model = getattr(base_patcher, "model", None)
    pins = getattr(model, _SCAN_ATTR, None) if model is not None else None
    if not pins:
        return
    for path, pin in list(pins.items()):
        if getattr(_resolve(model, path), CONFIG_ATTR, None) is None:
            pins[path] = replace(pin, cleared=True, bound=False)


def _checkpoint_pins(patcher: Any) -> dict[str, BlockPin]:
    """The load scan, or one walk now for a model loaded before it existed."""
    model = getattr(patcher, "model", None)
    if model is None:
        return {}
    pins = getattr(model, _SCAN_ATTR, None)
    if pins is None:
        pins = scan(getattr(model, "diffusion_model", None))
        # A live module may be a staged LoRA's; its backup is the checkpoint's.
        for path, original in (getattr(patcher, "object_patches_backup", None) or {}).items():
            if path.rpartition(".")[2] == PIN_MODULE:
                pins.pop(path, None)
                pin = block_pin(original)
                if pin is not None:
                    pins[path] = pin
        _cache(model, pins)
    return pins


def effective_pins(patcher: Any) -> dict[str, BlockPin]:
    """The pin of the module the forward runs at each pinned path (``forward_modules``).

    A LoRA object patch, the backup ComfyUI restores, or the live module, read
    as it is, so a stale module names its own kernel. Where the scan's pin no
    longer reads, a path that is gone keeps it (fails closed) and a pin the
    FSDP build cleared keeps it, so the record says why it dropped.
    """
    from .attention_pins_source import PATCH, forward_modules

    header = _checkpoint_pins(patcher)
    pins: dict[str, BlockPin] = {}
    for path, (source, module) in forward_modules(patcher, header).items():
        pin, want = (None if module is None else block_pin(module)), header.get(path)
        if pin is None and want is not None and source != PATCH and (module is None or want.cleared):
            pin = want
        if pin is not None:
            pins[path] = pin
    return pins


def _approximate(counts: Mapping[str, int]) -> dict[str, int]:
    return {label: count for label, count in counts.items()
            if label.split(" ", 1)[0] not in EXACT_KERNELS}


@dataclass(frozen=True, slots=True)
class PinSummary:
    """What one rank renders: pinned attention modules per kernel, and which run.

    ``live`` counts the pins nothing drops (no sequence parallelism, no FSDP
    clear), which run wherever ComfyUI bound the kernel. ``running`` is the
    part this host bound; the record counts an unbound pin as dropped.
    """

    kernels: dict[str, int]
    running: dict[str, int]
    dropped: dict[str, int]
    live: dict[str, int] | None = None
    # Every pin is the checkpoint's own, unchanged (attention_pins_source).
    checkpoint_only: bool = False
    live_pins: tuple[BlockPin, ...] = ()
    running_pins: tuple[BlockPin, ...] = ()

    @property
    def ran(self) -> bool:
        return not self.dropped

    @property
    def approximate_running(self) -> dict[str, int]:
        return _approximate(self.running)

    @property
    def approximate_live(self) -> dict[str, int]:
        return _approximate(self.running if self.live is None else self.live)

    def approximate_scope(self, *, alone: bool = False) -> str:
        """Exact unrounded canonical scope token for active approximate pins."""
        pins = self.running_pins if alone else (self.live_pins or self.running_pins)
        if pins:
            return _pin_scope.pins_scope(pins, exact_kernels=EXACT_KERNELS)
        counts = self.approximate_running if alone else self.approximate_live
        return "+".join(sorted(_pin_scope.scope_from_label(label) for label in counts))

    def public(self, model: str | None = None) -> dict[str, Any]:
        """The rank's record fields; ``model`` names its dual-model cfg2 slot."""
        fields = {"attention_pins": dict(self.kernels), "attention_pins_ran": self.ran,
                  "attention_pins_dropped": dict(self.dropped) or None}
        return fields if model is None else {**fields, MODEL_KEY: model}


def summarize(patchers: Iterable[Any], *, sequence_parallel: bool,
              checkpoint_only: bool | None = None) -> PinSummary | None:
    """Summarize the pins of the patchers this rank renders, or None when none pin.

    ``checkpoint_only`` None reads each patcher (``attention_pins_source``); a
    header-only prediction (benchmark/sweep/matrix.py) passes True.
    """
    from .attention_pins_source import checkpoint_only as own

    kernels: dict[str, int] = {}
    live: dict[str, int] = {}
    running: dict[str, int] = {}
    dropped: dict[str, int] = {}
    live_pins: list[BlockPin] = []
    running_pins: list[BlockPin] = []
    rendered = [patcher for patcher in patchers if patcher is not None]
    for patcher in rendered:
        for pin in effective_pins(patcher).values():
            kernels[pin.label] = kernels.get(pin.label, 0) + 1
            reason = (DROPPED_SEQUENCE_PARALLEL if sequence_parallel
                      else DROPPED_FSDP if pin.cleared else None)
            if reason is None:
                live[pin.label] = live.get(pin.label, 0) + 1
                live_pins.append(pin)
                reason = None if pin.bound else DROPPED_UNBOUND
            if reason is None:
                running[pin.label] = running.get(pin.label, 0) + 1
                running_pins.append(pin)
            else:
                dropped[reason] = dropped.get(reason, 0) + 1
    if not kernels:
        return None
    owned = all(own(patcher) for patcher in rendered) if checkpoint_only is None else checkpoint_only
    return PinSummary(kernels, running, dropped, live, owned, tuple(live_pins), tuple(running_pins))


def render_summary(worker: Any, patchers: Iterable[Any]) -> PinSummary | None:
    """This render's summary under the worker's topology."""
    topology = getattr(worker, "topology", {}) or {}
    sp = int(topology.get("ulysses", 1) or 1) * int(topology.get("ring", 1) or 1)
    return summarize(patchers, sequence_parallel=sp > 1)


def _modules(count: int) -> str:
    return f"{count} attention module{'s' if count != 1 else ''}"


def _phrase(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{label} on {_modules(count)}" for label, count in sorted(counts.items()))


def _source(pinned_by: str | None) -> str:
    return "the checkpoint" if not pinned_by else f"the unconditional checkpoint {pinned_by}"


def card_detail(counts: Mapping[str, int], topology_label: str,
                pinned_by: str | None = None) -> str:
    """The card's line: the pin, its module count, and what a sequence-parallel topology does."""
    return (f"pinned by {_source(pinned_by)} or a LoRA in its stack: {_phrase(counts)}"
            f", which runs on {topology_label}; a sequence-parallel topology drops the pin instead")


def _refuse_unwaivable(approximate: Mapping[str, int], topology_label: str, *,
                       alone: bool, pinned_by: str | None) -> None:
    """Refuse, with no card, a pinned kernel no waiver may cover yet (UNWAIVABLE_KERNELS)."""
    from .attention_pins_source import ALONE_SOURCE
    from .refusal import RefusalClass, refusal

    pinned = {name: count for name, count in approximate.items()
              if name.split(" ", 1)[0] in UNWAIVABLE_KERNELS}
    if not pinned:
        return
    risks = "; ".join(_KERNEL_RISK[name] for name in
                      sorted({name.split(" ", 1)[0] for name in pinned}))
    from .adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.KNOWN_WRONG,
        "this model pins an approximate kernel on its attention modules: "
        f"{_phrase(pinned)}, set by {_source(pinned_by)} or a LoRA in its stack through "
        f"ComfyUI's comfy_attention config. Topology {topology_label} runs no sequence "
        "parallelism, so ComfyUI would run it as it does on one GPU. "
        f"{ALONE_SOURCE if alone else ''}{risks}. This refusal cannot be waived yet, so "
        "no card is offered: comfy_kitchen_spark has no waiver card, risk framing, rank "
        "agreement, stamp or audit evidence wired yet. Pick a sequence-parallel topology "
        "such as uly2, where dgx-monarch drops the pin and the Init widget's kernel runs "
        "(exact under TORCH_FLASH), or render on one GPU with no LoRA that sets a pin, "
        "where the checkpoint's own pins run as stock runs them.",
        troubleshooting=117,
    ))


def assert_waived(summary: PinSummary | None, topology: Mapping[str, Any] | None, *,
                  family: str | None = None, alone: bool = False,
                  pinned_by: str | None = None, slot: str | None = None,
                  card_model: Mapping[str, Any] | None = None,
                  world: object = None) -> None:
    """Refuse an approximate pinned kernel unless an exact slot/kernel waiver covers it."""
    from . import accuracy_waiver
    from .adapters.base import UnsupportedModelError
    from .attention_pins_source import ALONE_SOURCE
    from .refusal import RefusalClass, refusal

    if summary is None or (alone and summary.checkpoint_only):
        return
    approximate = summary.approximate_running if alone else summary.approximate_live
    if not approximate:
        return
    label = accuracy_waiver.topology_label(topology)
    _refuse_unwaivable(approximate, label, alone=alone, pinned_by=pinned_by)
    kernel_scope = summary.approximate_scope(alone=alone)
    if accuracy_waiver.waived(SOL_ATTN_PIN_GUARD, kernel=kernel_scope, slot=slot):
        return
    total = (f", {_modules(sum(approximate.values()))} in all" if len(approximate) > 1 else "")
    kernels = sorted({name.split(" ", 1)[0] for name in approximate})
    risks = "; ".join(_KERNEL_RISK.get(name, f"{name} is a kernel this project has not "
                                       "classified, so it counts as approximate") for name in kernels)
    detail = card_detail(approximate, label, pinned_by)
    if isinstance(card_model, Mapping) and card_model.get("unet_name"):
        tail = accuracy_waiver.card_tail_for(
            SOL_ATTN_PIN_GUARD, unet_name=str(card_model.get("unet_name") or ""),
            options=card_model.get("options"), lora_stack=list(card_model.get("loras") or ()),
            topology=topology, world=world, family_hint=family, detail=detail, kernel=kernel_scope)
    else:
        tail = accuracy_waiver.card_tail(SOL_ATTN_PIN_GUARD, family_hint=family, detail=detail, kernel=kernel_scope)
    raise UnsupportedModelError(refusal(
        RefusalClass.KNOWN_WRONG,
        "this model pins an approximate kernel on its attention modules: "
        f"{_phrase(approximate)}{total}, set by "
        f"{_source(pinned_by)} or a LoRA in its stack through ComfyUI's comfy_attention "
        f"config. Topology {label} runs no sequence parallelism, so ComfyUI runs each "
        f"pinned kernel as it does on one GPU. "
        f"{ALONE_SOURCE if alone else ''}What each kernel does: {risks}. An "
        "approximate kernel is known-wrong math by construction, so this refuses by "
        "default. Two remedies: grant the Sol-Attn accuracy waiver for this checkpoint, "
        "topology and world, which stamps the output, or pick a sequence-parallel "
        "topology such as uly2, where dgx-monarch drops the pin and the Init widget's "
        "kernel runs (exact under TORCH_FLASH).",
        guard=SOL_ATTN_PIN_GUARD, waivable=True,
        panel_action=accuracy_waiver.panel_action(SOL_ATTN_PIN_GUARD), troubleshooting=117,
    ) + tail)
