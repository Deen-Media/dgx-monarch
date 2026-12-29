"""The render record's attention pin fields: every rank's rows folded, and one line.

``attention_pins`` reads the pins and decides what runs; this module folds what
each rank reported into the record and words it for a result row or a log. It
also reads from ComfyUI's source whether its attention knows Spark's mode
(``comfy_supports_spark``). ``attention_pins`` re-exports every name here.
Standard library only.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Final

RESULT_KEY: Final = "attention_pins"
RECORD_FIELDS: Final = ("attention_pins", "attention_pins_ran", "attention_pins_dropped")
# Under dual-model cfg2 a rank's row names the slot it rendered (cond or
# uncond), and the record keeps each model's own RECORD_FIELDS under MODELS_FIELD.
MODEL_KEY: Final = "attention_pins_model"
MODELS_FIELD: Final = "attention_pins_models"


def _counts(value: Any) -> dict[str, int]:
    items = value.items() if isinstance(value, Mapping) else ()
    return {key: n for key, n in items if isinstance(key, str) and isinstance(n, int)}


def _fields(kernels: dict[str, int], dropped: dict[str, int], ran: bool) -> dict[str, Any]:
    return {"attention_pins": kernels, "attention_pins_ran": ran,
            "attention_pins_dropped": dropped or None}


def merge(rows: Iterable[Any]) -> dict[str, Any] | None:
    """Fold every rank's summary into the render record's fields, or None.

    Ranks that hold one model report the same pinned modules; only a host
    that could not bind a kernel drops what its peer ran, so the model keeps
    the row of the rank that dropped most. Under dual-model cfg2 each cfg rank
    renders its own checkpoint and names its slot (``MODEL_KEY``), so the
    record sums the two models, as one rank holding both does (``summarize``),
    and keeps each model's own fields under ``MODELS_FIELD``. Ran holds only
    when every rank ran every pin.
    """
    models: dict[str | None, tuple[dict[str, int], dict[str, int], bool]] = {}
    for row in rows:
        pins = row.get(RESULT_KEY) if isinstance(row, Mapping) else None
        if not isinstance(pins, Mapping):
            continue
        counts = pins.get("attention_pins")
        if not isinstance(counts, Mapping) or not counts:
            continue
        slot = pins.get(MODEL_KEY)
        slot = slot if isinstance(slot, str) else None
        reasons = _counts(pins.get("attention_pins_dropped"))
        ran = pins.get("attention_pins_ran") is True
        held = models.get(slot)
        if held is not None and sum(reasons.values()) <= sum(held[1].values()):
            models[slot] = (held[0], held[1], held[2] and ran)
        else:
            models[slot] = (_counts(counts), reasons, ran and (held is None or held[2]))
    if not models:
        return None
    kernels: dict[str, int] = {}
    dropped: dict[str, int] = {}
    for model_kernels, model_reasons, _ in models.values():
        for label, count in model_kernels.items():
            kernels[label] = kernels.get(label, 0) + count
        for reason, count in model_reasons.items():
            dropped[reason] = dropped.get(reason, 0) + count
    record = _fields(kernels, dropped, all(ran for _, _, ran in models.values()))
    if len(models) > 1 and None not in models:
        record[MODELS_FIELD] = {str(slot): _fields(*held) for slot, held in
                                sorted(models.items(), key=lambda item: str(item[0]))}
    return record


def _clause(record: Any) -> str:
    """One model's pins and what it kept: "comfy_kitchen_sol x 40 modules, kept"."""
    counts = record.get("attention_pins") if isinstance(record, Mapping) else None
    if not isinstance(record, Mapping) or not isinstance(counts, Mapping) or not counts:
        return ""
    pinned = ", ".join(f"{label} x {count} module{'s' if count != 1 else ''}"
                       for label, count in sorted(counts.items()))
    if record.get("attention_pins_ran") is True:
        return f"{pinned}, kept"
    reasons = record.get("attention_pins_dropped")
    reasons = reasons if isinstance(reasons, Mapping) else {}
    why = ", ".join(sorted(str(reason) for reason in reasons))
    dropped = sum(n for n in reasons.values() if isinstance(n, int))
    total = sum(n for n in counts.values() if isinstance(n, int))
    if not why or dropped >= total:
        return f"{pinned}, dropped" + (f" ({why})" if why else "")
    return f"{pinned}, kept on {total - dropped}, dropped on {dropped} ({why})"


def describe(record: Mapping[str, Any] | None) -> str:
    """One line for a result row or a log: "pinned: comfy_kitchen_sol x 40 modules, kept".

    Under dual-model cfg2, when both models pin, one clause per model:
    "pinned: cond model: ..., kept; uncond model: ..., dropped (...)".
    """
    models = record.get(MODELS_FIELD) if isinstance(record, Mapping) else None
    entries = (sorted(models.items(), key=lambda item: str(item[0]))
               if isinstance(models, Mapping) else [])
    clauses = [f"{slot} model: {text}"
               for slot, text in ((slot, _clause(fields)) for slot, fields in entries) if text]
    if len(clauses) > 1:
        return "pinned: " + "; ".join(clauses)
    clause = _clause(record)
    return f"pinned: {clause}" if clause else ""


def comfy_supports_spark(
    comfy_dir: Any = None,
    *,
    spark_keyword: str = "spark_topk_ratio",
) -> bool | None:
    """Whether ``comfy_dir``'s attention module binds ``comfy_kitchen_spark``, or None if unreadable.

    Reads ``comfy/ldm/modules/attention.py`` as AST without importing ComfyUI, checking
    the last top-level ``attention_comfy_kitchen_sol`` definition for ``spark_keyword``.
    """
    import ast
    from pathlib import Path

    if not comfy_dir:
        return None
    try:
        path = Path(comfy_dir).expanduser() / "comfy" / "ldm" / "modules" / "attention.py"
        if not path.is_file():
            return None
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, TypeError, UnicodeDecodeError, ValueError):
        return None
    target: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "attention_comfy_kitchen_sol":
            target = node
    if target is None:
        return None
    params = {arg.arg for arg in (*target.args.posonlyargs, *target.args.args, *target.args.kwonlyargs)}
    return spark_keyword in params
