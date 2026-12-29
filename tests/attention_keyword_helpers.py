"""The keywords the pack's sharded attention dispatcher reads, for its stand-ins.

``_make_usp_attention_callable``'s dispatcher ends in ``**kwargs``: with an
ordinary kernel it takes a keyword it does not know and never reads it. A
stand-in that hands every keyword on to ComfyUI's own attention applies what the
real dispatcher drops, and a test with it stays green while the sharded render
is wrong. So a stand-in refuses what the dispatcher does not read.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

# It asks ComfyUI not to pick a kernel of lower precision. A sharded render runs the kernel
# that the attention widget names, approximate Sol-Attn included, so there is nothing to read.
_NOTHING_TO_APPLY = frozenset({"low_precision_attention"})
# ComfyUI's wrap_attn takes the first for itself, and the pack's override drops the second.
_TAKEN_BEFORE = frozenset({"preferred_attention", "transformer_options"})
_CALLS = frozenset({"optimized_attention", "optimized_attention_masked"})


def dispatcher_keywords() -> frozenset[str]:
    from dgx_monarch.adapters.base import _make_usp_attention_callable

    parameters = inspect.signature(_make_usp_attention_callable(lambda *_args: None)).parameters
    return frozenset(name for name, parameter in parameters.items()
                     if parameter.kind is not parameter.VAR_KEYWORD) | _NOTHING_TO_APPLY


def refuse_unknown_keywords(kwargs: dict, where: str) -> None:
    unknown = sorted(set(kwargs) - dispatcher_keywords())
    assert not unknown, (
        f"{where} hands the sharded dispatcher {unknown}, which it takes and never reads with an "
        "ordinary kernel; decide whether a sharded kernel can apply it, then adopt or refuse it")


def unknown_call_keywords(folder: Path) -> dict[str, list[str]]:
    """Each attention call under ``folder`` with a keyword the dispatcher would not read.

    Read from the source, so it covers a family no contract runs. A call that
    passes ``**options`` shows only the keywords written beside it.
    """
    known = dispatcher_keywords() | _TAKEN_BEFORE
    found: dict[str, list[str]] = {}
    calls = 0
    for path in sorted(folder.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name not in _CALLS:
                continue
            calls += 1
            unknown = sorted({k.arg for k in node.keywords if k.arg is not None} - known)
            if unknown:
                found[f"{path.relative_to(folder)}:{node.lineno}"] = unknown
    assert calls, f"no attention call found under {folder.name}, so nothing was read"
    return found
