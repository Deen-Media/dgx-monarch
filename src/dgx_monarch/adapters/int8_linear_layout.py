"""Keep ComfyUI's weight-only quantized linears on their kernels, and NVFP4 on its linear.

ComfyUI quantizes no activation for the formats whose ``quantize_input`` is
False (INT8 tensorwise with or without ConvRot, ConvRot W4A4, and the grouped
W3A8, W4A8, W5A8 and W6A8 formats). Its mixed-precision Linear then hands ``F.linear`` the
activation as it arrives, a 3-D one included. Under ``torch.inference_mode()``,
as in stock's prompt thread, that reaches the layout's ``aten.linear`` handler.
A Worker's sampling thread runs outside inference mode, where ``aten.linear``
decomposes: a 3-D activation whose leading strides chain folds into ``mm`` or
``addmm``, which the layouts handle with the same kernel, and any other one
expands the weight for ``bmm``. No layout handles ``expand``, so the weight is
dequantized and the linear runs unquantized with a different result. A
sharded forward can hand a linear such a view, so every 3-D or wider input to
these layouts is flattened to rows here and the output is viewed back.
"""
from __future__ import annotations

import functools
import os
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

_NVFP4_LAYOUT = "TensorCoreNVFP4Layout"
_MARK = "_dgxm_tensorwise_int8_layout_forward"
# ComfyUI's quantization formats with ``quantize_input`` False, and the layout
# each one loads as. This module imports no ComfyUI, so the table is copied;
# the "weight-only linear dispatch" seam in tests/canary/comfy_seam_contracts.py
# holds it to ComfyUI's own QUANT_ALGOS: every format ComfyUI lists is here
# with ComfyUI's layout, and a name here that a ComfyUI does not know must be
# one ``absence_excused`` excuses there.
WEIGHT_ONLY_FORMATS: Mapping[str, str] = MappingProxyType({
    "int8_tensorwise": "TensorWiseINT8Layout",
    "convrot_w4a4": "TensorCoreConvRotW4A4Layout",
    "w3a8_int8": "AsymW4A8Int8Layout",
    "asym_w4a8_int8": "AsymW4A8Int8Layout",
    "w5a8_int8": "AsymW4A8Int8Layout",
    "w6a8_int8": "AsymW4A8Int8Layout",
})
WEIGHT_ONLY_LAYOUTS = frozenset(WEIGHT_ONLY_FORMATS.values())
# Formats of the table that ComfyUI master carries and its newest release does
# not yet, each with the full ComfyUI commit that adds it. The pack follows
# both, so the seam lets a ComfyUI that does not know one of these names go
# without it. A listed name does nothing where no Linear carries it. As soon as
# the newest ComfyUI release lists the format, the canary's release entry
# fails, naming the entry: move it to FORMATS_FIRST_RELEASED with that
# release. The list is empty since ComfyUI 0.47.0 lists every format of the
# table, so the seam holds the two tables equal on master and on the release
# alike. Add an entry only when a format reaches master before a release.
FORMATS_AHEAD_OF_A_RELEASE: Mapping[str, str] = MappingProxyType({})
# Formats of the table with the first ComfyUI release that lists each. A
# supported ComfyUI older than that release does not know the name, so the seam
# lets it go without the format, and a ComfyUI that reports that release or a
# later one and lacks it fails, which catches a format ComfyUI removes. An
# entry leaves when the support floor passes its release, as for the other
# drift tables (docs/DESIGN.md section 6.3).
FORMATS_FIRST_RELEASED: Mapping[str, str] = MappingProxyType({
    "w3a8_int8": "0.47.0",
    "w5a8_int8": "0.47.0",
})


def comfy_checkout_version(root: str | os.PathLike[str]) -> str | None:
    """The version a ComfyUI checkout reports for itself.

    That is the string literal last assigned to ``__version__`` in the
    ``comfyui_version.py`` at ``root``, the file ComfyUI reads its own version
    from. The file is read, never imported, so a ``comfyui_version`` module
    elsewhere on the path or already imported cannot answer for this checkout.
    Only top-level assignments to plain names are read (``__version__ = ...``,
    chained or annotated). None when the file is missing or unreadable, does
    not parse, its last ``__version__`` is not a plain string literal, or any
    statement binds ``__version__`` another way: a tuple target, an augmented
    assignment, a binding inside a block, an import, ``:=`` or ``del``.
    """
    import ast

    try:
        tree = ast.parse(Path(root, "comfyui_version.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None
    value: str | None = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets)
                and not _binds_version(node.value)):
            if any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
                value = _string_literal(node.value)
        elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and (node.value is None or not _binds_version(node.value))):
            if node.target.id == "__version__" and node.value is not None:
                value = _string_literal(node.value)
        elif _binds_version(node):
            return None
    return value


def _string_literal(node: Any) -> str | None:
    import ast

    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _binds_version(node: Any) -> bool:
    """Whether ``node`` binds or unbinds ``__version__`` anywhere inside it (a star import may)."""
    import ast

    name = "__version__"
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == name and isinstance(sub.ctx, (ast.Store, ast.Del)):
            return True
        if isinstance(sub, ast.alias) and (sub.name == "*" or (sub.asname or sub.name.split(".")[0]) == name):
            return True
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler,
                            ast.MatchAs, ast.MatchStar)) and getattr(sub, "name", None) == name:
            return True
        if isinstance(sub, (ast.Global, ast.Nonlocal)) and name in sub.names:
            return True
        if isinstance(sub, ast.MatchMapping) and sub.rest == name:
            return True
    return False


def _release(version: str | None) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version) if isinstance(version, str) else None
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def absence_excused(name: str, comfy_version: str | None) -> bool:
    """Whether a ComfyUI that does not list the format ``name`` may go without it.

    ``comfy_version`` is the version that ComfyUI reports for itself. A name
    of FORMATS_AHEAD_OF_A_RELEASE is excused everywhere, since no release
    lists it yet. A name of FORMATS_FIRST_RELEASED is excused only where the
    reported version reads as X.Y.Z and is older than that release. A version
    that cannot be read excuses nothing, and neither does any other name.
    """
    if name in FORMATS_AHEAD_OF_A_RELEASE:
        return True
    first, reported = _release(FORMATS_FIRST_RELEASED.get(name)), _release(comfy_version)
    return first is not None and reported is not None and reported < first


def _is_weight_only_quantized(weight: Any) -> bool:
    """Whether ComfyUI will dispatch this effective weight through a weight-only layout.

    Reads the *argument* supplied to ``_forward``, not the module's stored
    parameter: ComfyUI hands a dequantized tensor here on LoRA and
    weight-function paths, which must keep their native behavior.
    """
    return getattr(weight, "_layout_cls", None) in WEIGHT_ONLY_LAYOUTS


def _is_nvfp4_pair(input: Any, weight: Any) -> bool:
    return (getattr(input, "_layout_cls", None) == _NVFP4_LAYOUT
            and getattr(weight, "_layout_cls", None) == _NVFP4_LAYOUT)


def _wrap(module: Any) -> bool:
    # Model classes also expose `_forward`, with model arguments such as
    # (x, timestep, context). Only a loaded Comfy mixed-precision Linear has
    # both of these stable format descriptors.
    quant_format = getattr(module, "quant_format", None)
    layout_type = getattr(module, "layout_type", None)
    weight_only = WEIGHT_ONLY_FORMATS.get(quant_format) if isinstance(quant_format, str) else None
    eligible = ((weight_only is not None and layout_type == weight_only)
                or (quant_format == "nvfp4" and layout_type == _NVFP4_LAYOUT))
    if not eligible or getattr(module, _MARK, False) or not callable(getattr(module, "_forward", None)):
        return False
    original = module._forward

    @functools.wraps(original)
    def normalized(input, weight, bias):
        if _is_nvfp4_pair(input, weight):
            # Without gradients F.linear lowers to addmm. comfy-kitchen's NVFP4
            # layout has a fused addmm only in newer versions, and there only for
            # some biases; the others run it dequantized. Its linear handler is
            # fused in every version this release runs on.
            import torch
            return type(weight).__torch_dispatch__(
                torch.ops.aten.linear.default, (type(input), type(weight)),
                (input, weight, bias), {})
        if _is_weight_only_quantized(weight) and input.ndim > 2:
            # Contiguous 2-D rows always reach the layout's mm or addmm
            # handler; the module docstring says why a 3-D view may not. The
            # INT8 handlers copy a strided input to contiguous rows themselves,
            # so for them the copy here costs nothing more.
            out = original(input.reshape(-1, input.shape[-1]).contiguous(), weight, bias)
            return out.view(*input.shape[:-1], out.shape[-1])
        return original(input, weight, bias)

    module._forward = normalized
    setattr(module, _MARK, True)
    return True


def install(diffusion_model: Any) -> int:
    """Wrap existing weight-only quantized and NVFP4 mixed-precision linears once; return count.

    The wrapper belongs to the module object. ModelPatcher clones share that
    model and do not stack wrappers; a fresh model receives a fresh wrapper.
    """
    walk = getattr(diffusion_model, "modules", None)
    if not callable(walk):
        return 0
    return sum(_wrap(module) for module in walk())
