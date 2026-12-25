"""Whose attention pins a render runs: the checkpoint's own, as its header set them, or not.

In a world of one GPU a pin from the checkpoint's own header runs as stock ComfyUI runs it,
so it asks nothing (docs/DESIGN.md, class K; docs/ADAPTERS.md). Every other pin
keeps the class-K Sol-Attn waiver. "Its own" is read strictly:

* any LoRA object patch on a ``comfy_attention`` path makes the render's pins a
  LoRA's, one that restates the header pin unchanged included;
* each module the forward will run at a pinned path must carry the kernel and
  its tau or kept share the load scan cached. That is the module ComfyUI puts back from the
  shared ``object_patches_backup`` before the forward (``ModelPatcher.unpatch_model``
  inside ``partially_load``) when it holds one, and the live module otherwise.
  A module that differs, or a path that no longer resolves, counts as a LoRA
  pin: a stale LoRA module left live never renders quietly.

``forward_modules`` names that module once per path, and both this check and
the render record (``attention_pins.effective_pins``) read it, so the kernel the
record names and the one the waiver asks about are the one the forward runs.
``lora_pin_paths`` answers the same question before any load, from a LoRA's header:
which of its config keys ComfyUI will stage.

Cost: one attribute chain per pinned path and per backed-up pin path, about 50
on the largest pinned file; no module walk. Standard library only.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, Final

# In a world of one GPU only a pin the checkpoint's header did not set reaches
# the class-K raise; ``assert_waived`` adds this to its message there.
ALONE_SOURCE: Final = ("In a world of one GPU the checkpoint's own pins run as stock runs them and "
                       "ask nothing; this stack's LoRA changes the checkpoint's pins, or a live "
                       "attention module differs from the checkpoint's. ")
# How to clear the class-K raise, one text for the Worker's guard and the driver's preflight.
PIN_REMEDIES: Final = (
    "Two remedies: grant the Sol-Attn accuracy waiver, which stamps the output and covers this "
    "checkpoint with its LoRA stack, this topology and world, and exactly these kernels with their "
    "parameters, or pick a sequence-parallel topology such as uly2, where dgx-monarch drops the "
    "pin and the Init widget's kernel runs (exact under TORCH_FLASH).")
PATCH, BACKUP, LIVE = "patch", "backup", "live"
# The name every module path of a loaded model starts with, as ComfyUI's patcher reads it.
_ROOT: Final = "diffusion_model."


def lora_pin_paths(names: Collection[str]) -> dict[str, str]:
    """The pin config keys of a LoRA file that ComfyUI stages, each with its module path.

    ComfyUI resolves a LoRA's ``.config`` key as the file spells it and skips one that
    names no module (``load_lora``, ``ModelPatcher.add_patches``). So a key without the
    ``diffusion_model.`` prefix, or with another one before it, pins nothing. In the
    control formats whose every key convert_lora prefixes, it is the bare key that counts.
    A key for a module this model lacks still counts: a LoRA's header cannot tell, and
    the driver must not miss a pin, or the Worker would refuse with no grant to find.
    """
    from .attention_pin_scope import PIN_CONFIG_SUFFIX
    from .capacity_lora_bake import _comfy_rewrite

    added = _ROOT if _comfy_rewrite(names.__contains__) == "whole" else ""
    paths = {name: added + name.removesuffix(".config") for name in names if name.endswith(PIN_CONFIG_SUFFIX)}
    return {name: path for name, path in paths.items()
            if path.startswith(_ROOT) and not path.startswith(_ROOT * 2)}


def _on_pin_path(path: Any) -> bool:
    from .attention_pins import PIN_MODULE

    return isinstance(path, str) and path.rpartition(".")[2] == PIN_MODULE


def forward_modules(patcher: Any, header: Mapping[str, Any]) -> dict[str, tuple[str, Any]]:
    """The module the forward runs at each pinned path, and where it comes from.

    A path counts when the load scan (``header``), a LoRA object patch or the
    shared backup names it. The source is ``PATCH`` (``patch_model`` puts it in
    place), ``BACKUP`` (``unpatch_model`` puts it back before the forward) or
    ``LIVE``; a live path that no longer resolves gives None.
    """
    from .attention_pins import _resolve

    model = getattr(patcher, "model", None)
    patches = {path: module for path, module in
               (getattr(patcher, "object_patches", None) or {}).items() if _on_pin_path(path)}
    backup = {path: module for path, module in
              (getattr(patcher, "object_patches_backup", None) or {}).items() if _on_pin_path(path)}
    found: dict[str, tuple[str, Any]] = {}
    for path in {**header, **backup, **patches}:
        if path in patches:
            found[path] = (PATCH, patches[path])
        elif path in backup:
            found[path] = (BACKUP, backup[path])
        else:
            found[path] = (LIVE, None if model is None else _resolve(model, path))
    return found


def checkpoint_only(patcher: Any) -> bool:
    """Whether every pin ``patcher`` renders is its checkpoint's own, unchanged."""
    from . import attention_pins as pins

    if getattr(patcher, "model", None) is None:
        return False
    header = pins._checkpoint_pins(patcher)
    for path, (source, module) in forward_modules(patcher, header).items():
        if source == PATCH or module is None:
            return False
        want = header.get(path)
        if want is not None and want.cleared:
            # Unreachable in a world of one GPU, which has no FSDP; a cleared pin
            # runs nothing, so a caller off one GPU reads it as the checkpoint's.
            continue
        found = pins.block_pin(module)
        if (found is None) != (want is None):
            return False
        if found is not None and want is not None and (
                (found.kernel, found.tau, found.keep) != (want.kernel, want.tau, want.keep)):
            return False
    return True


def _attention_source_binds_spark(path: Any) -> bool | None:
    """Inspect ``comfy/ldm/modules/attention.py`` by AST without importing ComfyUI or torch."""
    import ast

    from .attention_pins import SPARK_KEYWORD

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None
    found: bool | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "attention_comfy_kitchen_sol":
            args = node.args
            names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            found = SPARK_KEYWORD in names
    return found


def installed_comfy_binds_spark() -> bool:
    """Whether the installed ComfyUI checkout binds ``comfy_kitchen_spark``."""
    import inspect
    import sys
    from pathlib import Path

    from .attention_pins import SPARK_KEYWORD

    mod = sys.modules.get("comfy.ldm.modules.attention")
    if mod is not None:
        sol = getattr(mod, "attention_comfy_kitchen_sol", None)
        if sol is None:
            return True
        try:
            return SPARK_KEYWORD in inspect.signature(sol).parameters
        except (TypeError, ValueError):
            return True

    candidates: list[Path] = []
    comfy_mod = sys.modules.get("comfy")
    for root in getattr(comfy_mod, "__path__", ()) or ():
        if isinstance(root, str) and root:
            candidates.append(Path(root) / "ldm" / "modules" / "attention.py")
    fp = sys.modules.get("folder_paths")
    fp_file = getattr(fp, "__file__", None)
    if isinstance(fp_file, str) and fp_file:
        candidates.append(Path(fp_file).resolve().parent / "comfy" / "ldm" / "modules" / "attention.py")
    for entry in sys.path:
        if isinstance(entry, str) and entry:
            candidates.append(Path(entry) / "comfy" / "ldm" / "modules" / "attention.py")

    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
            if resolved in seen or not resolved.is_file():
                continue
        except OSError:
            continue
        seen.add(resolved)
        result = _attention_source_binds_spark(resolved)
        if result is not None:
            return result
    return True


def spark_checker() -> Any:
    """Return a per-pass memoized predicate for installed ComfyUI Spark support."""
    cached: list[bool] = []

    def _check() -> bool:
        if not cached:
            cached.append(installed_comfy_binds_spark())
        return cached[0]

    return _check
