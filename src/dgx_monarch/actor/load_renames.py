"""The file key of a tensor ComfyUI renames or unwraps as it loads a checkpoint.

A ComfyUI model config may rename a checkpoint's keys on the way into the
model (``supported_models.*.process_unet_state_dict``). FLUX files store a
q/k norm weight as ``<...>_norm.scale`` and the model holds it as
``<...>_norm.weight``; Chroma, Hunyuan3D and HunyuanVideo rename more. A LoRA
names the model's key, so a bake that restores a key from the file has to find
the file's name for it. ``actor/unbake_file._candidate_file_keys`` spells a
key under the namespaces of ``CANDIDATE_NAMESPACES`` and knows neither these
renames nor the other prefixes ComfyUI strips: ``net.`` (Anima, PiD) and
``model.model.`` (HunyuanImage 2.1). The map holds every key of such a file.

The inverse comes from ComfyUI's own function, run over the header's names
with a stand-in for each tensor, so no rename list lives here and a ComfyUI
that adds one is followed. The stand-in carries the file key and the header's
shape. Some configs also build weights as they rename (PixelDiT splits a
modulation weight in two and strips ``net.`` from every other key): what a
config makes by reading a stand-in names no file key, and the keys it only
moves still map. A name is never trusted on its own: the caller still checks
the file tensor's dtype, shape and bytes against the live parameter
(``actor/fsdp_lora.capture_record``).

Standard library only at import: the rename function arrives on the loaded
model's own config, and the namespace ComfyUI's load reads comes from its own
prefix detection, imported where the lookup runs (``detected_namespace``).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

PATCHER_NAMESPACE = "diffusion_model."
# The one list of the namespaces a patcher key is looked for under without the
# map, likely first (unbake_file._candidate_file_bindings), each with the prefix
# ComfyUI's diffusion-only load strips from it (None: it strips none). A key
# read under any other namespace is in the map, renamed or not.
# Read-only after import.
CANDIDATE_NAMESPACES: dict[str, str | None] = {
    PATCHER_NAMESPACE: None, "": "", "model.diffusion_model.": "model.diffusion_model."}
# The same, longest first: what is read where ComfyUI's own detection cannot be asked.
FILE_NAMESPACES = tuple(sorted(CANDIDATE_NAMESPACES, key=len, reverse=True))


class _Built:
    """What a config makes by reading a stand-in (a slice, a view, a cast).

    It is no tensor of the file, so the weight it becomes maps to no file key.
    Any read on a stand-in, or on what such a read gave, yields it. Arithmetic
    on it and a walk over its parts raise, and ``load_time_renames`` then knows
    no rename under that namespace.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _BUILT

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _BUILT

    def __getitem__(self, index: Any) -> Any:
        return _BUILT

    def __iter__(self) -> Any:
        # Without it Python walks by index, and here every index has a part.
        raise TypeError("a stand-in for a tensor has no parts to walk")


_BUILT = _Built()


class _Named(_Built):
    """Stands in for one file tensor: its file key and, where the header has one, its shape."""

    __slots__ = ("file_key", "shape")

    def __init__(self, file_key: str, entry: Any) -> None:
        self.file_key = file_key
        shape = getattr(entry, "shape", None)
        if isinstance(shape, (tuple, list)) and all(isinstance(n, int) for n in shape):
            self.shape = tuple(shape)


def _own_copy(config: Any) -> Any:
    """A shallow copy of a model config, so one that keeps state as it runs
    (ComfyUI's SAM3 stashes keys on itself) leaves the model's own alone.

    Not ``copy.copy``: ComfyUI's config base answers any missing attribute,
    ``__setstate__`` included, with ``None`` and a logged warning.
    """
    try:
        cls: Any = type(config)
        clone = cls.__new__(cls)
        clone.__dict__.update(vars(config))
        return clone
    except Exception:
        return config


def detected_namespace(names: list[str], detect: Callable[[dict], str] | None = None) -> str | None:
    """The one namespace ComfyUI's diffusion model load reads from these names, or None.

    ``comfy.sd.load_diffusion_model`` strips the prefix
    ``comfy.model_detection.unet_prefix_from_state_dict`` picks and keeps only
    the names under it; where no name carries it, it loads every name as it
    is. ``detect`` is that function (ComfyUI's own unless given), run on the
    names alone. None where it cannot be asked: then every namespace is read,
    as before, and the caller's byte check is the only binding.
    """
    ask = detect
    if ask is None:
        try:
            from comfy.model_detection import unet_prefix_from_state_dict
        except Exception:
            return None
        ask = unet_prefix_from_state_dict
    try:
        prefix = ask(dict.fromkeys(names))
    except Exception:
        return None
    if not isinstance(prefix, str):
        return None
    return prefix if prefix and any(name.startswith(prefix) for name in names) else ""


def load_time_renames(model: Any, header: Iterable[str],
                      detect: Callable[[dict], str] | None = None) -> dict[str, str]:
    """Model key to file key, for each tensor ``CANDIDATE_NAMESPACES`` does not spell.

    That is one ComfyUI renames as it loads this file, and every one it reads
    under a prefix that list does not hold.

    Keys are the model's names without the patcher's ``diffusion_model.``
    prefix; values are file keys present in ``header``. Only tensors ComfyUI
    moves whole under another name appear: a weight it builds from part of a
    tensor has no file key. A model with no config, a config with no such
    function, or one whose function fails on the stand-ins, yields ``{}``: the
    caller then finds no tensor and refuses. Only the namespace ComfyUI's load
    reads is searched (``detected_namespace``): a file that holds a tensor under
    two prefixes binds the one the model was loaded from.
    """
    process = getattr(_own_copy(getattr(model, "model_config", None)), "process_unet_state_dict", None)
    if not callable(process):
        return {}
    entries = header if isinstance(header, Mapping) else {}
    # The file's own key order, so every rank builds the same map from the same file.
    ordered = [name for name in header if isinstance(name, str)]
    present = set(ordered)
    renames: dict[str, str] = {}
    read_namespace = detected_namespace(ordered, detect)
    for namespace in (FILE_NAMESPACES if read_namespace is None else (read_namespace,)):
        names = {name[len(namespace):]: _Named(name, entries.get(name))
                 for name in ordered if name.startswith(namespace)}
        if not names:
            continue
        try:
            loaded = process(names)
        except Exception:  # a config that computes with tensor values: no renames known
            continue
        if not isinstance(loaded, dict):
            continue
        for model_key, moved in loaded.items():
            if not (isinstance(model_key, str) and isinstance(moved, _Named)):
                continue
            file_key = moved.file_key
            spelled = namespace in CANDIDATE_NAMESPACES and model_key == file_key[len(namespace):]
            if file_key in present and not spelled:
                renames.setdefault(model_key, file_key)
    return renames


def renamed_file_key(renames: dict[str, str], key: str) -> str | None:
    """The file key ``load_time_renames`` holds for a patcher key, or ``None``."""
    bare = key[len(PATCHER_NAMESPACE):] if key.startswith(PATCHER_NAMESPACE) else key
    return renames.get(bare)


def with_renamed(candidates: Iterable[str], renames: dict[str, str] | None, key: str) -> list[str]:
    """``candidates`` (the namespace spellings of ``key``) with its renamed file key last."""
    out = list(candidates)
    renamed = renamed_file_key(renames, key) if renames else None
    if renamed is not None and renamed not in out:
        out.append(renamed)
    return out


__all__ = ["CANDIDATE_NAMESPACES", "FILE_NAMESPACES", "PATCHER_NAMESPACE", "detected_namespace",
           "load_time_renames", "renamed_file_key", "with_renamed"]
