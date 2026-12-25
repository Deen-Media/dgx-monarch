"""Quantized weights on a slab: moving a wrapper's payload and scales back home.

``WeightSlab`` takes these methods from ``QuantReabsorb``. ComfyUI's bake and
its loader leave a quantized weight's payload or scales in cudaMalloc beside
their slab regions; these methods copy them back into the regions the file
gave them, count what cannot move, and say before a bake whether its payload
will fit. They reach the live model and the slab's memory only through
``WeightSlab._live`` and ``WeightSlab._wrap``, so ``actor/slab.py`` stays the
one module that owns both.
"""
from __future__ import annotations

import dataclasses
import math
from functools import cached_property
from typing import Any

import torch

from ..log import get_logger
from ..transfer_utils import failure_summary, safe_call
from .slab_storage import Span, dimensions, independent, measure, retained_bytes

log = get_logger(__name__)


@dataclasses.dataclass(frozen=True)
class _Outside:
    """Record each component separately even when several share storage."""

    spans: list[Span]
    payload: Span | None


class QuantReabsorb:
    """The quantized half of ``WeightSlab``'s reabsorb, per weight."""

    key_map: dict[str, Any]
    regions: dict[str, Any]
    arena: Any
    _strays: dict[str, int]

    def contains(self, ptr: int) -> bool:
        raise NotImplementedError

    def _region_for_stray(self, name: str, tensor: torch.Tensor) -> Any:
        raise NotImplementedError

    @staticmethod
    def _live(module: Any, name: str) -> Any:
        raise NotImplementedError

    @staticmethod
    def _wrap(ptr: int, nbytes: int, cuda: bool) -> torch.Tensor:
        raise NotImplementedError

    def _region_for(self, key: str, nbytes: int) -> Any:
        region = self.key_map.get(key) or self.regions.get(key)
        return region if region is not None and region.nbytes == nbytes else None

    @cached_property
    def _components(self) -> dict[str, _Outside | None]:
        """Hold no tensors alive. None marks a failed measurement."""
        return {}

    @property
    def stray_bytes(self) -> int | None:
        """Count retained storage once. A failed measurement leaves the total unknown."""
        spans = []
        # Status can sample while the store settles another key.
        for entry in tuple(self._components.values()):
            if entry is None:
                return None
            spans.extend(entry.spans)
        return retained_bytes(spans)

    def _outside(self, tensors: list[torch.Tensor], *, quantized: bool = True) -> _Outside:
        spans = []
        payload = None
        for index, tensor in enumerate(tensors):
            ptr = tensor.data_ptr()
            if self.contains(ptr):
                continue
            span = measure(tensor, scalar=index != 0 or not quantized)
            if self.contains(span.start) or self.contains(span.end - 1):
                raise ValueError("outside component overlaps the slab")
            spans.append(span)
            if index == 0 and quantized:
                payload = span
        return _Outside(spans, payload)

    def outside_payloads(self, module: torch.nn.Module) -> dict[str, Span]:
        """Recheck every live owner before spending a settled payload's bytes."""
        entries = self._components.copy()
        if None in entries.values() or not any(entry and entry.payload for entry in entries.values()):
            return {}
        try:
            # Include tied parameters skipped by the initial deduplicated pass.
            names = set(entries)
            for method in ("named_parameters", "named_buffers"):
                enumerate_named = getattr(module, method, None)
                if enumerate_named is not None:
                    names.update(name for name, _ in enumerate_named(remove_duplicate=False))
            current = {name: self._quant_outside(module, name) for name in names}
            unique = independent(span for entry in current.values() for span in entry.spans)
            return {
                name: entry.payload for name, entry in entries.items()
                if entry and entry.payload is not None and current[name].payload in unique
            }
        except Exception:
            # An unreadable owner could retain any candidate's storage.
            return {}

    def _into_region(self, region: Any, tensor: torch.Tensor) -> torch.Tensor:
        """Copy ``tensor`` into ``region`` and return the slab view that holds it."""
        nbytes = tensor.numel() * tensor.element_size()
        dest = self._wrap(self.arena.base + region.offset, nbytes, tensor.device.type == "cuda")
        held = dest.view(tensor.dtype).reshape(tensor.shape)
        held.copy_(tensor.detach())
        return held

    @staticmethod
    def _wrapper(live: Any) -> Any:
        # the wrapper attrs may sit on the Parameter or on its .data,
        # depending on how the subclass propagates through Parameter()
        for cand in (live, getattr(live, "data", None)):
            if cand is not None and getattr(cand, "_qdata", None) is not None:
                return cand
        return None

    @staticmethod
    def _scale_tensors(params: Any) -> dict[str, torch.Tensor]:
        return {field.name: value for field in dataclasses.fields(params)
                if isinstance(value := getattr(params, field.name), torch.Tensor)}

    @staticmethod
    def _scale_fields(wrapper: Any, layout_name: str, params: Any) -> dict[str, tuple[str | None, torch.Tensor]]:
        """{params field: (file component suffix or None, tensor)} for each tensor the params hold.

        The layout's own serialization map (``state_dict_tensors``) names the
        file component of each scale, so ``block_scale`` maps to
        ``weight_scale`` on NVFP4 and ``scale`` to ``weight_scale_2``. Params
        that are not a dataclass (a stand-in) carry no tensors this reads.
        """
        if not dataclasses.is_dataclass(params) or isinstance(params, type):
            return {}
        tensors = QuantReabsorb._scale_tensors(params)
        suffixes: dict[str, str] = {}
        try:
            import comfy.quant_ops as quant_ops

            named = quant_ops.get_layout_class(layout_name).state_dict_tensors(wrapper._qdata, params)
        except Exception:
            named = {}
        for suffix, tensor in dict(named).items():
            for field, value in tensors.items():
                if suffix and value is tensor:
                    suffixes[field] = suffix
        return {field: (suffixes.get(field), value) for field, value in tensors.items()}

    def _reabsorb_quant(self, module: Any, name: str, prefix: str) -> tuple[int, _Outside]:
        """Migrate one quantized weight's payload and scales into their slab regions.

        comfy's bake replaces the whole wrapper: `set_weight` requantizes and
        assigns a new Parameter in cudaMalloc, with a new payload and new
        scales. The wrapper is cloned, never re-derived: the payload bytes
        (`_qdata`) are copied into the layer's original slab region and a new
        wrapper is built from the same layout name and the same params. Never
        rebuild a baked wrapper from file metadata: baked bytes need not match
        the file's serialization transforms (int8-convrot diverged; see
        docs/VALIDATION.md).

        The scales go next, each into its own file component's region when the
        sizes agree (an NVFP4 block scale is an eighth of the payload). They
        are set on the live wrapper's params in place, because comfy_kitchen
        clones a wrapper's params whenever it is wrapped in a Parameter: a
        freshly loaded layer's scales sit in cudaMalloc too, beside their idle
        regions. The payload move stands on its own: a scale that cannot move
        stays where it is and is counted.

        A payload already in the slab is not copied onto itself and keeps its
        Parameter. Returns migrated bytes and the components still outside.
        Each step changes the module only as its last action, so an exception
        leaves the model intact.
        """
        module_key, _, param_name = name.rpartition(".")
        live = self._live(module, name)
        wrapper = self._wrapper(live)
        layout_name = getattr(wrapper, "_layout_cls", None)
        params = getattr(wrapper, "_params", None)
        if (param_name != "weight" or not module_key or wrapper is None
                or not isinstance(layout_name, str) or params is None):
            return 0, self._outside([live], quantized=False)
        qdata = wrapper._qdata
        fkey = f"{prefix}{module_key}.{param_name}"
        moved = 0
        if not self.contains(qdata.data_ptr()):
            region = self._region_for(fkey, qdata.numel() * qdata.element_size())
            if region is not None:  # else padded storage or layout drift: leave it be
                slab_qdata = self._into_region(region, qdata)
                constructed = type(wrapper)(slab_qdata, layout_name, params)
                adopted = torch.nn.Parameter(constructed, requires_grad=False)
                op: Any = self._live(module, module_key)
                op.weight = adopted
                moved += region.nbytes
                # The live wrapper is the Parameter itself when the subclass keeps
                # its attributes through Parameter(), as comfy_kitchen's does.
                rebuilt = self._wrapper(adopted)
                wrapper = constructed if rebuilt is None else rebuilt
        try:
            moved += self._reabsorb_scales(wrapper, layout_name, fkey)
        except Exception as exc:
            safe_call(log.warning, "scale reabsorb failed for %s (%s); its scales stay in cudaMalloc",
                      name, failure_summary(exc))
        fields = self._scale_fields(wrapper, layout_name, wrapper._params)
        return moved, self._outside([wrapper._qdata] + [value for _suffix, value in fields.values()])

    def _reabsorb_scales(self, wrapper: Any, layout_name: str, fkey: str) -> int:
        """Move a live wrapper's scales into their regions, in place on its params; returns bytes moved."""
        params = wrapper._params
        replaced: dict[str, torch.Tensor] = {}
        moved = 0
        for field, (suffix, value) in self._scale_fields(wrapper, layout_name, params).items():
            if suffix is None or not value.numel() or self.contains(value.data_ptr()) or not value.is_contiguous():
                continue
            region = self._region_for(fkey + suffix, value.numel() * value.element_size())
            if region is not None:
                replaced[field] = self._into_region(region, value)
                moved += region.nbytes
        if replaced:
            wrapper._params = dataclasses.replace(params, **replaced)
        return moved

    def _quant_outside(self, module: Any, name: str) -> _Outside:
        """Read the live components without invoking layout serialization."""
        live = self._live(module, name)
        wrapper = self._wrapper(live)
        if wrapper is None:
            return self._outside([live], quantized=False)
        params = getattr(wrapper, "_params", None)
        if not dataclasses.is_dataclass(params) or isinstance(params, type):
            raise ValueError("unknown scale fields")
        return self._outside([wrapper._qdata, *self._scale_tensors(params).values()])

    def _settle_quant(self, module: Any, name: str, prefix: str) -> int:
        """Reabsorb one quantized weight and record what stays outside; returns moved bytes."""
        key = prefix + name
        try:
            moved, stray = self._reabsorb_quant(module, name, prefix)
        except Exception as exc:
            try:
                log.warning(
                    "quant reabsorb failed for %s (%s); the tensor stays in cudaMalloc",
                    name,
                    failure_summary(exc),
                )
            except BaseException:
                pass
            moved = 0
            try:
                stray = self._quant_outside(module, name)
            except Exception:
                # Retain the last count for diagnosis, but revoke its authority.
                self._components[key] = None
                safe_call(log.warning, "outside bytes for %s are unknown after reabsorption", name)
                return moved
        # Even an in-slab key can gain a new scale between settlements.
        self._components[key] = stray
        if stray.spans:
            self._strays[key] = retained_bytes(stray.spans)
        else:
            self._strays.pop(key, None)
        return moved

    def baked_payload_fits(self, module: torch.nn.Module, name: str, prefix: str = "",
                           *, outside: Span | None = None, restore: Any = None) -> bool:
        """Whether a bake fits its region or replaces a measured outside payload.

        Project the layout's storage shape from the input the bake will see.
        A covered key gets its original dimensions from the restoring module.
        For a novel key the input is the live wrapper. Scale storage can keep
        a payload alive but cannot pay for additional payload bytes.
        """
        try:
            live = self._live(module, name)
            if type(getattr(live, "data", live)) is torch.Tensor:
                return restore is None
            wrapper = self._wrapper(live)
            module_key, _, param_name = name.rpartition(".")
            if wrapper is None or param_name != "weight" or not module_key:
                return False
            qdata = wrapper._qdata
            import comfy.quant_ops as quant_ops

            layout = quant_ops.get_layout_class(wrapper._layout_cls)
            if not isinstance(layout, type):
                return False
            if restore is None:
                original = wrapper._params.orig_shape
                unpadded = qdata.shape
            else:
                owner: Any = module
                for part in module_key.split("."):
                    owner = getattr(owner, part)
                fmt = restore.layer_conf["format"]
                if fmt not in ("float8_e4m3fn", "float8_e5m2", "mxfp8", "nvfp4", "int8_tensorwise"):
                    return False
                config = quant_ops.QUANT_ALGOS[fmt]
                if (fmt != owner.quant_format or config["comfy_tensor_layout"] != wrapper._layout_cls
                        or getattr(qdata, "dtype", None) != config.get("storage_t")
                        or (restore.full_precision_mm_config is not None
                            and restore.full_precision_mm_config is not owner._full_precision_mm_config)):
                    return False
                original = owner._orig_shape
                component = restore.components.get("weight")
                if component is None:
                    component = restore.resident["weight"]
                unpadded = dimensions(component.shape)
            original = dimensions(original)
            if hasattr(layout, "get_storage_shape"):
                shape = dimensions(layout.get_storage_shape(original))
            else:
                shape = dimensions(unpadded)
                if shape != original:
                    return False
            width = qdata.element_size()
            if type(width) is not int or width <= 0:
                return False
            nbytes = width * math.prod(shape)
            if self._region_for(prefix + name, nbytes) is not None:
                return True
            return outside is not None and nbytes <= outside.size and outside.matches(qdata)
        except Exception:
            return False

    def strays(self, name: str, prefix: str = "") -> bool:
        """Whether outside storage remains or could not be ruled out."""
        key = prefix + name
        entry = self._components.get(key)
        return key in self._components if entry is None else bool(entry.spans)

    def reabsorb_key(self, module: torch.nn.Module, name: str, prefix: str = "") -> int:
        """Return one parameter a lazy swap just restored or re-baked to its slab region.

        The store calls this as the swap passes each key, so a patched weight
        never sits twice in unified memory: at most the key in hand has a
        second copy. A quantized weight goes back as the fresh load's pass
        moves it; a plain weight the swap wrote out of place goes back to its
        own region when the size and dtype agree. Returns the bytes moved, and
        keeps ``stray_bytes`` true for this key.
        """
        live = self._live(module, name)
        t = getattr(live, "data", live)
        if type(t) is not torch.Tensor:
            return self._settle_quant(module, name, prefix)
        if self.contains(t.data_ptr()):
            return 0
        region = self._region_for_stray(prefix + name, t)
        if region is None:
            return 0  # no region of its own: it stays where the swap put it
        live.data = self._into_region(region, t)
        return region.nbytes
