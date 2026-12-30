"""Wire-side helpers the sampler nodes call: output merge and noise rebuild."""
from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from copy import copy
from inspect import getattr_static
from pathlib import Path
from types import FunctionType, MethodType, ModuleType

from ..accuracy_waiver import STAMPED_RESULT_KEY
from .latent_outputs import concatenate_latent_batches, is_direct_nested_tensor


def _aggregate_render_outputs(outputs: list[dict], path: str) -> dict:
    """Combine sampler results without collapsing batch or waiver metadata.

    Absent ``batch_index`` stays absent; otherwise indices concatenate beside
    samples. Waiver provenance stays flat and deduplicates by run and guard.
    """
    if not outputs:
        raise RuntimeError(f"{path} returned no latent batches")

    combined = dict(outputs[0])
    combined["samples"] = concatenate_latent_batches(
        [output["samples"] for output in outputs], path)
    indexed = ["batch_index" in output for output in outputs]
    if any(indexed) and not all(indexed):
        raise RuntimeError(f"{path} inconsistently returned batch_index metadata")
    if all(indexed):
        batch_index = []
        for index, output in enumerate(outputs):
            value = output["batch_index"]
            if not isinstance(value, list):
                raise RuntimeError(f"{path}[{index}] batch_index must be a list")
            if any(type(item) is not int or item < 0 for item in value):
                raise RuntimeError(
                    f"{path}[{index}] batch_index entries must be nonnegative integers")
            samples = output["samples"]
            if is_direct_nested_tensor(samples, f"{path}[{index}] samples"):
                samples = samples.unbind()[0]
            sample_batch = int(samples.shape[0])
            if len(value) == 1:  # one noise for every row, as where ComfyUI's LatentCutToBatch cut one latent
                value = value * sample_batch
            if len(value) != sample_batch:
                raise RuntimeError(
                    f"{path}[{index}] batch_index length {len(value)} does not "
                    f"match samples batch {sample_batch}")
            batch_index.extend(value)
        combined["batch_index"] = batch_index
    else:
        combined.pop("batch_index", None)

    provenance = []
    seen_provenance = set()
    for output_index, output in enumerate(outputs):
        entries = output[STAMPED_RESULT_KEY] if STAMPED_RESULT_KEY in output else ()
        if type(entries) not in (list, tuple):
            raise RuntimeError(
                f"{path}[{output_index}] waiver provenance must be a list or tuple")
        for entry_index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise RuntimeError(
                    f"{path}[{output_index}] waiver provenance entry "
                    f"{entry_index} must be a mapping"
                )
            run_id, guard = entry.get("run_id"), entry.get("guard")
            if not all(isinstance(value, str) and value for value in (run_id, guard)):
                raise RuntimeError(
                    f"{path}[{output_index}] waiver provenance entry {entry_index} must "
                    "carry nonempty string 'run_id' and 'guard'")
            identity = (run_id, guard)
            if identity in seen_provenance:
                continue
            seen_provenance.add(identity)
            provenance.append(dict(entry))
    if provenance:
        combined[STAMPED_RESULT_KEY] = provenance
    else:
        combined.pop(STAMPED_RESULT_KEY, None)
    return combined


def _module_source_path(module):
    try:
        return Path(module.__file__).resolve(strict=False)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


def _same_euler_wrapper(function, canonical, source, stock):
    """Two executions of the stock file must have the same no-grad wrapper and body."""
    import torch

    def checked_body(wrapper, module):
        name = vars(module).get("__name__")
        spec = vars(module).get("__spec__")
        if (type(name) is not str or getattr_static(spec, "name", None) != name
                or getattr_static(spec, "origin", None) != vars(module).get("__file__")):
            return None
        if (type(wrapper) is not FunctionType or wrapper.__name__ != "sample_euler_pp"
                or wrapper.__module__ != name or wrapper.__defaults__ is not None
                or wrapper.__kwdefaults__ is not None or len(vars(wrapper)) != 1):
            return None
        body = vars(wrapper).get("__wrapped__")
        if (type(body) is not FunctionType or vars(body) or body.__closure__ is not None
                or body.__kwdefaults__ is not None or body.__globals__ is not vars(module)
                or body.__name__ != wrapper.__name__ or body.__module__ != name):
            return None
        # The marker describes the advertised body. Torch calls the cell instead.
        try:
            cells = dict(zip(wrapper.__code__.co_freevars, wrapper.__closure__ or (), strict=True))
            factory = cells["ctx_factory"].cell_contents
            target = cells["func"].cell_contents
        except (KeyError, ValueError):
            return None
        if (len(cells) != 2 or target is not body or type(factory) is not MethodType
                or type(factory.__self__) is not torch.no_grad
                or factory.__func__ is not getattr_static(torch.no_grad, "clone", None)):
            return None
        state = vars(factory.__self__)
        fresh = vars(torch.no_grad())
        if (len(state) != len(fresh) or any(type(k) is not str for k in state)
                or any(k not in state or state[k] is not value for k, value in fresh.items())):
            return None
        return body

    body = checked_body(function, source)
    reference = checked_body(canonical, stock)
    if body is None or reference is None:
        return False
    if (body.__code__ != reference.__code__ or function.__code__ != canonical.__code__
            or function.__globals__ is not canonical.__globals__
            or body.__builtins__ is not reference.__builtins__):
        return False
    # Stock defaults are singletons. Do not call equality hooks on replacements.
    left, right = body.__defaults__, reference.__defaults__
    if left is not right:
        if type(left) is not tuple or type(right) is not tuple or len(left) != len(right):
            return False
        if any(a is not b for a, b in zip(left, right, strict=True)):
            return False
    return all(body.__globals__.get(key) is reference.__globals__.get(key)
               for key in body.__code__.co_names if key in body.__globals__ or key in reference.__globals__)


def custom_sampler_for_wire(sampler):
    """Give the path-loaded stock alternative Euler function an importable identity."""
    # Do not inspect arbitrary third-party objects with dynamic attributes.
    if type(sampler).__name__ != "KSAMPLER":
        return sampler
    function = getattr_static(sampler, "sampler_function", None)
    if (type(function) is not FunctionType or function.__name__ != "sample_euler_pp"
            or type(function.__module__) is not str):
        return sampler
    source = sys.modules.get(function.__module__)
    if type(source) is not ModuleType:
        return sampler
    source_file = vars(source).get("__file__")
    if vars(source).get("sample_euler_pp") is not function or type(source_file) is not str:
        return sampler
    raw = Path(source_file)
    path = _module_source_path(source)
    if (path is None or raw.name != "nodes_advanced_samplers.py" or path.name != "nodes_advanced_samplers.py"
            or not raw.is_absolute() or ".." in raw.parts or source_file != str(raw)
            or function.__module__ != str(raw.with_suffix(""))):
        return sampler
    from comfy.samplers import KSAMPLER
    from comfy_extras import nodes_advanced_samplers as stock

    stock_name = "comfy_extras.nodes_advanced_samplers"
    if (type(stock) is not ModuleType or sys.modules.get(stock_name) is not stock
            or vars(stock).get("__name__") != stock_name or type(vars(stock).get("__file__")) is not str):
        return sampler
    canonical = vars(stock).get("sample_euler_pp")
    if (type(sampler) is not KSAMPLER or set(vars(sampler)) != {
            "sampler_function", "extra_options", "inpaint_options"}
            or path != _module_source_path(stock)
            or not _same_euler_wrapper(function, canonical, source, stock)):
        return sampler
    result = copy(sampler)
    result.sampler_function = canonical
    return result


def _canonical_noise_for_wire(noise):
    """Rebuild stock extra-node noise under its importable canonical module.

    Comfy's extra-node loader executes ``nodes_custom_sampler.py`` under an
    absolute-path module key. Cloudpickle records that key for RandomNoise and
    DisableNoise outputs, and workers cannot import it. Rebuild only on an exact
    stock class name and source file match; any other noise object still
    pickles by reference.
    """
    cls = type(noise)
    if cls.__name__ not in ("Noise_RandomNoise", "Noise_EmptyNoise"):
        return noise
    source_module = sys.modules.get(cls.__module__)
    if source_module is None:
        return noise
    canonical = importlib.import_module("comfy_extras.nodes_custom_sampler")
    if _module_source_path(source_module) != _module_source_path(canonical):
        return noise
    canonical_cls = getattr(canonical, cls.__name__)
    if cls is canonical_cls:
        return noise
    if cls.__name__ == "Noise_RandomNoise":
        return canonical_cls(int(noise.seed))
    return canonical_cls()
