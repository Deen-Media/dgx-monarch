"""Exact effective kernel-scope tokens and safetensors header pin preflight.

Keeps authority keys distinct across widget Sol taus, pinned Sol taus, pinned
INT8, mixed pin sets, and Spark kept shares without rounding display values.
Standard library and ``safetensors_header`` only at module scope so driver
consent paths never import torch.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from . import render_models
from .log import get_logger

log = get_logger(__name__)

SOL_ATTN_KIND: Final = "waive-known-wrong:sol-attn"
SOL_KERNEL_PREFIX: Final = "SOL_ATTN_TAU"
SOL_SELECTABLE_KERNELS: Final = ("SOL_ATTN_TAU0.6", "SOL_ATTN_TAU0.7", "SOL_ATTN_TAU1.0")
PIN_CONFIG_SUFFIX: Final = ".comfy_attention.config"
MAX_PIN_CONFIG_BYTES: Final = 65536
_FSDP_CLEARED_KINDS: Final = frozenset({"bf16", "fp16"})


class SafetensorsPinReadError(ValueError):
    """A ``.comfy_attention.config`` tensor in a safetensors file could not be safely decoded."""


def exact_float_token(value: float) -> str:
    """Return an unrounded, exact round-trip decimal representation for a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"kernel parameter must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"kernel parameter must be finite, got {value!r}")
    return "0.0" if numeric == 0.0 else repr(numeric)


def is_widget_sol_kernel(name: object) -> bool:
    return isinstance(name, str) and name.startswith(SOL_KERNEL_PREFIX)


def widget_sol_scope(kernel_or_tau: str | float) -> str:
    """Canonical authority token for a widget Sol-Attn selection."""
    if isinstance(kernel_or_tau, str):
        if not kernel_or_tau.startswith(SOL_KERNEL_PREFIX):
            raise ValueError(f"{kernel_or_tau!r} is not a widget sol-attn kernel name")
        tau = float(kernel_or_tau[len(SOL_KERNEL_PREFIX):])
    else:
        tau = float(kernel_or_tau)
    return f"widget:sol_attn:tau={exact_float_token(tau)}"


def pin_entry_scope(
    kernel: str,
    *,
    tau: float | None = None,
    spark_ratio: float | None = None,
    keep_percent: float | None = None,
) -> str:
    """Canonical authority token for one pinned attention kernel with exact unrounded parameters."""
    if not isinstance(kernel, str) or not kernel:
        raise ValueError("pinned attention kernel name must be a non-empty string")
    if kernel == "comfy_kitchen_spark":
        ratio = spark_ratio
        if ratio is None and keep_percent is not None:
            ratio = float(keep_percent) / 100.0
        if ratio is not None:
            return f"pin:{kernel}:keep_ratio={exact_float_token(ratio)}"
        return f"pin:{kernel}"
    if tau is not None:
        return f"pin:{kernel}:tau={exact_float_token(tau)}"
    if spark_ratio is not None or keep_percent is not None:
        ratio = spark_ratio if spark_ratio is not None else float(keep_percent) / 100.0  # type: ignore[arg-type]
        return f"pin:{kernel}:keep_ratio={exact_float_token(ratio)}"
    return f"pin:{kernel}"


def block_pin_scope(pin: Any) -> str:
    """Canonical authority token for a ``BlockPin`` instance."""
    return pin_entry_scope(
        pin.kernel,
        tau=pin.tau,
        spark_ratio=getattr(pin, "spark_ratio", None),
        keep_percent=pin.keep,
    )


def pins_scope(pins: Iterable[Any], *, exact_kernels: frozenset[str] = frozenset()) -> str:
    """Canonical authority token for the effective set of approximate pinned kernels."""
    tokens = sorted({
        block_pin_scope(pin)
        for pin in pins
        if getattr(pin, "kernel", None) not in exact_kernels
    })
    return "+".join(tokens)


def scope_from_label(label: str) -> str:
    """Parse a formatted ``BlockPin.label`` into the canonical ``pin:...`` scope token."""
    parts = label.split(" ", 1)
    kernel = parts[0]
    if len(parts) == 2:
        param = parts[1]
        if param.startswith("tau="):
            try:
                return pin_entry_scope(kernel, tau=float(param[4:]))
            except ValueError:
                pass
        elif param.startswith("keep=") and param.endswith("%"):
            try:
                return pin_entry_scope(kernel, keep_percent=float(param[5:-1]))
            except ValueError:
                pass
    return pin_entry_scope(kernel)


def _canonical_pin_path(tensor_name: str) -> str:
    base = tensor_name[:-len(".config")]
    if base.startswith("model."):
        base = base[len("model."):]
    if not base.startswith("diffusion_model."):
        base = f"diffusion_model.{base}"
    return base


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise SafetensorsPinReadError(f"duplicate JSON key {key!r} in comfy_attention config")
        out[key] = value
    return out


def _reject_non_finite(token: str) -> Any:
    raise SafetensorsPinReadError(f"non-finite JSON constant {token!r} in comfy_attention config")


def _check_finite_json(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise SafetensorsPinReadError(f"non-finite JSON number {value!r} in comfy_attention config")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite_json(item)


@dataclass(frozen=True, slots=True)
class SlotPinScope:
    """One model slot's predicted safetensors pin summary bound to its own artifact stack."""

    slot: str
    unet_name: str
    options: Mapping[str, Any]
    loras: tuple[Any, ...]
    summary: Any
    pinned_by: str | None = None


def read_safetensors_pin_configs(path: str, *, lora: bool = False) -> dict[str, Any]:
    """Read a file's bounded uint8 JSON pin configs; of a ``lora``, only those ComfyUI stages."""
    from .attention_pins_source import lora_pin_paths
    from .safetensors_header import (
        SafetensorsFileIdentity,
        _read_exact,
        open_regular_file,
        read_safetensors_header,
    )

    header = read_safetensors_header(path)
    paths = lora_pin_paths(header.tensors) if lora else {
        name: _canonical_pin_path(name) for name in header.tensors if name.endswith(PIN_CONFIG_SUFFIX)}
    if not paths:
        return {}
    fd = open_regular_file(path)
    try:
        if SafetensorsFileIdentity.from_stat(os.fstat(fd)) != header.file_identity:
            raise SafetensorsPinReadError(f"{os.path.basename(path)}: file changed before pin read")
        configs: dict[str, Any] = {}
        for name, canonical in sorted(paths.items()):
            desc = header.tensors[name]
            if desc.dtype != "U8" or desc.nbytes <= 0 or desc.nbytes > MAX_PIN_CONFIG_BYTES:
                raise SafetensorsPinReadError(
                    f"{os.path.basename(path)}: invalid comfy_attention config tensor {name!r}"
                )
            raw = _read_exact(fd, desc.start, desc.nbytes)
            if len(raw) != desc.nbytes:
                raise SafetensorsPinReadError(f"{os.path.basename(path)}: truncated pin tensor {name!r}")
            try:
                parsed = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_no_duplicate_keys,
                    parse_constant=_reject_non_finite,
                )
                _check_finite_json(parsed)
            except SafetensorsPinReadError:
                raise
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise SafetensorsPinReadError(
                    f"{os.path.basename(path)}: malformed comfy_attention JSON in {name!r}"
                ) from exc
            if canonical in configs:
                raise SafetensorsPinReadError(
                    f"{os.path.basename(path)}: duplicate comfy_attention config path {canonical!r}"
                )
            configs[canonical] = parsed
        after_fd = SafetensorsFileIdentity.from_stat(os.fstat(fd))
        after_path = SafetensorsFileIdentity.from_stat(os.stat(path))
        if after_fd != header.file_identity or after_path != header.file_identity:
            raise SafetensorsPinReadError(f"{os.path.basename(path)}: file changed during pin read")
        return configs
    finally:
        os.close(fd)


def _configs_to_pins(configs: Mapping[str, Any], *, _spark_check: Any = None) -> dict[str, Any]:
    from . import attention_pins, attention_pins_source

    check = attention_pins_source.spark_checker() if _spark_check is None else _spark_check
    out: dict[str, Any] = {}
    for mod_path, cfg in configs.items():
        pin = attention_pins.header_block_pin(cfg, _spark_check=check)
        if pin is not None:
            out[mod_path] = pin
    return out


def _file_pin_configs(path: str | None, *, lora: bool = False) -> dict[str, Any]:
    """The pin configs of one file, as every reader here judges it: none in a file without a safetensors header."""
    return read_safetensors_pin_configs(str(path), lora=lora) if _is_safetensors(path) else {}


def file_has_approximate_pin(path: str, *, lora: bool = False) -> bool:
    """Whether ``path`` carries an approximate attention pin (unreadable headers fail closed as True)."""
    from . import attention_pins

    try:
        configs = _file_pin_configs(path, lora=lora)
    except Exception:
        return True
    if not configs:
        return False
    pins = _configs_to_pins(configs)
    return any(pin.kernel not in attention_pins.EXACT_KERNELS for pin in pins.values())


def _is_safetensors(path: str | None) -> bool:
    return isinstance(path, str) and path.lower().endswith((".safetensors", ".sft"))


def _slot_header_pins(
    ckpt_path: str | None,
    lora_paths: Sequence[str],
    *,
    fsdp: bool,
    quant_kind: str,
) -> tuple[dict[str, Any], bool]:
    """Return ``(effective_pins_by_path, checkpoint_only)`` predicted from safetensors headers."""
    from . import attention_pins, attention_pins_source

    check = attention_pins_source.spark_checker()
    pins = _configs_to_pins(_file_pin_configs(ckpt_path), _spark_check=check)
    cleared_by_fsdp = fsdp and quant_kind in _FSDP_CLEARED_KINDS
    if cleared_by_fsdp:
        pins = {p: replace(pin, cleared=True, bound=False) for p, pin in pins.items()}
    checkpoint_only = True
    for lora_path in lora_paths:
        lora_configs = _file_pin_configs(lora_path, lora=True)
        if not lora_configs:
            continue
        checkpoint_only = False
        for mod_path, cfg in lora_configs.items():
            pin = attention_pins.header_block_pin(cfg, _spark_check=check)
            if pin is None:
                pins.pop(mod_path, None)
            else:
                pins[mod_path] = pin
    return pins, checkpoint_only


def _sniff_quant_kind(path: str | None) -> str:
    if not _is_safetensors(path):
        return ""
    try:
        from .adapters.detect import sniff_checkpoint

        return str(sniff_checkpoint(str(path))[1] or "")
    except Exception:
        return ""


def _resolve_model_files(unet_name: object, loras: Sequence[Any] | None) -> tuple[str | None, tuple[str, ...]]:
    if not isinstance(unet_name, str) or not unet_name:
        return None, ()
    try:
        import folder_paths
    except ImportError:
        return None, ()

    from .consent_stack_identity import resolve_lora_paths

    path = folder_paths.get_full_path("diffusion_models", unet_name)
    lora_paths = resolve_lora_paths(loras)
    return (str(path) if path else None), lora_paths


def _build_pin_summary(pins: Sequence[Any], *, checkpoint_only: bool) -> Any | None:
    from . import attention_pins

    if not pins:
        return None
    kernels: dict[str, int] = {}
    live: dict[str, int] = {}
    dropped: dict[str, int] = {}
    live_pins_list: list[Any] = []
    for pin in pins:
        kernels[pin.label] = kernels.get(pin.label, 0) + 1
        if pin.cleared:
            dropped[attention_pins.DROPPED_FSDP] = dropped.get(attention_pins.DROPPED_FSDP, 0) + 1
        else:
            live[pin.label] = live.get(pin.label, 0) + 1
            live_pins_list.append(pin)
    return attention_pins.PinSummary(
        kernels=kernels, running=dict(live), dropped=dropped, live=live,
        checkpoint_only=checkpoint_only,
        live_pins=tuple(live_pins_list), running_pins=tuple(live_pins_list),
    )


def predict_request_pin_scopes(
    model: Any,
    request: Mapping[str, Any] | None,
    topo: Any,
    world: object,
) -> list[SlotPinScope]:
    """Predict per-slot ``SlotPinScope`` entries from safetensors headers before Worker load.

    Each slot (cond and uncond) stays bound to its own checkpoint and LoRA stack so
    dual-model renders cannot share or bypass one slot's file identity with the other's.
    A second model that the render does not run gets no entry.
    Unreadable or malformed pin headers raise ``SafetensorsPinReadError``.
    """
    sp = int(getattr(topo, "ulysses", 1) or 1) * int(getattr(topo, "ring", 1) or 1)
    if sp > 1:
        return []
    fsdp = bool(getattr(topo, "fsdp", False))
    cond_name = str(getattr(model, "unet_name", "") or "")
    cond_options = getattr(model, "options", None) or {}
    cond_loras_spec = tuple(getattr(model, "loras", ()) or ())
    try:
        cond_path, cond_loras = _resolve_model_files(cond_name, cond_loras_spec)
        cond_pins, cond_own = _slot_header_pins(
            cond_path, cond_loras, fsdp=fsdp, quant_kind=_sniff_quant_kind(cond_path)
        )
        uncond_pins: dict[str, Any] = {}
        uncond_own = True
        uncond_name: str | None = None
        uncond_options: Mapping[str, Any] = {}
        uncond_loras_spec: tuple[Any, ...] = ()
        if isinstance(request, Mapping) and render_models.second_model_runs(request):
            uncond_spec = request["uncond_model"]
            uncond_name = str(uncond_spec["unet_name"])
            uncond_options = uncond_spec.get("options") or {}
            uncond_loras_spec = tuple(uncond_spec.get("loras") or ())
            uncond_path, uncond_loras = _resolve_model_files(uncond_name, uncond_loras_spec)
            uncond_pins, uncond_own = _slot_header_pins(
                uncond_path, uncond_loras, fsdp=fsdp, quant_kind=_sniff_quant_kind(uncond_path)
            )
    except SafetensorsPinReadError:
        raise
    except Exception as exc:
        raise SafetensorsPinReadError(f"failed to read safetensors attention pins: {exc}") from exc

    out: list[SlotPinScope] = []
    if cond_pins:
        summary = _build_pin_summary(list(cond_pins.values()), checkpoint_only=cond_own)
        if summary is not None:
            out.append(SlotPinScope("cond", cond_name, cond_options, cond_loras_spec, summary, None))
    if uncond_name and uncond_pins:
        summary = _build_pin_summary(list(uncond_pins.values()), checkpoint_only=uncond_own)
        if summary is not None:
            out.append(SlotPinScope(
                "uncond", uncond_name, uncond_options, uncond_loras_spec, summary, uncond_name,
            ))
    return out


def predict_request_pin_summary(
    model: Any,
    request: Mapping[str, Any] | None,
    topo: Any,
    world: object,
) -> tuple[Any | None, str | None]:
    """Predict ``(PinSummary, pinned_by)`` from safetensors headers before Worker load."""
    entries = predict_request_pin_scopes(model, request, topo, world)
    return (entries[0].summary, entries[0].pinned_by) if entries else (None, None)


def predicted_request_sol_targets(
    model: Any,
    request: Mapping[str, Any] | None,
    topo: Any,
    world: object,
) -> list[tuple[str, str, Mapping[str, Any], tuple[Any, ...], str]]:
    """Return ``[(slot, unet_name, options, loras, kernel_scope), ...]`` for waiver stamping."""
    sp = int(getattr(topo, "ulysses", 1) or 1) * int(getattr(topo, "ring", 1) or 1)
    attention = request.get("sage_kernel") if isinstance(request, Mapping) else None
    if not attention:
        attention = getattr(getattr(model, "mesh", None), "attention", None)
    if is_widget_sol_kernel(attention) and sp >= 2:
        try:
            scope = widget_sol_scope(str(attention))
        except ValueError:
            return []
        return [(item.slot, item.unet_name, item.options, item.loras, scope)
                for item in render_models.models_that_run(model, request)]
    if sp <= 1:
        alone = isinstance(world, int) and not isinstance(world, bool) and world < 2
        targets: list[tuple[str, str, Mapping[str, Any], tuple[Any, ...], str]] = []
        for entry in predict_request_pin_scopes(model, request, topo, world):
            if alone and entry.summary.checkpoint_only:
                continue
            scope = entry.summary.approximate_scope(alone=alone)
            if scope:
                targets.append((entry.slot, entry.unet_name, entry.options, entry.loras, scope))
        return targets
    return []


def predicted_request_sol_kernels(
    model: Any,
    request: Mapping[str, Any] | None,
    topo: Any,
    world: object,
) -> tuple[str, ...]:
    """Return ordered unique ``waive-known-wrong:sol-attn`` kernel scopes for a dispatch."""
    scopes: list[str] = []
    for _slot, _unet, _opts, _loras, scope in predicted_request_sol_targets(model, request, topo, world):
        if scope not in scopes:
            scopes.append(scope)
    return tuple(scopes)


def predicted_request_sol_kernel(
    model: Any,
    request: Mapping[str, Any] | None,
    topo: Any,
    world: object,
) -> str | None:
    """Return the exact ``waive-known-wrong:sol-attn`` kernel scope for a dispatch, or None."""
    scopes = predicted_request_sol_kernels(model, request, topo, world)
    return scopes[0] if scopes else None


def loader_defers_for_waiver_preflight(
    model: Any,
    topo: Any,
    world: object,
    *,
    lora_names: Sequence[str] = (),
) -> bool:
    """True when an eager loader must defer to render-time waiver preflight."""
    sp = int(getattr(topo, "ulysses", 1) or 1) * int(getattr(topo, "ring", 1) or 1)
    attention = getattr(getattr(model, "mesh", None), "attention", None)
    if is_widget_sol_kernel(attention) and sp >= 2:
        return True
    if sp <= 1:
        try:
            summary, _ = predict_request_pin_summary(model, None, topo, world)
        except SafetensorsPinReadError:
            return True
        alone = isinstance(world, int) and not isinstance(world, bool) and world < 2
        if summary is not None and not (alone and summary.checkpoint_only):
            if summary.approximate_scope(alone=alone):
                return True
        if lora_names:
            try:
                import folder_paths

                for name in lora_names:
                    path = folder_paths.get_full_path("loras", name)
                    if path and file_has_approximate_pin(str(path), lora=True):
                        return True
            except Exception:
                return True
    return False
