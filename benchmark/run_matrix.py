#!/usr/bin/env python3
"""Run benchmark cases through DGX Monarch nodes without a ComfyUI server.

Encode prompts on the driver with stock ComfyUI, render through the cluster,
and record timings, quality gates, and provenance for each case.

Run in a ComfyUI environment with Worker services available. Copy and edit
matrix.example.toml first:

    python benchmark/run_matrix.py --matrix benchmark/matrix.toml \
        --config cluster.toml [--out results.json]
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import ntpath
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

COMFY_DIR = os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ComfyUI"))
# comfy.cli_args parses argv at import time: capture this script's args now, but
# do not mutate process-global argv until main() has parsed them, so unit tests
# and other tooling can import the provenance helpers.
CLI_ARGS = sys.argv[1:]


def _git_commit(directory: str | Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else "unknown"


def _git_provenance(directory: str | Path) -> dict:
    """Commit plus working-tree state; a commit alone is not reproducible."""
    provenance = {"commit": _git_commit(directory), "dirty": "unknown", "changes": []}
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(directory), "status", "--porcelain=v1", "--untracked-files=all"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return provenance
    if result.returncode != 0:
        return provenance
    changes = [line for line in result.stdout.splitlines() if line]
    provenance.update({"dirty": bool(changes), "changes": changes})
    return provenance


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matrix_provenance(path_value: str | Path, raw: bytes) -> dict:
    """The matrix as this run parsed it: ``raw`` is what main read before the first render.

    The file can change or go while the cases render, so it is not read again.
    """
    return {
        "path": str(Path(path_value).resolve()),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        # Preserve comments, ordering, and every byte-significant setting. A
        # hash proves identity; embedded TOML remains useful if the file moves.
        "content": raw.decode("utf-8"),
    }


def _config_provenance(explicit: str) -> dict:
    try:
        from dgx_monarch.config import find_config_path

        path = find_config_path(explicit or None)
        if path is None:
            return {"path": "unknown", "size_bytes": "unknown", "sha256": "unknown"}
        return {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    except Exception:
        return {"path": "unknown", "size_bytes": "unknown", "sha256": "unknown"}


def _artifact_provenance(name: str, category: str) -> dict:
    result = {
        "name": name,
        "path": "unknown",
        "size_bytes": "unknown",
        "bounded_signature": "unknown",
        "signature_algorithm": "sha256(size + start/middle/end 1MiB), first 24 hex",
    }
    try:
        import folder_paths

        path_value = folder_paths.get_full_path(category, name)
        if not path_value:
            return result
        path = Path(path_value).resolve()
        from dgx_monarch.gate_ledger import artifact_signature

        result.update({
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "bounded_signature": artifact_signature(str(path)),
        })
    except Exception:
        pass
    return result


def _case_artifact_provenance(cases: list[dict], defaults: dict) -> dict:
    artifacts = {}
    for case in cases:
        merged = {**defaults, **case}
        name = merged.get("name", "unknown")
        unet = merged.get("unet")
        row = {
            "unet": (
                _artifact_provenance(str(unet), "diffusion_models")
                if unet
                else {"name": "unknown", "bounded_signature": "unknown"}
            ),
        }
        te = merged.get("te")
        if isinstance(te, dict) and te.get("name"):
            te_names = te["name"]
            if isinstance(te_names, list):
                row["text_encoder"] = [
                    _artifact_provenance(str(name), "text_encoders")
                    for name in te_names
                ]
            else:
                # One encoder keeps the scalar shape, so readers of
                # ``text_encoder.path`` keep working; a list appears only when
                # the matrix names several encoders.
                row["text_encoder"] = _artifact_provenance(
                    str(te_names), "text_encoders"
                )
        loras = []
        for entry in merged.get("loras", []):
            lora_name = entry.get("name") if isinstance(entry, dict) else entry
            if lora_name:
                loras.append(_artifact_provenance(str(lora_name), "loras"))
        if loras:
            row["loras"] = loras
        artifacts[name] = row
    return artifacts


def _json_safe(value):
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return str(value)


def _case_settings(case: dict, defaults: dict) -> dict:
    """The complete requested cell, not a lossy hand-picked field subset."""
    return _json_safe({**defaults, **case})


def _sampling_path(settings: dict) -> str:
    """Select the runner route; ksampler is the default."""
    path = settings.get("sampling_path", "ksampler")
    if not isinstance(path, str) or path not in {"ksampler", "flux2"}:
        raise ValueError("sampling_path must be 'ksampler' or 'flux2'")
    return path


def _route_sampling(settings: dict, *, ksampler, flux2):
    """Invoke only the selected sampling route (dependency-injected for tests)."""
    return {"ksampler": ksampler, "flux2": flux2}[_sampling_path(settings)]()


# The Init safety controls every case passes, at the node's defaults when the
# case leaves them out: a campaign cell sets all three to isolate stock FSDP.
_GOVERNED_INIT = ("auto_gate", "lora_low_rss", "slab_weights")
# Init widgets the runner sets itself: the preset from `topology`, the mode
# from --mode and the cluster.toml from --config.
_RUNNER_INIT = frozenset({"topology", "mode", "config_path"})


@functools.lru_cache(maxsize=1)
def _init_widgets() -> dict[str, tuple]:
    """DGXMonarchInit's own optional widgets a matrix case may set, by name."""
    from dgx_monarch.nodes.init import DGXMonarchInit

    optional = DGXMonarchInit.INPUT_TYPES().get("optional") or {}
    return {name: tuple(spec) for name, spec in optional.items() if name not in _RUNNER_INIT}


def _widget_value(name: str, spec: tuple, value: object) -> object:
    """``value`` as the widget ``spec`` takes it, or ValueError naming the widget."""
    kind = spec[0]
    options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if isinstance(kind, list | tuple):
        if not isinstance(value, str) or value not in kind:
            allowed = ", ".join(repr(choice) for choice in kind)
            raise ValueError(f"{name} must be one of: {allowed}")
        return value
    if kind == "BOOLEAN":
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false")
        return value
    if kind in ("INT", "FLOAT"):
        low, high = options.get("min"), options.get("max")
        allowed = int if kind == "INT" else int | float
        if (isinstance(value, bool) or not isinstance(value, allowed)
                or not math.isfinite(float(value))
                or (low is not None and value < low) or (high is not None and value > high)):
            noun = "an integer" if kind == "INT" else "a number"
            raise ValueError(f"{name} must be {noun} from {low} through {high}")
        return int(value) if kind == "INT" else float(value)
    raise ValueError(f"{name} is an Init input of type {kind}, which a matrix case cannot set")


def _init_options(settings: dict) -> dict:
    """The DGXMonarchInit options this case renders with, checked against the node.

    The three safety controls always travel. Every other Init widget travels
    when the case sets it, so a case that names an attention kernel,
    compile_dit or comfy_managed renders with it; a value the widget would not
    take is refused by name, as ComfyUI refuses it before a graph runs.
    """
    resolved = {}
    for name, spec in _init_widgets().items():
        if name not in settings and name not in _GOVERNED_INIT:
            continue
        options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        resolved[name] = _widget_value(name, spec, settings.get(name, options.get("default")))
    return resolved


# DGXMonarchLoraLoader's strength_model range.
_LORA_STRENGTH = (-100.0, 100.0)


def _lora_stack(settings: dict) -> list[tuple[str, float]]:
    """The case's LoRA stack in declaration order, as DGXMonarchLoraLoader takes it.

    An entry is a file name, at the loader's default strength 1.0, or a table
    holding `name` and an optional `strength`.
    """
    entries = settings.get("loras", [])
    if not isinstance(entries, list):
        raise ValueError("loras must be a list of file names or tables of name and strength")
    stack = []
    for entry in entries:
        if isinstance(entry, str):
            name, strength = entry, 1.0
        elif isinstance(entry, dict) and set(entry) <= {"name", "strength"}:
            name, strength = entry.get("name"), entry.get("strength", 1.0)
        else:
            raise ValueError("each loras entry is a file name or a table of name and strength")
        if not isinstance(name, str) or not name:
            raise ValueError("each loras entry needs a file name")
        low, high = _LORA_STRENGTH
        if (isinstance(strength, bool) or not isinstance(strength, int | float)
                or not math.isfinite(float(strength)) or not low <= float(strength) <= high):
            raise ValueError(f"a LoRA strength must be a finite number from {low} through {high}")
        stack.append((name, float(strength)))
    return stack


def _model_sampling_sd3_shift(settings: dict) -> float | None:
    """Validate the optional matrix-facing render-time SD3 sampling shift."""
    field = "model_sampling_sd3_shift"
    if field not in settings:
        return None
    value = settings[field]
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 100.0
    ):
        raise ValueError(f"{field} must be a finite number from 0 through 100")
    return float(value)


def _apply_model_sampling_sd3(model, settings: dict, *, patch=None):
    """Apply the optional node-equivalent SD3 patch before topology binding."""
    shift = _model_sampling_sd3_shift(settings)
    if shift is None:
        return model
    if patch is None:
        from dgx_monarch.nodes.model_sampling import DGXMonarchModelSamplingSD3

        patch = DGXMonarchModelSamplingSD3().patch
    return patch(model, shift)[0]


def _model_sampling_discrete(settings: dict) -> tuple[str, bool] | None:
    """Validate the optional Model Sampling Discrete widgets, which CogVideoX needs."""
    field = "model_sampling_discrete"
    if field not in settings:
        return None
    value = settings[field]
    if not isinstance(value, dict) or set(value) != {"sampling", "zsnr"}:
        raise ValueError(f"{field} must be a table of sampling and zsnr")
    if "model_sampling_sd3_shift" in settings:
        raise ValueError(f"set {field} or model_sampling_sd3_shift, not both")
    from dgx_monarch.model_sampling import normalize_model_sampling

    normalize_model_sampling({"kind": "discrete", **value})
    return value["sampling"], value["zsnr"]


def _apply_model_sampling_discrete(model, settings: dict):
    """Apply the optional discrete sampling node before topology binding."""
    values = _model_sampling_discrete(settings)
    if values is None:
        return model
    from dgx_monarch.nodes.model_sampling import DGXMonarchModelSamplingDiscrete

    return DGXMonarchModelSamplingDiscrete().patch(model, *values)[0]


# DGXMonarchSkipLayerGuidance's widgets as matrix keys, in the node's order.
_SLG_LAYER_KEYS = ("slg_double_layers", "slg_single_layers")
_SLG_PERCENT_KEYS = (("slg_start_percent", 0.0), ("slg_end_percent", 1.0))


def _skip_layer_guidance_settings(settings: dict) -> tuple[str, str, float, float] | None:
    """Validate the optional matrix-facing Skip Layer Guidance widgets.

    All four keys absent means no node. A missing layer list means no layers,
    not the node's "7, 8, 9" default, so a cell that sets only
    slg_single_layers skips only those; missing percents take the node's 0.0
    and 1.0.
    """
    names = (*_SLG_LAYER_KEYS, *(name for name, _default in _SLG_PERCENT_KEYS))
    if not any(name in settings for name in names):
        return None
    layers = []
    for name in _SLG_LAYER_KEYS:
        value = settings.get(name, "")
        if not isinstance(value, str) or len(value) > 256:
            raise ValueError(f"{name} must be a string of at most 256 characters")
        layers.append(value)
    percents = []
    for name, default in _SLG_PERCENT_KEYS:
        value = settings.get(name, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be a finite number from 0 through 1")
        percents.append(float(value))
    return layers[0], layers[1], percents[0], percents[1]


def _apply_skip_layer_guidance(model, settings: dict, *, patch=None):
    """Apply the optional node-equivalent Skip Layer Guidance before topology binding."""
    values = _skip_layer_guidance_settings(settings)
    if values is None:
        return model
    if patch is None:
        from dgx_monarch.nodes.skip_layer_guidance import DGXMonarchSkipLayerGuidance

        patch = DGXMonarchSkipLayerGuidance().patch
    return patch(model, *values)[0]


# Every key run_case reads beside the Init widgets. `config` and `mode` come
# from the command line.
_CASE_KEYS = frozenset({
    "name", "unet", "weight_dtype", "te", "prompt", "negative", "topology", "mode", "config",
    "width", "height", "batch", "steps", "cfg", "sampler", "scheduler", "seed", "repeats",
    "reference", "sampling_path", "guidance", "loras",
    "latent_channels", "latent_downscale", "latent_t", "model_sampling_sd3_shift",
    "model_sampling_discrete",
    *_SLG_LAYER_KEYS, *(name for name, _default in _SLG_PERCENT_KEYS),
})
# Keys one sampling route reads and the other does not. A [defaults] block can
# serve cases on both routes, so these are not refused: a row names the ones
# its route left unread under settings_not_applied, beside its settings. The
# flux2 route samples at cfg 1 off Flux2Scheduler's sigmas with the positive
# alone; the ksampler route has no guidance input.
_ROUTE_UNREAD = {"flux2": ("cfg", "negative", "scheduler"), "ksampler": ("guidance",)}
# Keys a matrix keeps for its reader that change nothing this runner measures:
# the latent route never decodes, so `vae` names the decoder a pixel harness
# beside it uses (benchmark/flux2_cross_topology_matrix.toml).
_RECORDED_ONLY_KEYS = frozenset({"vae"})


# What run_case reads without a default on either route. The ksampler route also
# needs the keys that the flux2 route leaves unread.
_REQUIRED_KEYS = ("unet", "te", "prompt", "topology", "width", "height", "steps", "sampler", "seed", "repeats")


def _require_renderable(settings: dict) -> None:
    """Refuse a case that lacks a key, a layout or a size its render needs."""
    needed = (*_REQUIRED_KEYS, *(_ROUTE_UNREAD["flux2"] if _sampling_path(settings) == "ksampler" else ()))
    if missing := [name for name in needed if name not in settings]:
        raise ValueError(f"needs {', '.join(missing)}, in the case or in [defaults]")
    from dgx_monarch.topology import PRESETS

    if settings["topology"] not in ("auto", *PRESETS):
        raise ValueError(f"topology must be one of: {', '.join(('auto', *PRESETS))}")
    for name in ("width", "height", "repeats"):
        _integer_setting(settings, name, 0, minimum=1)
    _latent_shape(settings, 1)


def _unapplied_keys(settings: dict) -> list[str]:
    """The keys a case sets that would ride into its row without reaching the render."""
    known = _CASE_KEYS | _RECORDED_ONLY_KEYS | set(_init_widgets())
    return sorted(str(key) for key in settings if key not in known)


def _require_applied(settings: dict) -> None:
    if unapplied := _unapplied_keys(settings):
        raise ValueError(
            f"case {settings.get('name')!r} sets {', '.join(unapplied)}, which run_matrix "
            "does not apply: it reads the keys benchmark/matrix.example.toml names and "
            "every DGXMonarchInit widget but topology, mode and config_path")


def _case_name_problem(name: object) -> str:
    """Why a case name cannot name its own sidecar file, or "".

    The name joins the --keep-latent-npy directory as one file name, so it must
    be one: no separator, no parent or current directory.
    """
    if not isinstance(name, str) or not name:
        return f"case name {name!r} is not a non-empty string"
    if any(mark in name for mark in ("/", "\\", "\0")) or name in (".", ".."):
        return (f"case name {name!r} is not a single file name; drop the path "
                "separators, since it names the case's latent sidecar")
    return ""


def _matrix_problems(cases: list, defaults: dict) -> list[str]:
    """Every reason the matrix cannot run, found before the first case renders."""
    problems: list[str] = []
    seen: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            problems.append(f"case {index + 1} is not a table")
            continue
        cli_only = sorted(key for key in ("mode", "config") if key in case)
        if cli_only:
            problems.append(
                f"case {case.get('name')!r} sets {', '.join(cli_only)}, which come from "
                "CLI --mode / --config, not [[case]]"
            )
        name = case.get("name")
        if problem := _case_name_problem(name):
            problems.append(problem)
        elif name in seen:
            problems.append(f"case name {name!r} is used twice; every case needs a unique name")
        else:
            seen.add(name)
        merged = _case_settings(case, defaults)
        try:
            _require_applied(merged)
        except ValueError as exc:
            problems.append(str(exc))
        # The value checks run_case applies before it renders, run here for
        # every case, so a bad value in a later case stops the matrix too.
        for check in (_sampling_path, _init_options, _lora_stack,
                      _model_sampling_sd3_shift, _model_sampling_discrete, _skip_layer_guidance_settings,
                      _require_renderable):
            try:
                check(merged)
            except ValueError as exc:
                problems.append(f"case {merged.get('name')!r}: {exc}")
    return problems


def _integer_setting(
    settings: dict, name: str, default: int, *, minimum: int
) -> int:
    value = settings.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        requirement = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{name} must be a {requirement} integer")
    return value


def _latent_downscale(settings: dict) -> int:
    return _integer_setting(settings, "latent_downscale", 8, minimum=1)


def _latent_shape(settings: dict, batch: int) -> tuple[int, ...]:
    """Resolve an image or video empty-latent shape from matrix settings."""
    channels = _integer_setting(settings, "latent_channels", 4, minimum=1)
    downscale = _latent_downscale(settings)
    temporal = _integer_setting(settings, "latent_t", 0, minimum=0)
    spatial = (settings["height"] // downscale, settings["width"] // downscale)
    if temporal:
        return (batch, channels, temporal, *spatial)
    return (batch, channels, *spatial)


def _benchmark_latent(
    settings: dict,
    batch: int,
    *,
    zeros,
    metadata_key: str,
) -> tuple[dict, int]:
    """Build the latent and retain its pixel scale for auto-topology policy."""
    downscale = _latent_downscale(settings)
    latent = {
        "samples": zeros(_latent_shape(settings, batch)),
        metadata_key: downscale,
    }
    return latent, downscale


def _latent_sha256(samples) -> str:
    """SHA-256 over the tensor's logical, contiguous raw bytes."""
    import torch

    contiguous = samples.detach().to(device="cpu").contiguous()
    byte_view = contiguous.view(torch.uint8)
    return hashlib.sha256(memoryview(byte_view.numpy())).hexdigest()


def _flux2_schedule(get_schedule, *, steps: int, width: int, height: int):
    """Call the public Flux2 scheduler surface and unwrap its first output."""
    return get_schedule(steps=int(steps), width=int(width), height=int(height))[0]


def _node_outputs(returned) -> tuple[tuple, list[str]]:
    """Split a direct node call's return into its outputs and waiver run ids.

    ComfyUI unwraps a node's UI-bearing return itself, but this runner calls
    the nodes directly. A DGX Monarch sampler returns its plain output tuple,
    or, for a render under an accuracy waiver,
    ``{"ui": {"dgxm_waiver_runs": [...]}, "result": outputs}``
    (``_sampler_result`` in src/dgx_monarch/nodes/samplers.py). The run ids
    keep only non-empty strings, as the sweep driver's ``waiver_run_ids`` does.
    """
    if not isinstance(returned, dict):
        return tuple(returned), []
    ui = returned.get("ui")
    runs = ui.get("dgxm_waiver_runs") if isinstance(ui, dict) else None
    if not isinstance(runs, list):
        runs = []
    return tuple(returned["result"]), sorted({r for r in runs if isinstance(r, str) and r})


def _topology_provenance(topology, *, sage: bool, reason: str, attention: str) -> dict:
    from dgx_monarch.nodes.common import resolve_sample_attention

    return {
        "name": topology.describe(),
        "ulysses": int(topology.ulysses),
        "ring": int(topology.ring),
        "cfg": int(topology.cfg),
        "dp": int(topology.dp),
        "fsdp": bool(topology.fsdp),
        "world": int(topology.world),
        "attention": resolve_sample_attention(attention, sage),
        "reason": reason,
    }


def _gpu_hardware() -> list[str] | str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return rows if result.returncode == 0 and rows else "unknown"


def _gpu_uuids(gpu_hardware: object) -> list[str]:
    """The raw uuid field (index 1) of each nvidia-smi CSV row: the exact
    strings sanitize_report must redact."""
    if not isinstance(gpu_hardware, list):
        return []
    uuids = []
    for row in gpu_hardware:
        if not isinstance(row, str):
            continue
        fields = [f.strip() for f in row.split(",")]
        if len(fields) >= 2 and fields[1]:
            uuids.append(fields[1])
    return uuids


def _redact_gpu_hardware(value: object) -> object:
    """nvidia-smi rows are 'name, uuid, memory.total'; keep the generic
    hardware name and memory size, redact only the uuid (field index 1)."""
    if not isinstance(value, list):
        return value
    rows = []
    for row in value:
        if not isinstance(row, str):
            rows.append(row)
            continue
        fields = [f.strip() for f in row.split(",")]
        if len(fields) >= 2:
            fields[1] = "[UUID redacted]"
        rows.append(", ".join(fields))
    return rows


_PATH_FIELDS = frozenset({"path", "comfy_dir", "config", "config_path"})
_EMBEDDED_PATH_PATTERNS = (
    re.compile(r'''(?<![A-Za-z0-9_.:/-])/(?!/)[^\s"'`<>{}\[\](),;:]+'''),
    re.compile(r'''(?<![A-Za-z0-9_.-])[A-Za-z]:\\[^\s"'`<>{}\[\](),;]+'''),
    re.compile(r'''(?<![A-Za-z0-9_.-])~[/\\][^\s"'`<>{}\[\](),;]+'''),
)


def _is_path_field(key: str) -> bool:
    return key in _PATH_FIELDS or key.endswith(("_path", "_dir"))


def _redacted_path(value: str) -> str:
    """Keep only the non-private leaf of a POSIX, Windows, or ~/ path."""
    stripped = value.rstrip("/\\")
    if not stripped:
        return "[path redacted]"
    leaf = ntpath.basename(stripped) if "\\" in stripped else os.path.basename(stripped)
    return leaf or "[path redacted]"


def _looks_private_path(value: str, *, path_field: bool) -> bool:
    if not value or value == "unknown":
        return False
    return (
        path_field
        or os.path.isabs(value)
        or ntpath.isabs(value)
        or value.startswith(("~/", "~\\"))
    ) and _redacted_path(value) != value


def _embedded_private_paths(value: str) -> list[str]:
    found = []
    for pattern in _EMBEDDED_PATH_PATTERNS:
        for match in pattern.finditer(value):
            candidate = match.group(0).rstrip(".")
            if candidate and _redacted_path(candidate) != candidate:
                found.append(candidate)
    return found


def private_path_secrets(value: object, *, _key: str = "") -> list[str]:
    """Collect path values whose private prefix sanitization must remove.

    The key-aware cases cover relative config paths as well as the absolute
    paths discovered generically. Returned values are the original strings so
    the final serialized report can be checked for exact leaks before a file is
    opened for writing.
    """
    found: list[str] = []
    if isinstance(value, dict):
        for key, sub in value.items():
            found.extend(private_path_secrets(sub, _key=str(key)))
    elif isinstance(value, list | tuple):
        for item in value:
            found.extend(private_path_secrets(item, _key=_key))
    elif isinstance(value, str):
        if _looks_private_path(value, path_field=_is_path_field(_key)):
            found.append(value)
        found.extend(_embedded_private_paths(value))
    # Longest first prevents a parent path from partially masking a child
    # before the child is replaced in free-form diagnostic strings.
    return sorted(set(found), key=lambda item: (-len(item), item))


_HOST_REDACTED = "[hostname redacted]"


def _host_names(payload: dict) -> list[str]:
    """This box's host name as the report records it, and its first label."""
    provenance = payload.get("provenance")
    host = provenance.get("host") if isinstance(provenance, dict) else None
    if not isinstance(host, str):
        return []
    names = {host, host.split(".")[0]} - {"", "localhost", _HOST_REDACTED}
    return sorted(names, key=lambda name: (-len(name), name))


def _whole_name(name: str) -> re.Pattern:
    """``name`` as a whole name: no letter, digit, underscore or hyphen on either side.

    A short host name is often a part of another word, such as the package's or
    a kernel's, and that word names no machine. Case does not count.
    """
    return re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])", re.IGNORECASE)


def _without_hosts(value: str, hosts: tuple[str, ...]) -> str:
    for name in hosts:
        value = _whole_name(name).sub(_HOST_REDACTED, value)
    return value


def string_values(value: object) -> Iterator[str]:
    """Every string in a report but its keys, which are this runner's own words and the case names.

    Without ``gpu_hardware``: its words name the GPU, and a host can be named after that.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if key != "gpu_hardware":
                yield from string_values(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from string_values(item)
    elif isinstance(value, str):
        yield value


def _redact_value(value: object, *, path_secrets: tuple[str, ...] = (), hosts: tuple[str, ...] = ()) -> object:
    if isinstance(value, dict):
        out = {}
        for key, sub in value.items():
            if key == "host" and isinstance(sub, str):
                out[key] = _HOST_REDACTED
            elif _is_path_field(str(key)) and isinstance(sub, str):
                out[key] = _without_hosts(_redacted_path(sub), hosts)
            elif key == "gpu_hardware":
                out[key] = _redact_gpu_hardware(sub)
            else:
                out[key] = _redact_value(sub, path_secrets=path_secrets, hosts=hosts)
        return out
    if isinstance(value, list):
        return [_redact_value(item, path_secrets=path_secrets, hosts=hosts) for item in value]
    if isinstance(value, str):
        # A path can be duplicated inside a diagnostic or embedded matrix
        # string under a non-path key. Redact every already-discovered private
        # path there too, rather than trusting only the field that introduced it.
        for secret in path_secrets:
            value = value.replace(secret, _redacted_path(secret))
        if _looks_private_path(value, path_field=False):
            value = _redacted_path(value)
        return _without_hosts(value, hosts)
    return value


def sanitize_report(payload: dict) -> dict:
    """Deep-copy with hostname, GPU uuid, and private path values redacted.

    The host name goes from every text value it stands in as a whole name, the
    embedded matrix and a prompt included. Keys keep their words.

    This is applied automatically before any write to a report path that is not
    gitignored, unless --no-redact overrides it. The posture is canonical in
    docs/THREAT_MODEL.md. Never mutates the input.
    """
    secrets = tuple(private_path_secrets(payload))
    redacted = _redact_value(copy.deepcopy(payload), path_secrets=secrets, hosts=tuple(_host_names(payload)))
    redacted["sanitization"] = (
        "auto-redacted (host/uuid/private paths) before non-gitignored write"
    )
    return redacted


def leaked_secrets(serialized: str, secrets: list[str]) -> list[str]:
    """Which of the given real (pre-redaction) secret strings still appear
    verbatim in serialized report text. This leak assertion backs
    sanitize_report. A redaction miss must fail before the destination is
    opened, not ship quietly or briefly touch a commit-reachable path."""
    return [s for s in secrets if s and s in serialized]


class ReportRedactionError(RuntimeError):
    def __init__(self, count: int) -> None:
        super().__init__(f"{count} forbidden secret value(s) remain after redaction")
        self.count = count


def _serialize_report(payload: dict, forbidden_secrets: list[str], hosts: Sequence[str] = ()) -> str:
    """The report as strict JSON, or a refusal. ``hosts`` are looked for as whole names in values."""
    try:
        serialized = json.dumps(payload, indent=2, allow_nan=False)
    except ValueError as exc:
        raise ReportSerializationError(
            "report contains a non-finite numeric value"
        ) from exc
    except TypeError as exc:
        raise ReportSerializationError("report contains a value JSON has no form for") from exc
    leaked = leaked_secrets(serialized, forbidden_secrets)
    leaked += [name for name in hosts if any(_whole_name(name).search(text) for text in string_values(payload))]
    if leaked:
        raise ReportRedactionError(len(leaked))
    return serialized


class ReportSerializationError(RuntimeError):
    """The report cannot be represented as strict JSON."""


def _keep_private(payload: dict, out: Path) -> str:
    """Write a report its destination must not or cannot hold where only its owner reads it.

    Beside the destination when git ignores the name there, else in the pack's
    own state folder. The renders are over by now and this is their only
    record, so it is unredacted and complete: no check applies to it.
    """
    import secrets

    text = json.dumps(payload, indent=2, default=str)
    name = f"{out.stem}.{time.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}.unredacted.json"
    folders = [Path.home() / ".local" / "state" / "dgx-monarch" / "benchmark-reports", Path(tempfile.gettempdir())]
    if _is_gitignored(out.parent / name):
        folders.insert(0, out.parent)
    failure: OSError | None = None
    for folder in folders:
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(folder / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            with os.fdopen(fd, "w") as handle:
                handle.write(text + "\n")
            return str(folder / name)
        except OSError as exc:
            failure = exc
    raise OSError(f"no folder could take the report: {failure}")


def _latent_statistics(samples) -> dict[str, float]:
    """Return finite latent statistics or refuse to attest a successful cell."""
    finite = samples.isfinite()
    if not bool(finite.all().item()):
        raise ValueError("sample latent contains a non-finite value")
    values = {
        "mean": float(samples.mean()),
        "std": float(samples.std()),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("sample latent statistics are non-finite")
    return values


def _refusal_fields(error: BaseException) -> dict[str, str]:
    """The refusal class, guard and consent kind an exception's text carries.

    A Worker refusal reaches the driver as Monarch's ActorError: the inner
    exception's message, then the whole wrapper with its remote traceback,
    are read for a refusal tag and a consent card. Only values from frozen
    vocabularies are returned: the class letter, a guard listed in
    ``refusal.GUARDS`` for that class, and a consent kind listed in
    ``gate_audit_vocab.KIND_CLASS`` for that class. A card without a tag
    gives its kind's class. Text that carries neither returns nothing.
    """
    try:
        from dgx_monarch import consent_descriptor
        from dgx_monarch.consent_observe import refusal_text
        from dgx_monarch.gate_audit_vocab import KIND_CLASS
        from dgx_monarch.refusal import GUARDS, parse_refusal_tag
    except ImportError:
        return {}
    try:
        whole = str(error)
    except Exception:  # an unreadable message carries no class
        whole = ""
    tag = kind = None
    for text in dict.fromkeys((refusal_text(error), whole)):
        tag = parse_refusal_tag(text)
        card = consent_descriptor.parse(text)
        kind = card.kind if card is not None and card.kind in KIND_CLASS else None
        if tag is not None or kind is not None:
            break
    if tag is not None:
        refusal_class = tag.refusal_class.value
    elif kind is not None:
        refusal_class = KIND_CLASS[kind]
    else:
        return {}
    fields = {"refusal_class": refusal_class}
    spec = GUARDS.get(tag.guard) if tag is not None and tag.guard else None
    if spec is not None and spec.refusal_class.value == refusal_class:
        fields["refusal_guard"] = tag.guard
    if kind is not None and KIND_CLASS[kind] == refusal_class:
        fields["consent_kind"] = kind
    return fields


def _not_available_result(
    name: str,
    case: dict,
    defaults: dict,
    error: BaseException,
) -> dict[str, object]:
    """Build a durable failure row without rendering attacker-controlled text.

    The raise site (the innermost frame's file name and line) rides beside the
    type: it names where to look without carrying the exception's message.
    A typed refusal also records ``refusal_class``, with ``refusal_guard`` and
    ``consent_kind`` when its tag or consent card names them, and its reason
    reads "refused". Those values come from the frozen refusal and consent
    vocabularies, so no free text from the exception reaches the row; a row
    without a tag or card keeps the fields above and nothing more.
    """
    site = ""
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is not None:
        site = f"{Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}"
    refused = _refusal_fields(error)
    return {
        "name": name,
        "status": "N/A",
        "reason": "refused" if refused else "case execution failed",
        "error_type": type(error).__name__,
        "error_site": site,
        **refused,
        "settings": _case_settings(case, defaults),
    }


def _is_gitignored(path: Path) -> bool:
    """Fail closed: any git/subprocess failure (no git, path outside a repo,
    binary missing) counts as not ignored, so sanitization still runs."""
    try:
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(path)],
            cwd=str(REPO), capture_output=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def encode_prompts(te_spec: dict, prompt: str, negative: str, *, encode_negative: bool = True):
    import comfy.sd as comfy_sd
    import folder_paths

    te_names = te_spec["name"] if isinstance(te_spec["name"], list) else [te_spec["name"]]
    te_paths = [folder_paths.get_full_path("text_encoders", n) for n in te_names]
    clip = comfy_sd.load_clip(
        ckpt_paths=te_paths,
        embedding_directory=None,
        clip_type=getattr(comfy_sd.CLIPType, te_spec["type"].upper()),
        model_options={},
    )
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    neg = clip.encode_from_tokens_scheduled(clip.tokenize(negative)) if encode_negative else None
    del clip
    import comfy.model_management as mm

    mm.soft_empty_cache()
    return positive, neg


def _init_tracked_mesh(
    settings: dict,
    mesh_handles: list,
    *,
    get_mesh_fn=None,
    init_node=None,
):
    """Acquire and record the headless mesh before Init can fail setup."""
    init_options = _init_options(settings)
    mode = settings.get("mode", "cluster")
    config_path = settings.get("config", "")
    if get_mesh_fn is None:
        from dgx_monarch.mesh import get_mesh as get_mesh_fn
    if init_node is None:
        from dgx_monarch.nodes.init import DGXMonarchInit

        init_node = DGXMonarchInit()

    # DGXMonarchInit obtains this exact singleton before topology setup. Do it
    # once up front so a topology/setup exception cannot strand an untracked
    # client-owned ProcMesh until the process-global atexit ordering runs.
    handle = get_mesh_fn(
        config_path=config_path,
        mode=mode,
        gpus_per_host=init_options.get("gpus_per_host", 0),
    )
    mesh_handles.append(handle)
    (mesh,) = init_node.init(
        topology=settings["topology"],
        mode=mode,
        config_path=config_path,
        **init_options,
    )
    if mesh.handle is not handle:
        # Defensive against a future Init implementation changing its cache
        # key or replacing the handle between acquisition and return.
        mesh_handles.append(mesh.handle)
    return mesh


def _fidelity_gate(samples, merged: dict, results: dict) -> dict:
    """Score one candidate against the reference cell its case names.

    Two regimes (benchmark/gates.py):
      * `reference = "<case name>"` with steps == 1: cross-topology per-step
        fidelity under the normalized floor (gates.DEFAULT_STEP_NRMS says why
        one step);
      * the same reference over more steps: the strict same-math gate.

    N/A discipline covers the gate too: a mistyped or misordered reference, or a
    reference that itself failed, fails this cell instead of skipping the
    comparison. Both sides already hold the form their own row named, because
    every case reduces its own latent as it renders, so the slice below takes
    batch row 0 of each and compares like with like.
    """
    ref_name = merged["reference"]
    ref = results.get(ref_name)
    if ref is None:
        return {
            "pass": False, "reference": ref_name,
            "detail": f"reference case {ref_name!r} not found: check its name, and list it before this case"}
    if "latent" not in ref:
        return {
            "pass": False, "reference": ref_name,
            "detail": f"reference case {ref_name!r} produced no latent (status {ref.get('status')})"}
    from gates import gate_fidelity, gate_step_fidelity

    cand_slice, ref_slice = samples[:1], ref["latent"][:1]  # batch slice 0 on both sides
    if int(merged["steps"]) == 1:
        ok, detail = gate_step_fidelity(cand_slice, ref_slice)
    else:
        ok, detail = gate_fidelity(cand_slice, ref_slice)
    return {"pass": ok, "detail": detail, "reference": ref_name}


def _sampler_node_latent(model, latent: dict, merged: dict, positive, negative,
                         sampling_cfg: float) -> dict:
    """The latent as this route's sampler node tags it before it resolves the topology.

    ``auto`` reads the tags: the sampler that keeps the unconditional pass, the
    prompt pair, and the rows of every call (nodes/render_preflight.sampler_latent).
    The row's label has to be read off the same ones, or at four Sparks it can
    name a layout the render did not run.
    """
    from dgx_monarch.adapters.flux_views import conditioning_carries_views
    from dgx_monarch.cfg_pair import text_rows_differ
    from dgx_monarch.nodes.reference_preflight import sequence_split_refused
    from dgx_monarch.nodes.render_preflight import sampler_latent

    if _sampling_path(merged) == "flux2":  # Basic Guider into Sampler Custom: one prompt, no pair
        return sampler_latent(latent, None, views=conditioning_carries_views(positive),
                              calls={"kind": "basic", "positive": positive}, cfg_value=sampling_cfg)
    return sampler_latent(
        latent, merged["sampler"], text_rows_differ(positive, negative),
        conditioning_carries_views(positive, negative),
        sequence_split_refused(model, positive, negative),
        calls={"positive": positive, "negative": negative}, cfg_value=sampling_cfg)


def run_case(
    case: dict,
    defaults: dict,
    results: dict,
    mesh_handles: list,
) -> dict:
    merged = _case_settings(case, defaults)
    _require_applied(merged)
    sampling_path = _sampling_path(merged)
    lora_stack = _lora_stack(merged)

    import torch
    from gates import scored_latent

    from dgx_monarch.nodes.common import (
        LATENT_DOWNSCALE_METADATA_KEY,
        _resolve_topology_for_latent,
    )
    from dgx_monarch.nodes.loaders import DGXMonarchLoraLoader, DGXMonarchUNETLoader
    from dgx_monarch.nodes.samplers import DGXMonarchKSampler

    name = merged["name"]
    print(f"\n=== {name} ===", flush=True)

    mesh = _init_tracked_mesh(merged, mesh_handles)
    (model,) = DGXMonarchUNETLoader().load(mesh, merged["unet"], merged.get("weight_dtype", "default"))
    # The stack a graph would chain after its loader, in declaration order.
    for lora_name, strength in lora_stack:
        (model,) = DGXMonarchLoraLoader().load_lora(model, lora_name, strength)
    model = _apply_model_sampling_discrete(model, merged)
    model = _apply_model_sampling_sd3(model, merged)
    model = _apply_skip_layer_guidance(model, merged)

    positive, negative = encode_prompts(
        merged["te"],
        merged["prompt"],
        merged["negative"] if sampling_path == "ksampler" else "",
        encode_negative=sampling_path == "ksampler",
    )
    batch = int(merged.get("batch", 1))  # dp reference cells need batch == dp degree
    latent, _downscale = _benchmark_latent(
        merged,
        batch,
        zeros=torch.zeros,
        metadata_key=LATENT_DOWNSCALE_METADATA_KEY,
    )
    sampling_cfg = float(merged["cfg"]) if sampling_path == "ksampler" else 1.0
    # Asked as the render asks it: the function the submit calls, on the latent
    # the sampler node hands it. The sampler still gets the untagged latent, and
    # tags its own copy.
    effective_topology, sage, topology_reason = _resolve_topology_for_latent(
        model, _sampler_node_latent(model, latent, merged, positive, negative, sampling_cfg),
        sampling_cfg)

    waiver_runs: set[str] = set()

    def sample_ksampler():
        (out,), runs = _node_outputs(DGXMonarchKSampler().sample(
            model, int(merged["seed"]), int(merged["steps"]), float(merged["cfg"]),
            merged["sampler"], merged["scheduler"], positive, negative, latent,
            denoise=1.0,
        ))
        waiver_runs.update(runs)
        return out

    def sample_flux2():
        import node_helpers
        from comfy_extras.nodes_custom_sampler import KSamplerSelect, RandomNoise
        from comfy_extras.nodes_flux import Flux2Scheduler

        from dgx_monarch.nodes.guiders import DGXMonarchBasicGuider
        from dgx_monarch.nodes.samplers import DGXMonarchSamplerCustom

        guided_positive = node_helpers.conditioning_set_values(
            positive, {"guidance": float(merged.get("guidance", 4.0))}
        )
        noise = RandomNoise.execute(noise_seed=int(merged["seed"]))[0]
        sampler = KSamplerSelect.execute(sampler_name=merged["sampler"])[0]
        sigmas = _flux2_schedule(
            Flux2Scheduler.execute,
            steps=int(merged["steps"]),
            width=int(merged["width"]),
            height=int(merged["height"]),
        )
        (guider,) = DGXMonarchBasicGuider().get_guider(model, guided_positive)
        (out, _denoised), runs = _node_outputs(DGXMonarchSamplerCustom().sample(
            noise, guider, sampler, sigmas, latent
        ))
        waiver_runs.update(runs)
        return out

    times = []
    samples = None
    for i in range(int(merged["repeats"])):
        t0 = time.perf_counter()
        out = _route_sampling(
            merged, ksampler=sample_ksampler, flux2=sample_flux2,
        )
        times.append(time.perf_counter() - t0)
        samples = out["samples"]
        print(f"  run {i}: {times[-1]:.1f}s", flush=True)

    # Reduce a returned cond/uncond pair before anything reads the latent, so
    # the statistics, the hash, the .npy sidecar and the gate all attest the
    # one form the row names.
    samples, latent_form = scored_latent(samples, batch, sampling_cfg)
    latent_stats = _latent_statistics(samples)
    # The last repeat's finish record: the kernels the model pins per block
    # and whether they ran, beside the widget's attention (attention_pins.py).
    from dgx_monarch.attention_pins import MODELS_FIELD, RECORD_FIELDS, describe
    from dgx_monarch.telemetry import render_progress

    last = render_progress.snapshot().get("last") or {}
    pins = {field: last.get(field) for field in RECORD_FIELDS}
    if last.get(MODELS_FIELD):  # dual-model cfg2: each model's own fields
        pins[MODELS_FIELD] = last[MODELS_FIELD]
    if pins["attention_pins"]:
        print(f"  {describe(pins)}", flush=True)
    row = {
        "name": name,
        "topology": merged["topology"],
        "world_size": mesh.world,
        "median_s": round(statistics.median(times), 2),
        "times_s": [round(t, 2) for t in times],
        "latent_form": latent_form,
        "latent_stats": latent_stats,
        "latent_sha256": _latent_sha256(samples),
        "settings": merged,
        "effective_topology": _topology_provenance(
            effective_topology,
            sage=sage,
            reason=topology_reason,
            attention=mesh.attention,
        ),
        "effective_worker_args": dict(
            mesh.handle.active_worker_args
            or mesh.handle.effective_worker_args(mesh.worker_args)
        ),
        **pins,
        "status": "ok",
    }
    if waiver_runs:  # rendered under an accuracy waiver: never exact output
        row["waiver_runs"] = sorted(waiver_runs)
    # What the loader applied, beside the request in settings: at strength 0
    # it returns the model untouched, as stock's LoRA loader does.
    if applied := [{"name": lora_name, "strength": strength}
                   for lora_name, strength in lora_stack if strength != 0.0]:
        row["loras_applied"] = applied
    if unread := sorted(key for key in _ROUTE_UNREAD[sampling_path] if key in merged):
        row["settings_not_applied"] = unread

    ref_name = merged.get("reference")
    if ref_name:
        row["fidelity_gate"] = _fidelity_gate(samples, merged, results)
        gate = row["fidelity_gate"]
        print(f"  fidelity vs {ref_name}: {'PASS' if gate['pass'] else 'FAIL'} ({gate['detail']})")
    row["latent"] = samples  # kept in-memory for reference cells; stripped before JSON
    return row


def _destination_problems(out: str, keep_dir: str) -> list[str]:
    """Why the report or the latents could not be written, found by trying both now.

    The results live in memory until the last render ends, so a path that
    cannot be written would lose them all. The latents come first, as main
    writes them first: their folder is made here, and the report may go into
    it. An existing report keeps its bytes: the trial opens it to append and
    writes nothing, and one it had to create goes again.
    """
    problems = []
    if keep_dir:
        try:
            Path(keep_dir).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=keep_dir):
                pass
        except OSError as exc:
            problems.append(f"--keep-latent-npy {keep_dir} cannot hold the latents: "
                            f"{type(exc).__name__}: {exc.strerror}")
    created = not os.path.lexists(out)
    try:
        with open(out, "a"):
            pass
        if created:
            os.unlink(out)
    except OSError as exc:
        problems.append(f"--out {out} cannot be written: {type(exc).__name__}: {exc.strerror}")
    return problems


def _save_latent_npy(results: dict[str, dict], keep_dir: str) -> None:
    """Write each case's latent as a float32 .npy sidecar before main() strips it.

    A no-op without --keep-latent-npy. A caller comparing this matrix's
    candidate leg against an independently produced reference needs the tensor,
    not just latent_sha256/latent_stats. The file holds the form the row scored,
    which the row's `latent_form` names: a cfg pair arrives already combined.
    """
    if not keep_dir:
        return
    import secrets

    import numpy as np

    out_dir = Path(keep_dir)
    for row in results.values():
        # main refuses such a name before any case runs; a caller that skips
        # main must not write outside the directory either.
        if problem := _case_name_problem(row.get("name")):
            raise ValueError(problem)
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in results.values():
        samples = row.get("latent")
        if samples is None:
            continue
        array = samples.detach().to(device="cpu").contiguous().float().numpy()
        target = out_dir / f"{row['name']}_latent.npy"
        # A new hidden sibling takes the name in one rename, so a link already
        # at the name is replaced, never written through. The file gets the
        # mode a plain open would give it (0o666 less the umask). A writer
        # killed outright leaves its sibling behind; nothing sweeps those.
        tmp = out_dir / f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.save(handle, array)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise


def _recycle_mesh_handles(handles: list) -> list[dict[str, object]]:
    """Recycle each distinct headless mesh once and return sanitized facts."""
    outcomes: list[dict[str, object]] = []
    seen: set[int] = set()
    for handle in handles:
        identity = id(handle)
        if identity in seen:
            continue
        seen.add(identity)
        try:
            recycled = bool(handle.recycle())
        except BaseException as exc:
            # Cleanup must continue across every fleet and must not serialize
            # exception reprs that may contain private endpoints or paths.
            outcomes.append({
                "recycled": False,
                "error_type": type(exc).__name__,
            })
        else:
            outcomes.append({"recycled": recycled})
    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default=str(REPO / "benchmark" / "matrix.toml"))
    parser.add_argument("--out", default=str(REPO / "benchmark" / "results.json"))
    parser.add_argument("--config", default="", help="cluster.toml used for benchmark cells")
    parser.add_argument("--mode", choices=("cluster", "local", "auto"), default="cluster")
    parser.add_argument("--no-redact", action="store_true",
        help="skip the host, GPU UUID and path redaction when --out is not gitignored "
             "(prints a warning; the report keeps the raw host name, UUIDs and paths)")
    parser.add_argument("--keep-latent-npy", default="",
        help="directory to save each case's scored latent in, as a float32 "
             "<case>_latent.npy (off by default; the JSON report is the same "
             "either way)")
    args = parser.parse_args(CLI_ARGS)

    # From here onward imports may reach comfy.cli_args. Hide the benchmark's
    # flags so Comfy sees only the program name, as a headless driver does.
    sys.argv = [sys.argv[0]]
    repo_src = str(REPO / "src")
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    if COMFY_DIR not in sys.path:
        sys.path.insert(0, COMFY_DIR)

    sys.path.insert(0, str(REPO / "benchmark"))
    from dgx_monarch.config_schema import ClusterConfigError, home_path

    try:
        args.matrix = home_path(args.matrix, "--matrix")
    except ClusterConfigError as exc:
        parser.error(str(exc))
    matrix_bytes = args.matrix.read_bytes()
    matrix = tomllib.loads(matrix_bytes.decode("utf-8"))

    raw_defaults = matrix.get("defaults", {})
    if isinstance(raw_defaults, dict):
        cli_in_defaults = sorted(key for key in ("mode", "config") if key in raw_defaults)
        if cli_in_defaults:
            print(
                f"[defaults] sets {', '.join(cli_in_defaults)}, which come from "
                "CLI --mode / --config, not the matrix file",
                file=sys.stderr,
            )
            return 2
    defaults = {**raw_defaults, "config": args.config, "mode": args.mode}
    results: dict[str, dict] = {}
    mesh_handles: list = []
    cases = matrix.get("case", [])
    if not isinstance(cases, list) or not cases:
        print("the matrix needs at least one case", file=sys.stderr)
        return 2
    # Every case is checked before the first renders: a name that is not one
    # file name, or a key run_case would record without applying, stops the
    # matrix here rather than after hours of renders. So does a destination
    # that cannot be written.
    if problems := (_matrix_problems(cases, defaults)
                    or _destination_problems(args.out, args.keep_latent_npy)):
        for problem in problems:
            print(problem, file=sys.stderr)
        return 2
    interrupted: BaseException | None = None
    try:
        for case in cases:
            name = case["name"]
            try:
                results[name] = run_case(
                    case, defaults, results, mesh_handles=mesh_handles,
                )
            except Exception as exc:  # N/A discipline: record, do not silently skip
                # Exception strings can contain private endpoints, paths,
                # credentials, or model names. Keep durable and console
                # diagnostics typed and content-free.
                results[name] = _not_available_result(name, case, defaults, exc)
                print(f"  N/A: {type(exc).__name__}", flush=True)
    except BaseException as exc:  # Ctrl-C and the like: raised again once the finished rows are kept
        interrupted = exc
    finally:
        mesh_cleanup = _recycle_mesh_handles(mesh_handles)
    if interrupted is not None and not results:
        raise interrupted  # nothing to keep, and an earlier report stays as it is

    latents_lost = False
    try:
        _save_latent_npy(results, args.keep_latent_npy)
    except OSError as exc:
        # A disk that filled during the renders costs the sidecars, not the report.
        latents_lost = True
        print(f"--keep-latent-npy: not every latent was saved: {type(exc).__name__}: "
              f"{exc.strerror}", file=sys.stderr)
    for row in results.values():
        row.pop("latent", None)
    def version(name: str) -> str:
        try:
            from importlib.metadata import version as package_version

            return package_version(name)
        except Exception:
            return "missing"

    repo_git = _git_provenance(REPO)
    comfy_git = _git_provenance(COMFY_DIR)
    host = socket.gethostname()
    gpu_hardware = _gpu_hardware()
    payload = {
        "provenance": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            # repo_commit and comfy_commit repeat the commits in repo_git and
            # comfy_git, for readers that read only the scalar fields.
            "repo_commit": repo_git["commit"],
            "comfy_commit": comfy_git["commit"],
            "repo_git": repo_git,
            "comfy_git": comfy_git,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "host": host,
            "comfy_dir": COMFY_DIR,
            "matrix": _matrix_provenance(args.matrix, matrix_bytes),
            "config": _config_provenance(args.config),
            "mode": args.mode,
            "gpu_hardware": gpu_hardware,
            "case_artifacts": _case_artifact_provenance(cases, defaults),
            "versions": {name: version(name) for name in
                         ("dgx-monarch", "torch", "torchmonarch", "xfuser", "yunchang")},
            "mesh_cleanup": mesh_cleanup,
        },
        "results": list(results.values()),
    }
    if interrupted is not None:
        payload["provenance"]["interrupted"] = {
            "error_type": type(interrupted).__name__,
            "cases_finished": len(results), "cases_planned": len(cases),
        }
    code = _write_report(payload, args.out, redact=not args.no_redact)
    if interrupted is not None:
        raise interrupted
    if code:
        return code

    failed = [r for r in results.values()
              if r.get("fidelity_gate", {}).get("pass") is False or r["status"] == "N/A"]
    if any(not outcome.get("recycled") for outcome in mesh_cleanup):
        failed.append({"status": "mesh cleanup failed"})
    return 1 if failed or latents_lost else 0


def _write_report(payload: dict, out: str, *, redact: bool) -> int:
    """Write the report and return 0, or keep it privately, say where and why, and return 3."""

    out_path = Path(out).resolve()
    ignored = _is_gitignored(out_path)
    to_write = payload
    if ignored:
        pass  # gitignored destination: full fidelity (docs/THREAT_MODEL.md)
    elif not redact:
        print(f"WARNING: --no-redact: writing un-redacted hostname/UUID/paths to "
              f"a non-gitignored path ({out_path})", file=sys.stderr)
    else:
        to_write = sanitize_report(payload)

    forbidden_secrets: list[str] = []
    hosts: list[str] = []
    if to_write is not payload:
        forbidden_secrets = [*_gpu_uuids(payload["provenance"]["gpu_hardware"]), *private_path_secrets(payload)]
        hosts = _host_names(payload)
    try:
        serialized = _serialize_report(to_write, forbidden_secrets, hosts)
    except ReportRedactionError as exc:
        problem = f"{exc.count} secret value(s) remain despite sanitize_report; destination was not written"
    except ReportSerializationError as exc:
        problem = f"{exc}; destination was not written"
    else:
        try:
            with open(out, "w") as f:
                f.write(serialized)
                f.write("\n")
            print(f"\nwrote {out}")
            return 0
        except OSError as exc:
            problem = f"{out} cannot be written: {type(exc).__name__}: {exc.strerror}"
    print(f"REPORT FAILURE: {problem}. The report with every row, unredacted and readable only by "
          f"you, is in {_keep_private(payload, out_path)}", file=sys.stderr)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
