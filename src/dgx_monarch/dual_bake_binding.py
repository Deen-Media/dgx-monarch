"""Pure wire checks for a stock, two-slot bake.

A canonical string freezes the inputs across RPCs. It does not prove a Gate
outcome or a file open. The driver checks current Gate evidence separately.
Each Worker also compares its own pending core, receipt and current opens.
"""
from __future__ import annotations

import json
import math
from typing import Any

from . import __version__, config_schema, refusal
from .gate_dual_identity import dual_artifact_signature, dual_combo_key
from .gate_ledger import GATE_PROTOCOL_VERSION, artifact_set_signature
from .h3_context_windows import normalize_context_windows
from .mesh_safety import ArtifactBindingError
from .model_sampling import normalize_model_sampling
from .skip_layer_guidance import normalize_skip_layer_guidance

BINDING = "_dgxm_dual_bake_binding"
_LIMIT = 1 << 20
_PAIR = {"specs", "artifact_sets", "gate_token"}
_CONTEXT = {"active_context", "setup_key", "worker_args_key"}
_OPERATION = {"render_id", "setup_generation"}
_CORE = _PAIR | _CONTEXT | _OPERATION | {"version", "requested_context"}
_COMMON = {"worker_args", "resolved_topology", "world", "resolved_attention", "sync_ulysses"}
_PHYSICAL = {"mesh_mode", "config_source", "config_fingerprint", "hosts", "gpus_per_host", "runtime"}
_REQUESTED = _COMMON | _PHYSICAL | {"topology_preset", "attention"}
_RECEIPT = _OPERATION | {"rank", "world", "slots", "backend", "placement", "nonce", "local_identity"}


def _require(ok: bool) -> None:
    if not ok:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "missing, inconsistent or unsupported dual bake evidence." + refusal.BINDING_ALTERNATIVE))


def _fields(obj: Any, names: set[str]) -> None:
    _require(type(obj) is dict and obj.keys() == names)


def _positive(value: Any, maximum: int) -> None:
    _require(type(value) is int and 0 < value <= maximum)


def _hex(value: Any, size: int) -> None:
    _require(type(value) is str and len(value) == size and all(c in "0123456789abcdef" for c in value))


def _text(value: Any) -> None:
    _require(type(value) is str and bool(value.strip()) and "\0" not in value)


def canonical(value: Any) -> str:
    """Bound native inputs before encoding. Never coerce a key, tuple or custom value."""
    nodes, chars = 32768, _LIMIT

    def visit(item: Any, depth: int) -> None:
        nonlocal nodes, chars
        nodes -= 1
        _require(depth <= 24 and nodes >= 0)
        if type(item) is str:
            chars -= len(item)
            _require(chars >= 0)
            item.encode("utf-8", "strict")
        elif type(item) is dict:
            _require(len(item) <= 4096)
            for key, child in item.items():
                _require(type(key) is str)
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif type(item) is list:
            _require(len(item) <= 4096)
            for child in item:
                visit(child, depth + 1)
        elif type(item) is int:
            _require(item.bit_length() <= 64)
        elif type(item) is float:
            _require(math.isfinite(item))
        else:
            _require(item is None or type(item) is bool)

    try:
        visit(value, 0)
        encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except ArtifactBindingError:
        raise
    except (ValueError, TypeError, RuntimeError) as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "invalid dual bake data." + refusal.BINDING_ALTERNATIVE)) from exc
    _require(len(encoded) <= _LIMIT)
    return encoded


def _read(text: str) -> dict:
    _require(type(text) is str and len(text) <= _LIMIT and text.isascii())
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "invalid dual bake encoding." + refusal.BINDING_ALTERNATIVE)) from exc
    # Repeated names, alternate escapes, negative integer zero and trailing
    # whitespace all disappear on re-encoding. Reject each such difference.
    _require(type(obj) is dict and canonical(obj) == text)
    return obj


def _slot(spec: dict, identity: dict) -> None:
    required = {"unet_name", "options", "loras"}
    optional = {"model_sampling", "skip_layer_guidance", "context_windows"}
    _require(type(spec) is dict and required <= spec.keys() <= required | optional)
    _text(spec["unet_name"])
    _require(type(spec["options"]) is dict)
    try:
        normalize_model_sampling(spec.get("model_sampling"))
        normalize_skip_layer_guidance(spec.get("skip_layer_guidance"))
        if "context_windows" in spec:
            _require(normalize_context_windows(spec["context_windows"]) is not None)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "invalid dual bake model settings." + refusal.BINDING_ALTERNATIVE)) from exc
    stack = spec["loras"]
    _require(type(stack) is list and len(stack) < 4096)
    names = [("diffusion_models", spec["unet_name"])]
    for entry in stack:
        _fields(entry, {"name", "strength"})
        _text(entry["name"])
        _require(type(entry["strength"]) in (int, float))
        names.append(("loras", entry["name"]))
    _fields(identity, {"comfy", "digest", "artifacts"})
    _hex(identity["comfy"], 12)
    items = identity["artifacts"]
    _require(type(items) is list and len(items) == len(names))
    for item, expected in zip(items, names, strict=True):
        _fields(item, {"kind", "name", "signature"})
        _require((item["kind"], item["name"]) == expected)
        _hex(item["signature"], 24)
    _require(identity["digest"] == artifact_set_signature(item["signature"] for item in items).current)


def _policy(args: dict) -> None:
    _require(type(args) is dict and args.get("lora_low_rss") is False
             and args.get("comfy_managed", False) is False
             and args.get("safetensors_backend", "pread") == "pread"
             and not args.keys() & config_schema.DRIVER_ONLY_KEYS)
    checked = args.copy()
    if "family_override" in checked:
        _text(checked.pop("family_override"))
    try:
        config_schema.validate_worker_args(checked)
    except config_schema.ClusterConfigError as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "invalid dual bake worker policy." + refusal.BINDING_ALTERNATIVE)) from exc


def _requested(requested: dict) -> None:
    _fields(requested, _REQUESTED)
    _policy(requested["worker_args"])
    _require(requested["mesh_mode"] in ("local", "cluster") and type(requested["sync_ulysses"]) is bool)
    for field in ("attention", "resolved_attention", "topology_preset", "config_source", "config_fingerprint"):
        _text(requested[field])
    runtime = requested["runtime"]
    _fields(runtime, {"torch", "cuda", "xfuser"})
    for build in runtime.values():
        _text(build)
    _positive(requested["hosts"], config_schema.MAX_CLUSTER_HOSTS)
    _positive(requested["gpus_per_host"], config_schema.MAX_GPUS_PER_HOST)
    world = requested["world"]
    _positive(world, config_schema.MAX_WORLD_SIZE)
    topo = requested["resolved_topology"]
    _fields(topo, {"ulysses", "ring", "cfg", "dp", "fsdp"})
    for name in ("ulysses", "ring", "cfg", "dp"):
        _positive(topo[name], world)
    _require(topo["fsdp"] is False and topo["cfg"] == 1
             and topo["ulysses"] * topo["ring"] * topo["dp"] == world
             and requested["hosts"] * requested["gpus_per_host"] == world)


def _pair(data: dict, requested: dict) -> None:
    _requested(requested)
    specs, sets, token = data["specs"], data["artifact_sets"], data["gate_token"]
    _require(type(specs) is list and len(specs) == 2 and type(sets) is list and len(sets) == 2)
    for spec, identity in zip(specs, sets, strict=True):
        _slot(spec, identity)
    _require(any(spec["loras"] for spec in specs))
    _require(type(token) is list and len(token) == 7 and all(type(value) is str for value in token))
    _require(token[0] == dual_combo_key(*specs) and token[1] == dual_artifact_signature(sets).current
             and token[2] == sets[0]["comfy"] == sets[1]["comfy"]
             and token[5:] == [str(GATE_PROTOCOL_VERSION), __version__])
    _hex(token[4], 64)
    rest = requested["worker_args"].copy()
    del rest["lora_low_rss"]
    variants = ({**rest, "lora_low_rss": True}, {**rest, "lora_low_rss": "auto"}, rest)
    _require(any(token[3] == canonical({**requested, "worker_args": args}) for args in variants))


def _candidate(text: str) -> dict:
    data = _read(text)
    _fields(data, _PAIR | {"context"})
    _pair(data, data["context"])
    return data


def candidate_sets(candidate: str) -> list[dict]:
    return _candidate(candidate)["artifact_sets"]


def _check_core(data: dict) -> None:
    _fields(data, _CORE)
    _require(type(data["version"]) is int and data["version"] == 1)
    _positive(data["setup_generation"], (1 << 63) - 1)
    _hex(data["render_id"], 32)
    requested = data["requested_context"]
    _pair(data, requested)
    # A normal stock fallback may disable slab after the Gate lookup. No
    # other adjustment to the requested policy can inherit that lookup.
    args = {**requested["worker_args"], "slab_weights": False}
    expected = {key: requested[key] for key in _COMMON}
    expected.update(worker_args=args, mode="stock")
    _require(canonical(data["active_context"]) == canonical(expected))
    topo = requested["resolved_topology"]
    key = [topo[k] for k in ("ulysses", "ring", "cfg", "dp", "fsdp")]
    key.extend([requested["world"], requested["attention"], requested["sync_ulysses"]])
    _require(canonical(data["setup_key"]) == canonical(key))
    # MeshHandle._worker_args_key uses display strings. The exact typed
    # comparison above remains necessary even with an equal setup key.
    _require(data["worker_args_key"] == [[k, str(v)] for k, v in sorted(args.items())])


def core_parts(core: str) -> dict:
    data = _read(core)
    _check_core(data)
    return data


def _facts(data: dict, specs: list, artifact_sets: list, context: dict,
           render_id: str, setup_generation: int) -> None:
    expected = {name: data[name] for name in _CONTEXT}
    _require(canonical(context) == canonical(expected)
             and canonical(specs) == canonical(data["specs"])
             and canonical(artifact_sets) == canonical(data["artifact_sets"])
             and type(render_id) is str and render_id == data["render_id"]
             and type(setup_generation) is int and setup_generation == data["setup_generation"])


def core(candidate: str, *, specs: list, artifact_sets: list, context: dict,
         render_id: str, setup_generation: int) -> str:
    data = _candidate(candidate)
    _fields(context, _CONTEXT)
    data["requested_context"] = data.pop("context")
    data.update(context, version=1, render_id=render_id, setup_generation=setup_generation)
    encoded = canonical(data)
    validate_core(encoded, specs=specs, artifact_sets=artifact_sets, context=context,
                  render_id=render_id, setup_generation=setup_generation)
    return encoded


def validate_core(core: str, *, specs: list, artifact_sets: list, context: dict,
                  render_id: str, setup_generation: int) -> None:
    _facts(core_parts(core), specs, artifact_sets, context, render_id, setup_generation)


def _receipt(data: dict, row: dict, rank: int) -> None:
    _fields(row, _RECEIPT)
    world = data["active_context"]["world"]
    _require(type(rank) is int and 0 <= rank < world
             and type(row["rank"]) is int and row["rank"] == rank
             and type(row["world"]) is int and row["world"] == world
             and type(row["setup_generation"]) is int and row["setup_generation"] == data["setup_generation"]
             and row["render_id"] == data["render_id"] and row["slots"] == ["cond", "uncond"]
             and row["backend"] == "pread" and row["placement"] == "both")
    _hex(row["nonce"], 32)
    _hex(row["local_identity"], 64)


def validate_receipt(core: str, receipt: dict, *, rank: int) -> None:
    _receipt(core_parts(core), _read(canonical(receipt)), rank)


def _split(data: dict) -> tuple[dict, list[dict]]:
    rows = data.pop("rank_receipts", None)
    _check_core(data)
    _require(type(rows) is list and len(rows) == data["active_context"]["world"])
    for rank, row in enumerate(rows):
        _receipt(data, row, rank)
    _require(len({row["nonce"] for row in rows}) == len(rows))
    return data, rows


def parts(binding: str) -> tuple[str, list[dict]]:
    data, rows = _split(_read(binding))
    return canonical(data), rows


def bound_specs(binding: str) -> list[dict]:
    return _split(_read(binding))[0]["specs"]


def driver_candidate(proof: str, *, specs: list, artifact_sets: list, context: dict,
                     render_id: str, setup_generation: int) -> tuple[dict, bool]:
    """Recover the original Gate query before or after receipt collection."""
    data = _read(proof)
    sealed = "rank_receipts" in data
    if sealed:
        _split(data)
    else:
        _check_core(data)
    _facts(data, specs, artifact_sets, context, render_id, setup_generation)
    return {"context": data["requested_context"], **{key: data[key] for key in _PAIR}}, sealed


def seal(core: str, *, rank_receipts: list | tuple) -> str:
    data = core_parts(core)
    _require(type(rank_receipts) in (tuple, list) and len(rank_receipts) == data["active_context"]["world"])
    encoded = canonical({**data, "rank_receipts": list(rank_receipts)})
    _split(_read(encoded))
    return encoded


def validate(binding: str, *, specs: list, artifact_sets: list, context: dict,
             render_id: str, setup_generation: int, rank: int | None = None,
             local_identity: str | None = None) -> None:
    data, rows = _split(_read(binding))
    _facts(data, specs, artifact_sets, context, render_id, setup_generation)
    if rank is not None or local_identity is not None:
        _require(type(rank) is int and 0 <= rank < len(rows) and type(local_identity) is str
                 and local_identity == rows[rank]["local_identity"])
