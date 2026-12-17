"""Independent, in-memory examples for the dual bake wire consumers."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

from dgx_monarch import gate_ledger
from dgx_monarch.gate_dual_identity import dual_artifact_signature, dual_combo_key


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def signature(name):
    return hashlib.sha256(name.encode()).hexdigest()[:24]


def _identity(spec):
    artifacts = [{"kind": "diffusion_models", "name": spec["unet_name"]}]
    artifacts.extend({"kind": "loras", "name": entry["name"]} for entry in spec["loras"])
    for item in artifacts:
        item["signature"] = signature(item["name"])
    digest = gate_ledger.artifact_set_signature(item["signature"] for item in artifacts).current
    return {"artifacts": artifacts, "digest": digest, "comfy": "abcd1234abcd"}


def example(world=2):
    """Supply independent copies so drift in one receiver never edits its oracle."""
    specs = [
        {"unet_name": "base.sft", "options": {"dtype": "fp16"},
         "loras": [{"name": "one.sft", "strength": 0.5}]},
        {"unet_name": "other.sft", "options": {"dtype": "bf16"},
         "loras": [{"name": "two.sft", "strength": 1.0}, {"name": "three.sft", "strength": 0.25}]},
    ]
    sets = [_identity(spec) for spec in specs]
    policy = {"lora_low_rss": False, "slab_weights": False}
    topology = {"ulysses": world, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False}
    active = {"worker_args": policy, "resolved_topology": topology, "world": world,
              "resolved_attention": "TORCH_FLASH", "sync_ulysses": True}
    requested = {**active, "mesh_mode": "local", "config_source": "local",
                 "config_fingerprint": "local", "hosts": 1, "gpus_per_host": world,
                 "runtime": {"torch": "1", "cuda": "none", "xfuser": "1"},
                 "attention": "TORCH_FLASH", "topology_preset": "local"}
    winning = {**requested, "worker_args": {**policy, "lora_low_rss": True}}
    token = [dual_combo_key(*specs), dual_artifact_signature(sets).current,
             sets[0]["comfy"], canonical(winning), "a" * 64,
             str(gate_ledger.GATE_PROTOCOL_VERSION), gate_ledger.__version__]
    candidate = canonical({"specs": specs, "artifact_sets": sets, "context": requested, "gate_token": token})
    context = {"active_context": {**active, "mode": "stock"},
               "setup_key": [world, 1, 1, 1, False, world, "TORCH_FLASH", True],
               "worker_args_key": [["lora_low_rss", "False"], ["slab_weights", "False"]]}
    operation = {"render_id": "a" * 32, "setup_generation": 3}
    facts = {"specs": specs, "artifact_sets": sets, "context": context, **operation}
    core = {"version": 1, "specs": specs, "artifact_sets": sets, "requested_context": requested,
            "gate_token": token, **context, **operation}
    receipts = [
        {"rank": rank, "world": world, **operation, "slots": ["cond", "uncond"],
         "backend": "pread", "placement": "both", "nonce": f"{rank + 1:032x}",
         "local_identity": hashlib.sha256(f"local {rank}".encode()).hexdigest()}
        for rank in range(world)
    ]
    request = {"model": specs[0], "uncond_model": specs[1], "sage_kernel": "TORCH_FLASH",
               "sync_ulysses": True, "_dgxm_render_id": operation["render_id"],
               "_dgxm_normal_residency_mode": "stock", "_dgxm_artifact_sets": sets,
               "_dgxm_dual_bake_candidate": candidate, "_dgxm_in_place_bake_proven": True}
    return SimpleNamespace(candidate=candidate, core=canonical(core),
                           binding=canonical({**core, "rank_receipts": receipts}),
                           request=deepcopy(request), receipts=receipts,
                           context=deepcopy(context), facts=deepcopy(facts))
