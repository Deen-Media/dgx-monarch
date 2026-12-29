"""Evidence required on the wire for one Worker-assisted decode unit."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .vae_decode_env import COMPARED, Decline, backend_flags, known_revision

SCHEMA = 4


def address(handle: Any, slot: int, context: object) -> dict[str, Any]:
    """Mesh slots follow host order. Each Fleet slot holds a separate world of one."""
    if type(slot) is not int or not 0 <= slot < handle.world:
        raise Decline("the decode slot is outside this mesh")
    if not _hex(context, 32):
        raise Decline("the driver has no valid decode context")
    if handle.setup_key is None:
        raise Decline("the mesh was stopped while this decode was under way")
    fleet = handle.setup_key[-1:] == ("fleet",)
    return {"rank": 0 if fleet else slot, "world": 1 if fleet else handle.world,
            "context": hashlib.sha256(f"{context}:{slot}".encode()).hexdigest()[:32]}


def _hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and re.fullmatch("[a-f0-9]+", value) is not None


def unit_price(vae: Any, shape: Any) -> int:
    """The bytes one call of the decoder takes for a latent of ``shape``, by ComfyUI's own price. Both sides ask here.

    ComfyUI prices one latent of a batch, for every VAE it has, and shares the free memory out by that number
    (``VAE.decode``). A unit goes through the decoder whole: a tile holds one latent, a MiniMax H3 chunk the batch.
    A price that grows with the batch by itself is not taken twice.
    """
    shape = tuple(int(size) for size in shape)
    whole = int(vae.memory_used_decode(shape, vae.vae_dtype))
    if shape[0] <= 1:
        return whole
    return max(whole, shape[0] * int(vae.memory_used_decode((1, *shape[1:]), vae.vae_dtype)))


def with_input(request: dict[str, Any], latent: Any) -> dict[str, Any]:
    """Put a unit's latent into its request, and the memory order it has here (vae_decode_plan.in_its_order)."""
    request["input"] = latent
    request["strides"] = [int(step) for step in latent.stride()]
    return request


def require_order(request: dict[str, Any]) -> None:
    """Refuse a latent that did not arrive in the memory order it was sent in: a decoder may round by that order."""
    if request.get("strides") != list(request["input"].stride()):
        raise Decline("the unit's latent did not arrive in the memory order it has on the driver")


def require_envelope(request: dict[str, Any]) -> None:
    """Bind a unit to its actor without consulting device state."""
    if type(request.get("schema")) is not int or request["schema"] != SCHEMA:
        raise Decline("the request lacks the current decode proof; update the driver and the Workers together")
    if any(type(request.get(key)) is not int for key in ("rank", "world", "unit")):
        raise Decline("the request needs integer rank, world and unit")
    if not 0 <= request["rank"] < request["world"] or request["unit"] < 0:
        raise Decline("the requested rank or unit is outside the decode plan")
    if not _hex(request.get("context"), 32):
        raise Decline("the request has no valid decode context")


def require_evidence(request: dict[str, Any]) -> None:
    """Reject missing evidence before sending a latent or loading a VAE."""
    require_envelope(request)
    census = request.get("census")
    if (not isinstance(census, dict) or not _hex(census.get("tree"), 64)
            or not all(type(k) is str and type(v) is str and v for k, v in census.items())
            or not any(k.startswith("class ") and _hex(v, 64) for k, v in census.items())):
        raise Decline("the request carries no readable decoder census")
    env = request.get("env")
    if not isinstance(env, dict) or not all(type(env.get(k)) is str and env[k] for k in COMPARED):
        raise Decline("the request lacks the complete decode environment")
    if not known_revision(env["comfy"]):
        raise Decline("the request has no known ComfyUI revision")
    flags = env.get("flags")
    local = backend_flags()
    if (not isinstance(flags, dict) or flags.keys() != local.keys()
            or flags.get("float32_matmul_precision") not in ("highest", "high", "medium")
            or any(type(flags[key]) is not type(value) for key, value in local.items())):
        raise Decline("the request lacks the driver's numerical settings")
    attention = env.get("attention")
    if not isinstance(attention, dict):
        raise Decline("the request lacks the driver's attention bindings")
    for site, binding in attention.items():
        if (type(site) is not str or not site.startswith(("global:", "attr:optimized_attention:"))
                or not isinstance(binding, dict) or not _hex(binding.get("code"), 32)
                or type(binding.get("name")) is not str or not binding["name"]
                or "registry" not in binding or (binding["registry"] is not None and type(binding["registry"]) is not str)):
            raise Decline("the request carries an unreadable attention binding")
    vae = request.get("vae")
    if not isinstance(vae, dict) or not _hex(vae.get("weight_fingerprint"), 32):
        raise Decline("the request carries no digest of the driver's VAE weights")
    if not all(type(vae.get(key)) is str and vae[key] for key in ("folder", "name", "signature", "dtype")):
        raise Decline("the request lacks the driver's VAE source or dtype")
