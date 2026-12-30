"""Driver side of the Worker-assisted VAE decode RPC (DESIGN.md section 5.6).

Each unit is one ``vae_decode`` call on one rank, dispatched through
``mesh_setup.dispatch_endpoint`` under the decode's render session and the
READY setup token, and awaited through ``MeshHandle._await_or_evict``, so a
dead actor evicts the fleet as on every other path and a slow one only times
out. The endpoint is setup-bound and outside the ambiguous-mutation set: a
decode that times out may still finish on its rank, but it changes nothing a
later render reads except the rank's resident decode VAE, which ``status()``
reports and ``clear_vram`` drops.

What crosses the wire, per unit: the unit's latent as a CPU tensor in the
VAE's dtype (the cast the stock decode function makes first) and in the memory
order it has on this driver, which the Worker compares, the VAE's folder,
name, artifact signature, header metadata and dtype, a digest of its weights
mapped onto its file (vae_decode_env.weight_fingerprint), the output dtype, the
driver's decode environment (vae_decode_env.describe) and its census of the
VAE's code (vae_decode_census.census), which the reply echoes. The request for
a MiniMax H3 chunk also says how many tiles the driver decodes in each call
(vae_decode_h3_tiles.py). The reply carries the decoded unit as a CPU
tensor in the dtype the stock function returns: the output dtype for a tile,
the VAE dtype for an H3 chunk canvas.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from . import driver_exit, mesh_setup
from .vae_decode_protocol import SCHEMA, address, require_evidence, with_input
from .vae_decode_schedule import CensusMismatch, PlainDecline, ReplyCheck

ENDPOINT = "vae_decode"

# The first unit a rank takes may include building its VAE from disk.
FIRST_UNIT_TIMEOUT_S = 600.0
UNIT_TIMEOUT_S = 300.0
# Decoded replies a rank finished wait on the driver until the stock loop
# reaches them, beside the decode's own output buffer. This caps their bytes,
# reserved at claim (vae_decode_schedule.UnitBoard): about twelve MiniMax H3
# chunk canvases at 1344x768 in fp16 or bf16, against the ten a 362-frame
# clip leaves on a remote rank when both ranks decode at the same pace.
REPLY_BUDGET_BYTES = 2 << 30


def vae_source(vae: Any, *, digest: bool = True) -> dict[str, Any] | str:
    """The file a Worker loads to hold the driver's VAE, or why there is none.

    ComfyUI's VAELoader records ``(comfy.sd.load_vae_patcher, (path, metadata,
    device))`` on the VAE's patcher as its reload factory. A VAE from a
    checkpoint or built in memory has no such record and stays on the driver.
    The source carries a digest of the weights the driver decodes with, mapped
    onto that file (``vae_decode_env.weight_fingerprint``). The digest reads
    every byte of the VAE, so the route opens with ``digest=False``, which
    makes only the cheap checks, and takes the digest where it builds the
    first unit request.
    """
    init = getattr(getattr(vae, "patcher", None), "cached_patcher_init", None)
    if not isinstance(init, tuple) or len(init) != 2 or not isinstance(init[1], tuple) or not init[1]:
        return "the VAE did not come from a VAE loader file, so no Worker can load the same bytes"
    factory, args = init
    if getattr(factory, "__name__", "") != "load_vae_patcher":
        return "the VAE did not come from a VAE loader file, so no Worker can load the same bytes"
    # ComfyUI's VAE Compute Dtype node clones the VAE and patches its compute
    # dtype over the weights the loader built. A Worker builds its VAE in the
    # one dtype sent here, so its weights may round differently.
    patched = (getattr(vae.patcher, "object_patches", None) or {}).get("manual_cast_dtype")
    if patched is not None:
        return (f"the VAE Compute Dtype node set this VAE to compute in {patched} over the loader's "
                "weights, and a Worker builds its VAE in one dtype, so the decode stays here")
    # Patches on the VAE's patcher change the weights it decodes with; under
    # DynamicVRAM they apply at each cast, where no digest of the held weights
    # sees them, and a Worker loads the file without them.
    if getattr(vae.patcher, "patches", None):
        return "the VAE carries weight patches a Worker would not apply, so the decode stays here"
    from .vae_decode_census import pending_transforms

    if pending_transforms(vae):
        return "the VAE loader may transform weights at each cast, so the decode stays here"
    # The loader joined a vae folder and the name its widget lists, so the name is the path under
    # that folder as written. Links are not resolved: a symlinked file or folder, or a second name
    # for a file, keeps the name a Worker resolves in its own folder and checks by signature. The
    # text serves for the name only; the signature reads the loader's own path, as the OS
    # resolves it, which is the file Load VAE opened.
    opened = str(args[0])
    path = os.path.abspath(opened)
    metadata = args[1] if len(args) > 1 and isinstance(args[1], dict) else None
    import folder_paths

    for folder in ("vae", "vae_approx"):
        for root in folder_paths.get_folder_paths(folder):
            relative = os.path.relpath(path, os.path.abspath(root))
            # Only a ".." part leaves the folder; a name such as "..old.safetensors" stays in it.
            if relative.split(os.sep)[0] != os.pardir and not os.path.isabs(relative):
                from .gate_artifacts import artifact_signature

                signature = artifact_signature(opened)
                if signature in ("unreadable", "unstable"):
                    return f"the VAE file's identity is {signature} on this host"
                source = {"folder": folder, "name": relative.replace(os.sep, "/"),
                          "signature": signature, "metadata": metadata,
                          "dtype": str(getattr(vae, "vae_dtype", ""))}
                if not digest:
                    return source
                from .vae_decode_env import Decline, weight_fingerprint

                try:
                    weights = weight_fingerprint(vae, opened, f"{folder}/{source['name']}")
                except Decline as decline:
                    return f"no Worker can prove it holds this VAE's weights: {decline}"
                return {**source, "weight_fingerprint": weights.digest}
    return "the VAE file is outside ComfyUI's vae folders, so the Workers cannot name it"


def weighed_source(vae: Any) -> dict[str, Any] | str:
    """``vae_source`` with the digest, or why there is none.

    The route takes it inside the split, past the guard that keeps a failed
    plan on the driver, so any error here is a reason the decode stays on the
    driver and never fails the user's decode, logged as one WARNING per error
    kind, for every VAE alike, until the driver reads a VAE's source again. A
    cancel or an exit (``BaseException``) passes through.
    """
    from .vae_decode_env import forget, said, warn_once

    try:
        source = vae_source(vae)
    except Exception as exc:
        detail = said(exc)
        warn_once("the VAE source", exc, f"the driver could not read its VAE's source and digest ({detail})")
        return f"no Worker can prove it holds this VAE's weights: taking its digest failed ({detail})"
    if isinstance(source, dict):
        forget("the VAE source")
    return source


def _driver_gpu_index() -> int:
    """The physical GPU this ComfyUI process decodes on."""
    try:
        import comfy.model_management as mm

        index = int(getattr(mm.get_torch_device(), "index", 0) or 0)
    except Exception:
        index = 0
    visible = [entry.strip() for entry in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if entry.strip()]
    if index < len(visible) and visible[index].isdigit():
        return int(visible[index])
    return index


def remote_ranks(handle: Any) -> list[int]:
    """Every rank whose GPU is not this driver's own.

    The driver decodes its own share, so a rank that shares its GPU (the
    driver host's Worker) takes none: it would only compete for the same GPU
    and add a transfer. Hosts follow cluster.toml order, as setup numbers them.
    """
    from .monarch_policy_io import driver_host

    world = int(getattr(handle, "world", 0) or 0)
    per_host = max(1, int(getattr(handle, "gpus_per_host", 1) or 1))
    config = getattr(handle, "config", None)
    hosts = [getattr(host, "name", "") for host in (getattr(config, "hosts", ()) or ())]
    try:
        here = driver_host(config) if hosts else ""
    except Exception:
        here = ""
    gpu = _driver_gpu_index()
    remote = []
    for rank in range(world):
        host_index, gpu_index = divmod(rank, per_host)
        on_driver_host = (not hosts) or (host_index < len(hosts) and hosts[host_index] == here and bool(here))
        if not (on_driver_host and gpu_index == gpu):
            remote.append(rank)
    return remote


def _worker(handle: Any, rank: int) -> Any:
    per_host = max(1, int(handle.gpus_per_host))
    coords = {"gpus": rank % per_host}
    if "hosts" in list(handle.workers.extent.labels):
        coords["hosts"] = rank // per_host
    return handle.workers.slice(**coords)


def request_base(kind: str, source: dict[str, Any], env: dict[str, Any],
                 output_dtype: Any) -> dict[str, Any]:
    """Every field of a unit request but the unit index and its latent."""
    return {"schema": SCHEMA, "kind": kind, "vae": dict(source), "env": dict(env), "context": os.urandom(16).hex(),
            "output_dtype": None if output_dtype is None else str(output_dtype)}


def sender(handle: Any, token: Any, base: dict[str, Any], inputs: Any) -> Callable[[int, int], Any]:
    """``send(rank, unit)``: dispatch one unit without waiting for it.

    ``inputs[unit]`` is read here, on the sending pump's thread, once the unit is claimed: the
    route hands inputs that are built at that read and not kept (vae_decode_plan.AtClaim).
    """

    def send(rank: int, unit: int) -> Any:
        driver_exit.refuse_new_call()
        request = {**base, **address(handle, rank, base.get("context")), "unit": unit}
        require_evidence(request)
        worker = _worker(handle, rank)
        with_input(request, inputs[unit])
        return mesh_setup.dispatch_endpoint(
            handle, ENDPOINT, lambda: getattr(worker, ENDPOINT).call_one(request), setup_token=token)

    return send


def waiter(handle: Any) -> Callable[[Any, float], Any]:
    """``wait(future, timeout_s)``: the reply, with a dead actor evicting the fleet."""

    def wait(future: Any, timeout_s: float) -> Any:
        return handle._await_or_evict(future, timeout_s)

    return wait


def acceptor(expected_dtype: Any, expected_shape: Callable[[int], tuple[int | None, ...]], *,
             census: str, differs: Callable[[str], None] | None = None,
             rank: int, world: int, context: str,
             ) -> Callable[[Any, int], str | None]:
    """Check a reply before the loop may use it: an ``ok`` CPU tensor of the asked unit's dtype and shape.

    ``accept(reply, asked)`` takes the unit the pump sent. A reply counts only
    when it names that unit as a plain integer, so a reply made for another
    unit never fills this one, and the shape it must have is the asked
    unit's. ``expected_shape(unit)`` gives every dimension the plan knows;
    None is a dimension only the model knows (a tile's decoded size).

    ``census`` is the digest of the code census the request carried
    (vae_decode_census.py). A reply counts only when it echoes that digest;
    one that echoes another is a Worker holding other VAE code, and
    ``differs`` is told why.
    """
    def accept(reply: Any, asked: int) -> str | None:
        if (type(reply) is not dict or any(type(key) is not str for key in reply)
                or type(reply.get("schema")) is not int or reply["schema"] != SCHEMA):
            return "the rank answered without the current decode proof; update the driver and the Workers together"
        if type(reply.get("rank")) is not int or reply["rank"] != rank:
            return "the reply names a different rank"
        if type(reply.get("world")) is not int or reply["world"] != world:
            return "the reply names a different world"
        if type(reply.get("context")) is not str or reply["context"] != context:
            return "the reply belongs to another decode"
        host = reply.get("host")
        where = f"rank {rank} on {host if type(host) is str else 'unknown'}"
        unit = reply.get("unit")
        if type(unit) is not int or unit != asked:
            label = "<invalid>"
            if (unit is None or type(unit) is str or type(unit) is bool or type(unit) is float
                    or (type(unit) is int and unit.bit_length() <= 64)):
                label = repr(unit)
            return f"{where} answered for unit {label} where unit {asked} was asked"
        if type(census) is not str or not census:
            return "the driver has no code census for this reply"
        reason = reply.get("reason")
        reason = reason if type(reason) is str else ""
        echoed = reply.get("census")
        if "census" in reply and (type(echoed) is not str or echoed != census):
            return CensusMismatch(f"{where} cannot decode with this driver's VAE code: "
                                  f"{reason or 'its code census differs'}")
        if reply.get("ok") is False:
            # An early refusal can precede taking the census. A reply carrying
            # an output despite its refusal is not a plain decline.
            why = f"{where} declined: {reason or 'no reason given'}"
            return why if "output" in reply else PlainDecline(why)
        if reply.get("ok") is not True:
            return f"{where} returned an invalid success flag"
        if "census" not in reply:
            return (f"{where} answered without the code census this driver sent; "
                    "update the driver and the Workers together")
        import torch

        output = reply.get("output")
        if not isinstance(output, torch.Tensor) or output.device.type != "cpu":
            return f"{where} returned no CPU tensor"
        if expected_dtype is not None and output.dtype != expected_dtype:
            return f"{where} returned {output.dtype}, the stock decode returns {expected_dtype}"
        shape = expected_shape(asked)
        got = tuple(int(n) for n in output.shape)
        if len(got) != len(shape) or any(want is not None and want != have for want, have in zip(shape, got, strict=True)):
            return f"{where} returned shape {got} for unit {asked}, expected {shape}"
        return None

    return accept if differs is None else ReplyCheck(accept, differs)
