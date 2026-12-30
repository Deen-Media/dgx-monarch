"""Worker side of Worker-assisted VAE decode (DESIGN.md section 5.6).

``vae_decode`` decodes one unit the driver planned: a latent tile of
ComfyUI's ``tiled_scale_multidim`` loop, or one MiniMax H3 temporal chunk. It
runs on the GPU thread under the actor's lock, so it never overlaps a render,
and it never raises: a unit this rank cannot decode exactly comes back as a
decline with its reason, and the driver decodes it instead.

What the actor may hold: one VAE, the last one a decode asked for, built from
this host's own copy of the file the driver's VAE came from (same name, same
artifact signature, a file that did not change during the load) with the
driver's dtype, whose weights at that dtype hash to the digest the driver sent
(vae_decode_env.weight_fingerprint); a request without one is declined, and a
held VAE whose digest differs is loaded again. It is placed on the GPU directly,
outside ComfyUI's model manager, so loading it can never evict the resident
DiT. Its load is priced against MemAvailable before any byte is read, and each
unit's working set before it runs, both with the absolute host floor; a price
that does not fit is a decline. ``status()`` reports it, and ``clear_vram`` (at
level soft or hard), ``unload`` and a teardown that releases models drop it, so the
driver's own free-before-refusing step reclaims it like any other reloadable
cache.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from monarch.actor import concurrent_endpoint

from ..log import get_logger
from ..restart_words import RESTART
from ..transfer_utils import failure_summary
from ..vae_decode_code import NoCensus
from ..vae_decode_env import Decline, adopted, describe, kitchen, mismatches, qualified
from ..vae_decode_flags import chosen
from ..vae_decode_h3_tiles import asked, held_to
from ..vae_decode_host_memory import pretouched_cpu
from ..vae_decode_piece import Changed, decoder_kept, random_state_kept
from ..vae_decode_protocol import SCHEMA, require_envelope, require_evidence, require_order, unit_price
from ..vae_decode_pythons import unlike_driver, unproven
from ..vae_decode_stock import review_worker

log = get_logger(__name__)


KINDS = ("multidim", "h3_chunk")
# Set where torch met an out-of-memory error in a unit and did not raise it (_same_plans). Process lifetime, like
# the plan that torch may have kept for that convolution.
_OTHER_PLANS = threading.Event()
# torch's count of those errors after the last unit, for status(): None before the first unit. Process lifetime.
_COUNTED: dict[str, int | str | None] = {"num_ooms": None}
_FOLDERS = ("vae", "vae_approx")
_GIB = float(1 << 30)


@dataclass
class ResidentVae:
    """The one VAE an actor holds for decode, and what it was built from."""

    key: tuple
    vae: Any
    label: str
    bytes: int
    dtype: str
    env: dict
    load_s: float
    weight_fingerprint: str = ""


@dataclass(frozen=True)
class UnitRequest:
    """One validated request off the wire."""

    kind: str
    unit: int
    input: Any
    folder: str
    name: str
    signature: str
    metadata: dict | None
    dtype: Any
    output_dtype: Any
    env: dict
    weight_fingerprint: str = ""
    piece: bool = False  # the driver compares this decode and uses it for nothing else (vae_decode_piece.py)
    tiles: list[int] | None = None  # MiniMax H3 only: how many the driver decodes in each call (vae_decode_h3_tiles.py)


class VaeDecodeMixin:
    """Actor endpoint surface for Worker-assisted VAE decode."""

    _gpu_lock: Any
    _on_gpu: Any

    @concurrent_endpoint
    async def vae_decode(self, request: dict) -> dict:
        """Decode one planned unit, or decline it; never raises (vae_decode_route.py)."""
        async with self._gpu_lock:
            return await self._on_gpu(run, self, request)


def _dtype(text: object) -> Any:
    import torch

    name = str(text).rsplit(".", 1)[-1]
    value = getattr(torch, name, None)
    if not isinstance(value, torch.dtype) or not value.is_floating_point:
        raise Decline(f"{text!r} names no floating dtype")
    return value


def _validated(request: object) -> UnitRequest:
    import torch

    if not isinstance(request, dict):
        raise Decline("the request is not a decode unit")
    kind = request.get("kind")
    vae = request.get("vae")
    tensor = request.get("input")
    env = request.get("env")
    if kind not in KINDS or not isinstance(vae, dict) or not isinstance(env, dict):
        raise Decline("the request names no known unit kind, VAE or environment")
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
        raise Decline("the unit's latent must arrive as a CPU tensor")
    folder, name = vae.get("folder"), vae.get("name")
    if folder not in _FOLDERS or not isinstance(name, str) or not name or os.path.isabs(name) or ".." in name.split("/"):
        raise Decline("the request's VAE name is not a plain name under the vae folders")
    require_evidence(request)
    require_order(request)
    digest = vae["weight_fingerprint"]
    metadata = vae.get("metadata")
    output_dtype = request.get("output_dtype")
    return UnitRequest(
        kind=str(kind), unit=int(request.get("unit", -1)), input=tensor, folder=str(folder), name=name,
        signature=str(vae.get("signature", "")), metadata=metadata if isinstance(metadata, dict) else None,
        dtype=_dtype(vae.get("dtype")), output_dtype=None if output_dtype is None else _dtype(output_dtype),
        env=env, weight_fingerprint=digest, piece=request.get("piece") is True,
        tiles=asked(request) if kind == "h3_chunk" else None)


def _available_bytes() -> int:
    from ..capacity_memory import read_meminfo

    meminfo = read_meminfo()
    available = (meminfo or {}).get("MemAvailable")
    if not isinstance(available, int):
        raise Decline("MemAvailable cannot be read on this host, so no VAE load is priced")
    return available


def _require_room(worker: Any, need: int, what: str) -> None:
    """Refuse a step that would leave less than the host floor (or the operator's reserve)."""
    from ..capacity_floor import ABSOLUTE_HOST_FLOOR_BYTES

    try:
        reserve = int(float(getattr(worker, "uma_reserve_gb", 0.0) or 0.0) * _GIB)
    except (TypeError, ValueError):
        reserve = 0
    keep = max(ABSOLUTE_HOST_FLOOR_BYTES, reserve)
    available = _available_bytes()
    if need + keep > available:
        _empty_cache()  # memory that an earlier unit or a sampler left idle in this process
        available = _available_bytes()
    if need + keep > available:
        raise Decline(f"not enough memory to {what}: {need / _GIB:.1f} GiB plus a {keep / _GIB:.1f} GiB "
                      f"floor against {available / _GIB:.1f} GiB available")


def _metadata_digest(metadata: dict | None) -> str:
    payload = json.dumps(metadata or {}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _load(worker: Any, spec: UnitRequest) -> ResidentVae:
    """Build this host's copy of the driver's VAE and place it on the GPU."""
    from ..capacity_fit import STOCK_LOAD_TRANSIENT_FACTOR
    from ..gate_artifacts import artifact_signature
    from ..safetensors_header import SafetensorsFileIdentity
    from ..vae_decode_env import said, weight_fingerprint
    from .comfy_bridge import resolve_model_path

    try:
        path = resolve_model_path(spec.folder, spec.name)
    except FileNotFoundError as exc:
        raise Decline(str(exc)) from exc
    try:
        before = os.stat(path)
    except OSError as exc:
        raise Decline(f"this host could not stat {spec.folder}/{spec.name}: {said(exc)}") from exc
    if artifact_signature(path) != spec.signature:
        raise Decline(f"this host's {spec.folder}/{spec.name} is not the driver's file (artifact signature differs)")
    # A stock load holds the file and its host copy together before placement.
    _require_room(worker, int(before.st_size * STOCK_LOAD_TRANSIENT_FACTOR), "load the VAE")
    started = time.perf_counter()
    import comfy.sd
    import comfy.utils

    state = comfy.utils.load_torch_file(path)
    try:
        after = os.stat(path)
    except OSError as exc:
        raise Decline(f"this host's {spec.folder}/{spec.name} changed during load: {said(exc)}") from exc
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        raise Decline(f"this host's {spec.folder}/{spec.name} changed between signature check and load")
    vae = comfy.sd.VAE(sd=state, metadata=spec.metadata, dtype=spec.dtype)
    del state
    vae.throw_exception_if_invalid()
    built = qualified(type(vae.first_stage_model))
    if built != spec.env.get("vae_class"):
        raise Decline(f"this host built {built} where the driver has {spec.env.get('vae_class')}")
    try:
        weights = weight_fingerprint(vae, path, f"{spec.folder}/{spec.name}")
    except Decline as decline:
        raise Decline(f"this host cannot prove its {spec.folder}/{spec.name} holds the driver's weights: "
                      f"{decline}") from decline
    if weights.identity != SafetensorsFileIdentity.from_stat(before):
        raise Decline(f"this host's {spec.folder}/{spec.name} changed between load and digest")
    loaded_fp = weights.digest
    if loaded_fp != spec.weight_fingerprint:
        raise Decline(f"this host's {spec.folder}/{spec.name} loaded weights that differ from the driver's VAE "
                      f"({weights.compared()})")
    size = int(vae.model_size())
    _require_room(worker, size, "place the VAE")
    # Placed directly rather than through load_models_gpu: ComfyUI's manager
    # frees memory by unloading other models, and the DiT must stay resident.
    vae.patcher.patch_model(device_to=vae.device, lowvram_model_memory=0, load_weights=True)
    try:
        placed = weight_fingerprint(vae, path, f"{spec.folder}/{spec.name}").digest
    except Decline:
        from .failure import _note_poison_if_context_dead

        _note_poison_if_context_dead(worker)  # this digest reads placed weights, so its error can be the GPU's
        raise
    if placed != loaded_fp:
        raise Decline(f"placing {spec.folder}/{spec.name} on this host's GPU changed its weights, as a custom node may do")
    return ResidentVae(
        key=(spec.folder, spec.name, spec.signature, str(spec.dtype), _metadata_digest(spec.metadata)),
        vae=vae, label=f"{spec.folder}/{spec.name}", bytes=size, dtype=str(spec.dtype),
        env=describe(vae), load_s=time.perf_counter() - started, weight_fingerprint=loaded_fp)


def _resident(worker: Any, spec: UnitRequest) -> tuple[ResidentVae, bool]:
    key = (spec.folder, spec.name, spec.signature, str(spec.dtype), _metadata_digest(spec.metadata))
    held: ResidentVae | None = getattr(worker, "_vae_resident", None)
    if held is not None and held.key == key and held.weight_fingerprint == spec.weight_fingerprint:
        return held, False
    drop_resident(worker)
    worker._vae_resident = _load(worker, spec)
    log.info("VAE decode: loaded %s (%s, %.1f GiB) in %.1f s for Worker-assisted decode",
             worker._vae_resident.label, worker._vae_resident.dtype,
             worker._vae_resident.bytes / _GIB, worker._vae_resident.load_s)
    return worker._vae_resident, True


def _decode(worker: Any, held: ResidentVae, spec: UnitRequest) -> Any:
    import torch

    vae = held.vae
    fsm = vae.first_stage_model
    if spec.kind == "h3_chunk" and (getattr(fsm, "noncausal", False) or getattr(vae, "not_video", False)):
        # The driver declines these (vae_decode_families.py); a driver without that check meets this.
        raise Decline("this MiniMax H3 VAE decodes the whole clip or a single frame, so it has no chunk to decode")
    _require_room(worker, unit_price(vae, spec.input.shape), "decode the unit")
    import comfy.model_management as mm

    device_context = getattr(mm, "cuda_device_context", None)
    with (torch.inference_mode(), adopted(fsm, spec.env),
          random_state_kept(vae.device) if spec.piece else nullcontext()):
        try:
            review_worker(worker, vae, spec)
        except NoCensus as exc:
            raise Decline(str(exc)) from exc
        latent = spec.input.to(vae.device)
        with (_same_plans(vae.device), _one_formula(mm),
              device_context(vae.device) if device_context is not None else nullcontext()):
            try:
                with decoder_kept(fsm, "a unit"), held_to(fsm, spec.tiles):
                    out = _run_unit(fsm, spec, latent)
            except Changed as exc:
                raise Decline(str(exc)) from exc
    return pretouched_cpu(out)


def _out_of_memory_errors(device: Any) -> int | None:
    """How many of them torch's allocator has met on ``device`` in this process, raised or not. None: it does not count."""
    import torch

    if torch.device(device).type != "cuda" or torch.cuda.get_allocator_backend() != "native":
        return None  # backend:cudaMallocAsync reports 0 whatever happened
    return torch.cuda.memory_stats(device).get("num_ooms")


@contextmanager
def _same_plans(device: Any) -> Iterator[None]:
    """Decline a unit in which torch met an out-of-memory error and did not raise it, and every unit after that one.

    torch catches that error inside a cuDNN convolution, runs the next plan, which may round differently, and keeps
    it for this shape (its Conv_v8.cpp). ComfyUI hears of no error, and a later unit takes that plan at once.
    Nothing is seen here where torch's allocator does not count these errors; status() says so.
    """
    import torch

    why = ("torch ran out of GPU memory in a convolution on this Worker and may since compute it by another cuDNN "
           f"plan, which can round differently; to split again, {RESTART}")
    if _OTHER_PLANS.is_set():
        raise Decline(why)
    before, raised = _out_of_memory_errors(device) or 0, 0
    try:
        yield
    except torch.OutOfMemoryError:
        raised = 1  # this one ends the unit, and torch kept no plan for it
        raise
    finally:
        after = _out_of_memory_errors(device)
        _COUNTED["num_ooms"] = "not counted" if after is None else after
        if (after or 0) - before > raised:
            _OTHER_PLANS.set()
    if _OTHER_PLANS.is_set():
        raise Decline(why)


@contextmanager
def _one_formula(mm: Any) -> Iterator[None]:
    """Let a unit fail where ComfyUI's attention would go on by another formula, after an out-of-memory error.

    That formula rounds differently, so the driver must not blend in what it computes. ComfyUI asks
    ``raise_non_oom`` before each such change. Its ordinary attention without torch's calls the same functions.
    """
    stock = mm.raise_non_oom

    def always(exc: BaseException) -> None:
        stock(exc)
        raise exc

    mm.raise_non_oom = always
    try:
        yield
    finally:
        mm.raise_non_oom = stock


def _run_unit(fsm: Any, spec: UnitRequest, latent: Any) -> Any:
    if spec.kind == "multidim":
        # The stock per-tile function: decode(a.to(vae_dtype).to(device)).to(dtype=output_dtype);
        # the driver already applied the first cast.
        out = fsm.decode(latent)
        return out if spec.output_dtype is None else out.to(dtype=spec.output_dtype)
    return fsm._adaptive_decode(latent)


def _same_code(request: Any, vae: Any, reply: dict[str, Any]) -> None:
    """Decline unless this host's VAE decodes with the driver's code (vae_decode_census.py).

    Taken at every unit, outside the adopted environment, and never kept: a
    patch set after the load is seen at the next unit. The reply echoes the
    census taken here, empty when none can be, so the driver knows a decline
    made here is about code. A request without a census declines.
    """
    sent = request.get("census")
    if sent is None:
        raise Decline("the request carries no decoder census")
    from ..vae_decode_census import NoCensus, causes, census, differences, digest, interpreters

    try:
        here = census(vae)
    except NoCensus as exc:
        reply["census"] = ""
        raise Decline(f"this host's VAE cannot be held to the driver's code: {exc}") from exc
    reply["census"] = digest(here)
    differing = differences(sent, here)
    if differing:
        more = f" and {len(differing) - 3} more" if len(differing) > 3 else ""
        raise Decline(f"this host's VAE code differs from the driver's in {', '.join(differing[:3])}{more}"
                      f"{interpreters(sent, here)}: {causes(differing)}")


def run(worker: Any, request: object) -> dict:
    """The endpoint body: decode one unit or say why not. Never raises."""
    started = time.perf_counter()
    spec: UnitRequest | None = None
    reply: dict[str, Any] = {"schema": SCHEMA, "host": _host(), "rank": getattr(worker, "rank", None),
                             "world": getattr(worker, "world", None),
                             "unit": request.get("unit") if type(request) is dict else None}
    try:
        if type(request) is not dict:
            raise Decline("the request is not a decode unit")
        require_envelope(request)
        for key in ("rank", "world"):
            if type(reply[key]) is not int or request[key] != reply[key]:
                raise Decline(f"the requested {key} differs from this actor's active setup")
        reply["context"] = request["context"]
        if getattr(worker, "_setup_key", None) is None:
            raise Decline("this rank has not completed setup")
        if getattr(worker, "_cuda_context_poisoned", False):
            raise Decline("this rank's CUDA context is poisoned by an earlier sticky device fault")
        if (getattr(worker, "_active_worker_args", None) or {}).get("comfy_managed"):
            raise Decline("comfy_managed residency is on in this actor")
        if why := unproven("this host") or unlike_driver(request.get("census")):
            reply["census"] = ""  # the driver keeps this for the VAE, like an answer about its code
            raise Decline(why)
        spec = _validated(request)
        held, loaded = _resident(worker, spec)
        # These can change after the load. adopted() reads what else can change at every unit.
        problems = mismatches(spec.env, {**held.env, "kitchen": kitchen(), **chosen()})
        if problems:
            raise Decline("; ".join(problems))
        _same_code(request, held.vae, reply)
        reply.update(ok=True, output=_decode(worker, held, spec), loaded=loaded,
                     load_s=round(held.load_s, 3) if loaded else None)
    except Decline as decline:
        # A digest error arrives here as a Decline and skips the poison check below. Safe for the digest
        # of a VAE just built, whose weights ComfyUI's VAE() leaves in host memory, and for a reuse, which
        # hashes nothing. The digest of the placed weights reads the GPU, so _load checks for poison there.
        reply.update(ok=False, reason=str(decline))
    except Exception as exc:
        _empty_cache()
        from .failure import _note_poison_if_context_dead

        _note_poison_if_context_dead(worker)  # a sticky fault met here refuses the next GPU endpoint at once
        reply.update(ok=False, reason=f"the decode failed: {failure_summary(exc)}")
    if spec is not None and not reply["ok"] and getattr(worker, "_vae_resident", None) is None:
        _empty_cache()  # a VAE that was built and declined: its model and patcher hold each other until a collection
    reply["seconds"] = round(time.perf_counter() - started, 3)
    return reply


def _host() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return "this host"


def _empty_cache() -> None:
    gc.collect()
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache()
    except Exception:
        pass


def drop_resident(worker: Any) -> bool:
    """Release the decode VAE, if any; ``clear_vram``, ``unload`` and a releasing teardown call this."""
    held: ResidentVae | None = getattr(worker, "_vae_resident", None)
    worker._vae_resident = None
    if held is None:
        return False
    log.info("VAE decode: released %s (%.1f GiB)", held.label, held.bytes / _GIB)
    del held
    _empty_cache()
    return True


def status_block(worker: Any) -> dict:
    """The resident decode VAE as ``status()`` reports it, for capacity readers."""
    held: ResidentVae | None = getattr(worker, "_vae_resident", None)
    if held is None:
        return {"resident": None, "bytes": 0, **_COUNTED}
    return {"resident": held.label, "bytes": held.bytes, "dtype": held.dtype, **_COUNTED}
