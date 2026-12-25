"""GPUWorker status, memory introspection, and latent signatures."""
from __future__ import annotations

import functools
import hashlib
import os
import socket
import time
from collections.abc import Callable
from typing import Any

from .. import residency_mode
from ..log import get_logger
from ..runtime_provenance import (
    cached_dgx_source_manifest_sha256 as source_manifest_sha256,
)
from ..runtime_provenance import runtime_provenance_snapshot as _runtime_snapshot
from ..transfer_utils import failure_summary
from . import partial_load_guard

log = get_logger(__name__)


_SIGNATURE_CHUNK_ELEMENTS = 1 << 18
_PROJECTION_LANES = (
    (1_103_515_245, 12_345, 2_147_483_647),
    (1_664_525, 1_013_904_223, 2_147_483_629),
)


def runtime_provenance_snapshot(
    artifact_manifest: object = None,
    *,
    custom_nodes_disabled_override: bool | None = None,
) -> dict[str, object]:
    """Bind the canonical snapshot to this process's bootstrap policy."""
    from .comfy_bridge import _CUSTOM_NODES_DISABLED

    custom_nodes_disabled = (
        _CUSTOM_NODES_DISABLED is True
        if custom_nodes_disabled_override is None
        else custom_nodes_disabled_override is True
    )
    return _runtime_snapshot(
        artifact_manifest,
        custom_nodes_disabled=custom_nodes_disabled,
    )


def _add_projection_chunk(values, start: int, totals, counts, buckets: int) -> None:
    import torch

    idx = torch.arange(start, start + values.numel(), dtype=torch.int64)
    for lane, (multiplier, increment, prime) in enumerate(_PROJECTION_LANES):
        hashed = (idx * multiplier + increment).remainder(prime)
        bucket = hashed.remainder(buckets)
        weights = hashed.to(torch.float64).mul_(2.0 / prime).sub_(1.0)
        offset = lane * buckets
        totals[offset:offset + buckets].scatter_add_(0, bucket, values * weights)
        counts[offset:offset + buckets].add_(
            torch.bincount(bucket, minlength=buckets).to(torch.float64))


def _finish_projection(totals, counts) -> list[float]:
    normalized = totals / counts.sqrt().clamp_min_(1.0)
    return [round(float(value), 9) for value in normalized.tolist()]


def _latent_signature(t) -> dict:
    """Full-content identity/statistics with bounded host scratch memory.

    Fixed-size chunks feed every byte to SHA-256 and every value to the moments
    and projection while keeping peak scratch to a few MiB.
    """
    import torch  # Keep torch out of module scope to preserve bootstrap order.

    flat = t.detach().contiguous().reshape(-1)
    n = flat.numel()
    digest = hashlib.sha256()
    totals = torch.zeros(64, dtype=torch.float64)
    counts = torch.zeros(64, dtype=torch.float64)
    seen = 0
    mean = 0.0
    m2 = 0.0
    for start in range(0, n, _SIGNATURE_CHUNK_ELEMENTS):
        cpu = flat[start:start + _SIGNATURE_CHUNK_ELEMENTS].to("cpu").contiguous()
        digest.update(memoryview(cpu.view(torch.uint8).reshape(-1).numpy()))
        values = cpu.to(torch.float64)
        chunk_n = values.numel()
        if chunk_n:
            chunk_mean = float(values.mean())
            chunk_m2 = float((values - chunk_mean).square().sum())
            delta = chunk_mean - mean
            combined = seen + chunk_n
            mean += delta * chunk_n / combined
            m2 += chunk_m2 + delta * delta * seen * chunk_n / combined
            seen = combined
        _add_projection_chunk(values, start, totals, counts, 32)
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "numel": n,
        "mean": round(mean, 6) if n else 0.0,
        "std": round((m2 / (n - 1)) ** 0.5, 6) if n > 1 else 0.0,
        "sha256": digest.hexdigest(),
        "projection": _finish_projection(totals, counts),
    }


_CHANGING = "_setup_changing"  # on the worker: a setup or teardown is in hand on the GPU thread


def setup_change(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Mark ``fn(worker, ...)``, a setup or a teardown, as in hand while it runs.

    Each arms the dirty-setup latch on entry and settles it as it leaves
    (worker_env), so that a failure part-way stays dirty. Status runs beside
    it, and while one is in hand it reports ``setup_in_progress`` and not the
    armed latch as a failed cleanup; once it leaves, the latch is the verdict.
    """
    @functools.wraps(fn)
    def wrapper(worker: Any, *args: Any, **kwargs: Any) -> Any:
        prior = getattr(worker, _CHANGING, False)
        setattr(worker, _CHANGING, True)
        try:
            return fn(worker, *args, **kwargs)
        finally:
            setattr(worker, _CHANGING, prior)

    return wrapper


_NO_DEVICE_FIGURES_YET = (
    "the GPU thread is busy and no device figures were read before its job began; "
    "the first status after the job carries them")


def _read_device_figures() -> dict[str, float]:
    """CUDA's free and total, and torch's allocated and reserved, in GiB."""
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        "free_gib": round(free / 2**30, 1),
        "total_gib": round(total / 2**30, 1),
        "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 1),
        "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 1),
    }


def device_figures(
    worker,
    read: Callable[[], dict[str, float]] | None = None,
    now: Callable[[], float] = time.monotonic,
) -> dict[str, Any] | None:
    """The status reply's device block, never waiting on the GPU thread.

    Torch reads its allocated and reserved figures under its allocator lock,
    and the reading thread keeps the interpreter lock while it waits. The GPU
    thread holds that allocator lock at every device allocation, and under
    comfy-managed residency the loader's hooks can call Python from inside it.
    Each then waits on the other and the Worker stops for good
    (docs/TROUBLESHOOTING.md #62). So the figures are read only while the GPU
    lock is free. Status reads them on the actor's event loop, the one thread
    that hands work to the GPU thread, before its first await
    (``loop_figures``), so a lock found free stays free for the whole read.
    While the lock is held the reply carries the last
    figures read, marked ``stale`` with their age in seconds; before any were
    read it carries none. A fresh reply has the four figures and no mark.
    """
    lock = getattr(worker, "_gpu_lock", None)
    if lock is None or not lock.locked():
        figures = dict((read or _read_device_figures)())
        worker._device_figures = (figures, now())
        return dict(figures)
    last = getattr(worker, "_device_figures", None)
    if last is None:
        return None
    figures, read_at = last
    return {**figures, "stale": True, "age_s": round(max(0.0, now() - read_at), 1)}


def loop_figures(worker) -> dict[str, Any]:
    """The status reply's device fields, read where ``device_figures`` must run.

    The ``status`` endpoint calls this on the actor's loop before its first
    await and hands the result to ``status_impl`` on the I/O thread. Before
    setup it reads nothing (status_impl says why).
    """
    if worker._setup_key is None:
        return {}
    try:
        vram = device_figures(worker)
    except Exception as exc:
        return {"vram_error": failure_summary(exc)}
    return {"vram": vram} if vram is not None else {"vram": None, "note": _NO_DEVICE_FIGURES_YET}


def status_impl(worker, figures: dict[str, Any] | None = None) -> dict:
    """The status reply. ``figures`` are the device fields ``loop_figures`` read; None reads them here."""
    # Read the event sequence and tail atomically so they describe one snapshot.
    from .. import monarch_policy, return_diagnostics, runtime_diagnostics
    from ..monarch_capabilities import diagnostic_identity
    from ..telemetry import event_snapshot
    from . import context_room, vae_decode

    event_seq, events = event_snapshot(32)
    changing = bool(getattr(worker, _CHANGING, False))
    setup_gen = getattr(worker, "_setup_generation", None)
    info: dict[str, Any] = {
        "host": socket.gethostname(),
        "rank": worker.rank,
        "world": worker.world,
        "setup_generation": setup_gen if type(setup_gen) is int else None,
        "topology": dict(worker.topology),
        "models": worker.store.snapshot(),
        # The decode VAE this actor holds beside the DiT, priced and reported
        # like any resident (actor/vae_decode.py).
        "vae_decode": vae_decode.status_block(worker),
        # What the Worker did to have free memory for its CUDA context (actor/context_room.py).
        "context_room": context_room.status_block(),
        "nccl": False,
        # Every diagnostic switch set in this actor, from its worker.env or its environment
        # (actor/worker_switches.py): a forgotten off switch turns a safety rule off.
        "worker_switches": list(getattr(worker, "_switches", ())),
        # A failed setup/teardown rollback is a persistent dirty-state latch.
        # Publish only its boolean verdict: the exception detail stays in the
        # worker log, while telemetry can still refuse to call the fleet ready.
        # While a setup or teardown is in hand the latch is armed, not a verdict.
        "setup_in_progress": changing,
        "setup_cleanup_failed": not changing and bool(getattr(worker, "_setup_cleanup_failed", False)),
        "event_seq": event_seq,
        "events": events,
        "diagnostics": runtime_diagnostics.snapshot(),
        "return_ownership": return_diagnostics.actor_snapshot(worker),
        "monarch_policy": monarch_policy.snapshot(),
        "diagnostic_identity": diagnostic_identity(),
    }
    attention = getattr(worker, "_attn", None)
    attention_attestation = getattr(attention, "attestation", lambda: None)()
    if attention_attestation is not None:
        info["attention_attestation"] = attention_attestation
    try:
        info["source_manifest_sha256"] = source_manifest_sha256()
    except OSError:
        info["source_manifest_sha256"] = "unavailable"
    if worker._setup_key is None:
        # CUDA access here would initialize the default device before setup can
        # apply CUDA_VISIBLE_DEVICES.
        info["vram"] = None
        info["note"] = "not set up yet (VRAM stats available after the Init node runs)"
        return info
    try:
        import torch.distributed as dist

        info["nccl"] = bool(dist.is_initialized())
        # Never the allocator while the GPU thread works: see device_figures.
        info.update(loop_figures(worker) if figures is None else figures)
        # Report live ComfyUI memory posture so status can detect drift from the
        # validated unified-memory baseline; skipped, as before, when the device read failed.
        if "vram_error" not in info:
            import comfy.model_management as _mm
            _pin = getattr(_mm, "MAX_PINNED_MEMORY", None)
            info["mem_config"] = {
                "num_streams": int(getattr(_mm, "NUM_STREAMS", -1)),
                "pinned_disabled": _pin is not None and _pin < 0,
                "reserve_vram_gib": round(int(getattr(_mm, "EXTRA_RESERVED_VRAM", 0)) / 2**30, 1),
            }
    except Exception as exc:
        info["vram_error"] = failure_summary(exc)
    try:
        from ..telemetry import host_stats

        info["host"] = host_stats()
    except Exception as exc:
        info["host_error"] = failure_summary(exc)
    # Isolate unified-memory detail so its failure cannot hide VRAM telemetry.
    try:
        info["memory"] = worker._memory_detail()
    except Exception as exc:
        info["memory_error"] = failure_summary(exc)
    return info


def provenance_baseline_impl(
    worker, setup_generation: int, artifact_manifest: object = None
) -> dict:
    """Capture a strict setup-bound source and event watermark.

    The endpoint runs behind the GPU lock and single-thread executor. Generation
    checks reject delayed calls after setup replacement. Rank, world, and source
    identify the participant without exposing its checkout path.
    """
    if (isinstance(setup_generation, bool)
            or not isinstance(setup_generation, int)
            or setup_generation < 1):
        raise ValueError("provenance baseline requires a positive setup generation")
    actual_generation = getattr(worker, "_setup_generation", None)
    if worker._setup_key is None or actual_generation is None:
        raise RuntimeError("provenance baseline requires a READY worker setup")
    if setup_generation != actual_generation:
        raise RuntimeError(
            "provenance baseline setup generation is stale "
            f"(expected {setup_generation}, actual {actual_generation})"
        )
    rank, world = worker.rank, worker.world
    if (isinstance(rank, bool) or not isinstance(rank, int)
            or isinstance(world, bool) or not isinstance(world, int)
            or not 0 <= rank < world):
        raise RuntimeError("provenance baseline requires published rank/world metadata")

    from .. import gate_runtime
    from ..telemetry import event_sequence

    if artifact_manifest is None:
        return {
            "rank": rank,
            "world": world,
            "topology": dict(worker.topology),
            "setup_generation": actual_generation,
            "source_manifest_sha256": source_manifest_sha256(),
            # The Gate ceremony holds every rank to the driver's build (worker_runtime.py).
            "runtime": gate_runtime.runtime_build_identity(),
            "event_seq": event_sequence(),
        }

    from .comfy_bridge import _CUSTOM_NODES_DISABLED

    if _CUSTOM_NODES_DISABLED is not True:
        raise RuntimeError(
            "strict provenance requires custom nodes disabled at bootstrap"
        )
    stored = getattr(worker, "_setup_provenance", None)
    if (
        not isinstance(stored, tuple)
        or len(stored) != 2
        or stored[0] != setup_generation
        or not isinstance(stored[1], dict)
    ):
        raise RuntimeError("provenance baseline lacks its READY setup snapshot")
    runtime_provenance = runtime_provenance_snapshot(artifact_manifest)
    dgx_provenance = runtime_provenance.get("dgx_monarch")
    if not isinstance(dgx_provenance, dict):
        raise RuntimeError("runtime provenance lacks dgx_monarch source facts")
    return {
        "rank": rank,
        "world": world,
        "topology": dict(worker.topology),
        "setup_generation": actual_generation,
        "source_manifest_sha256": dgx_provenance["source_manifest_sha256"],
        "runtime": gate_runtime.runtime_build_identity(),
        "setup_provenance": stored[1],
        "post_provenance": runtime_provenance,
        # Capture last so earlier GPU-queue work precedes this watermark.
        "event_seq": event_sequence(),
    }


def memory_detail(worker) -> dict:
    import comfy.memory_management as cmm
    import comfy.utils
    import safetensors

    from . import comfy_dynamic, store_residency

    d: dict = {
        "safetensors_version": safetensors.__version__,
        "safetensors_backend": "pread" if getattr(safetensors.safe_open, "_dgxm_pread", False) else "mmap",
        # ComfyUI's own global confirms the worker's bootstrap state.
        "aimdo_enabled": bool(getattr(cmm, "aimdo_enabled", False)),
        "disable_mmap": bool(getattr(comfy.utils, "DISABLE_MMAP", False)),
        **comfy_dynamic.snapshot(),
    }
    # Private dirty memory is the non-reclaimable unified-pool footprint.
    try:
        with open(f"/proc/{os.getpid()}/smaps_rollup") as f:
            roll = {}
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("Rss", "Pss", "Private_Dirty"):
                    roll[k] = round(int(rest.split()[0]) / 2**20, 2)
        d["proc_rss_gib"] = roll.get("Rss")
        d["proc_pss_gib"] = roll.get("Pss")
        d["proc_private_dirty_gib"] = roll.get("Private_Dirty")
    except OSError:
        pass
    stored = worker.store.current
    if stored is not None:
        # Read once: status is lock-free, and a drop on the GPU thread clears the
        # patcher before the slot (a failed drop puts the record back without it).
        patcher = stored.active_patcher
        d["patcher_class"] = None if patcher is None else type(patcher).__name__
        d["model"] = stored.base_key[0] if stored.base_key else None
        d["quant"] = stored.quant_kind
        d["lora_count"] = len(stored.lora_sig)  # count only, never names
        # Report actual backing, not requested policy.
        d["lora_mode"] = _lora_mode(stored)
        # Auto discovery and unsupported-dtype fallback may remain stock while
        # slab policy stays enabled.
        d["weight_residency"] = (
            residency_mode.MODE_COMFY_MANAGED
            if getattr(stored, "residency_rung", "") == store_residency.RUNG_COMFY_MANAGED
            else "slab" if stored.slab is not None else "cudaMalloc")
        if stored.slab is not None:
            d.update(stored.slab.telemetry())
        if patcher is not None:
            d.update(_patcher_figures(patcher))
        rec = getattr(stored, "unbake", None)
        if rec is not None:
            # Separate file-backed restore data from resident fallback snapshots.
            d["unbake_file_backed_keys"] = len(rec.mapped) + len(rec.quant)
            d["unbake_file_backed_gib"] = round(rec.mapped_bytes / 2**30, 2)
            d["unbake_resident_keys"] = rec.resident_count
            d["unbake_resident_gib"] = round(rec.resident_bytes / 2**30, 2)
        d["swap_verify_keys"] = worker.store.swap_verify
        d["swap_verify_failures"] = worker.store.verify_failures
        d["uma_reserve_gb"] = float(getattr(worker, "uma_reserve_gb", 0.0) or 0.0)
    uncond = getattr(worker.store, "uncond", None)
    if uncond is not None:
        uncond_patcher = uncond.active_patcher
        uncond_slab = uncond.slab
        d["uncond_model"] = uncond.base_key[0] if uncond.base_key else None
        d["uncond_weight_residency"] = (
            residency_mode.MODE_COMFY_MANAGED
            if getattr(uncond, "residency_rung", "") == store_residency.RUNG_COMFY_MANAGED
            else "slab" if uncond_slab is not None else "cudaMalloc"
        )
        if uncond_slab is not None:
            # One size for the memory bar: the slabs of both slots together.
            d["slab_gib"] = round(d.get("slab_gib", 0.0) + uncond_slab.total_gib, 2)
        d.setdefault("lora_mode", _lora_mode(uncond))  # a rank can hold the second model alone
        if uncond_patcher is not None:
            figures = _patcher_figures(uncond_patcher)
            d["uncond_full_load"] = figures["full_load"]
            d["uncond_model_loaded_weight_gib"] = figures["model_loaded_weight_gib"]
    return d


def _lora_mode(stored) -> str:
    return "low_rss" if stored.unbake is not None else "hot_swap" if stored.lora_sig else "n/a"


def _patcher_figures(patcher) -> dict[str, Any]:
    """What the active patcher holds: ComfyUI's weight backup and its load figures.

    A backup weight counts at its stored bytes (``nbytes``), as ComfyUI's own
    ``module_size`` counts: a quantized wrapper's storage, not its dequantized size.
    Under comfy-managed residency these figures measure nothing, so each is None.
    """
    if not partial_load_guard.reports_residency(patcher):
        return dict.fromkeys(("lora_backup_keys", "lora_backup_gib", "model_loaded_weight_gib", "full_load"))
    vals = list(getattr(patcher, "backup", {}).values())  # snapshot: status is lock-free
    backup_bytes = sum(
        int(w.nbytes) for bk in vals if (w := getattr(bk, "weight", None)) is not None and hasattr(w, "nbytes"))
    mlw = getattr(patcher.model, "model_loaded_weight_memory", None)
    return {
        "lora_backup_keys": len(vals),
        "lora_backup_gib": round(backup_bytes / 2**30, 2),
        "model_loaded_weight_gib": round(mlw / 2**30, 2) if mlw else None,
        "full_load": not bool(getattr(patcher.model, "model_lowvram", False)),
    }


def check_uma_reserve(worker) -> None:
    """Warn when a load or swap breaches reserved unified-memory headroom."""
    reserve = float(getattr(worker, "uma_reserve_gb", 0.0) or 0.0)
    if reserve <= 0:
        return
    try:
        avail = None
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable"):
                    avail = int(line.split()[1]) / 2**20
                    break
        if avail is not None and avail < reserve:
            log.warning(
                "UMA reserve breached: %.1f GiB available, under the %.1f GiB reserved "
                "for co-resident processes such as an LLM server; those processes now risk "
                "an OOM kill. Use a smaller quant, lora_low_rss=on, or a lower "
                "resolution.", avail, reserve)
            from ..telemetry import emit

            emit("uma_reserve_breach", available_gib=round(avail, 1),
                 reserve_gib=reserve)
    except Exception:
        pass
