"""Route ComfyUI's stock VAE decodes over the Workers (DESIGN.md section 5.6).

Keyed wrappers observe VAE.decode, VAE.decode_tiled and tiled_scale_multidim.
ComfyUI's own loops run once on the driver with only the per-unit decode swapped
(vae_decode_plan.py), keeping output byte-identical to one-host tiled decode
(vae_decode_families.py, vae_decode_env.py). Any failure decodes locally.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from . import driver_exit
from .log import get_logger
from .vae_decode_code import NoCensus
from .vae_decode_families import DECODE, DECODE_TILED, H3_CHUNK, MULTIDIM, Family, classify, small_still
from .vae_decode_schedule import UnitBoard, pump
from .vae_decode_stock import review_driver
from .vae_decode_telemetry import DecodeRecord, publish
from .vae_decode_wrappers import DecodeWrapper, remember_tiled

log = get_logger("dgx_monarch.vae_decode")

KNOB = "worker_vae_decode"
_KEY = "_dgxm_vae_decode_route"
SESSION_CLAIM_S = 5.0
_JOIN_S = 5.0
_STOCK_FUNCTIONS = frozenset({"VAE.decode_tiled_3d.<locals>.<lambda>", "VAE.decode_tiled_.<locals>.<lambda>"})
_SPLIT_ARGUMENTS = ("samples", "function", "tile", "overlap", "upscale_amount", "out_channels",
                    "output_device", "downscale", "index_formulas", "pbar")
_ACTIVE: contextvars.ContextVar[_Route | None] = contextvars.ContextVar("dgxm_vae_decode", default=None)
_LOCK = threading.Lock()
_INSTALL_LOCK = threading.Lock()
# Process lifetime, one slot: the mesh the last Init node armed, by weak
# reference, and its config path, which finds a respawned handle.
_ARMED: tuple[weakref.ref, str] | None = None
_TILED_BINDING: Any = None


def knob(handle: Any, worker_args: dict | None = None) -> str:
    """The ``worker_vae_decode`` setting, from ``worker_args`` or the handle's cluster.toml; absent is off."""
    if worker_args is None:
        worker_args = getattr(getattr(handle, "config", None), "worker_args", None)
    value = dict(worker_args or {}).get(KNOB, "off")
    return value if value in ("off", "auto") else "off"


def arm(handle: Any, config_path: str | None = None) -> None:
    """Arm worker-assisted decode for the mesh Init attached; never raises into Init."""
    global _ARMED
    try:
        if config_path is None:
            on = knob(handle) == "auto"
        else:
            from .config import find_config_path
            from .monarch_policy_io import local_settings
            on = knob(handle, local_settings(find_config_path(config_path or None))[0]) == "auto"
        with _LOCK:
            previous = _ARMED
            _ARMED = (weakref.ref(handle), str(getattr(handle.config, "source", "") or "")) if on else None
        if on:
            install()
            if previous is None:
                log.info("Worker-assisted VAE decode is on ([worker_args] %s = \"auto\"): stock VAE "
                         "decodes split over the Workers where the family allows (docs/MODELS.md)", KNOB)
        elif previous is not None:
            log.info("Worker-assisted VAE decode is off ([worker_args] %s); decodes stay on the driver", KNOB)
    except Exception as exc:
        with _LOCK:
            _ARMED = None  # as the warning says, whatever an earlier Init armed
        log.warning("Worker-assisted VAE decode could not arm, so decodes stay on the driver: %r", exc)


def _live(handle: Any) -> bool:
    return (handle is not None and not getattr(handle, "defunct", False)
            and not getattr(handle, "teardown_complete", False)
            and getattr(handle, "setup_cleanup_state", None) is None)


def armed_handle() -> Any:
    """The armed mesh, or a live respawn of it on the same config, or None."""
    with _LOCK:
        armed = _ARMED
    if armed is None:
        return None
    handle = armed[0]()
    if _live(handle):
        return handle
    from . import mesh
    try:
        # A copy of the registry without its lock: a concurrent attach may
        # change it, which reads as no live mesh rather than failing a decode.
        candidates = list(mesh._MESHES.values())
        for candidate in candidates:
            if _live(candidate) and str(getattr(candidate.config, "source", "") or "") == armed[1]:
                return candidate
    except Exception:
        return None
    return None


def install() -> None:
    """Install the keyed wrappers once; an installed wrapper is never stacked."""
    import comfy.sd
    import comfy.utils

    from .vae_decode_tiled import capture_tiled, finalize_tiled
    global _TILED_BINDING
    with _INSTALL_LOCK:
        binding = capture_tiled(_TILED_BINDING, vars(comfy.sd.VAE).get(DECODE_TILED),
                                vars(comfy.utils).get("tiled_scale_multidim"), _KEY)
        for entry in (DECODE, DECODE_TILED):
            current = getattr(comfy.sd.VAE, entry)
            if not getattr(current, _KEY, False):
                setattr(comfy.sd.VAE, entry, _entry_wrapper(current, entry))
        current = comfy.utils.tiled_scale_multidim
        if not getattr(current, _KEY, False):
            comfy.utils.tiled_scale_multidim = _tiled_wrapper(current)
        _TILED_BINDING = finalize_tiled(binding, vars(comfy.sd.VAE).get(DECODE_TILED),
                                        vars(comfy.utils).get("tiled_scale_multidim"))


_LATENT_NAMES = ("samples_in", "samples")
_NAMED = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def _latent(signature: inspect.Signature, bound: inspect.BoundArguments, args: tuple, kwargs: dict) -> Any:
    """The latent a decode was called with.

    ComfyUI names it samples_in on VAE.decode and samples on VAE.decode_tiled, and a caller
    may pass it by position or by name. Under the stock signature it is the parameter after
    self. Under another custom node's wrapper shaped (self, *args, **kwargs) that parameter
    holds the caller's arguments, so the latent is the first positional value; and a wrapper
    that names it with a default leaves it unbound when the caller passes the stock name. Where
    neither gives a value, the stock name does.
    """
    after_self = list(signature.parameters.values())[1:2]
    if after_self and after_self[0].kind in _NAMED:
        value = bound.arguments.get(after_self[0].name)
    else:
        value = args[0] if args else None
    if value is None:
        value = next((kwargs[name] for name in _LATENT_NAMES if name in kwargs), None)
    return value


def _entry_wrapper(original: Callable[..., Any], entry: str) -> Callable[..., Any]:
    signature = inspect.signature(original)

    @functools.wraps(original)
    def decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _ACTIVE.get() is not None or _ARMED is None:
            return original(self, *args, **kwargs)
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError:
            return original(self, *args, **kwargs)  # stock's own error for the caller's arguments
        samples = _latent(signature, bound, args, kwargs)
        try:
            route = _open(self, samples, entry)
        except Exception as exc:
            log.warning("VAE decode not split: planning the split failed (%s: %s), so the whole decode "
                        "runs here", type(exc).__name__, exc)
            route = None
        if route is None:
            return original(self, *args, **kwargs)
        return route.run(lambda: original(self, *args, **kwargs))

    setattr(decode, _KEY, True)
    if type(entry) is str and entry == DECODE:
        _DECODE_WRAPPER.remember(decode, original)
    elif type(entry) is str and entry == DECODE_TILED:
        remember_tiled(decode, original, signature, entry=True)
    return decode


def _tiled_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    signature = inspect.signature(original)

    @functools.wraps(original)
    def tiled_scale_multidim(*args: Any, **kwargs: Any) -> Any:
        route = _ACTIVE.get()
        if route is None or route.family.kind != MULTIDIM:
            return original(*args, **kwargs)
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            return original(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        function = arguments.get("function")
        if (set(arguments) != set(_SPLIT_ARGUMENTS) or arguments.get("downscale")
                or getattr(function, "__module__", "") != "comfy.sd"
                or getattr(function, "__qualname__", "") not in _STOCK_FUNCTIONS):
            route.note("this tile loop is not the stock VAE decode loop the split replays")
            return original(*args, **kwargs)
        return route.split_multidim(original, arguments)

    setattr(tiled_scale_multidim, _KEY, True)
    remember_tiled(tiled_scale_multidim, original, signature, entry=False)
    return tiled_scale_multidim


def _open(vae: Any, samples: Any, entry: str) -> _Route | None:
    """A route for this decode, or None after logging why it stays here."""
    if driver_exit.exiting():  # Monarch's exit step stops the Workers: the stock decode, unlogged
        return None
    family, why = classify(vae)
    record = DecodeRecord(family=family.name if family else _class_name(vae), entry=entry)
    reason = why
    if family is not None and entry not in family.entries:
        reason = ("VAE Decode runs the whole latent through the model at once on this family, a "
                  "different result from the tiled decode; use VAE Decode (Tiled) to split it")
    elif family is not None and (pixels := small_still(vae, samples)) is not None:
        reason = (f"a {pixels / 1e6:.2f} MP still decodes in about a second here; stills at or "
                  "under 1.2 MP keep the one-host decode")
    elif family is not None and family.kind == H3_CHUNK and _frames(samples) == 1:
        reason = "a MiniMax H3 still is one temporal chunk, so there is nothing to split"
    elif family is not None and (device := _decode_device(vae) or "cuda") != "cuda":
        reason = (f"this driver decodes this VAE on the {device.upper()} (ComfyUI's --cpu-vae or --cpu), "
                  "and a Worker decodes on its GPU, a different result")
    handle = armed_handle() if not reason else None
    if not reason and handle is None:
        reason = "no live DGX Monarch mesh: the Init node attaches one and the first render sets it up"
    elif not reason and getattr(handle, "setup_key", None) is None:
        reason = "the mesh has not finished setup; the first render on it sets it up"
    ranks: list[int] = []
    source: dict[str, Any] | str = ""
    if not reason:
        from .vae_decode_remote import remote_ranks, vae_source
        ranks = remote_ranks(handle)
        if not ranks:
            reason = "no Worker rank sits on a GPU other than this driver's"
        else:
            # The cheap checks only: the weight digest reads every byte of the VAE, so the
            # split takes it where it builds the first unit request (_Route._weighed).
            source = vae_source(vae, digest=False)
            if isinstance(source, str):
                reason = source
    if reason or family is None or not isinstance(source, dict):
        record.reason = reason
        publish(record)
        return None
    from .vae_decode_census import for_driver
    from .vae_decode_env import describe
    # Last, so the VAE's code is read only for a decode that would ask a rank.
    code, record.reason = for_driver(vae, lambda why: log.warning(
        "Worker-assisted VAE decode is off for this VAE while this holds: %s", why))
    if code is None:
        publish(record)
        return None
    return _Route(handle, family, vae, ranks, source, describe(vae), record, code)


def _decode_device(vae: Any) -> str | None:
    """The kind of device ComfyUI decodes this VAE on (``cuda`` or ``cpu``), or None when unset."""
    device = getattr(vae, "device", None)
    if device is None:
        return None
    import torch
    return torch.device(device).type


def _frames(samples: Any) -> int:
    shape = tuple(getattr(samples, "shape", ()))
    return int(shape[2]) if len(shape) == 5 else 1


def _class_name(vae: Any) -> str:
    fsm = getattr(vae, "first_stage_model", None)
    return type(fsm).__name__ if fsm is not None else "unknown"


def _interrupt() -> None:
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()


class _Route:
    """One stock decode call routed over the Workers."""

    def __init__(self, handle: Any, family: Family, vae: Any, ranks: list[int],
                 source: dict[str, Any], env: dict[str, Any], record: DecodeRecord,
                 census: dict[str, str]) -> None:
        self.census = census  # vae_decode_census.py: sent with each unit, and every reply must echo it
        self.handle = handle
        self.family = family
        self.vae = vae
        self.ranks = ranks
        self.source = source
        self.env = env
        self.record = record
        self.token: Any = None
        self._retired: set[int] = set()
        self._notes: list[str] = []
        self._weighed_source: dict[str, Any] | str | None = None
        self._h3_hook: Any = None

    def note(self, why: str) -> None:
        if why not in self._notes:
            self._notes.append(why)

    def _reviewed(self, kind: str, original: Any, function: Any) -> bool:
        marker = _ACTIVE.set(self)
        try:
            review_driver(self.vae, kind, original, function)
        except NoCensus as exc:
            self.note(str(exc))
            return False
        finally:
            _ACTIVE.reset(marker)
        return True

    def _weighed(self) -> dict[str, Any] | None:
        """The source with the digest of the weights, or None after noting why there is none."""
        if self._weighed_source is None:
            from .vae_decode_remote import weighed_source  # any failure is a reason, never an error
            self._weighed_source = weighed_source(self.vae)
        if isinstance(self._weighed_source, str):
            self.note(self._weighed_source)
            return None
        return self._weighed_source

    def run(self, call: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        try:
            with ExitStack() as stack:
                from .mesh_session import mutation_render_session
                from .mesh_setup import current_setup_token
                try:
                    stack.enter_context(mutation_render_session(self.handle, timeout_s=SESSION_CLAIM_S))
                    with self.handle.lock:
                        self.token = current_setup_token(self.handle)
                except Exception as exc:
                    self.note(f"the mesh is busy or not ready ({type(exc).__name__}: {exc})")
                    stack.close()
                    return call()
                marker = _ACTIVE.set(self)
                stack.callback(_ACTIVE.reset, marker)
                if self.family.kind == H3_CHUNK:
                    stack.enter_context(self._h3_shadow())
                return call()
        finally:
            self.record.seconds = time.perf_counter() - started
            self.record.split = any(self.record.remote.values())
            if not self.record.split and not self.record.reason:
                self.record.reason = (self._notes[0] if self._notes else
                                      "every unit was decoded here" if self.record.units else
                                      "the stock decode asked for no unit the split can take")
            publish(self.record)

    @staticmethod
    def _board(shapes: list[tuple[int, ...]], dtype: Any) -> UnitBoard:
        """A board whose budget charges each unit the bytes of its expected reply."""
        import math

        import torch

        from .vae_decode_remote import REPLY_BUDGET_BYTES
        size = torch.empty((), dtype=dtype).element_size()
        return UnitBoard(len(shapes), unit_bytes=[math.prod(shape) * size for shape in shapes],
                         budget_bytes=REPLY_BUDGET_BYTES)

    @contextmanager
    def _pumps(self, board: UnitBoard, kind: str, inputs: Any, output_dtype: Any,
               expected: Callable[[int], tuple[int | None, ...]], reply_dtype: Any,
               source: dict[str, Any]) -> Iterator[None]:
        from . import vae_decode_remote as remote
        from .vae_decode_census import digest, remember_difference
        base = remote.request_base(kind, source, self.env, output_dtype)
        base["census"], sent = dict(self.census), digest(self.census)
        differs = functools.partial(remember_difference, self.vae, sent)
        send = remote.sender(self.handle, self.token, base, inputs)
        wait = remote.waiter(self.handle)
        threads = []
        for rank in self.ranks:
            if rank in self._retired:
                continue
            accept = remote.acceptor(reply_dtype, expected, census=sent, differs=differs,
                                     **remote.address(self.handle, rank, base["context"]))
            thread = threading.Thread(
                target=contextvars.copy_context().run,
                args=(pump, board, rank, send, wait),
                kwargs={"first_timeout_s": remote.FIRST_UNIT_TIMEOUT_S, "unit_timeout_s": remote.UNIT_TIMEOUT_S,
                        "accept": accept, "unwrap": lambda reply: reply["output"]},
                name=f"dgxm-vae-decode-rank{rank}", daemon=True)
            thread.start()
            threads.append(thread)
        try:
            yield
        finally:
            board.close()
            for thread in threads:
                thread.join(timeout=_JOIN_S)
            self._retired |= self.record.absorb(board.stats)

    def _wait_s(self) -> float:
        from .vae_decode_remote import FIRST_UNIT_TIMEOUT_S
        return FIRST_UNIT_TIMEOUT_S + 60.0

    def split_multidim(self, original: Callable[..., Any], arguments: dict[str, Any]) -> Any:
        from .vae_decode_plan import MultidimReplay, PlanError, multidim_inputs, multidim_output_shapes, multidim_plan
        if not self._reviewed(MULTIDIM, original, arguments["function"]):
            return original(**arguments)
        samples = arguments["samples"]
        try:
            plan = multidim_plan(
                original, samples, tile=arguments["tile"], overlap=arguments["overlap"],
                upscale_amount=arguments["upscale_amount"], out_channels=arguments["out_channels"],
                downscale=False, index_formulas=arguments["index_formulas"])
        except PlanError as exc:
            self.note(str(exc))
            return original(**arguments)
        if len(plan) < 2:
            self.note("the tiled decode is one tile here, so there is nothing to split")
            return original(**arguments)
        source = self._weighed()
        if source is None:
            return original(**arguments)
        try:
            inputs = multidim_inputs(samples, plan, self.vae.vae_dtype)
        except Exception as exc:
            self.note(f"the latent could not be copied to host memory ({type(exc).__name__}: {exc})")
            return original(**arguments)
        shapes = multidim_output_shapes(plan, arguments["upscale_amount"], int(arguments["out_channels"]))
        output_dtype = self.vae.vae_output_dtype()
        board = self._board(shapes, output_dtype)
        replay = MultidimReplay(board, plan, samples, arguments["function"], arguments["output_device"],
                                max_wait_s=self._wait_s(), check_interrupt=_interrupt)
        if not self._reviewed(MULTIDIM, original, arguments["function"]):
            return original(**arguments)
        with self._pumps(board, MULTIDIM, inputs, output_dtype, shapes.__getitem__, output_dtype, source):
            result = original(**{**arguments, "function": replay})
        self._broken(replay)
        return result

    @contextmanager
    def _h3_shadow(self) -> Iterator[None]:
        from .vae_decode_plan import instance_attribute
        fsm = self.vae.first_stage_model
        if not self._reviewed(H3_CHUNK, getattr(type(fsm), "decode_temporal", None),
                              getattr(type(fsm), "_adaptive_decode", None)):
            yield
            return
        self._h3_hook = functools.partial(self.split_h3, fsm)
        try:
            with instance_attribute(fsm, "decode_temporal", self._h3_hook):
                yield
        finally:
            self._h3_hook = None

    def split_h3(self, fsm: Any, z: Any, output_buffer: Any = None) -> Any:
        from .vae_decode_plan import H3Replay, h3_canvas_shape, h3_units, instance_attribute
        original = functools.partial(type(fsm).decode_temporal, fsm)
        if not self._reviewed(H3_CHUNK, type(fsm).decode_temporal, type(fsm)._adaptive_decode):
            return original(z, output_buffer)
        try:
            plan, inputs = h3_units(fsm, z)
        except Exception as exc:
            self.note(f"the H3 chunk plan could not be read ({type(exc).__name__}: {exc})")
            return original(z, output_buffer)
        if len(plan) < 2:
            self.note("the H3 decode is one temporal chunk here, so there is nothing to split")
            return original(z, output_buffer)
        source = self._weighed()
        if source is None:
            return original(z, output_buffer)
        if output_buffer is not None and output_buffer.device.type == "cpu":
            output_buffer.zero_()  # pre-touch from the CPU before the GPU writes it
        shapes = [h3_canvas_shape(fsm, window) for window in plan]
        board = self._board(shapes, z.dtype)
        replay = H3Replay(board, plan, fsm, max_wait_s=self._wait_s(), check_interrupt=_interrupt)
        if not self._reviewed(H3_CHUNK, type(fsm).decode_temporal, type(fsm)._adaptive_decode):
            return original(z, output_buffer)
        try:
            # The replay checks canvas dtype against the first stock canvas.
            with instance_attribute(fsm, "_adaptive_decode", replay), \
                    self._pumps(board, H3_CHUNK, inputs, None, shapes.__getitem__, None, source):
                return original(z, output_buffer)
        finally:
            self._broken(replay)

    def _broken(self, replay: Any) -> None:
        if replay.broken is not None:
            self.record.local += replay.unplanned
            self.record.fallback += replay.unplanned
            self.record.failures.append(f"the stock loop left the plan ({replay.broken}); "
                                        "this driver decoded the rest")


_DECODE_WRAPPER = DecodeWrapper(_entry_wrapper, _KEY, _latent, _open)
