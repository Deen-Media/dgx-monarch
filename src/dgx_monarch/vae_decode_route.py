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
from . import vae_decode_h3_tiles as h3_tiles
from .log import get_logger
from .vae_decode_code import NoCensus
from .vae_decode_families import DECODE, DECODE_TILED, H3_CHUNK, MULTIDIM, Family, classify, small_still
from .vae_decode_flags import sized_by_free_memory
from .vae_decode_piece import Changed, DecoderState
from .vae_decode_pumps import kept, pumps, unit_board, unit_wait_s
from .vae_decode_pythons import unproven
from .vae_decode_stock import review_driver
from .vae_decode_telemetry import DecodeRecord, publish
from .vae_decode_wrappers import DecodeWrapper, remember_tiled

log = get_logger("dgx_monarch.vae_decode")

KNOB = "worker_vae_decode"
_KEY = "_dgxm_vae_decode_route"
SESSION_CLAIM_S = 5.0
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
            if previous is None and (why := unproven("this driver") or sized_by_free_memory()):
                log.warning("Worker-assisted VAE decode is on ([worker_args] %s = \"auto\"), but every decode stays on "
                            "the driver: %s", KNOB, why)
            elif previous is None:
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
    """The latent a decode was called with (positional, named, or under a custom wrapper)."""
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
            publish(DecodeRecord(family=_class_name(self), entry=entry,
                                 reason=f"planning the split failed ({type(exc).__name__}: {exc})"))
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
    elif family is not None:
        reason = unproven("this driver") or sized_by_free_memory()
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
    from .vae_decode_env import Decline, describe
    code, record.reason = for_driver(vae, lambda why: log.warning(
        "Worker-assisted VAE decode is off for this VAE while this holds: %s", why))
    if code is None:
        publish(record)
        return None
    try:
        environment = describe(vae)
    except Decline as why_not:
        record.reason = str(why_not)
        publish(record)
        return None
    return _Route(handle, family, vae, ranks, source, environment, record, code)


def _decode_device(vae: Any) -> str | None:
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
                 source: dict[str, Any], env: dict[str, Any], record: DecodeRecord, census: dict[str, str]) -> None:
        self.census, self.handle, self.family, self.vae = census, handle, family, vae
        self.ranks, self.source, self.env, self.record = ranks, source, env, record
        self.token: Any = None
        self._retired: set[int] = set()
        self._notes: list[str] = []
        self._weighed_source: Any = None
        self._h3_hook: Any = None
        self._h3_temporal: Any = None
        self._before: Any = None  # the decoder as it was when its weights were digested
        self._again: Any = None  # what a pass that ended with an error changed in it, until this driver has repeated it

    def note(self, why: str) -> None:
        if why not in self._notes:
            self._notes.append(why)

    def _refused(self, kind: str, original: Any, function: Any) -> str | None:
        try:
            review_driver(self.vae, kind, original, function, route=self)
        except NoCensus as exc:
            return str(exc)
        return None

    def _reviewed(self, kind: str, original: Any, function: Any) -> bool:
        if (why := self._refused(kind, original, function)) is not None:
            self.note(why)
        return why is None

    def _weighed(self) -> dict[str, Any] | None:
        """The source with the digest of the weights, or None after noting why there is none.

        The digest and the state of the decoder are taken together, and after a pass that failed both are taken anew.
        """
        try:
            self._before = self._before or DecoderState(getattr(self.vae, "first_stage_model", None))
        except Changed as exc:
            self.note(str(exc))
            return None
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
        except BaseException as exc:  # a cancel, or ComfyUI's own decode failed
            self.record.stopped = type(exc).__name__
            raise
        finally:
            self.record.seconds = time.perf_counter() - started
            self.record.split = any(self.record.remote.values())
            if not self.record.reason and (self._notes or not self.record.split):
                self.record.reason = (self._notes[0] if self._notes else
                                      "every unit was decoded here" if self.record.units else
                                      "the stock decode asked for no unit the split can take")
            publish(self.record)

    _board, _pumps, _kept, _wait_s = staticmethod(unit_board), pumps, kept, staticmethod(unit_wait_s)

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
        # A mask VAE's decoder returns fewer channels than the buffer its tiles are spread over.
        channels = int(getattr(self.vae, "conv_out_channels", arguments["out_channels"]))
        shapes = multidim_output_shapes(plan, arguments["upscale_amount"], channels)
        output_dtype = self.vae.vae_output_dtype()
        board = self._board(shapes, output_dtype)
        replay = MultidimReplay(board, plan, samples, arguments["function"], arguments["output_device"],
                                max_wait_s=self._wait_s(), check_interrupt=_interrupt)
        if not self._reviewed(MULTIDIM, original, arguments["function"]):
            return original(**arguments)
        result = None  # and stays so when the pass failed and this driver repeats it
        with self._pumps(board, MULTIDIM, inputs, output_dtype, shapes.__getitem__, output_dtype, source):
            result = original(**{**arguments, "function": replay})
        self._broken(replay)
        if self._kept(MULTIDIM, original, arguments["function"], board):
            return result
        del result  # the next decode fills a buffer of the same size
        return original(**arguments)

    @contextmanager
    def _h3_shadow(self) -> Iterator[None]:
        from .vae_decode_plan import instance_attribute
        fsm = self.vae.first_stage_model
        own = vars(type(fsm))
        raw_temporal = own.get("decode_temporal")
        if not self._reviewed(H3_CHUNK, raw_temporal, own.get("_adaptive_decode")):
            yield
            return
        self._h3_temporal, self._h3_hook = raw_temporal, functools.partial(self.split_h3, fsm)
        try:
            with instance_attribute(fsm, "decode_temporal", self._h3_hook):
                yield
        finally:
            self._h3_hook = None
            self._h3_temporal = None

    def split_h3(self, fsm: Any, z: Any, output_buffer: Any = None) -> Any:
        from .vae_decode_plan import H3Replay, h3_canvas_shape, h3_units, instance_attribute
        own = vars(type(fsm))
        saved = self._h3_temporal if self._h3_temporal is not None else own.get("decode_temporal")
        if saved is None:
            self.note("the driver MiniMax H3 decode_temporal method is missing")
            return type(fsm).decode_temporal(fsm, z, output_buffer)
        original = functools.partial(saved, fsm)
        live = own.get("decode_temporal")
        if not self._reviewed(H3_CHUNK, live, own.get("_adaptive_decode")):
            return original(z, output_buffer)
        if live is not saved:
            self.note("the driver MiniMax H3 decode_temporal method changed before dispatch")
            return original(z, output_buffer)
        try:
            plan, inputs = h3_units(fsm, z)
        except Exception as exc:
            self.note(f"the H3 chunk plan could not be read ({type(exc).__name__}: {exc})")
            return original(z, output_buffer)
        if len(plan) < 2:
            self.note("the H3 decode is one temporal chunk here, so there is nothing to split")
            return original(z, output_buffer)
        tiles = h3_tiles.largest_groups(self, plan, z, output_buffer)
        source = None if tiles is None else self._weighed()
        if tiles is None or source is None:
            return original(z, output_buffer)
        h3_tiles.cleared(output_buffer)
        try:
            shapes = [h3_canvas_shape(fsm, window) for window in plan]
            board = self._board(shapes, z.dtype)
            replay = H3Replay(board, plan, fsm, tiles, max_wait_s=self._wait_s(), check_interrupt=_interrupt)
        except Exception as exc:
            self.note(f"the H3 replay could not be prepared ({type(exc).__name__}: {exc})")
            return original(z, output_buffer)
        own = vars(type(fsm))
        live = own.get("decode_temporal")
        if not self._reviewed(H3_CHUNK, live, own.get("_adaptive_decode")):
            return original(z, output_buffer)
        if live is not saved:
            self.note("the driver MiniMax H3 decode_temporal method changed before dispatch")
            return original(z, output_buffer)
        result = None  # as in split_multidim
        try:
            with h3_tiles.joined_in_host_memory(fsm, output_buffer), instance_attribute(fsm, "_adaptive_decode", replay), \
                    self._pumps(board, H3_CHUNK, inputs, None, shapes.__getitem__, None, source, tiles):
                result = original(z, output_buffer)
        finally:
            self._broken(replay)
        own = vars(type(fsm))
        if self._kept(H3_CHUNK, own.get("decode_temporal"), own.get("_adaptive_decode"), board):
            return result
        del result
        h3_tiles.cleared(output_buffer)
        return type(fsm).decode_temporal(fsm, z, output_buffer)

    def _broken(self, replay: Any) -> None:
        if replay.broken is not None:
            self.record.local += replay.unplanned
            self.record.fallback += replay.unplanned
            self.record.failures.append(f"{replay.broken}; this driver decoded the rest")


_DECODE_WRAPPER = DecodeWrapper(_entry_wrapper, _KEY, _latent, _open)
