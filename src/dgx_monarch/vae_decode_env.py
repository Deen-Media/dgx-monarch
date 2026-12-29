"""What must match between the driver and a Worker for a split decode to be exact.

A Worker's tile is only as good as the process that decoded it. ComfyUI's
flags never reach the actors (they start with a bare argv), so a driver run
with ``--bf16-vae`` or ``--use-sage-attention`` decodes differently from a
default actor. Three rules follow, applied by the Worker before each unit:

* Compared, never adopted: the ComfyUI commit each process loaded (read once,
  when it imports ComfyUI, not from the checkout at each decode), torch and
  CUDA versions, the comfy-kitchen release with its enabled backends, the
  einops release, the VAE class, the GPU, its NVIDIA driver, cuDNN, the cuBLAS
  library, the workspace that cuBLASLt gets, the GPU kernels a node or an option
  put in the place of the stock ones, and the variables that NVIDIA's libraries
  read. A difference means a different decode function, so that rank declines and
  the driver decodes its units.
* Adopted for the decode: the VAE dtype (the Worker builds its VAE with the
  driver's), the output dtype, the attention function each VAE module calls
  and torch's settings that change its numbers (vae_decode_flags.py).
  The Worker sets them under its GPU lock and puts its own back after.
* Each global or instance binding needs a matching digest of the resolved
  attention function and its helpers. A missing kernel, changed code and any
  function not of ComfyUI or this package keep the unit on the driver.
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
import types
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from .log import get_logger, without_folders
from .vae_decode_attention import NAME as _ATTENTION_NAME
from .vae_decode_attention import sites
from .vae_decode_code import NoCensus
from .vae_decode_flags import PRECISION as _PRECISION
from .vae_decode_flags import backend_flags, machine
from .vae_decode_flags import set_flag as _set_flag
from .vae_decode_host_memory import in_host_memory_in_turn
from .vae_decode_loader import as_handed, handed, in_file_order

log = get_logger("dgx_monarch.vae_decode")
COMPARED = ("comfy", "torch", "cuda", "kitchen", "einops", "vae_class", "gpu", "nvidia_driver", "cudnn",
            "cublas", "cublaslt_workspace_size", "replaced_kernels", "variables")
# (scope, error kind) pairs already logged by warn_once; a scope's pairs go when forget(scope) runs.
_WARNED: set[tuple[str, str]] = set()
_WARNED_LOCK = threading.Lock()


class Decline(RuntimeError):
    """This rank cannot decode the unit exactly; the driver decodes it."""


def qualified(obj: Any) -> str:
    return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', type(obj).__qualname__)}"


def _dist_version(*names: str) -> str:
    from importlib import metadata

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "absent"


def kitchen() -> str:
    """The comfy-kitchen release and its enabled backends in the order it tries them, which picks each kernel.

    ``comfy_kitchen.use_backend`` puts one before all of them, in its own thread. Call this in the thread that decodes.
    """
    release, module = _dist_version("comfy-kitchen", "comfy_kitchen"), sys.modules.get("comfy_kitchen")
    try:
        if module is None:
            return release
        order, first = module.registry._priority, getattr(module.registry._thread_local, "backend_override", None)
        return (f"{release} {','.join(filter(module.registry.is_available, order))}"
                f"{f', in this thread {first} first' if first else ''}")
    except Exception as exc:
        raise Decline(f"comfy-kitchen's enabled backends cannot be read ({said(exc)})") from exc


def _registry() -> dict[str, Any]:
    try:
        attention = importlib.import_module("comfy.ldm.modules.attention")
    except Exception:
        return {}
    return dict(getattr(attention, "REGISTERED_ATTENTION_FUNCTIONS", {}) or {})


def _sites(fsm: Any) -> tuple[dict[str, Any], frozenset[str]]:
    try:
        return sites(fsm)
    except NoCensus as exc:
        raise Decline(str(exc)) from exc


def attention_bindings(fsm: Any) -> dict[str, dict[str, Any]]:
    """Send the choice and its code for each site, even when names coincide."""
    from .vae_decode_census import attention_digest

    registry = _registry()
    out: dict[str, dict[str, Any]] = {}
    sites, own = _sites(fsm)
    for site, target in sites.items():
        fn = vars(target)[_ATTENTION_NAME]
        key = next((name for name, value in registry.items() if value is fn), None)
        name = qualified(fn) if type(fn) is types.FunctionType and type(fn.__module__) is str else "unreadable"
        out[site] = {"name": name, "registry": key, "code": attention_digest(fn, own)}
    return out


# The ComfyUI commit this process loaded, once read (loaded_comfy_commit).
_LOADED_COMFY: list[str] = []
_LOADED_LOCK = threading.Lock()


def loaded_comfy_commit() -> str:
    """Retain the first checkout reading after import, including an unknown revision.

    A checkout pulled or switched under a running process leaves the code it
    runs as it was, so a commit read from disk at each decode would claim a
    match the code does not have. The driver's root package and a Worker's
    bootstrap call this as soon as ComfyUI is imported, and every later call
    returns that reading. It reads the checkout ``comfy`` was imported from
    and never raises. A checkout first read later cannot identify already loaded code.
    """
    with _LOADED_LOCK:
        if _LOADED_COMFY:
            return _LOADED_COMFY[0]
        try:
            from .gate_ledger_io import _git_dirs
            from .vae_decode_reads import checked_revision, loaded_root

            root = loaded_root()
            commit = checked_revision(_git_dirs(root)) if root else "unknown"
        except Exception:
            commit = "unknown"
        _LOADED_COMFY.append(commit)
        return commit


def describe(vae: Any) -> dict[str, Any]:
    """This process's decode environment for ``vae`` (a ``comfy.sd.VAE``)."""
    import torch

    fsm = vae.first_stage_model
    try:
        flags = backend_flags()
    except RuntimeError as exc:  # after two of torch's ways to set a precision left different answers
        raise Decline("torch cannot report one float32 precision, since code in this process set it in ways that "
                      "do not agree, and a split cannot carry that") from exc
    try:
        here = machine(getattr(vae, "device", None))
    except OSError as exc:  # pip put another release there while this process runs, or only a part of it is loaded
        raise Decline(f"this process's cuBLAS cannot be named ({said(exc)})") from exc
    return {
        "comfy": loaded_comfy_commit(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "kitchen": kitchen(),
        "einops": _dist_version("einops"),
        "vae_class": qualified(type(fsm)),
        "attention": attention_bindings(fsm),
        "flags": flags,
        **here,
    }


def require_unchanged(vae: Any, sent: dict[str, Any]) -> None:
    """``NoCensus`` unless this driver's environment is still the one it sent. An unreadable one is a reason too,
    and must not fail the decode."""
    try:
        here = describe(vae)
    except Decline as exc:
        raise NoCensus(str(exc)) from exc
    except Exception as exc:
        raise NoCensus(f"the driver decode environment cannot be read ({said(exc)})") from exc
    if here != sent:
        raise NoCensus("the driver decode environment changed")


# Elements read, cast and copied to host memory at a time by weight_fingerprint.
FINGERPRINT_CHUNK_ELEMENTS = 1 << 20
# ComfyUI's load_torch_file reads these suffixes as safetensors and anything else with torch.load.
_SAFETENSORS_SUFFIXES = (".safetensors", ".sft")


@dataclass(frozen=True)
class WeightDigest:
    """A digest of the weights a VAE decodes with, and what it compared."""

    digest: str
    held: int
    framed: int
    unheld: int
    dtype: str
    identity: Any  # the file's safetensors_header.SafetensorsFileIdentity when its header was read

    def compared(self) -> str:
        return (f"compared: {self.held} weights the file supplies, by value at {self.dtype}; {self.framed} "
                f"entries ComfyUI builds that the file does not supply, by name, shape and dtype; {self.unheld} "
                "file entries the model does not hold, by their bytes")


def weight_fingerprint(vae: Any, path: str, label: str | None = None) -> WeightDigest:
    """A digest of the weights ``vae`` decodes with, mapped onto ``path``, the file it was built from.

    Which entries are weights comes from the file's own safetensors header,
    read on each side from its own copy, never from key names written here and
    never from tensor values. A file entry the model holds under its name and
    shape is hashed by value at the VAE's compute dtype (``vae.vae_dtype``):
    under DynamicVRAM, stock ComfyUI's default on CUDA, the driver's VAE keeps
    an F16 file's dtype and casts at each call, while a Worker builds its VAE
    in the compute dtype. There the driver hashes each weight as ComfyUI's own
    cast hands it to its layer (``vae_decode_loader.handed``), so an old copy on
    the device would show. A model entry the file does not supply (HunyuanVideo
    1.5's ``temb_proj``, which ComfyUI builds with any content, and its dynamic
    loader with the sizes turned) is framed by name, sizes and dtype only. A
    file entry the model does not hold (LTX 2.5's ``decoder.type_emb``) is
    hashed by its bytes in the file. So every entry the file supplies is
    hashed, and anything that cannot be mapped so raises ``Decline`` naming
    the cause. These ordinary declines are quiet: a file that is not
    safetensors or whose header cannot be read, an entry held with another
    shape or as no tensor, a file entry the model does not hold beside a model
    entry the file does not supply (a loader that renamed or converted a
    weight), a model that holds none of the file's entries, a VAE that holds
    no weights or whose state is not a mapping, and a file that ends inside an
    entry or changes while it is read. Any other failure (an error reading or
    hashing the model's weights, an I/O error reading the file) is a
    ``Decline`` too, naming its kind, and logs one WARNING per file and error
    kind (``warn_once``) until a digest of that file is taken. So a digest that cannot be taken keeps the decode on the driver and
    makes a Worker refuse the split; a cancel or an exit (``BaseException``)
    passes through. The declines and the WARNING name the file as ``label``
    (its folder and name; the file name when none is given), never by its full
    path. Each tensor is read a chunk at a time, so the hash holds one chunk
    beside the weights; it reads every byte on each call, about 1.1 to 2 GiB/s
    on a GB10's CPU.
    """
    name = label or os.path.basename(str(path))
    try:
        digest = _weight_fingerprint(vae, path, name)
    except Decline:
        raise
    except Exception as exc:
        raise _fault(path, name, exc, f"the digest of {name} could not be taken") from exc
    forget(str(path))
    return digest


def said(exc: BaseException, path: str | None = None, name: str = "") -> str:
    """``exc``'s kind and message for a line a user may report, with no full
    path in it: an OSError reads as its number and text without the file names
    it carries, ``path`` anywhere else reads as ``name``, and any other file as
    its own name without its folders (``log.without_folders``)."""
    if isinstance(exc, OSError) and exc.strerror:
        text = exc.strerror if exc.errno is None else f"[Errno {exc.errno}] {exc.strerror}"
    else:
        text = str(exc) if not path else str(exc).replace(str(path), name)
        text = without_folders(text)
    return f"{type(exc).__name__}: {text}"


def _fault(path: str, name: str, exc: Exception, what: str) -> Decline:
    """The ``Decline`` ``what (<kind>: <message>)`` for an error the digest did
    not expect, logged as one WARNING per file and error kind."""
    detail = said(exc, path, name)
    warn_once(str(path), exc, f"the VAE weight digest of {name} could not be taken ({detail})")
    return Decline(f"{what} ({detail})")


def warn_once(scope: str, exc: BaseException, what: str) -> None:
    """Log ``what`` as one WARNING, once per ``scope`` and ``exc``'s kind until
    ``forget(scope)``: a fault that lasts logs once, not on every decode."""
    key = (scope, type(exc).__name__)
    with _WARNED_LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    log.warning("%s, so this side does not split the decode; this warning comes back once the same step has "
                "succeeded again", what)


def forget(scope: str) -> None:
    """Let ``warn_once`` log again for ``scope``: its step has just succeeded."""
    with _WARNED_LOCK:
        _WARNED.difference_update({key for key in _WARNED if key[0] == scope})


def _weight_fingerprint(vae: Any, path: str, name: str) -> WeightDigest:
    """``weight_fingerprint``'s work, which may raise any error."""
    import hashlib

    import torch

    from .refusal import untagged
    from .safetensors_header import SafetensorsHeaderError, read_safetensors_header

    if not str(path).lower().endswith(_SAFETENSORS_SUFFIXES):
        raise Decline("the VAE file is not a safetensors file, so the entries it supplies cannot be read")
    try:
        header = read_safetensors_header(path)
    except SafetensorsHeaderError as exc:
        raise Decline(f"the VAE file's safetensors header cannot be read ({untagged(str(exc)).replace(str(path), name)})") from exc
    state_fn = getattr(getattr(vae, "first_stage_model", None), "state_dict", None)
    if not callable(state_fn):
        raise Decline("the VAE holds no weights to read")
    try:
        state = state_fn()
    except Exception as exc:
        raise _fault(path, name, exc, "the VAE's weights could not be read") from exc
    if not isinstance(state, dict):
        raise Decline("the VAE's weights could not be read (its state is not a mapping)")
    file = header.tensors
    for key in sorted(file):
        if key not in state:
            continue
        held = state[key]
        if not isinstance(held, torch.Tensor):
            raise Decline(f"ComfyUI holds the file's {key!r} as a {type(held).__name__}, not a tensor")
        if tuple(held.shape) != file[key].shape:
            raise Decline(f"ComfyUI holds the file's {key!r} with shape {list(held.shape)} where the file "
                          f"has {list(file[key].shape)}")
    tensors = {key: value for key, value in state.items() if isinstance(value, torch.Tensor)}
    unheld = sorted(key for key in file if key not in tensors)
    framed = sorted(key for key in tensors if key not in file)
    if unheld and framed:
        raise Decline(f"ComfyUI does not hold {len(unheld)} of the file's entries under their names (such as "
                      f"{unheld[0]!r}) and holds {len(framed)} the file does not supply (such as {framed[0]!r}), "
                      "so its loader may have renamed or converted a weight")
    if len(tensors) == len(framed):
        raise Decline("ComfyUI holds none of the file's entries under their names")
    compute = getattr(vae, "vae_dtype", None)
    if not isinstance(compute, torch.dtype) or not compute.is_floating_point:
        compute = None
    digest, in_host_memory = hashlib.sha256(), in_host_memory_in_turn()
    try:
        layers = handed(vae)
        for key in sorted(tensors):
            tensor = tensors[key]
            dtype = compute if compute is not None and tensor.is_floating_point() else tensor.dtype
            if key not in file:
                digest.update(f"framed\0{key}\0{sorted(tensor.shape)}\0{dtype}\0".encode())
                continue
            count = int(tensor.numel())
            digest.update(f"held\0{key}\0{tuple(tensor.shape)}\0{dtype}\0{count}\0".encode())
            with as_handed(layers[key]) if key in layers else nullcontext(tensor) as used:
                flat = in_file_order(vae, key, used).detach().reshape(-1)
                for start in range(0, count, FINGERPRINT_CHUNK_ELEMENTS):
                    chunk = flat[start:start + FINGERPRINT_CHUNK_ELEMENTS].to(dtype)
                    digest.update(in_host_memory(chunk.contiguous().view(torch.uint8)).numpy().tobytes())
    except NoCensus as exc:
        raise Decline(str(exc)) from exc
    except Exception as exc:
        raise _fault(path, name, exc, "the VAE's weights could not be read") from exc
    if unheld:
        _hash_file_entries(digest, path, header, unheld, name)
    return WeightDigest(digest=digest.hexdigest()[:32], held=len(tensors) - len(framed), framed=len(framed),
                        unheld=len(unheld), dtype=str(compute) if compute is not None else "the stored dtypes",
                        identity=header.file_identity)


def _hash_file_entries(digest: Any, path: str, header: Any, keys: list[str], name: str) -> None:
    """Hash the bytes of the file entries ``keys``, a bounded read at a time, from the file ``header`` read."""
    from .safetensors_header import SafetensorsFileIdentity

    chunk_bytes = FINGERPRINT_CHUNK_ELEMENTS * 4
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    except OSError as exc:
        raise _fault(path, name, exc, "the VAE file could not be read") from exc
    try:
        for key in keys:
            entry = header.tensors[key]
            digest.update(f"unheld\0{key}\0{entry.shape}\0{entry.dtype}\0{entry.nbytes}\0".encode())
            offset, remaining = entry.start, entry.nbytes
            while remaining:
                chunk = os.pread(fd, min(remaining, chunk_bytes), offset)
                if not chunk:
                    raise Decline(f"the VAE file ended inside its entry {key!r}")
                digest.update(chunk)
                offset += len(chunk)
                remaining -= len(chunk)
        if SafetensorsFileIdentity.from_stat(os.fstat(fd)) != header.file_identity:
            raise Decline("the VAE file changed while its entries were read")
    except OSError as exc:
        raise _fault(path, name, exc, "the VAE file could not be read") from exc
    finally:
        os.close(fd)


def known_revision(value: Any) -> bool:
    """Require positive evidence in the checkout label both peers send."""
    return (type(value) is str and len(value) == 12 and value != "0" * 12
            and all(ch in "0123456789abcdef" for ch in value))


def mismatches(driver: dict[str, Any], here: dict[str, Any]) -> list[str]:
    """The compared fields that differ, as ``field: here != driver`` text."""
    if not known_revision(driver.get("comfy")) or not known_revision(here.get("comfy")):
        return ["the loaded ComfyUI revision is missing or unreadable"]
    return [f"{name} {here.get(name)!r} differs from the driver's {driver.get(name)!r}"
            for name in COMPARED if here.get(name) != driver.get(name)]


def _resolve(binding: dict[str, Any], registry: dict[str, Any]) -> Any:
    key = binding.get("registry")
    if key is not None:
        fn = registry.get(key)
        if fn is None:
            raise Decline(f"attention {key!r} is not available on this host")
        return fn
    name = str(binding.get("name", ""))
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for attribute in parts[cut:]:
                obj = getattr(obj, attribute)
        except AttributeError:
            break
        if callable(obj):
            return obj
    raise Decline(f"attention {name!r} cannot be found on this host")


def _apply_flags(wanted: dict[str, Any]) -> None:
    """Set ``wanted``, the float32 matmul precision last.

    ``cuda.matmul.allow_tf32`` is a legacy alias of that precision. Written after
    it, the alias turns "highest" into "high", or it leaves torch's state mixed and
    the precision getter raises, after "medium" with either value (measured on
    torch 2.15.0). Written last, the precision sets every backend at once.
    """
    for name, value in wanted.items():
        if name != _PRECISION:
            _set_flag(name, value)
    if _PRECISION in wanted:
        _set_flag(_PRECISION, wanted[_PRECISION])


def _unread_flags(wanted: dict[str, Any]) -> list[str]:
    """The flags of ``wanted`` that do not read back, every one when torch cannot say."""
    try:
        now = backend_flags()
    except Exception:
        return sorted(wanted)
    return [name for name, value in wanted.items() if now.get(name) != value]


@contextmanager
def adopted(fsm: Any, driver: dict[str, Any]) -> Iterator[None]:
    """Decode under the driver's attention functions and backend flags, then restore.

    Callers hold the actor's GPU lock, so no render runs under these settings.
    """
    registry = _registry()
    plans: list[tuple[Any, str, Any]] = []
    from .vae_decode_census import attention_digest

    sites, own = _sites(fsm)
    sent = driver.get("attention", {})
    if not isinstance(sent, dict) or sites.keys() != sent.keys():
        raise Decline("the attention binding sites differ between this host and the driver")
    for key, target in sites.items():
        binding = sent[key]
        if not isinstance(binding, dict) or not binding.get("code"):
            raise Decline(f"no readable attention code from the driver at {key}")
        fn = _resolve(binding, registry)
        if attention_digest(fn, own) != binding["code"]:
            raise Decline(f"attention code differs from the driver's at {key}")
        plans.append((target, _ATTENTION_NAME, fn))
    here = backend_flags()
    flags = {name: value for name, value in dict(driver.get("flags") or {}).items()
             if name in here and here[name] != value}
    saved = {name: here[name] for name in flags}
    undo: list[tuple[Any, str, Any]] = []
    try:
        _apply_flags(flags)
        unread = _unread_flags(flags)
        if unread:
            raise Decline(f"this host does not hold the driver's torch flags {', '.join(unread)}")
        for target, attribute, value in plans:
            undo.append((target, attribute, getattr(target, attribute)))
            setattr(target, attribute, value)
        yield
    finally:
        for target, attribute, old in reversed(undo):
            setattr(target, attribute, old)
        _apply_flags(saved)
