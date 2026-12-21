"""Correlated Worker constructor diagnostic capture across Monarch spawn races.

Under Monarch direct spawn, ``ActorMesh.initialized`` can fail with a
generic lifecycle status such as ``Failed(stopping)=0..1`` while the Worker
constructor's traceback travels separately through ``unhandled_fault_hook``.
Each fleet creation installs a per-attempt observer on ``monarch.actor``'s
fault hook (always forwarding through immutable delegate links to the existing
hook) and correlates captured faults strictly by the exact spawned
``ActorMesh`` name (``workers._name``).
Standard library plus leaf helpers only; never imports ``monarch`` eagerly.
"""
from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from . import retired_meshes

_ABORTED = "actor explicitly aborted due to: "
_TRACEBACK = "Traceback (most recent call last):"
_DIAG_NAME_TIMEOUT_S = 2.0
_DIAG_WAIT_S = 2.0


def worker_words(text: str) -> str | None:
    """The failing actor's own exception line inside a Monarch supervision text.

    Under direct spawn Monarch reports a GPUWorker constructor that raised from
    ``initialized`` as "error spawning actor mesh: statuses: Failed(supervisor
    proxy ...", with the Worker's traceback nested inside; managed spawn
    reported it from the first call. Both nest it after ``_ABORTED``. Returns
    the line that closes the last traceback there, or None when the text holds
    none.
    """
    lines = text.splitlines()
    start = max((index for index, line in enumerate(lines) if _ABORTED in line), default=None)
    if start is None:
        return None
    head = lines[start].split(_ABORTED, 1)[1].strip()
    if head and head != _TRACEBACK:
        return head
    base = len(lines[start]) - len(lines[start].lstrip())
    words = None
    for line in lines[start + 1:]:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if not stripped:
            continue
        if indent < base:
            break
        if indent > base:
            continue
        if stripped == _TRACEBACK:
            words = None
        elif words is None and not stripped.startswith(("During handling", "The above exception")):
            words = stripped
    return words


def lead_with_worker_words(text: str, fallback_words: str | None = None) -> str:
    """Prefix ``text`` with constructor words from ``text`` or correlated fallback."""
    words = worker_words(text) or fallback_words
    return text if not words or text.startswith(words) else f"{words}; Monarch reported: {text}"


def _extract_failure_words(failure: Any) -> tuple[str | None, str | None]:
    """Read ``(mesh_name, worker_words)`` best-effort without raising."""
    raw = ""
    try:
        candidate = str(failure)
        if isinstance(candidate, str):
            raw = candidate
    except Exception:
        raw = ""
    report = ""
    report_fn = getattr(failure, "report", None)
    if callable(report_fn):
        try:
            candidate = report_fn()
            if isinstance(candidate, str):
                report = candidate
        except Exception:
            report = ""
    name = retired_meshes.mesh_name(raw, failure)
    if name is None and report:
        name = retired_meshes.mesh_name(report, failure)
    words = worker_words(report) if report else None
    if words is None and raw:
        words = worker_words(raw)
    return name, words


def _format_words(entries: list[str]) -> str | None:
    """Format buffered rank diagnostics deterministically (sorted when multiple)."""
    if not entries:
        return None
    if len(entries) == 1:
        return entries[0]
    return "; ".join(sorted(entries))


class _HookLink:
    """One immutable hook wrapper node; its delegate never changes after install."""

    __slots__ = ("delegate", "dispatcher", "registry")

    def __init__(self, registry: _ModuleRegistry, delegate: Any) -> None:
        self.registry = registry
        self.delegate = delegate
        self.dispatcher: Callable[[Any], Any] = self._dispatch

    def _dispatch(self, failure: Any) -> Any:
        # Deliver once per (registry, failure) even when an external wrapper
        # chains two links, while allowing distinct nested faults through.
        active = _DISPATCH_STATE.active
        key = (id(self.registry), id(failure))
        delivered = key in active
        if not delivered:
            active.add(key)
            try:
                with _HOOK_LOCK:
                    observers = tuple(self.registry.observers)
                for observer in observers:
                    try:
                        observer.record(failure)
                    except Exception:
                        pass
                return self.delegate(failure) if callable(self.delegate) else None
            finally:
                active.discard(key)
        return self.delegate(failure) if callable(self.delegate) else None


class _ModuleRegistry:
    __slots__ = ("links", "module", "observers")

    def __init__(self, module: Any) -> None:
        self.module = module
        self.observers: set[SpawnFaultObserver] = set()
        self.links: list[_HookLink] = []


class _DispatchLocal(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.active: set[tuple[int, int]] = set()


_DISPATCH_STATE = _DispatchLocal()
_HOOK_LOCK = threading.Lock()
_REGISTRIES: dict[int, _ModuleRegistry] = {}


class SpawnFaultObserver:
    """Per-attempt buffer of constructor failure words keyed by exact mesh name."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._words_by_mesh: dict[str, list[str]] = {}
        self._module: Any | None = None

    def record(self, failure: Any) -> None:
        name, words = _extract_failure_words(failure)
        if not name or not words:
            return
        with self._cond:
            if self._closed:
                return
            entries = self._words_by_mesh.setdefault(name, [])
            if words not in entries:
                entries.append(words)
            self._cond.notify_all()

    def wait_for_mesh(
        self,
        mesh_name: str,
        timeout_s: float,
        *,
        deadline: float | None = None,
    ) -> str | None:
        """Return matching constructor words arriving before ``end`` (strict deadline).

        Returns as soon as at least one matching report for ``mesh_name`` is
        available before expiry; multiple distinct rank reports already buffered
        together are sorted deterministically.
        """
        if not mesh_name:
            return None
        now = time.monotonic()
        end = now + max(0.0, timeout_s)
        if deadline is not None:
            end = min(end, deadline)
        with self._cond:
            while True:
                now = time.monotonic()
                if now >= end:
                    return None
                entries = self._words_by_mesh.get(mesh_name)
                if entries:
                    return _format_words(entries)
                if self._closed:
                    return None
                self._cond.wait(end - now)

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        module = self._module
        self._module = None
        if module is None:
            return
        with _HOOK_LOCK:
            reg = _REGISTRIES.get(id(module))
            if reg is None or reg.module is not module:
                return
            reg.observers.discard(self)
            if not reg.observers:
                _REGISTRIES.pop(id(module), None)
                if reg.links:
                    by_id = {id(link.dispatcher): link for link in reg.links}
                    try:
                        installed = getattr(module, "unhandled_fault_hook", None)
                        target = installed
                        while (link := by_id.get(id(target))) is not None and link.dispatcher is target:
                            target = link.delegate
                        if target is not installed:
                            module.unhandled_fault_hook = target
                    except Exception:
                        pass


def observe_spawn_faults() -> SpawnFaultObserver:
    """Attach a per-attempt observer to ``monarch.actor.unhandled_fault_hook`` if loaded."""
    observer = SpawnFaultObserver()
    module: Any = sys.modules.get("monarch.actor")
    if module is None or not hasattr(module, "unhandled_fault_hook"):
        return observer
    with _HOOK_LOCK:
        reg = _REGISTRIES.get(id(module))
        if reg is None or reg.module is not module:
            reg = _ModuleRegistry(module)
            _REGISTRIES[id(module)] = reg
        current = getattr(module, "unhandled_fault_hook", None)
        if not reg.links or current is not reg.links[-1].dispatcher:
            link = _HookLink(reg, current)
            try:
                module.unhandled_fault_hook = link.dispatcher
            except Exception:
                if not reg.observers and not reg.links:
                    _REGISTRIES.pop(id(module), None)
                return observer
            reg.links.append(link)
        reg.observers.add(observer)
        observer._module = module
    return observer


def recover_worker_words(
    observer: SpawnFaultObserver | None,
    workers: Any,
    deadline: float,
    read_name: Callable[[Any, float], str | None],
) -> str | None:
    """Resolve ``workers``'s exact mesh name and return correlated constructor words."""
    if observer is None or workers is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    name = read_name(workers, min(_DIAG_NAME_TIMEOUT_S, remaining))
    if not isinstance(name, str) or not name:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    wait_s = min(_DIAG_WAIT_S, remaining)
    return observer.wait_for_mesh(name, wait_s, deadline=deadline)
