"""A stand-in for ComfyUI's prompt queue, as ``server.PromptServer.instance.prompt_queue`` holds it.

``PromptQueue.get`` puts the item it hands the executor in ``currently_running``
under a task id from a counter it never reuses, and ``get_current_queue_volatile``
lists those items. The driver keys a prompt's spend marks and price records by
that task id (``driver_spend_marks.queue_key``); where it cannot read one, no
mark matches. A test that reads a mark back therefore runs its prompt here, as
ComfyUI would, and a test of a new run of the same prompt id starts one here.
The canary's driver spend seam checks the shape against ComfyUI itself.

The name keeps clear of ``comfy_``: the test session's module guard counts a
``comfy_*`` module as ComfyUI's, and a test that imports a spend test file
part way through would be failed for leaving it behind.
"""
from __future__ import annotations

import sys
import threading
import types
from collections.abc import Callable
from typing import Any


class RunningQueue:
    """``currently_running`` and ``get_current_queue_volatile`` as ComfyUI's ``PromptQueue`` has them.

    ``executing`` (optional) names the prompt the test's executing context runs:
    reading the queue then starts a run of it, as ComfyUI's ``get`` did before
    the executor ran it, when no run of it is under way.
    """

    def __init__(self, executing: Callable[[], str | None] | None = None) -> None:
        self.mutex = threading.RLock()
        self.task_counter = 0
        self._running: dict[int, tuple] = {}
        self._executing = executing

    def run(self, prompt_id: str, graph: Any = None, number: int = 0) -> int:
        """Start one run of ``prompt_id``, the earlier run done; return its task id."""
        with self.mutex:
            self._running.clear()
            task_id = self.task_counter
            self._running[task_id] = (number, prompt_id, graph if graph is not None else {}, {}, [])
            self.task_counter += 1
            return task_id

    @property
    def currently_running(self) -> dict[int, tuple]:
        with self.mutex:
            prompt_id = self._executing() if self._executing is not None else None
            if prompt_id is not None and all(item[1] != prompt_id for item in self._running.values()):
                self.run(prompt_id)
            return self._running

    def get_current_queue_volatile(self) -> tuple[list, list]:
        return list(self.currently_running.values()), []


def install(monkeypatch: Any, queue: RunningQueue) -> RunningQueue:
    """Make ``queue`` the running server's prompt queue for one test."""
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(  # type: ignore[attr-defined]
        instance=types.SimpleNamespace(prompt_queue=queue))
    monkeypatch.setitem(sys.modules, "server", server)
    return queue
