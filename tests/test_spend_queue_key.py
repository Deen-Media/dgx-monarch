"""The key of one run of a prompt, which the loader's spend marks and price records carry.

ComfyUI takes a client's prompt id and priority as sent, so only the task id
``PromptQueue.get`` assigns tells two runs of one id apart. Where the driver
cannot read that id, no mark may match: every spend then prices live. The
canary's driver spend seam pins the task id on ComfyUI itself; here its check
runs against stand-in queues.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

import prompt_queue_helpers
from dgx_monarch import driver_spend_marks

SUITE = Path(__file__).resolve().parent / "canary" / "comfy_seam_contracts.py"
PROMPT = "client-uuid"


class _Renamed:
    """An upstream rename of ``currently_running`` that keeps the volatile reader working."""

    def __init__(self) -> None:
        self.mutex = threading.RLock()
        self.running_tasks: dict[int, tuple] = {}
        self.task_counter = 0

    def run(self, prompt_id: str, number: int = 7) -> None:
        self.running_tasks = {self.task_counter: (number, prompt_id, {"1": {}}, {}, [])}
        self.task_counter += 1

    def get_current_queue_volatile(self):
        return list(self.running_tasks.values()), []


class _Raising:
    """A queue whose running dict raises when read."""

    @property
    def currently_running(self):
        raise RuntimeError("an upstream fault")


def _seam_check():
    spec = importlib.util.spec_from_file_location("comfy_seam_contracts_queue_key", SUITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._assert_running_task_counter


@pytest.fixture(autouse=True)
def _marks(monkeypatch):
    monkeypatch.setattr(driver_spend_marks, "_CHARGED", {})


def test_two_runs_of_one_prompt_id_and_priority_get_two_keys_on_comfys_queue(monkeypatch):
    queue = prompt_queue_helpers.install(monkeypatch, prompt_queue_helpers.RunningQueue())
    queue.run(PROMPT, number=7)
    first = driver_spend_marks.queue_key(PROMPT)
    assert driver_spend_marks.queue_key(PROMPT) == first  # one run reads one key
    driver_spend_marks.record(PROMPT, driver_spend_marks.GUIDE_TERM, 5)
    assert driver_spend_marks.charged(PROMPT, driver_spend_marks.GUIDE_TERM) == 5
    queue.run(PROMPT, number=7)
    assert driver_spend_marks.queue_key(PROMPT) != first
    assert driver_spend_marks.charged(PROMPT, driver_spend_marks.GUIDE_TERM) == 0


@pytest.mark.parametrize("server", ["renamed", "volatile only", "no server", "a reader that raises"])
def test_where_no_task_id_can_be_read_no_mark_matches(monkeypatch, server):
    """The renamed shape gave one key to two runs before; now no key is ever read twice."""
    renamed = _Renamed()
    queue = {"renamed": renamed,
             "volatile only": types.SimpleNamespace(get_current_queue_volatile=renamed.get_current_queue_volatile),
             "a reader that raises": _Raising()}.get(server)
    if queue is None:
        monkeypatch.delitem(sys.modules, "server", raising=False)
    else:
        prompt_queue_helpers.install(monkeypatch, queue)
    keys = []
    for _run in range(2):
        renamed.run(PROMPT)  # one client id, one priority
        driver_spend_marks.record(PROMPT, driver_spend_marks.GUIDE_TERM, 5)
        assert driver_spend_marks.charged(PROMPT, driver_spend_marks.GUIDE_TERM) == 0
        keys.append(driver_spend_marks.queue_key(PROMPT))
    assert keys[0] != keys[1]


def test_the_seam_check_fails_on_a_queue_without_currently_running_and_passes_on_comfys_shape():
    check = _seam_check()
    renamed = _Renamed()
    renamed.run("seam-prompt")
    with pytest.raises(AssertionError, match="no longer keys currently_running"):
        check(renamed, "seam-prompt", 0)
    queue = prompt_queue_helpers.RunningQueue()
    task_id = queue.run("seam-prompt")
    check(queue, "seam-prompt", task_id)
    with pytest.raises(AssertionError):
        check(queue, "another-prompt", task_id)
