"""What the loader priced for a prompt stops counting once another prompt runs beside it.

From 0.48.0 ComfyUI's ``--max-concurrent-workflows`` lets a second prompt run
while the first waits on an async node. The UNET loader prices a prompt against
the memory it finds, and marks what it charged, so a later encode, load or
sampler does not price it again. A prompt that ran in between has taken memory
the loader never saw, so its marks no longer count and each spend is checked
live. One prompt at a time, a second one queued included, changes nothing.

The marks run against a stand-in queue and, where a ComfyUI checkout is found,
against ComfyUI's own ``PromptQueue``. The sampler's side is in
``tests/test_requeue_price.py``.
"""
from __future__ import annotations

import logging
import types

import pytest

import prompt_queue_helpers
from checkout_dir_helpers import optional_comfy_dir
from dgx_monarch import driver_spend_marks, driver_spend_price
from test_driver_spend_price import _Guide, _guide, _refused, rig  # noqa: F401  # rig is a fixture

GIB = 2 ** 30
FIRST, SECOND = "first-prompt", "second-prompt"
GUIDE = driver_spend_marks.GUIDE_TERM


@pytest.fixture(autouse=True)
def _marks(monkeypatch):
    """Each test's queue counts its starts from 0, as only a new process does."""
    monkeypatch.setattr(driver_spend_marks, "_CHARGED", {})
    monkeypatch.setattr(driver_spend_marks, "_OVERLAPPED", {})


@pytest.fixture(params=["stand-in", "ComfyUI's own"])
def queue(request, monkeypatch):
    """The running server's prompt queue."""
    if request.param == "stand-in":
        return prompt_queue_helpers.install(monkeypatch, prompt_queue_helpers.RunningQueue())
    comfy = optional_comfy_dir()
    if comfy is None:
        pytest.skip("no ComfyUI checkout")
    return prompt_queue_helpers.install(monkeypatch, prompt_queue_helpers.comfys_queue(comfy))


def _marked(prompt_id: str, figure: int = 5) -> int:
    driver_spend_marks.record(prompt_id, GUIDE, figure)
    return driver_spend_marks.charged(prompt_id, GUIDE)


# The marks.

def test_a_mark_is_void_while_a_second_prompt_is_in_flight_and_after_it_ended(queue):
    queue.begin(FIRST)
    assert _marked(FIRST) == 5
    second = queue.begin(SECOND)
    assert driver_spend_marks.charged(FIRST, GUIDE) == 0
    queue.end(second)
    assert driver_spend_marks.charged(FIRST, GUIDE) == 0, "what the second prompt loaded is still there"


def test_a_mark_made_while_an_earlier_prompt_waits_is_void(queue):
    """The earlier prompt takes the turn back as soon as its async node returns, and then loads."""
    earlier = queue.begin(FIRST)
    queue.begin(SECOND)
    assert _marked(SECOND) == 0
    queue.end(earlier)
    assert driver_spend_marks.charged(SECOND, GUIDE) == 0
    assert driver_spend_marks.void_reason(SECOND), "it is alone now, but was not when the loader priced it"
    assert _marked(SECOND) == 5, "a price taken since then stands: nothing runs beside it any more"


def test_the_prompt_that_started_first_can_be_marked_again_once_it_is_alone(queue):
    """A price taken after the other prompt ended stands, until a next one starts."""
    queue.begin(FIRST)
    assert _marked(FIRST) == 5
    queue.end(queue.begin(SECOND))
    assert driver_spend_marks.charged(FIRST, GUIDE) == 0
    assert _marked(FIRST, 7) == 7 == driver_spend_marks.charged(FIRST, GUIDE)
    queue.end(queue.begin("third-prompt"))
    assert driver_spend_marks.charged(FIRST, GUIDE) == 0


def test_a_second_run_of_an_id_still_in_flight_reads_no_mark_of_the_first(queue):
    queue.begin(FIRST)
    assert _marked(FIRST) == 5
    queue.begin(FIRST)
    assert driver_spend_marks.charged(FIRST, GUIDE) == 0


def test_of_one_id_in_flight_twice_the_second_still_knows_once_the_first_has_ended(queue):
    """A node's context names the id alone, so the second run's question was noted under the first run."""
    first = queue.begin(FIRST, {"1": {}})
    second = queue.begin(FIRST, {"1": {}, "2": {}})
    assert _marked(FIRST) == 0
    queue.end(first)
    assert driver_spend_marks.void_reason(FIRST) == "another prompt ran beside this one"
    queue.end(second)
    queue.begin(FIRST)
    assert driver_spend_marks.void_reason(FIRST) == "", "a third run, alone from its start"


def test_of_one_id_in_flight_twice_a_node_gets_the_graph_that_holds_it(queue):
    queue.begin(FIRST, {"1": {}, "2": {}})
    queue.begin(FIRST, {"1": {}})
    assert set(driver_spend_price.running_graph(FIRST, "2")) == {"1", "2"}
    assert set(driver_spend_price.running_graph(FIRST, "1")) == {"1"}, "both hold it: the newest"
    assert set(driver_spend_price.running_graph(FIRST, "9")) == {"1"}


def test_a_prompt_that_starts_after_the_last_one_ended_keeps_its_marks(queue):
    """One prompt at a time: the second is queued while the first runs, and starts when it ends."""
    first = queue.begin(FIRST)
    assert _marked(FIRST) == 5
    if hasattr(queue, "put"):
        queue.put((1, SECOND, {}, {}, [], {}))
        assert driver_spend_marks.charged(FIRST, GUIDE) == 5, "a queued prompt has run nothing"
        queue.end(first)
        assert queue.get(timeout=1)[0][1] == SECOND
    else:
        queue.end(first)
        queue.begin(SECOND)
    assert _marked(SECOND) == 5
    assert driver_spend_marks.queue_key(SECOND) == driver_spend_marks.queue_key(SECOND)


@pytest.mark.parametrize("counter", [None, "7"], ids=["missing", "not a number"])
def test_a_mark_is_void_where_the_start_counter_cannot_be_read(monkeypatch, counter):
    queue = types.SimpleNamespace(currently_running={3: (0, FIRST, {}, {}, [])})
    if counter is not None:
        queue.task_counter = counter
    prompt_queue_helpers.install(monkeypatch, queue)
    assert _marked(FIRST) == 0
    assert "does not say whether another prompt ran" in driver_spend_marks.why_live(FIRST)


# The spend at the node that makes it.

@pytest.fixture
def marked(rig):  # noqa: F811
    """A still the loader charged at its size, on a box that has since filled up."""
    driver_spend_marks.record(rig.context["prompt"], GUIDE, 25 * GIB)
    rig.box.value = 12 * GIB
    return rig


def test_a_marked_encode_is_checked_live_after_another_prompt_ran(marked):
    marked.queue.end(marked.queue.begin(SECOND))
    with pytest.raises(driver_spend_price.DriverSpendCapacityError) as raised:
        _guide(1)
    text = _refused(raised)
    assert _Guide.calls == [] and marked.box.reads > 0
    assert ("needs 14.0 GiB on the driver's box, and the box has 7.0 GiB above its 5.0 GiB floor. "
            "Another prompt ran beside this one, so what the UNET Loader priced does not count here. "
            "Nothing was encoded.") in text


def test_a_marked_encode_with_room_after_another_prompt_runs_once_checked(marked, caplog):
    marked.queue.begin(SECOND)
    marked.box.value = 60 * GIB
    with caplog.at_level(logging.INFO, logger="dgx_monarch.driver_spend_price"):
        _guide(1)
    assert len(_Guide.calls) == 1 and marked.box.reads > 0
    assert "14.0 GiB charged against 55.0 GiB of room" in caplog.text


def test_a_marked_encode_of_the_only_prompt_reads_no_memory(marked):
    _guide(1)
    assert len(_Guide.calls) == 1 and marked.box.reads == 0
