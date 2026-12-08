"""A pending consent card names the prompt that raised it, and no other.

An automatic client of the driver (the sweep) grants or dismisses only a card
of its own prompt, so the stamp must be the prompt whose refusal raised the
card. It comes from ComfyUI's executing context. The server's
``last_prompt_id`` is never cleared, so it stands in only while the queue
still shows that prompt running; a card raised while nothing runs names no
prompt. ComfyUI's context, server and queue are faked here.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from dgx_monarch import consent_pending


@pytest.fixture(autouse=True)
def _no_cards():
    consent_pending.clear_all()
    yield
    consent_pending.clear_all()


def _comfy(monkeypatch, *, executing: str | None = None, last: str | None = None,
           running: tuple[str, ...] = ()) -> None:
    """Fake what ComfyUI shows: the executing context, the last prompt started, the running queue."""
    utils = types.ModuleType("comfy_execution.utils")
    utils.get_executing_context = lambda: (
        SimpleNamespace(prompt_id=executing, node_id="7", list_index=None) if executing else None)
    monkeypatch.setitem(sys.modules, "comfy_execution", types.ModuleType("comfy_execution"))
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", utils)
    queue = SimpleNamespace(get_current_queue_volatile=lambda: (
        [(number, prompt_id, {}, {}, []) for number, prompt_id in enumerate(running)], []))
    server = types.ModuleType("server")
    server.PromptServer = SimpleNamespace(
        instance=SimpleNamespace(last_prompt_id=last, prompt_queue=queue))
    monkeypatch.setitem(sys.modules, "server", server)


def _raise_card(tmp_path, context: str = "k") -> dict:
    checkpoint = tmp_path / "m.safetensors"
    if not checkpoint.exists():  # the question's key reads the file's identity
        checkpoint.write_bytes(b"stub")
    card = consent_pending.register_pending(consent_pending.ConsentDescriptor(
        kind="rescue-slab", path=str(checkpoint),
        memo_context={"combo_key": context, "weight_dtype": "default"},
        combo_key=context, artifacts="a", artifact="m.safetensors"))
    assert card is not None
    return card


def test_a_card_names_the_prompt_whose_node_raised_it(tmp_path, monkeypatch):
    """The executing context wins over a server value that names another prompt."""
    _comfy(monkeypatch, executing="prompt-in-context", last="another-prompt",
           running=("another-prompt",))
    card = _raise_card(tmp_path)
    assert card["prompt_id"] == "prompt-in-context"
    [listed] = consent_pending.pending_cards()
    assert listed["prompt_id"] == "prompt-in-context"


def test_a_card_raised_off_the_nodes_thread_names_the_prompt_the_queue_shows_running(
        tmp_path, monkeypatch):
    _comfy(monkeypatch, last="prompt-running", running=("prompt-running",))
    assert _raise_card(tmp_path)["prompt_id"] == "prompt-running"


def test_a_card_raised_after_a_prompt_ended_does_not_name_it(tmp_path, monkeypatch):
    """ComfyUI never clears last_prompt_id; the queue no longer shows the prompt."""
    _comfy(monkeypatch, last="prompt-that-ended", running=("a-later-prompt",))
    assert "prompt_id" not in _raise_card(tmp_path)


def test_a_card_raised_off_the_nodes_thread_while_two_prompts_run_names_neither(tmp_path, monkeypatch):
    """Where ComfyUI runs prompts side by side, the one started last need not be the raiser."""
    _comfy(monkeypatch, last="prompt-b", running=("prompt-a", "prompt-b"))
    assert "prompt_id" not in _raise_card(tmp_path)


def test_a_card_raised_with_no_comfyui_at_all_names_no_prompt(tmp_path, monkeypatch):
    for name in ("server", "comfy_execution", "comfy_execution.utils"):
        monkeypatch.setitem(sys.modules, name, None)  # an import of it raises ImportError
    assert "prompt_id" not in _raise_card(tmp_path)


def test_the_same_question_from_a_later_prompt_passes_the_card_to_that_prompt(tmp_path, monkeypatch):
    """One card stands per question: same id and key, and it names the prompt that asked last."""
    _comfy(monkeypatch, executing="prompt-a")
    first = _raise_card(tmp_path)
    _comfy(monkeypatch, executing="prompt-b")
    second = _raise_card(tmp_path)
    assert (second["id"], second["key"]) == (first["id"], first["key"])
    assert (first["prompt_id"], second["prompt_id"]) == ("prompt-a", "prompt-b")
    assert [card["prompt_id"] for card in consent_pending.pending_cards()] == ["prompt-b"]


def test_another_question_from_another_prompt_is_a_card_of_its_own(tmp_path, monkeypatch):
    _comfy(monkeypatch, executing="prompt-a")
    first = _raise_card(tmp_path, "question-one")
    _comfy(monkeypatch, executing="prompt-b")
    second = _raise_card(tmp_path, "question-two")
    assert first["key"] != second["key"]
    assert sorted(card["prompt_id"] for card in consent_pending.pending_cards()) == [
        "prompt-a", "prompt-b"]
