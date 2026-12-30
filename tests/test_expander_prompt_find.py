"""The empty-task-prompt refusal reads Replace Text's ``find`` as ComfyUI runs it.

Replace Text hands on its text with every ``find`` replaced by the request, so
over an empty task prompt the request still reaches Generate Text when the find
is empty too (``"".replace("", request)`` is the request), and the check cannot
say what comes through a find the graph does not state. Neither refuses. A find
that holds the marker over an empty task prompt still refuses. The shipped
MiniMax-H3-Image graphs, converted as the sweep converts them, run through the
refusal the loader, sampler and Identity Gate raise.
"""
from __future__ import annotations

import itertools

import pytest

from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import expander_prompt
from test_expander_prompt import FAMILY_GRAPHS, UNMARKED, _empty_sentence, _one, _switched_on


def _with_find(name: str, task: str, find: object) -> dict:
    graph = _switched_on(name, task)
    _, splice = _one(graph, "StringReplace")
    splice["find"] = find
    return graph


@pytest.mark.parametrize("name", FAMILY_GRAPHS)
@pytest.mark.parametrize("task, find", [("", ""), (" ", " "), ("\n", "\n")])
def test_an_empty_find_over_an_empty_task_prompt_hands_on_the_request(name, task, find):
    graph = _with_find(name, task, find)
    # What ComfyUI's Replace Text hands Generate Text: the request itself.
    assert task.replace(find, "a red bicycle").strip() == "a red bicycle"
    assert expander_prompt.dead_expander(graph) is None
    assert expander_prompt.refuse_dead_expander(graph) is None


@pytest.mark.parametrize("name", FAMILY_GRAPHS)
def test_a_find_the_graph_does_not_state_refuses_nothing(name):
    # Wired to a node whose text the graph does not state.
    graph = _with_find(name, "", ["find_maker", 0])
    graph["find_maker"] = {"class_type": "SomeTextMaker", "inputs": {}}
    assert expander_prompt.dead_expander(graph) is None
    assert expander_prompt.refuse_dead_expander(graph) is None


@pytest.mark.parametrize("name", FAMILY_GRAPHS)
def test_a_find_from_a_text_box_is_read_as_a_typed_one(name):
    graph = _with_find(name, "", ["find_box", 0])
    graph["find_box"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}}
    assert expander_prompt.dead_expander(graph) is None
    graph["find_box"]["inputs"]["value"] = "{input text}"
    assert expander_prompt.dead_expander(graph) == _empty_sentence(graph)


@pytest.mark.parametrize("name", FAMILY_GRAPHS)
def test_the_marker_over_an_empty_task_prompt_still_refuses(name):
    graph = _with_find(name, "", "{input text}")
    assert expander_prompt.dead_expander(graph) == _empty_sentence(graph)
    with pytest.raises(UnsupportedModelError):
        expander_prompt.refuse_dead_expander(graph)


MARKER = "{input text}"
REQUEST = "a red bicycle"
# What each task prompt makes of a request it is given.
TASKS = {"empty": ("", "empty"), "marked": (f"Rewrite: {MARKER}", None), "unmarked": (UNMARKED, "lost"),
         "already says it": (f"Rewrite: {REQUEST} by a wall", None)}


@pytest.mark.parametrize(("find", "request_from", "task"),
                         itertools.product(["typed", "boxed"], ["typed", "boxed", "a node"], TASKS))
def test_every_way_to_hand_over_the_find_and_the_request_answers_alike(find, request_from, task):
    """Only a typed find with a wired request was read over a task prompt with words in it: from a
    text box, or with the request typed into Replace Text, the request was lost without a word."""
    held, answer = TASKS[task]
    graph = _with_find(FAMILY_GRAPHS[0], held, MARKER)
    splice_id, splice = _one(graph, "StringReplace")
    generate_id, _ = _one(graph, "TextGenerateV2")
    if find == "boxed":
        graph["find_box"] = {"class_type": "PrimitiveString", "inputs": {"value": MARKER}}
        splice["find"] = ["find_box", 0]
    if request_from == "typed":
        splice["replace"] = REQUEST
    elif request_from == "boxed":
        graph["request_box"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": REQUEST}}
        splice["replace"] = ["request_box", 0]
    else:
        graph["maker"] = {"class_type": "SomeTextMaker", "inputs": {}}
        splice["replace"] = ["maker", 0]
        if task == "already says it":
            answer = "lost"  # what the graph does not state cannot be found in the task prompt
    expected = {None: None, "empty": _empty_sentence(graph), "lost": expander_prompt.MISSING_MARKER.format(
        replace=splice_id, generate=generate_id, find=MARKER)}[answer]
    assert expander_prompt.dead_expander(graph) == expected


@pytest.mark.parametrize("asked", ["", "  \n"])
@pytest.mark.parametrize("boxed", [False, True])
def test_an_empty_request_loses_nothing(asked, boxed):
    graph = _with_find(FAMILY_GRAPHS[0], UNMARKED, MARKER)
    _, splice = _one(graph, "StringReplace")
    if boxed:
        graph["request_box"] = {"class_type": "PrimitiveString", "inputs": {"value": asked}}
        splice["replace"] = ["request_box", 0]
    else:
        splice["replace"] = asked
    assert expander_prompt.dead_expander(graph) is None
