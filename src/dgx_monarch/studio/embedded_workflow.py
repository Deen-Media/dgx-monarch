"""The workflow a job's saved files carry: its source graph with the settings that ran."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import suppress
from copy import deepcopy
from typing import Any

from .workflows import WorkflowError, compile_workflow, graph_index, inspect_workflow, is_api_prompt, widget_values


def _slots(node: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    """Where a node's saved widget values hold each input.

    The layout reads a list in widget order, so an input's place is the one where a mark changes
    what the layout reads for that input and for nothing else.
    """
    saved = node.get("widgets_values", [])
    if isinstance(saved, dict):
        return {name: name for name in saved}
    if node["type"] == "PrimitiveNode":
        return {"value": 0} if saved else {}
    held, slots = widget_values(node, info), {}
    for index in range(len(saved)):
        try:
            read = widget_values({**node, "widgets_values": [*saved[:index], ..., *saved[index + 1:]]}, info)
        except WorkflowError:
            continue  # A seed's control, or a choice whose own inputs follow it.
        slots.update({name: index for name in held if read == {**held, name: ...}})
    return slots


def _name_again(graphs: dict[str, dict[str, Any]], drawn: dict[str, dict[str, Any]], schema: dict[str, Any]) -> None:
    """Give each copy of the widget values by name what the list beside it holds now.

    A page that opens the file puts such a copy over the list: this pack's extension always does it with
    `dgxm_widgets` (web/js/dgx_monarch_widgets.js), and ComfyUI's page with `widgets_values_named` where its
    setting for that is on. The names of a primitive node's and an instance's values are the page's own to
    say, so where those changed the copy goes, and the page reads the list.
    """
    for graph_id, graph in graphs.items():
        for node_id, node in graph["nodes"].items():
            copies = [node[key] for key in ("dgxm_widgets", "widgets_values_named") if isinstance(node.get(key), dict)]
            if not copies:
                continue
            held = None
            if node["type"] in schema:
                with suppress(WorkflowError):  # A node that does not run needs no valid values.
                    held = widget_values(node, schema[node["type"]])
            if held is not None:
                for copy in copies:
                    copy.update(held)
            elif node.get("widgets_values") != drawn[graph_id]["nodes"][node_id].get("widgets_values"):
                node.pop("widgets_values_named", None)


def _places(nodes: Iterable[dict[str, Any]]) -> list[tuple[Any, Any]]:
    """Each value these nodes saved for a widget: the list or record that holds it, and its key there."""
    return [(saved, key) for node in nodes if isinstance(saved := node.get("widgets_values"), (list, dict))
            for key in (saved if isinstance(saved, dict) else range(len(saved)))]


def _shown(workflow: dict[str, Any], schema: dict[str, Any]) -> dict[tuple[str, str], Any]:
    """The value a graph gives each input, by the node and input names of its prompt.

    A graph that does not compile, as with a model this ComfyUI lacks, still tells what its fields hold.
    """
    inspection = inspect_workflow(workflow, schema)
    shown = {(row["execution_node_id"], row["input_name"]): row["value"]
             for row in inspection["bindings"] if row["resolved"]}
    for node_id, node in (inspection["prompt"] or {}).items():
        shown.update({(node_id, name): value for name, value in node["inputs"].items()})
    return shown


def _set_outside(workflow: dict[str, Any], schema: dict[str, Any], prompt: dict[str, Any],
                 graphs: dict[str, dict[str, Any]], owners: dict[str, dict[str, Any]]) -> None:
    """Set the values that an input takes from a primitive node or from its subgraph's instance.

    Which saved value reaches an input is the compiler's to say. So each one that equals what the input
    has now is changed in turn, and the change stays only where it gives the input the value that ran.
    """
    outside = _places(node for graph in graphs.values() for node in graph["nodes"].values()
                      if node["type"] == "PrimitiveNode" or node["type"] in graphs or "subgraph" in node)
    shown = _shown(workflow, schema)
    ran = {(node_id, name): value for node_id, node in prompt.items() for name, value in node["inputs"].items()}
    # What a graph does not tell before it compiles comes last.
    for target in sorted(ran, key=lambda target: target not in shown):
        value = ran[target]
        has = shown.get(target, value)
        if has == value:
            continue
        # An instance that saved no value of its own shows the one its inner node saved.
        for saved, key in (*outside, *_places([owners.get(target[0], {})])):
            if (before := saved[key]) != has:
                continue
            saved[key] = value
            now = _shown(workflow, schema)
            if now.get(target) == value:
                shown = now
                break
            saved[key] = before


def ran_workflow(submission: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any] | None:
    """A job's source graph with its widgets set to what ran, or None when they cannot say it.

    ComfyUI's page opens a saved file's `workflow` and only without one its `prompt`, and nodes read
    the same workflow while they run, so it must not hold other settings than the prompt beside it.
    The graph is therefore returned only when it compiles to exactly that prompt. It does not after a
    LoRA loader was added, or when one saved value would have to stand for two. An API prompt, which
    Reuse settings loads, is no graph that the page can open.
    """
    workflow, prompt = deepcopy(submission.get("workflow")), submission["prompt"]
    if not isinstance(workflow, dict) or is_api_prompt(workflow):
        return None
    edits = (submission.get("effective") or {}).get("values") or {}
    changed: dict[tuple[str, str], dict[str, Any]] = {}
    owners: dict[str, dict[str, Any]] = {}
    try:
        graphs = graph_index(workflow)
        for row in inspect_workflow(workflow, schema)["bindings"]:
            if row["graph_id"] is not None:
                owners[row["execution_node_id"]] = graphs[row["graph_id"]]["nodes"][row["node_id"]]
            if row["resolved"]:
                inputs = prompt.get(row["execution_node_id"], {}).get("inputs", {})
                # A primitive node is not in the prompt, so its own edit says what it gave.
                value = inputs.get(row["input_name"], edits.get(row["id"], row["value"]))
                if value != row["value"]:
                    changed.setdefault((row["graph_id"], row["node_id"]), {})[row["input_name"]] = value
        for (graph_id, node_id), values in changed.items():
            node = graphs[graph_id]["nodes"][node_id]
            slots = _slots(node, schema.get(node["type"], {}))
            for name in values.keys() & slots.keys():
                node["widgets_values"][slots[name]] = values[name]
        _set_outside(workflow, schema, prompt, graphs, owners)
        _name_again(graphs, graph_index(submission["workflow"]), schema)
        return workflow if compile_workflow(workflow, schema) == prompt else None
    except WorkflowError:
        return None
