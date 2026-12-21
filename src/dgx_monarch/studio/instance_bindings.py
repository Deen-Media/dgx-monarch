"""Stable per-instance projections of serialized subgraph widget identities."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from .drafts import DraftError, validate_value
from .subgraph_compile import Compiler, Context
from .workflows import SCALAR_TYPES, WorkflowError, _primitive_definition, binding_id, node_fields, widget_values


def _check_scalar_edits(keys: tuple[str, ...], schema: Mapping[str, Any],
                        edits: Mapping[str, Any], errors: list[str]) -> None:
    """Check supplied values whose source field disappears from the prompt."""
    for key in keys:
        if key in edits:
            try:
                validate_value(edits[key], schema)
            except DraftError as exc:
                errors.append(f"{key}: {exc}")


def inspect_bindings(
    workflow: dict[str, Any], info: Mapping[str, Any], graphs: dict[str, dict[str, Any]],
    edits: Mapping[str, Any], api: bool, errors: list[str],
) -> tuple[list[dict[str, Any]], list[str], set[tuple[str, ...]]]:
    """Resolve fields in execution order, before assigning App Mode selections."""
    bindings: list[dict[str, Any]] = []
    inactive: list[str] = []
    dropped_paths: set[tuple[str, ...]] = set()
    if len(graphs) > 1:
        try:
            # Unlisted draft keys must not affect expansion or make inspection fail.
            contexts = Compiler(workflow, dict(info), {}).contexts
        except WorkflowError as exc:
            errors.append(str(exc))
            return bindings, inactive, dropped_paths
    else:
        gid, graph = next(iter(graphs.items()))
        contexts = [Context(gid, graph["graph"], graph["nodes"], {}, ())]
    for context in contexts:
        gid = context.gid
        for nid, node in context.nodes.items():
            if not api and (nid in context.children or node.get("mode", 0) in (2, 4)):
                continue
            try:
                definition = info.get(node["type"], {})
                if node["type"] == "PrimitiveNode" and not api:
                    definition = _primitive_definition(nid, graphs[gid], info)
                if not definition:
                    continue
                values = widget_values(node, definition, api=api)
                sockets = [] if api else node.get("inputs", [])
                if not isinstance(sockets, list):
                    raise WorkflowError("UI workflow inputs must be an array")
                linked = {str(socket.get("name")) for socket in sockets
                          if isinstance(socket, dict) and socket.get("link") is not None}
                fields = node_fields(node, definition, values, api=api, edit=context.lookup(nid, edits, linked))
                if edits:
                    names = {name for name, _, _ in fields}
                    saved = node_fields(node, definition, values, api=api, edit=context.lookup(nid, {}, linked))
                    for name, schema, _ in saved:
                        if name in names or name in linked or schema["type"] not in SCALAR_TYPES:
                            continue
                        if api and isinstance(values.get(name), list):
                            continue
                        keys = context.keys(nid, name)
                        _check_scalar_edits(keys, schema, edits, errors)
                        inactive.extend(keys)
                        if context.path:
                            dropped_paths.add((*context.path, nid, name))
            except WorkflowError as exc:
                errors.append(f"{gid}:{nid}: {exc}")
                continue
            for name, schema, required in fields:
                if schema["type"] not in SCALAR_TYPES:
                    continue
                value = context.overrides.get((nid, name), values.get(name, schema.get("default")))
                is_link = name in linked or (api and isinstance(value, list))
                keys = context.keys(nid, name)
                if not api and node["type"] == "PrimitiveNode" and not is_link:
                    _check_scalar_edits(keys, schema, edits, errors)
                key, *aliases = keys
                label = f"{' / '.join(context.path)} · {name}" if context.path else name
                row: dict[str, Any] = {
                    "id": key, "source_identity": None, "instance_path": list(context.path),
                    "execution_node_id": context.execution_id(nid), "aliases": aliases,
                    "graph_id": gid, "node_id": nid, "input_name": name, "label": label,
                    "order": len(bindings), "prominent": False, "config": {}, "schema": schema,
                    "value": deepcopy(value), "required": required, "resolved": not is_link,
                    "reason": "Input is connected; edit its source instead" if is_link else None,
                }
                if len(graphs) > 1:
                    row["definition_binding_id"] = binding_id(gid, nid, name)
                bindings.append(row)
    return bindings, inactive, dropped_paths


def select_binding(identity: Any, name: str, bindings: list[dict[str, Any]], canonical: str) -> dict[str, Any] | None:
    direct = [row for row in bindings if identity == row["id"] or canonical == row["id"]
              or canonical in row.get("aliases", [])]
    if len(direct) == 1:
        return direct[0]
    # Legacy paths name actual host instances, whereas canonical definition IDs may be shared.
    path = str(identity).split(":")
    if len(path) > 1:
        from urllib.parse import unquote
        path = [unquote(part) for part in path]
        exact = [row for row in bindings if [*row.get("instance_path", []), row["node_id"]] == path
                 and row["input_name"] == name]
        if len(exact) == 1:
            return exact[0]
    if any(row.get("definition_binding_id") == canonical for row in bindings):
        raise WorkflowError("Shared subgraph binding is ambiguous; choose a specific instance")
    return None
