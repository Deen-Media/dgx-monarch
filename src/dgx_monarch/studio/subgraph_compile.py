"""Compile serialized subgraph instances without loading frontend JavaScript.

Subgraph interfaces use their serialized virtual input/output node identities.
Every instance gets separate execution IDs; source graph identities remain the
aliases for unique instances. Shared definitions use explicit instance paths.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from .widget_values import LINKED, MISSING, field_schema, layout_values, resolve_inputs
from .workflows import SCALAR_TYPES, WorkflowError, binding_id, graph_index, node_inputs

_MISSING = MISSING


@dataclass
class Context:
    gid: str
    graph: dict[str, Any]
    nodes: dict[str, Any]
    links: dict[str, tuple[str, int, str, int]]
    path: tuple[str, ...]
    parent: Context | None = None
    host: dict[str, Any] | None = None
    children: dict[str, Context] = field(default_factory=dict)
    overrides: dict[tuple[str, str], Any] = field(default_factory=dict)
    unique: bool = False
    scope: str = field(init=False)

    def __post_init__(self) -> None:
        if self.parent is None:
            self.scope = self.gid
        else:
            prefix = self.parent.scope if self.parent.path else "@instance/" + quote(self.parent.gid, safe="")
            self.scope = prefix + "/" + quote(self.path[-1], safe="")

    def execution_id(self, nid: str) -> str:
        if not self.path:
            return nid
        return "__studio_subgraph__" + "/".join(quote(part, safe="") for part in (*self.path, nid))

    def binding(self, nid: str, name: str) -> str:
        return binding_id(self.scope, nid, name)

    def keys(self, nid: str, name: str) -> tuple[str, ...]:
        """Only a single reachable instance can accept a definition edit."""
        key = self.binding(nid, name)
        if self.path and self.unique:
            return key, binding_id(self.gid, nid, name)
        return (key,)

    def lookup(self, nid: str, edits: Mapping[str, Any], linked: set[str]) -> Callable[[str], Any]:
        """Expand choices with this instance's edits, then its promoted defaults."""
        def edit(name: str) -> Any:
            if name in linked:
                return MISSING
            for key in self.keys(nid, name):
                if key in edits:
                    return edits[key]
            return self.overrides.get((nid, name), MISSING)
        return edit


class Compiler:
    def __init__(self, workflow: dict[str, Any], info: dict[str, Any], values: dict[str, Any]):
        from .workflow_compile import _link_rows
        self.info, self.values = info, values
        self.graphs = graph_index(workflow)
        self.contexts: list[Context] = []
        expanded = 0

        def expand(gid: str, path: tuple[str, ...], ancestry: frozenset[str],
                   parent: Context | None = None, host: dict[str, Any] | None = None) -> Context:
            nonlocal expanded
            if gid in ancestry or len(path) > 32:
                raise WorkflowError("Recursive subgraph definitions cannot execute")
            graph = self.graphs[gid]
            expanded += len(graph["nodes"])
            if expanded > 10000:
                raise WorkflowError("Expanded workflow exceeds 10000 nodes")
            context = Context(gid, graph["graph"], graph["nodes"], _link_rows(graph["graph"]), path, parent, host)
            self.contexts.append(context)
            for nid, node in context.nodes.items():
                if node.get("mode", 0) in {2, 4}:
                    continue
                child = node.get("subgraph")
                child_id = str(child.get("id", f"{gid}/node/{nid}")) if isinstance(child, dict) else node["type"]
                if child_id in self.graphs:
                    context.children[nid] = expand(child_id, (*path, nid), ancestry | {gid}, context, node)
            return context

        self.root = expand(next(iter(self.graphs)), (), frozenset())
        counts: dict[str, int] = {}
        for context in self.contexts:
            counts[context.gid] = counts.get(context.gid, 0) + 1
        scopes = {context.scope: context.gid for context in self.contexts if context.path}
        if scopes.keys() & counts.keys():
            raise WorkflowError("Subgraph definition and instance binding identities overlap")
        for key in values:
            scope, *parts = key.rsplit(":", 2)
            if counts.get(scope, 0) > 1:
                raise WorkflowError("Shared subgraph binding is ambiguous; select an instance-specific binding")
            if scope in scopes and ":".join([scopes[scope], *parts]) in values:
                raise WorkflowError("Both instance and legacy values were supplied for the same input")
        for context in reversed(self.contexts):
            context.unique = counts[context.gid] == 1
            self.promoted_values(context)

    def value(self, context: Context, nid: str, name: str, default: Any) -> Any:
        keys = context.keys(nid, name)
        return next((self.values[key] for key in keys if key in self.values), default)

    def proxy_target(self, context: Context, nid: str, name: str, depth: int = 0) -> tuple[Context, str, str]:
        if depth > 32:
            raise WorkflowError("Promoted widget nesting exceeds 32 levels")
        node = context.nodes.get(nid)
        if node is None:
            raise WorkflowError("Promoted widget references a missing node")
        if nid in context.children:
            properties = node.get("properties", {})
            if not isinstance(properties, dict):
                raise WorkflowError("Promoted widget properties must be an object")
            proxies = properties.get("proxyWidgets", [])
            if not isinstance(proxies, list):
                raise WorkflowError("Promoted widget mappings must be an array")
            matches = [proxy for proxy in proxies if isinstance(proxy, list) and len(proxy) == 2 and proxy[1] == name]
            if len(matches) != 1:
                raise WorkflowError("Nested promoted widget requires one explicit matching widget mapping")
            return self.proxy_target(context.children[nid], str(matches[0][0]), name, depth + 1)
        fields = {field: schema for field, schema, _ in node_inputs(self.info.get(node["type"], {}))}
        if name not in fields or fields[name]["type"] not in SCALAR_TYPES:
            raise WorkflowError("Promoted widget has no supported scalar type")
        sockets = node.get("inputs", [])
        if not isinstance(sockets, list) or any(not isinstance(socket, dict) for socket in sockets):
            raise WorkflowError("Malformed promoted widget input sockets")
        if any(socket.get("name") == name and socket.get("link") is not None for socket in sockets):
            raise WorkflowError("Promoted widget cannot override a connected input")
        return context, nid, name

    def promoted_values(self, context: Context) -> None:
        if context.host is None:
            return
        values = context.host.get("widgets_values", [])
        properties = context.host.get("properties", {})
        if not isinstance(properties, dict):
            raise WorkflowError("Promoted widget properties must be an object")
        proxies = properties.get("proxyWidgets", [])
        if not proxies:
            return  # Scalar interface values are resolved by name in external_input.
        if not isinstance(proxies, list) or not isinstance(values, list) or len(values) != len(proxies):
            raise WorkflowError("Promoted subgraph widgets need an explicit, ordered typed mapping")
        targets: set[tuple[tuple[str, ...], str, str]] = set()
        for proxy, value in zip(proxies, values, strict=True):
            if not isinstance(proxy, list) or len(proxy) != 2 or not isinstance(proxy[1], str):
                raise WorkflowError("Malformed promoted widget identity")
            nid, name = str(proxy[0]), proxy[1]
            target, target_node, target_name = self.proxy_target(context, nid, name)
            identity = (target.path, target_node, target_name)
            if identity in targets:
                raise WorkflowError("Promoted widgets map more than one value to the same input")
            targets.add(identity)
            target.overrides[target_node, target_name] = copy.deepcopy(value)

    def linked(self, context: Context, nid: str, index: int, socket: dict[str, Any], seen: frozenset[Any]) -> Any:
        if socket.get("link") is None:
            return _MISSING
        link = context.links.get(str(socket["link"]))
        if link is None or link[2:] != (nid, index):
            raise WorkflowError("Subgraph input link endpoint mismatch")
        return self.source(context, link[0], link[1], seen)

    def external_input(self, context: Context, slot: int, seen: frozenset[Any]) -> Any:
        interfaces = context.graph.get("inputs", [])
        if not isinstance(interfaces, list) or not 0 <= slot < len(interfaces):
            raise WorkflowError("Subgraph input slot is missing")
        interface = interfaces[slot]
        if context.parent is None or context.host is None:
            raise WorkflowError("Subgraph has no owning instance")
        sockets = context.host.get("inputs", [])
        for index, socket in enumerate(sockets):
            if socket.get("name") == interface.get("name"):
                result = self.linked(context.parent, str(context.host["id"]), index, socket, seen)
                if result is not _MISSING:
                    return result
        # Promoted scalar interface widgets are serialized in declaration order.
        scalar = [item for item in interfaces if item.get("type") in SCALAR_TYPES]
        serialized = context.host.get("widgets_values", [])
        if interface in scalar and not context.host.get("properties", {}).get("proxyWidgets"):
            position = scalar.index(interface)
            if isinstance(serialized, list) and position < len(serialized):
                return copy.deepcopy(serialized[position])
            if isinstance(serialized, dict) and interface.get("name") in serialized:
                return copy.deepcopy(serialized[interface["name"]])
        return _MISSING

    def source(self, context: Context, nid: str, slot: int, seen: frozenset[Any]) -> Any:
        key = (context.path, nid, slot)
        if key in seen or len(seen) > 256:
            raise WorkflowError("Subgraph link cycle or excessive depth")
        seen = seen | {key}
        input_node = str(context.graph.get("inputNode", {}).get("id", "-10"))
        if context.parent is not None and nid == input_node:
            return self.external_input(context, slot, seen)
        node = context.nodes.get(nid)
        if node is None:
            raise WorkflowError("Subgraph link references a missing node")
        if node.get("mode", 0) == 2:
            raise WorkflowError("A required source node is muted")
        if node.get("mode", 0) == 4:
            outputs, inputs = node.get("outputs", []), node.get("inputs", [])
            if not 0 <= slot < len(outputs):
                raise WorkflowError("Bypass output slot is missing")
            candidates = [(index, item) for index, item in enumerate(inputs)
                          if item.get("type") == outputs[slot].get("type") and item.get("link") is not None]
            if len(candidates) != 1:
                raise WorkflowError("Bypass needs one unambiguous input of the output type")
            return self.linked(context, nid, *candidates[0], seen)
        if node.get("mode", 0) != 0:
            raise WorkflowError("Unsupported node execution mode")
        if nid in context.children:
            child = context.children[nid]
            output_node = str(child.graph.get("outputNode", {}).get("id", "-20"))
            output_links = [link for link in child.links.values() if link[2:] == (output_node, slot)]
            if len(output_links) != 1:
                raise WorkflowError("Subgraph output requires exactly one source")
            return self.source(child, output_links[0][0], output_links[0][1], seen)
        if node["type"] == "Reroute":
            sockets = node.get("inputs", [])
            if slot != 0 or len(sockets) != 1:
                raise WorkflowError("Reroute needs one input")
            return self.linked(context, nid, 0, sockets[0], seen)
        if node["type"] == "PrimitiveNode":
            from .workflow_compile import primitive_value

            serialized = node.get("widgets_values", [])
            if slot != 0 or not isinstance(serialized, list) or not 1 <= len(serialized) <= 2:
                raise WorkflowError("Unsupported primitive serialization")
            if len(serialized) == 2 and serialized[1] not in {"fixed", "increment", "decrement", "randomize"}:
                raise WorkflowError("Unsupported primitive control")
            return primitive_value(self.value(context, nid, "value", serialized[0]))
        return [context.execution_id(nid), slot]

    def compile(self) -> dict[str, Any]:
        from .workflow_compile import _validate_prompt
        prompt: dict[str, Any] = {}
        for context in self.contexts:
            for nid, node in context.nodes.items():
                if nid in context.children or node["type"] in {"PrimitiveNode", "Reroute", "Note", "MarkdownNote"}:
                    continue
                if node.get("mode", 0) in {2, 4}:
                    continue
                if node.get("mode", 0) != 0:
                    raise WorkflowError("Unsupported node execution mode")
                definition = self.info.get(node["type"])
                if definition is None:
                    raise WorkflowError(f"Node type unavailable: {node['type']}")
                serialized = layout_values(node, definition)
                sockets = node.get("inputs", [])
                if not isinstance(sockets, list) or any(not isinstance(item, dict) for item in sockets):
                    raise WorkflowError("Malformed subgraph input sockets")
                by_name = {item.get("name"): (index, item) for index, item in enumerate(sockets)}
                linked = {name for name, (_, item) in by_name.items() if item.get("link") is not None}
                if len(by_name) != len(sockets):
                    raise WorkflowError("Duplicate or unsupported subgraph input sockets")

                fields = resolve_inputs(definition, {**serialized, **dict.fromkeys(linked, LINKED)},
                                        context.lookup(nid, self.values, linked), fill_defaults=True)
                # Unlinked helper sockets carry nothing; an undeclared link cannot be typed.
                if linked - {name for name, _, _ in fields}:
                    raise WorkflowError("Duplicate or unsupported subgraph input sockets")
                inputs: dict[str, Any] = {}
                for name, spec, _ in fields:
                    schema = field_schema(name, spec)
                    index, socket = by_name.get(name, (-1, {}))
                    value = self.linked(context, nid, index, socket, frozenset())
                    if name in linked and any(key in self.values for key in context.keys(nid, name)):
                        raise WorkflowError("Connected input cannot be overridden")
                    if value is _MISSING:
                        value = self.value(context, nid, name, context.overrides.get((nid, name), serialized.get(name, schema.get("default", _MISSING))))
                        if isinstance(value, list) and schema["type"] in SCALAR_TYPES:
                            raise WorkflowError("A scalar widget cannot supply a link")
                    if value is not _MISSING:
                        inputs[name] = copy.deepcopy(value)
                execution_id = context.execution_id(nid)
                if execution_id in prompt:
                    raise WorkflowError("Expanded subgraph execution identity collision")
                prompt[execution_id] = {"class_type": node["type"], "inputs": inputs}
        return _validate_prompt(prompt, self.info)


def compile_subgraphs(workflow: dict[str, Any], info: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    return Compiler(workflow, info, values).compile()
