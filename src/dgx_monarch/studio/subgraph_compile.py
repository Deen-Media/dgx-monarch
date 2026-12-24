"""Compile serialized subgraph instances without loading frontend JavaScript.

Subgraph interfaces use their serialized virtual input/output node identities.
Every instance gets separate execution IDs; source graph identities remain the
aliases for unique instances. Shared definitions use explicit instance paths.

An instance saves a value for each interface input the frontend draws as a
widget, by position, or for each ``proxyWidgets`` entry when it has that older
list. A widget with no saved value keeps the value of the inner widget it shows.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import accumulate, zip_longest
from typing import Any
from urllib.parse import quote

from .widget_values import (
    LINKED,
    MISSING,
    field_schema,
    finalize_inputs,
    layout_values,
    resolve_inputs,
    saved_primitive,
)
from .workflows import SCALAR_TYPES, WorkflowError, binding_id, graph_index, node_inputs

_MISSING = MISSING
# The older mapping names the instance's own interface input with this node id.
_INTERFACE = "-1"
# Helper widgets of the page that hold no input of the node.
_PAGE_ONLY = frozenset({"control_after_generate", "control_filter_list"})
_SAVE_AGAIN = "open and save the workflow again in a current ComfyUI, or import its Export (API)"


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
    # This instance's saved widget values, by interface slot.
    promoted: dict[int, Any] = field(default_factory=dict)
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


def _input_node(graph: Mapping[str, Any]) -> str:
    return str(graph.get("inputNode", {}).get("id", "-10"))


def _sockets(node: Mapping[str, Any]) -> list[dict[str, Any]]:
    sockets = node.get("inputs", [])
    if not isinstance(sockets, list) or any(not isinstance(socket, dict) for socket in sockets):
        raise WorkflowError("Malformed subgraph input sockets")
    return sockets


def _proxies(host: Mapping[str, Any]) -> list[Any]:
    """Return an instance's older widget list: [node id, widget name] entries, some with a deeper node id."""
    properties = host.get("properties", {})
    if not isinstance(properties, dict):
        raise WorkflowError("Promoted widget properties must be an object")
    proxies = properties.get("proxyWidgets") or []
    if not isinstance(proxies, list):
        raise WorkflowError("Promoted widget mappings must be an array")
    if any(not isinstance(proxy, list) or len(proxy) not in (2, 3) or not isinstance(proxy[1], str) for proxy in proxies):
        raise WorkflowError("Malformed promoted widget identity")
    return proxies


class Compiler:
    def __init__(self, workflow: dict[str, Any], info: dict[str, Any], values: dict[str, Any]):
        from .workflow_compile import _link_rows
        self.info, self.values = info, values
        self.graphs = graph_index(workflow)
        self.contexts: list[Context] = []
        self.slots: dict[str, list[int]] = {}
        self.feeds: dict[str, dict[int, list[tuple[str, int]]]] = {}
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
                child_id = self.child_id(gid, nid, node)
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

    @staticmethod
    def child_id(gid: str, nid: str, node: Mapping[str, Any]) -> str:
        """The definition an instance node would use; a plain node's type names none."""
        child = node.get("subgraph")
        return str(child.get("id", f"{gid}/node/{nid}")) if isinstance(child, dict) else str(node["type"])

    def interfaces(self, gid: str) -> list[dict[str, Any]]:
        interfaces = self.graphs[gid]["graph"].get("inputs", [])
        if not isinstance(interfaces, list) or any(not isinstance(item, dict) for item in interfaces):
            raise WorkflowError("Subgraph interface inputs must be objects in an array")
        return interfaces

    def fed(self, gid: str, slot: int) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield each inner (node id, socket) an interface input feeds, in the frontend's order."""
        if gid not in self.feeds:
            from .workflow_compile import _link_rows
            graph = self.graphs[gid]["graph"]
            links = _link_rows(graph)
            order = [str(link) for item in self.interfaces(gid) if isinstance(item.get("linkIds"), list)
                     for link in item["linkIds"]]
            feeds = self.feeds[gid] = {}
            for link in dict.fromkeys([*order, *links]):
                origin, origin_slot, target, index = links.get(link, ("", 0, "", 0))
                if origin == _input_node(graph):
                    feeds.setdefault(origin_slot, []).append((target, index))
        for nid, index in self.feeds[gid].get(slot, []):
            sockets = _sockets(self.graphs[gid]["nodes"].get(nid, {}))
            if index < len(sockets):
                yield nid, sockets[index]

    def widget_slots(self, gid: str, above: frozenset[str] = frozenset()) -> list[int]:
        """Return the interface slots an instance shows as widgets, in declaration order.

        Those are the inputs that reach an inner widget, through nested instances
        too. Its file marks that inner socket ``widget``. An input that feeds only
        plain sockets, whatever its type, is a socket and saves no value.
        """
        if gid in above or len(above) > 32:
            raise WorkflowError("Recursive subgraph definitions cannot execute")
        if gid not in self.slots:
            above = above | {gid}
            self.slots[gid] = [slot for slot in range(len(self.interfaces(gid)))
                               if any(self.is_widget(gid, nid, socket, above) for nid, socket in self.fed(gid, slot))]
        return self.slots[gid]

    def is_widget(self, gid: str, nid: str, socket: Mapping[str, Any], above: frozenset[str] = frozenset()) -> bool:
        child = self.child_id(gid, nid, self.graphs[gid]["nodes"][nid])
        if child in self.graphs:
            return self.named_slot(child, socket.get("name"), above) is not None
        return isinstance(socket.get("widget"), dict)

    def named_slot(self, gid: str, name: Any, above: frozenset[str] = frozenset()) -> int | None:
        """Return the slot of the interface widget with this name; ComfyUI keeps the names unique."""
        interfaces = self.interfaces(gid)
        return next((slot for slot in self.widget_slots(gid, above) if interfaces[slot].get("name") == name), None)

    def proxy_target(self, context: Context, proxy: list[Any], depth: int = 0) -> tuple[Context, Any]:
        """Return the context and key that hold a promoted value: an interface slot or (node, input)."""
        nid, name = str(proxy[0]), proxy[1]
        if depth > 32:
            raise WorkflowError("Promoted widget nesting exceeds 32 levels")
        if nid == _INTERFACE:
            slot = self.named_slot(context.gid, name)
            if slot is None:
                raise WorkflowError("Promoted widget references a missing subgraph input")
            return context, slot
        node = context.nodes.get(nid)
        if node is None:
            raise WorkflowError("Promoted widget references a missing node")
        for socket in _sockets(node):
            if socket.get("name") == name and socket.get("link") is not None:
                origin, slot, *_ = context.links.get(str(socket["link"]), ("", 0))
                if origin == _input_node(context.graph) and slot in self.widget_slots(context.gid):
                    return context, slot
                raise WorkflowError("Promoted widget cannot override a connected input")
        if node.get("mode", 0) in {2, 4}:
            return context, (nid, name)  # A node that does not run reads no value.
        if nid in context.children:
            child = context.children[nid]
            inner = [item for item in _proxies(node) if item[1] == name]
            if self.named_slot(child.gid, name) is not None:
                inner.append([_INTERFACE, name])
            found = [self.proxy_target(child, item, depth + 1) for item in inner]
            # A third part names a deeper node, which the widget name alone cannot find.
            if len(proxy) == 3 or len({(target.path, key) for target, key in found}) != 1:
                raise WorkflowError("Nested promoted widget requires one explicit matching widget mapping")
            return found[0]
        if (node["type"], name) == ("PrimitiveNode", "value"):
            return context, (nid, name)
        fields = {field: schema for field, schema, _ in node_inputs(self.info.get(node["type"], {}))}
        if name not in fields or fields[name]["type"] not in SCALAR_TYPES:
            raise WorkflowError("Promoted widget has no supported scalar type")
        return context, (nid, name)

    def promoted_values(self, context: Context) -> None:
        """Read the instance's own widget values; an absent or null one leaves the inner value."""
        if context.host is None:
            return
        try:
            proxies, values = _proxies(context.host), context.host.get("widgets_values") or []
            if proxies:
                self.proxied_values(context, proxies, values)
                return
            interfaces, slots = self.interfaces(context.gid), self.widget_slots(context.gid)
            if isinstance(values, dict):
                names = [interfaces[slot].get("name") for slot in slots]
                if unknown := set(values) - set(names):
                    raise WorkflowError(f"Unknown named widgets: {sorted(unknown)}")
                values = [values.get(name) for name in names]
            if not isinstance(values, list):
                raise WorkflowError("Serialized widget values must be an array or object")
            if values and len(values) != len(slots):
                raise WorkflowError(f"{len(values)} saved widget values do not match its {len(slots)} widgets; {_SAVE_AGAIN}")
            for slot, value in zip_longest(slots, values):
                if value is not None:
                    context.promoted[slot] = value
        except WorkflowError as exc:
            raise WorkflowError(f"Subgraph node {'/'.join(context.path)}: {exc}") from exc

    def proxied_values(self, context: Context, proxies: list[Any], values: Any) -> None:
        if not isinstance(values, list) or len(values) > len(proxies):
            raise WorkflowError(f"Promoted subgraph widgets need an explicit, ordered typed mapping; {_SAVE_AGAIN}")
        targets: set[tuple[tuple[str, ...], Any]] = set()
        for proxy, value in zip_longest(proxies, values):
            if value is None or proxy[1] in _PAGE_ONLY or proxy[1].startswith("$$"):
                continue
            target, key = self.proxy_target(context, proxy)
            if (target.path, key) in targets:
                raise WorkflowError("Promoted widgets map more than one value to the same input")
            targets.add((target.path, key))
            store: dict[Any, Any] = target.promoted if isinstance(key, int) else target.overrides
            store[key] = copy.deepcopy(value)

    def linked(self, context: Context, nid: str, index: int, socket: dict[str, Any], seen: frozenset[Any]) -> Any:
        if socket.get("link") is None:
            return _MISSING
        link = context.links.get(str(socket["link"]))
        if link is None or link[2:] != (nid, index):
            raise WorkflowError("Subgraph input link endpoint mismatch")
        return self.source(context, link[0], link[1], seen)

    def external_input(self, context: Context, slot: int, seen: frozenset[Any]) -> Any:
        interfaces = self.interfaces(context.gid)
        if not 0 <= slot < len(interfaces):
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
        value = self.shown_value(context, slot)
        if isinstance(value, list):
            raise WorkflowError("A scalar widget cannot supply a link")
        return value if value is _MISSING else copy.deepcopy(value)

    def shown_value(self, context: Context, slot: int) -> Any:
        """Return the value of an instance's widget, or ``MISSING`` when the input has no widget.

        A widget with no saved value shows the first inner widget it reaches, and
        ComfyUI sends that one value to everything the input feeds.
        """
        if slot in context.promoted:
            return context.promoted[slot]
        for nid, socket in self.fed(context.gid, slot):
            name, child = socket.get("name"), context.children.get(nid)
            if child is not None:
                inner = self.named_slot(child.gid, name)
                if inner is not None:
                    return self.shown_value(child, inner)
            elif self.is_widget(context.gid, nid, socket) and context.nodes[nid]["type"] in self.info:
                definition = self.info[context.nodes[nid]["type"]]
                saved = layout_values(context.nodes[nid], definition)
                if name in saved:
                    return saved[name]
                for field_name, spec, _ in finalize_inputs(definition, saved, fill_defaults=True):
                    if field_name == name:
                        return field_schema(name, spec).get("default", _MISSING)
        return _MISSING

    def source(self, context: Context, nid: str, slot: int, seen: frozenset[Any]) -> Any:
        key = (context.path, nid, slot)
        if key in seen or len(seen) > 256:
            raise WorkflowError("Subgraph link cycle or excessive depth")
        seen = seen | {key}
        if context.parent is not None and nid == _input_node(context.graph):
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

            if slot != 0:
                raise WorkflowError("Unsupported primitive serialization")
            saved = context.overrides.get((nid, "value"), saved_primitive(node))
            return primitive_value(self.value(context, nid, "value", saved))
        return [context.execution_id(nid), slot]

    @staticmethod
    def ignored(name: str, received: Mapping[str, Any], live: Mapping[str, Any]) -> bool:
        """Whether an input that only the inner node's own choice has may be left out.

        ComfyUI drops a plain value that the chosen option does not declare. A wire
        still reaches the node, which does not expect it, and a choice that is itself
        wired selects no option, so Studio refuses both.
        """
        choices = accumulate(name.split(".")[:-1], "{}.{}".format)
        return not isinstance(received[name], list) and not any(isinstance(live.get(choice), list) for choice in choices)

    def dropped(self, context: Context, nid: str, name: str) -> bool:
        """Whether an edit sets a choice this input belongs to.

        That picks the choice on the inner node itself, and ComfyUI's page then
        takes the inputs that only the old choice had off the node, wires and all.
        """
        choices = accumulate(name.split(".")[:-1], "{}.{}".format)
        return any(key in self.values for choice in choices for key in context.keys(nid, choice))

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

                received = {name: self.linked(context, nid, index, item, frozenset())
                            for name, (index, item) in by_name.items() if name in linked}
                # A wire selects no dynamic option; the value of an instance's widget does.
                live = {name: LINKED if value is _MISSING or isinstance(value, list) else value
                        for name, value in received.items()}
                lookup = context.lookup(nid, self.values, linked)
                fields = resolve_inputs(definition, {**serialized, **live}, lookup, fill_defaults=True)
                # The page fills a default only into a widget it draws, never into a bare socket. An inner
                # node draws the inputs of its own dynamic choice, not of the one its instance holds.
                drawn = resolve_inputs(definition, serialized, lookup, fill_defaults=True)
                defaults = {name: own["default"] for name, spec, _ in drawn
                            if "default" in (own := field_schema(name, spec)) and own["type"] in SCALAR_TYPES}
                # Unlinked helper sockets carry nothing; an undeclared link cannot be typed.
                known = {name for name, _, _ in fields}
                known.update(name for name, _, _ in drawn if name in linked and self.ignored(name, received, live))
                # The file still has the sockets of the choice it saved, also where an edit picks another one.
                known.update(name for name, _, _ in finalize_inputs(definition, serialized, fill_defaults=True)
                             if self.dropped(context, nid, name))
                if unknown := [name for name in by_name if name in linked and name not in known]:
                    raise WorkflowError(
                        f"Duplicate or unsupported subgraph input sockets: {context.execution_id(nid)}.{unknown[0]}")
                inputs: dict[str, Any] = {}
                for name, spec, _ in fields:
                    schema = field_schema(name, spec)
                    value = received.get(name, _MISSING)
                    if name in linked and any(key in self.values for key in context.keys(nid, name)):
                        raise WorkflowError("Connected input cannot be overridden")
                    if value is _MISSING:
                        saved = serialized.get(name, defaults.get(name, _MISSING))
                        value = self.value(context, nid, name, context.overrides.get((nid, name), saved))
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
