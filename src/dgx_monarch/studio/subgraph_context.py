"""One subgraph instance of a serialized workflow, and the way from an input back to its source."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from .widget_values import MISSING
from .workflows import WorkflowError, binding_id


@dataclass(frozen=True)
class Walk:
    """The way from one input back to its source."""

    seen: frozenset[Any] = frozenset()
    # The first input whose wire this way took, since the last bypassed node: its type picks what a bypass hands on.
    reader: tuple[Context, str, dict[str, Any]] | None = None
    bypassed: bool = False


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


def input_node(graph: Mapping[str, Any]) -> str:
    return str(graph.get("inputNode", {}).get("id", "-10"))


def sockets_of(node: Mapping[str, Any]) -> list[dict[str, Any]]:
    sockets = node.get("inputs") or []
    if not isinstance(sockets, list) or any(not isinstance(socket, dict) for socket in sockets):
        raise WorkflowError("Malformed subgraph input sockets")
    return sockets
