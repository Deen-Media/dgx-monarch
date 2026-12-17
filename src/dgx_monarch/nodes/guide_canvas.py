"""Trace the latent a guide encodes into, independently of other live outputs."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .graph_live import SWITCH_CLASSES, is_link, skipped_branch


def anchor(active: Mapping, link: Any) -> object:
    """Follow only the literal choices the live graph walk can prove.

    Another output may keep the unselected canvas live. An unreadable link
    or cycle leaves the guide price at the largest live canvas instead.
    """
    seen: set[str] = set()
    while is_link(link):
        key, output = link
        name = str(key)
        if name in seen:
            return None
        seen.add(name)
        node = active.get(key, active.get(name))
        if not isinstance(node, Mapping):
            return None
        if node.get("class_type") not in SWITCH_CLASSES:
            return key
        skipped = skipped_branch(node)
        if output != 0 or skipped is None:
            return None
        selected = "on_true" if skipped == "on_false" else "on_false"
        link = node["inputs"][selected]
    return None
