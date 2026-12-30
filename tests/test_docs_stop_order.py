"""A remedy that stops a Worker service asks the reader to finish the renders there first.

A Worker is shared: a ComfyUI on any machine may render on it, and a stop ends
that render (docs/TROUBLESHOOTING.md #90).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
STOPS = re.compile(r"systemctl --user (?:stop|restart|disable --now) dgxm-worker|unplug the power brick")
ASKS = re.compile(r"\b(?:finish(?:ed)? or stop(?:ped)? (?:every|each|all)|every render on that Worker is finished or stopped)\b")


def unasked(text: str) -> list[str]:
    """The stop instructions of a document with no request about renders before them in their section."""
    sections = [" ".join(part.split()) for part in re.split(r"(?m)^(?=#{2,4} )", text)]
    return [part[max(0, stop.start() - 120):stop.end()] for part in sections for stop in STOPS.finditer(part)
            if not ASKS.search(part[:stop.start()])]


@pytest.mark.parametrize("name", ["CLUSTER.md", "INSTALL.md", "TROUBLESHOOTING.md"])
def test_a_stop_by_hand_follows_the_request_to_finish_the_renders(name):
    text = (DOCS / name).read_text(encoding="utf-8")
    assert STOPS.search(" ".join(text.split()))
    assert unasked(text) == []
