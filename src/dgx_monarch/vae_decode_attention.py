"""Where a VAE's decoder binds an attention function, and whether another process can be held to that function.

ComfyUI picks the function from its launch flags, and a custom node can put its
own there. Leaf module: the standard library and sibling ``vae_decode_*``
leaves only.
"""
from __future__ import annotations

import sys
import types
from typing import Any

from .vae_decode_code import NoCensus
from .vae_decode_graph import Graph
from .vae_decode_instance import attributes
from .vae_decode_outside import home

NAME = "optimized_attention"
GLOBAL = "global:"
ATTRIBUTE = f"attr:{NAME}"


def sites(fsm: Any) -> tuple[dict[str, Any], frozenset[str]]:
    """The modules and instances at which this model binds attention, and the model's own package."""
    found: dict[str, Any] = {}
    nodes = Graph(fsm, precision_only=True).nodes
    for path, module in nodes:
        owner = vars(type)["__module__"].__get__(type(module))
        if type(owner) is not str:
            raise NoCensus("the decoder has an unreadable attention owner")
        namespace = sys.modules.get(owner)
        if type(namespace) is types.ModuleType and callable(vars(namespace).get(NAME)):
            found[GLOBAL + owner] = namespace
        if NAME in attributes(module):
            found[ATTRIBUTE + ":" + path] = module
    return found, home(module for _, module in nodes)


def check_attention(fsm: Any) -> None:
    """``NoCensus`` with the reason when no Worker can be held to an attention function of this model."""
    from .vae_decode_census import attention_code

    found, own = sites(fsm)
    for fn in {id(fn): fn for fn in (vars(target)[NAME] for target in found.values())}.values():
        attention_code(fn, own)
