"""Small VAE decoders, each a few lines of Python, for the tests of the check of a decoder's code (no ComfyUI)."""
from __future__ import annotations

import contextlib
import logging
import operator
import sys
import textwrap
import types

import torch

_BASE = '''
class VAE:
    def __init__(self, model):
        self.first_stage_model = model

class Base(torch.nn.Module):
    hooks = []
    none = None
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(2))
        self.weight = torch.nn.Parameter(torch.zeros(2))
        self.blocks = torch.nn.ModuleList()
    def base_scale(self, x):
        return x * 2
'''
_DECODER = '''
class Block_{name}(Base):
    def forward(self, x):
{body}

class Decoder_{name}(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.child = Block_{name}()
    def decode(self, x):
        return self.child(x)
'''


def module(monkeypatch, bodies: dict[str, str], helpers: str = "", methods: str = "") -> types.ModuleType:
    """One module of ComfyUI's with a decoder for each body: the ``forward`` of its one block, given ``x``.

    ``methods`` are more methods of the class that every block inherits from.
    """
    other = types.ModuleType("comfy.ldm.wan._small_other")
    made = types.ModuleType("comfy.ldm.wan._small_decoders")
    other.__package__ = made.__package__ = "comfy.ldm.wan"
    exec("factor = 2\nCALLS = []\ndef scale(x):\n    return x * 2\n"  # noqa: S102  a decoder is source text here
         "def count(x):\n    CALLS.append(1)\n    return x * len(CALLS)\n", vars(other))
    vars(made).update(torch=torch, contextlib=contextlib, operator=operator, logging=logging, sys=sys)
    source = [_BASE + textwrap.indent(methods, "    "), helpers]
    for name, body in bodies.items():
        source.append(_DECODER.format(name=name, body="\n".join("        " + line for line in body.split("\n"))))
    exec(compile("\n".join(source), "small_decoders", "exec", dont_inherit=True), vars(made))  # noqa: S102
    monkeypatch.setitem(sys.modules, other.__name__, other)
    monkeypatch.setitem(sys.modules, made.__name__, made)
    return made


def vae(made: types.ModuleType, name: str):
    """A new VAE object with the decoder ``name`` of ``module``."""
    return made.VAE(vars(made)[f"Decoder_{name}"]())
