"""FSDP beside a sequence split on more than two Sparks: the wait that keeps their traffic apart.

A community report on four Sparks saw ``uly2+fsdp`` stop for good in 7 of 22 renders. The wait is for that
layout alone: every other one must render without a single extra call to the GPU.
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest
import torch

from dgx_monarch.actor.attention_dispatch import _AttentionDispatch
from dgx_monarch.adapters import base, traffic_order
from dgx_monarch.topology import PRESETS, topology_from_preset

SRC = Path(traffic_order.__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _unbound():
    traffic_order.bind({}, 1)
    yield
    traffic_order.bind({}, 1)


@pytest.fixture
def calls(monkeypatch):
    """The order of the GPU waits and of the exchange between them."""
    seen: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: seen.append("wait"))

    class Group:
        def all_gather(self, t, dim):
            seen.append("exchange")
            return torch.cat([t, t], dim=dim)

        def all_reduce(self, t, op):
            seen.append("exchange")
            return t

    fake = types.SimpleNamespace(get_sp_group=Group)
    monkeypatch.setitem(sys.modules, "xfuser.core.distributed", fake)
    return seen


def _asdict(topo):
    return {n: getattr(topo, n) for n in ("dp", "cfg", "ulysses", "ring", "fsdp")}


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("preset", sorted(p for p in PRESETS if p != "ring2+fsdp"))
def test_only_a_sequence_split_under_fsdp_beyond_a_pair_waits(preset, world):
    try:
        topo = topology_from_preset(preset, world)
    except ValueError:
        pytest.skip(f"{preset} does not fit {world}")
    assert traffic_order.needed(_asdict(topo), world) is (preset == "uly2+fsdp" and world == 4)


def test_the_gather_waits_on_both_sides_only_where_it_is_needed(calls):
    t = torch.arange(6.0).reshape(1, 3, 2)
    traffic_order.bind({"ulysses": 2, "fsdp": True}, 2)
    plain = base.sp_gather(t, 5)
    assert calls == ["exchange"]
    calls.clear()
    traffic_order.bind({"ulysses": 2, "dp": 2, "fsdp": True}, 4)
    assert torch.equal(base.sp_gather(t, 5), plain)
    assert calls == ["wait", "exchange", "wait"]


def test_the_attention_waits_on_both_sides_and_hands_on_its_answer(calls):
    dispatch = _AttentionDispatch()
    dispatch._impl = lambda q, scale: calls.append("exchange") or q * scale
    assert dispatch(3, scale=2) == 6
    assert calls == ["exchange"]
    calls.clear()
    traffic_order.bind({"ulysses": 2, "dp": 2, "fsdp": True}, 4)
    assert dispatch(3, scale=2) == 6
    assert calls == ["wait", "exchange", "wait"]


def test_the_next_setup_does_not_inherit_the_wait(calls):
    traffic_order.bind({"ulysses": 2, "dp": 2, "fsdp": True}, 4)
    traffic_order.bind({"ulysses": 4}, 4)
    traffic_order.settle()
    assert calls == []


def test_setup_binds_the_wait_after_the_groups_exist():
    text = (SRC / "actor/worker_env.py").read_text()
    assert text.index("initialize_model_parallel(\n") < text.index("traffic_order.bind(topo, world)")


def test_every_exchange_in_the_sequence_group_waits():
    """A new gather or reduce over get_sp_group() has to settle before and after it."""
    found, bare = [], []
    for path in sorted(SRC.rglob("*.py")):
        source = path.read_text()
        if "get_sp_group()." not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.FunctionDef):
                continue
            body = ast.get_source_segment(source, node) or ""
            at = max(body.find("get_sp_group().all_gather("), body.find("get_sp_group().all_reduce("))
            if at < 0:
                continue
            found.append(f"{path.name}:{node.name}")
            if "traffic_order.settle()" not in body[:at] or "traffic_order.settle()" not in body[at:]:
                bare.append(found[-1])
    assert len(found) >= 4, found
    assert not bare, bare
