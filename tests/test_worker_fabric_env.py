"""A Worker setup's fabric variables do not outlive the setup that wrote them.

Each setup writes its profile's NCCL, Gloo and UCX variables into the actor
process; a second setup in the same process first puts back what the first
replaced, so a variable only the first profile named is gone, and one the
process had before any setup has its own value again.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

from dgx_monarch.actor import fabric_env


def test_a_second_setup_drops_what_only_the_first_profile_named(monkeypatch):
    monkeypatch.setattr(os, "environ", {"NCCL_DEBUG": "INFO", "HOME": "/home/u"})
    worker = SimpleNamespace()

    fabric_env.apply(worker, {"NCCL_DEBUG": "WARN", "NCCL_IB_HCA": "roce0", "UCX_NET_DEVICES": "rail0"})
    assert os.environ == {"NCCL_DEBUG": "WARN", "NCCL_IB_HCA": "roce0", "UCX_NET_DEVICES": "rail0",
                          "HOME": "/home/u"}

    fabric_env.apply(worker, {"NCCL_SOCKET_IFNAME": "eth7"})
    assert os.environ == {"NCCL_DEBUG": "INFO", "NCCL_SOCKET_IFNAME": "eth7", "HOME": "/home/u"}

    fabric_env.restore(worker)
    assert os.environ == {"NCCL_DEBUG": "INFO", "HOME": "/home/u"}


def test_the_rail_note_is_logged_once_and_the_repaired_profile_returned(monkeypatch):
    lines = []
    monkeypatch.setattr("dgx_monarch.config.fixup_fabric_ifaces",
                        lambda env: ({**env, "NCCL_SOCKET_IFNAME": "rail0"}, "interface 'x' is absent"))
    monkeypatch.setattr(fabric_env, "log", SimpleNamespace(warning=lambda fmt, *a: lines.append(fmt % a)))
    assert fabric_env.repair({"NCCL_SOCKET_IFNAME": "x"}) == {"NCCL_SOCKET_IFNAME": "rail0"}
    assert lines == ["interface 'x' is absent"]
