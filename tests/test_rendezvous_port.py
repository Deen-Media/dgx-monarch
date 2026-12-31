"""Every live fleet of a driver process rendezvouses on ports of its own.

The process that serves a rendezvous store holds its port while its group is up,
and may hold it after the teardown, so a second fleet that is given the port of
the first one cannot listen, and its other rank joins the first fleet's store.
The stand-in processes below hold their ports the same way. CPU only; the
listeners are on this box's loopback.
"""
import gc
import itertools
import os
import socket
import weakref
from datetime import timedelta

import pytest

from dgx_monarch.mesh_safety import bounded_master_port
from dgx_monarch.topology import Topology
from rank_port_helpers import with_free_port
from topology_transition_helpers import _acks, _Future, _handle, _Workers


class _Box:
    """One box and which rank's process serves each port; the ports of one test's fleets are no other test's."""

    _bases = itertools.count(12000, 512)

    def __init__(self, keeps=True):
        # ``keeps``: a process serves its ports after a teardown too.
        self.serving, self.base, self.keeps = {}, next(self._bases), keeps


class _Rank:
    """One rank's process: it serves its store's port, and can serve a port it has a second time."""

    def __init__(self, box):
        self.box, self.envs, self.refusal = box, [], None

    def call_one(self, env):
        self.envs.append(env)
        if env["rank"] == 0 and self.box.serving.setdefault(env["master_port"], self) is not self:
            return _Future(error=RuntimeError(f"DistNetworkError: port: {env['master_port']} EADDRINUSE"))
        return _Future({"rank": env["rank"]}, self.refusal)


class _Teardown:
    def __init__(self, box, ranks):
        self.box, self.ranks = box, ranks

    def call(self):
        if not self.box.keeps:
            self.box.serving = {port: rank for port, rank in self.box.serving.items() if rank not in self.ranks}
        return _Future(_acks())


def _new_fleet(box, source):
    """A fleet that was never set up: two ranks, both on ``box``."""
    workers = _Workers([])
    workers.setup_endpoints = [_Rank(box), _Rank(box)]
    workers.teardown_group = _Teardown(box, workers.setup_endpoints)
    handle, _old, _new = _handle(workers)
    handle.setup_key = handle.worker_args_key = handle.topology = None
    handle.setup_generation = 0
    handle.config.source, handle.config.nccl_master_port = source, box.base
    return handle, workers.setup_endpoints


def _set_up(handle, times=1, fleet=False):
    """Change the setup ``times`` times; every one must bring its groups up."""
    for _ in range(times):
        shape = Topology(ring=2, world=2) if handle.setup_generation % 2 else Topology(ulysses=2, world=2)
        assert handle.ensure_setup(shape, "TORCH_FLASH", fleet=fleet)


def test_a_second_fleet_of_the_session_is_set_up_beside_the_first():
    box = _Box()
    first, first_ranks = _new_fleet(box, "/one/cluster.toml")
    second, second_ranks = _new_fleet(box, "/two/cluster.toml")
    _set_up(first)
    _set_up(second)
    assert first_ranks[0].envs[0]["master_port"] != second_ranks[0].envs[0]["master_port"]
    # The port is no part of a setup's identity: each fleet still counts its own setups.
    assert [ranks[0].envs[0]["setup_generation"] for ranks in (first_ranks, second_ranks)] == [1, 1]


@pytest.mark.parametrize("here", [False, True], ids=["another box", "the driver's box"])
@pytest.mark.parametrize("fleet", [False, True], ids=["one group", "a group per rank"])
def test_two_fleets_keep_their_own_ports_after_the_sixteen_are_used_up(monkeypatch, fleet, here):
    box = _Box()
    if here:  # a port that is served is seen in use, whichever fleet serves it
        monkeypatch.setattr("dgx_monarch.rendezvous_port._in_use_here", lambda port: port in box.serving)
    first, first_ranks = _new_fleet(box, "/one/cluster.toml")
    second, second_ranks = _new_fleet(box, "/two/cluster.toml")
    _set_up(second, fleet=fleet)
    _set_up(first, 40, fleet)  # it comes back to ports it serves itself, never to the second's
    _set_up(second, 20, fleet)
    for ranks, setups in ((first_ranks, 40), (second_ranks, 21)):
        for rank in ranks:
            assert [env["setup_generation"] for env in rank.envs] == list(range(1, setups + 1))
            ports = {env["master_port"] for env in rank.envs}
            assert ports.issubset(range(box.base, box.base + 256 + 32 + 2)) and len(ports) < setups


def test_with_every_port_given_out_a_new_fleet_takes_one_whose_fleet_moved_on():
    box = _Box(keeps=False)
    first, _ranks = _new_fleet(box, "/one/cluster.toml")
    second, _ranks = _new_fleet(box, "/two/cluster.toml")
    third, third_ranks = _new_fleet(box, "/three/cluster.toml")
    _set_up(first)
    _set_up(second, 15)  # every other port once, so the first fleet's is next
    _set_up(third, 20)
    assert len(third_ranks[0].envs) == 20


def test_a_failed_setups_port_goes_to_no_other_fleet():
    """Rank 0 may serve the port of a setup that failed on rank 1, and goes on serving it."""
    box = _Box()
    first, first_ranks = _new_fleet(box, "/one/cluster.toml")
    second, _ranks = _new_fleet(box, "/two/cluster.toml")
    first_ranks[1].refusal = RuntimeError("no room for a CUDA context")
    with pytest.raises(RuntimeError, match="CUDA context"):
        _set_up(first)
    _set_up(second, 20)


def _lose_the_next_port(box, handle, ranks):
    """A second ComfyUI's fleet holds this setup's port, on a rank 0 box that is not this one."""
    ranks[0].refusal = RuntimeError("DistNetworkError: EADDRINUSE")
    with pytest.raises(RuntimeError, match="EADDRINUSE"):
        _set_up(handle)
    ranks[0].refusal = None
    box.serving[ranks[0].envs[-1]["master_port"]] = "a rank of another ComfyUI's fleet"


def test_a_fleet_does_not_come_back_to_a_port_it_never_had():
    box = _Box()
    handle, ranks = _new_fleet(box, "/one/cluster.toml")
    _lose_the_next_port(box, handle, ranks)
    _set_up(handle, 20)


def test_a_replaced_fleet_does_not_ask_for_the_port_its_predecessor_lost():
    box = _Box()
    beside, beside_ranks = _new_fleet(box, "/one/cluster.toml")
    _set_up(beside, 3)

    def come_and_go():
        handle, _ranks = _new_fleet(box, "/two/cluster.toml")
        _set_up(handle, 13)  # the other ports, so the first of the fleet beside is next
        box.serving = {port: rank for port, rank in box.serving.items() if rank in beside_ranks}
        return weakref.ref(handle)

    def lose():
        handle, ranks = _new_fleet(box, "/two/cluster.toml")
        _lose_the_next_port(box, handle, ranks)
        return weakref.ref(handle)

    for fleet in (come_and_go, lose):
        gone = fleet()
        gc.collect()
        assert gone() is None  # what was noted of a fleet goes with it
    replacement, _ranks = _new_fleet(box, "/two/cluster.toml")
    _set_up(replacement)


def test_every_replacement_of_a_fleet_asks_for_another_port():
    """With every port given to the fleet beside it once, a lost port is no better than the others."""
    box = _Box()
    beside, _ranks = _new_fleet(box, "/one/cluster.toml")
    _set_up(beside, 16)

    def lose():
        handle, ranks = _new_fleet(box, "/two/cluster.toml")
        _lose_the_next_port(box, handle, ranks)
        return ranks[0].envs[0]["master_port"], weakref.ref(handle)

    asked = []
    for _ in range(6):
        port, gone = lose()
        gc.collect()
        assert gone() is None
        asked.append(port)
    assert len(set(asked)) == 6


@pytest.mark.parametrize("before", [1, 16], ids=["ports given to nobody", "ports the fleet itself had"])
def test_a_port_another_program_holds_is_passed_over(before):
    """A second ComfyUI, or a rank a killed one left behind, may hold any of this process's sixteen ports.

    A port this fleet came up on is no exception: its process may have given it up since.
    """
    for _ in range(8):  # a program of this machine may have one of a box's ports: then another sixteen
        box, held = _Box(keeps=False), []
        handle, ranks = _new_fleet(box, "/one/cluster.toml")
        _set_up(handle, before)
        ports = [bounded_master_port(box.base, os.getpid(), generation) for generation in range(16)]
        free = (ports.index(ranks[0].envs[-1]["master_port"]) + 8) % 16  # not the next in turn
        try:
            for port in ports:
                held.append(socket.create_server(("127.0.0.1", port)))
            held[free].close()
            _set_up(handle)
            break
        except OSError:
            continue
        finally:
            for listener in held:
                listener.close()
    assert [rank.envs[-1]["master_port"] for rank in ranks] == [ports[free]] * 2


def test_the_log_names_the_ports_seen_in_use_and_no_others(monkeypatch, caplog):
    """Fleet setups in a row skip ports nobody holds: a rank of the one before had the number on another box."""
    from dgx_monarch import rendezvous_port

    in_use = set()
    monkeypatch.setattr(rendezvous_port, "_in_use_here", in_use.__contains__)
    monkeypatch.setattr(rendezvous_port, "_turn", 0)
    handle, ranks = _new_fleet(_Box(), "/one/cluster.toml")
    with caplog.at_level("INFO", logger="dgx_monarch.mesh"):
        _set_up(handle, 4, fleet=True)
        assert "rendezvous port" not in caplog.text
        blocked = ranks[1].envs[-1]["master_port"] + 1  # what rank 1 would serve in the setup next in turn
        in_use.update({blocked, ranks[0].envs[-1]["master_port"]})  # its own last port made it skip nothing
        _set_up(handle, fleet=True)
    used = ", ".join(str(rank.envs[-1]["master_port"]) for rank in ranks)
    assert f"rendezvous port {blocked} in use on this box; this setup uses {used}" in caplog.text


def test_asking_for_a_port_leaves_the_store_that_serves_it_alone():
    import torch.distributed as dist

    from dgx_monarch import rendezvous_port

    def store(port, serves=True):
        return dist.TCPStore("127.0.0.1", port, 1, serves, timeout=timedelta(seconds=20), multi_tenant=serves)

    port, server = with_free_port(store)
    server.set("before", "1")
    assert all(rendezvous_port._in_use_here(port) for _ in range(20))
    assert store(port, serves=False).get("before") == b"1"
    server.set("after", "2")
    assert store(port, serves=False).get("after") == b"2"


def _port_no_address_uses():
    """Port 0 on 127.0.0.1 alone can give a number that a socket bound to another address of this box holds."""
    try:
        probe = socket.create_server(("", 0), family=socket.AF_INET6, dualstack_ipv6=True)
    except (OSError, ValueError):  # no IPv6 on this machine
        probe = socket.create_server(("", 0))
    with probe:
        return probe.getsockname()[1]


@pytest.mark.parametrize("ipv6", [True, False])
def test_asking_for_a_port_opens_no_connection(monkeypatch, ipv6):
    """A listener on IPv6 alone is found by the IPv6 bind, one on a box without IPv6 by the IPv4 bind."""
    from dgx_monarch import rendezvous_port

    real = socket.socket

    def without_ipv6(family=socket.AF_INET, *args, **kwargs):
        if family == socket.AF_INET6:
            raise OSError(97, "Address family not supported by protocol")
        return real(family, *args, **kwargs)

    port = _port_no_address_uses()
    try:
        listener = (socket.create_server(("::1", port), family=socket.AF_INET6) if ipv6
                    else socket.create_server(("127.0.0.1", port)))
    except OSError:
        pytest.skip("no IPv6 on this machine")
    with listener:
        listener.setblocking(False)
        if not ipv6:
            monkeypatch.setattr(socket, "socket", without_ipv6)
        assert rendezvous_port._in_use_here(port)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert not rendezvous_port._in_use_here(port)  # and a box without IPv6 is no reason to call it in use


def test_a_port_whose_server_has_just_left_is_free():
    """Its closed connections stay in the kernel for a minute, and a new store can listen all the same."""
    from dgx_monarch import rendezvous_port

    port = _port_no_address_uses()
    with socket.create_server(("127.0.0.1", port)) as listener:
        with socket.create_connection(("127.0.0.1", port)) as client:
            served, _address = listener.accept()
            served.close()  # the serving side first, as in a teardown
            assert client.recv(1) == b""
    assert not rendezvous_port._in_use_here(port)
