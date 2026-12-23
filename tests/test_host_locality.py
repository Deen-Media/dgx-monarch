"""Which configured host is this machine, when a lookup or a fabric port fails first."""
from __future__ import annotations

import socket
import threading
from types import SimpleNamespace

import pytest

from dgx_monarch import box_names, host_locality

OWN, SIBLING = "192.0.2.1", "192.0.2.2"


@pytest.fixture
def network(monkeypatch):
    """A resolver, a clock and this box's addresses, each set by the test."""
    state = SimpleNamespace(names={}, own={OWN}, now=1000.0, lookups=[],
                            asked=threading.Event(), answer=threading.Event())
    state.answer.set()

    def getaddrinfo(host, _port):
        state.lookups.append(host)
        state.asked.set()
        state.answer.wait(30)
        if host not in state.names:
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (state.names[host], 0))]

    class Probe:
        def __init__(self, *_args):
            self.address = ""

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def connect(self, target):
            self.address = target[0]

        def getsockname(self):
            if self.address.startswith("127."):
                return "127.0.0.1", 40000  # what the kernel answers for all of 127.0.0.0/8
            return self.address if self.address in {*state.own, "::1"} else "198.51.100.9", 40000

    host_locality.host_is_local.cache_clear()
    monkeypatch.setattr(host_locality, "REPEAT_WAIT_S", 60.0)  # a busy test machine changes no answer
    monkeypatch.setattr(host_locality, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(host_locality, "socket", SimpleNamespace(
        getaddrinfo=getaddrinfo, gethostname=lambda: "driver-box", getfqdn=lambda: "driver-box.example",
        socket=Probe, AF_INET=socket.AF_INET, AF_INET6=socket.AF_INET6, SOCK_DGRAM=socket.SOCK_DGRAM))
    yield state
    host_locality.host_is_local.cache_clear()


def _pair(first: str, second: str):
    hosts = tuple(SimpleNamespace(name=name, address="") for name in (first, second))
    return SimpleNamespace(handle=SimpleNamespace(
        owns_hosts=True, gpus_per_host=1, config=SimpleNamespace(hosts=hosts)))


def test_a_failed_lookup_is_asked_again_after_a_while(network):
    """The resolver was down when the first mesh attached and names the boxes in its labels."""
    mesh = _pair("spark-a.example", "spark-b.example")
    network.names["spark-b.example"] = SIBLING
    assert box_names.fleet_labels(mesh.handle, 2) == [
        "the sibling at spark-a.example", "the sibling at spark-b.example"]
    assert not box_names.driver_has_worker(mesh)

    network.names["spark-a.example"] = OWN
    network.now += host_locality.RETRY_S - 1
    assert not box_names.driver_has_worker(mesh)
    # The checks ask several times a render, so a dead resolver is not asked each time.
    assert network.lookups == ["spark-a.example", "spark-b.example"]

    network.now += 1
    assert box_names.driver_has_worker(mesh)
    assert box_names.fleet_labels(mesh.handle, 2) == ["the head", "the sibling"]
    assert network.lookups == ["spark-a.example", "spark-b.example", "spark-a.example"]


def test_a_slow_repeat_of_a_failed_lookup_holds_no_check(network, monkeypatch):
    """A name only ssh knows fails every time, and a resolver can take ten seconds to say so."""
    mesh = _pair("spark-a.example", "spark-b.example")
    network.names["spark-b.example"] = SIBLING
    assert not box_names.driver_has_worker(mesh)

    monkeypatch.setattr(host_locality, "REPEAT_WAIT_S", 0.01)
    network.names["spark-a.example"] = OWN
    network.asked.clear()
    network.answer.clear()
    network.now += host_locality.RETRY_S + 1
    for _check in range(3):
        assert not box_names.driver_has_worker(mesh)  # the kept answer, while the resolver is silent
        network.now += 10 * host_locality.RETRY_S
    assert network.asked.wait(30)
    assert network.lookups == ["spark-a.example", "spark-b.example", "spark-a.example"]

    network.answer.set()
    for thread in threading.enumerate():
        if thread.name == "dgxm-host-lookup":
            thread.join(30)
    assert box_names.driver_has_worker(mesh)
    assert network.lookups == ["spark-a.example", "spark-b.example", "spark-a.example"]


def test_a_repeat_may_complete_while_another_check_reads_its_time(network, monkeypatch):
    """The repeated lookup clears the time to ask again on its own thread, at any moment."""
    assert not host_locality.host_is_local("spark-a.example")
    monkeypatch.setattr(host_locality, "REPEAT_WAIT_S", 0.01)
    network.names["spark-a.example"] = OWN
    network.answer.clear()
    network.now += host_locality.RETRY_S
    assert not host_locality.host_is_local("spark-a.example")

    def monotonic():
        network.answer.set()
        for thread in threading.enumerate():
            if thread.name == "dgxm-host-lookup":
                thread.join(30)
        return network.now

    monkeypatch.setattr(host_locality.time, "monotonic", monotonic)
    assert host_locality.host_is_local("spark-a.example")
    assert network.lookups == ["spark-a.example", "spark-a.example"]


def test_a_repeat_that_finds_no_thread_keeps_the_answer_and_is_tried_again(network, monkeypatch):
    assert not host_locality.host_is_local("spark-a.example")
    network.names["spark-a.example"] = OWN
    network.now += host_locality.RETRY_S

    def refused(_thread):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", refused)
        assert not host_locality.host_is_local("spark-a.example")
    network.now += host_locality.RETRY_S
    assert host_locality.host_is_local("spark-a.example")


def test_a_completed_lookup_is_kept_for_the_process(network):
    network.names.update({"spark-a.example": OWN, "spark-b.example": SIBLING})
    for _render in range(3):
        assert host_locality.host_is_local("spark-a.example")
        assert not host_locality.host_is_local("spark-b.example")
        network.now += 10 * host_locality.RETRY_S
        network.names.clear()  # the resolver is gone; both answers stand
    assert network.lookups == ["spark-a.example", "spark-b.example"]


def test_a_fabric_address_that_comes_up_later_is_this_box(network):
    """A name may be the fabric IP, which a port without a link does not hold yet."""
    network.names[OWN] = OWN
    network.own.clear()
    assert not host_locality.host_is_local(OWN)
    network.own.add(OWN)
    assert host_locality.host_is_local(OWN)
    network.own.clear()  # the link drops again: this is still the box it was
    assert host_locality.host_is_local(OWN)
    assert network.lookups == [OWN]


@pytest.mark.parametrize("address", ["127.0.1.1", "127.0.0.1", "::1"])
def test_a_name_that_resolves_to_loopback_is_this_box(network, address):
    network.names["spark-a.example"] = address
    assert host_locality.host_is_local("spark-a.example")


@pytest.mark.parametrize("name", ["driver-box", " driver-box.example ", "localhost", "127.0.0.1", "::1"])
def test_this_box_needs_no_resolver_for_its_own_names(network, name):
    assert host_locality.host_is_local(name)
    assert network.lookups == []


@pytest.mark.parametrize("name", [None, "", "  "])
def test_an_unnamed_host_is_not_this_box(network, name):
    assert not host_locality.host_is_local(name)
    assert network.lookups == []
