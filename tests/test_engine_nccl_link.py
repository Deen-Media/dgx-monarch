"""The NCCL link's own logic, run over gloo between CPU processes, and its choice of rails."""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import a07_cable  # noqa: E402

from dgx_monarch.engine.link import nccl, peers  # noqa: E402
from dgx_monarch.engine.link.nccl import CableError, NcclLink  # noqa: E402
from rank_exit_helpers import leave  # noqa: E402

CASES = (((5, 3), (2, 2)), ((3, 5), (1, 3)), ((4, 4), (2, 2)), ((6, 0), (4, 0)))


def _whole(rows, heads, dtype):
    return (torch.arange(rows * heads * 3).reshape(rows, heads, 3) % 251).to(dtype)


def _work(rank, world, port, route, dtype, results):
    try:
        with NcclLink(rank, world, "127.0.0.1", port, route=route, backend="gloo", timeout_s=60,
                      settings={"NCCL_SOCKET_IFNAME": "lo"}, gone=lambda reason: results.put((rank, reason))) as link:
            link.meet("a point")
            link.meet("another point")
            for rows, heads in CASES:
                whole = _whole(sum(rows), sum(heads), dtype)
                my_rows, my_heads = nccl.part_slice(rows, rank), nccl.part_slice(heads, rank)
                assert torch.equal(link.gather_rows(whole[my_rows], rows), whole)
                swapped = link.swap_heads(whole[my_rows], rows, heads)
                assert torch.equal(swapped, whole[:, my_heads])
                assert torch.equal(link.swap_heads(swapped.contiguous(), rows, heads, back=True), whole[my_rows])
            for case in a07_cable.CASES:  # the cable measurement knows what it must receive
                exchange, right = a07_cable._prepare(link, case, (256, 130), "cpu")
                got = exchange()
                assert right(got)
                got[3] += 1
                assert not right(got)
            assert link.most(rank * 10) == (world - 1) * 10
            for wrong in ((1, 1, 1), (9, 9)):
                with pytest.raises(CableError):
                    link.gather_rows(whole[my_rows], wrong)
            with pytest.raises(CableError):
                link.swap_heads(whole[my_rows], rows, (7, 7))
            with pytest.raises(CableError, match="smaller than nothing"):
                link.gather_rows(whole[:3], (3, -1) if rank == 0 else (-1, 3))
        results.put((rank, None))
    except BaseException as error:
        results.put((rank, repr(error)))
    results.close()
    results.join_thread()  # the answer is out before the process ends at once
    leave()


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("route", nccl.ROUTES)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.int16), ids=("bf16", "int16"))
def test_two_ranks_exchange_unequal_parts(route, dtype):
    context = torch.multiprocessing.get_context("spawn")
    results, port = context.Queue(), _free_port()
    workers = [context.Process(target=_work, args=(rank, 2, port, route, dtype, results)) for rank in range(2)]
    for worker in workers:
        worker.start()
    try:
        answers = dict(results.get(timeout=150) for _ in workers)
    finally:
        for worker in workers:
            worker.join(20)
            if worker.is_alive():
                worker.kill()
    assert answers == {0: None, 1: None}


def _stores(port):
    """A store and two clients, as the two ranks would have them."""
    listener = nccl.listen_on("127.0.0.1", port)
    holder = nccl.serve_store(listener, "127.0.0.1", port, None, timedelta(seconds=60))
    return holder, [torch.distributed.TCPStore("127.0.0.1", port, None, False, wait_for_workers=False) for _ in "ab"]


def _watches(stores, **times):
    told = [[], []]
    watches = [peers.PeerWatch(store, rank, 2, told[rank].append, **{"every_s": 0.05, "silent_s": 0.6, "ended_s": 0.6,
                                                                    **times}) for rank, store in enumerate(stores)]
    for watch in watches:
        watch.start()
    return watches, told


def _until(look, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not look() and time.monotonic() < deadline:
        time.sleep(0.02)
    return look()


def test_a_rank_that_falls_silent_is_noticed_and_one_that_ends_is_not():
    holder, stores = _stores(_free_port())
    watches, told = _watches(stores)
    time.sleep(1.2)
    assert told == [[], []]
    watches[1]._over.set()  # as if its process had been killed
    assert _until(lambda: told[0]) and "rank 1 has been silent" in told[0][0]
    watches[0].stop()
    assert len(told[0]) == 1
    del holder


def test_a_rank_that_ended_in_good_order_gives_the_other_time_to_finish():
    holder, stores = _stores(_free_port())
    watches, told = _watches(stores)
    time.sleep(0.2)
    stopping = threading.Thread(target=watches[1].stop)
    stopping.start()
    time.sleep(0.3)
    watches[0].stop()
    stopping.join()
    assert told == [[], []]
    holder, stores = _stores(_free_port())
    watches, told = _watches(stores)
    time.sleep(0.2)
    watches[1].stop()
    assert _until(lambda: told[0]) and "rank 1 ended" in told[0][0]
    watches[0].stop()
    del holder


def _rank_that_dies(port):
    NcclLink(0, 2, "127.0.0.1", port, backend="gloo", timeout_s=60, settings={})
    time.sleep(1)
    os._exit(9)


def _rank_that_notices(port, results):
    told = []
    with NcclLink(1, 2, "127.0.0.1", port, backend="gloo", timeout_s=60, settings={}, gone=told.append):
        _until(lambda: told, 20)
    results.put(told)
    results.close()
    results.join_thread()
    leave()


def test_the_death_of_the_rank_that_holds_the_store_is_noticed_at_once():
    """Both ranks are processes of their own, so no Gloo thread stays behind in the test run."""
    context, port = torch.multiprocessing.get_context("spawn"), _free_port()
    results = context.Queue()
    ranks = [context.Process(target=_rank_that_dies, args=(port,)),
             context.Process(target=_rank_that_notices, args=(port, results))]
    for rank in ranks:
        rank.start()
    try:
        told = results.get(timeout=150)
    finally:
        for rank in ranks:
            rank.join(20)
            if rank.is_alive():
                rank.kill()
    assert len(told) == 1 and "store of rank 0 is gone" in told[0]


def test_ranks_that_do_not_come_are_named():
    holder, (store, _) = _stores(_free_port())
    with pytest.raises(TimeoutError, match="1 of 2 ranks came to 'a point'"):
        peers.meet(store, "a point", 2, 0.2)
    del holder


def test_a_rank_that_stays_alone_says_who_is_missing():
    with pytest.raises(CableError, match="1 of 2 ranks came to 'the start'"):
        NcclLink(0, 2, "127.0.0.1", _free_port(), backend="gloo", settings={}, meet_s=0.3)
    with pytest.raises(CableError, match="rank 0 did not answer"):
        NcclLink(1, 2, "127.0.0.1", _free_port(), backend="gloo", settings={}, meet_s=0.3)


def test_a_meeting_has_a_name_of_its_own():
    holder, (store, _) = _stores(_free_port())
    peers.meet(store, "a point", 1, 1.0)
    with pytest.raises(ValueError, match="was met before"):
        peers.meet(store, "a point", 1, 1.0)
    del holder


def test_the_port_is_open_on_the_given_address_only():
    port = _free_port()
    holder, _ = _stores(port)
    sockets = [line.split() for name in ("tcp", "tcp6")
               for line in Path("/proc/net", name).read_text().splitlines()[1:]]
    listening = [fields[1] for fields in sockets if fields[3] == "0A" and fields[1].endswith(f":{port:04X}")]
    assert listening == [f"0100007F:{port:04X}"]
    with pytest.raises(CableError, match="cannot open port"):
        nccl.listen_on("127.0.0.1", port)
    del holder


def _is(number, opened):
    """Whether a number still stands for the file it stood for."""
    try:
        return os.path.samestat(os.fstat(number), opened)
    except OSError:
        return False


def test_a_store_that_refuses_the_open_port_leaves_no_socket_behind():
    """torch itself refuses here, because the socket has another port than it is told."""
    with socket.create_server(("127.0.0.1", 0)) as other:
        listener = nccl.listen_on("127.0.0.1", 0)
        number, opened = listener.fileno(), os.fstat(listener.fileno())
        with pytest.raises(torch.distributed.DistError, match="expected to be bound"):
            nccl.serve_store(listener, "127.0.0.1", other.getsockname()[1], None, timedelta(seconds=5))
        assert not _is(number, opened)


@pytest.mark.parametrize("closed_by_the_store", (False, True))
def test_the_socket_of_a_link_that_cannot_start_is_closed_exactly_once(monkeypatch, closed_by_the_store):
    seen, listen = {}, nccl.listen_on

    def watched_listen(*given):
        listener = listen(*given)
        seen["number"], seen["opened"] = listener.fileno(), os.fstat(listener.fileno())
        return listener

    def failing_store(*given, master_listen_fd, **named):
        if closed_by_the_store:  # and another part of the process gets the number at once
            os.dup2(other.fileno(), master_listen_fd)
        raise torch.distributed.DistStoreError("no store today")

    monkeypatch.setattr(nccl, "listen_on", watched_listen)
    monkeypatch.setattr(nccl.dist, "TCPStore", failing_store)
    with open(os.devnull, "rb") as other:
        with pytest.raises(CableError, match="rank 0 did not answer"):
            NcclLink(0, 2, "127.0.0.1", _free_port(), backend="gloo", settings={}, meet_s=0.3)
        assert not _is(seen["number"], seen["opened"])
        if closed_by_the_store:
            assert _is(seen["number"], os.fstat(other.fileno()))
            os.close(seen["number"])


def test_an_address_off_the_cable_is_refused_before_anything_is_opened():
    nccl.check_on_cable("127.0.0.1", "lo")
    with pytest.raises(CableError, match="not on the cable"):
        nccl.check_on_cable("192.0.2.1", "lo")
    with pytest.raises(CableError, match="no IPv4 address"):
        nccl.check_on_cable("127.0.0.1", "absent0")
    with pytest.raises(CableError, match="not on the cable"):
        NcclLink(1, 2, "192.0.2.1", 1, backend="gloo", settings={"NCCL_SOCKET_IFNAME": "lo"})


def _machine(root, states):
    for adapter, interface, state in states:
        (root / "class/infiniband" / adapter / "device/net" / interface).mkdir(parents=True)
        (root / "class/net" / interface).mkdir(parents=True)
        (root / "class/net" / interface / "operstate").write_text(state + "\n")
    return str(root)


def test_both_rails_must_be_up(tmp_path):
    both = _machine(tmp_path / "both", [("rocep1s0f0", "enp1s0f0np0", "up"), ("roceP2p1s0f0", "enP2p1s0f0np0", "up")])
    settings = nccl.rail_environment(both)
    assert settings["NCCL_IB_HCA"].split(",") == ["rocep1s0f0", "roceP2p1s0f0"]
    one = _machine(tmp_path / "one", [("rocep1s0f0", "enp1s0f0np0", "up"), ("roceP2p1s0f0", "enP2p1s0f0np0", "down")])
    with pytest.raises(CableError, match="1 of the 2 rails"):
        nccl.rail_environment(one)
    assert nccl.rail_environment(one, rails=1)


def test_a_rank_that_does_not_exist_and_an_unknown_route_are_refused():
    with pytest.raises(CableError):
        NcclLink(2, 2, "127.0.0.1", 1, backend="gloo")
    with pytest.raises(ValueError, match="route"):
        NcclLink(0, 2, "127.0.0.1", 1, route="pigeon", backend="gloo")
