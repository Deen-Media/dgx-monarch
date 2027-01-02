"""The link of the cable when something goes wrong: a rank that stands still, ranks out of step, a link that is closed.

And when all goes well: the bytes of the plain link for 200 random shares.
"""
from __future__ import annotations

import hashlib
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dgx_monarch.engine.link import CpuLink, LinkError, nccl, part_range, peers  # noqa: E402
from dgx_monarch.engine.link.cable import CableLink  # noqa: E402
from dgx_monarch.engine.link.exchange import Exchange, OnItsWay, StreamLane  # noqa: E402
from dgx_monarch.engine.link.nccl import CableError, NcclLink  # noqa: E402
from engine_cable_helpers import free_port, join  # noqa: E402
from test_engine_cable import _noise, _ranks, _stand_in  # noqa: E402

SILENT_S = 3.0


@pytest.fixture(scope="module", autouse=True)
def _on_this_machine():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GLOO_SOCKET_IFNAME", "lo")
        yield


def _stand_still(folder, rank, world, kind, victim):
    """The victim keeps its memory and its connections and answers nothing, as a machine that has frozen."""
    begun = time.monotonic()

    def gone(error):
        (folder / "record").write_text(f"{time.monotonic() - begun:.1f} {error}")
        os.kill(int((folder / "victim").read_text()), signal.SIGKILL)
        os._exit(7)

    limits = {"timeout_s": 2.0, "silent_s": 60.0} if kind == "close" else {"timeout_s": 60.0, "silent_s": SILENT_S}
    link = join(folder, rank, world, gone=gone, **limits)
    link.gather_notes(b"")
    if rank == victim:
        (folder / "victim").write_text(str(os.getpid()))
        link.gather_notes(b"")
        time.sleep(1)  # the other one has to read this note from the store here
        os.kill(os.getpid(), signal.SIGSTOP)
        return "woke up"
    link.gather_notes(b"")
    time.sleep(1.5)
    if kind == "note":
        link.gather_notes(b"")
    if kind == "gpu":
        threading.Event().wait()  # a call of CUDA that never comes back
    with pytest.raises(LinkError):
        link.gather_rows(torch.ones(1, 1 << 18), (1, 1))
    if kind == "close":  # the main thread has its error and must still get to its end
        link.close()
        gone("closed")
    return "the exchange ended without gone"


@pytest.mark.parametrize(("kind", "victim"), [("note", 0), ("gpu", 0), ("gather", 0), ("close", 0), ("note", 1)])
def test_a_rank_that_stands_still_cannot_hold_up_the_other(tmp_path, kind, victim):
    """Rank 0 has the store, and a call to a store that does not answer has no limit of its own."""
    found, codes = _ranks(_stand_still, tmp_path, 2, kind, victim, answers=0)
    assert found == {} and codes == [-signal.SIGKILL, 7][::-1 if victim else 1]
    seconds, text = (tmp_path / "record").read_text().split(" ", 1)
    assert float(seconds) < 30 and text == {
        "note1": "rank 0 lost the others: rank 1 has been silent for 3 s", "close0": "closed",
    }.get(f"{kind}{victim}", "rank 1 lost the others: the store of rank 0 has not answered for 3 s")


def _out_of_step(folder, rank, world, how):
    """Every rank only starts exchanges, as on a GPU, where nothing else would tell."""
    rows, heads = (2, 2), (0, 4)
    with join(folder, rank, world) as link:
        link.start_swap(torch.ones(2, 4, 8), rows, heads).wait()
        assert link.gather_notes(b"in step") == [b"in step"] * 2
        if how == "a rank without heads leaves the swap back out":
            if rank == 1:
                link.start_swap(torch.ones(4, 4, 8), rows, heads, back=True)
        elif how == "one left out between others of the same size":
            for number in range(3 - rank):
                link.start_gather(torch.full((2, 4), float(number)), rows)
        else:
            link.start_gather(torch.ones(2, 4) if rank else torch.ones(2, 8, dtype=torch.bfloat16), rows)
        start, texts = time.monotonic(), []
        for call in (lambda: link.gather_notes(b""), lambda: link.start_gather(torch.ones(2, 4), rows)):
            with pytest.raises(LinkError) as refused:
                call()
            texts.append(str(refused.value))
        return texts, time.monotonic() - start


@pytest.mark.parametrize(("how", "counts"), [
    ("a rank without heads leaves the swap back out", "1, 2"),
    ("one left out between others of the same size", "4, 3"),
    ("another number type with as many bytes", "2, 2"),
])
def test_ranks_out_of_step_both_know_at_the_next_note(tmp_path, how, counts):
    found, codes = _ranks(_out_of_step, tmp_path, 2, how)
    assert codes == [0, 0]
    for rank, (texts, seconds) in found.items():
        assert f"rank {rank}: the ranks did not start the same exchanges before note 2; they started {counts}," in texts[0]
        assert "the ranks were out of step at note 2" in texts[1] and seconds < 5, (texts, seconds)


def _again_on_the_same_port(folder, rank, world):
    port = int((folder / "one port").read_text())
    for number in range(2):
        link = CableLink(rank, world, "127.0.0.1", port, gone=print, timeout_s=60.0, backend="gloo",
                         settings={"NCCL_SOCKET_IFNAME": "lo"})
        assert link.gather_notes(bytes([number])) == [bytes([number])] * world
        link.close()
        link.close()  # a second time does nothing
        for start, *given in ((link.start_gather, torch.ones(1, 1), (1, 1)),
                              (link.start_swap, torch.ones(1, 2), (1, 1), (1, 1)),
                              (link.start_swap, torch.ones(2, 1), (1, 1), (1, 1), True)):
            with pytest.raises(LinkError, match="it was closed"):
                start(*given)
        with pytest.raises(LinkError, match="it was closed"):
            link.gather_notes(b"")
        with pytest.raises(CableError, match="it was closed"):
            link._cable.meet("a point")
        if rank == 0:
            with socket.socket() as asker:
                assert asker.connect_ex(("127.0.0.1", port)), "the port is still open"
            (folder / f"closed {number}").touch()
        while not (folder / f"closed {number}").exists():
            time.sleep(0.02)
    return "done"


def test_a_closed_link_gives_its_port_back_and_starts_nothing(tmp_path):
    (tmp_path / "one port").write_text(str(free_port()))
    assert _ranks(_again_on_the_same_port, tmp_path, 2) == ({0: "done", 1: "done"}, [0, 0])


def _late_note(folder, rank, world):
    with join(folder, rank, world) as link:
        time.sleep(1.5 * rank)
        return link.gather_notes(bytes([rank]))


def test_a_note_that_comes_late_leaves_no_warnings_in_the_log(tmp_path, capfd):
    found, _ = _ranks(_late_note, tmp_path, 2)
    assert found == {0: [b"\0", b"\1"], 1: [b"\0", b"\1"]}
    assert "timed out" not in capfd.readouterr().err


TYPES = (torch.bfloat16, torch.float32, torch.int16, torch.uint8, torch.int64)


def _shares(generator, world, most):
    """Random shares, a third of them empty, but not all."""
    while True:
        sizes = torch.randint(0, most + 1, (world,), generator=generator)
        sizes[torch.rand(world, generator=generator) < 1 / 3] = 0
        if sizes.sum():
            return sizes.tolist()


def _run_shares(link, count):
    """Gather, swap and swap back with ``count`` random shares, five open at a time. Returns a digest of each result."""
    generator = torch.Generator().manual_seed(link.world)
    found, waiting = [], []
    for number in range(count):
        rows, heads = _shares(generator, link.world, 300), _shares(generator, link.world, 9)
        whole = _noise(number, sum(rows), sum(heads), TYPES[number % len(TYPES)])
        mine, my_heads = whole[part_range(rows, link.rank)], whole[:, part_range(heads, link.rank)]
        if number % 2:  # a tensor whose rows do not lie together
            mine = mine.transpose(0, 1).contiguous().transpose(0, 1)
        waiting += [link.start_gather(mine, rows), link.start_swap(mine, rows, heads),
                    link.start_swap(my_heads, rows, heads, back=True)]
        if number % 5 == 4:
            for pending in waiting:
                got = pending.wait()
                data = got.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                found.append(f"{got.dtype} {tuple(got.shape)} {hashlib.sha256(data).hexdigest()}")
            waiting = []
    return found, link.received_bytes


def _both_links(folder, rank, world, route):
    with CpuLink(rank, world, f"file://{folder / 'meeting'}") as link:
        plain = _run_shares(link, 200)
    with join(folder, rank, world, route=route) as link:
        return _run_shares(link, 200) == plain and len(set(plain[0]))


@pytest.mark.parametrize("route", nccl.ROUTES)
@pytest.mark.parametrize("world", (2, 3))
def test_200_random_shares_have_the_bytes_of_the_plain_link(tmp_path, world, route):
    found, codes = _ranks(_both_links, tmp_path, world, route)
    assert codes == [0] * world and all(type(each) is int and each > 300 for each in found.values()), found


def test_memory_of_another_stream_is_marked_for_the_one_that_uses_it():
    """An input made on a side stream would else go back there while NCCL still reads it."""
    link, _ = _stand_in()
    lane, rows = link._lane, torch.ones(2, 3)
    pending = link.start_gather(rows, (2,))
    assert [(stream, tensor is rows) for stream, tensor in lane.used] == [("caller", True)]
    got = pending.wait()
    assert len(lane.used) == 1
    lane.now = "side"
    assert pending.wait() is got and lane.used[1][0] == "side" and lane.used[1][1] is got


def test_the_mark_goes_to_torch_for_memory_of_the_gpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "caller")
    lane, marked = StreamLane(torch.device("cuda", 0)), []
    lane.used_here(SimpleNamespace(device=torch.device("cuda", 0), record_stream=marked.append))
    lane.used_here(SimpleNamespace(device=torch.device("cpu"), record_stream=marked.append))
    assert marked == ["caller"]


class _Broken:
    def query(self):
        raise RuntimeError("the GPU has failed")


def test_a_gpu_that_fails_is_told_too():
    """The question whether an exchange is over can itself fail, and the watching thread must outlive that."""
    link, told = _stand_in(_timeout_s=-1.0)
    link.start_gather(torch.ones(2, 3), (2,))
    link._open[0].event = _Broken()
    link._watch_limits()
    assert told == ["gather 1 failed on the GPU: the GPU has failed"]
    link, told = _stand_in(_open=[OnItsWay("gather 0", (), 0.0, 1.0, _Broken())])
    with pytest.raises(CableError, match="in gather 1: the GPU has failed"):
        link.start_gather(torch.ones(2, 3), (2,))
    assert link.lost is not None and told == []


def test_a_look_at_the_store_that_does_not_end_is_told_and_a_rest_between_looks_is_not(monkeypatch):
    monkeypatch.setattr(nccl, "EVERY_S", 0.01)
    watch = SimpleNamespace(asking=None)
    link, told = _stand_in(_silent_s=0.05, _watch=watch)
    looking = threading.Thread(target=link._watch_limits)
    looking.start()
    time.sleep(0.3)
    assert told == []
    watch.asking = 4
    looking.join(10)
    assert not looking.is_alive() and told == ["the store of rank 0 has not answered for 0 s"]


def test_the_end_of_a_rank_does_not_wait_for_a_store_that_never_answers(monkeypatch, capsys):
    monkeypatch.setattr(peers, "ANSWER_S", 0.3)
    answer = threading.Event()
    watch = peers.PeerWatch(SimpleNamespace(add=lambda key, number: answer.wait(30) and 0), 1, 2, print, every_s=0.01)
    watch.start()
    while watch.asking is None:
        time.sleep(0.01)
    start = time.monotonic()
    watch.stop()
    assert time.monotonic() - start < 5 and "does not answer" in capsys.readouterr().err
    answer.set()


def test_a_start_that_hangs_is_told(monkeypatch):
    """A group of NCCL is made by a call that can wait for ever when the cable carries the store but not NCCL."""
    told = threading.Event()
    reasons = []
    monkeypatch.setattr(nccl, "ANSWER_S", 0.0)

    def hang(*given, **named):
        assert told.wait(20)
        raise RuntimeError("woken by the test")

    monkeypatch.setattr(nccl.dist, "init_process_group", hang)
    with pytest.raises(RuntimeError, match="woken by the test"):
        NcclLink(0, 1, "127.0.0.1", free_port(), backend="gloo", settings={}, timeout_s=0.5,
                 gone=lambda reason: (reasons.append(reason), told.set()))
    assert reasons == ["making the group was not over 0.5 s after its start"]


@pytest.mark.parametrize("over", (True, False))
def test_a_link_with_an_open_exchange_leaves_the_group_of_nccl_alone(monkeypatch, over):
    """Ending a group whose exchange never comes can hang, and the buffers must outlive the exchange."""
    ended = []
    monkeypatch.setattr(nccl, "ANSWER_S", 0.2)
    monkeypatch.setattr(nccl.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(nccl.dist, "destroy_process_group", lambda: ended.append(1))
    link, _ = _stand_in()
    link.start_gather(torch.ones(2, 3), (2,))
    link._lane.events[0].over = over
    link.device = torch.device("cuda", 0)
    link.close()
    assert (ended, len(link._open)) == (([1], 0) if over else ([], 1))
    assert link.lost == ("it was closed" if over else "it was closed before gather 1 was over")


def test_a_result_that_cannot_go_home_is_a_fault_of_the_link():
    """The copy back to the CPU is where the host first meets a GPU that has failed."""
    link, _ = _stand_in()

    def broken(home):
        raise RuntimeError("the GPU has failed")

    result = SimpleNamespace(device=torch.device("cuda", 0), to=broken)
    state = OnItsWay("gather 1", (), 0.0, 1.0)
    exchange = Exchange(state, SimpleNamespace(wait=lambda: None), link._lane, link._named_failure, result,
                        torch.device("cpu"))
    with pytest.raises(CableError, match="in gather 1: the GPU has failed"):
        exchange.wait()
