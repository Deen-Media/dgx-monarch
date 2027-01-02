"""The link of the cable: gloo between real processes in the place of NCCL, and stand-ins for a GPU's streams."""
from __future__ import annotations

import contextlib
import inspect
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import test_engine_link  # noqa: E402
from dgx_monarch.engine.link import LinkError, WorldSizeError, nccl, part_range  # noqa: E402
from dgx_monarch.engine.link.cable import CableLink  # noqa: E402
from dgx_monarch.engine.link.exchange import Exchange, OnItsWay, StreamLane  # noqa: E402
from dgx_monarch.engine.link.nccl import CableError, NcclLink  # noqa: E402
from engine_cable_helpers import CABLE, LINK, free_port, join  # noqa: E402
from rank_exit_helpers import leave  # noqa: E402
from test_engine_tiny import planned_runs, test_the_planned_bytes_are_the_ones_that_arrive  # noqa: E402, F401

SILENT_S = 3.0  # how long a killed rank is not missed in these tests
LATE_S = 30.0  # by then a rank that lost another must have ended, on a busy machine too
PARTS = {2: ([129, 512], [6, 2]), 3: ([257, 0, 128], [0, 5, 3])}


@pytest.fixture(scope="module", autouse=True)
def _over_the_cable():
    """The ranks of every test here meet over the cable's link, also those of tests from other files."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(LINK, CABLE + nccl.ROUTE)
        patch.setenv("GLOO_SOCKET_IFNAME", "lo")
        yield


def test_both_links_send_a_gather_in_pairs_unless_told_otherwise():
    for link in (NcclLink, CableLink):
        assert inspect.signature(link).parameters["route"].default == nccl.ROUTE == "pairs"


@pytest.mark.parametrize(("world", "route"), [(2, "collective"), (2, "pairs"), (3, "collective"), (4, "pairs")])
def test_what_holds_for_the_cpu_link_holds_here(tmp_path, monkeypatch, world, route):
    monkeypatch.setenv(LINK, CABLE + route)
    monkeypatch.setitem(test_engine_link.UNEVEN, 3, ([256, 0, 129], [0, 5, 3]))
    test_engine_link.test_unequal_parts_and_notes_arrive_and_a_lost_rank_is_named(tmp_path, world)


def _joined(target, folder, rank, world, results, *given):
    """Run one rank and put what it found, or how it failed, into ``results``."""
    torch.set_num_threads(1)
    try:
        results.put((rank, target(folder, rank, world, *given)))
    except BaseException as error:
        results.put((rank, repr(error)))
    results.close()
    results.join_thread()
    leave()


def _ranks(target, folder, world, *given, answers=None):
    """Run ``target`` on every rank. Returns what they found and how they ended; none may be left behind."""
    context = torch.multiprocessing.get_context("spawn")
    results = context.Queue()
    ranks = [context.Process(target=_joined, args=(target, folder, rank, world, results, *given)) for rank in range(world)]
    for rank in ranks:
        rank.start()
    try:
        found = dict(results.get(timeout=150) for _ in range(world if answers is None else answers))
        for rank in ranks:
            rank.join(LATE_S)
        return found, [rank.exitcode for rank in ranks]
    finally:
        for rank in ranks:
            if rank.is_alive():
                rank.kill()
                rank.join()


def _noise(seed, rows, heads, dtype):
    """Every byte is random, so there are numbers in it that are not finite, and rounding would show."""
    data = torch.randint(0, 256, (rows, heads, 3 * dtype.itemsize), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(seed))
    return data.view(dtype)


def _same(got, wanted):
    return got.dtype == wanted.dtype and got.shape == wanted.shape and torch.equal(
        got.contiguous().view(torch.uint8), wanted.contiguous().view(torch.uint8))


def _many_at_once(folder, rank, world, route):
    rows, heads = PARTS[world]
    mine, my_heads = part_range(rows, rank), part_range(heads, rank)
    order = torch.Generator().manual_seed(rank)
    with join(folder, rank, world, route=route) as link:
        open_ones, wanted_bytes = [], 0
        for number in range(24):
            whole = _noise(number, sum(rows), sum(heads), (torch.bfloat16, torch.float32, torch.int8)[number % 3])
            size = 3 * whole.element_size()
            if number % 4 == rank:
                time.sleep(0.05)  # the others are ahead of this rank, each in its turn
            if number % 3 == 0:
                open_ones.append((link.start_gather(whole[mine], rows), whole))
                wanted_bytes += (sum(rows) - rows[rank]) * sum(heads) * size
            elif number % 3 == 1:
                open_ones.append((link.start_swap(whole[mine], rows, heads), whole[:, my_heads]))
                wanted_bytes += (sum(rows) - rows[rank]) * heads[rank] * size
            else:
                open_ones.append((link.start_swap(whole[:, my_heads], rows, heads, back=True), whole[mine]))
                wanted_bytes += rows[rank] * (sum(heads) - heads[rank]) * size
            if number % 5 == 0:  # notes do not stand in the queue of the tensors
                assert link.gather_notes(bytes([rank, number])) == [bytes([each, number]) for each in range(world)]
        for again in (False, True):
            for number in torch.randperm(len(open_ones), generator=order).tolist():
                pending, wanted = open_ones[number]
                got = pending.wait()
                assert _same(got, wanted) and (not again or pending.wait() is got)
        assert link.received_bytes == wanted_bytes
        with torch.inference_mode():
            pending = link.start_swap(whole[:, my_heads], rows, heads, back=True)
        assert _same(pending.wait(), whole[mine])  # the last copies may run after the caller has left that mode
        link.start_gather(torch.ones(rows[rank], 2), rows)  # nobody waits for this one
        for wrong in (lambda: link.start_gather(whole[mine][:-1] if rows[rank] else whole[:1], rows),
                      lambda: link.start_swap(whole[mine], rows, [each + 1 for each in heads])):
            with pytest.raises(LinkError, match=f"rank {rank}: rank {rank} holds"):
                wrong()
        with pytest.raises(WorldSizeError, match="laid out for 1 ranks"):
            link.start_gather(whole, (5,))
        refused = []

        def elsewhere():
            try:
                link.gather_notes(b"")
            except LinkError as error:
                refused.append(str(error))

        other = threading.Thread(target=elsewhere)
        other.start()
        other.join()
        assert "only the thread that opened the link" in refused[0]
        assert link.gather_notes(b"still in step") == [b"still in step"] * world
    return "done"


@pytest.mark.parametrize(("world", "route"), [(2, "collective"), (2, "pairs"), (3, "collective"), (3, "pairs")])
def test_many_open_exchanges_bring_their_own_bytes_in_any_order(tmp_path, world, route):
    found, codes = _ranks(_many_at_once, tmp_path, world, route)
    assert found == dict.fromkeys(range(world), "done") and codes == [0] * world


def _many_notes(folder, rank, world):
    with join(folder, rank, world) as link:
        sizes = []
        for number in range(400):
            notes = link.gather_notes(b"\0\xff" * (number % 7) + bytes([rank]))
            assert notes == [b"\0\xff" * (number % 7) + bytes([each]) for each in range(world)]
            if number in (20, 399):
                link.gather_notes(b"")
                sizes.append(len(link._store.list_keys()))  # only those of the notes
        return sizes


def test_the_notes_of_a_long_clip_do_not_pile_up_in_the_store(tmp_path):
    found, _ = _ranks(_many_notes, tmp_path, 2)
    for sizes in found.values():  # the last note of each rank, and one that is being read
        assert len(sizes) == 2 and 2 <= min(sizes) <= max(sizes) <= 2 * 2, found


KINDS = ("gather", "swap", "swap back", "note")


def _lose_one(folder, rank, world, kind, victim):
    """The victim is killed while the others are in an exchange of this kind."""
    rows, heads, told = (1,) * world, (1,) * world, []
    link = join(folder, rank, world, silent_s=SILENT_S, gone=told.append)
    big = torch.ones(1, world, 1 << 18)
    calls = {"gather": lambda: link.gather_rows(big, rows), "swap": lambda: link.swap_heads(big, rows, heads),
             "swap back": lambda: link.swap_heads(big.view(world, 1, -1), rows, heads, back=True),
             "note": lambda: link.gather_notes(b"here")}
    for call in calls.values():
        call()
    if rank == victim:
        time.sleep(1)
        os.kill(os.getpid(), signal.SIGKILL)
    start = time.monotonic()
    with pytest.raises(LinkError) as lost:
        calls[kind]()
    found = {"text": str(lost.value), "seconds": time.monotonic() - start}
    for later in (*calls.values(), lambda: link.start_gather(big, rows)):
        with pytest.raises(LinkError, match="the link was lost before"):
            later()
    time.sleep(1.5)
    link.close()
    return found | {"told": [f"{type(error).__name__}: {error}" for error in told]}


@pytest.mark.parametrize(("world", "victim"), [(2, 0), (2, 1), (3, 2)])
@pytest.mark.parametrize("kind", KINDS)
def test_a_killed_rank_ends_the_others_in_every_kind_of_exchange(tmp_path, kind, world, victim):
    found, codes = _ranks(_lose_one, tmp_path, world, kind, victim, answers=world - 1)
    assert sorted(found) == [rank for rank in range(world) if rank != victim]
    for rank, end in found.items():
        assert isinstance(end, dict), end
        assert f"rank {rank}: lost the exchange" in end["text"] and end["seconds"] < LATE_S, end
        assert len(end["told"]) <= 1, end  # once at most, and not at all when the call had raised before
        if kind == "note" and victim:  # only the silence tells, so both hear of it
            assert f"rank {victim} has been silent" in end["text"] and "LinkError: rank" in end["told"][0], end
    assert codes == [-signal.SIGKILL if rank == victim else 0 for rank in range(world)]


def _hang(folder, rank, world):
    """Rank 0 stands still as in a call of CUDA that never returns, and only ``gone`` can write and end it."""
    def gone(error):
        (folder / "record").write_text(f"failed: {error}")
        os._exit(7)

    link = join(folder, rank, world, silent_s=SILENT_S, gone=gone)
    link.gather_notes(b"")
    if rank == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    link.start_gather(torch.ones(1, 8), (1, 1))
    threading.Event().wait()


def test_a_rank_that_hangs_still_writes_its_record_and_ends(tmp_path):
    found, codes = _ranks(_hang, tmp_path, 2, answers=0)
    assert found == {} and codes == [7, -signal.SIGKILL]
    assert (tmp_path / "record").read_text() == (
        f"failed: rank 0 lost the others: rank 1 has been silent for {SILENT_S:.0f} s")


def _wait_alone(folder, rank, world, how):
    link = join(folder, rank, world, timeout_s=3.0 if how == "never comes" else 60.0, gone=lambda error: None)
    link.gather_notes(b"")
    if rank == 1:
        if how == "never comes":
            time.sleep(6)
        link.close()
        return "left"
    start = time.monotonic()
    with pytest.raises(LinkError) as lost:
        link.gather_notes(b"")
    seconds = time.monotonic() - start
    link.close()
    return str(lost.value), seconds


@pytest.mark.parametrize(("how", "words"), [
    ("never comes", "rank 0: lost the exchange with rank 1, which sent no note 2 within 3 s"),
    ("ends in good order", "rank 0: lost the exchange with rank 1, which ended without note 2"),
])
def test_a_note_that_does_not_come_names_the_rank_and_the_call(tmp_path, how, words):
    found, codes = _ranks(_wait_alone, tmp_path, 2, how)
    text, seconds = found[0]
    assert text == words and seconds < LATE_S and codes == [0, 0]


def test_ranks_that_cannot_meet_or_do_not_exist_are_refused():
    for rank, words in ((0, "rank 0: 1 of 2 ranks came to 'the start'"), (1, "rank 1: rank 0 did not answer")):
        with pytest.raises(LinkError, match=words):
            CableLink(rank, 2, "127.0.0.1", free_port(), gone=print, backend="gloo", settings={}, meet_s=0.3)
    with pytest.raises(WorldSizeError):
        CableLink(2, 2, "127.0.0.1", 1, gone=print, backend="gloo", settings={})
    with pytest.raises(LinkError, match="not on the cable"):
        CableLink(1, 2, "192.0.2.1", 1, gone=print, backend="gloo", settings={"NCCL_SOCKET_IFNAME": "lo"})


class _LateEvent:
    """An event of a GPU that passes when the test says so."""

    def __init__(self):
        self.over, self.waits = False, 0

    def wait(self):
        self.waits += 1

    def query(self):
        return self.over


class _Streams:
    """A lane whose exchanges pass late; ``now`` is the current stream."""

    def __init__(self):
        self.now, self.events, self.used = "caller", [], []

    def here(self):
        return self.now

    def after(self, works, finish):
        finish()
        self.events.append(_LateEvent())
        return self.events[-1]

    def used_here(self, tensor):
        self.used.append((self.now, tensor))


def _stand_in(**more):
    """A link of one rank without a group behind it: nothing crosses, but the buffers have the life they have on a GPU."""
    link = NcclLink.__new__(NcclLink)
    told = []
    vars(link).update({
        "rank": 0, "world": 1, "route": "pairs", "device": torch.device("cpu"), "lost": None, "_lane": _Streams(),
        "_open": [], "_calls": 0, "_timeout_s": 0.2, "_over": threading.Event(), "_lock": threading.Lock(),
        "_gone": told.append, "_silent_s": 30.0, "_watch": None, "_limit_watch": None} | more)
    return link, told


def test_the_buffers_live_until_their_own_stream_waits_or_the_exchange_has_passed():
    link, _ = _stand_in()
    rows = torch.ones(2, 3)
    first, second, third = (link.start_gather(rows, (2,)) for _ in range(3))
    events = link._lane.events
    assert [len(each.held) for each in link._open] == [1, 1, 1]
    first.wait()
    assert [len(each.held) for each in link._open] == [0, 1, 1]
    link._lane.now = "side"
    assert second.wait() is second.wait()  # two stream waits, because another stream may have asked in between
    assert [each.waits for each in events] == [1, 2, 0]
    assert [len(each.held) for each in link._open] == [0, 1, 1]  # the side stream says nothing about the caller's
    link._lane.now = "caller"
    del third  # nobody will ever wait for it
    events[0].over = events[2].over = True
    link.start_gather(rows, (2,))
    assert [(each.what, len(each.held)) for each in link._open] == [("gather 2", 1), ("gather 4", 1)]


def test_an_exchange_that_does_not_end_is_told_once_and_by_name():
    link, told = _stand_in()
    for _ in range(2):
        link.start_gather(torch.ones(2, 3), (2,)).wait()
    link._lane.events[0].over = True
    watch = threading.Thread(target=link._watch_limits)
    watch.start()
    watch.join(20)
    assert not watch.is_alive() and told == ["gather 2 was not over 0.2 s after its start"]
    link._tell("rank 1 has been silent for 30 s")
    assert len(told) == 1
    with pytest.raises(CableError, match="lost before gather 3: gather 2 was not over"):
        link.start_gather(torch.ones(2, 3), (2,))


def test_a_call_into_torch_that_never_comes_back_is_over_its_limit_too():
    link, told = _stand_in()
    come_back = threading.Event()
    link._lane.after = lambda works, finish: come_back.wait(30) and _LateEvent()
    stuck = threading.Thread(target=lambda: link.start_gather(torch.ones(2, 3), (2,)))
    stuck.start()
    link._watch_limits()
    come_back.set()
    stuck.join()
    assert told == ["gather 1 was not over 0.2 s after its start"]


def test_memory_that_runs_out_keeps_its_name_and_ends_the_link():
    """Nobody knows whether NCCL has the exchange, so the next one could be paired with the wrong one."""
    link, told = _stand_in()

    def full(works, finish):
        raise torch.OutOfMemoryError("no room")

    link._lane.after = full
    with pytest.raises(torch.OutOfMemoryError):
        link.start_gather(torch.ones(2, 3), (2,))
    with pytest.raises(CableError, match="lost before gather 2: memory ran out in gather 1"):
        link.start_gather(torch.ones(2, 3), (2,))
    assert told == []


def test_on_a_gpu_all_is_queued_at_once_behind_the_work_before_it(monkeypatch):
    """The order of the calls is what can be seen without a GPU."""
    calls = []

    class Stream:
        def __init__(self, device=None, name="side"):
            self.name = name

        def wait_stream(self, other):
            calls.append(f"{self.name} waits for {other.name}")

        def record_event(self):
            calls.append(f"event of {self.name}")
            return _LateEvent()

    @contextlib.contextmanager
    def on(stream):
        calls.append(f"on {stream.name}")
        yield
        calls.append("back")

    class Work:
        def wait(self):
            calls.append("wait for NCCL")

    caller = Stream(name="caller")
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: caller)
    lane = StreamLane(torch.device("cuda", 0))
    event = lane.after([Work()], lambda: calls.append("last copies"))
    assert calls == ["side waits for caller", "on side", "wait for NCCL", "last copies", "back", "event of side"]
    result = torch.ones(2)
    exchange = Exchange(OnItsWay("gather 1", (result,), 0.0, 1.0, event), event, lane, lambda what: contextlib.nullcontext(),
                        result, result.device)
    assert exchange.wait() is result and event.waits == 1 and len(calls) == 6


@pytest.mark.parametrize("watched", (True, False))
def test_the_link_and_not_torch_answers_a_fault_of_nccl(monkeypatch, watched):
    """torch would abort the process before the record is written. Without anybody to tell, that is the better end."""
    for name in (*nccl.OWN_WATCH, *nccl.WAIT_ON_STREAM):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(nccl, "StreamLane", lambda device: None)
    with pytest.raises(CableError, match="rank 0 did not answer"):
        NcclLink(1, 2, "127.0.0.1", free_port(), settings={}, meet_s=0.3, gone=print if watched else None)
    assert os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == ("0" if watched else "1")
    assert os.environ["TORCH_NCCL_BLOCKING_WAIT"] == "0"


def test_the_link_is_loaded_without_a_gpu_and_by_nobody_who_does_not_ask():
    init = Path(nccl.__file__).with_name("__init__.py").read_text(encoding="utf-8")
    assert "cable" not in init and "nccl" not in init


def _measured(folder, rank, world):
    """A16 on a CPU, with small products in the place of those that keep a GPU busy."""
    from types import SimpleNamespace

    from benchmark.engine import a16_link, guard

    a16_link.WIDTH, a16_link.INNER, a16_link.QUEUED = 8, 8, 2
    out, temp = folder / f"out{rank}", folder / f"temp{rank}"
    out.mkdir()
    temp.mkdir()
    args = SimpleNamespace(tokens=2061, samples=3)
    lines = []
    with join(folder, rank, world) as link:
        a16_link.print = lambda *words, **more: lines.append(" ".join(words))
        a16_link.measure_over(guard.Run(args, "worker", out, temp, temp / "watch.jsonl"), link, "cpu")
        straight = link.start_swap
        link.start_swap = lambda *given, **more: _Bent(straight(*given, **more)) if rank else straight(*given, **more)
        for old in temp.iterdir():
            old.unlink()
        with pytest.raises((LinkError, RuntimeError)) as wrong:
            a16_link.measure_over(guard.Run(args, "worker", out, temp, temp / "watch.jsonl"), link, "cpu")
    return lines, sorted(path.name.split("-", 2)[2] for path in out.glob("*.json")), str(wrong.value)


class _Bent:
    """An exchange that brings one wrong byte."""

    def __init__(self, pending):
        self._pending = pending

    def wait(self):
        got = self._pending.wait().clone()
        if got.numel():
            got.view(torch.uint8).view(-1)[-1] ^= 1
        return got


def test_the_measurement_finds_equal_bytes_and_a_wrong_one(tmp_path):
    found, _ = _ranks(_measured, tmp_path, 2)
    for rank, (lines, files, wrong) in found.items():
        assert lines[0] == "bytes of 13 exchanges, 3 times: PASS", lines
        assert [line.split()[0] for line in lines[1:5]] == ["gather", "swap", "swap-back", "note"]
        assert files == sorted(f"a16-{name}-worker.json" for name in ("bytes", "bytes", "gather", "swap", "swap-back", "note"))
        assert "at least one Spark" in wrong and ("swap-uneven" in wrong) == (rank == 1), wrong
