"""The sample tool on made up files: byte ranges, checks, and the shared limit. No network."""

from __future__ import annotations

import email.message
import importlib
import io
import json
import sys
import threading
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

TOOLS = Path(__file__).resolve().parents[1] / "benchmark" / "engine" / "formats"
COMMIT = "b2622a9d6c127c66ca73d28a73fdd7050f9e171c"


@pytest.fixture()
def tool(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.syspath_prepend(str(TOOLS))
    yield importlib.import_module("fetch")
    for name in ("fetch", "ledger", "transport"):
        sys.modules.pop(name, None)


def made_up_file() -> tuple[bytes, torch.Tensor]:
    bank = torch.arange(4 * 6 * 8, dtype=torch.int16).reshape(4, 6, 8)
    marker = b'{"format": "made_up"}'
    header = json.dumps({
        "__metadata__": {"format": "pt"},
        "bank": {"dtype": "I16", "shape": [4, 6, 8], "data_offsets": [0, 384]},
        "bank.comfy_quant": {"dtype": "U8", "shape": [len(marker)], "data_offsets": [384, 384 + len(marker)]},
    }).encode()
    return len(header).to_bytes(8, "little") + header + bank.numpy().tobytes() + marker, bank


class Hub:
    """Stands in for the opener: serves ranges of one file, with a chosen fault."""

    def __init__(self, data: bytes, **fault: Any) -> None:
        self.data, self.fault, self.asked = data, fault, 0

    def open(self, request: Any, timeout: float) -> Any:
        self.asked += 1
        assert not {name.lower() for name in request.headers} & {"authorization", "cookie"}
        first, last = (int(x) for x in request.headers["Range"].removeprefix("bytes=").split("-"))
        body, status = self.data[first:last + 1], self.fault.get("status", 206)
        headers = email.message.Message()
        if self.asked <= self.fault.get("busy", 0):
            raise urllib.error.HTTPError("u", 503, "busy", headers, None)
        if self.asked <= self.fault.get("short", 0):
            body = body[:-1]
        headers["Content-Range"] = f"bytes {first + self.fault.get('shift', 0)}-{last}/{len(self.data)}"
        headers["X-Repo-Commit"] = self.fault.get("commit", COMMIT)
        reply = io.BytesIO(body)
        reply.status, reply.headers = status, headers  # type: ignore[attr-defined]
        return reply


@pytest.fixture()
def serve(tool: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    transport = sys.modules["transport"]
    monkeypatch.setattr(transport.time, "sleep", lambda _: None)
    monkeypatch.setattr(transport.get, "__defaults__", (lambda _: None,))

    def start(**fault: Any) -> tuple[Any, Hub, torch.Tensor]:
        data, bank = made_up_file()
        hub = Hub(data, **fault)
        monkeypatch.setattr(transport.urllib.request, "build_opener", lambda *_: hub)
        return tool.Store(tmp_path), hub, bank

    return start


def test_tensor_parts_are_read_by_range_and_kept(serve: Any) -> None:
    store, hub, bank = serve()
    assert torch.equal(store.tensor("ORIG", "a.safetensors", "bank"), bank)
    assert torch.equal(store.tensor("ORIG", "a.safetensors", "bank", 2), bank[2:3])
    assert torch.equal(store.tensor("ORIG", "a.safetensors", "bank", (1, 3), 4, (2, 5)), bank[1:3, 4:5, 2:5])
    assert store.marker("ORIG", "a.safetensors", "bank.comfy_quant") == {"format": "made_up"}
    asked, total = hub.asked, store.ledger.total()
    store.tensor("ORIG", "a.safetensors", "bank", 2)
    assert (hub.asked, store.ledger.total()) == (asked, total)
    entry = next(e for e in json.loads(store.ledger.path.read_text())["entries"].values() if e.get("what") == "bank")
    assert entry["repository"] == "sand-ai/MAGI-2" and entry["revision"] == COMMIT and len(entry["sha256"]) == 64


def test_a_weight_file_cut_into_parts_may_be_read(serve: Any) -> None:
    store, hub, _ = serve()
    assert store.piece("ORIG", "a.safetensors.part-01", 0, 8) == hub.data[:8]


def test_a_changed_piece_on_disk_is_fetched_again(serve: Any, tmp_path: Path) -> None:
    store, hub, _ = serve()
    good = store.piece("ORIG", "a.safetensors", 0, 8)
    next(tmp_path.rglob("0-8.bin")).write_bytes(b"12345678")
    assert store.piece("ORIG", "a.safetensors", 0, 8) == good
    assert hub.asked == 2


def test_retries_count_the_bytes_they_wasted(serve: Any) -> None:
    store, hub, _ = serve(short=2)
    assert len(store.piece("ORIG", "a.safetensors", 0, 8)) == 8
    assert hub.asked == 3 and store.ledger.total() == 8 + 7 + 7
    store, hub, _ = serve(busy=2)
    store.piece("ORIG", "a.safetensors", 8, 16)
    assert hub.asked == 3


@pytest.mark.parametrize("fault", [{"status": 200}, {"shift": 1}, {"short": 99}, {"commit": "f" * 40}])
def test_wrong_answers_are_never_kept(serve: Any, tmp_path: Path, fault: dict[str, Any]) -> None:
    store, _, _ = serve(**fault)
    with pytest.raises(RuntimeError):
        store.piece("ORIG", "a.safetensors", 0, 8)
    assert not list(tmp_path.rglob("*.bin"))
    assert all(e["state"] == "failed" for e in json.loads(store.ledger.path.read_text())["entries"].values())


def test_source_closed_sets_and_other_hosts_are_refused(serve: Any, tool: ModuleType) -> None:
    store, hub, _ = serve()
    for key, file in (("ORIG", "model.py"), ("ORIG", "../a.safetensors"), ("Q38", "a.safetensors"),
                      ("Q36", "a.safetensors")):
        with pytest.raises(tool.NotAllowedError):
            store.piece(key, file, 0, 8)
    for file in ("a.safetensors", "a.safetensors.part-01"):
        with pytest.raises(tool.NotAllowedError):
            store.text("ORIG", file)
    for file in ("a.py.part-01", "a.tar.gz", "a.safetensors.part-01.py", "a.safetensors.part-1"):
        with pytest.raises(tool.NotAllowedError):
            store.piece("ORIG", file, 0, 8)
    check = sys.modules["transport"].check_address
    for url in ("http://huggingface.co/a", "https://example.com/a", f"https://x{'@'}huggingface.co/a",
                "https://nothuggingface.co/a"):
        with pytest.raises(RuntimeError):
            check(url)
    check("https://cdn.hf.co/a")
    assert hub.asked == 0


def test_the_limit_holds_before_any_byte_is_read(serve: Any, tmp_path: Path) -> None:
    store, hub, _ = serve()
    ledger = sys.modules["ledger"]
    store.ledger.book(ledger.LIMIT_BYTES - 7, {"file": "earlier"})
    with pytest.raises(ledger.OverBudgetError, match="Nothing was fetched"):
        store.piece("ORIG", "a.safetensors", 0, 8)
    assert hub.asked == 0
    assert ledger.Ledger(tmp_path, limit=10**12).limit == ledger.LIMIT_BYTES


def test_parallel_bookings_cannot_pass_the_limit(tool: ModuleType, tmp_path: Path) -> None:
    ledger = sys.modules["ledger"]
    passed: list[str] = []

    def worker() -> None:
        try:
            passed.append(ledger.Ledger(tmp_path, limit=1000).book(300, {"file": "x"}))
        except ledger.OverBudgetError:
            pass

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(passed)) == 3 and ledger.Ledger(tmp_path).total() == 900


def test_a_damaged_ledger_stops_everything(serve: Any) -> None:
    store, hub, _ = serve()
    store.ledger.path.write_text("{")
    with pytest.raises(RuntimeError, match="Nothing was fetched"):
        store.piece("ORIG", "a.safetensors", 0, 8)
    assert hub.asked == 0


@pytest.mark.parametrize("repeats", [True, False])
def test_listing_ends_when_a_hub_ignores_pages(serve: Any, monkeypatch: pytest.MonkeyPatch, repeats: bool) -> None:
    store, _, _ = serve()
    pages = 0

    def answer(*_: Any) -> bytes:
        nonlocal pages
        pages += 1
        first = 0 if repeats else 100 * (pages - 1)
        count = 130 if repeats else 100 if pages == 1 else 30
        return json.dumps({"Data": {"Files": [
            {"Type": "blob", "Path": f"{n}.safetensors", "Size": n, "Sha256": "a"}
            for n in range(first, first + count)]}}).encode()

    monkeypatch.setattr(store, "_fetch", answer)
    assert len(store.listing("M1")) == 130 and pages == 2


def test_ranges_outside_a_tensor_are_refused(tool: ModuleType) -> None:
    entry = tool.Entry("U8", (4, 8), 100, 132)
    assert list(tool.runs(entry, ((0, 4), (2, 4)))) == [(102, 104), (110, 112), (118, 120), (126, 128)]
    assert list(tool.runs(entry, ((1, 3),))) == [(108, 124)]
    for at in ((4,), ((2, 2),), (0, 0, 0)):
        with pytest.raises(IndexError):
            list(tool.runs(entry, at))
