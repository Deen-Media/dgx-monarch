#!/usr/bin/env python3
"""Read small pieces of published weight files: headers, markers, single experts.

Only byte ranges, without any login. Every piece is kept under
``engine-samples`` in the home folder and read from there the next time. One
ledger counts all bytes and stops everything above 4.8 GB.

    fetch.py total
    fetch.py list KEY [FOLDER]
    fetch.py header KEY FILE [PART OF A NAME]
    fetch.py text KEY FILE
    fetch.py tensor KEY FILE TENSOR [INDEX or FIRST:END for each leading axis]

KEY is the key of a weight set card. From Python use ``Store``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any
from urllib.parse import quote

import torch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ledger import LIMIT_BYTES, Ledger, file_lock, write_whole  # noqa: E402
from transport import Answer, WrongAnswerError, get  # noqa: E402

from dgx_monarch.engine.formats.packing import marker_of  # noqa: E402
from dgx_monarch.engine.models.magi2.weight_sets import WEIGHT_SETS, WeightSetCard  # noqa: E402

READABLE = (".safetensors", ".json", ".md", ".txt", ".gguf", ".bin", ".jsonl")
# A weight file that its maker cut into numbered parts.
CUT = re.compile(r".+\.safetensors\.part-\d\d")
MAX_HEADER = 128 << 20
MAX_TEXT = 16 << 20
CHUNK = 16 << 20
DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "U16": torch.uint16,
    "I32": torch.int32, "U32": torch.uint32, "I64": torch.int64, "U64": torch.uint64,
    "BOOL": torch.bool,
    # The bytes as they are. Turning FP8 into numbers is part of a format rule.
    "F8_E4M3": torch.uint8, "F8_E5M2": torch.uint8,
}
At = int | tuple[int, int]


class NotAllowedError(RuntimeError):
    """A file this tool must not read, such as program source beside weights."""


@dataclass(frozen=True)
class Entry:
    """One tensor in a header: type, shape, and its place counted from the start of the file."""

    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass(frozen=True)
class Header:
    """What the front of a safetensors file says."""

    tensors: dict[str, Entry]
    metadata: dict[str, str]


def runs(entry: Entry, at: tuple[At, ...]) -> Iterator[tuple[int, int]]:
    """Unbroken byte ranges (end not included) of the part that ``at`` chooses."""
    if len(at) > len(entry.shape):
        raise IndexError(f"{len(at)} indexes for shape {entry.shape}")
    spans = [(a, a + 1) if isinstance(a, int) else a for a in at]
    for (first, end), size in zip(spans, entry.shape, strict=False):
        if not 0 <= first < end <= size:
            raise IndexError(f"{first}:{end} is outside an axis of {size}")
    count = math.prod(entry.shape)
    if count == 0 or (entry.end - entry.start) % count:
        raise WrongAnswerError(f"{entry.end - entry.start} bytes do not fit shape {entry.shape}")
    item = (entry.end - entry.start) // count
    # Leading axes up to the last one that is cut are walked; the rest is unbroken.
    cut = max((n for n, span in enumerate(spans) if span != (0, entry.shape[n])), default=-1)
    if cut < 0:
        yield entry.start, entry.end
        return
    inner = math.prod(entry.shape[cut + 1:]) * item
    steps = [math.prod(entry.shape[n + 1:]) * item for n in range(cut)]
    for outer in product(*(range(*span) for span in spans[:cut])):
        base = entry.start + sum(i * step for i, step in zip(outer, steps, strict=True))
        yield base + spans[cut][0] * inner, base + spans[cut][1] * inner


class Store:
    """Pieces of weight sets on disk, fetched when they are missing."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path.home() / "engine-samples"
        self.ledger = Ledger(self.root)

    # Addresses

    @staticmethod
    def card(key: str) -> WeightSetCard:
        """The weight set card of ``key``."""
        if key not in WEIGHT_SETS:
            raise KeyError(f"no weight set card {key!r}. Known: {', '.join(WEIGHT_SETS)}")
        return WEIGHT_SETS[key]

    def _url(self, card: WeightSetCard, file: str) -> str:
        if not card.may_fetch:
            raise NotAllowedError(f"{card.key}: {card.note or 'this set may not be fetched'}")
        name = file.rsplit("/", 1)[-1]
        if ".." in file.split("/") or not (
                name.endswith(READABLE) or CUT.fullmatch(name) or name in ("LICENSE", "NOTICE")):
            raise NotAllowedError(f"{file}: only weights, JSON and text may be read, never program source")
        host = "huggingface.co" if card.hub == "huggingface" else "modelscope.cn/models"
        return f"https://{host}/{card.repository}/resolve/{card.revision}/{quote(file)}"

    def _place(self, card: WeightSetCard, name: str) -> Path:
        return self.root / card.repository.replace("/", "__") / card.revision[:8] / name

    # Reading

    def _kept(self, path: Path) -> bytes | None:
        """A piece from disk, if the ledger has its checksum and it still fits."""
        if not path.exists():
            return None
        record = self.ledger.record_of(str(path.relative_to(self.root)))
        data = path.read_bytes()
        if record is None or hashlib.sha256(data).hexdigest() != record["sha256"]:
            return None
        return data

    def _fetch(self, url: str, spans: list[tuple[int, int] | None], most: int, path: Path,
               origin: dict[str, Any], revision: str) -> bytes:
        with file_lock(self.root / "locks" / hashlib.sha256(str(path).encode()).hexdigest()[:16]):
            if (kept := self._kept(path)) is not None:
                return kept
            number = self.ledger.book(most, {**origin, "url": url})
            received, parts, answer = 0, [], Answer(b"")

            def wasted(size: int) -> None:
                nonlocal received
                received += size
                self.ledger.grow(number, size)

            try:
                for span in spans:
                    answer = get(url, span, most if span is None else span[1] - span[0] + 1, wasted)
                    received += len(answer.data)
                    parts.append(answer.data)
                    commit = answer.headers.get("x-repo-commit")
                    if commit and not commit.startswith(revision):
                        raise WrongAnswerError(f"{url} came from revision {commit}, not {revision}")
            except BaseException as error:
                self.ledger.close(number, received, state="failed", reason=str(error)[:300])
                raise
            data = b"".join(parts)
            write_whole(path, data)
            self.ledger.close(
                number, received, sha256=hashlib.sha256(data).hexdigest(), saved=str(path.relative_to(self.root)),
                file_size=answer.file_size, file_sha256=answer.headers.get("x-linked-etag", "").strip('"') or None,
                link=answer.headers.get("link") if spans == [None] else None)
            return data

    def piece(self, key: str, file: str, start: int, end: int, what: str = "") -> bytes:
        """Bytes ``start`` to ``end`` (not included) of one file."""
        if not 0 <= start < end:
            raise IndexError(f"{start}:{end} is not a range")
        card = self.card(key)
        origin = {"key": key, "repository": card.repository, "revision": card.revision, "file": file,
                  "start": start, "end": end, "what": what}
        spans: list[tuple[int, int] | None] = [
            (at, min(at + CHUNK, end) - 1) for at in range(start, end, CHUNK)]
        path = self._place(card, file.replace("/", "__")) / f"{start}-{end}.bin"
        data = self._fetch(self._url(card, file), spans, end - start, path, origin, card.revision)
        if len(data) != end - start:
            raise WrongAnswerError(f"{file}: {len(data)} bytes came, not {end - start}")
        return data

    def text(self, key: str, file: str) -> str:
        """A whole small JSON or text file."""
        if file.endswith((".safetensors", ".gguf", ".bin")) or CUT.fullmatch(file):
            raise NotAllowedError(f"{file}: read weights in pieces")
        card = self.card(key)
        origin = {"key": key, "repository": card.repository, "revision": card.revision, "file": file}
        path = self._place(card, file.replace("/", "__"))
        return self._fetch(self._url(card, file), [None], MAX_TEXT, path, origin, card.revision).decode()

    def header(self, key: str, file: str) -> Header:
        """The tensor list and metadata of a safetensors file."""
        size = int.from_bytes(self.piece(key, file, 0, 8, "header length"), "little")
        if not 2 <= size <= MAX_HEADER:
            raise WrongAnswerError(f"{file}: a header of {size} bytes is not credible")
        raw = json.loads(self.piece(key, file, 8, 8 + size, "header"))
        metadata = raw.pop("__metadata__", {})
        return Header({
            name: Entry(t["dtype"], tuple(t["shape"]), 8 + size + t["data_offsets"][0], 8 + size + t["data_offsets"][1])
            for name, t in raw.items()}, metadata)

    def tensor(self, key: str, file: str, name: str, *at: At) -> torch.Tensor:
        """A tensor, or the part chosen by a number or ``(first, end)`` for each leading axis.

        A number keeps its axis with length 1, so the count of axes never changes.
        """
        entry = self.header(key, file).tensors[name]
        data = b"".join(self.piece(key, file, a, b, name) for a, b in runs(entry, at))
        shape = [1 if isinstance(a, int) else a[1] - a[0] for a in at] + list(entry.shape[len(at):])
        return torch.frombuffer(bytearray(data), dtype=DTYPES[entry.dtype]).reshape(shape)

    def marker(self, key: str, file: str, name: str) -> dict[str, Any]:
        """A JSON marker that is stored as a row of bytes."""
        return marker_of({name: self.tensor(key, file, name)}, name)

    def listing(self, key: str, folder: str = "") -> list[dict[str, Any]]:
        """Path, size and whole-file SHA-256 of the files at the pinned revision."""
        card, out = self.card(key), []
        hugging = card.hub == "huggingface"
        if hugging:
            url = (f"https://huggingface.co/api/models/{card.repository}/tree/{card.revision}"
                   f"{'/' + quote(folder) if folder else ''}?recursive=true&limit=1000")
        else:
            url = (f"https://modelscope.cn/api/v1/models/{card.repository}/repo/files"
                   f"?Revision={card.revision}&Recursive=true&Root={quote(folder)}&PageSize=100&PageNumber=")
        for page in range(1, 100):
            name = f"list-{folder.replace('/', '__') or 'all'}-{page}.json"
            origin = {"key": key, "repository": card.repository, "revision": card.revision, "file": name}
            path = self._place(card, name)
            data = self._fetch(url if hugging else f"{url}{page}", [None], MAX_TEXT, path, origin, card.revision)
            rows = json.loads(data)
            if hugging:
                out += [{"path": r["path"], "size": r["size"], "sha256": (r.get("lfs") or {}).get("oid")}
                        for r in rows if r["type"] == "file"]
                # The hub names the next page in the Link header, which the ledger keeps.
                link = (self.ledger.record_of(str(path.relative_to(self.root))) or {}).get("link") or ""
                if 'rel="next"' not in link:
                    return out
                url = link.split(">")[0].strip("< ")
            else:
                rows = (rows.get("Data") or {}).get("Files") or []
                seen = {r["path"] for r in out}
                new = [{"path": r["Path"], "size": r["Size"], "sha256": r.get("Sha256")}
                       for r in rows if r["Type"] == "blob" and r["Path"] not in seen]
                out += new
                # This hub may send the whole list on every page, whatever size was asked for.
                if len(rows) < 100 or not new:
                    return out
        raise WrongAnswerError(f"{key}: the list has more pages than expected")


def _axis(text: str) -> At:
    first, colon, end = text.partition(":")
    return (int(first), int(end)) if colon else int(first)


def main() -> int:
    """Run one command and print what it used."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("total", "list", "header", "text", "tensor"))
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()
    store, words = Store(), args.words
    before = store.ledger.total()
    if args.command == "list":
        for row in store.listing(*words[:2]):
            print(f"{row['size']:>14} {row['path']}")
    elif args.command == "header":
        header = store.header(words[0], words[1])
        print(json.dumps(header.metadata, indent=1)[:4000])
        for name, entry in header.tensors.items():
            if len(words) < 3 or words[2] in name:
                print(f"{entry.dtype:8} {list(entry.shape)} {name}")
    elif args.command == "text":
        print(store.text(words[0], words[1]))
    elif args.command == "tensor":
        part = store.tensor(words[0], words[1], words[2], *(_axis(w) for w in words[3:]))
        print(f"{part.dtype} {list(part.shape)}")
    after = store.ledger.total()
    print(f"all users since this start {(after - before) / 1e6:.2f} MB, total {after / 1e6:.2f} of {LIMIT_BYTES / 1e6:.0f} MB",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
