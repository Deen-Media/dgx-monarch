"""From text to token ids, by the published ``tokenizer.json``. Written for this file format's one variant in use."""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from functools import lru_cache
from heapq import heappop, heappush
from pathlib import Path
from typing import Any, NamedTuple

# White space as Unicode defines it. Python's own \s also takes four control characters.
_WHITE = "\\t-\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"


class Read(NamedTuple):
    """Ids, and which of them hold characters of the span that was asked about."""

    ids: list[int]
    span: range


class Tokenizer:
    """Cut at the marks, NFC, cut by the pattern, join pairs by rank, look up."""

    def __init__(self, ids: dict[str, int], pairs: list[tuple[str, str]], marks: dict[str, int], pattern: str) -> None:
        self._ids = ids
        self._ranks = {pair: rank for rank, pair in enumerate(pairs)}
        self.marks = dict(marks)
        self._letters = _byte_letters()
        missing = [letter for letter in self._letters if letter not in ids]
        if missing:
            raise ValueError(f"{len(missing)} single bytes have no token")
        self._pattern = re.compile(_translate(pattern))
        longest_first = sorted(self.marks, key=lambda mark: -len(mark))
        self._mark = re.compile("|".join(map(re.escape, longest_first)) or r"(?!)")
        self._join = lru_cache(maxsize=65536)(self._join_part)

    @classmethod
    def from_files(cls, folder: Path, *, pattern: str | None) -> Tokenizer:
        """Read ``tokenizer.json`` and the further marks of ``tokenizer_config.json``.

        ``pattern`` replaces the published way to cut words; None takes the
        published one. Settings that this code would not follow are refused.
        """
        whole = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
        model = whole["model"]
        _check(whole.get("normalizer"), {"type": "NFC"}, "normalizer")
        _check({name: model.get(name) for name in ("type", "dropout", "unk_token", "fuse_unk", "byte_fallback")},
               {"type": "BPE", "dropout": None, "unk_token": None, "fuse_unk": False, "byte_fallback": False}, "model")
        for name in ("continuing_subword_prefix", "end_of_word_suffix"):
            _check(model.get(name) or "", "", name)
        steps = whole["pre_tokenizer"].get("pretokenizers", [])
        if [step["type"] for step in steps] != ["Split", "ByteLevel"]:
            raise ValueError("this reader knows one split and then bytes only")
        _check((steps[0]["behavior"], steps[0]["invert"]), ("Isolated", False), "split")
        _check((steps[1]["add_prefix_space"], steps[1]["use_regex"]), (False, False), "bytes")
        marks: dict[str, int] = {}
        listed = [(entry["id"], entry) for entry in whole["added_tokens"]]
        listed += [(int(number), entry) for number, entry in config["added_tokens_decoder"].items()]
        for number, entry in listed:
            if any(entry[flag] for flag in ("lstrip", "rstrip", "single_word", "normalized")):
                raise ValueError(f"the mark {entry['content']!r} needs a rule that this reader has not")
            if marks.setdefault(entry["content"], number) != number:
                raise ValueError(f"the mark {entry['content']!r} has two ids")
        pairs = [_pair(entry) for entry in model["merges"]]
        return cls(model["vocab"], pairs, marks, steps[0]["pattern"]["Regex"] if pattern is None else pattern)

    def marks_in(self, text: str) -> list[str]:
        """Return the marks that stand in a text. In a user's own words they would act as commands."""
        return sorted(set(self._mark.findall(text)))

    def encode(self, text: str, *, alone: tuple[tuple[int, int], ...] = ()) -> list[int]:
        """Return the ids. Characters in the ranges ``alone`` are split off one by one before words are cut."""
        return self.read(text, 0, 0, alone=alone).ids

    def read(self, text: str, start: int, end: int, *, alone: tuple[tuple[int, int], ...] = ()) -> Read:
        """Return the ids, and the tokens that hold any of the characters ``start`` to ``end`` of the text."""
        ids: list[int] = []
        inside: list[int] = []
        at = 0
        for found in [*self._mark.finditer(text), None]:
            stop = found.start() if found else len(text)
            self._read_plain(text[at:stop], start - at, end - at, alone, ids, inside)
            if found:
                if start < end and start < found.end() and end > found.start():
                    inside.append(len(ids))
                ids.append(self.marks[found.group()])
                at = found.end()
        return Read(ids, range(inside[0], inside[-1] + 1) if inside else range(0))

    def _read_plain(
        self, raw: str, start: int, end: int, alone: tuple[tuple[int, int], ...], ids: list[int], inside: list[int]
    ) -> None:
        text = unicodedata.normalize("NFC", raw)
        first, last = (_bytes_before(raw, text, min(max(cut, 0), len(raw))) for cut in (start, end))
        place = 0
        for piece in _split_alone(text, alone):
            for part in self._pattern.findall(piece):
                for number, size in self._join(part):
                    if first < last and place < last and place + size > first:
                        inside.append(len(ids))
                    ids.append(number)
                    place += size
        if place != len(text.encode()):
            raise ValueError("the pattern leaves characters out")

    def _join_part(self, part: str) -> tuple[tuple[int, int], ...]:
        """Join neighbouring pairs, the earliest in the list first, and the left one of two equal ones.

        The pairs wait in a heap, so a text of many thousand characters without a space takes no square of time.
        """
        tokens = [self._letters[byte] for byte in part.encode()]  # a token that went into its left neighbour is ""
        count = len(tokens)
        after, ahead = list(range(1, count + 1)), list(range(-1, count - 1))
        waiting: list[tuple[int, int]] = []

        def wait(at: int) -> None:
            if at >= 0 and after[at] < count:
                rank = self._ranks.get((tokens[at], tokens[after[at]]))
                if rank is not None:
                    heappush(waiting, (rank, at))

        for at in range(count):
            wait(at)
        while waiting:
            rank, at = heappop(waiting)
            right = after[at]
            if right >= count or self._ranks.get((tokens[at], tokens[right])) != rank:
                continue  # one of the two has joined another token since
            tokens[at] += tokens[right]
            tokens[right] = ""
            after[at] = after[right]
            if after[at] < count:
                ahead[after[at]] = at
            wait(ahead[at])
            wait(at)
        return tuple((self._ids[token], len(token)) for token in tokens if token)  # one letter stands for one byte


def _byte_letters() -> list[str]:
    """One printable letter for each byte; the bytes that have none of their own take letters from 256 on."""
    own = {*range(33, 127), *range(161, 173), *range(174, 256)}
    others = iter(range(256, 512))
    return [chr(byte if byte in own else next(others)) for byte in range(256)]


def _bytes_before(raw: str, text: str, cut: int) -> int:
    """Return how many UTF-8 bytes of the normal form ``text`` stand before character ``cut`` of ``raw``.

    Where a mark after the cut joins the letter before it, that letter counts as after the cut.
    """
    head = unicodedata.normalize("NFC", raw[:cut])
    same = len(head)
    while text[:same] != head[:same]:
        same -= 1
    return len(text[:same].encode())


def _split_alone(text: str, alone: tuple[tuple[int, int], ...]) -> list[str]:
    if not alone:
        return [text]
    ranges = "".join(f"{re.escape(chr(low))}-{re.escape(chr(high))}" for low, high in alone)
    return [piece for piece in re.split(f"([{ranges}])", text) if piece]


def _translate(pattern: str) -> str:
    r"""Write \p{L}, \p{M}, \p{N} and \s out as ranges, because the standard library knows no Unicode classes.

    The published patterns use them inside and outside of brackets, and never
    their opposites except \S outside of brackets.
    """
    out, at, in_class = [], 0, False
    while at < len(pattern):
        letter = pattern[at]
        if letter != "\\":
            in_class = letter == "[" or (in_class and letter != "]")
            out.append(letter)
            at += 1
            continue
        code = pattern[at + 1 : at + 2]
        size = 2
        if code == "p":
            named = re.match(r"\\p\{([LMN])\}", pattern[at:])
            if named is None:
                raise ValueError(f"unknown class at character {at} of the pattern")
            ranges, size = _class_ranges()[named.group(1)], named.end()
            out.append(ranges if in_class else f"[{ranges}]")
        elif code == "s":
            out.append(_WHITE if in_class else f"[{_WHITE}]")
        elif code == "S" and not in_class:
            out.append(f"[^{_WHITE}]")
        elif code in ("r", "n"):
            out.append("\\" + code)
        else:
            raise ValueError(f"unknown escape \\{code} in the pattern")
        at += size
    return "".join(out)


@lru_cache(maxsize=1)
def _class_ranges() -> dict[str, str]:
    """All letters, combining marks and numbers of Unicode as the inside of a bracket."""
    spans: dict[str, list[list[int]]] = {"L": [], "M": [], "N": []}
    for number in range(sys.maxunicode + 1):
        mine = spans.get(unicodedata.category(chr(number))[0])
        if mine is None:
            continue
        if mine and mine[-1][1] == number - 1:
            mine[-1][1] = number
        else:
            mine.append([number, number])
    return {name: "".join(f"\\U{low:08x}-\\U{high:08x}" for low, high in found) for name, found in spans.items()}


def _pair(entry: Any) -> tuple[str, str]:
    left, right = entry.split(" ") if isinstance(entry, str) else entry
    return left, right


def _check(found: object, known: object, what: str) -> None:
    if found != known:
        raise ValueError(f"tokenizer.json has {what} {found!r}; this reader only knows {known!r}")
