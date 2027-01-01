"""The table of contents of a torch weight file, read as text.

The file's list is a pickle, a small program that could start anything if it
were run. Nothing here runs it: this walk knows 24 opcodes and three words, only
writes down what they say, and refuses everything else by name. It imports and
builds nothing that the file asks for. Only the standard library is used, and
none of its pickle modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NoReturn

MOST_AXES = 8

PAIRS, TENSOR, FP32 = "collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch FloatStorage"
WORDS = frozenset({PAIRS, TENSOR, FP32})


@dataclass(frozen=True)
class Word:
    """One of the three names that the list may mention. It is never looked up."""

    text: str


@dataclass(frozen=True)
class Block:
    """A reference to one part of the zip: its name and how many FP32 numbers it has."""

    name: str
    count: int


@dataclass(frozen=True)
class TensorNote:
    """Where one tensor lies. Strides and start are checked already, so the block is the tensor."""

    block: Block
    shape: tuple[int, ...]


@dataclass(eq=False)
class Pairs:
    """A dictionary as it is written down."""

    items: dict[str, object] = field(default_factory=dict)


class _Mark:
    """The place on the stack where a tuple or a run of pairs starts."""


_MARK = _Mark()


def read_listing(data: bytes) -> dict[str, TensorNote]:
    """Return the tensors of a plain dictionary from name to FP32 tensor, in the order of the file."""
    outer = _Walk(data).run()
    found = {}
    for name, note in outer.items.items():
        if not isinstance(note, TensorNote):
            raise ValueError(f"the weight file's entry {name[:80]!r} is no tensor")
        found[name] = note
    return found


class _Walk:
    """One walk over the opcodes, with its own stack and its own table of numbered values."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._at = 0
        self._stack: list[object] = []
        self._kept: dict[int, object] = {}
        self._described = False

    def run(self) -> Pairs:
        if self._take(2) != b"\x80\x02":
            self._refuse("it does not start as protocol 2")
        while (code := self._take(1)) != b".":
            step = _STEPS.get(code)
            if step is None:
                self._refuse(f"the opcode {code!r} is not on the short list")
            step(self)
        outer = self._pop()
        if not isinstance(outer, Pairs) or self._stack or self._at != len(self._data):
            self._refuse("it does not end with one dictionary")
        return outer

    def _refuse(self, why: str) -> NoReturn:
        raise ValueError(f"the weight file's list of contents is refused at byte {self._at}: {why}")

    def _take(self, count: int) -> bytes:
        found = self._data[self._at:self._at + count]
        if len(found) != count:
            self._refuse("it ends too early")
        self._at += count
        return found

    def _number(self, count: int, signed: bool = False) -> int:
        return int.from_bytes(self._take(count), "little", signed=signed)

    def _line(self) -> str:
        end = self._data.find(b"\n", self._at, self._at + 200)
        if end < 0:
            self._refuse("a word has no end")
        return self._take(end + 1 - self._at)[:-1].decode("ascii", "backslashreplace")

    def _pop(self) -> object:
        if not self._stack or self._stack[-1] is _MARK:
            self._refuse("a value is missing")
        return self._stack.pop()

    def _since_mark(self) -> tuple[object, ...]:
        found = []
        while self._stack and self._stack[-1] is not _MARK:
            found.append(self._stack.pop())
        if not self._stack:
            self._refuse("a mark is missing")
        self._stack.pop()
        return tuple(reversed(found))

    # One method for each opcode, or for a family of them.

    def word(self) -> None:
        text = f"{self._line()} {self._line()}"
        if text not in WORDS:
            self._refuse(f"it asks for {text!r}")
        self._stack.append(Word(text))

    def mark(self) -> None:
        self._stack.append(_MARK)

    def empty_tuple(self) -> None:
        self._stack.append(())

    def empty_dict(self) -> None:
        self._stack.append(Pairs())

    def no(self) -> None:
        self._stack.append(False)

    def marked_tuple(self) -> None:
        self._stack.append(self._since_mark())

    def short_tuple(self, count: int) -> None:
        self._stack.append(tuple(reversed([self._pop() for _ in range(count)])))

    def text(self) -> None:
        length = self._number(4)
        try:
            self._stack.append(self._take(length).decode("utf-8"))
        except UnicodeDecodeError:
            self._refuse("a text is not UTF-8")

    def integer(self, count: int, signed: bool = False) -> None:
        self._stack.append(self._number(count, signed))

    def keep(self, count: int) -> None:
        value = self._pop()
        self._stack.append(value)
        self._kept[self._number(count)] = value

    def recall(self, count: int) -> None:
        number = self._number(count)
        if number not in self._kept:
            self._refuse(f"it recalls number {number}, which it never kept")
        self._stack.append(self._kept[number])

    def block(self) -> None:
        match self._pop():
            case ("storage", Word(text=what), str(name), "cpu", int(count)) if (
                    what == FP32 and name.isascii() and name.isdigit() and count >= 0):
                self._stack.append(Block(name, count))
            case _:
                self._refuse("a block reference has another form than FP32 on the CPU")

    def call(self) -> None:
        """Only the two words that stand for a dictionary and a tensor, and only to note their arguments."""
        arguments, called = self._pop(), self._pop()
        if not isinstance(called, Word) or not isinstance(arguments, tuple):
            self._refuse("it calls something that is no word of the list")
        if called.text == PAIRS and not arguments:
            self._stack.append(Pairs())
        elif called.text == TENSOR:
            self._stack.append(self._tensor(arguments))
        else:
            self._refuse(f"it calls {called.text!r} in a way that is not on the list")

    def _tensor(self, arguments: tuple[object, ...]) -> TensorNote:
        match arguments:
            case (Block() as block, 0, tuple(shape), tuple(strides), False, Pairs(items=hooks)) if not hooks:
                pass
            case _:
                self._refuse("a tensor has another form than six plain arguments with start 0")
        sizes = [size for size in shape if type(size) is int and size > 0]
        if len(sizes) != len(shape) or len(sizes) > MOST_AXES:
            self._refuse("a tensor has no plain shape")
        plain, step = [], 1
        for size in reversed(sizes):
            plain.append(step)
            step *= size
        if any(type(stride) is not int for stride in strides) or list(strides) != plain[::-1]:
            self._refuse("a tensor does not lie in its block without gaps")
        if step != block.count:
            self._refuse(f"a tensor of {step} numbers stands in a block of {block.count}")
        return TensorNote(block, tuple(sizes))

    def _add(self, target: object, key: object, value: object) -> None:
        if not isinstance(target, Pairs) or not isinstance(key, str):
            self._refuse("it puts a pair where no dictionary is, or under a key that is no text")
        if key in target.items:
            self._refuse(f"the name {key[:80]!r} comes twice")
        target.items[key] = value

    def pair(self) -> None:
        value, key = self._pop(), self._pop()
        target = self._pop()
        self._add(target, key, value)
        self._stack.append(target)

    def pairs(self) -> None:
        found = self._since_mark()
        target = self._pop()
        if len(found) % 2:
            self._refuse("a key has no value")
        for key, value in zip(found[::2], found[1::2], strict=True):
            self._add(target, key, value)
        self._stack.append(target)

    def describe(self) -> None:
        """Version numbers of modules, hung on the outer dictionary once. They are thrown away."""
        notes, target = self._pop(), self._pop()
        if self._described or self._stack or not isinstance(target, Pairs):
            self._refuse("it sets the state of something that is not the outer dictionary")
        if not isinstance(notes, Pairs) or notes.items.keys() != {"_metadata"}:
            self._refuse("it sets a state other than _metadata")
        self._described = True
        self._stack.append(target)


_STEPS = {
    b"c": _Walk.word, b"(": _Walk.mark, b")": _Walk.empty_tuple, b"}": _Walk.empty_dict, b"t": _Walk.marked_tuple,
    b"\x85": lambda walk: walk.short_tuple(1), b"\x86": lambda walk: walk.short_tuple(2),
    b"\x87": lambda walk: walk.short_tuple(3), b"X": _Walk.text,
    b"J": lambda walk: walk.integer(4, signed=True), b"K": lambda walk: walk.integer(1),
    b"M": lambda walk: walk.integer(2), b"\x89": _Walk.no,
    b"q": lambda walk: walk.keep(1), b"r": lambda walk: walk.keep(4),
    b"h": lambda walk: walk.recall(1), b"j": lambda walk: walk.recall(4),
    b"Q": _Walk.block, b"R": _Walk.call, b"s": _Walk.pair, b"u": _Walk.pairs, b"b": _Walk.describe,
}
