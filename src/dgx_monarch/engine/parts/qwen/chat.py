"""The chat form around a prompt, with one empty field in front of it and one behind it."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from .tokens import Tokenizer
from .vision import Grid

TURN_START, TURN_END = "<|im_start|>", "<|im_end|>"
VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
PICTURE, VIDEO = "<|image_pad|>", "<|video_pad|>"


class Form(Enum):
    """What stands around the prompt. The model's makers have not said which one they use."""

    BARE = "bare"  # the prompt alone
    CLOSED = "closed"  # the prompt, turn end, line feed
    TURN = "turn"  # a whole user turn
    OPENED = "opened"  # a user turn and the opening of an answer


@dataclass(frozen=True)
class Frame:
    """The text around the prompt. ``before`` and ``after`` stay empty until somebody knows better."""

    before: str = ""
    after: str = ""
    system: str | None = None  # an empty text still writes an empty system turn
    form: Form = Form.TURN
    thinking: bool = True  # how OPENED ends
    numbered: bool = False  # "Picture 1: " in front of each picture

    @property
    def digest(self) -> str:
        """Both fields as one digest for the record of a clip."""
        whole = hashlib.sha256()
        for field in (self.before, self.after):
            part = field.encode()
            whole.update(len(part).to_bytes(8, "big") + part)
        return whole.hexdigest()


@dataclass(frozen=True)
class Picture:
    """A picture in front of the prompt; its grid counts cells."""

    grid: Grid


@dataclass(frozen=True)
class Video:
    """A clip in front of the prompt, with the time in seconds of each step."""

    grid: Grid
    times: tuple[float, ...]


class Asked(NamedTuple):
    """Token ids, and the rows to keep."""

    ids: list[int]
    kept: tuple[int, ...]  # row numbers, rising
    shown: int  # how many of the ids wait for a row of the vision half


def turn_text(role: str, content: str) -> str:
    return f"{TURN_START}{role}\n{content.strip()}{TURN_END}\n"


def opening(thinking: bool) -> str:
    return f"{TURN_START}assistant\n<think>\n" + ("" if thinking else "\n</think>\n\n")


def vision_text(shown: Sequence[Picture | Video], merge: int, *, numbered: bool, outer_pair: bool) -> str:
    """Write one mark for each row that the vision half will give, with the time in front of each step of a clip.

    ``outer_pair`` keeps the chat form's own start and end mark around a whole clip.
    """
    text, pictures, videos = "", 0, 0
    for item in shown:
        time, lines, columns = item.grid
        rows = lines * columns // merge**2
        if isinstance(item, Picture):
            pictures += 1
            label = f"Picture {pictures}: " if numbered else ""
            text += label + VISION_START + PICTURE * (time * rows) + VISION_END
            continue
        if len(item.times) != time:
            raise ValueError(f"{len(item.times)} times for {time} time steps")
        videos += 1
        steps = "".join(f"<{at:.1f} seconds>{VISION_START}{VIDEO * rows}{VISION_END}" for at in item.times)
        label = f"Video {videos}: " if numbered else ""
        text += label + (VISION_START + steps + VISION_END if outer_pair else steps)
    return text


def ask(
    prompt: str,
    shown: Sequence[Picture | Video],
    frame: Frame,
    tokenizer: Tokenizer,
    *,
    merge: int,
    closing_rows: int,
    longest: int,
    keep_shown: bool = True,
    outer_pair: bool = True,
    alone: tuple[tuple[int, int], ...] = (),
) -> Asked:
    """Return the ids of the whole text, and the rows to keep.

    Kept are the rows of the prompt and the first ``closing_rows`` of the two
    that close it, turn end and line feed. The rows of both fields are read and
    not kept. Pictures stand first, then the field in front, the prompt, the
    field behind; with ``keep_shown`` the rows of the pictures are kept too.
    ``longest`` counts the tokens of the prompt alone; a longer one is refused and never cut.
    """
    if not 0 <= closing_rows <= 2:
        raise ValueError(f"{closing_rows} closing rows; there are two at most")
    halves = sorted({f"U+{ord(letter):04X}" for letter in prompt if "\ud800" <= letter <= "\udfff"})
    if halves:
        raise ValueError(f"the prompt holds half a character ({', '.join(halves)}), which is no text. Remove it")
    marks = tokenizer.marks_in(prompt)
    if marks:
        raise ValueError(f"the prompt holds {', '.join(marks)}, which this model reads as a command. Remove it")
    pictures = vision_text(shown, merge, numbered=frame.numbered, outer_pair=outer_pair)
    content = pictures + frame.before + prompt + frame.after
    start = len(pictures) + len(frame.before)
    front = "" if frame.system is None else turn_text("system", frame.system)
    if frame.form in (Form.TURN, Form.OPENED):
        text = front + turn_text("user", content)
        begin_of_content = len(front) + len(f"{TURN_START}user\n")
        offset = begin_of_content - (len(content) - len(content.lstrip()))
        end_of_content = begin_of_content + len(content.strip())
    else:
        text = front + content + (f"{TURN_END}\n" if frame.form is Form.CLOSED else "")
        begin_of_content = offset = len(front)
        end_of_content = offset + len(content)
    first, last = (min(max(cut + offset, begin_of_content), end_of_content) for cut in (start, start + len(prompt)))
    if frame.form is Form.OPENED:
        text += opening(frame.thinking)
    read = tokenizer.read(text, first, last, alone=alone)
    if not read.span:
        raise ValueError("the prompt is empty")
    if len(read.span) > longest:
        raise ValueError(f"the prompt has {len(read.span)} tokens; this model reads at most {longest}. Shorten it")
    kept = list(read.span)
    if shown and keep_shown:
        kept = [*tokenizer.read(text, offset, offset + len(pictures), alone=alone).span, *kept]
    if frame.form is not Form.BARE:
        closing = tokenizer.read(text, end_of_content, end_of_content + len(f"{TURN_END}\n"), alone=alone).span
        kept += closing[:closing_rows]
    waiting = sum(read.ids.count(tokenizer.marks[mark]) for mark in (PICTURE, VIDEO) if mark in tokenizer.marks)
    return Asked(read.ids, tuple(kept), waiting)
