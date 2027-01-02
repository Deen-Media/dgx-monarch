"""What the text model reads and which of its rows MAGI-2 gets. Chapter 16. It loads no torch.

The tokenizer and the text model are not here. A caller gives a function from
text to token ids. It must read its text as plain words, also where a user
typed the name of a special token, and it must add nothing of its own.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Callable, Sequence
from itertools import groupby
from typing import NamedTuple

from ....refusal import RefusalClass
from ...api import Refusal
from .choices import AROUND_FIRST, Around

TURN_START, TURN_END = 248045, 248046  # S-TEXT-3
MOST_PROMPT_TOKENS = 16_384  # S-TEXT-7
MOST_CLOSING_ROWS = 2  # S-TEXT-5: turn end and newline

# Chinese characters, kana and Korean syllables and letters. The specification names no ranges, so these are ours.
_SPLIT = (
    (0x1100, 0x11FF), (0x3040, 0x30FF), (0x3130, 0x318F), (0x31F0, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
    (0xA960, 0xA97F), (0xAC00, 0xD7FF), (0xF900, 0xFAFF), (0xFF66, 0xFFDC), (0x20000, 0x323AF),
)

Tokens = Callable[[str], Sequence[int]]


class TextSlot(NamedTuple):
    """The text before and after the prompt, S-TEXT-4. Both stay empty until a source settles them.

    The original program has such a text. Its wording is unknown, so nobody may fill this in by guessing.
    """

    before: str = ""
    after: str = ""

    @property
    def sha256(self) -> str:
        """The digest of both fields, for the clip record."""
        return hashlib.sha256(json.dumps([self.before, self.after]).encode()).hexdigest()


EMPTY = TextSlot()


class PromptRows(NamedTuple):
    """Every token that the text model reads, and the places of those whose rows MAGI-2 gets."""

    ids: tuple[int, ...]
    kept: tuple[int, ...]


def lay_out_prompt(
    prompt: str, tokens: Tokens, slot: TextSlot = EMPTY, choices: Around = AROUND_FIRST
) -> PromptRows | Refusal:
    """Return the token row and the kept places, or refuse a prompt that is too long. Nothing is cut.

    Each field is turned into tokens alone, so the prompt's own rows are the same whatever stands around it.
    A turn of the chat form has no white space at its two ends, S-QCHAT-1. The bare forms keep it.
    """
    if choices.prompt_form.startswith("user turn"):
        slot = TextSlot(slot.before.lstrip(), slot.after.rstrip())
        prompt = prompt if slot.before else prompt.lstrip()
        prompt = prompt if slot.after else prompt.rstrip()
    words = _ids(prompt, tokens, choices)
    if len(words) > MOST_PROMPT_TOKENS:
        return Refusal(
            RefusalClass.PHYSICS, "prompt_too_long",
            f"The prompt has {len(words):,} tokens and the text model takes at most {MOST_PROMPT_TOKENS:,}. "
            "Shorten it. The engine does not cut it for you.")
    front, closing, opening = _frame(tokens, choices.prompt_form)
    front += _ids(slot.before, tokens, choices)
    behind = _ids(slot.after, tokens, choices)
    ids = (*front, *words, *behind, *closing, *opening)
    first, end = len(front), len(front) + len(words)
    tail = range(end + len(behind), end + len(behind) + min(int(choices.closing_rows), len(closing)))
    return PromptRows(ids, (*range(first, end), *tail))


def most_text_rows(prompt: str) -> int:
    """Return a count that the kept rows never exceed, for a plan without a tokenizer: a token covers a byte or more."""
    return len(unicodedata.normalize("NFC", prompt).encode()) + MOST_CLOSING_ROWS


def pieces(text: str) -> list[str]:
    """Cut out every Chinese, Japanese or Korean character alone, S-TEXT-6. Joined, the pieces are the text."""
    found: list[str] = []
    for alone, run in groupby(text, _stands_alone):
        characters = list(run)
        found += characters if alone else ["".join(characters)]
    return found


def _stands_alone(character: str) -> bool:
    return any(first <= ord(character) <= last for first, last in _SPLIT)


def _ids(text: str, tokens: Tokens, choices: Around) -> list[int]:
    """Turn one field into tokens: NFC first, S-TEXT-3, then the cuts of S-TEXT-6."""
    plain = unicodedata.normalize("NFC", text)
    parts = pieces(plain) if choices.split_characters == "on" else [plain] if plain else []
    return [int(each) for part in parts for each in tokens(part)]


def _frame(tokens: Tokens, form: str) -> tuple[list[int], list[int], list[int]]:
    """The tokens in front of the prompt, the closing ones, and those after the closing, S-TEXT-4, V1 to V4."""
    if form == "bare":
        return [], [], []
    closing = [TURN_END, *tokens("\n")]
    if form == "bare, closed":
        return [], closing, []
    front = [TURN_START, *tokens("user\n")]
    # The text model reads from left to right, so what follows the closing rows cannot change a kept row.
    return front, closing, [TURN_START, *tokens("assistant\n")] if form == "user turn, opened" else []
