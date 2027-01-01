"""Qwen3.5-27B: what its published configuration files leave out, and this project's first choices.

Everything else about the model is read from its files (sizes.py). The rule
numbers belong to the specification of the encoder.
"""
from __future__ import annotations

from .sizes import FrameRule

# S-QVIS-5 and S-QNORM-3: the base of the vision angles and the small number of its norms.
VISION_BASE = 10_000.0
VISION_EPS = 1e-6

# S-QPIC-2 and S-QPIC-5.
LONGEST_SHAPE = 200
FRAMES_OF_A_CLIP = FrameRule(per_second=2.0, fewest=4, most=768)

# S-QDEL-8: rows in one block of the memory rule. It changes the last bits, so it is one number everywhere.
MEMORY_BLOCK = 64
# Rows that go through a wide matrix or an attention table at once. It bounds the memory and nothing else.
ROWS_AT_ONCE = 1024

# S-QTOK-5. The published file counts combining marks as part of a word. The usual library does not, and reads
# the prompt with this older pattern. Ids differ for Hindi, Thai and Arabic with vowel signs.
LIBRARY_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# S-QTOK-8: characters that stand alone when Chinese, Japanese and Korean text is split first. The rule names the
# scripts only; these Unicode blocks are our reading of it.
ALONE = (
    (0x3040, 0x30FF),  # Hiragana and Katakana
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF),  # Han
    (0xAC00, 0xD7A3),  # Hangul syllables
)
