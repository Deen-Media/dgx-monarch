"""The block size that the operations compute in and the planner shares rows out by.

One number for both, in a module without torch, so a plan can never cut rows
where the operations refuse to.
"""
from __future__ import annotations

BLOCK_ROWS = 128
