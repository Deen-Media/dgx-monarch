"""Measuring scripts of the engine. Random numbers only; nothing here renders.

Each script runs as a module from the repository root and prints its options
with ``--help``:

    python -m benchmark.engine.a03_attention_cut --role head --out results
"""
import sys
from pathlib import Path

# A plain checkout then needs no installed dgx_monarch, and this tree's own code wins over an installed one.
_SOURCE = str(Path(__file__).resolve().parents[2] / "src")
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)
