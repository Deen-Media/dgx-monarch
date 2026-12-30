"""Whether the yunchang of a Python can load on the torch beside it.

torch 2.16 has no ``torch.jit.script``. yunchang 0.6.4, which xFuser's attention needs,
decorates functions with it as it loads, so on that torch no Worker can set up. A torch
that has the function passes at no cost. On one that has not, a child of the same Python
imports yunchang, so its answer is what an import does and never a version: a yunchang that
no longer asks for the function passes, and so does one its owner has patched.

Worker setup and doctor answer by this one rule. ``yunchang_reading`` is self-contained,
because doctor's host probe carries its source to each Worker host's Python.
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping

LINE_PREFIX = "yunchang_load="
OK, FAILS, UNKNOWN, MISSING = "ok", "fails", "unknown", "missing"
# The reading Worker setup goes by, kept for the life of the process: its torch stays the one it
# has loaded, and the way out restarts it. Empty until a child has answered ok or fails.
_KEPT = ""
FIX = ("Use torch 2.15.0, with the torchvision that belongs to it, on every box: while no render runs, "
       "install both into each box's Python, then restart that box's Worker, then ComfyUI "
       "(docs/INSTALL.md, docs/TROUBLESHOOTING.md #163)")


def yunchang_reading(limit: int = 20) -> str:
    """One line for the Python that runs this: ``yunchang_load=STATE torch=VERSION yunchang=VERSION``.

    A child gets at most ``limit`` seconds, far less than the 60 that doctor gives all probes of a
    host together. No answer from it is ``unknown``.
    """
    import importlib.metadata
    import importlib.util
    import os
    import re
    import subprocess
    import sys

    state = torch_version = yunchang_version = "unknown"
    try:
        spec = importlib.util.find_spec("yunchang")
        yunchang_version = importlib.metadata.version("yunchang") if spec else "missing"
        import torch

        torch_version = str(torch.__version__)
        if spec and hasattr(getattr(torch, "jit", None), "script"):
            state = "ok"
        elif spec:
            # The child imports what this process would: the same sys.path, and the same torch or no
            # answer. Its own alarm ends it even when this process is gone. It sees no GPU, and no
            # flashinfer, beside which yunchang asks the GPU for its type.
            child = (
                "import os, signal, sys\n"
                "signal.signal(signal.SIGALRM, signal.SIG_DFL)\n"
                "signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGALRM])\n"
                f"signal.alarm({limit})\n"
                f"sys.path[:] = {[str(entry) for entry in sys.path]!r}\n"
                "sys.modules['flashinfer'] = None\n"
                "try:\n"
                "    import torch\n"
                f"    if str(torch.__version__) != {torch_version!r}:\n"
                "        raise RuntimeError('another torch')\n"
                "    import yunchang\n"
                "except BaseException as error:\n"
                "    sys.exit('yunchang_error=' + ' '.join(str(error).split()))\n"
                "os._exit(0)\n"
            )
            answer = subprocess.run(
                [sys.executable, "-c", child], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, encoding="utf-8", errors="replace", timeout=limit + 5, check=False,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            said = " ".join(re.findall("^yunchang_error=(.*)", answer.stderr, re.MULTILINE))
            if answer.returncode == 0:
                state = "ok"
            elif re.search(r"\bjit\b.*\bscript\b|\bscript\b.*\bjit\b|'torch' has no attribute 'jit'", said):
                state = "fails"
    except Exception:
        state = "unknown"
    return f"yunchang_load={state} torch={torch_version} yunchang={yunchang_version}"


def setup_reading() -> str:
    """The reading for Worker setup, which asks at every call: one child answers for them all."""
    global _KEPT
    line = _KEPT or yunchang_reading()
    if fields(line)["yunchang_load"] != UNKNOWN:
        _KEPT = line
    return line


# Runs under each host's `config.python_bin` inside doctor's per-host heredoc.
PROBE_SOURCE = inspect.getsource(yunchang_reading) + "\nprint(yunchang_reading())"


def fields(line: str) -> dict[str, str]:
    """A reading's three values by name; none for a line that is no reading."""
    if not line.startswith(LINE_PREFIX):
        return {}
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def fault(found: Mapping[str, str]) -> str | None:
    """What is wrong in a Python with this reading, to follow its name; None when nothing is known to be."""
    if found.get("yunchang_load") != FAILS:
        return None
    return (f"has torch {found['torch']}, which has no torch.jit.script, and yunchang {found['yunchang']}, "
            "which xFuser's attention needs, does not load on it, so no Worker on that Python can set up")
