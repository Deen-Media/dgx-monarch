"""The guide of the engine measurements: every command in it is one that the scripts accept."""
from __future__ import annotations

import importlib
import re
import shlex
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import guard  # noqa: E402

FOLDER = REPO / "benchmark/engine"
TEXT = (FOLDER / "README.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"^ *```bash\n(.*?)^ *```", TEXT, flags=re.MULTILINE | re.DOTALL)
WORDS = {"NVFP4_FILE": "layer.safetensors", "NVFP4_FOLDER": "set", "FILE": "test.bin", "BEST": "threads-8",
         "PAIR": "--world 2 --rank 1 --address 192.0.2.1"}
RUNS = [line.strip() for block in BLOCKS for line in block.splitlines() if line.strip().startswith("run ")]


def _arguments(line: str) -> list[str]:
    for name, value in WORDS.items():
        line = line.replace(f'"${name}"', value).replace(f"${name}", value)
    return shlex.split(line, comments=True)[1:]


@pytest.mark.parametrize("line", RUNS)
def test_a_run_of_the_guide_is_accepted_and_fits_on_a_spark(line, monkeypatch, tmp_path):
    script, *given = _arguments(line)
    assert "$" not in " ".join(given)
    monkeypatch.chdir(tmp_path)
    # A15 reads the header of its clip before the guard starts anything.
    save_file({"picture": torch.zeros(48, 1, 2, 2), "sound": torch.zeros(64, 3)}, "latents.safetensors")
    asked = []
    monkeypatch.setattr(guard, "run", lambda module, args, argv, need, measure: asked.append((module, need)) or 0)
    module = importlib.import_module(f"benchmark.engine.{script}")
    assert module.main(["--role", "worker", "--out", "records", *given]) == 0
    ((name, need),) = asked
    print(f"{line.split('#')[0].strip()}: {need.memory / guard.GIB:.1f} GiB, at most {need.limit_s / 60:.0f} minutes")
    assert name == f"benchmark.engine.{script}"
    # 111 GiB are left beside the system, and the guard keeps some of that free.
    assert need.memory + guard.SPARE <= 111 * guard.GIB


def test_every_experiment_has_a_command_and_every_file_a_line():
    scripts = {path.stem for path in FOLDER.glob("a[0-9][0-9]_*.py")}
    assert len(scripts) == 19 and scripts == {_arguments(line)[0] for line in RUNS}
    files = TEXT[TEXT.index("## The files"):]
    for path in FOLDER.glob("*.py"):
        assert path.name in files or path.stem in scripts | {"__init__"}, path.name


def test_every_file_and_module_the_guide_names_is_there():
    for place in re.findall(r"benchmark/engine/[\w/.]+", TEXT):
        assert (REPO / place).exists(), place
    for name in re.findall(r"-m ([\w.]+)", TEXT):
        root = REPO if name.startswith("benchmark") else REPO / "src"
        assert (root / (name.replace(".", "/") + ".py")).exists(), name
