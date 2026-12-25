"""The sample-path and attention tests pass where the sageattention package is not installed.

A CI runner has no ``sageattention``; a development box often has it. A test that passed only
because the package imported (a check reading a refusal an earlier test left behind) went red
in CI alone. This runs a representative set of those tests in a child pytest with the package
made unimportable (``sys.modules[name] = None``: ``import`` raises and ``find_spec`` answers
None, before yunchang computes HAS_SAGE_ATTENTION), so a box with the package catches it too.
Where the package is already absent the child repeats what the parent ran.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# The sample path's kernel switch, its readiness and cancel rules, the Wan ring treatment and the
# kernel capability table; the two-rank gloo cases are left to the parent run.
FILES = ("tests/test_wan_ring_attention.py", "tests/test_attention_capability.py",
         "tests/test_rank_readiness.py", "tests/test_sol_attention.py")
_CHILD = """
import sys
for name in ("sageattention", "sageattention.core"):
    sys.modules[name] = None
import pytest
sys.exit(pytest.main(sys.argv[1:]))
"""


def test_the_sample_path_tests_pass_with_the_sage_package_unimportable(tmp_path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO / "src"),
                                                                        os.environ.get("PYTHONPATH")))),
           "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, "-q", "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'child'}",
         "-k", "not two_real", *FILES],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    tail = done.stdout[-3000:] + done.stderr[-1500:]
    assert done.returncode == 0, tail
    assert " passed" in done.stdout and " failed" not in done.stdout, tail
