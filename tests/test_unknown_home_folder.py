"""``~name`` for an account that this host does not have: the shell leaves the word as typed, and the reply is a refusal.

``Path.expanduser`` raises RuntimeError there, which ends a command in a traceback.
"""
from __future__ import annotations

import argparse
import importlib
import os
import pathlib
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import launcher, legacy_init, operator_receipt, setup_probe_script
from dgx_monarch.config import ClusterConfigError, find_config_path, load_cluster_config
from dgx_monarch.studio import __main__ as companion
from dgx_monarch.studio import launch, management_config
from dgx_monarch.studio.contracts import StudioError

TYPED = "~no-such-account/place"


NAMED = f"no account here has the home folder that {TYPED} names"


def _operation_path():
    pytest.importorskip("aiohttp", reason="Studio's operations load its web client")
    from dgx_monarch.studio import operations

    return operations.absolute_path(TYPED)


@pytest.mark.parametrize(("read", "error"), [
    (lambda: find_config_path(TYPED), ClusterConfigError),
    (lambda: launcher._absolute(TYPED), ValueError),
    (lambda: operator_receipt.receipt_destination(TYPED), ValueError),
    (lambda: operator_receipt._state_root(TYPED), ValueError),
    (_operation_path, StudioError),
    (lambda: management_config.absolute(TYPED), StudioError),
], ids=["cluster config", "launcher", "receipt", "receipts folder", "studio operation", "studio config"])
def test_a_typed_path_is_refused_as_what_it_is(read, error):
    with pytest.raises(error, match=r"does not exist|absolute"):
        read()


def test_a_config_named_by_the_environment_is_refused_by_the_loader():
    with pytest.raises((ClusterConfigError, OSError)):
        load_cluster_config(TYPED)


@pytest.mark.parametrize("find", [find_config_path, lambda: launch.find_studio_config(None)[0]], ids=["dgxm", "studio"])
def test_the_file_that_the_environment_names_may_start_with_the_home_folder(tmp_path, monkeypatch, find):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    named = tmp_path / "home" / "named.toml"
    named.parent.mkdir()
    named.write_text("[worker_args]\n")
    monkeypatch.setenv("DGXM_CLUSTER_TOML", "~/named.toml")
    assert find() == named
    named.unlink()
    assert find() is None  # a file that is not there is passed over, as any other place of the search
    monkeypatch.setenv("DGXM_CLUSTER_TOML", TYPED)
    with pytest.raises(ClusterConfigError, match=r"^\$DGXM_CLUSTER_TOML: no account here has the home folder"):
        find()


def test_an_ssh_key_is_refused_by_the_loader_which_names_the_field(tmp_path):
    path = tmp_path / "cluster.toml"
    path.write_text(f'[cluster]\nssh_key = "{TYPED}"\n\n[[hosts]]\nname = "worker"\naddress = "tcp://192.0.2.2:26600"\n')
    with pytest.raises(ClusterConfigError, match=r"cluster\.ssh_key: no account here has the home folder"):
        load_cluster_config(path)
    path.write_text(path.read_text().replace(TYPED, "~/.ssh/id_ed25519"))
    assert load_cluster_config(path).ssh_key == "~/.ssh/id_ed25519"


def test_the_companions_config_gives_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as ended:
        companion.main(["--config", TYPED, "--state-dir", str(tmp_path / "state")])
    assert ended.value.code == 2 and "--config: no account here has the home folder" in capsys.readouterr().err
    assert not (tmp_path / "state").exists()


def test_a_hosts_probe_reports_a_comfyui_folder_of_that_name_as_missing():
    script = setup_probe_script.build_probe_script("python3", TYPED, (), worker_address="tcp://192.0.2.2:26600")
    line, = (line for line in script.splitlines() if line.startswith("root = pathlib.Path("))
    names = {"os": SimpleNamespace(path=os.path, environ={"DGXM_SETUP_COMFY": TYPED}), "pathlib": pathlib}
    exec(line, names)  # noqa: S102 (one line of our own script)
    assert names["root"].is_dir() is False


def test_the_companions_own_parser_gives_a_usage_error(capsys):
    with pytest.raises(SystemExit) as ended:
        companion._absolute(argparse.ArgumentParser(), Path(TYPED), "--state-dir")
    assert ended.value.code == 2 and "--state-dir must be an absolute path" in capsys.readouterr().err


def test_init_writes_no_folder_of_that_name_here(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # One host with its address and GPU count, no second host, the four defaults, the acknowledgement.
    answers = iter(["spark-a", "192.0.2.1", "", "", "", "", "", "", "trusted_fabric"])
    monkeypatch.setattr(legacy_init, "ask", lambda *_args, **_kwargs: next(answers))
    assert legacy_init.run(SimpleNamespace(config=TYPED)) == 2
    assert f"no account here has the home folder that {TYPED} names" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_init_refuses_an_ssh_key_of_that_name_before_it_writes_the_file(tmp_path, monkeypatch, capsys):
    answers = iter(["spark-a", "192.0.2.1", "", "", "", "", "", TYPED, "trusted_fabric"])
    monkeypatch.setattr(legacy_init, "ask", lambda *_args, **_kwargs: next(answers))
    assert legacy_init.run(SimpleNamespace(config=str(tmp_path / "cluster.toml"))) != 0
    assert "cluster.ssh_key: no account here has the home folder" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("tool", "arguments", "sentence"), [
    ("benchmark/run_matrix.py", ["--matrix", TYPED], f"--matrix: {NAMED}"),
    ("benchmark/rdma_return_bench.py", ["--source", TYPED, "--expect-sha", "0" * 40, "--expect-manifest", "0" * 64],
     "--source starts with the home folder of an account that is not here"),
    ("benchmark.sweep.memsample", ["--summary", TYPED], f"--summary: {NAMED}"),
    ("benchmark.sweep.memsample", ["--out", TYPED], f"--out: {NAMED}"),
    ("tools/fp8_paths.py", [TYPED], f"targets: {NAMED}"),
    ("tools/fp8_paths.py", ["--comfy-dir", TYPED, "."], f"--comfy-dir: {NAMED}"),
    ("tools/count_t5_tokens.py", ["--tokenizer", TYPED], f"no tokenizer at {TYPED}; pass --tokenizer"),
    ("tools/campaign_stats.py", ["--check", "--campaign", f"one={TYPED}"], f"--campaign one: {NAMED}"),
], ids=["run_matrix", "rdma_return_bench", "memsample summary", "memsample out", "fp8_paths", "fp8_paths comfy",
        "count_t5_tokens", "campaign_stats"])
def test_a_tool_ends_with_one_sentence_and_code_2(monkeypatch, capsys, tool, arguments, sentence):
    _ends_with(monkeypatch, capsys, tool, arguments, sentence)


@pytest.mark.parametrize(("command", "line"), [
    ("matrix", f'comfy_dir = "{TYPED}"'), ("matrix", f'out_dir = "{TYPED}"'), ("matrix", f'template_dirs = ["{TYPED}"]'),
    ("matrix", f'tokenizer_dir = "{TYPED}"'), ("convert", f'out_dir = "{TYPED}"'), ("run", f'out_dir = "{TYPED}"'),
    ("report", f'out_dir = "{TYPED}"'), ("memsample", f'out_dir = "{TYPED}"'),
], ids=lambda value: value.split(" ")[0])
def test_a_sweep_command_names_the_line_of_its_config(tmp_path, monkeypatch, capsys, command, line):
    config = tmp_path / "sweep.toml"
    config.write_text(line + "\n")
    more = {"run": ["--session", "local"], "report": ["--session", "local"], "memsample": ["--out", str(tmp_path / "rows")]}
    _ends_with(monkeypatch, capsys, f"benchmark.sweep.{command}", ["--config", str(config), *more.get(command, [])],
               f"{config}: {line.split(' ')[0]}: {NAMED}")


def _ends_with(monkeypatch, capsys, tool, arguments, sentence):
    """Run a script by its path or a sweep command by its module; it ends with code 2 and ``sentence`` last."""
    monkeypatch.setattr(sys, "argv", [tool, *arguments])
    root = str(Path(__file__).resolve().parents[1])
    monkeypatch.setattr(sys, "path", [root, *sys.path])
    with pytest.raises(SystemExit) as ended:
        if tool.endswith(".py"):
            runpy.run_path(os.path.join(root, tool), run_name="__main__")
        importlib.import_module(tool).main(arguments)
    assert ended.value.code == 2
    assert sentence in capsys.readouterr().err.splitlines()[-1]
