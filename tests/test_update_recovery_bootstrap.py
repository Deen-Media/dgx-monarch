from __future__ import annotations

import hashlib
import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from dgx_monarch.cli import update_bootstrap as bootstrap
from dgx_monarch.cli import update_inspect
from dgx_monarch.config import ClusterConfig
from dgx_monarch.runtime_provenance import dgx_source_manifest_sha256


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def commit(path, *options):
    git(path, "add", "-A")
    git(path, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-m", "fixture", *options)
    return git(path, "rev-parse", "HEAD")


@pytest.fixture
def checkouts(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    git(original, "init", "-b", "main")
    source = original / "src/dgx_monarch"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("VALUE = 1\n")
    (original / ".gitignore").write_text("ignored.py\n__pycache__/\n")
    old = commit(original)
    git(original, "remote", "add", "origin", "https://example.test/repository.git")
    controller = tmp_path / "controller"
    subprocess.run(["git", "clone", str(original), str(controller)], check=True, capture_output=True)
    git(controller, "remote", "set-url", "origin", "https://example.test/repository.git")
    (controller / "src/dgx_monarch/__init__.py").write_text("VALUE = 2\n")
    new = commit(controller)
    monkeypatch.setattr(bootstrap, "_verify_loaded_controller", lambda path: None)
    monkeypatch.setattr(update_inspect, "inspect_checkout", lambda path, sha: (
        SimpleNamespace(source_manifest=dgx_source_manifest_sha256(path / "src/dgx_monarch")), ()))
    return original, controller, old, new


def binding(checkouts):
    original, controller, _, target = checkouts
    return bootstrap._recovery_binding(original, controller, target, controller / "src/dgx_monarch")


def request_for(checkouts, tmp_path):
    original, _, _, target = checkouts
    config = tmp_path / "cluster.toml"
    config.write_text("")
    return {"repo": str(original), "repo_identity": [original.stat().st_dev, original.stat().st_ino],
            "config": str(config), "config_sha256": hashlib.sha256(b"").hexdigest(),
            "target_ref": target, "assume_yes": False, "driver_host": None,
            "receipt_path": str(tmp_path / "receipt.json"), "recovery": binding(checkouts)}


def test_a_git_that_does_not_end_refuses_the_recovery(checkouts, tmp_path, monkeypatch, capsys):
    from dgx_monarch.config import ClusterConfig

    original, controller, _old, target = checkouts
    config = tmp_path / "cluster.toml"
    config.write_text("")
    monkeypatch.setattr(bootstrap, "load_cluster_config", lambda path: ClusterConfig(source=str(path)))
    monkeypatch.setattr(bootstrap, "__file__", str(controller / "src/dgx_monarch/cli/update_bootstrap.py"))

    def slow(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(bootstrap.subprocess, "run", slow)
    assert bootstrap.launch_verified_update(
        ClusterConfig(source=str(config)), repo=original, target_ref=target, assume_yes=False, driver_host=None,
        receipt_path=None, controller_repository=controller) == 2
    assert "verified update bootstrap refused: git status did not end within 30 s" in capsys.readouterr().err


def test_recovery_binds_distinct_original_and_controller_source(checkouts):
    proof = binding(checkouts)
    assert proof["original_head"] == checkouts[2]
    assert proof["controller_commit"] == checkouts[3]
    assert proof["original_source_manifest"] != proof["controller_source_manifest"]


@pytest.mark.parametrize(("change", "message"), [
    ("origin", "controller origin differs"), ("target", "full 40-character commit"),
    ("dirty-controller", "must be clean"), ("dirty-original", "must be clean"), ("hidden", "hides tracked changes"),
    # The original gained a commit of its own, so the target no longer descends from it.
    ("diverged", "Git inspection failed"),
])
def test_recovery_refuses_unreviewed_checkout_identity(checkouts, change, message):
    original, controller, _, target = checkouts
    if change == "origin":
        git(controller, "remote", "set-url", "origin", "https://example.test/other.git")
    elif change == "target":
        target = "main"
    elif change == "hidden":
        git(controller, "update-index", "--assume-unchanged", "src/dgx_monarch/__init__.py")
    elif change == "diverged":
        commit(original, "--allow-empty")
        git(controller, "fetch", str(original), "main")  # the controller holds that commit, beside its own
    else:
        root = controller if change == "dirty-controller" else original
        (root / "src/dgx_monarch/__init__.py").write_text("CHANGED = True\n")
    with pytest.raises(ValueError, match=message):
        bootstrap._recovery_binding(original, controller, target, controller / "src/dgx_monarch")


@pytest.mark.parametrize(("change", "message"), [
    ("head", "commit changed"), ("source", "source changed"), ("origin", "origin changed"),
    ("inode", "identity changed"), ("config", "configuration changed"), ("target", "target binding changed"),
    ("controller-manifest", "target binding changed"),
])
def test_bound_original_refuses_drift(checkouts, tmp_path, change, message):
    original, _, _, _ = checkouts
    request = request_for(checkouts, tmp_path)
    source = request["recovery"]["controller_source_manifest"]
    if change == "head":
        commit(original, "--allow-empty")  # another commit of the same source
    elif change == "source":
        (original / "src/dgx_monarch/__init__.py").write_text("FOREIGN = True\n")
    elif change == "origin":
        git(original, "remote", "set-url", "origin", "https://example.test/other.git")
    elif change == "inode":
        request["repo_identity"][1] += 1
    elif change == "config":
        Path(request["config"]).write_text("# modified\n")
    elif change == "target":
        request["target_ref"] = "f" * 40
    else:
        source = "f" * 64
    with pytest.raises(ValueError, match=message):
        bootstrap._check_recovery_original(original, request, source)


@pytest.mark.parametrize("inspection", [False, True])
def test_child_uses_existing_serialized_flow_and_rechecks_inside_lock(checkouts, tmp_path, monkeypatch, inspection):
    from dgx_monarch.cli import update_command, update_entrypoint

    original = checkouts[0]
    request = request_for(checkouts, tmp_path)
    request["privileged_process_inspection"] = inspection
    monkeypatch.setattr(bootstrap, "load_cluster_config", lambda path: ClusterConfig(source=str(path)))
    monkeypatch.setattr(bootstrap.signal, "signal", Mock())
    monkeypatch.setattr(bootstrap, "make_output_optional", Mock())  # it replaces this process's streams for good
    calls = []
    class Ops:
        def __init__(self, repo, config, driver_host=None, privileged_process_inspection=False):
            assert privileged_process_inspection is inspection
            calls.append(("ops", repo))
        def resolve_target(self, target):
            calls.append(("resolve", target))
            return target
    monkeypatch.setattr(update_command, "SystemUpdateOps", Ops)
    def serialized(**kwargs):
        calls.append(("serialized", kwargs["repo"], kwargs["receipt_path"]))
        target = kwargs["ops"].resolve_target(kwargs["request"].target_ref)
        assert target == checkouts[3]
        (original / "src/dgx_monarch/__init__.py").write_text("DRIFT = True\n")
        with pytest.raises(ValueError, match="source changed"):
            kwargs["ops"].resolve_target(target)
        return 0
    monkeypatch.setattr(update_entrypoint, "run_serialized_update", serialized)
    root = tmp_path / "snapshot"
    root.mkdir()
    assert bootstrap._child(root, {"source_manifest": request["recovery"]["controller_source_manifest"], "request": request}) == 0
    assert calls[0] == ("ops", original)
    assert calls[1] == ("serialized", original, request["receipt_path"])
    assert len([call for call in calls if call[0] == "resolve"]) == 1
    assert (root / "settled.json").exists()


def tool_module():
    path = Path(__file__).resolve().parents[1] / "tools/update_from_checkout.py"
    spec = importlib.util.spec_from_file_location("recovery_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tool_rejects_ignored_source_shadow_before_import(checkouts):
    _, controller, _, target = checkouts
    tool = tool_module()
    assert tool.reviewed_source(controller, target) == target
    (controller / "src/dgx_monarch/ignored.py").write_text("raise SystemExit(99)\n")
    assert not git(controller, "status", "--porcelain")
    with pytest.raises(ValueError, match="differs"):
        tool.reviewed_source(controller, target)


def test_the_check_of_the_controller_leaves_its_index_alone(checkouts):
    _, controller, _, target = checkouts
    index = controller / ".git/index"
    for path in (controller / "src/dgx_monarch").rglob("*.py"):
        os.utime(path, ns=(1, 1))  # same bytes, another time: a plain status would write the index again
    before = index.stat()
    assert tool_module().reviewed_source(controller, target) == target
    after = index.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_loaded_foreign_controller_module_is_refused(tmp_path, monkeypatch):
    package = Path(bootstrap.__file__).resolve().parents[1]
    module = ModuleType("dgx_monarch.foreign_recovery")
    module.__file__ = str(tmp_path / "foreign.py")
    (tmp_path / "foreign.py").write_text("")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(ValueError, match="another source"):
        bootstrap._verify_loaded_controller(package)


def _controller(tmp_path, inspection=False, ending="return 0"):
    controller = tmp_path / "reviewed"
    package = controller / "src/dgx_monarch"
    (package / "cli").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "cli/__init__.py").write_text("")
    (package / "cli/update_cancellation.py").write_bytes(Path(bootstrap.__file__).with_name("update_cancellation.py").read_bytes())
    (package / "config.py").write_text(
        "import tomllib\n"
        "def load_cluster_config(path):\n"
        "    if path.read_text() == 'wrong':\n"
        "        raise ValueError('cluster.toml: no hosts')\n"
        "    return path\n")
    (package / "config_schema.py").write_bytes((Path(bootstrap.__file__).parents[1] / "config_schema.py").read_bytes())
    (package / "cli/update_bootstrap.py").write_text(
        "def launch_verified_update(config, **kwargs):\n"
        "    assert kwargs['assume_yes'] is False\n"
        f"    assert kwargs['privileged_process_inspection'] is {inspection!r}\n"
        "    assert kwargs['controller_repository'].name == 'reviewed'\n"
        "    assert kwargs['repo'].name == 'original'\n"
        "    print('MOCK_RECOVERY_DISPATCH')\n"
        f"    {ending}\n"
    )
    (controller / "tools").mkdir()
    original_tool = Path(__file__).resolve().parents[1] / "tools/update_from_checkout.py"
    tool = controller / "tools/update_from_checkout.py"
    tool.write_bytes(original_tool.read_bytes())
    (controller / ".gitignore").write_text("src/tomllib.py\n__pycache__/\n")
    git(controller, "init", "-b", "main")
    return controller, tool, commit(controller)


@pytest.mark.parametrize(("text", "said"), [
    (None, "No such file"), ("wrong", "cluster.toml: no hosts"), ("itself", "loop"), ("~no-such-account/cluster.toml", "home folder")])
def test_a_config_that_cannot_be_used_is_refused_in_one_line(tmp_path, text, said):
    _, tool, target = _controller(tmp_path)
    config = tmp_path / "cluster.toml"
    if text == "itself":
        config.symlink_to(config.name)
    elif text is not None and text.startswith("~"):
        config = Path(text)
    elif text is not None:
        config.write_text(text)
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(tool), "--repo", str(tmp_path / "original"), "--config", str(config),
         "--target", target], capture_output=True, text=True, timeout=30)
    assert result.returncode == 2, result.stderr
    assert "--config cannot be used, and nothing was changed" in result.stderr and said in result.stderr
    assert "Traceback" not in result.stderr and "MOCK_RECOVERY_DISPATCH" not in result.stdout


@pytest.mark.parametrize("when", ["nothing is loaded", "nothing is said", "the update said its end"])
def test_an_interrupted_recovery_ends_as_dgxm_update_does(tmp_path, monkeypatch, capsys, when):
    """No stack, by the interrupt, and with dgxm's own general line where the update has not said its end."""
    from dgx_monarch.cli import main as cli

    said = when == "the update said its end"
    ending = "raise KeyboardInterrupt" if when == "nothing is loaded" else (
        "from dgx_monarch.cli.update_cancellation import mark_end_said; error = KeyboardInterrupt(); "
        f"{said} and mark_end_said(error); raise error")
    _, tool, target = _controller(tmp_path, ending=ending)
    config = tmp_path / "cluster.toml"
    config.write_text("")
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(tool), "--repo", str(tmp_path / "original"), "--config", str(config),
         "--target", target], capture_output=True, text=True, timeout=30)

    def interrupted(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_update", interrupted)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["update"])
    general = capsys.readouterr().err
    assert general.startswith("\ninterrupted before it finished; ")
    assert (result.returncode, result.stdout) == (-signal.SIGINT, "MOCK_RECOVERY_DISPATCH\n")
    assert result.stderr == ("" if said else general)


@pytest.mark.parametrize("inspection", [False, True])
def test_isolated_tool_loads_only_reviewed_package_without_source_sibling_shadow(tmp_path, inspection):
    controller, tool, target = _controller(tmp_path, inspection)
    marker = tmp_path / "shadow-executed"
    (controller / "src/tomllib.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError('shadow')\n")
    config = tmp_path / "cluster.toml"
    config.write_text("")
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(tool), "--repo", str(tmp_path / "original"),
         "--config", str(config), "--target", target,
         *(["--privileged-process-inspection"] if inspection else [])], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "MOCK_RECOVERY_DISPATCH"
    assert not marker.exists()
