"""ComfyUI and the Workers on two builds of dgx-monarch: said once an attach, and never refused for that.

A ``git pull`` in ComfyUI's checkout moves the driver, and with it the Worker of
its own box unless a verified update put that one in a release slot; on plain
source directories a pull and ``dgxm restart`` under a running ComfyUI move
every Worker without the driver.
The digest compared must be equal wherever one commit is installed, so the last
tests put a clean checkout into each kind of release slot and into a plain
source directory with the real packaging code, in a temporary folder.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch import box_names, first_render, mesh_builds
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.log import get_logger
from dgx_monarch.runtime_provenance import dgx_source_manifest_sha256
from topology_transition_helpers import _acks, _Future, _handle, _Workers, _WorkerSlice

REPO = Path(__file__).resolve().parents[1]
OURS, THEIRS, THIRD = "a" * 16, "b" * 16, "c" * 16
MISSING = object()


@pytest.fixture
def told(monkeypatch):
    """What reaches the log (level, text) and the browser, with this driver on build ``OURS``."""
    monkeypatch.setattr(mesh_builds, "source_digest", lambda: OURS)
    seen = SimpleNamespace(log=[], browser=[])
    handler = logging.Handler()
    handler.emit = lambda record: seen.log.append((record.levelno, record.getMessage()))
    logger = get_logger("dgx_monarch.first_render")
    logger.addHandler(handler)
    server = types.ModuleType("server")
    server.PromptServer = SimpleNamespace(instance=SimpleNamespace(
        send_sync=lambda event, data: seen.browser.append((event, data))))
    monkeypatch.setitem(sys.modules, "server", server)
    yield seen
    logger.removeHandler(handler)


class _TwoBoxes(_Workers):
    """The shared stand-in, whose two ranks may sit on two boxes."""

    def slice(self, *, gpus, hosts=0):
        return _WorkerSlice(self.setup_endpoints[hosts + gpus])


def _attach(*digests, hosts=("localhost", "192.0.2.2"), world=2):
    """An attached mesh whose Workers answer a setup with these digests, and the topology to set up."""
    replies = [{"rank": rank if world > 1 else 0, "world": world, "host": f"node{rank}",
                **({} if digest is MISSING else {"source": digest})} for rank, digest in enumerate(digests)]
    workers = _TwoBoxes([_Future(_acks()) for _ in range(4)], [_Future(reply) for reply in replies])
    if hosts:
        workers.extent = SimpleNamespace(labels=("hosts", "gpus"))
    handle, old, new = _handle(workers)
    handle.gpus_per_host, handle.n_hosts = (1, 2) if hosts else (2, 1)
    handle.owns_hosts = bool(hosts)
    handle.config.hosts = tuple(HostConfig(name=name, address="") for name in hosts)
    return handle, old, new


def test_a_setup_says_once_an_attach_that_the_workers_run_another_build(told):
    handle, old, new = _attach(THEIRS, THEIRS)
    handle.ensure_setup(new, "TORCH_FLASH")
    assert handle.setup_key is not None, "a warning, not a refusal"
    (level, text), = told.log
    assert level == logging.WARNING
    assert text == (
        f"ComfyUI and the Workers run different builds of dgx-monarch: ComfyUI runs build {OURS}, and the Workers "
        f"run build {THEIRS} on the head and the sibling. Results are not tested in this state. If the "
        "update came first, restart ComfyUI. Otherwise finish or stop every other render on these Workers, then run "
        "`dgxm update` (docs/TROUBLESHOOTING.md #8).")
    (event, data), = told.browser
    assert event == first_render.EVENT_NAME and data["message"] == text
    assert data["severity"] == "warn" and data["toast"] is True and data["summary"] == "DGX Monarch: two builds"

    handle.ensure_setup(old, "TORCH_FLASH")  # another topology on the same attach
    assert len(told.log) == len(told.browser) == 1
    again, _old, new = _attach(THEIRS, THEIRS)
    again.ensure_setup(new, "TORCH_FLASH")
    assert len(told.log) == len(told.browser) == 2, "a new attach says it again"


@pytest.mark.parametrize("digests, own", [
    ((OURS, OURS), OURS), ((THEIRS, THEIRS), None), ((None, None), OURS), (("", ""), OURS),
    ((MISSING, MISSING), OURS), ((OURS, None), OURS),
], ids=["one build", "driver unread", "Workers unread", "Workers empty", "no field", "one Worker unread"])
def test_one_build_or_a_missing_digest_makes_no_claim(told, monkeypatch, digests, own):
    monkeypatch.setattr(mesh_builds, "source_digest", lambda: own)
    handle, _old, new = _attach(*digests)
    handle.ensure_setup(new, "TORCH_FLASH")
    assert handle.setup_key is not None and told.log == told.browser == []


def test_the_boxes_that_differ_are_named(told):
    handle, _old, new = _attach(OURS, THEIRS)
    handle.ensure_setup(new, "TORCH_FLASH")
    assert f"the Workers run build {THEIRS} on the sibling. " in told.log[0][1]
    handle, _old, new = _attach(THEIRS, THIRD)
    handle.ensure_setup(new, "TORCH_FLASH")
    assert f"run build {THEIRS} on the head, and build {THIRD} on the sibling. " in told.log[1][1]


@pytest.mark.parametrize("digests, world, refused", [
    ((OURS, THEIRS), 2, True), ((THEIRS, THEIRS), 2, False), ((OURS, THEIRS), 1, False),
], ids=["the head's Worker moved too", "ComfyUI alone moved", "a Fleet"])
def test_a_pull_is_refused_only_where_the_workers_differ_from_each_other(told, digests, world, refused):
    """What TROUBLESHOOTING #8 says of a pull: the warning, and beside it the older check of the Workers."""
    handle, _old, new = _attach(*digests, world=world)
    handle.ensure_setup(new, "TORCH_FLASH", fleet=world == 1)
    assert len(told.log) == 1
    if refused:
        with pytest.raises(mesh_builds.FleetTwoBuildsError):
            mesh_builds.refuse_two_builds(handle)
    else:
        mesh_builds.refuse_two_builds(handle)


def test_a_local_mesh_asks_only_for_a_restart_of_comfyui(told):
    """Its Workers start from the driver's own checkout, so `dgxm update` would change nothing."""
    handle, _old, new = _attach(THEIRS, THEIRS, hosts=())
    handle.ensure_setup(new, "TORCH_FLASH")
    text = told.log[0][1]
    assert f"run build {THEIRS} on this box. " in text and "dgxm update" not in text
    assert "Restart ComfyUI: its checkout changed after it started" in text


def test_a_fleet_is_compared_too(told):
    """Its Workers share no collective, so nothing refuses them; the driver still differs."""
    handle, _old, new = _attach(THEIRS, THEIRS, world=1)
    handle.ensure_setup(new, "TORCH_FLASH", fleet=True)
    assert len(told.log) == len(told.browser) == 1


def test_a_fault_in_the_comparison_leaves_the_setup_ready(told, monkeypatch):
    def fail(*_args):
        raise OSError("no such name")

    monkeypatch.setattr(box_names, "fleet_boxes", fail)
    handle, _old, new = _attach(THEIRS, THEIRS)
    handle.ensure_setup(new, "TORCH_FLASH")
    assert handle.setup_key is not None and handle.setup_cleanup_state is None


# One commit, one digest, however it is installed.

@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    """The files git tracks, as a fresh clone has them, with this tree's edits."""
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("needs a git checkout")
    listed = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "-z", "--", "src", "__init__.py", "pyproject.toml", "MANIFEST.in",
         "README.md", "LICENSE", "LICENSE-NOTES.md", "NOTICE", "THIRD-PARTY-NOTICES.txt"],
        capture_output=True, text=True, check=True, timeout=60).stdout
    root = tmp_path_factory.mktemp("clean") / "dgx-monarch"
    for name in filter(None, listed.split("\0")):
        if (REPO / name).is_file():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, target)
    for path in (root, *root.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    return root


def _digest(package: Path) -> str:
    return dgx_source_manifest_sha256(package)


def test_a_verified_updates_release_slot_has_its_checkouts_digest(checkout, tmp_path):
    """The updater's own pip staging, offline: the pinned torchmonarch is left out, the package is built."""
    from dgx_monarch.cli.update_release import ReleaseManager

    def run(argv, **kwargs):
        if argv[-1].startswith("torchmonarch=="):
            return subprocess.CompletedProcess(argv, 0, "", "")
        at = argv.index("--no-deps")
        result = subprocess.run([*argv[:at], "--no-build-isolation", "--no-index", *argv[at:]], **kwargs)
        assert result.returncode == 0, result.stderr[-2000:]
        return result

    source = tmp_path / "checkout"
    shutil.copytree(checkout, source)  # pip leaves its build folder in the tree it builds
    site = tmp_path / "site"
    site.mkdir()
    ReleaseManager(SimpleNamespace(hosts=()), command_runner=run, state_root=tmp_path / "state")._pip_stage(
        site, source, "0")
    assert _digest(site / "dgx_monarch") == _digest(checkout / "src" / "dgx_monarch")


@pytest.fixture
def worker_box(tmp_path):
    """Another box's folder, and a runner that carries out an rsync to that box on this one."""
    if shutil.which("rsync") is None:
        pytest.skip("needs rsync")
    target = tmp_path / "worker"
    target.mkdir()

    def run(argv, **kwargs):
        for flag in ("-e", "--rsync-path"):
            at = argv.index(flag)
            argv = [*argv[:at], *argv[at + 2:]]
        assert argv[0] == "rsync" and ":~/" in argv[-1]
        result = subprocess.run([*argv[:-1], f"{target}/"], **kwargs)
        assert result.returncode == 0, result.stderr[-2000:]
        return result

    return SimpleNamespace(path=target, run=run)


def _used(checkout, root) -> Path:
    """The checkout's ``src`` as a driver that has run leaves it, with its bytecode cache."""
    shutil.copytree(checkout / "src", root)
    cache = root / "dgx_monarch" / "__pycache__"
    cache.mkdir()
    (cache / "mesh.cpython-312.pyc").write_bytes(b"cache")
    return root


def _guided(source: Path, run=None):
    from dgx_monarch.cli import setup_services_platform as platform

    config = ClusterConfig(hosts=(HostConfig("192.0.2.1", "tcp://192.0.2.1:26600"),
                                  HostConfig("192.0.2.2", "tcp://192.0.2.2:26600")),
                           python_bin=sys.executable, transport_security="trusted_fabric")
    package = (source / "dgx_monarch").resolve()
    request = platform.SetupServiceRequest(config, package, dgx_source_manifest_sha256(package), True, False)
    return config, platform.SystemSetupServiceOps(
        request, command_runner=run, local_detector=lambda host: host.name == "192.0.2.1",
        token_factory=lambda: "s-" + "0" * 16)


def test_a_guided_setups_release_slot_has_its_checkouts_digest(checkout, tmp_path, worker_box):
    """Guided setup's own rsync into another box's slot, run here without its remote end."""
    source = _used(checkout, tmp_path / "src")
    config, ops = _guided(source, worker_box.run)
    ops._copy(config.hosts[1], 2)
    assert not (worker_box.path / "__pycache__").exists()
    assert _digest(worker_box.path) == _digest(source / "dgx_monarch") == _digest(checkout / "src" / "dgx_monarch")


def test_a_plain_source_directory_has_its_checkouts_digest(checkout, tmp_path, monkeypatch, worker_box):
    """`dgxm restart`, which `dgxm update` runs, sends the package with this rsync, here without its remote end."""
    from dgx_monarch.cli import lifecycle

    source = _used(checkout, tmp_path / "src")
    for name, value in (("_is_local", lambda _host: False), ("_pkg_src_dir", lambda: source),
                        ("prepare_source_sync", lambda *_a: (True, True))):
        monkeypatch.setattr(lifecycle, name, value)
    monkeypatch.setattr(lifecycle, "subprocess", SimpleNamespace(
        run=worker_box.run, TimeoutExpired=subprocess.TimeoutExpired))
    host = HostConfig(name="192.0.2.2", address="")
    assert lifecycle.sync_package(ClusterConfig(hosts=(host,)), host) is True
    sent = worker_box.path / "dgx_monarch"
    assert not (sent / "__pycache__").exists()
    assert _digest(sent) == _digest(source / "dgx_monarch") == _digest(checkout / "src" / "dgx_monarch")


def test_only_a_verified_update_takes_the_heads_worker_off_the_checkout(tmp_path):
    """Why a pull alone moves the head's Worker with ComfyUI: its unit names the checkout's own source."""
    from dgx_monarch.cli.lifecycle_systemd import package_src_dir, systemd_worker_unit

    (tmp_path / "src" / "dgx_monarch").mkdir(parents=True)
    (tmp_path / "src" / "dgx_monarch" / "__init__.py").write_text("")
    config, ops = _guided(tmp_path / "src")
    head = config.hosts[0]
    assert f"PYTHONPATH={(tmp_path / 'src').resolve()}\"" in ops._unit(head, 1)
    assert f"PYTHONPATH={package_src_dir()}\"" in systemd_worker_unit(config, head, local=True)
    updated = systemd_worker_unit(config, head, managed_source=True, update_token="u-" + "0" * 12 + "-" + "0" * 16)
    assert "PYTHONPATH=%h/.local/share/dgx-monarch/src" in updated and str(package_src_dir()) not in updated


_PULLED = """
import importlib.util, sys
from pathlib import Path

root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("pack", root / "__init__.py", submodule_search_locations=[str(root)])
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)
from dgx_monarch import mesh_builds
from dgx_monarch.runtime_provenance import cached_dgx_source_manifest_sha256, dgx_source_manifest_sha256
started = dgx_source_manifest_sha256()[:16]
with open(root / "src" / "dgx_monarch" / "refusal.py", "a") as source:
    source.write("# a later commit\\n")
pulled = dgx_source_manifest_sha256()[:16]
gate = cached_dgx_source_manifest_sha256()[:16]  # what a Gate compares with the Workers' (gate_provenance)
print("READ", started != pulled, mesh_builds.source_digest() == started, gate == started)
"""


def test_a_checkout_pulled_under_a_running_comfyui_does_not_read_as_the_code_it_runs(checkout, tmp_path):
    """The driver's digest is read as ComfyUI loads the pack, not at the first attach or the first Gate."""
    import os

    root = tmp_path / "dgx-monarch"
    shutil.copytree(checkout, root)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HOME=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", _PULLED, str(root)], capture_output=True, text=True,
                            timeout=240, env=env, cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "READ True True True"
