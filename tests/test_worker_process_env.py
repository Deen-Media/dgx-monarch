"""Credential containment at the worker-loop process boundary."""
from __future__ import annotations

import builtins
import os
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import worker_loop, worker_process_env

_SHORT_ROOT = worker_process_env._FALLBACK_RUNTIME_ROOT


@pytest.fixture
def short_tmp_path():
    # pytest's descriptive tmp_path itself can exceed the Unix socket budget.
    with tempfile.TemporaryDirectory(dir=_SHORT_ROOT, prefix="dgxm-") as path:
        yield Path(path)


@pytest.fixture(autouse=True)
def _the_fallback_folder_is_the_tests_own(monkeypatch):
    """A HOME under pytest's long tmp_path sends the runtime to the fallback, the folder a real Worker uses."""
    with tempfile.TemporaryDirectory(dir=_SHORT_ROOT, prefix="dgxm-") as path:
        monkeypatch.setattr(worker_process_env, "_FALLBACK_RUNTIME_ROOT", Path(path))
        yield


def test_worker_environment_preserves_reviewed_runtime_and_compute_names():
    environment = {
        "HOME": "/home/worker",
        "USER": "worker",
        "PATH": "/usr/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TMPDIR": "/private/tmp",
        "DGXM_RDMA_MIN_BYTES": "8388608",
        "DGXM_RDMA_QP_SPLIT": "2",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_MODULE_LOADING": "LAZY",
        "CUDA_CACHE_MAXSIZE": "4294967296",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "XDIT_LOGGING_LEVEL": "WARN",
        "OMP_NUM_THREADS": "16",
        "MIMALLOC_PURGE_DELAY": "0",
    }

    assert worker_process_env.filter_worker_environment(environment) == 0
    assert set(environment) == {
        "HOME", "USER", "PATH", "LANG", "LC_ALL", "TMPDIR",
        "DGXM_RDMA_MIN_BYTES", "DGXM_RDMA_QP_SPLIT",
        "CUDA_DEVICE_ORDER", "CUDA_MODULE_LOADING", "CUDA_CACHE_MAXSIZE",
        "PYTORCH_CUDA_ALLOC_CONF",
        "XDIT_LOGGING_LEVEL", "OMP_NUM_THREADS", "MIMALLOC_PURGE_DELAY",
    }


@pytest.mark.parametrize("name", [
    "OPENAI_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "GITHUB_TOKEN",
    "SSH_AUTH_SOCK",
    "HTTP_PROXY",
    "RUST_LOG",
    "DGXM_SSH_KEY",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "UCX_NET_DEVICES",
    "CUDA_API_KEY",
    "NVIDIA_NGC_APIKEY",
    "GLOO_NGCAPIKEY",
    "NCCL_CLIENT_SECRET",
    "NCCL_CLIENTSECRET",
    "UCX_PSK",
    "UCX_CLUSTERPSK",
    "TORCH_AUTH_TOKEN",
    "TRITON_SESSION",
    "TRITON_CACHE_DIR",
    "TORCH_LOGS",
    "IBV_FORK_SAFE",
    "MLX5_SHUT_UP_BF",
    "NCCL_NET_PLUGIN",
    "NCCL_DEBUG_FILE",
    "UCX_LOG_FILE",
    "GLOO_MODULE_DIR",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "TRITON_PTXAS_PATH",
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDACXX",
    "HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT",
    "MONARCH_HOME",
    "PYTHONSTARTUP",
    "NCCL_PROTO",
    "NCCL_P2P_DISABLE",
    "NCCL_LAUNCH_ORDER_IMPLICIT",
    "lowercase_name",
])
def test_worker_environment_rejects_secrets_unrecognized_and_injection_names(name: str):
    assert not worker_process_env.worker_environment_key_allowed(name)


@pytest.mark.parametrize("name", [
    "UCX_CONFIG_DIR", "UCX_MODULE_DIR", "UCX_LOG_FILE", "UCX_STATS_DEST", "UCX_GDB_COMMAND",
    "NCCL_IBVERBS_LIB", "NCCL_NET_PLUGIN", "NCCL_CONF_FILE", "NCCL_TOPO_FILE", "NCCL_PROTO",
])
def test_neither_the_shell_nor_cluster_toml_hands_a_worker_a_path_or_a_program(name: str):
    """The service's environment and a [fabric] table are two ways to the same libraries."""
    from dgx_monarch.config_schema import ClusterConfigError, validate_fabric_env

    assert not worker_process_env.worker_environment_key_allowed(name)
    with pytest.raises(ClusterConfigError, match=r"not permitted|must remain unset"):
        validate_fabric_env({name: "x"}, "fabric_env")


def test_the_scale_trace_set_on_one_host_reaches_its_actors_and_the_off_switch_does_not(monkeypatch, short_tmp_path):
    from dgx_monarch.adapters import shared_scale_switch as switch

    package = Path(worker_process_env.__file__).resolve().parents[1]
    environment = {"HOME": str(short_tmp_path), switch.LOG_ENV: "1", switch.ENABLE_ENV: "0"}
    monkeypatch.setattr(os, "umask", lambda mask: mask)
    worker_process_env.prepare_worker_process_environment(package.parent, environment)
    assert environment[switch.LOG_ENV] == "1" and switch.ENABLE_ENV not in environment
    monkeypatch.setattr(os, "environ", environment)
    switch.env_from_worker_args({}, {})  # an apply that names neither key leaves the trace on
    assert environment[switch.LOG_ENV] == "1" and environment[switch.ENABLE_ENV] == "1"


def test_filter_does_not_read_rejected_values():
    class KeyOnlyEnvironment(dict[str, str]):
        def __getitem__(self, name: str) -> str:
            if name == "UNRELATED_SERVICE_VALUE":
                raise AssertionError("rejected environment value was read")
            return super().__getitem__(name)

    environment = KeyOnlyEnvironment({
        "PATH": "/usr/bin",
        "UNRELATED_SERVICE_VALUE": "opaque-placeholder",
    })
    assert worker_process_env.filter_worker_environment(environment) == 1
    assert environment == {"PATH": "/usr/bin"}


def test_secure_runtime_uses_private_xdg_child(short_tmp_path: Path):
    tmp_path = short_tmp_path
    tmp_path.chmod(0o700)
    environment = {"HOME": str(tmp_path / "home"), "XDG_RUNTIME_DIR": str(tmp_path)}

    runtime = worker_process_env.secure_worker_runtime(environment)

    assert runtime == tmp_path / "dgx-monarch"
    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
    assert environment["XDG_RUNTIME_DIR"] == str(runtime)
    assert {environment[name] for name in ("TMPDIR", "TMP", "TEMP")} == {str(runtime)}


def test_secure_runtime_rejects_public_xdg_and_falls_back_under_home(short_tmp_path: Path):
    tmp_path = short_tmp_path
    public = tmp_path / "public-runtime"
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    environment = {"HOME": str(home), "XDG_RUNTIME_DIR": str(public)}

    runtime = worker_process_env.secure_worker_runtime(environment)

    assert runtime == home / ".local" / "state" / "dgx-monarch" / "runtime"
    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
    assert environment["TMPDIR"] == str(runtime)


def test_a_link_put_in_place_of_a_parent_it_made_is_refused(monkeypatch, short_tmp_path: Path):
    """Each missing parent is made, then opened without following a link: a swap is caught."""
    home = short_tmp_path / "home"
    home.mkdir()
    outside = short_tmp_path / "outside"
    outside.mkdir()
    real_mkdir = os.mkdir

    def swapped(path, *args, **kwargs):
        real_mkdir(path, *args, **kwargs)
        if Path(path).name == "state":
            os.rmdir(path)
            os.symlink(outside, path)

    monkeypatch.setattr(worker_process_env.os, "mkdir", swapped)
    with pytest.raises(OSError):
        worker_process_env._private_directory(
            home / ".local" / "state" / "dgx-monarch" / "runtime", create_parents=True)
    assert not any(outside.iterdir())


def test_secure_runtime_refuses_symlink_at_final_path(short_tmp_path: Path):
    tmp_path = short_tmp_path
    tmp_path.chmod(0o700)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "dgx-monarch").symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeError, match="owned directory"):
        worker_process_env.secure_worker_runtime({"XDG_RUNTIME_DIR": str(tmp_path)})


@pytest.mark.parametrize("source", ["home", "xdg", "unicode"])
def test_long_runtime_uses_private_short_fallback_with_room_for_actor_socket(
    monkeypatch, short_tmp_path: Path, source: str,
):
    fallback_root = short_tmp_path / "fallback"
    fallback_root.mkdir()
    monkeypatch.setattr(worker_process_env, "_FALLBACK_RUNTIME_ROOT", fallback_root)
    home = short_tmp_path / ("é" * 10 if source == "unicode" else "h" * 80)
    home.mkdir(mode=0o700)
    candidate = home / ".local" / "state" / "dgx-monarch" / "runtime"
    if source == "unicode":
        assert len(str(candidate)) <= worker_process_env._MAX_RUNTIME_PATH_BYTES
    assert len(os.fsencode(candidate)) > worker_process_env._MAX_RUNTIME_PATH_BYTES
    environment = {"HOME": str(home)}
    if source == "xdg":
        xdg = short_tmp_path / ("x" * 80)
        xdg.mkdir(mode=0o700)
        environment["XDG_RUNTIME_DIR"] = str(xdg)

    runtime = worker_process_env.secure_worker_runtime(environment)

    assert runtime == fallback_root / f"dgx-monarch-{os.geteuid()}"
    assert runtime.stat().st_uid == os.geteuid()
    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
    assert {environment[key] for key in ("XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP")} == {str(runtime)}
    # Match the pinned Monarch bootstrap's .tmpXXXXXX/<base58-proc-id> suffix.
    with tempfile.TemporaryDirectory(dir=runtime, prefix=".tmp") as child:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(Path(child) / "123456789AB"))


def test_long_runtime_fallback_rejects_symlink(monkeypatch, short_tmp_path: Path):
    monkeypatch.setattr(worker_process_env, "_FALLBACK_RUNTIME_ROOT", short_tmp_path)
    outside = short_tmp_path / "outside"
    outside.mkdir()
    (short_tmp_path / f"dgx-monarch-{os.geteuid()}").symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeError, match="owned directory"):
        worker_process_env.secure_worker_runtime({"HOME": str(short_tmp_path / ("h" * 80))})


def test_prepare_worker_process_environment_sets_umask_filters_and_secures_tmp(
    monkeypatch, tmp_path: Path,
):
    seen_umask: list[int] = []
    monkeypatch.setattr(worker_process_env.os, "umask", seen_umask.append)
    environment = {
        "HOME": str(tmp_path),
        "PATH": "/usr/bin",
        "RUST_LOG": "debug",
        "CUDA_MODULE_LOADING": "LAZY",
        "PYTHONPATH": "/ambient/one:/ambient/two",
        "DGXM_PYTHONPATH": "/ambient/other",
    }
    managed = tmp_path / "managed-src"
    managed.mkdir()

    removed, runtime = worker_process_env.prepare_worker_process_environment(managed, environment)

    assert seen_umask == [0o077]
    assert removed == 3
    assert "RUST_LOG" not in environment
    assert environment["PATH"] == "/usr/bin"
    assert environment["CUDA_MODULE_LOADING"] == "LAZY"
    assert environment["PYTHONPATH"] == str(managed)
    assert environment["DGXM_PYTHONPATH"] == str(managed)
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["PYTHONPYCACHEPREFIX"] == "/proc/self/fd/2147483647"
    assert environment["TMPDIR"] == str(runtime)
    assert environment["MIMALLOC_PURGE_DELAY"] == "0"


def test_an_operator_purge_delay_stands_and_the_default_fills_in(monkeypatch, tmp_path: Path):
    # torch's bundled mimalloc gives freed host memory back only at a purge; the
    # loop makes every actor purge at free time unless the operator chose a delay.
    monkeypatch.setattr(worker_process_env.os, "umask", lambda mask: None)
    managed = tmp_path / "managed-src"
    managed.mkdir()
    own = {"HOME": str(tmp_path), "PATH": "/usr/bin", "MIMALLOC_PURGE_DELAY": "25"}
    worker_process_env.prepare_worker_process_environment(managed, own)
    assert own["MIMALLOC_PURGE_DELAY"] == "25"
    absent = {"HOME": str(tmp_path), "PATH": "/usr/bin"}
    worker_process_env.prepare_worker_process_environment(managed, absent)
    assert absent[worker_process_env.HOST_ALLOCATOR_PURGE_ENV] == "0"
    assert worker_process_env.HOST_ALLOCATOR_PURGE_DEFAULT == "0"


@pytest.mark.parametrize("ambient", ["0", "1"])
def test_the_driver_only_purge_setting_reaches_no_worker(monkeypatch, tmp_path: Path, ambient):
    # scripts/comfy-driver.sh sets it for the driver alone (DESIGN, "Freed host memory goes back at once").
    monkeypatch.setattr(worker_process_env.os, "umask", lambda mask: None)
    managed = tmp_path / "managed-src"
    managed.mkdir()
    absent = {"HOME": str(tmp_path), "PATH": "/usr/bin"}
    given = {**absent, "MIMALLOC_PURGE_DECOMMITS": ambient}
    for environment in (absent, given):
        worker_process_env.prepare_worker_process_environment(managed, environment)
        assert {name: value for name, value in environment.items() if name.startswith("MIMALLOC_")} == {
            "MIMALLOC_PURGE_DELAY": "0"}


def test_sanitized_environment_is_inherited_by_child_process(tmp_path: Path, short_tmp_path: Path):
    source = Path(__file__).parents[1] / "src"
    probe = """
import os
import subprocess
import sys
from pathlib import Path
from dgx_monarch.cli import worker_process_env

managed = Path(worker_process_env.__file__).resolve().parents[2]
worker_process_env.prepare_worker_process_environment(managed)
check = (
    "FICTIONAL_SERVICE_TOKEN" not in os.environ
    and "RUST_LOG" not in os.environ
    and "NCCL_DEBUG" not in os.environ
    and os.environ.get("OMP_NUM_THREADS") == "16"
    and os.environ.get("PATH") == "/usr/bin:/bin"
    and os.environ.get("PYTHONPATH") == str(managed)
    and os.environ.get("DGXM_PYTHONPATH") == str(managed)
    and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    and os.environ.get("PYTHONPYCACHEPREFIX") == "/proc/self/fd/2147483647"
    and os.environ.get("MIMALLOC_PURGE_DELAY") == "0"
)
child = subprocess.run(
    [sys.executable, "-c", "import os, sys; sys.exit('FICTIONAL_SERVICE_TOKEN' in os.environ"
     " or os.environ.get('MIMALLOC_PURGE_DELAY') != '0')"],
    check=False,
)
raise SystemExit(0 if check and child.returncode == 0 else 1)
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env={
            "HOME": str(tmp_path),
            "XDG_RUNTIME_DIR": str(short_tmp_path),  # else this child too would use the machine's fallback folder
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(source),
            "DGXM_PYTHONPATH": "/ambient/other",
            "NCCL_DEBUG": "WARN",
            "OMP_NUM_THREADS": "16",
            "RUST_LOG": "debug",
            "FICTIONAL_SERVICE_TOKEN": "opaque-placeholder",
        },
    )
    assert result.returncode == 0, (result.stdout, result.stderr)


def test_worker_loop_prepares_environment_before_monarch_import(monkeypatch, isolated_environ, tmp_path):
    from dgx_monarch import monarch_capabilities, monarch_diagnostics, monarch_policy
    from dgx_monarch.cli import actor_ledger
    monkeypatch.setattr(monarch_capabilities, "assert_supported_runtime", lambda: events.append("admission"))
    monkeypatch.setattr(monarch_policy, "activate_native_policy", lambda: events.append("readback"))
    monkeypatch.setattr(monarch_policy, "apply_policy", lambda *_a, **_k: events.append("policy"))
    monkeypatch.setattr(monarch_diagnostics, "configure_policy", lambda *_a: events.append("diagnostics"))
    # The loop publishes its record and starts the ledger tracker, a daemon
    # thread that outlives the test. Both stand in here, and HOME is private:
    # the real ones wrote the operator's own ledger with this test process as
    # the loop, and every attach on the real pair then refused.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(actor_ledger, "publish_loop", lambda *_a, **_k: events.append("publish") or True)
    monkeypatch.setattr(actor_ledger, "start_tracker", lambda *_a, **_k: events.append("track"))
    events: list[str] = []
    managed_paths: list[Path] = []
    monkeypatch.setattr(sys, "argv", ["dgxm-worker", "--address", "tcp://127.0.0.1:26600"])
    monkeypatch.setattr(
        worker_process_env,
        "prepare_worker_process_environment",
        lambda path: (managed_paths.append(path), events.append("prepare")),
    )

    actor_module = SimpleNamespace(
        enable_transport=lambda _address: events.append("enable"),
        run_worker_loop_forever=lambda **_kwargs: events.append("run"),
    )
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "monarch.actor":
            assert events == ["prepare", "policy", "diagnostics"]
            events.append("monarch-import")
            return actor_module
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    worker_loop.main()

    assert events == ["prepare", "policy", "diagnostics", "monarch-import", "admission", "readback",
                      "publish", "track", "enable", "run"]
    assert managed_paths == [Path(worker_loop.__file__).resolve().parents[2]]


# The torch inductor cache: on disk beside the pack's caches, unless placed.

_BUILD = "2.12.0+cu132"


def _inductor_default(home: Path) -> Path:
    return home / ".cache" / "dgx-monarch" / "inductor" / f"torch-{_BUILD}"


def test_an_operator_inductor_cache_name_passes_the_filter():
    assert worker_process_env.worker_environment_key_allowed("TORCHINDUCTOR_CACHE_DIR")
    environment = {"PATH": "/usr/bin", "TORCHINDUCTOR_CACHE_DIR": "/srv/inductor",
                   "TRITON_CACHE_DIR": "/shell/triton"}
    assert worker_process_env.filter_worker_environment(environment) == 1
    assert environment == {"PATH": "/usr/bin", "TORCHINDUCTOR_CACHE_DIR": "/srv/inductor"}


def test_the_inductor_cache_defaults_to_a_private_directory_under_the_account_cache(
    monkeypatch, tmp_path: Path,
):
    monkeypatch.setattr(worker_process_env, "_torch_build", lambda: _BUILD)
    environment = {"HOME": str(tmp_path)}

    installed = worker_process_env.route_inductor_cache(environment)

    assert installed == _inductor_default(tmp_path)
    assert environment["TORCHINDUCTOR_CACHE_DIR"] == str(installed)
    info = installed.lstat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
    assert stat.S_IMODE(info.st_mode) == 0o700
    # A second start reuses the same directory.
    again = {"HOME": str(tmp_path)}
    assert worker_process_env.route_inductor_cache(again) == installed


def test_an_operator_inductor_cache_stands_and_nothing_is_created(tmp_path: Path):
    environment = {"HOME": str(tmp_path), "TORCHINDUCTOR_CACHE_DIR": "/srv/inductor"}

    assert worker_process_env.route_inductor_cache(environment) is None

    assert environment["TORCHINDUCTOR_CACHE_DIR"] == "/srv/inductor"
    assert not (tmp_path / ".cache").exists()


@pytest.mark.parametrize("case", ["no-home", "relative-home", "file-in-the-way", "symlink"])
def test_an_unusable_cache_location_leaves_the_default_to_torch(
    monkeypatch, tmp_path: Path, case: str,
):
    monkeypatch.setattr(worker_process_env, "_torch_build", lambda: _BUILD)
    environment: dict[str, str] = {}
    if case == "relative-home":
        environment["HOME"] = "relative/home"
    elif case == "file-in-the-way":
        environment["HOME"] = str(tmp_path)
        (tmp_path / ".cache").write_text("not a directory")
    elif case == "symlink":
        environment["HOME"] = str(tmp_path)
        target = _inductor_default(tmp_path)
        target.parent.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        target.symlink_to(outside, target_is_directory=True)

    assert worker_process_env.route_inductor_cache(environment) is None

    assert "TORCHINDUCTOR_CACHE_DIR" not in environment


def test_the_torch_build_segment_reads_metadata_and_stays_one_segment(monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda _name: _BUILD)
    assert worker_process_env._torch_build() == _BUILD
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "../x y")
    assert worker_process_env._torch_build() == ".._x_y"

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert worker_process_env._torch_build() == "unknown"


@pytest.mark.parametrize("operator", [None, "/srv/inductor"], ids=["default", "operator"])
def test_prepare_routes_the_inductor_cache_after_the_filter(
    monkeypatch, tmp_path: Path, operator: str | None,
):
    monkeypatch.setattr(worker_process_env.os, "umask", lambda _mask: None)
    monkeypatch.setattr(worker_process_env, "_torch_build", lambda: _BUILD)
    environment = {"HOME": str(tmp_path), "PATH": "/usr/bin", "TRITON_CACHE_DIR": "/shell/triton"}
    if operator is not None:
        environment["TORCHINDUCTOR_CACHE_DIR"] = operator
    managed = tmp_path / "managed-src"
    managed.mkdir()

    removed, _runtime = worker_process_env.prepare_worker_process_environment(managed, environment)

    assert removed == 1 and "TRITON_CACHE_DIR" not in environment
    assert environment["TORCHINDUCTOR_CACHE_DIR"] == (
        operator or str(_inductor_default(tmp_path)))


@pytest.mark.parametrize("placed", [True, False], ids=["placed", "fallback"])
def test_worker_loop_says_when_the_inductor_cache_stays_under_tmpdir(
    monkeypatch, isolated_environ, capsys, tmp_path: Path, placed: bool,
):
    import monarch.actor as monarch_actor

    from dgx_monarch import monarch_capabilities, monarch_diagnostics, monarch_policy, runtime_provenance
    from dgx_monarch.cli import actor_ledger

    def prepare(_path):
        if placed:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(tmp_path / "inductor")
        else:
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["worker_loop", "--address", "tcp://127.0.0.1:27871"])
    monkeypatch.setattr(worker_process_env, "prepare_worker_process_environment", prepare)
    for module, name in ((runtime_provenance, "enforce_source_only_imports"),
                         (monarch_policy, "apply_policy"),
                         (monarch_policy, "activate_native_policy"),
                         (monarch_diagnostics, "configure_policy_logged"),
                         (monarch_capabilities, "assert_supported_runtime"),
                         (monarch_actor, "enable_transport"),
                         (monarch_actor, "run_worker_loop_forever"),
                         (actor_ledger, "publish_loop"),
                         (actor_ledger, "start_tracker")):
        monkeypatch.setattr(module, name, lambda *_a, **_k: True)

    worker_loop.main()

    said = "torch inductor cache: no private directory" in capsys.readouterr().err
    assert said is not placed

