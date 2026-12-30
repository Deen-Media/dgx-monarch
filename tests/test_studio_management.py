"""Typed management tests never contact a Worker, GPU or service manager."""
from __future__ import annotations

import asyncio
import subprocess
import threading
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from account_helpers import only_group
from dgx_monarch.cli.setup_config_lock import SetupConfigLock
from dgx_monarch.cli.update_lock import UpdateLock, UpdateLockUnavailable
from dgx_monarch.cli.update_release import ReleaseMetadata
from dgx_monarch.cli.update_types import RepoSnapshot, StagedRelease, UpdateResult
from dgx_monarch.config import load_cluster_config
from dgx_monarch.studio import management_config, management_sol, management_update
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.management import Management
from dgx_monarch.studio.management_fields import FIELDS, parse
from dgx_monarch.studio.operations import READ_ONLY, Operations
from dgx_monarch.studio.store import Store


@pytest.fixture(autouse=True)
def no_live_commands(monkeypatch, tmp_path):
    def denied(*args, **kwargs):
        raise AssertionError("No live subprocess is permitted")
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", denied)
    monkeypatch.setattr(management_config, "SetupConfigLock", lambda path: SetupConfigLock(path, state_root=tmp_path / "locks"))
    monkeypatch.setattr(management_update, "UpdateLock", lambda path: nullcontext(SimpleNamespace(fileno=lambda: 123)))


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "state")
    yield value
    value.close()


class Driver:
    origin = "http://127.0.0.1:8188"

    async def request(self, method, path, data=None):
        assert (method, path) == ("GET", "/dgxm/telemetry")
        return {"render": {"active": False}, "workers": [], "driver_host": {"host": "fake"}}


def initial_parameters():
    return {"hosts": [{"name": "fake", "fabric_ip": "127.0.0.1", "gpus": 1}],
            "client_ip": "127.0.0.1", "fabric_profile": "single-node", "transport_security": "trusted_fabric"}


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "cluster.toml"
    params = parse("init", initial_parameters())
    plan = management_config.preview("init", path, params)
    status, _ = management_config.execute("init", path, params, plan)
    assert status == "succeeded"
    return path


def test_all_management_actions_have_typed_fields_and_permission_gate(store, config):
    disabled = {row["id"]: row for row in Operations(store, Driver(), config=config).capabilities()}
    # Update also needs the driver unit, which names the interpreter and checkout it binds.
    enabled = {row["id"]: row for row in Operations(store, Driver(), config=config, allow_management=True,
                                                     driver_service="comfy.service").capabilities()}
    for action in FIELDS:
        assert enabled[action]["available"] and enabled[action]["implementation"] == "typed_adapter"
        assert bool(enabled[action]["parameters"]) is (action != "diagnostics.capabilities")
        if action not in READ_ONLY:
            assert not disabled[action]["available"]


@pytest.mark.parametrize(("action", "values"), [
    ("top.record", {"samples": True}), ("top.record", {"interval_s": float("nan")}),
    ("top.record", {"samples": 601}), ("sol-install", {"allow_change": "torch"}),
    ("setup", {**initial_parameters(), "start_workers": "yes"}),
    ("init", {**initial_parameters(), "arbitrary_argv": ["sh"]}),
])
def test_fields_refuse_untyped_or_unknown_inputs(action, values):
    with pytest.raises(StudioError):
        parse(action, values)


def test_init_review_is_exact_and_has_no_implicit_worker_start(tmp_path, monkeypatch):
    path = tmp_path / "new.toml"
    parameters = parse("init", initial_parameters())
    plan = management_config.preview("init", path, parameters)
    assert not path.exists()
    assert "no Worker" in plan["scope"]
    path.write_text("foreign replacement")
    with pytest.raises(StudioError, match="identity changed"):
        management_config.execute("init", path, parameters, plan)
    assert path.read_text() == "foreign replacement"


def test_init_over_a_full_config_shows_what_changes_and_keeps_what_it_does_not_manage(tmp_path):
    import tomllib

    path = tmp_path / "cluster.toml"
    earlier = ('[cluster]\ntransport_security = "trusted_fabric"\n\n[[hosts]]\nname = "old"\n'
               'address = "tcp://127.0.0.1:26600"\n\n[fabric.lab-roce]\nNCCL_IB_HCA = "mlx5_0"\n\n'
               '[monarch.rdma]\nallow_tcp_fallback = false\n\n[studio]\nport = 8190\n\n[colours]\nred = 1\n')
    path.write_text(earlier)
    path.chmod(0o600)
    parameters = parse("init", initial_parameters())
    plan = management_config.preview("init", path, parameters)
    assert '-name = "old"' in plan["diff"] and '+name = "fake"' in plan["diff"]
    assert plan["kept_tables"] == ["fabric.lab-roce", "monarch.rdma", "studio"]
    assert plan["removed_tables"] == ["colours"]
    assert any("[colours]" in note for note in plan["notes"]) and "stays beside the new one" in plan["scope"]
    assert path.read_text() == earlier
    status, receipt = management_config.execute("init", path, parameters, plan)
    assert status == "succeeded"
    old, new = tomllib.loads(earlier), tomllib.loads(path.read_text())
    assert {name: new[name] for name in ("fabric", "monarch", "studio")} == {
        name: old[name] for name in ("fabric", "monarch", "studio")}
    assert (tmp_path / receipt["earlier_file"]).read_text() == earlier


def test_launcher_rejects_changed_executable_after_review(config, tmp_path):
    executable = tmp_path / "dgxm-real"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    parameters = {"executable": str(executable), "destination": str(tmp_path / "bin/dgxm")}
    plan = management_config.preview("launcher", config, parameters)
    executable.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(StudioError, match="identity changed"):
        management_config.execute("launcher", config, parameters, plan)
    assert not (tmp_path / "bin").exists()


def test_setup_verify_requires_paired_explicit_authority(config):
    values = parse("setup", {**initial_parameters(), "verify": True})
    with pytest.raises(StudioError, match="paired"):
        management_config.setup_request(config, values)


def test_setup_rebuilds_the_reviewed_plan_before_mutation(config, monkeypatch):
    parameters = parse("setup", initial_parameters())
    monkeypatch.setattr(management_config, "build_setup_plan", lambda request: object())
    monkeypatch.setattr(management_config, "setup_view", lambda plan: {"probe": "changed"})
    with pytest.raises(StudioError, match="plan changed"):
        management_config.execute("setup", config, parameters, {"probe": "old"})


@pytest.mark.parametrize(("removable", "stopped", "expected"), [(False, True, []), (True, False, ["down"])])
def test_uninstall_stops_on_unproven_ownership_or_stop(config, monkeypatch, removable, stopped, expected):
    calls = []
    monkeypatch.setattr(management_config.lifecycle, "units_are_removable", lambda config: removable)
    monkeypatch.setattr(management_config.lifecycle, "down", lambda config: calls.append("down") or stopped)
    monkeypatch.setattr(management_config.lifecycle, "uninstall_systemd", lambda config: calls.append("uninstall") or True)
    plan = {"removable": True, "snapshot": management_config.snapshot(config)}
    if not removable:
        with pytest.raises(StudioError, match="ownership"):
            management_config.execute("uninstall", config, {"remove_config": True}, plan)
    else:
        assert management_config.execute("uninstall", config, {"remove_config": True}, plan)[0] == "unknown"
    assert calls == expected and config.exists()


def test_uninstall_config_removal_is_separate_and_exact(config, monkeypatch):
    for name in ("units_are_removable", "down", "uninstall_systemd"):
        monkeypatch.setattr(management_config.lifecycle, name, lambda config: True)
    plan = management_config.preview("uninstall", config, {"remove_config": False})
    state, receipt = management_config.execute("uninstall", config, {"remove_config": False}, plan)
    assert state == "succeeded" and receipt["config_removed"] is False and config.exists()
    state, receipt = management_config.execute("uninstall", config, {"remove_config": True}, plan)
    assert state == "succeeded" and receipt["config_removed"] is True and not config.exists()


@pytest.mark.parametrize("package", ["torch", "torchmonarch", "bad/name"])
def test_sol_never_permits_protected_or_invalid_distributions(package):
    with pytest.raises(StudioError):
        management_sol.allowed_names([package])


def test_sol_exact_plan_and_partial_apply_never_restart(config, monkeypatch):
    calls = []
    plan = {"digest": "a" * 64, "allowed": [], "changes": []}
    def host(config, host, action, token, allowed, expected=""):
        calls.append((action, expected))
        return None if action == "apply" else {"status": "ok", "plan": deepcopy(plan)}
    monkeypatch.setattr(management_sol.sol_install, "_host", host)
    parameters = parse("sol-install", {"idle_maintenance": True})
    cluster = load_cluster_config(config)
    reviewed = management_sol.preview("sol-install", cluster, parameters)
    state, receipt = management_sol.execute("sol-install", cluster, parameters, reviewed)
    assert state == "unknown" and receipt["incomplete_host"] == 0 and receipt["reason"] == "observation_unknown"
    assert calls == [("plan", ""), ("read", ""), ("apply", "a" * 64)]


@pytest.mark.parametrize("reason", ["active_comfy_or_actor", "pip failed; post-attempt readback retained; partial maintenance"])
def test_a_host_that_refuses_the_sol_apply_has_its_reason_in_the_receipt(config, monkeypatch, reason):
    """Close ComfyUI and try again, or look at the environment: the owner must see which of the two it is."""
    plan = {"digest": "a" * 64, "allowed": [], "changes": []}
    monkeypatch.setattr(management_sol.sol_install, "_host", lambda _config, _host, action, *_args: (
        {"status": "failed", "reason": reason} if action == "apply" else {"status": "ok", "plan": deepcopy(plan)}))
    parameters = parse("sol-install", {"idle_maintenance": True})
    cluster = load_cluster_config(config)
    state, receipt = management_sol.execute(
        "sol-install", cluster, parameters, management_sol.preview("sol-install", cluster, parameters))
    assert (state, receipt["reason"]) == ("unknown", reason)


@pytest.mark.parametrize(("fault", "words"), [
    (subprocess.TimeoutExpired("ssh", 60), "did not finish the smoke within"),
    (OSError("no route"), "could not be reached"),
    (subprocess.CompletedProcess([], 0, "no result line\n", ""), "could not be read as a smoke result"),
])
def test_a_smoke_without_an_answer_says_why(config, monkeypatch, fault, words):
    from dgx_monarch.cli import sol_smoke

    def run(*_args, **_kwargs):
        if isinstance(fault, BaseException):
            raise fault
        return fault

    monkeypatch.setattr(sol_smoke, "_worker_source", lambda host: f"/plain/{host.name}/src")
    monkeypatch.setattr(sol_smoke, "run_on_host", run)
    cluster = load_cluster_config(config)
    parameters = parse("sol-smoke", {"idle_maintenance": True})
    state, receipt = management_sol.execute(
        "sol-smoke", cluster, parameters, management_sol.preview("sol-smoke", cluster, parameters))
    assert state == "unknown" and words in receipt["reason"] and "remaining hosts were not tested" in receipt["reason"]


def test_studio_sol_smoke_imports_each_hosts_worker_source(config, monkeypatch):
    # Studio runs the same smoke as the command line: one script per host,
    # importing the source that host's Worker service runs.
    from dgx_monarch.cli import sol_smoke

    scripts = []
    refused = subprocess.CompletedProcess([], 1, "FAILED_SOURCE_LAYOUT\n"
                                          f"{sol_smoke.SOURCE_EXIT_LINE}1\n", "")
    monkeypatch.setattr(sol_smoke, "_worker_source", lambda host: f"/plain/{host.name}/src")
    monkeypatch.setattr(sol_smoke, "run_on_host",
                        lambda _config, host, script, **_kw: scripts.append((host.name, script)) or refused)
    cluster = load_cluster_config(config)
    parameters = parse("sol-smoke", {"idle_maintenance": True})
    state, receipt = management_sol.execute(
        "sol-smoke", cluster, parameters, management_sol.preview("sol-smoke", cluster, parameters))
    assert state == "unknown" and receipt["incomplete_host"] == 0
    name = cluster.hosts[0].name
    assert scripts and scripts[0][0] == name and f"DGXM_SMOKE_SOURCE=/plain/{name}/src" in scripts[0][1]
    assert receipt["reason"].startswith("The Worker source check refused this host: FAILED_SOURCE_LAYOUT")
    refused = subprocess.CompletedProcess([], 255, "", "connection lost")  # ssh's own exit: no answer from the kernel
    state, receipt = management_sol.execute(
        "sol-smoke", cluster, parameters, management_sol.preview("sol-smoke", cluster, parameters))
    assert state == "unknown" and "could not be reached, or the connection to it was lost" in receipt["reason"]


def test_sol_maintenance_requires_explicit_idle_authority(config):
    with pytest.raises(StudioError, match="idle-maintenance"):
        management_sol.execute("sol-smoke", load_cluster_config(config), {"idle_maintenance": False}, {})


def test_incomplete_sol_plan_retains_staging_token_and_cannot_apply(config, monkeypatch):
    monkeypatch.setattr(management_sol.sol_install, "_host", lambda *args: None)
    parameters = parse("sol-install", {"idle_maintenance": True})
    plan = management_sol.preview("sol-install", load_cluster_config(config), parameters)
    assert plan["ready"] is False and len(plan["token"]) == 32
    assert plan["hosts"] == [{"ordinal": 0, "error": "observation_unknown"}]
    with pytest.raises(StudioError, match="incomplete"):
        management_sol.execute("sol-install", load_cluster_config(config), parameters, plan)


def test_record_and_replay_preserve_tui_sample_format_and_detect_tamper(store):
    manager = Management(store, Driver(), None, None)
    store.create("operations", {"id": "record-op", "state": "applying"})
    state, receipt = asyncio.run(manager.record({"samples": 1, "interval_s": 0.1}, "record-op"))
    assert state == "succeeded"
    _, plan = manager.preview("top.replay", {"recording_id": receipt["id"]})
    state, replay = manager.replay(plan)
    assert state == "succeeded" and replay["replay"] is True
    assert replay["samples"][0]["hosts"]["fake"]["source"] == "driver"
    path = store.directory / "recordings" / f"{receipt['id']}.jsonl"
    path.write_text("{}\n")
    with pytest.raises(StudioError, match="changed"):
        manager.replay(plan)


def test_recording_cancellation_retains_replayable_partial_samples(store):
    async def scenario():
        waiting = asyncio.Event()
        class PausingDriver(Driver):
            calls = 0
            async def request(self, *args):
                self.calls += 1
                if self.calls == 2:
                    waiting.set()
                    await asyncio.Event().wait()
                return await super().request(*args)
        manager = Management(store, PausingDriver(), None, None)
        store.create("operations", {"id": "partial", "state": "applying"})
        recording = asyncio.create_task(manager.record({"samples": 2, "interval_s": 0}, "partial"))
        await asyncio.wait_for(waiting.wait(), 2)
        recording.cancel()
        with pytest.raises(asyncio.CancelledError):
            await recording
        receipt = store.get("operations", "partial")["receipt"]
        assert receipt["samples"] == 1 and receipt["complete"] is False
        _, plan = manager.preview("top.replay", {"recording_id": receipt["recording_id"]})
        assert len(manager.replay(plan)[1]["samples"]) == 1
    asyncio.run(scenario())


def test_cancellation_waits_for_owned_effect_before_releasing_caller():
    async def scenario():
        started, finish, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def effect():
            started.set()
            await finish.wait()
            settled.set()
        task = asyncio.create_task(management_update.settle(effect()))
        await started.wait()
        task.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert settled.is_set()
    asyncio.run(scenario())


def test_repeated_cancellation_keeps_real_update_lock_until_thread_settles(tmp_path, store, monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release, finished = threading.Event(), threading.Event()
        retained = []
        lock_root = tmp_path / "real-locks"
        ops = Operations(store, Driver(), allow_management=True)
        operation = store.create("operations", {"id": "cancelled-twice", "action": "top.record", "state": "applying",
                                                 "driver_service": None, "config_fingerprint": None})
        def effect():
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5), "test failed to release the synthetic mutator"
            retained.append({"settled": True})
            store.update("operations", operation["id"], {"receipt": {"settled": True}})
            finished.set()
        async def execute_owned_effect(_operation):
            with UpdateLock(tmp_path, state_root=lock_root):
                await management_update.blocking(effect)
            return "succeeded", {"settled": True}
        async def cancellation_delivered():
            barrier = loop.create_future()
            loop.call_soon(barrier.set_result, None)
            await barrier
        monkeypatch.setattr(ops.management, "execute", execute_owned_effect)
        task = asyncio.create_task(ops.execute(operation))
        await asyncio.wait_for(started.wait(), 2)
        try:
            for _ in range(2):
                task.cancel()
                await cancellation_delivered()
                assert not task.done() and not finished.is_set()
                with pytest.raises(UpdateLockUnavailable):
                    with UpdateLock(tmp_path, state_root=lock_root):
                        pytest.fail("a second owner acquired the live mutator's update lock")
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert finished.is_set() and retained == [{"settled": True}]
        result = store.get("operations", operation["id"])
        assert result["state"] == "unknown" and result["receipt"]["settled"] is True
        assert result["receipt"]["error"] == "operation_interrupted"
        with UpdateLock(tmp_path, state_root=lock_root):
            pass
    asyncio.run(scenario())


def driver_identity(tmp_path, repo, state="active"):
    """A reviewed driver unit whose ComfyUI imports ``repo`` through custom_nodes/dgx-monarch."""
    comfy = tmp_path / "comfy"
    (comfy / "custom_nodes").mkdir(parents=True, exist_ok=True)
    link = comfy / "custom_nodes/dgx-monarch"
    if not link.is_symlink():
        link.symlink_to(repo)
    identity = {"state": state, "config_digest": "driver-config",
                "config": {"source_files": [{"path": str(comfy / "main.py")}],
                           "listen": {"scheme": "http", "addresses": ["127.0.0.1"], "port": 8188}}}
    return identity, {"link": str(link), "resolved": str(repo.resolve())}


def update_plan(tmp_path=None, repo=None):
    staged = StagedRelease("b" * 40, "1.0", "0.6.0", "c" * 64, "d" * 64, True, True, True, True, 1, 1, 1)
    expected = {key: value for key, value in asdict(staged).items() if key in
                {"target_sha", "version", "torchmonarch_pin", "source_manifest", "dependency_manifest"}}
    prior = ReleaseMetadata("a" * 40, "1.0", "0.6.0", "f" * 64, "d" * 64)
    plan = {"token": "test-token", "mode": "verified", "prior_commit": "a" * 40, "prior_release": asdict(prior),
            "checkout": {"path": "reviewed", "inode": 1}, "release": expected,
            "driver_identity": {"state": "active", "config_digest": "driver-config"}, "controller": {"exact": "bound"}}
    if tmp_path is not None:
        plan["driver_identity"], plan["driver_checkout"] = driver_identity(tmp_path, repo)
    return staged, plan


def test_update_confirmation_compares_all_reviewed_release_hashes():
    staged, plan = update_plan()
    proxy = management_update.ReviewedUpdate(object(), plan["release"])
    assert proxy.confirm(staged)
    assert set(plan["release"]) == {"target_sha", "version", "torchmonarch_pin", "source_manifest",
                                    "dependency_manifest"}
    for name, reviewed in list(plan["release"].items()):
        plan["release"][name] = "e" * 64
        assert not proxy.confirm(staged), name
        plan["release"][name] = reviewed
    assert proxy.confirm(staged)
    plan["release"]["source_manifest"] = "e" * 64
    with pytest.raises(StudioError, match="target differs"):
        proxy.resolve_target("main")


class IdleQueue:
    """The driver client an update asks before it stops ComfyUI: the queue reads empty."""

    origin = Driver.origin

    @asynccontextmanager
    async def update_queue(self):
        yield await self.request("GET", "/queue")

    async def request(self, method, path, data=None):
        assert (method, path) == ("GET", "/queue")
        return {"queue_running": [], "queue_pending": []}


@pytest.mark.parametrize(("stop_ok", "update_ok", "environment_drift", "actions"), [
    (False, True, False, ["stop"]), (True, False, False, ["stop", "update"]),
    (True, True, False, ["stop", "update", "start"]), (True, True, True, ["stop", "update"]),
])
def test_update_restores_only_after_exact_success(store, config, tmp_path, monkeypatch, stop_ok, update_ok, environment_drift, actions):
    _, reviewed = update_plan(tmp_path, store.directory)
    calls, checkpoints = [], []
    identity = reviewed["driver_identity"]
    class OwnerDriver:
        async def stop_for_update(self, reviewed_identity, origin):
            assert origin == Driver.origin
            return await self.perform("stop", reviewed_identity)
        async def perform(self, action, reviewed_identity):
            calls.append(action)
            state = "succeeded" if stop_ok else "unknown"
            return state, {"observed_identity": {**identity, "state": "inactive"}}
        def inspect(self):
            return {**identity, "state": "inactive" if "stop" in calls else "active"}
    ops = SimpleNamespace(repo=store.directory, repo_snapshot=lambda target: RepoSnapshot("a" * 40, True, True))
    manager = management_update.Updates(config, OwnerDriver(), Driver.origin, store.directory, IdleQueue())
    monkeypatch.setattr(manager, "operations", lambda parameters: ops)
    monkeypatch.setattr(management_update, "checkout_identity", lambda path: reviewed["checkout"])
    monkeypatch.setattr(management_update, "inspect_checkout", lambda *args: (ReleaseMetadata(**reviewed["prior_release"]), ()))
    monkeypatch.setattr(management_update.update_controller, "binding",
                        lambda driver: {"exact": "changed"} if environment_drift and "update" in calls else reviewed["controller"])
    monkeypatch.setattr(management_update.update_controller, "prepare", lambda *args: {"private": "controller"})
    monkeypatch.setattr(management_update.update_controller, "cleanup", lambda *args: None)
    def execute(prepared):
        calls.append("update")
        assert prepared == {"private": "controller"}
        receipt = {"status": "succeeded", "steps": []} if update_ok else {}
        return UpdateResult(0 if update_ok else 1, "updated" if update_ok else "stop_unknown", "result", receipt)
    monkeypatch.setattr(management_update.update_controller, "run", execute)
    state, _ = asyncio.run(manager.execute({"stop_driver": True, "restore_driver": True,
                                           "privileged_process_inspection": False}, reviewed, checkpoints.append))
    assert calls == actions and state == ("succeeded" if "start" in actions else "unknown")
    assert checkpoints[0]["phase"] == "controller_prepared"
    assert checkpoints[1]["phase"] == "driver_stop_requested"


@pytest.mark.parametrize("mode", ["legacy", "verified"])
def test_update_execution_without_config_refuses_in_every_mode(store, tmp_path, monkeypatch, mode):
    _, reviewed = update_plan(tmp_path, store.directory)
    reviewed.update(mode=mode, config_sha256=None)
    identity = reviewed["driver_identity"]
    calls = []
    class OwnerDriver:
        def inspect(self):
            return identity
        async def perform(self, action, reviewed_identity):
            calls.append(action)
            return "succeeded", {}
    manager = management_update.Updates(None, OwnerDriver(), Driver.origin, store.directory)
    for name in ("prepare", "run", "cleanup"):
        monkeypatch.setattr(management_update.update_controller, name, lambda *args, name=name: calls.append(name))
    parameters = {"repo": str(store.directory), "mode": mode, "stop_driver": True, "restore_driver": True,
                  "privileged_process_inspection": False}
    state, receipt = asyncio.run(manager.execute(parameters, reviewed, lambda receipt: calls.append("checkpoint")))
    # A refusal before any change is a definite failure, not an unknown outcome.
    assert state == "failed" and receipt["refusal"]["code"] == "update_config" and calls == []
    with pytest.raises(StudioError, match="--config") as refused:
        manager.preview(parse("update", {"repo": str(store.directory), "mode": mode}))
    assert refused.value.code == "update_config"


def checkout_fixture(path):
    (path / "src/dgx_monarch").mkdir(parents=True)
    path.chmod(0o755)
    (path / "src/dgx_monarch/__init__.py").write_text("")
    (path / "pyproject.toml").write_text('[project]\nname="dgx-monarch"\n')
    return path.resolve()


def test_update_binds_selected_checkout_to_the_driver_import_source(config, tmp_path, monkeypatch):
    driver_checkout, separate = checkout_fixture(tmp_path / "driver-checkout"), checkout_fixture(tmp_path / "separate-clone")
    alias = tmp_path / "alias"
    alias.symlink_to(driver_checkout)
    identity, bound = driver_identity(tmp_path, alias)
    # The link resolves by realpath, through any chain of symlinks.
    assert management_update.driver_checkout(identity, driver_checkout) == {
        "link": str(tmp_path / "comfy/custom_nodes/dgx-monarch"), "resolved": str(driver_checkout)} == bound
    hosts = []
    def system_ops(repo, config, **kwargs):
        hosts.append(kwargs["driver_host"])
        return SimpleNamespace(repo=repo)
    monkeypatch.setattr(management_update, "SystemUpdateOps", system_ops)
    monkeypatch.setattr(management_update.update_controller, "binding", lambda driver: pytest.fail("bound before checkout"))
    class OwnerDriver:
        def inspect(self):
            return identity
    manager = management_update.Updates(config, OwnerDriver(), Driver.origin, tmp_path)
    with pytest.raises(StudioError, match="checkout the bound ComfyUI driver imports") as refused:
        manager.preview(parse("update", {"repo": str(separate)}))
    assert refused.value.code == "update_repository" and hosts == [None]
    # Without the unit Studio cannot know the driver's interpreter or checkout.
    with pytest.raises(StudioError, match="--driver-service") as refused:
        management_update.Updates(config, None, Driver.origin, tmp_path).preview(parse("update", {"repo": str(driver_checkout)}))
    assert refused.value.code == "update_driver_service"
    (tmp_path / "comfy/custom_nodes/dgx-monarch").unlink()
    with pytest.raises(StudioError, match="no custom_nodes/dgx-monarch"):
        management_update.driver_checkout(identity, driver_checkout)
    assert isinstance(manager.operations(parse("update", {"repo": str(driver_checkout), "mode": "legacy"})),
                      management_update.RepositoryOps)


def test_a_receipt_below_a_shared_folder_is_refused_without_naming_the_folder_by_its_path(tmp_path):
    """The page and the operation's receipt show this text; a terminal names the folder."""
    shared, receipts = tmp_path / "shared", tmp_path / "shared" / "receipts"
    shared.mkdir(mode=0o700)
    receipts.mkdir(mode=0o700)
    (receipts / "taken.json").write_text("an earlier receipt\n")
    with pytest.raises(StudioError, match="already exists"):
        management_update.receipt_destination(str(receipts / "taken.json"))
    shared.chmod(0o775)
    with pytest.raises(StudioError, match="the folder 2 levels above the receipt file has mode 0775") as refused:
        management_update.receipt_destination(str(receipts / "update.json"))
    assert refused.value.code == "update_receipt" and str(shared) not in str(refused.value)


def test_update_rejects_unrelated_or_writable_checkout(tmp_path):
    repo = tmp_path / "other"
    repo.mkdir()
    repo.chmod(0o755)
    (repo / "pyproject.toml").write_text('[project]\nname="unrelated"\n')
    with pytest.raises(StudioError, match="dgx-monarch source"):
        management_update.checkout_identity(repo)
    repo.chmod(0o777)
    with pytest.raises(StudioError, match="owner-controlled"):
        management_update.checkout_identity(repo)


def test_update_checkout_owner_only_group_write_matches_existing_trust_rule(tmp_path, monkeypatch):
    repo = tmp_path / "source"
    (repo / "src/dgx_monarch").mkdir(parents=True)
    (repo / "src/dgx_monarch/__init__.py").write_text("")
    (repo / "pyproject.toml").write_text('[project]\nname="dgx-monarch"\n')
    repo.chmod(0o775)
    group_id = repo.stat().st_gid
    only_group(monkeypatch, group_id)
    assert management_update.checkout_identity(repo)["path"] == str(repo)
    only_group(monkeypatch, group_id, "other-owner")
    with pytest.raises(StudioError, match="owner-controlled"):
        management_update.checkout_identity(repo)
    only_group(monkeypatch, group_id, others=("other-owner",))
    with pytest.raises(StudioError, match="owner-controlled"):
        management_update.checkout_identity(repo)


@pytest.mark.parametrize("field", ["ssh_user", "comfy_dir"])
def test_init_does_not_silently_ignore_per_host_setup_fields(tmp_path, field):
    values = initial_parameters()
    values["hosts"][0][field] = "explicit-selection"
    with pytest.raises(StudioError, match="guided setup"):
        management_config.preview("init", tmp_path / "cluster.toml", parse("init", values))


def test_management_submission_replays_without_reexecuting(store, config, monkeypatch):
    ops = Operations(store, Driver(), config=config, allow_management=True)
    monkeypatch.setattr(ops.management, "preview", lambda action, params: (params, {"bound": "review"}))
    calls = []
    async def execute(operation):
        calls.append(operation["id"])
        return "succeeded", {"source": "fake_typed_adapter"}
    monkeypatch.setattr(ops.management, "execute", execute)
    async def run():
        review = ops.preview({"action": "launcher", "parameters": {}})
        request = {"digest": review["digest"], "idempotency_key": "same", "confirmed": True}
        first = ops.apply(review["id"], request)
        await asyncio.gather(*ops.tasks)
        second = ops.apply(review["id"], request)
        assert first["id"] == second["id"] and second["state"] == "succeeded"
    asyncio.run(run())
    assert len(calls) == 1


def test_failed_final_receipt_preserves_intermediate_management_evidence(store, config, monkeypatch):
    ops = Operations(store, Driver(), config=config, allow_management=True)
    monkeypatch.setattr(ops.management, "preview", lambda action, params: (params, {"bound": "review"}))
    async def execute(operation):
        store.update("operations", operation["id"], {"receipt": {"driver_stop": "verified", "update": "unknown"}})
        raise OSError("receipt failure")
    monkeypatch.setattr(ops.management, "execute", execute)
    async def run():
        review = ops.preview({"action": "launcher", "parameters": {}})
        job = ops.apply(review["id"], {"digest": review["digest"], "idempotency_key": "failed-receipt", "confirmed": True})
        await asyncio.gather(*ops.tasks)
        result = store.get("operations", job["id"])
        assert result["state"] == "unknown" and result["receipt"]["driver_stop"] == "verified"
        assert result["receipt"]["update"] == "unknown"
    asyncio.run(run())
