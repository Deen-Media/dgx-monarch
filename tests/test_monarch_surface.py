"""Contracts for the torchmonarch surface canary, run on fake modules and the committed pin snapshot."""

from __future__ import annotations

import ast
import asyncio
import copy
import inspect
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.monarch_surface import (
    SNAPSHOT_SCHEMA,
    TOUCHPOINTS,
    MonarchTouchpoint,
    _probe_future_get_asyncio,
    collect_semantics,
    collect_snapshot,
    collect_touchpoints,
)
from dgx_monarch.monarch_surface_report import (
    compare_snapshots,
    render_comparison_markdown,
    snapshot_blockers,
)

REPO = Path(__file__).resolve().parents[1]

PIN_SEMANTICS = {
    "public_future_get_in_asyncio": {
        "outcome": "returned",
        "result_type": "builtins.tuple",
        "warnings": [
            {
                "category": "builtins.UserWarning",
                "message": (
                    "Blocking get() was called from a running asyncio event loop. "
                    "It is a synchronous, blocking call that can freeze the loop "
                    "and deadlock; use as_asyncio() (or await) instead."
                ),
            }
        ],
    },
    # 0.8.0 removed PythonTask, which refused an await on a running loop; the
    # Handle that replaced it under every Future awaits there.
    "raw_handle_await_in_asyncio": {"outcome": "returned", "result_type": "builtins.tuple"},
    "unhandled_fault_hook_assignment": {"outcome": "writable"},
    # 0.7.0 removed the switch; the separate CPU smoke verifies concurrency.
    "actor_queue_dispatch_default": {"outcome": "key_absent"},
    "mesh_factory_private_ownership": {
        "outcome": "observed",
        "host_inner_identity": True,
        "host_proc_meshes_empty": True,
        "host_proc_meshes_type": "builtins.list",
        "proc_host_identity": True,
    },
    # Direct spawn, and the two stop limits as the runtime reads them back (mesh_stop).
    "lifecycle_config_defaults": {
        "outcome": "observed",
        "use_direct_spawn": True,
        "get_proc_state_max_idle": "1m",
        "proc_stop_max_idle": "30s",
        "driver_state_readback": "15s",
    },
}


class _Namespace(SimpleNamespace):
    pass


def _fake_signature(touchpoint: MonarchTouchpoint) -> inspect.Signature:
    parameters = [
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in touchpoint.positional
    ]
    if touchpoint.var_positional:
        parameters.append(inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL))
    parameters.extend(
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY)
        for name in touchpoint.keywords
    )
    if touchpoint.var_keyword:
        parameters.append(inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(parameters)


def _fake_callable(touchpoint: MonarchTouchpoint):
    def value(*args, **kwargs):
        del args, kwargs

    value.__signature__ = _fake_signature(touchpoint)
    return value


def _fake_modules() -> dict[str, object]:
    modules = {touchpoint.module: _Namespace() for touchpoint in TOUCHPOINTS}
    for touchpoint in sorted(TOUCHPOINTS, key=lambda item: item.attribute.count(".")):
        parent = modules[touchpoint.module]
        parts = touchpoint.attribute.split(".")
        for part in parts[:-1]:
            if not hasattr(parent, part):
                setattr(parent, part, _Namespace())
            parent = getattr(parent, part)
        leaf = parts[-1]
        if hasattr(parent, leaf):
            continue
        if touchpoint.require_class:
            value = type(leaf, (), {})
            if touchpoint.callable:
                value.__signature__ = _fake_signature(touchpoint)
        elif touchpoint.callable:
            value = _fake_callable(touchpoint)
        else:
            value = object()
        setattr(parent, leaf, value)
    return modules


def _resolve(root: object, attribute: str) -> object:
    value = root
    for part in attribute.split("."):
        value = getattr(value, part)
    return value


def _delete(root: object, attribute: str) -> None:
    parts = attribute.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    delattr(parent, parts[-1])


def _snapshot(version: str = "0.5.0") -> dict:
    modules = _fake_modules()
    snapshot = collect_snapshot(
        import_module=modules.__getitem__,
        distribution_version=lambda _name: version,
        include_semantics=False,
        capabilities=lambda: {
            "schema": 1,
            "torch": {"import_status": "ok", "package": {"distribution_owned": True}},
            "torchmonarch": {"import_status": "ok", "distribution_version": version,
                             "package": {"distribution_owned": True},
                             "native": {"distribution_owned": True}},
            "rdma": {"native_import": "ok", "empty_action": "ok"},
        },
    )
    snapshot["semantics"] = copy.deepcopy(PIN_SEMANTICS)
    return snapshot


def test_manifest_is_unique_nonvacuous_and_covers_every_required_family():
    paths = [touchpoint.path for touchpoint in TOUCHPOINTS]
    assert len(paths) == len(set(paths))
    assert len(paths) >= 40
    assert {
        "monarch.actor.ActorError",
        "monarch.actor.this_host",
        "monarch.actor.attach_to_workers",
        "monarch.actor.HostMesh.spawn_procs",
        "monarch.actor.ProcMesh.spawn",
        "monarch._src.actor.host_mesh.HostMesh",
        "monarch._src.actor.host_mesh.HostMesh.region",
        "monarch._src.actor.host_mesh.HostMesh.stream_logs",
        "monarch._src.actor.host_mesh.HostMesh.is_fake_in_process",
        "monarch._src.actor.proc_mesh.ProcMesh",
        "monarch._src.actor.proc_mesh.get_active_proc_meshes",
        "monarch._src.actor.proc_mesh.register_proc_mesh_spawn_callback",
        "monarch._src.actor.proc_mesh.unregister_proc_mesh_spawn_callback",
        "monarch.actor.Endpoint.call",
        "monarch.actor.Endpoint.call_one",
        "monarch.actor.Endpoint.broadcast",
        "monarch.actor.Future.get",
        "monarch.actor.ValueMesh.items",
        "monarch.actor.Channel.open",
        "monarch.actor.Port.send",
        "monarch.actor.PortReceiver.recv",
        "monarch.rdma.RDMABuffer.read_into",
        "monarch.rdma.RDMABuffer.drop",
        "monarch.rdma.is_ibverbs_available",
        "monarch.actor.unhandled_fault_hook",
        "monarch._rust_bindings.monarch_hyperactor.handle.Handle.__await__",
        "monarch._rust_bindings.monarch_hyperactor.handle.Handle.get",
        "monarch._rust_bindings.monarch_hyperactor.host_mesh.BootstrapCommand",
        "monarch._rust_bindings.monarch_hyperactor.supervision.SupervisionError",
        "monarch.config.configure",
        "monarch.config.get_global_config",
        "monarch._src.actor.actor_mesh.ActorMesh.initialized",
        "monarch._src.actor.actor_mesh.Instance._as_rust",
        "monarch._src.actor.bootstrap_main.invoke_main",
        "monarch._rust_bindings.monarch_hyperactor.supervision.MeshFailure.mesh_name",
        "monarch._src.actor.proc_mesh.SetupActor",
        "monarch._src.actor.logging._LogLevelSetter",
        "monarch._src.actor.proc_mesh.ProcMesh._start_root_logging",
    } <= set(paths)


def test_manifest_helper_has_only_standard_library_imports():
    imported_roots = set()
    for filename in (
        "monarch_lifecycle_touchpoints.py",
        "monarch_semantics.py",
        "monarch_surface.py",
        "monarch_surface_report.py",
        "monarch_touchpoint_spec.py",
    ):
        source = (REPO / "src" / "dgx_monarch" / filename).read_text()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported_roots.add(node.module.split(".", 1)[0])
    assert not imported_roots - sys.stdlib_module_names


def test_complete_fake_surface_is_compatible():
    modules = _fake_modules()
    observed = collect_touchpoints(modules.__getitem__)
    assert set(observed) == {touchpoint.path for touchpoint in TOUCHPOINTS}
    assert all(record["status"] == "ok" for record in observed.values())


@pytest.mark.parametrize("distribution", [None, "monarch", ""])
def test_snapshot_rejects_missing_or_wrong_distribution(distribution):
    snapshot = _snapshot()
    snapshot["distribution"] = distribution
    assert any("distribution" in blocker for blocker in snapshot_blockers(snapshot))


@pytest.mark.parametrize(
    "version",
    [None, "", "   ", 500, "unavailable (PackageNotFoundError: absent metadata)"],
)
def test_snapshot_rejects_untrustworthy_distribution_version(version):
    snapshot = _snapshot()
    snapshot["version"] = version
    assert any("trustworthy" in blocker for blocker in snapshot_blockers(snapshot))


@pytest.mark.parametrize("touchpoint", TOUCHPOINTS, ids=lambda item: item.path)
def test_deleting_any_touchpoint_names_that_surface(touchpoint: MonarchTouchpoint):
    modules = _fake_modules()
    _delete(modules[touchpoint.module], touchpoint.attribute)
    record = collect_touchpoints(modules.__getitem__)[touchpoint.path]
    assert record["status"] != "ok"
    assert record["detail"]


@pytest.mark.parametrize(
    "touchpoint",
    [touchpoint for touchpoint in TOUCHPOINTS if touchpoint.callable],
    ids=lambda item: item.path,
)
def test_incompatible_callable_shape_names_that_surface(touchpoint: MonarchTouchpoint):
    modules = _fake_modules()
    parent = modules[touchpoint.module]
    parts = touchpoint.attribute.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    leaf = parts[-1]
    if touchpoint.positional:
        incompatible = MonarchTouchpoint(
            touchpoint.module,
            touchpoint.attribute,
            ("wrong", *touchpoint.positional[1:]),
            touchpoint.keywords,
            callable=True,
            require_class=touchpoint.require_class,
            var_positional=touchpoint.var_positional,
            var_keyword=touchpoint.var_keyword,
        )
        signature = _fake_signature(incompatible)
        value = getattr(parent, leaf)
        value.__signature__ = signature
    elif touchpoint.keywords or touchpoint.var_positional or touchpoint.var_keyword:
        value = getattr(parent, leaf)
        value.__signature__ = inspect.Signature()
    else:
        setattr(parent, leaf, object())
    record = collect_touchpoints(modules.__getitem__)[touchpoint.path]
    assert record["status"] == "incompatible"
    assert record["detail"]


def test_comparator_reports_fake_missing_surface_as_blocker():
    baseline = _snapshot()
    candidate = copy.deepcopy(baseline)
    candidate["touchpoints"].pop("monarch.rdma.RDMABuffer.read_into")
    comparison = compare_snapshots(baseline, candidate)
    assert not comparison.compatible
    assert any("RDMABuffer.read_into" in blocker for blocker in comparison.blockers)


def test_comparator_reports_compatible_raw_signature_drift_without_blocking():
    baseline = _snapshot()
    candidate = copy.deepcopy(baseline)
    candidate["touchpoints"]["monarch.actor.this_host"]["signature"] = (
        "() -> monarch.actor.HostMesh"
    )
    comparison = compare_snapshots(baseline, candidate)
    assert comparison.compatible
    assert any("this_host" in change for change in comparison.changes)


def test_comparator_blocks_fake_semantic_drift_and_renders_report():
    baseline = _snapshot()
    candidate = copy.deepcopy(baseline)
    candidate["version"] = "0.6.0"
    candidate["semantics"]["public_future_get_in_asyncio"] = {
        "outcome": "raised",
        "exception_type": "builtins.RuntimeError",
        "message": "use await",
        "warnings": [],
    }
    comparison = compare_snapshots(baseline, candidate)
    report = render_comparison_markdown(baseline, candidate, comparison)
    assert not comparison.compatible
    assert any("semantic drift" in blocker for blocker in comparison.blockers)
    assert "REVIEW REQUIRED" in report
    assert "0.5.0" in report and "0.6.0" in report
    assert "never changes the repository pin" in report


def test_comparator_blocks_private_ownership_field_drift():
    baseline = _snapshot()
    candidate = copy.deepcopy(baseline)
    candidate["version"] = "0.6.1"
    candidate["semantics"]["mesh_factory_private_ownership"] = {
        "outcome": "probe_error",
        "exception_type": "builtins.AttributeError",
        "message": "ProcMesh has no attribute '_host_mesh'",
    }
    comparison = compare_snapshots(baseline, candidate)
    assert not comparison.compatible
    assert any(
        "semantic drift in mesh_factory_private_ownership" in blocker
        for blocker in comparison.blockers
    )


_FAILED_OWNERSHIP = (
    {"outcome": "probe_error", "exception_type": "builtins.AttributeError",
     "message": "ProcMesh has no attribute '_host_mesh'"},
    {"outcome": "observed", "host_inner_identity": False, "host_proc_meshes_empty": True,
     "host_proc_meshes_type": "builtins.list", "proc_host_identity": True},
    {"outcome": "observed", "host_inner_identity": True, "host_proc_meshes_empty": False,
     "host_proc_meshes_type": "builtins.list", "proc_host_identity": True},
    {"outcome": "observed", "host_inner_identity": True, "host_proc_meshes_empty": True,
     "host_proc_meshes_type": "builtins.list", "proc_host_identity": False},
    {"outcome": "observed", "host_inner_identity": "true", "host_proc_meshes_empty": True,
     "host_proc_meshes_type": "builtins.list", "proc_host_identity": True},
)


@pytest.mark.parametrize("observation", _FAILED_OWNERSHIP)
def test_two_fresh_reports_with_the_same_failed_ownership_probe_do_not_compare_clean(observation):
    # The latest-versus-pin step compares two fresh snapshots, so a probe that
    # fails the same way in both shows no drift; each snapshot must fail alone.
    baseline, candidate = _snapshot("0.7.0"), _snapshot("0.7.1")
    for snapshot in (baseline, candidate):
        snapshot["semantics"]["mesh_factory_private_ownership"] = copy.deepcopy(observation)
    assert any("mesh_factory_private_ownership" in blocker
               for blocker in snapshot_blockers(baseline))
    comparison = compare_snapshots(baseline, candidate)
    assert not comparison.compatible
    assert any(blocker.startswith("baseline: semantic probe mesh_factory_private_ownership")
               for blocker in comparison.blockers)
    assert any(blocker.startswith("candidate: semantic probe mesh_factory_private_ownership")
               for blocker in comparison.blockers)


def test_a_lifecycle_config_probe_that_errored_in_both_reports_is_blocked():
    """Direct spawn and the stop limits rest on it, so an error never compares clean."""
    errored = {"outcome": "probe_error", "exception_type": "builtins.KeyError",
               "message": "get_global_config"}
    baseline, candidate = _snapshot("0.8.0"), _snapshot("0.8.1")
    for snapshot in (baseline, candidate):
        snapshot["semantics"]["lifecycle_config_defaults"] = copy.deepcopy(errored)
    assert ("semantic probe lifecycle_config_defaults: builtins.KeyError: get_global_config"
            in snapshot_blockers(baseline))
    comparison = compare_snapshots(baseline, candidate)
    assert not comparison.compatible
    assert any(blocker.startswith("candidate: semantic probe lifecycle_config_defaults")
               for blocker in comparison.blockers)
    del baseline["semantics"]["lifecycle_config_defaults"]
    assert "semantic probe lifecycle_config_defaults: absent" in snapshot_blockers(baseline)


def test_a_runtime_that_reads_the_drivers_state_limit_back_otherwise_is_blocked():
    """The driver sets get_proc_state_max_idle to 15 s and its admission reads it back:
    a candidate that reads it back in another form would refuse every attach."""
    from types import SimpleNamespace

    from dgx_monarch.monarch_semantics import probe_lifecycle_config_defaults

    snapshot = _snapshot("0.8.1")
    assert not [item for item in snapshot_blockers(snapshot) if "reads back" in item]
    snapshot["semantics"]["lifecycle_config_defaults"]["driver_state_readback"] = "15s 0ms"
    assert any("reads back as '15s 0ms'" in item for item in snapshot_blockers(snapshot))
    # The probe reads it under `configured`, which restores the Runtime layer after.
    layer: dict = {}

    class _Configured:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            layer.update(self.kwargs)

        def __exit__(self, *_exc):
            layer.clear()

    config = SimpleNamespace(get_global_config=lambda: {"get_proc_state_max_idle": "1m", **layer},
                             configured=_Configured)
    observed = probe_lifecycle_config_defaults(lambda _name: config)
    assert (observed["get_proc_state_max_idle"], observed["driver_state_readback"]) == ("1m", "15s")
    assert layer == {}


def test_a_snapshot_without_the_ownership_probe_is_blocked():
    snapshot = _snapshot()
    del snapshot["semantics"]["mesh_factory_private_ownership"]
    assert "semantic probe mesh_factory_private_ownership: absent" in snapshot_blockers(snapshot)


@pytest.mark.parametrize("get_raises", [False, True])
def test_future_probe_observes_get_on_returned_future(get_raises):
    sent = []

    class Future:
        def __init__(self, **_kwargs):
            raise AssertionError("the probe must not construct a Future")

        def get(self, *, timeout):
            assert asyncio.get_running_loop().is_running()
            assert timeout == 1
            assert sent == [()]
            warnings.warn("blocking get", UserWarning, stacklevel=2)
            if get_raises:
                raise RuntimeError("get refuses an active loop")
            return sent.pop()

    actor = SimpleNamespace(
        Channel=SimpleNamespace(open=lambda: (
            SimpleNamespace(send=sent.append),
            SimpleNamespace(recv=lambda: object.__new__(Future)),
        )),
        Future=Future,
    )
    observation = _probe_future_get_asyncio({"monarch.actor": actor}.__getitem__)
    expected = (
        {"outcome": "raised", "exception_type": "builtins.RuntimeError",
         "message": "get refuses an active loop"}
        if get_raises else {"outcome": "returned", "result_type": "builtins.tuple"}
    )
    assert observation == {
        **expected,
        "warnings": [{"category": "builtins.UserWarning", "message": "blocking get"}],
    }


def test_future_probe_reports_channel_setup_failure_as_probe_error():
    def unavailable_channel():
        raise TypeError("channel setup failed")

    actor = SimpleNamespace(Channel=SimpleNamespace(open=unavailable_channel))
    observation = collect_semantics({"monarch.actor": actor}.__getitem__)
    assert observation["public_future_get_in_asyncio"] == {
        "outcome": "probe_error",
        "exception_type": "builtins.TypeError",
        "message": "channel setup failed",
    }


def test_comparator_still_blocks_removed_dispatch_configuration():
    baseline = _snapshot("0.6.0")
    candidate = copy.deepcopy(baseline)
    candidate["version"] = "0.7.0"
    candidate["capabilities"]["torchmonarch"]["distribution_version"] = "0.7.0"
    baseline["semantics"]["actor_queue_dispatch_default"] = {
        "outcome": "observed", "actor_queue_dispatch": True,
    }
    candidate["semantics"]["actor_queue_dispatch_default"] = {"outcome": "key_absent"}
    comparison = compare_snapshots(baseline, candidate)
    assert not comparison.compatible
    assert len(comparison.blockers) == 1
    assert "semantic drift in actor_queue_dispatch_default" in comparison.blockers[0]


def test_checked_pin_snapshot_is_complete_and_matches_manifest():
    # A pin bump that does not regenerate this baseline fails here, instead of
    # shipping stale semantics under the new version number.
    from dgx_monarch import TORCHMONARCH_PIN

    path = (
        REPO / "tests" / "fixtures"
        / f"torchmonarch_pin_{TORCHMONARCH_PIN.replace('.', '_')}.json"
    )
    snapshot = json.loads(path.read_text())
    assert snapshot["schema"] == SNAPSHOT_SCHEMA
    assert snapshot["version"] == TORCHMONARCH_PIN
    assert not snapshot_blockers(snapshot)
    assert set(snapshot["touchpoints"]) == {
        touchpoint.path for touchpoint in TOUCHPOINTS
    }
    assert snapshot["semantics"] == PIN_SEMANTICS


def test_comparator_refuses_torch_build_drift():
    baseline = _snapshot()
    candidate = copy.deepcopy(baseline)
    candidate["capabilities"]["torch"]["cuda_build"] = "13.2"
    assert "Torch cuda_build changed during Monarch comparison" in compare_snapshots(
        baseline, candidate).blockers
