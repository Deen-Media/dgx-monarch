"""Explicit Monarch process launch policy without controller environment leakage."""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from typing import Any

from .actor_lifetime import start_args
from .cli.worker_process_env import (
    HOST_ALLOCATOR_PURGE_DEFAULT,
    HOST_ALLOCATOR_PURGE_ENV,
    worker_environment_key_allowed,
)
from .monarch_policy import (
    AMBIENT_TROUBLESHOOTING,
    SIGNAL_OTLP_ENV,
    MonarchPolicy,
    encode_policy,
    policy_environment,
)
from .runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX

NATIVE_ENV = "DGXM_MONARCH_NATIVE_ENABLED"
LEGACY_NCCL_ENV = {"TORCH_DIST_USE_NCCL2": "0"}
# Resolve only the configured interpreter's leading ~/ on the destination host.
# All values travel as argv; none are evaluated as shell source.
_REMOTE_EXEC = 'py=$1; shift; case "$py" in "~/"*) py="$HOME/${py#??}";; esac; exec "$py" "$@"'


def worker_policy_args(config: Any, host: Any) -> list[str]:
    # Only the driver reads the readiness budget, so the Worker token carries
    # the default and a budget edit leaves the Worker units current.
    worker = replace(config.monarch, startup_timeout_s=MonarchPolicy().startup_timeout_s)
    args = ["--runtime-policy", encode_policy(worker, host.name)]
    if config.rdma_latent_return:
        args.append("--native-rdma")
    return args


def actor_environment(config: Any, host: str) -> dict[str, str | None]:
    """The explicit variables every actor starts with, local or remote; None unsets one."""
    environment: dict[str, str | None] = dict(policy_environment(config.monarch, host))
    if not config.monarch.diagnostics.otlp_endpoint:
        # An older coordinator may export logs. Remove its endpoint before
        # native child startup when this actor policy disables export.
        environment["OTEL_EXPORTER_OTLP_ENDPOINT"] = None
    # Each of these starts its own export on 0.8.0; the policy owns only the base variable.
    environment.update(dict.fromkeys(SIGNAL_OTLP_ENV))
    environment[NATIVE_ENV] = "1" if config.rdma_latent_return else "0"
    environment["DGXM_DRIVER"] = os.environ.get("DGXM_DRIVER")
    environment["DGXM_DRIVER_BOOT"] = os.environ.get("DGXM_DRIVER_BOOT")
    from .actor_lifetime import FIRST_LEASE_ENV
    from .client_lease import first_lease_s

    # A process whose client never speaks to it (a failed bring-up's late spawn) exits itself.
    environment[FIRST_LEASE_ENV] = f"{first_lease_s(config.monarch.startup_timeout_s):g}"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPYCACHEPREFIX"] = SOURCE_ONLY_PYCACHE_PREFIX
    # torch 2.15 maps "nccl" to its nccl2 backend, whose allocator hook takes a
    # caching-allocator snapshot that cudaMallocAsync refuses, so the first
    # process group aborts the actor (TROUBLESHOOTING #143). torch reads this
    # at import, so only the start environment can pin the legacy backend that
    # 2.12 ships; older torch ignores it.
    environment.update(LEGACY_NCCL_ENV)
    return environment


def actor_bootstrap_command(config: Any, use_cluster: bool):
    """Return a per-Point command; remote source/executable stay host-owned."""
    def command(point: Any):
        from monarch._rust_bindings.monarch_hyperactor.host_mesh import BootstrapCommand

        host = config.hosts[point["hosts"]].name if use_cluster else ""
        environment = actor_environment(config, host)
        if use_cluster:
            # Worker startup already filters its environment. Inherit its managed
            # source and private runtime directories, never the controller's.
            return BootstrapCommand("/bin/sh", None, ["-c", _REMOTE_EXEC,
                "dgxm-bootstrap", config.python_bin, *start_args()], environment, inherit_env=True)
        from .mesh_runtime import src_pythonpath

        local: dict[str, str | None] = {name: os.environ[name] for name in os.environ
                 if worker_environment_key_allowed(name)}
        # The worker loop gives cluster actors the host allocator's purge delay;
        # a local actor takes the driver's value, or the same default. The driver's
        # MIMALLOC_PURGE_DECOMMITS is not an allowed name, so it stays out.
        local.setdefault(HOST_ALLOCATOR_PURGE_ENV, HOST_ALLOCATOR_PURGE_DEFAULT)
        local.update(environment)
        from importlib.metadata import distribution

        # Admission verified this loaded distribution; keep a candidate overlay
        # visible without copying arbitrary controller import paths.
        runtime_site = str(distribution("torchmonarch").locate_file(""))
        local["PYTHONPATH"] = os.pathsep.join(dict.fromkeys((src_pythonpath(), runtime_site)))
        local["DGXM_PYTHONPATH"] = src_pythonpath()
        # The start arguments arm the first-lease deadline before Monarch's own
        # bootstrap (actor_lifetime.EARLY_ENTRY) and keep "-m" and its module adjacent.
        return BootstrapCommand(sys.executable, None, start_args(), local, inherit_env=False)
    return command


def wait_initialized(mesh: Any, deadline: float, label: str) -> None:
    """Observe eager readiness within one bring-up budget; never grant reuse."""
    import time

    from .mesh_runtime import get_off_loop
    from .runtime_diagnostics import phase

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Monarch startup readiness deadline expired")
    with phase("readiness"):
        get_off_loop(mesh.initialized, remaining, label)


def wait_worker_ready(workers: Any, deadline: float) -> None:
    """Prove constructor and endpoint dispatch readiness before publication."""
    import time

    from .mesh_runtime import get_off_loop
    from .runtime_diagnostics import phase

    wait_initialized(workers, deadline, "dgxm-workers-ready")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Monarch startup readiness deadline expired")
    with phase("readiness"):
        # Before setup, status returns without CUDA or host memory probes.
        get_off_loop(workers.status.call(), remaining, "dgxm-workers-status")


_DIAGNOSTICS_HINTS = {
    "otlp_restart_required": "Monarch loaded in this process before the endpoint could be "
                             "installed; restart ComfyUI",
    "ambient_otlp_endpoint_conflict": "OTEL_EXPORTER_OTLP_ENDPOINT in the ComfyUI environment names "
                                      "another endpoint; make otlp_endpoint match it, or unset it and "
                                      "restart ComfyUI",
    "ambient_otlp_signal_endpoint": "an OTEL_EXPORTER_OTLP_LOGS_, METRICS_ or TRACES_ENDPOINT in the "
                                    "ComfyUI environment would export Monarch telemetry by itself; "
                                    f"unset it and restart ComfyUI ({AMBIENT_TROUBLESHOOTING})",
}


Admission = tuple[dict[str, Any], str | None]


def _refuse_export(reason: str | None) -> None:
    """Raise the typed refusal for a requested export the driver cannot start."""
    if reason:
        from .config_schema import ClusterConfigError

        raise ClusterConfigError(
            f"[monarch.diagnostics] metrics or OTLP export cannot start on the driver ({reason}); "
            + _DIAGNOSTICS_HINTS.get(reason, 'set metrics = false and otlp_endpoint = "", or restart ComfyUI'))


def _refuse_stop_limits() -> None:
    """Refuse effective stop idle limits the teardown budgets cannot hold (mesh_stop)."""
    import monarch.config  # noqa: F401 - loaded with the runtime; the check must never skip

    from .mesh_stop import stop_limits_refusal

    reason = stop_limits_refusal()
    if reason:
        from .config_schema import ClusterConfigError

        raise ClusterConfigError(reason)


def prepare_driver(config: Any) -> Admission | None:
    """Admit every participant's policy, apply it before native import, admit the runtime.

    Every refusal is raised before transport commit: a policy or an exporter that
    cannot be admitted as a ClusterConfigError; a transport policy that changed in a
    running process, another Monarch than the pinned one and RDMA that began before
    the admission as a RuntimeError.
    Monarch first loads here, so the fault hook is installed here too, ahead of
    every transport call. An endpoint the driver cannot install refuses before
    anything is written, so the running exporter and its thread stay as they
    were. Any later failure puts the earlier completed admission back through
    restore_driver. Returns the admission this one replaced, None on a first
    build, for the caller to restore if the fleet it admitted stays registered.
    """
    from .mesh import install_fault_hook
    from .monarch_capabilities import assert_supported_runtime, note_loaded_version
    from .monarch_diagnostics import configure_policy, requested_refusal, start_refusal
    from .monarch_policy import (
        activate_native_policy,
        admit_native_targets,
        admitted,
        apply_policy,
        environment_before,
        forget_first_policy,
    )
    from .monarch_policy_io import driver_host

    host, native = driver_host(config), config.rdma_latent_return
    diagnostics = config.monarch.diagnostics
    try:
        if native:
            admit_native_targets(config.monarch, (host, *(entry.name for entry in config.hosts)))
        _refuse_export(start_refusal(diagnostics))
    except BaseException:
        # Nothing is written yet, but another import may have loaded monarch:
        # keep what was loaded, as the refusals inside the admission do.
        note_loaded_version()
        raise
    previous = admitted()
    before = environment_before(config.monarch, host) if previous is None else {}
    try:
        apply_policy(config.monarch, host, role="driver", native_enabled=native)
        _refuse_export(requested_refusal(configure_policy(diagnostics), diagnostics))
        import monarch.actor  # noqa: F401 - load native bindings before identity admission

        install_fault_hook()
        assert_supported_runtime()
        activate_native_policy()
        _refuse_stop_limits()
    except BaseException:
        # configure_policy can import monarch for its meter and a refusal can
        # follow before the admission reads the version: keep what was loaded.
        note_loaded_version()
        restore_driver(previous)
        if previous is None:  # a first admission Monarch's native runtime never read is undone
            forget_first_policy(before)
        raise
    return previous


def restore_driver(previous: Admission | None) -> None:
    """Put back an admission prepare_driver replaced; None, from a first build, is a no-op.

    Only a fresh configure_policy restarts an exporter the replacing admission
    stopped. When the stopped thread is still inside a backend call, that
    restart is refused: monarch_diagnostics.status() then reads
    exporter_still_running and one ERROR names it, instead of a silent loss.
    """
    if previous is None:
        return
    from .monarch_diagnostics import configure_policy_logged
    from .monarch_policy import DiagnosticsPolicy, restore_admitted

    restore_admitted(previous)
    configure_policy_logged(DiagnosticsPolicy(**previous[0]["policy"]["diagnostics"]), "driver")
