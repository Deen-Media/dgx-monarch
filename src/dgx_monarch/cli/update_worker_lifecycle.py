"""Generation-bound Worker lifecycle adapters for verified updates."""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import config_schema
from ..config import ClusterConfig, _host_from_table
from ..monarch_policy_io import read_tables
from . import lifecycle
from .lifecycle_generation import GENERATION_SETTLED, settled_generation_shell, validate_generation
from .lifecycle_scripts import UPDATE_START_RUN_TIMEOUT_S
from .lifecycle_unit_proof import own_update_guard_shell
from .probe_certainty import UNKNOWN_EXIT
from .update_release import CommandRunner
from .update_support import runtime_env
from .update_types import Certainty, OperationResult, StagedRelease, UpdatePreconditionError

# The unknown exit that doctor and status also use: the CLI has one unknown code.
LIFECYCLE_UNKNOWN_EXIT = UNKNOWN_EXIT
# How long one host may take to write the record of a refused start. It starts and stops nothing there, and
# the updater of 1.4.0 gives the whole start child 180 s.
RECORD_RUN_TIMEOUT_S = 30


def operation_from_lifecycle(result: bool | None) -> OperationResult:
    certainty = (
        Certainty.SUCCEEDED
        if result is True
        else Certainty.UNKNOWN
        if result is None
        else Certainty.FAILED
    )
    return OperationResult(certainty)


def operation_from_exit(returncode: int) -> OperationResult:
    """Classify the child process's outcome from its exit status.

    A negative return code means a signal terminated the child. It cannot establish
    whether remote hosts were started, so the result remains unknown.
    """
    certainty = (
        Certainty.SUCCEEDED
        if returncode == 0
        else Certainty.UNKNOWN
        if returncode == LIFECYCLE_UNKNOWN_EXIT or returncode < 0
        else Certainty.FAILED
    )
    return OperationResult(certainty)


# Exits 2 when the loader refuses the file, or a start would refuse its layout before the first host. The
# loader's reason is on stderr, a start's on stdout. It runs in the target's source, so a later release
# must keep the names it imports, or this release cannot update to it.
_CONFIG_CHECK = """
import sys
from dgx_monarch.config import ClusterConfigError, load_cluster_config
try:
    config = load_cluster_config(sys.argv[1])
except ClusterConfigError as exc:
    print(f"config error: {exc}", file=sys.stderr)
    raise SystemExit(2)
from dgx_monarch.cli.lifecycle_host import start_preflight
if not start_preflight(config):
    raise SystemExit(2)
"""


def require_target_config(source: Path, config_path: Path, repo: Path, run: CommandRunner) -> None:
    """Refuse, while nothing has changed, a cluster.toml that the target's own loader or start refuses.

    This process holds the running release's rules, and the target may have stricter ones. Without this
    step the target would read the file for the first time after every Worker was stopped and switched.
    """
    try:
        result = run([sys.executable, "-c", _CONFIG_CHECK, str(config_path)], cwd=repo, capture_output=True,
                     text=True, timeout=60, env=runtime_env(source))
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0:
        return
    if result is not None and result.returncode == 2:
        relay(result.stdout)
        relay(result.stderr)
        raise UpdatePreconditionError(
            "target_config_refused",
            "the target release refuses this cluster.toml, for the reason in the line above; correct the file, "
            "then rerun the update")
    raise UpdatePreconditionError(
        "target_config_unread", "the target release could not read cluster.toml: its loader did not run to its end")


def relay(text: object) -> None:
    """Print what a child wrote. Host names stay on this stream, out of the receipt."""
    said = text.decode(errors="replace") if isinstance(text, bytes) else text
    if isinstance(said, str) and said.strip():
        try:
            print(said.rstrip(), file=sys.stderr)
        except (OSError, ValueError):
            pass  # a lost line changes no outcome


def _hosts_of_refused_config(config_path: str) -> ClusterConfig:
    """Only what it takes to reach the hosts, out of a file that the loader refuses as a whole.

    Every field read here passes the loader's own check. One that does not raises, as it does there.
    """
    path = Path(config_path)
    raw = read_tables(path)
    cluster = raw.get("cluster", {})
    hosts = tuple(
        _host_from_table({key: host[key] for key in ("name", "address", "ssh_user") if key in host}, path, index)
        for index, host in enumerate(raw["hosts"], 1)
    )
    if not hosts:
        raise config_schema.ClusterConfigError(f"{path}: no [[hosts]] entries")
    ssh_key = config_schema.validate_plain_string(cluster.get("ssh_key", ""), "cluster.ssh_key", path)
    config_schema.home_path(ssh_key, f"{path}: cluster.ssh_key")
    python = config_schema.validate_plain_string(
        cluster.get("python", "python3"), "cluster.python", path, nonempty=True)
    return ClusterConfig(hosts=hosts, ssh_key=ssh_key, python_bin=python, source=str(path))


def _refused_start(
    read_config: Callable[[], ClusterConfig], generation: str | None, caught: type[BaseException] = BaseException,
) -> int:
    """Exit code of a start that ``up`` or the loader refused: 1 once every host holds the update's record.

    The update stops by that record before it puts the old release back, and its stop of the old Workers
    removed the one that was there. A start that refused before it changed a host wrote none, so without
    this step the update would leave every Worker stopped. A Worker of this update that already ended and
    was started again by its manager has none either; its unit counts, as it does for that stop. Where
    neither can be shown: 75.
    """
    if generation is None:
        return 1
    where = "the hosts in cluster.toml"
    try:
        config = read_config()
        for host in config.hosts:
            where = host.name
            pattern = lifecycle._loop_regex(host)
            script = settled_generation_shell(
                generation, pattern, own_update_guard_shell(generation, pattern, lifecycle._UNIT_NAME))
            result = lifecycle.run_on_host(
                config, host, lifecycle.locked_script(config.python_bin, script),
                timeout=RECORD_RUN_TIMEOUT_S, require_known_locality=True)
            if result.returncode != 0 or GENERATION_SETTLED not in result.stdout.splitlines():
                raise OSError(f"exit {result.returncode}")
    except caught as exc:  # an interrupted or failed record proves nothing about that host
        print(f"  {where}: UNKNOWN (the update could not record there that no Worker of it runs: "
              f"{str(exc) or type(exc).__name__}; without that it changes nothing more on any host)")
        return LIFECYCLE_UNKNOWN_EXIT
    return 1


def start_target_main(config_path: str, generation: str | None) -> int:
    """Start target workers, returning 75 when the outcome is unobserved.

    Exit 1 is an observed refusal, which the update answers with the old release,
    once it stopped what did start: a definite False from ``up``, which may have
    started other hosts, or a config that did not load. Every host holds this
    update's record by then, by which that stop goes. An exception that escapes
    ``up`` must not share that code, which would authorize a rollback over hosts
    that already started.
    """
    from ..config import load_cluster_config
    from .lifecycle import up

    try:
        config = load_cluster_config(config_path)
    except Exception as exc:
        print(f"config error: {exc}; no Worker was started")
        return _refused_start(lambda: _hosts_of_refused_config(config_path), generation)
    try:
        result = up(config, sync=False, generation=generation)
    except BaseException:  # an escaped fault observed nothing at all
        return LIFECYCLE_UNKNOWN_EXIT
    if result is True:
        return 0
    return LIFECYCLE_UNKNOWN_EXIT if result is None else _refused_start(lambda: config, generation)


def refused_by_changed_config(config: ClusterConfig, generation: str) -> OperationResult:
    """The updater's own refusal to start the new release's Workers: cluster.toml is not the file it began with.

    No start ran, so no host got a record from one. ``config`` is what the updater began with.
    """
    for host in config.hosts:
        relay(f"  {host.name}: the new release's Worker was not started, because cluster.toml changed "
              "while the update ran")
    ended = operation_from_exit(_refused_start(lambda: config, generation, Exception))
    return OperationResult(ended.certainty, "config_changed")


def start_child_timeout_s(hosts: int) -> int:
    """How long the child that starts the Workers may run: each host's own limit in turn, and a minute for the rest."""
    return max(180, (hosts + 1) * UPDATE_START_RUN_TIMEOUT_S)


def start_script() -> str:
    return (
        "import sys; "
        "from dgx_monarch.cli.update_worker_lifecycle import start_target_main; "
        "raise SystemExit(start_target_main(sys.argv[1], sys.argv[2] or None))"
    )


def staged_generation(releases: Any, staged: StagedRelease) -> str | None:
    """Return the transaction generation represented by the exact staged slot."""
    slot = getattr(releases, "slot", None)
    if slot is None:
        return None
    metadata = getattr(slot, "metadata", None)
    try:
        generation = validate_generation(slot.token)
    except (AttributeError, ValueError):
        generation = None
    if generation is None or metadata is None:
        return None
    actual = (
        getattr(metadata, "target_sha", None),
        getattr(metadata, "version", None),
        getattr(metadata, "torchmonarch_pin", None),
        getattr(metadata, "source_manifest", None),
        getattr(metadata, "dependency_manifest", None),
    )
    expected = (
        staged.target_sha,
        staged.version,
        staged.torchmonarch_pin,
        staged.source_manifest,
        staged.dependency_manifest,
    )
    return generation if actual == expected else None


def active_generation(releases: Any, staged: StagedRelease) -> str | None:
    """Require that the exact staged generation is also the active target."""
    generation = staged_generation(releases, staged)
    slot = getattr(releases, "slot", None)
    return generation if getattr(slot, "remote_activated", False) is True else None


def prior_generation(releases: Any, staged: StagedRelease) -> str | None:
    """Require confirmed restoration before starting the verified prior release."""
    generation = staged_generation(releases, staged)
    slot = getattr(releases, "slot", None)
    if (
        generation is None
        or getattr(slot, "remote_activated", True) is not False
        or getattr(slot, "activation_ambiguous", True) is not False
        or getattr(slot, "prior_metadata", None) is None
    ):
        return None
    return generation


def stop_active_generation(
    config: ClusterConfig, releases: Any, staged: StagedRelease
) -> OperationResult:
    """Stop Worker services only if they still run this transaction's generation."""
    generation = staged_generation(releases, staged)
    if generation is None:
        return OperationResult(Certainty.UNKNOWN)
    try:
        stopped = lifecycle.down_if_generation(config, generation)
    except (OSError, subprocess.TimeoutExpired):
        return OperationResult(Certainty.UNKNOWN)
    return operation_from_lifecycle(stopped)
