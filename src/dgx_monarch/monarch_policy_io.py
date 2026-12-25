"""Small configuration readers that do not import Monarch or Torch."""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config_schema import ClusterConfigError, actor_worker_args, validate_worker_args
from .monarch_policy import MonarchPolicy, parse_policy


def unreadable_config(path: Path, exc: OSError) -> ClusterConfigError:
    """The error for a config that was selected but cannot be opened; it names the file."""
    return ClusterConfigError(
        f"{path}: cannot be read ({exc.strerror or type(exc).__name__}); check that it is a file "
        "this account can read, or name another config")


def read_tables(path: Path, data: bytes | None = None) -> dict[str, Any]:
    """The tables of one cluster.toml. Every fault is a ClusterConfigError that names the file.

    ``data``: the file's bytes, when a caller that checked the file already
    read them; one version, one read.
    """
    try:
        return tomllib.loads((path.read_bytes() if data is None else data).decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ClusterConfigError(f"{path}: invalid TOML: {exc}") from exc
    except OSError as exc:
        raise unreadable_config(path, exc) from exc


def local_settings(path: Path | None) -> tuple[dict[str, object], MonarchPolicy]:
    """Read local actor knobs once; malformed supplied tables fail visibly.

    Only no config at all gives the defaults. A config that was selected but
    cannot be read is an error, as cluster mode's loader makes it: read as
    defaults, it would run the operator's render on settings they never chose.
    """
    if path is None:
        return {}, MonarchPolicy()
    raw = read_tables(path)
    args = validate_worker_args(raw.get("worker_args", {}), context=f"{path}: worker_args")
    return dict(args), parse_policy(raw.get("monarch", {}))


# Fields that cannot change math, residency or transport. Every other field is
# hashed, so a new config field invalidates trust until someone classifies it.
# hosts[].ssh_user stays hashed: the Worker runs that account's interpreter and ComfyUI tree.
UNTRUSTED_FIELDS = frozenset({"auto_heal", "ssh_key", "source"})
UNTRUSTED_HOST_FIELDS: frozenset[str] = frozenset()
UNTRUSTED_MONARCH_FIELDS = frozenset({"startup_timeout_s", "diagnostics"})
_UNMATCHED_DRIVER_WARNED = False


def trust_config_fingerprint(config, fallback: str) -> str:
    """Hash the cluster settings that can change math, residency or transport.

    The Gate capability context binds this value (DESIGN.md section 5.2). Out
    of it: lifecycle-only keys (auto_heal, ssh_key), the readiness budget
    (monarch.startup_timeout_s), export settings (monarch.diagnostics), the
    driver-only [worker_args] keys (config_schema.DRIVER_ONLY_KEYS) and the
    config path, which the context binds separately as config_source. Editing
    those keeps persisted PASS rows.
    """
    from .config import ClusterConfig

    if not isinstance(config, ClusterConfig):
        return fallback
    full = asdict(config)
    payload = {name: value for name, value in full.items() if name not in UNTRUSTED_FIELDS}
    payload["worker_args"] = actor_worker_args(full.get("worker_args"))
    payload["hosts"] = [{name: value for name, value in host.items() if name not in UNTRUSTED_HOST_FIELDS}
                        for host in full["hosts"]]
    payload["monarch"] = {name: value for name, value in full["monarch"].items()
                          if name not in UNTRUSTED_MONARCH_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def driver_host(config) -> str:
    """The [[hosts]] name whose worker address shares client_bind's IP, or "".

    The production driver and the RDMA qualifier both resolve the driver's
    per-host RDMA target through this name. A driver with no matching entry
    (no client_bind, or a driver box without a Worker) resolves as "" and uses
    the global [monarch.rdma] target; one WARNING per process says so. Several
    matching entries must resolve to the same target.
    """
    global _UNMATCHED_DRIVER_WARNED
    import ipaddress

    from .config import tcp_endpoint

    def address(url: Any) -> Any:
        try:
            return ipaddress.ip_address(tcp_endpoint(url)[0])
        except ValueError:
            return None

    hosts = tuple(getattr(config, "hosts", ()) or ())
    if not hosts:
        return ""
    bind = address(getattr(config, "client_bind", ""))
    matches = [host.name for host in hosts
               if bind is not None and address(getattr(host, "address", "")) == bind]
    if not matches:
        if not _UNMATCHED_DRIVER_WARNED:
            _UNMATCHED_DRIVER_WARNED = True
            from .log import get_logger

            get_logger(__name__).warning(
                "cluster.client_bind matches no [[hosts]] address, so the driver uses the global "
                "[monarch.rdma] target rather than a host_targets entry")
        return ""
    policy = getattr(config, "monarch", MonarchPolicy())
    if len({policy.rdma.resolved(name).target for name in matches}) > 1:
        raise ClusterConfigError("cluster.client_bind matches several [[hosts]] entries whose "
                                 "[monarch.rdma] host_targets differ; the driver's NIC is ambiguous")
    return matches[0]
