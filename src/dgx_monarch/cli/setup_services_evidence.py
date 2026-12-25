"""What guided setup must see on each host before it changes a Worker service.

``setup_services`` re-exports these names; the transaction there decides
from them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum

from .lifecycle_systemd import dropin_removal


class ServiceCertainty(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


def _ordinal(value: object) -> bool:
    return type(value) is int and value >= 1


def _tri_bool(value: object) -> bool:
    return value is None or type(value) is bool


@dataclass(frozen=True)
class ActivitySnapshot:
    comfy_running: bool | None
    render_active: bool | None
    active_leases: int | None

    def __post_init__(self) -> None:
        lease = self.active_leases
        if (
            not _tri_bool(self.comfy_running)
            or not _tri_bool(self.render_active)
            or (lease is not None and (type(lease) is not int or lease < 0))
        ):
            raise ValueError("invalid setup activity snapshot")

    def verdict(self) -> ServiceCertainty:
        if self.comfy_running is True or self.render_active is True or (self.active_leases or 0) > 0:
            return ServiceCertainty.FAILED
        if None in (self.comfy_running, self.render_active, self.active_leases):
            return ServiceCertainty.UNKNOWN
        return ServiceCertainty.SUCCEEDED


@dataclass(frozen=True)
class HostOwnership:
    ordinal: int
    unit_absent: bool | None
    systemd_inactive: bool | None
    worker_absent: bool | None
    listener_absent: bool | None
    actors_absent: bool | None
    source_absent: bool | None
    systemd_available: bool | None
    enablement_absent: bool | None
    # No drop-in in any folder systemd reads for the Worker: a leftover one
    # would shape the new Worker's command while setup reported success.
    overrides_absent: bool | None

    def __post_init__(self) -> None:
        values = tuple(self.__dict__.values())
        if not _ordinal(self.ordinal) or any(not _tri_bool(value) for value in values[1:]):
            raise ValueError("invalid setup host ownership")

    def verdict(self, *, install_service: bool) -> ServiceCertainty:
        required = (
            self.unit_absent,
            self.systemd_inactive,
            self.worker_absent,
            self.listener_absent,
            self.actors_absent,
            self.source_absent,
            self.enablement_absent,
            self.overrides_absent,
            *((self.systemd_available,) if install_service else ()),
        )
        if any(value is False for value in required):
            return ServiceCertainty.FAILED
        if any(value is not True for value in required):
            return ServiceCertainty.UNKNOWN
        return ServiceCertainty.SUCCEEDED


_OWNERSHIP_NAMES = (
    "unit_absent", "systemd_inactive", "worker_absent", "listener_absent", "actors_absent",
    "source_absent", "systemd_available", "enablement_absent", "overrides_absent",
)


def unknown_ownership(ordinal: int) -> HostOwnership:
    return HostOwnership(ordinal, *(None for _ in _OWNERSHIP_NAMES))


def ownership_from_reply(stdout: str, ordinal: int, host_name: str, marker: str) -> HostOwnership:
    """Read the ownership probe's one marked line; anything malformed is unknown.

    The reply also lists the drop-ins it found, and those are named here, so an
    ownership conflict caused by a leftover override says which file to remove.
    """
    lines = [line.removeprefix(marker) for line in stdout.splitlines() if line.startswith(marker)]
    if len(lines) != 1:
        return unknown_ownership(ordinal)
    try:
        payload = json.loads(lines[0])
    except (TypeError, ValueError):
        return unknown_ownership(ordinal)
    paths = payload.get("override_paths") if isinstance(payload, dict) else None
    not_owned = payload.get("override_not_owned") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or set(payload) != {"ordinal", "override_paths", "override_not_owned", *_OWNERSHIP_NAMES}
        or type(payload.get("ordinal")) is not int
        or payload.get("ordinal") != ordinal
        or any(value is not None and not isinstance(value, bool) for value in map(payload.get, _OWNERSHIP_NAMES))
        or not isinstance(paths, list) or not all(isinstance(path, str) for path in paths)
        or not isinstance(not_owned, list) or not all(isinstance(path, str) for path in not_owned)
        or not set(not_owned) <= set(paths)
        or (bool(paths) and payload.get("overrides_absent") is True)
    ):
        return unknown_ownership(ordinal)
    if paths:
        printable = ["".join(char if char.isprintable() else "?" for char in path)[:300] for path in paths]
        named = dict(zip(paths, printable, strict=True))
        print(f"  {host_name}: drop-ins systemd would read for dgxm-worker.service, which setup "
              f"refuses: {', '.join(printable)}; "
              + dropin_removal(printable, {named[path] for path in not_owned}))
    return HostOwnership(ordinal, *(payload[name] for name in _OWNERSHIP_NAMES))
