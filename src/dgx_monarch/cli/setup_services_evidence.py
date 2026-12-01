"""What guided setup must see on each host before it changes a Worker service.

``setup_services`` re-exports these names; the transaction there decides
from them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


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
