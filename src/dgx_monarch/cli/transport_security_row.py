"""The ``worker transport security`` row of ``dgxm doctor``."""
from __future__ import annotations

import ipaddress

from ..config import ClusterConfig, tcp_endpoint
from . import probe_certainty
from .probe_certainty import probe_row as _row

_OK, _WARN, _FAIL = probe_certainty.OK, probe_certainty.WARN, probe_certainty.FAIL


def doctor_row(config: ClusterConfig | None) -> dict:
    if config is None or not config.hosts:
        return _row(_OK, "worker transport security", "local mode; no Worker service listener")
    if config.transport_security != "trusted_fabric":
        return _row(
            _FAIL,
            "worker transport security",
            "torchmonarch worker transports have no peer authentication at the "
            "API dgx-monarch calls. Source-restrict all traffic on the whole "
            "dedicated fabric interface to the driver and cluster peers; a rule "
            "covering port 26600 alone isolates nothing, because spawned actors "
            "allocate secondary dynamic ports. Then set "
            '`cluster.transport_security = "trusted_fabric"` (SECURITY.md).',
        )
    public = []
    for host in config.hosts:
        address, _ = tcp_endpoint(host.address)
        if ipaddress.ip_address(address).is_global:
            public.append(address)
    if public:
        return _row(
            _WARN,
            "worker transport security",
            f"trusted_fabric acknowledged, but globally routable worker IPs are configured: "
            f"{', '.join(public)}. Verify the whole fabric interface is source-restricted to "
            "the driver and cluster peers, not one listener port (SECURITY.md).",
        )
    return _row(
        _OK,
        "worker transport security",
        "trusted_fabric acknowledged; the whole dedicated fabric interface must stay "
        "source-restricted to the driver and cluster peers, since spawned actors allocate "
        "secondary dynamic ports (SECURITY.md)",
    )
