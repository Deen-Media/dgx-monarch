"""The rails a fabric profile names, read against this host's sysfs.

A profile written for one QSFP port set must not strand a box cabled into the
other: each Worker reads, at setup, whether the interfaces its
``NCCL_SOCKET_IFNAME`` selects are up, and where none is, puts the RDMA rails
that are up in the socket, UCX and HCA names. ``config`` re-exports both
functions; doctor's local fabric row reads the same answer, and its remote
probe runs ``probe_source`` on each Worker host.

NCCL reads ``NCCL_SOCKET_IFNAME`` as a selector, not as one device name: a
comma-separated list of name prefixes, ``=`` before the list for exact names,
``^`` before it to exclude what it names (``nccl_selected``). The value is
read the same way here, so a valid selector that NCCL would use as written is
never rewritten.
"""
from __future__ import annotations

import glob
import inspect
import os
import textwrap
from collections.abc import Iterable, Mapping


def nccl_selected(selector: str, names: Iterable[str]) -> list[str]:
    """The interfaces of ``names`` that an ``NCCL_SOCKET_IFNAME`` value selects, in their order.

    NCCL's rules: entries are comma-separated name prefixes; a list that starts
    with ``=`` matches exact names; one that starts with ``^`` selects every
    interface the rest does not match (``^=`` excludes exact names). An empty
    value selects nothing here: the caller treats an unset value as unset.
    """
    text = selector.strip()
    exclude = text.startswith("^")
    text = text[1:] if exclude else text
    exact = text.startswith("=")
    text = text[1:] if exact else text
    entries = [entry.strip() for entry in text.split(",") if entry.strip()]
    if not entries:
        return []

    def named(name: str) -> bool:
        return any(name == entry if exact else name.startswith(entry) for entry in entries)

    return [name for name in names if named(name) is not exclude]


def _operstate(net: str, name: str) -> str | None:
    """The state ``name`` reports under ``net`` (/sys/class/net); None for an entry that is no interface.

    With the bonding module loaded a plain file lies among the interfaces there.
    """
    try:
        with open(os.path.join(net, name, "operstate")) as f:
            return f.read().strip()
    except OSError:
        return None


def selector_state(selector: str, net: str) -> str:
    """Whether NCCL can use an interface ``selector`` selects under ``net``: "up", "down" or "absent".

    Tunnels and some drivers report no state of their own: they read "unknown"
    while they work, and the kernel's rules count that as usable. Loopback reads
    so too and reaches no other host. "absent": it selects no interface.
    An ``OSError`` says that ``net`` could not be listed.
    """
    states = {name: _operstate(net, name) for name in nccl_selected(selector, sorted(os.listdir(net)))}
    if any(state == "up" or (state == "unknown" and name != "lo") for name, state in states.items()):
        return "up"
    return "down" if any(state is not None for state in states.values()) else "absent"


_IFACE_PROBE = '''try:
    iface = selector_state(want, _net) if want else "unset"
except OSError:
    iface = "unread"
'''


def probe_source(selector: str, sys_root: str = "/sys") -> str:
    """Python source that sets ``iface`` for ``selector`` on the host that runs it.

    ``dgxm doctor``'s remote probe runs it on each Worker host (it needs only
    ``os``): ``selector_state``'s answer, "unset" for an empty selector, or
    "unread" when sysfs could not be listed. It carries that function itself,
    so the host reads the selector and the states by the same rules as the
    Worker's repair.
    """
    carried = "".join(textwrap.dedent(inspect.getsource(function)) + "\n"
                      for function in (nccl_selected, _operstate, selector_state))
    return (f"from collections.abc import Iterable\n{carried}want = {selector!r}\n"
            f"_net = {os.path.join(sys_root, 'class', 'net')!r}\n{_IFACE_PROBE}")


def detect_roce_rails(sys_root: str = "/sys") -> list[tuple[str, str]]:
    """(netdev, rdma_device) pairs for RDMA-capable ports that are UP.

    The mapping comes from sysfs: every rdma device exposes its paired netdev
    under /sys/class/infiniband/<dev>/device/net/. Sorted case-insensitively
    by rdma device so the primary rail is stable across boxes.
    """
    rails: list[tuple[str, str]] = []
    ib_root = os.path.join(sys_root, "class", "infiniband")
    if not os.path.isdir(ib_root):
        return rails
    for rdma_dev in os.listdir(ib_root):
        net_dir = os.path.join(ib_root, rdma_dev, "device", "net")
        if not os.path.isdir(net_dir):
            continue
        for netdev in os.listdir(net_dir):
            if _operstate(os.path.join(sys_root, "class", "net"), netdev) == "up":
                rails.append((netdev, rdma_dev))
    rails.sort(key=lambda pair: pair[1].lower())
    return rails


def fixup_fabric_ifaces(env: dict[str, str], sys_root: str = "/sys") -> tuple[dict[str, str], str]:
    """Resolve a profile whose socket interface selector selects nothing that is up.

    A selector that selects an active interface passes through unchanged.
    Otherwise sysfs supplies the active RDMA rails used to rewrite socket and
    HCA variables, a rail that a ``^`` selector excludes included. The note is
    empty only when a selected interface is up (``selector_state``) or the
    selector is unset.
    """
    want = env.get("NCCL_SOCKET_IFNAME", "")
    if not want:
        return env, ""
    try:
        found = selector_state(want, os.path.join(sys_root, "class", "net"))
    except OSError:
        found = "absent"
    if found == "up":
        return env, ""
    state = "not up" if found == "down" else found
    rails = detect_roce_rails(sys_root)
    if not rails:
        return env, (
            f"fabric profile interface {want!r} is {state} on this host and no UP RDMA rails "
            "were detected. NCCL will likely fail; check cabling and the fabric profile"
        )
    healed = dict(env)
    primary = rails[0][0]
    for key in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "UCX_NET_DEVICES"):
        if key in healed:
            healed[key] = primary
    if "NCCL_IB_HCA" in healed:
        healed["NCCL_IB_HCA"] = ",".join(rdma for _, rdma in rails)
    return healed, (
        f"fabric profile interface {want!r} is {state} on this host; the cable may be in the other "
        f"QSFP port set. Rails that are up, {rails}, replace the configured socket, UCX and HCA names"
    )


def expected_rdma_rails(fabric_profile: str, fabric_env: Mapping[str, str]) -> int:
    """Minimum ACTIVE RDMA rails expected by ``fabric_profile`` and its resolved environment."""
    floor = 2 if fabric_profile == "dgx-spark-pair" else 1
    hca = fabric_env.get("NCCL_IB_HCA", "").strip()
    if hca and not hca.startswith("^"):
        cleaned = hca[1:] if hca.startswith("=") else hca
        entries = [entry.strip() for entry in cleaned.split(",") if entry.strip()]
        if entries:
            return max(floor, len(entries))
    return floor


def grade_rdma_rails(
    fabric_profile: str, fabric_env: Mapping[str, str], sys_root: str = "/sys",
) -> tuple[str, str, str]:
    """Grade this host's RDMA port states against the profile and each port's physical link.

    An Ethernet (RoCE) port without a link reads DOWN and Disabled whether its
    cable is out or its link training failed at boot, so a missing rail names
    both causes. A port that reads LinkUp but not ACTIVE has a link and is not
    configured: InfiniBand reads so while no subnet manager runs.
    """
    no_link = ("check the QSFP cable and the port at the other end first; if both are good, the rail "
               "failed link training at boot, and only a reboot of the box it is down on brings it back")
    unconfigured = ("have a link but are not ACTIVE, so they are not configured; on InfiniBand this "
                    "usually means that no subnet manager runs")
    try:
        ib_root = os.path.join(sys_root, "class", "infiniband")
        active: list[str] = []
        down_phys_up: list[str] = []
        for state_path in sorted(glob.glob(os.path.join(ib_root, "*", "ports", "*", "state"))):
            dev = os.path.relpath(state_path, ib_root).split(os.sep, 1)[0]
            with open(state_path) as handle:
                state = handle.read().strip()
            with open(os.path.join(os.path.dirname(state_path), "phys_state")) as handle:
                phys = handle.read().strip()
            if "ACTIVE" in state:
                active.append(dev)
            elif "LinkUp" in phys:
                down_phys_up.append(dev)
        expected = expected_rdma_rails(fabric_profile, fabric_env)
        if len(active) >= expected and not down_phys_up:
            return ("ok", "RDMA rails", f"{len(active)} ACTIVE ({', '.join(sorted(active))})")
        if active and down_phys_up:
            return (
                "WARN",
                "RDMA rails",
                f"{len(active)} ACTIVE ({', '.join(sorted(active))}); "
                f"{len(down_phys_up)} port(s) ({', '.join(sorted(down_phys_up))}) {unconfigured}",
            )
        if active:
            return (
                "WARN",
                "RDMA rails",
                f"only {len(active)} of {expected} expected rail(s) ACTIVE "
                f"({', '.join(sorted(active))}) and no other port has a link; {no_link}",
            )
        if glob.glob(os.path.join(ib_root, "*")):
            if down_phys_up:
                return (
                    "FAIL",
                    "RDMA rails",
                    f"no ACTIVE rails; port(s) ({', '.join(sorted(down_phys_up))}) {unconfigured}",
                )
            return ("FAIL", "RDMA rails", f"no ACTIVE rails and no port has a link; {no_link}")
        return (
            "FAIL",
            "RDMA rails",
            "no RDMA devices visible; if lspci shows the PCI bridge but no Mellanox NIC, "
            "the CX7 failed PCIe retraining after an update, and only a full power cycle "
            "(not a reboot) recovers it",
        )
    except Exception as exc:
        return ("WARN", "RDMA rails", f"probe failed: {exc!r}")
