"""A fabric profile written for one QSFP port set must not strand a rig cabled
into the other: workers rewrite it to the active RDMA rails (docs/INSTALL.md)."""
import pytest

from dgx_monarch.config import FABRIC_PROFILES, detect_roce_rails, fixup_fabric_ifaces
from dgx_monarch.fabric_rails import nccl_selected


def _fake_sysfs(tmp_path, rails, up):
    """rails: {rdma_dev: netdev}; up: set of netdevs whose operstate is 'up'."""
    for rdma_dev, netdev in rails.items():
        (tmp_path / "class" / "infiniband" / rdma_dev / "device" / "net" / netdev).mkdir(parents=True)
        net = tmp_path / "class" / "net" / netdev
        net.mkdir(parents=True, exist_ok=True)
        (net / "operstate").write_text("up\n" if netdev in up else "down\n")
    return str(tmp_path)


def test_detect_rails_only_up_sorted(tmp_path):
    root = _fake_sysfs(
        tmp_path,
        {"rocep1s0f1": "enp1s0f1np1", "roceP2p1s0f1": "enP2p1s0f1np1", "rocep1s0f0": "enp1s0f0np0"},
        up={"enp1s0f1np1", "enP2p1s0f1np1"},
    )
    # The case-insensitive sort puts the non-P2p rail first, as the primary rail.
    assert detect_roce_rails(root) == [("enp1s0f1np1", "rocep1s0f1"), ("enP2p1s0f1np1", "roceP2p1s0f1")]


def test_fixup_passthrough_when_iface_up(tmp_path):
    root = _fake_sysfs(tmp_path, {"rocep1s0f0": "enp1s0f0np0"}, up={"enp1s0f0np0"})
    env = dict(FABRIC_PROFILES["dgx-spark-pair"])
    healed, note = fixup_fabric_ifaces(env, root)
    assert healed == env and note == ""   # a working rig's env passes unchanged


def test_fixup_heals_other_port_set(tmp_path):
    # Profile names the f0 set; the box is cabled into f1.
    root = _fake_sysfs(
        tmp_path,
        {"rocep1s0f1": "enp1s0f1np1", "roceP2p1s0f1": "enP2p1s0f1np1"},
        up={"enp1s0f1np1", "enP2p1s0f1np1"},
    )
    healed, note = fixup_fabric_ifaces(dict(FABRIC_PROFILES["dgx-spark-pair"]), root)
    assert healed["NCCL_SOCKET_IFNAME"] == "enp1s0f1np1"
    assert healed["GLOO_SOCKET_IFNAME"] == "enp1s0f1np1"
    assert healed["UCX_NET_DEVICES"] == "enp1s0f1np1"
    assert healed["NCCL_IB_HCA"] == "rocep1s0f1,roceP2p1s0f1"
    assert "QSFP" in note
    # untouched keys survive
    assert healed["NCCL_IB_GID_INDEX"] == "3"


def test_fixup_no_rails_warns_without_rewrite(tmp_path):
    root = _fake_sysfs(tmp_path, {"rocep1s0f0": "enp1s0f0np0"}, up=set())
    env = dict(FABRIC_PROFILES["dgx-spark-pair"])
    healed, note = fixup_fabric_ifaces(env, root)
    assert healed == env
    assert "no UP RDMA rails" in note


def _selector_sysfs(tmp_path, down=()):
    """eth7 and eth8 beside one RDMA rail, every one up except those in ``down``."""
    root = _fake_sysfs(tmp_path, {"roce0": "rail0"}, up={"rail0"})
    for name in ("eth7", "eth8"):
        (tmp_path / "class" / "net" / name).mkdir(parents=True)
        (tmp_path / "class" / "net" / name / "operstate").write_text("down\n" if name in down else "up\n")
    return root


@pytest.mark.parametrize("selector", ["eth7", "=eth7", "eth", "eth8,eth7", "^docker,lo", "^=eth8"])
def test_an_nccl_selector_that_selects_an_up_interface_is_kept(tmp_path, selector):
    """NCCL reads its interface value as prefixes, '=' for an exact name, ',' for a list, '^' to exclude."""
    env = {"NCCL_SOCKET_IFNAME": selector, "GLOO_SOCKET_IFNAME": "eth7", "NCCL_IB_HCA": "mlx5_9"}
    healed, note = fixup_fabric_ifaces(env, _selector_sysfs(tmp_path, down={"eth8"}))
    assert (healed, note) == (env, "")


@pytest.mark.parametrize("selector,state", [("=eth", "absent"), ("eth8", "not up"), ("=eth8,eth9", "not up"),
                                             ("^eth,rail", "absent")])
def test_an_nccl_selector_whose_interfaces_are_all_down_or_absent_is_repaired(tmp_path, selector, state):
    env = {"NCCL_SOCKET_IFNAME": selector, "GLOO_SOCKET_IFNAME": "eth8", "NCCL_IB_HCA": "mlx5_9"}
    healed, note = fixup_fabric_ifaces(env, _selector_sysfs(tmp_path, down={"eth8"}))
    assert healed == {"NCCL_SOCKET_IFNAME": "rail0", "GLOO_SOCKET_IFNAME": "rail0", "NCCL_IB_HCA": "roce0"}
    assert f"{selector!r} is {state}" in note


def test_nccl_selected_follows_nccls_own_rules():
    names = ["eth0", "eth1", "eth10", "lo", "docker0"]
    assert nccl_selected("eth1", names) == ["eth1", "eth10"]
    assert nccl_selected("=eth1", names) == ["eth1"]
    assert nccl_selected("eth0,lo", names) == ["eth0", "lo"]
    assert nccl_selected("^docker,lo", names) == ["eth0", "eth1", "eth10"]
    assert nccl_selected("^=eth1", names) == ["eth0", "eth10", "lo", "docker0"]
    assert nccl_selected("", names) == []


@pytest.mark.parametrize("selector,iface", [
    ("=eth7", "up"), ("eth", "up"), ("^docker,lo", "up"), ("eth8", "down"), ("=eth", "absent"), ("", "unset"),
])
def test_doctors_remote_probe_reads_the_selector_as_the_repair_does(tmp_path, selector, iface):
    """The probe each Worker host runs for dgxm doctor carries the same selector rules."""
    import os

    from dgx_monarch import fabric_rails

    root = _selector_sysfs(tmp_path, down={"eth8"})
    scope = {"os": os}
    exec(fabric_rails.probe_source(selector, root), scope)  # noqa: S102  the doctor runs this source remotely
    assert scope["iface"] == iface


def test_doctors_remote_probe_says_unread_when_sysfs_cannot_be_listed(tmp_path):
    import os

    from dgx_monarch import fabric_rails

    scope = {"os": os}
    exec(fabric_rails.probe_source("eth7", str(tmp_path / "nowhere")), scope)  # noqa: S102
    assert scope["iface"] == "unread"


def test_fixup_noop_without_socket_ifname(tmp_path):
    healed, note = fixup_fabric_ifaces({"NCCL_DEBUG": "WARN"}, str(tmp_path))
    assert healed == {"NCCL_DEBUG": "WARN"} and note == ""
