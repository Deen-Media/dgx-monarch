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


def test_an_exclusion_holds_only_while_an_interface_it_allows_is_up(tmp_path):
    """With the one allowed interface down, the repair takes the excluded rails and says which."""
    from pathlib import Path

    root = _fake_sysfs(tmp_path, {"mlx5_0": "rail0", "mlx5_1": "rail1"}, up={"rail0", "rail1"})
    allowed = tmp_path / "class" / "net" / "eth7"
    allowed.mkdir()
    (allowed / "operstate").write_text("down\n")
    env = {"NCCL_SOCKET_IFNAME": "^rail", "UCX_NET_DEVICES": "eth7", "NCCL_IB_HCA": "^mlx5"}

    healed, note = fixup_fabric_ifaces(env, root)

    assert healed == {"NCCL_SOCKET_IFNAME": "rail0", "UCX_NET_DEVICES": "rail0", "NCCL_IB_HCA": "mlx5_0,mlx5_1"}
    assert "'^rail' is not up" in note and "rail0" in note and "rail1" in note
    guide = (Path(__file__).parents[1] / "docs" / "CLUSTER.md").read_text(encoding="utf-8")
    assert "exclusion holds only while an interface it allows is up" in " ".join(guide.split())

    (allowed / "operstate").write_text("up\n")
    assert fixup_fabric_ifaces(env, root) == (env, "")


def _probe(selector, root):
    import os

    from dgx_monarch import fabric_rails

    scope = {"os": os}
    exec(fabric_rails.probe_source(selector, root), scope)  # noqa: S102  the doctor runs this source remotely
    return scope["iface"]


@pytest.mark.parametrize("selector, state", [("tun0", "up"), ("^eth,rail,lo", "up"), ("lo", "not up"),
                                             ("=lo,eth8", "not up"), ("bond", "absent")])
def test_an_interface_that_reports_no_state_is_usable_and_loopback_is_not(tmp_path, selector, state):
    """A tunnel reads "unknown" while it works. The repair and the doctor's probe agree on each case.

    The bonding module's plain file stands among the interfaces here, as it does on a host that has it.
    """
    root = _selector_sysfs(tmp_path, down={"eth8"})
    for name in ("tun0", "lo"):
        (tmp_path / "class" / "net" / name).mkdir()
        (tmp_path / "class" / "net" / name / "operstate").write_text("unknown\n")
    (tmp_path / "class" / "net" / "bonding_masters").write_text("")
    env = {"NCCL_SOCKET_IFNAME": selector, "NCCL_IB_HCA": "mlx5_9"}
    healed, note = fixup_fabric_ifaces(env, root)
    assert (healed == env and not note) is (state == "up")
    assert state == "up" or f"{selector!r} is {state}" in note
    assert _probe(selector, root) == {"not up": "down"}.get(state, state)
    assert detect_roce_rails(root) == [("rail0", "roce0")]


@pytest.mark.parametrize("selector, state", [
    ("^docker0,lo", "up"), ("^=lo", "up"), ("eth7", "up"), ("bond", "up"), ("=bond0", "up"),
    ("bonding", "absent"), ("^eth,rail,bond0", "absent"), ("", "unset"),
])
def test_the_doctors_probe_reads_a_host_that_has_the_bonding_module(tmp_path, selector, state):
    """The module's plain file is no interface: neither the probe nor the repair counts it as one."""
    root = _selector_sysfs(tmp_path)
    net = tmp_path / "class" / "net"
    (net / "bonding_masters").write_text("bond0\n")
    (net / "bond0").mkdir()
    (net / "bond0" / "operstate").write_text("up\n")
    assert _probe(selector, root) == state
    note = fixup_fabric_ifaces({"NCCL_SOCKET_IFNAME": selector}, root)[1]
    assert (f"{selector!r} is absent" in note) if state == "absent" else note == ""


@pytest.mark.parametrize("selector", ["eth", "eth7,eth8", "^rail"])
def test_one_interface_that_is_up_behind_one_that_is_down_is_enough(tmp_path, selector):
    """NCCL takes the one that works, so neither the repair nor the probe stops at the first name."""
    root = _selector_sysfs(tmp_path, down={"eth7"})
    env = {"NCCL_SOCKET_IFNAME": selector, "NCCL_IB_HCA": "mlx5_9"}
    assert fixup_fabric_ifaces(env, root) == (env, "")
    assert _probe(selector, root) == "up"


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


# An Ethernet port reads DOWN and Disabled with its cable out and after a failed link training alike.
# INIT with LinkUp is InfiniBand with no subnet manager.
_UP, _DEAD, _NO_LINK = ("4: ACTIVE", "5: LinkUp"), ("1: DOWN", "3: Disabled"), ("1: DOWN", "2: Polling")
_INIT = ("2: INIT", "5: LinkUp")
_BOTH_CAUSES = ("check the QSFP cable and the port at the other end first; if both are good, the rail failed link "
                "training at boot, and only a reboot of the box it is down on")


@pytest.mark.parametrize(
    ("profile", "ports", "status", "said", "not_said"),
    [
        # One rail is all a generic profile names, so one ACTIVE rail is healthy.
        ("generic-roce", {"mlx5_0": _UP}, "OK", "1 ACTIVE (mlx5_0)", "reboot"),
        ("generic-ib", {"mlx5_0": _UP}, "OK", "1 ACTIVE (mlx5_0)", "reboot"),
        ("dgx-spark-pair", {"rail0": _UP, "rail1": _UP}, "OK", "2 ACTIVE", "reboot"),
        # The reading cannot tell a missing cable from a failed training, so the row names both, in that order.
        ("dgx-spark-pair", {"rail0": _UP, "rail1": _DEAD}, "WARN", _BOTH_CAUSES, "subnet manager"),
        ("dgx-spark-pair", {"rail0": _UP, "rail1": _NO_LINK}, "WARN", _BOTH_CAUSES, "subnet manager"),
        ("dgx-spark-pair", {"rail0": _DEAD, "rail1": _DEAD}, "FAIL", _BOTH_CAUSES, "subnet manager"),
        # A link that is up needs no cable and no reboot.
        ("dgx-spark-pair", {"rail0": _UP, "rail1": _INIT}, "WARN", "no subnet manager runs", "eboot"),
        # Also beside as many ACTIVE rails as the profile needs.
        ("generic-ib", {"mlx5_0": _UP, "mlx5_1": _INIT}, "WARN", "(mlx5_1) have a link but are not ACTIVE", "eboot"),
        ("generic-ib", {"mlx5_0": _INIT}, "FAIL", "no subnet manager runs", "eboot"),
        ("generic-ib", {"mlx5_0": _INIT}, "FAIL", "have a link but are not ACTIVE", "cable"),
        ("dgx-spark-pair", {}, "FAIL", "no RDMA devices visible", "cables"),
    ],
)
def test_the_rail_row_follows_the_profile_and_the_physical_link(
    tmp_path, monkeypatch, profile, ports, status, said, not_said,
):
    """Read through doctor's own row, with this host's sysfs replaced by the test's."""
    import builtins
    import glob
    from types import SimpleNamespace

    from dgx_monarch.cli import doctor, doctor_probes
    from dgx_monarch.config import ClusterConfig, HostConfig

    for device, (state, phys) in ports.items():
        port = tmp_path / "class" / "infiniband" / device / "ports" / "1"
        port.mkdir(parents=True)
        (port / "state").write_text(f"{state}\n")
        (port / "phys_state").write_text(f"{phys}\n")
    real_glob, real_open = glob.glob, builtins.open

    def inside(path):
        return str(path).replace("/sys/", f"{tmp_path}/", 1) if str(path).startswith("/sys/") else path

    monkeypatch.setattr(glob, "glob", lambda pattern, **kw: [
        found.replace(f"{tmp_path}/", "/sys/", 1) for found in real_glob(inside(pattern), **kw)])
    monkeypatch.setattr(builtins, "open", lambda path, *args, **kw: real_open(inside(path), *args, **kw))
    quiet = lambda *_args: ("ok", "other", "")  # noqa: E731
    monkeypatch.setattr(doctor, "doctor_probes", SimpleNamespace(
        **{name: quiet for name in dir(doctor_probes) if name.endswith("_row")}))
    config = ClusterConfig(
        hosts=(HostConfig("w1", "tcp://192.0.2.1:26600"), HostConfig("w2", "tcp://192.0.2.2:26600")),
        fabric_profile=profile)
    row = next(row for row in doctor._spark_health_rows(config) if row["name"] == "RDMA rails")
    assert row["status"] == {"OK": doctor._OK, "WARN": doctor._WARN, "FAIL": doctor._FAIL}[status]
    assert said in row["detail"] and not_said not in row["detail"]


def test_a_named_rail_never_lowers_what_a_spark_pair_needs():
    from dgx_monarch.fabric_rails import expected_rdma_rails

    assert expected_rdma_rails("dgx-spark-pair", {"NCCL_IB_HCA": "rail0"}) == 2
    assert expected_rdma_rails("generic-roce", {"NCCL_IB_HCA": "=rail0,rail1,rail2"}) == 3
    assert expected_rdma_rails("generic-roce", {"NCCL_IB_HCA": "^rail0"}) == 1
