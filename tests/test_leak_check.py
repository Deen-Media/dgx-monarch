"""Tests for tools/leak_check.py, which scans tracked files' working-tree bytes for private values."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock, call

import pytest

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dgxm_tools_leak_check", REPO / "tools" / "leak_check.py"
)
assert SPEC and SPEC.loader
leak_check = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = leak_check
SPEC.loader.exec_module(leak_check)


def _ascii(*codes: int) -> bytes:
    return bytes(codes)


def _empty_allowlist() -> str:
    return "version = 1\nallow = []\n"


def _init_repo(
    root: Path,
    files: dict[str, str | bytes],
    *,
    allowlist: str | None = None,
) -> Path:
    subprocess.run(
        ["git", "init", "-q"],
        cwd=root,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    allowlist_path = root / "tools" / "leak_allowlist.toml"
    allowlist_path.parent.mkdir(parents=True, exist_ok=True)
    allowlist_path.write_text(allowlist or _empty_allowlist(), encoding="utf-8")
    subprocess.run(
        ["git", "add", "-A"],
        cwd=root,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return allowlist_path


def _finding_keys(result) -> set[tuple[str, int, str]]:
    return {(item.path, item.line, item.rule) for item in result.findings}


def test_structural_workstation_residue_rules_need_no_private_literals(tmp_path: Path):
    rig_hostname = b"edge" + b"compute-a1b2"
    private_home = b"/home/" + b"project-owner"
    custom_key = b"id_ed25519_" + b"cluster-admin"
    allowlist = _init_repo(
        tmp_path,
        {
            "notes.txt": b"host=" + rig_hostname + b" home=" + private_home + b"\n",
            os.fsdecode(custom_key): b"fixture\n",
        },
    )

    result = leak_check.scan_repository(tmp_path, allowlist)
    keys = _finding_keys(result)

    assert keys == {
        (os.fsdecode(custom_key), 1, "key-filename"),
        ("notes.txt", 1, "private-home"),
        ("notes.txt", 1, "rig-hostname"),
    }


@pytest.mark.parametrize(
    "path",
    (
        b"/home/user/ComfyUI",
        b"/home/u/ComfyUI",
        b"/home/alice/ComfyUI",
        b"/home/operator/ComfyUI",
        b"/home/worker/ComfyUI",
        b"/home/example/ComfyUI",
        b"/home/runner/ComfyUI",
        b"/Users/user/ComfyUI",
        b"C:\\Users\\user\\ComfyUI",
        b"c:/users/user/ComfyUI",
        b"\\\\example-host\\Users\\operator\\ComfyUI",
        b"/home/operator?credential=redacted",
        b'quoted=/home/alice"',
    ),
)
def test_documented_placeholder_home_paths_are_not_findings(path: bytes):
    assert "private-home" not in {
        item.rule for item in leak_check.scan_bytes("fixture.txt", path)
    }


@pytest.mark.parametrize(
    "path",
    (
        b"D:/Users/" + b"project-owner" + b"/ComfyUI",
        b"\\\\build-host\\Users\\" + b"project-owner" + b"\\ComfyUI",
        json.dumps("C:\\Users\\" + "project-owner").encode(),
        json.dumps("\\\\build-host\\Users\\" + "project-owner").encode(),
        json.dumps(json.dumps("\\\\build-host\\Users\\" + "project-owner")).encode(),
    ),
)
def test_non_placeholder_windows_home_paths_are_findings(path: bytes):
    assert "private-home" in {
        item.rule for item in leak_check.scan_bytes("fixture.txt", path)
    }


# What a sentence, a list, a quoted string or a log line puts behind an address.
_AFTER_AN_ADDRESS = (b"", b".", b". Next", b"...", b",", b";", b":", b")", b"]", b"}", b">", b"'", b'"',
                     b"-", b" - next", b"_", b"%", b"%0A", b"+", b"/", b"?", b"!", b"\n", b"\\n", b"|")


@pytest.mark.parametrize("after", _AFTER_AN_ADDRESS)
def test_an_address_is_found_whatever_stands_behind_it(after: bytes):
    address = b"person" + b"@" + b"mail.company.io"
    findings = leak_check.scan_bytes("fixture.txt", b"Write to " + address + after)

    assert [(item.rule, item.matched) for item in findings] == [("email-address", address)]


@pytest.mark.parametrize("domain", [b"example.com.company.io", b"example.com-company.io", b"example.company.io"])
def test_a_domain_that_only_opens_like_a_reserved_one_is_a_finding(domain: bytes):
    address = b"person" + b"@" + domain
    findings = leak_check.scan_bytes("fixture.txt", address + b".")

    assert [(item.rule, item.matched) for item in findings] == [("email-address", address)]


def test_plain_default_ssh_key_filename_is_not_a_finding():
    default_key = b"~/.ssh/" + b"id_ed25519"

    assert "key-filename" not in {
        item.rule for item in leak_check.scan_bytes("fixture.txt", default_key)
    }


@pytest.mark.parametrize(
    "address",
    (
        b"user@example.com",
        b"user@subdomain.example.net",
        b"user@example.org",
        b"user@docs.invalid",
        b"user@docs.test",
        b"user@docs.example",
        b"USER@EXAMPLE.COM",
    ),
)
def test_reserved_example_email_domains_are_not_findings(address: bytes):
    for after in (*_AFTER_AN_ADDRESS, b"-style", b"-style.", b"-based address."):
        assert "email-address" not in {
            item.rule for item in leak_check.scan_bytes("fixture.txt", b"mail " + address + after)}, after
    assert "email-address" not in {
        item.rule for item in leak_check.scan_bytes("fixture.txt", address)
    }


def test_scanner_source_uses_structural_rules_not_encoded_private_constants():
    source = (REPO / "tools" / "leak_check.py").read_text()

    for obsolete in (
        "_PRIVATE_HOST_PREFIX",
        "_PRIVATE_HOST_IDS",
        "_PRIVATE_HOME =",
        "\n_PRIVATE_KEY_FILENAME =",
        "known-private values",
    ):
        assert obsolete not in source


def test_unrelated_short_hex_values_are_not_machine_identity_findings():
    data = b"build a1b2 palette c3d4f5 revision deadbeef"

    assert not {item.rule for item in leak_check.scan_bytes("fixture.txt", data)} & {
        "rig-hostname",
        "short-host-id",
    }


def test_custom_private_key_filename_is_caught_in_a_path(tmp_path: Path):
    private_filename = b"id_ed25519_" + b"deployment"
    relative = os.fsdecode(private_filename)
    allowlist = _init_repo(tmp_path, {relative: "fixture\n"})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert (relative, 1, "key-filename") in _finding_keys(result)


def test_rig_style_hostname_requires_a_machine_prefix_and_hex_suffix():
    hostname = b"spark" + b"station-fa1e"
    findings = leak_check.scan_bytes("fixture.txt", hostname)

    assert {item.rule for item in findings} == {"rig-hostname"}
    assert not any(
        item.rule == "rig-hostname"
        for item in leak_check.scan_bytes(
            "fixture.txt",
            b"spark-a spark-1 edge-case spark-interface spark-cafe dgx-monarch",
        )
    )


# Private addresses, built here so that this file holds none as text.
RFC1918 = str(ipaddress.ip_network("10.0.0.0/8")[0x010203])
UNIQUE_LOCAL = str(ipaddress.ip_network("fc00::/7")[(1 << 120) + 0x12])
LINK_LOCAL = str(ipaddress.ip_network("fe80::/10")[1])


def _generic_samples() -> tuple[tuple[str, bytes], ...]:
    huggingface_prefix = _ascii(104, 102, 95)
    fine_grained_github_prefix = _ascii(
        103, 105, 116, 104, 117, 98, 95, 112, 97, 116, 95
    )
    aws_access_key_prefix = _ascii(65, 75, 73, 65)
    return (
        ("private-home", b"path=" + b"/home/" + b"project-owner" + b"/x"),
        ("network-address", b"peer=100." + b"89.12.34"),
        ("network-address", b"peer=" + RFC1918.encode()),
        ("network-address", b"peer=[" + LINK_LOCAL.encode() + b"%eth0]"),
        ("email-address", b"owner=" + b"person" + b"@" + b"company.local"),
        ("github-token", b"token=" + b"ghp_" + b"A" * 36),
        ("github-token", b"joined" + b"ghp_" + b"B" * 36),
        (
            "github-fine-grained-token",
            b"token=" + fine_grained_github_prefix + b"A" * 22 + b"_" + b"B" * 59,
        ),
        ("huggingface-token", b"token=" + huggingface_prefix + b"C" * 34),
        ("aws-access-key-id", b"key=" + aws_access_key_prefix + b"D" * 16),
        ("api-key", b"token=" + b"sk-" + b"a1" * 16),
        ("api-key", b"joined" + b"sk-" + b"b2" * 16),
        ("slack-token", b"token=" + b"xoxb-" + b"1234567890-abcdef"),
        ("slack-token", b"token=" + b"xoxc-" + b"1234567890-abcdef"),
        ("slack-token", b"joined" + b"xoxc-" + b"1234567890-abcdef"),
        ("private-key", b"-----BEGIN " + b"PRIVATE KEY-----"),
        (
            "gpu-identifier",
            b"GPU-" + b"01234567-89ab-cdef-0123-456789abcdef",
        ),
        ("gpu-identifier", b"GPU-" + b"01234567-redacted"),
    )


@pytest.mark.parametrize(("rule", "sample"), _generic_samples())
def test_generic_private_value_classes_are_caught(
    tmp_path: Path, rule: str, sample: bytes
):
    allowlist = _init_repo(tmp_path, {"notes with spaces.bin": b"prefix\n" + sample + b"\n"})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert any(
        item.path == "notes with spaces.bin" and item.line == 2 and item.rule == rule
        for item in result.findings
    )


# How a log or a traceback quoted in JSON or in a URL puts a line break, a tab, a colour or a space before a value.
_ESCAPES = (b"\\n", b"\\r\\n", b"\\t", b"\x1b[31m", b"\\u001b[1;31m", b"%20")


@pytest.mark.parametrize("before", _ESCAPES)
def test_a_value_right_after_a_written_escape_is_a_finding(before: bytes):
    samples = [(rule, sample.partition(b"=")[2] or sample) for rule, sample in _generic_samples()]
    samples += [
        ("private-home", b"/Users/" + b"project-owner" + b"/x"),
        ("private-home", b"C:\\Users\\" + b"project-owner"),
        ("rig-hostname", b"spark" + b"station-fa1e"),
        ("key-filename", b"id_ed25519_" + b"deployment"),
    ]
    for rule, sample in samples:
        assert rule in {item.rule for item in leak_check.scan_bytes("x", b"err: x" + before + sample)}, rule


@pytest.mark.parametrize("folder", [b"/var/home/", b"/mnt/c/Users/"])
def test_a_home_below_another_folder_is_a_finding(folder: bytes):
    assert [item.rule for item in leak_check.scan_bytes("x", b"in " + folder + b"project-owner" + b"/x")] == [
        "private-home"]
    for passes in (folder + b"alice/x", b"docs" + folder.removeprefix(b"/var").removeprefix(b"/mnt/c") + b"page"):
        assert not leak_check.scan_bytes("x", b"in " + passes)


def test_new_credential_rules_require_token_boundaries():
    samples = (
        (
            "github-fine-grained-token",
            _ascii(103, 105, 116, 104, 117, 98, 95, 112, 97, 116, 95)
            + b"A" * 22
            + b"_"
            + b"B" * 59,
        ),
        ("huggingface-token", _ascii(104, 102, 95) + b"C" * 34),
        ("aws-access-key-id", _ascii(65, 75, 73, 65) + b"D" * 16),
    )

    for rule, sample in samples:
        assert rule in {item.rule for item in leak_check.scan_bytes("x", b"(" + sample + b")")}
        for boundary in (b"A", b"a", b"_"):
            assert rule not in {
                item.rule for item in leak_check.scan_bytes("x", boundary + sample)
            }
            assert rule not in {
                item.rule for item in leak_check.scan_bytes("x", sample + boundary)
            }


def _addresses(text: str) -> list[str]:
    """What the address rule reports in ``text``."""
    return [finding.matched.decode() for finding in leak_check.scan_bytes("x", text.encode())
            if finding.rule == "network-address"]


# Every private block by name, with the address just below it and just above it.
_BLOCKS = {
    "10.0.0.0/8": ("9.255.255.255", "11.0.0.0"),
    "172.16.0.0/12": ("172.15.255.255", "172.32.0.0"),
    "192.168.0.0/16": ("192.167.255.255", "192.169.0.0"),
    "100.64.0.0/10": ("100.63.255.255", "100.128.0.0"),
    "169.254.0.0/16": ("169.253.255.255", "169.255.0.0"),
    "fc00::/7": ("fbff:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "fe00::"),
    "fe80::/10": ("fe7f:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "fec0::"),
}


@pytest.mark.parametrize(("block", "beside"), _BLOCKS.items())
def test_a_private_block_is_reported_up_to_its_exact_edges(block: str, beside: tuple[str, str]):
    network = ipaddress.ip_network(block)
    first, last = network[0], network[-1]
    assert (str(first - 1), str(last + 1)) == beside

    def spellings(address) -> set[str]:
        return {spelled for text in (str(address), address.exploded) for spelled in (text, text.upper())}

    for address in (first, first + 1, network[network.num_addresses // 2], last - 1, last):
        for text in spellings(address):
            assert _addresses(f"peer {text} lost") == [text]
            assert _addresses(text) == [text]
    for address in (first - 1, last + 1):
        for text in spellings(address):
            assert _addresses(f"peer {text} lost") == [], text


@pytest.mark.parametrize("block", _BLOCKS)
def test_only_the_exact_name_of_a_private_block_passes(block: str):
    """Code and docs may name a range; a part of it or an address in it is reported."""
    network = ipaddress.ip_network(block)
    first, length = str(network[0]), network.prefixlen
    for name in (block, block.upper()):
        assert _addresses(f"any of {name}, or `{name}`.") == []
    for text in (first, f"{first}/{length + 1}", f"{first}/{length - 1}", f"{first}/{length}0"):
        assert _addresses(f"route {text} via") == [first]
    host = str(network[1])
    assert _addresses(f"addr {host}/{length}") == [host]


@pytest.mark.parametrize(("text", "found"), [
    (f"{LINK_LOCAL}%eth0", [f"{LINK_LOCAL}%eth0"]),
    (f"http://[{LINK_LOCAL}%25eth0]:8188", [f"{LINK_LOCAL}%25eth0"]),
    (f"dev {LINK_LOCAL}%enp1s0.", [f"{LINK_LOCAL}%enp1s0"]),
    (f"inet6 {LINK_LOCAL}/64 scope link", [LINK_LOCAL]),
    (f"tcp://[{UNIQUE_LOCAL}]:26600", [UNIQUE_LOCAL]),
    (f"{UNIQUE_LOCAL}:26600", [UNIQUE_LOCAL]),
    (f"addr:{UNIQUE_LOCAL}", [UNIQUE_LOCAL]),
    (f"run.log:12:{LINK_LOCAL} up", [LINK_LOCAL]),
    (f"10:20:30:{LINK_LOCAL} up", [LINK_LOCAL]),
    (f"::error::{LINK_LOCAL} is down", [LINK_LOCAL]),
    (f'"up\\n{LINK_LOCAL}\\n{UNIQUE_LOCAL}"', [LINK_LOCAL, UNIQUE_LOCAL]),
    (f"::ffff:{RFC1918}", [f"::ffff:{RFC1918}"]),
    (f"::FFFF:{0x0A01:x}:{0x0203:x}", [f"::FFFF:{0x0A01:x}:{0x0203:x}"]),
    (f"64:ff9b::{RFC1918}", [RFC1918]),
    (f"{RFC1918}.443 > {RFC1918}.80: ack", [RFC1918, RFC1918]),
    (f"tcp://{RFC1918}:26600", [RFC1918]),
    (f"app1.{RFC1918}.example.test", [RFC1918]),
    (f"{RFC1918},{LINK_LOCAL}\n{UNIQUE_LOCAL}", [RFC1918, LINK_LOCAL, UNIQUE_LOCAL]),
    # A URL's own spellings of a space and a bracket, and the colour code `ip -c` puts first.
    (f"m={RFC1918}+is+down", [RFC1918]),
    (f"peer%20{RFC1918}%20lost", [RFC1918]),
    (f"peer%20{LINK_LOCAL} lost", [LINK_LOCAL]),
    (f"http://%5B{LINK_LOCAL}%5D:26600", [f"{LINK_LOCAL}%5D"]),
    (f"inet6 \x1b[34m{LINK_LOCAL}\x1b[0m/64", [LINK_LOCAL]),
    (f'"\\u001b[1;92m{UNIQUE_LOCAL}\\u001b[0m"', [UNIQUE_LOCAL]),
])
def test_an_address_is_found_in_the_forms_tools_print(text: str, found: list[str]):
    assert _addresses(text) == found


@pytest.mark.parametrize("text", [
    # Versions.
    "v10.1.2.3", "2.10.0.0.1", "v1.10.0.0.1", "10.1.2.3rc1", "10.1.2.3.dev4", "10.1.2.3.post1", "10.1.2.3+cu132",
    "10.1.2.3+rocm6",
    "10.0.22631.4317", "172.0.6778.85", "10.0.0", "10.1.2.300", "2.15.0+cu132",
    # Times, hashes and hardware addresses.
    "2026-12-22T10:20:30.123", "10:20:30:40", "fd" * 32, "fc00" * 10, "fe:80:00:11:22:33",
    "fd:00:11:22:33:44:55:66", ":".join(["fc", "00"] * 8),
    # C++ scopes and Python slices.
    "fd00::Table", "std::fd00::find", "fdcc::bad::cafe", "fc::add", "torch::cuda", "dead::beef",
    "x[::2]", "x[fd::2]", "x[10::-1]", "x[1::]", "x[::fd00]",
    # Documentation, loopback and unspecified addresses, and public ones.
    "192.0.2.1", "198.51.100.1", "203.0.113.1", "2001:db8::1%eth0", "2001:db8:fd00::1", "::ffff:192.0.2.1",
    "127.0.0.1", "0.0.0.0", "::1", "::", "8.8.8.8",  # noqa: S104
])
def test_text_that_only_looks_like_a_private_address_passes(text: str):
    assert _addresses(text) == []
    assert _addresses(f"a {text} b") == []


def test_a_version_mark_hides_no_address_a_version_could_not_be():
    """Versions open with 10 or 172. The other ranges are reported whatever stands beside them."""
    for block in ("192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16"):
        address = str(ipaddress.ip_network(block)[1])
        for text in (f"v{address}", f"1.{address}", f"{address}rc1", f"{address}+cu132"):
            assert _addresses(text) == [address], text


def test_an_address_in_a_path_is_redacted_whole():
    shown = leak_check._display_path(f"192.0.2.1/v10.1.2.3/{LINK_LOCAL}%eth0/{RFC1918}.txt")
    assert shown == "192.0.2.1/v10.1.2.3/[redacted]/[redacted].txt"


def test_only_a_private_address_in_a_file_name_is_a_finding():
    assert leak_check.scan_bytes("notes-192.0.2.1.txt", b"") == []
    finding, = leak_check.scan_bytes(f"notes-{RFC1918}.txt", b"")
    assert finding.is_filename and finding.matched == RFC1918.encode()


@pytest.mark.parametrize("unit", [b"1:", b"1.", b"10.0.0.", b"1::", b"fd00:"])
def test_a_long_run_of_address_parts_is_scanned_in_time_that_grows_with_its_size(unit: bytes):
    """A rejected candidate is looked at again from a later byte, never the whole run."""
    rule = leak_check._RULES_BY_NAME["network-address"]

    def seconds(count: int) -> float:
        data = unit * count
        best = float("inf")
        for _ in range(3):
            start = time.process_time()
            for _match in rule.matches(data):
                pass
            best = min(best, time.process_time() - start)
            if best > 8:
                break
        return best

    whole = seconds(80_000)
    assert whole < 8
    # Eight times the data: linear reads 8, or 16 where the two sizes ran on unlike cores; quadratic 64.
    assert whole < 24 * seconds(10_000) + 0.05


def test_tailnet_cgnat_range_excludes_neighboring_ranges(tmp_path: Path):
    addresses = b"\n".join(
        (
            b"100." + b"64.0.0",
            b"100." + b"72.1.2",
            b"100." + b"127.255.255",
            b"100." + b"63.255.255",
            b"100." + b"128.0.0",
            b"100." + b"72.256.1",
            b"100." + b"72.1.256",
            b"0" + b"100." + b"72.1.2",
            b"100." + b"72.1.255" + b"0",
        )
    )
    allowlist = _init_repo(tmp_path, {"addresses.txt": addresses + b"\n"})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert _finding_keys(result) == {
        ("addresses.txt", 1, "network-address"),
        ("addresses.txt", 2, "network-address"),
        ("addresses.txt", 3, "network-address"),
    }


def test_private_192_168_range_is_detected_structurally(tmp_path: Path):
    private_prefix = b"192." + b"168."
    addresses = b"\n".join(
        (
            private_prefix + b"0.0",
            private_prefix + b"11.42",
            private_prefix + b"255.255",
            b"192." + b"167.255.255",
            b"192." + b"169.0.0",
            private_prefix + b"256.1",
            b"0" + private_prefix + b"11.42",
            private_prefix + b"11.420",
        )
    )
    allowlist = _init_repo(tmp_path, {"addresses.txt": addresses + b"\n"})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert _finding_keys(result) == {
        ("addresses.txt", 1, "network-address"),
        ("addresses.txt", 2, "network-address"),
        ("addresses.txt", 3, "network-address"),
    }


def _fixture_allowlist() -> str:
    return """\
version = 1

[[allow]]
id = "gpu"
rule = "gpu-identifier"
path_glob = "fixtures.txt"
value_glob = "GPU-deadbeef*"
expected_matches = 1
reason = "fictional GPU fixture"

[[allow]]
id = "host"
rule = "machine-hostname"
path_glob = "fixtures.txt"
value_glob = "examplebox-*"
expected_matches = 1
reason = "fictional hostname fixture"
"""


def _safe_fixture_values() -> bytes:
    gpu = b"GPU-" + b"deadbeef-0000-0000-0000-000000000000"
    host = b"examplebox-" + b"f00f"
    return b"\n".join((gpu, host)) + b"\n"


def test_rule_scoped_allowlist_and_untracked_files(tmp_path: Path):
    allowlist = _init_repo(
        tmp_path,
        {"fixtures.txt": _safe_fixture_values()},
        allowlist=_fixture_allowlist(),
    )
    untracked = tmp_path / "untracked.txt"
    untracked.write_bytes(b"ghp_" + b"Z" * 36)

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert result.findings == ()
    assert result.scanned_files == 2


def test_allowlist_does_not_authorize_the_same_value_in_another_path(tmp_path: Path):
    safe_host = b"examplebox-" + b"f00f"
    allowlist_text = """\
version = 1
[[allow]]
id = "host"
rule = "machine-hostname"
path_glob = "fixtures.txt"
value_glob = "examplebox-*"
expected_matches = 1
reason = "one scoped fictional hostname"
"""
    allowlist = _init_repo(
        tmp_path,
        {"fixtures.txt": safe_host, "report.txt": safe_host},
        allowlist=allowlist_text,
    )

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert ("report.txt", 1, "machine-hostname") in _finding_keys(result)


@pytest.mark.parametrize(
    "rule",
    (
        "github-token",
        "github-fine-grained-token",
        "huggingface-token",
        "aws-access-key-id",
        "api-key",
        "slack-token",
        "private-key",
    ),
)
def test_allowlist_rejects_credentials(tmp_path: Path, rule: str):
    credential_allowlist = tmp_path / "credential.toml"
    credential_allowlist.write_text(
        f"""\
version = 1
[[allow]]
id = "credential"
rule = "{rule}"
path_glob = "fixtures.txt"
value_glob = "credential-*"
expected_matches = 1
reason = "must be rejected"
""",
        encoding="utf-8",
    )
    with pytest.raises(leak_check.LeakCheckError, match="non-allowlistable rule"):
        leak_check.load_allowlist(credential_allowlist)


def test_allowlist_rejects_path_globs(tmp_path: Path):
    glob_allowlist = tmp_path / "glob.toml"
    glob_allowlist.write_text(
        _fixture_allowlist().replace('path_glob = "fixtures.txt"', 'path_glob = "*"'),
        encoding="utf-8",
    )
    with pytest.raises(leak_check.LeakCheckError, match="exact repository path"):
        leak_check.load_allowlist(glob_allowlist)


def test_fictional_hostname_rule_does_not_match_unrelated_box_words():
    data = b"sandbox-dead toolbox-face checkbox-acde"

    assert not any(item.rule == "machine-hostname" for item in leak_check.scan_bytes("x", data))


def test_scan_reads_modified_worktree_bytes_not_staged_blob(tmp_path: Path):
    allowlist = _init_repo(tmp_path, {"tracked.txt": "clean\n"})
    private_email = b"person" + b"@" + b"company.local"
    (tmp_path / "tracked.txt").write_bytes(b"changed\n" + private_email + b"\n")

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert ("tracked.txt", 2, "email-address") in _finding_keys(result)


def test_invalid_utf8_binary_is_scanned_with_byte_line_numbers(tmp_path: Path):
    private_token = b"xoxp-" + b"1234567890-abcdef"
    allowlist = _init_repo(tmp_path, {"asset.bin": b"\xff\xfe\n" + private_token})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert ("asset.bin", 2, "slack-token") in _finding_keys(result)


def test_cli_reports_location_and_rule_without_echoing_value(tmp_path: Path, capsys):
    private_email = b"person" + b"@" + b"company.local"
    allowlist = _init_repo(tmp_path, {"secrets.txt": b"safe\n" + private_email + b"\n"})

    rc = leak_check.main(
        ["--root", str(tmp_path), "--allowlist", str(allowlist)]
    )
    captured = capsys.readouterr()

    assert rc == 1
    assert "secrets.txt:2:" in captured.err
    assert "leak-check[email-address]" in captured.err
    assert "(filename)" not in captured.err
    assert private_email.decode() not in captured.err
    assert captured.out == ""


def test_cli_redacts_a_credential_bearing_filename(tmp_path: Path, capsys):
    private_token = b"ghp_" + b"R" * 12 + b"S" * 24
    relative = os.fsdecode(private_token + b".txt")
    allowlist = _init_repo(tmp_path, {relative: "clean\n"})

    rc = leak_check.main(["--root", str(tmp_path), "--allowlist", str(allowlist)])
    captured = capsys.readouterr()

    assert rc == 1
    assert private_token.decode() not in captured.err
    assert "ghp_" not in captured.err
    assert private_token[-12:].decode() not in captured.err
    assert "[redacted].txt:1:1 (filename): leak-check[github-token]" in captured.err


def test_displayed_absolute_path_redacts_a_non_placeholder_home():
    private_home = b"/home/" + b"project-owner"
    displayed = leak_check._display_path(os.fsdecode(private_home + b"/repo/file.txt"))

    assert os.fsdecode(private_home) not in displayed
    assert displayed.startswith("[redacted]/")


def test_allowlist_count_drift_fails_closed_with_locations(tmp_path: Path):
    safe_host = b"examplebox-" + b"f00f"
    allowlist_text = """\
version = 1
[[allow]]
id = "host"
rule = "machine-hostname"
path_glob = "fixtures.txt"
value_glob = "examplebox-*"
expected_matches = 1
reason = "one fictional hostname"
"""
    allowlist = _init_repo(
        tmp_path,
        {"fixtures.txt": safe_host + b"\n" + safe_host + b"\n"},
        allowlist=allowlist_text,
    )

    with pytest.raises(leak_check.LeakCheckError, match="matched 2 candidate") as exc_info:
        leak_check.scan_repository(tmp_path, allowlist)

    assert "fixtures.txt:1:" in str(exc_info.value)
    assert "fixtures.txt:2:" in str(exc_info.value)


def test_allowlist_identifier_is_not_echoed_by_count_errors(tmp_path: Path):
    private_id = "private-entry"
    safe_host = b"examplebox-" + b"f00f"
    allowlist_text = f"""\
version = 1
[[allow]]
id = "{private_id}"
rule = "machine-hostname"
path_glob = "fixtures.txt"
value_glob = "examplebox-*"
expected_matches = 2
reason = "force a count error"
"""
    allowlist = _init_repo(
        tmp_path,
        {"fixtures.txt": safe_host},
        allowlist=allowlist_text,
    )

    with pytest.raises(leak_check.LeakCheckError, match="allowlist entry 1") as exc_info:
        leak_check.scan_repository(tmp_path, allowlist)

    assert private_id not in str(exc_info.value)


@pytest.mark.parametrize("version", ("true", "1.0", '"1"'))
def test_allowlist_version_requires_exact_integer_one(tmp_path: Path, version: str):
    path = tmp_path / "allowlist.toml"
    path.write_text(f"version = {version}\nallow = []\n", encoding="utf-8")

    with pytest.raises(leak_check.LeakCheckError, match="unsupported version; set version = 1"):
        leak_check.load_allowlist(path)


def test_non_utf8_allowlist_uses_controlled_cli_error(tmp_path: Path, capsys):
    allowlist = _init_repo(tmp_path, {"clean.txt": "clean\n"})
    allowlist.write_bytes(b"\xff\xfe")

    rc = leak_check.main(["--root", str(tmp_path), "--allowlist", str(allowlist)])
    captured = capsys.readouterr()

    assert rc == 2
    assert "allowlist must be UTF-8 text" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("case", ["clean link, private file", "private link, no file", "both clean"])
def test_a_links_own_text_is_scanned_and_the_file_it_names_is_not(tmp_path: Path, case: str):
    """Git stores the text of a link. The file it names lies outside the repository and is not shipped."""
    root = tmp_path / "repository"
    root.mkdir()
    target = "../outside.txt"
    if case == "private link, no file":
        target = f"../{RFC1918}/share.txt"
    else:
        private = case == "clean link, private file"
        (tmp_path / "outside.txt").write_bytes(b"token = " + _secret() + b"\n" if private else b"nothing\n")
        assert bool(leak_check.scan_bytes("outside.txt", (tmp_path / "outside.txt").read_bytes())) is private
    os.symlink(target, root / "linked.txt")
    allowlist = _init_repo(root, {})

    result = leak_check.scan_repository(root, allowlist)

    # A followed link finds the token, or cannot read the missing file; a skipped one misses the address.
    assert [(item.path, item.rule, item.matched) for item in result.findings] == (
        [("linked.txt", "network-address", RFC1918.encode())] if case == "private link, no file" else [])


def test_missing_tracked_file_is_an_error(tmp_path: Path):
    allowlist = _init_repo(tmp_path, {"gone.txt": "clean\n"})
    (tmp_path / "gone.txt").unlink()

    with pytest.raises(leak_check.LeakCheckError, match="cannot read tracked path"):
        leak_check.scan_repository(tmp_path, allowlist)


def _sha256_hex(path: bytes) -> bytes:
    return hashlib.sha256(path).hexdigest().encode("ascii")


_PRIVATE_SITE = (
    b"/home/" + b"project-owner" + b"/venv/lib/python3.12/site-packages/torch/__init__.py"
)


def test_digest_of_a_visible_private_home_path_in_a_fixture_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    private_home = b"/home/" + b"project-owner"
    monkeypatch.setenv("HOME", os.fsdecode(private_home))
    fixture = b'{\n  "origin_sha256": "' + _sha256_hex(private_home) + b'"\n}\n'
    allowlist = _init_repo(tmp_path, {"tests/fixtures/pin.json": fixture})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert _finding_keys(result) == {
        ("tests/fixtures/pin.json", 2, leak_check.PATH_DIGEST_RULE)
    }


def test_path_digest_matches_only_a_whole_lowercase_digest_of_a_private_path():
    digests = leak_check.path_digests({os.fsdecode(_PRIVATE_SITE)})
    token = _sha256_hex(_PRIVATE_SITE)
    data = b"\n".join((
        b"content " + _sha256_hex(b"/opt/venv/torch/__init__.py"),
        b"upper " + token.upper(),
        b"longer " + token + b"0",
        b'"origin_sha256": "' + token + b'"',
    ))

    findings = [
        item for item in leak_check.scan_bytes("pin.json", data, digests)
        if item.rule == leak_check.PATH_DIGEST_RULE
    ]

    assert [(item.line, item.column) for item in findings] == [(4, 19)]
    assert token.decode() not in repr(findings)


@pytest.mark.parametrize(
    "path",
    (b"/home/runner/venv/torch/__init__.py", b"/opt/venv/torch/__init__.py", b"relative/x.py"),
)
def test_placeholder_and_non_home_paths_yield_no_digest(path: bytes):
    assert leak_check.path_digests({os.fsdecode(path)}) == frozenset()


def test_candidates_cover_a_site_directory_and_its_package_origins(tmp_path: Path):
    site = tmp_path / "site-packages"
    package = site / "pkg"
    package.mkdir(parents=True)
    for name in ("__init__.py", "_native.cpython-312-aarch64-linux-gnu.so", "helper.py"):
        (package / name).write_text("")
    (site / "module.py").write_text("")

    candidates = leak_check.candidate_paths([site, tmp_path / "absent"])

    assert {
        str(site), str(package), str(site / "module.py"),
        str(package / "__init__.py"),
        str(package / "_native.cpython-312-aarch64-linux-gnu.so"),
        str(tmp_path / "absent"),
    } <= candidates
    assert str(package / "helper.py") not in candidates


def test_path_digest_rule_cannot_be_allowlisted(tmp_path: Path):
    digest_allowlist = tmp_path / "digest.toml"
    digest_allowlist.write_text(
        _fixture_allowlist().replace('rule = "machine-hostname"', f'rule = "{leak_check.PATH_DIGEST_RULE}"'),
        encoding="utf-8",
    )
    with pytest.raises(leak_check.LeakCheckError, match="unknown rule"):
        leak_check.load_allowlist(digest_allowlist)


@pytest.mark.parametrize("letter", ["p", "o", "u", "s", "r"])
def test_every_github_token_prefix_is_caught(letter: str):
    """`gh auth token` prints an OAuth token, whose prefix the rule did not know."""
    token = b"gh" + letter.encode() + b"_" + b"A1b2" * 9
    assert "github-token" in {item.rule for item in leak_check.scan_bytes("x", b"token: " + token)}
    assert "github-token" in {item.rule for item in leak_check.scan_bytes("x", b"joined" + token)}


@pytest.mark.parametrize("sample", [
    b"gh" + b"x_" + b"A1b2" * 9,   # not a token prefix
    b"gh" + b"o_" + b"A1b2" * 4,   # too short for a token
    b"gh" + b"o-" + b"A1b2" * 9,
])
def test_a_near_token_is_not_a_github_token(sample: bytes):
    assert "github-token" not in {item.rule for item in leak_check.scan_bytes("x", sample)}


def _installation_token(body: bytes) -> bytes:
    return b"gh" + b"s_" + body


def test_an_installation_token_in_the_newer_dotted_form_is_caught():
    """An app id, an underscore and three dotted parts: no run of twenty letters
    and digits follows the prefix, which is all the rule looked for."""
    parts = (b"eyJ" + b"A1b2" * 12, b"eyJ" + b"c3D4-_" * 60, b"E5f6_-" * 14)
    token = _installation_token(b"123456_" + b".".join(parts))
    assert len(token) > 500
    # The whole token is one finding, also when its first part is long enough
    # for the older form of the rule to stop there.
    long_lead = _installation_token(b"A1b2" * 6 + b"_" + b".".join(parts))

    for sample in (token, long_lead):
        for text in (b"token: " + sample + b"\n", b"joined" + sample):
            found = [item for item in leak_check.scan_bytes("x", text) if item.rule == "github-token"]
            assert [item.matched for item in found] == [sample]


def test_the_dotted_installation_form_needs_thirty_six_characters():
    body = b"12345_" + b"a.b-" * 7 + b"ab"
    assert len(body) == 36

    assert "github-token" in {item.rule for item in leak_check.scan_bytes("x", _installation_token(body))}
    assert "github-token" not in {
        item.rule for item in leak_check.scan_bytes("x", _installation_token(body[:-1]))}
    # Only the installation prefix takes the wider set of characters.
    assert "github-token" not in {item.rule for item in leak_check.scan_bytes("x", b"gh" + b"p_" + body)}


def _is_token(text: bytes) -> bool:
    return "github-token" in {item.rule for item in leak_check.scan_bytes("x", text)}


def test_a_long_snake_case_name_is_a_token_only_when_it_holds_a_digit():
    """A word that ends in the prefix's letters, then an underscore and more
    words: the wider set of characters alone read test names as tokens. A name
    of that shape that holds a digit is still a finding, and that false alarm
    is chosen over a miss: every dotted token holds digits, so a rule that let
    a digit pass could let a token pass."""
    words = b"a_clear_against_the_price_it_would_pay"
    assert len(words) >= 36
    name = b"test_a_swap_wei" + _installation_token(words)

    for text in (name, b"def " + name + b"():\n", b"see " + name + b".py.\n"):
        assert not _is_token(text)
    for text in (name + b"_at_world_3", name.replace(b"clear", b"cl3ar")):
        assert _is_token(text)


def test_a_digit_past_the_end_of_the_run_does_not_make_a_name_a_token():
    """The digit must be in the run itself. In the protected test inventory a
    digest follows each name on its line, and a line number follows a name in
    a traceback: a look that crossed the run's end read both as tokens."""
    name = b"test_a_swap_wei" + _installation_token(b"a_clear_against_the_price_it_would_pay")

    for text in (b'"' + name + b'": "1f"\n', name + b" 3\n", name + b"(world=3)\n", name + b"\n7\n"):
        assert not _is_token(text)


def test_a_word_of_twenty_letters_after_the_prefix_is_a_token_with_no_digit():
    """The second false alarm the help names: the older form takes the prefix
    and twenty letters or digits, whatever comes before the prefix."""
    twenty = b"internationalization"
    assert len(twenty) == 20

    assert _is_token(b"test_it_wei" + _installation_token(twenty + b"_costs"))
    assert not _is_token(b"test_it_wei" + _installation_token(twenty[:-1] + b"_costs"))


def test_the_digit_of_the_dotted_form_is_looked_for_in_its_first_128_characters():
    letters = b"AbCd-_.x" * 16
    assert len(letters) == 128

    last = _installation_token(letters[:-1] + b"7" + letters)
    found = [item for item in leak_check.scan_bytes("x", last) if item.rule == "github-token"]
    assert [item.matched for item in found] == [last]
    assert not _is_token(_installation_token(letters + b"7" + letters))


def test_an_installation_token_of_letters_only_is_still_caught():
    """The older form needs no digit: thirty-six letters after the prefix are one."""
    letters = _installation_token(b"AbCd" * 9)

    found = [item for item in leak_check.scan_bytes("x", b"token: " + letters) if item.rule == "github-token"]
    assert [item.matched for item in found] == [letters]
    assert _is_token(b"joined" + letters)


def _names_holding(root: Path, part: bytes) -> set[bytes]:
    """Every function and class name under ``root`` that holds ``part``."""
    named = re.compile(rb"^[ \t]*(?:async[ \t]+def|def|class)[ \t]+(\w*" + re.escape(part) + rb"\w*)", re.MULTILINE)
    names: set[bytes] = set()
    for path in sorted(root.rglob("*.py")):
        names.update(named.findall(path.read_bytes()))
    return names


def test_no_test_name_of_this_repository_reads_as_an_installation_token(tmp_path: Path):
    """Test names here are sentences, and "weighs" is one of their words. A new
    name the rule reads as a token fails here by name, where the tree's own
    leak check would only give a line and a column."""
    prefix = _installation_token(b"")
    planted = b"test_a_swap_wei" + prefix + b"a_clear_against_the_price_of_world_3"
    (tmp_path / "test_planted.py").write_bytes(b"class TestPlanted:\n    async def " + planted + b"(self):\n        pass\n")
    # The walk does find such a name, and the rule does read this one as a token.
    assert _names_holding(tmp_path, prefix) == {planted}
    assert _is_token(planted)

    read_as_tokens = sorted(
        name.decode() for name in _names_holding(REPO / "tests", prefix) if _is_token(name))

    assert read_as_tokens == [], (
        "the leak check reads these names as GitHub installation tokens (the prefix's letters, 36 or more "
        f"characters and a digit): rename them: {read_as_tokens}")


def test_the_help_says_what_the_token_rule_finds_and_its_known_false_alarm(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as stopped:
        leak_check.main(["--help"])

    assert stopped.value.code == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "ghs_ and 36 or more letters, digits, dots, dashes and underscores with a digit among the first 128" in said
    assert ('Its known false alarms are names in which a word ends in "ghs" and is followed by a digit within 128 '
            "characters, or by a run of 20 or more letters and digits: rename them.") in said


def test_the_help_says_how_to_write_a_version_the_address_rule_would_report(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit):
        leak_check.main(["--help"])

    assert ("The network-address rule reads a bare four-part version number in 10.0.0.0/8 or 172.16.0.0/12 as an "
            "address: write it with a leading v. It also reads four numbers run together in SVG path data that "
            "way: put a space between them.") in " ".join(capsys.readouterr().out.split())
    version = str(ipaddress.ip_network("10.0.0.0/8")[0x010203])
    assert _addresses(f"driver {version}") == [version]
    assert _addresses(f"driver v{version}") == []
    assert _addresses(f"M{version}l4") == [version]
    assert _addresses("M{}.{} .{} .{}l4".format(*version.split("."))) == []


def test_a_run_full_of_installation_prefixes_is_scanned_in_time_that_grows_with_its_size():
    """The dotted form looks ahead for its digit. With no bound on that look,
    each prefix in a long run with no digit read the rest of the run again."""
    prefix = _installation_token(b"")

    def seconds(prefixes: int) -> float:
        data = prefix * prefixes
        best = float("inf")
        for _ in range(3):
            start = time.process_time()
            assert leak_check.scan_bytes("x", data) == []
            best = min(best, time.process_time() - start)
            if best > 8:
                break
        return best

    # With no bound this small run alone took four seconds, and each doubling four times longer.
    assert seconds(20_000) < 1
    whole = seconds(800_000)
    assert whole < 8
    # Eight times the data: linear reads 8, or 16 where the two sizes ran on unlike cores; quadratic 64.
    assert whole < 24 * seconds(100_000) + 0.05


def test_a_file_of_many_empty_members_is_read_in_time_that_grows_with_its_size():
    """Each member once copied all that followed it, so a small file of many
    members could hold the check for longer than its job may run."""
    empty = gzip.compress(b"", mtime=0)

    def seconds(members: int) -> float:
        data = empty * members
        best = float("inf")
        for _ in range(3):
            start = time.process_time()
            assert leak_check.uncompressed_layers("many.gz", data) == [b""]
            best = min(best, time.process_time() - start)
            if best > 8:
                break
        return best

    whole = seconds(320_000)
    assert whole < 8
    # Eight times the data: linear reads 8, or 16 where the two sizes ran on unlike cores; quadratic 64.
    assert whole < 24 * seconds(40_000) + 0.05


def _secret() -> bytes:
    return b"xoxp-" + b"1234567890-abcdef"


def test_a_private_value_inside_a_compressed_file_is_a_finding(tmp_path: Path, capsys):
    """The scan read a compressed file's bytes as they lie on disk, where the
    text inside does not appear."""
    packed = gzip.compress(b"cell,host\nfirst,ok\nsecond," + _secret() + b"\n", mtime=0)
    assert _secret() not in packed
    allowlist = _init_repo(tmp_path, {"reports/cells.csv.gz": packed, "plain.txt": b"nothing\n"})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert [(item.path, item.line, item.column, item.rule) for item in result.findings] == [
        ("reports/cells.csv.gz", 3, 8, "slack-token")]
    assert leak_check.main(["--root", str(tmp_path), "--allowlist", str(allowlist)]) == 1
    printed = capsys.readouterr().err
    assert "reports/cells.csv.gz:3:8 (uncompressed): leak-check[slack-token]" in printed
    assert _secret().decode() not in printed


def test_compressed_data_is_known_by_its_first_bytes_not_by_its_name(tmp_path: Path):
    packed = gzip.compress(b"safe\n" + _secret() + b"\n", mtime=0)
    allowlist = _init_repo(tmp_path, {
        "asset.bin": packed,
        # A plain text file with the suffix is read as the text it is.
        "notes.gz": b"only words\n",
    })

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert _finding_keys(result) == {("asset.bin", 2, "slack-token")}


def test_every_member_and_every_layer_of_a_compressed_file_is_read(tmp_path: Path):
    two_members = gzip.compress(b"first member\n", mtime=0) + gzip.compress(_secret() + b"\n", mtime=0)
    nested = gzip.compress(gzip.compress(b"a\nb\n" + _secret() + b"\n", mtime=0), mtime=0)
    allowlist = _init_repo(tmp_path, {"members.gz": two_members, "nested.gz": nested})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert _finding_keys(result) == {("members.gz", 2, "slack-token"), ("nested.gz", 3, "slack-token")}


@contextlib.contextmanager
def _within(seconds: float):
    """Fail the test when the code inside is still running after ``seconds``.

    A reader that no longer sees the end of its data loops for ever, and a
    test that hangs holds its CI job until the job's own time limit."""
    def still_running(signum, frame):
        raise AssertionError(f"still running after {seconds} seconds")

    before = signal.getsignal(signal.SIGALRM)
    if before != signal.SIG_DFL or any(signal.getitimer(signal.ITIMER_REAL)):
        raise RuntimeError("cannot bound this test while SIGALRM or ITIMER_REAL is in use")
    try:
        signal.signal(signal.SIGALRM, still_running)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        except OSError:
            # Cancel our one-shot alarm before restoring the default action.
            signal.alarm(0)
            raise
        finally:
            signal.signal(signal.SIGALRM, before)


@pytest.mark.parametrize("occupied", ["timer", "interval", "handler", "ignored"])
def test_time_bound_leaves_an_occupied_alarm_untouched(monkeypatch, occupied):
    handler = {"handler": object(), "ignored": signal.SIG_IGN}.get(occupied, signal.SIG_DFL)
    timer = {"timer": (2.0, 0.0), "interval": (2.0, 1.0)}.get(occupied, (0.0, 0.0))
    fake = Mock(spec=signal, SIGALRM=signal.SIGALRM, ITIMER_REAL=signal.ITIMER_REAL,
                SIG_DFL=signal.SIG_DFL, SIG_IGN=signal.SIG_IGN)
    fake.getsignal.return_value = fake.signal.return_value = handler
    fake.getitimer.return_value = timer
    monkeypatch.setattr(sys.modules[__name__], "signal", fake)
    with pytest.raises(RuntimeError, match=r"SIGALRM|ITIMER_REAL"):
        with _within(3):
            pytest.fail("replaced a caller's alarm")
    fake.signal.assert_not_called()
    fake.setitimer.assert_not_called()


@pytest.mark.parametrize("failure", ["body", "arm", "cancel"])
def test_time_bound_restores_the_alarm_handler_on_errors(monkeypatch, failure):
    fake = Mock(spec=signal, SIGALRM=signal.SIGALRM, ITIMER_REAL=signal.ITIMER_REAL,
                SIG_DFL=signal.SIG_DFL, SIG_IGN=signal.SIG_IGN)
    fake.getsignal.return_value = fake.signal.return_value = signal.SIG_DFL
    fake.getitimer.return_value = (0.0, 0.0)
    if failure == "arm":
        fake.setitimer.side_effect = [OSError("arm"), None]
    elif failure == "cancel":
        fake.setitimer.side_effect = [None, OSError("cancel")]
    monkeypatch.setattr(sys.modules[__name__], "signal", fake)
    with pytest.raises(OSError, match=failure):
        with _within(3):
            if failure == "body":
                raise OSError("body")
    handler = fake.signal.call_args_list[0].args[1]
    assert fake.signal.call_args_list == [
        call(signal.SIGALRM, handler), call(signal.SIGALRM, signal.SIG_DFL)]
    assert fake.setitimer.call_args_list[0] == call(signal.ITIMER_REAL, 3)
    if failure != "arm":
        assert fake.setitimer.call_args_list[-1] == call(signal.ITIMER_REAL, 0)
    with pytest.raises(AssertionError, match="still running"):
        handler(signal.SIGALRM, None)


def _pack(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


def test_empty_lines_do_not_multiply_scan_memory():
    """Equal expanded sizes and no matches isolate the cost of line tracking."""
    # A reset in the test process would erase a caller's traced peak.
    probe = r"""
import gc, gzip, runpy, sys, tracemalloc

scan_file = runpy.run_path(sys.argv[1])["scan_file"]
size = int(sys.argv[2])
gc.disable()
tracemalloc.start()
for byte in (b" ", b"\n"):
    packed = gzip.compress(byte * size, mtime=0)
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    findings = scan_file("lines.gz", packed)
    high = tracemalloc.get_traced_memory()[1]
    assert not findings
    print(high - before)
"""
    size = 64 * 1024
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", probe, REPO / "tools/leak_check.py", str(size)],
        check=True, stdout=subprocess.PIPE, timeout=20,
    )
    sparse, dense = map(int, result.stdout.splitlines())
    # Allow two extra copies of the data. An offset per line costs much more.
    assert dense <= sparse + 2 * size


@pytest.mark.parametrize("compressed", [False, True])
def test_scan_keeps_byte_positions_and_rule_order_across_repeated_lines(compressed):
    host = b"examplebox-" + b"abcd"
    path = host.decode() + ".txt"
    token = _secret()
    digest = _sha256_hex(_PRIVATE_SITE)
    row = "é".encode() + host + host + b"\n"
    first = token + b" " + token + b"\n" + row * 2 + _sha256_hex(b"clean") + b"\n"
    second = digest + b"\n" * 4096 + token + b"\n " + digest
    data = first + second
    if compressed:
        data = _pack(first + second[:8]) + _pack(second[8:])
    found = leak_check.scan_file(path, data, frozenset({digest}))
    assert [(f.rule, f.line, f.column, f.matched) for f in found] == [
        ("machine-hostname", 1, 1, host),
        ("machine-hostname", 2, 3, host),
        ("machine-hostname", 2, 18, host),
        ("machine-hostname", 3, 3, host),
        ("machine-hostname", 3, 18, host),
        ("slack-token", 1, 1, token),
        ("slack-token", 1, len(token) + 2, token),
        ("slack-token", 4101, 1, token),
        (leak_check.PATH_DIGEST_RULE, 5, 1, digest),
        (leak_check.PATH_DIGEST_RULE, 4102, 2, digest),
    ]
    assert found[0].is_filename and not found[0].uncompressed
    assert all(not f.is_filename and f.uncompressed == compressed for f in found[1:])
    allowance = leak_check.Allowance(1, "host", "machine-hostname", path, "examplebox-*", 5, "fixture")
    assert leak_check._apply_allowlist(found, (allowance,)) == (
        found[5], found[6], found[8], found[7], found[9],
    )


@pytest.mark.parametrize("layout", [
    "plain then nested", "nested then plain", "split header", "split body",
    "split text", "split inner text", "two layers down",
])
def test_mixed_members_preserve_nested_and_cross_member_findings(layout):
    token = _secret()
    nested = _pack(token)
    plain = _pack(b"safe\n")
    if layout == "plain then nested":
        packed = plain + _pack(nested)
    elif layout == "nested then plain":
        packed = _pack(nested) + plain
    elif layout in ("split header", "split body"):
        at = 1 if layout == "split header" else len(nested) // 2
        packed = plain + _pack(nested[:at]) + bytes(32) + _pack(nested[at:])
    elif layout == "split text":
        packed = plain + _pack(token[:4]) + _pack(token[4:])
    elif layout == "split inner text":
        packed = plain + _pack(_pack(token[:4])) + _pack(_pack(token[4:]))
    else:
        packed = _pack(plain + _pack(nested))
    assert token not in packed
    with _within(20):
        findings = leak_check.scan_file("payload.bin", packed)
    assert [(item.rule, item.matched, item.uncompressed) for item in findings] == [("slack-token", token, True)]


@pytest.mark.parametrize(("padding", "prefix"), [(0, 0), (1, 0), (0, 1), (1, 1), (25, 9)])
@pytest.mark.parametrize("split", [False, True])
def test_padding_can_touch_the_leading_zeros_of_the_next_plain_member(padding, prefix, split):
    inside = b"inner\n" + _secret()
    nested = _pack(inside)
    start = _pack(nested[:3]) if split else b""
    rest = nested[3:] if split else nested
    payload = start + _pack(rest + bytes(padding)) + _pack(b"") + _pack(bytes(prefix) + b"plain")
    with _within(20):
        findings = leak_check.scan_file("mixed.gz", payload)
    assert [(item.line, item.rule, item.uncompressed) for item in findings] == [(2, "slack-token", True)]


def test_padded_adjacent_nested_members_still_share_a_match():
    token = _secret()
    payload = _pack(_pack(token[:6]) + bytes(7)) + _pack(b"") + _pack(_pack(token[6:]))
    findings = leak_check.scan_file("mixed.gz", payload)
    assert [(item.matched, item.uncompressed) for item in findings] == [(token, True)]


@pytest.mark.parametrize("damage", ["junk after padding", "bad trailer", "missing trailer"])
def test_a_new_outer_member_does_not_excuse_bad_inner_data(damage):
    nested = _pack(b"inner")
    if damage == "junk after padding":
        nested += bytes(4) + b"x"
    elif damage == "bad trailer":
        nested = nested[:-8] + bytes(8)
    else:
        nested = nested[:-8]
    payload = _pack(nested) + _pack(b"") + _pack(b"\0plain")
    with _within(20), pytest.raises(leak_check.LeakCheckError, match=r"mixed\.gz"):
        leak_check.scan_file("mixed.gz", payload)


@pytest.mark.parametrize("damage", ["short", "corrupt", "deep", "large"])
def test_an_unreadable_nested_member_after_plain_text_is_an_error(monkeypatch, damage):
    plain = _pack(b"safe\n")
    nested = _pack(b"a" * 500)
    if damage == "short":
        nested = nested[:-1]
    elif damage == "corrupt":
        nested = nested[:-8] + bytes(8)
    elif damage == "deep":
        for _ in range(leak_check.MAX_COMPRESSED_LAYERS - 1):
            nested = _pack(nested)
    else:
        monkeypatch.setattr(leak_check, "MAX_UNCOMPRESSED_BYTES", 1000)
        # Separate nested streams at the same depth share their byte limit.
        assert not leak_check.scan_file("mixed.bin", plain + _pack(nested) + plain + _pack(nested))
        plain += _pack(_pack(b"a" * 501)) + plain
    with _within(20), pytest.raises(leak_check.LeakCheckError, match=r"mixed\.bin"):
        leak_check.scan_file("mixed.bin", plain + _pack(nested))


def test_a_newline_after_the_last_member_stops_the_check():
    """Only zero bytes are padding. Any other byte after a member must start
    another member, and one that does not is a file not read whole."""
    member = gzip.compress(b"safe text\n", mtime=0)
    assert leak_check.uncompressed_layers("a.gz", member + b"\0\0") == [b"safe text\n"]

    for tail in (b"\n", b"\0\n", b"\n\0"):
        with _within(20), pytest.raises(leak_check.LeakCheckError, match=r"a\.gz"):
            leak_check.uncompressed_layers("a.gz", member + tail)


@pytest.mark.parametrize("damage", ["cut short", "wrong body", "too deep", "too large"])
def test_a_compressed_file_the_scan_cannot_read_whole_stops_the_check(
    tmp_path: Path, capsys, monkeypatch, damage: str
):
    """An unread file is not a clean file."""
    packed = gzip.compress(b"safe text\n" * 200, mtime=0)
    if damage == "cut short":
        packed = packed[: len(packed) // 2]
    elif damage == "wrong body":
        packed = packed[:10] + bytes(len(packed) - 10)
    elif damage == "too deep":
        for _ in range(leak_check.MAX_COMPRESSED_LAYERS):
            packed = gzip.compress(packed, mtime=0)
    else:
        monkeypatch.setattr(leak_check, "MAX_UNCOMPRESSED_BYTES", 1000)
    allowlist = _init_repo(tmp_path, {"reports/bad.csv.gz": packed})

    # Bounded: a reader that missed the end of a cut file would never return.
    with _within(60), pytest.raises(leak_check.LeakCheckError, match=r"reports/bad\.csv\.gz"):
        leak_check.scan_repository(tmp_path, allowlist)
    with _within(60):
        assert leak_check.main(["--root", str(tmp_path), "--allowlist", str(allowlist)]) == 2
    assert "leak check error" in capsys.readouterr().err


def test_the_size_limit_counts_every_member_together_and_allows_the_limit_itself(monkeypatch):
    monkeypatch.setattr(leak_check, "MAX_UNCOMPRESSED_BYTES", 1000)
    half = gzip.compress(b"a" * 500, mtime=0)
    more = gzip.compress(b"a" * 501, mtime=0)

    assert leak_check.uncompressed_layers("x.gz", gzip.compress(b"a" * 1000, mtime=0)) == [b"a" * 1000]
    assert leak_check.uncompressed_layers("x.gz", half + half) == [b"a" * 1000]
    with pytest.raises(leak_check.LeakCheckError, match="holds more than 1000 bytes"):
        leak_check.uncompressed_layers("x.gz", half + more)


def test_zero_bytes_between_and_after_members_are_padding():
    """Tape and block tools pad a gzip file with zero bytes, and gzip reads past them."""
    first = gzip.compress(b"first member\n", mtime=0)
    second = gzip.compress(_secret() + b"\n", mtime=0)

    findings = leak_check.scan_file("padded.gz", first + bytes(512) + second + bytes(1024))

    assert [(item.line, item.rule, item.uncompressed) for item in findings] == [(2, "slack-token", True)]
    with pytest.raises(leak_check.LeakCheckError, match=r"padded\.gz"):
        leak_check.scan_file("padded.gz", first + bytes(512) + b"not a member")


def test_the_deepest_allowed_layer_is_read():
    packed = b"a\nb\n" + _secret() + b"\n"
    for _ in range(leak_check.MAX_COMPRESSED_LAYERS):
        packed = gzip.compress(packed, mtime=0)

    findings = leak_check.scan_file("deep.gz", packed)

    assert [(item.line, item.rule, item.uncompressed) for item in findings] == [(3, "slack-token", True)]


def test_a_private_path_digest_inside_a_compressed_file_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    private_home = b"/home/" + b"project-owner"
    monkeypatch.setenv("HOME", os.fsdecode(private_home))
    fixture = gzip.compress(b'{\n  "origin_sha256": "' + _sha256_hex(private_home) + b'"\n}\n', mtime=0)
    allowlist = _init_repo(tmp_path, {"tests/fixtures/pin.json.gz": fixture})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert [(item.path, item.line, item.rule, item.uncompressed) for item in result.findings] == [
        ("tests/fixtures/pin.json.gz", 2, leak_check.PATH_DIGEST_RULE, True)]


def test_a_filename_finding_of_a_compressed_file_is_reported_once(tmp_path: Path):
    name = (b"xoxp-" + b"1234567890-abcdef").decode() + ".gz"
    allowlist = _init_repo(tmp_path, {name: gzip.compress(b"safe\n", mtime=0)})

    result = leak_check.scan_repository(tmp_path, allowlist)

    assert [(item.rule, item.is_filename) for item in result.findings] == [("slack-token", True)]


def test_packaged_exports_are_checked_without_git(tmp_path, monkeypatch):
    """The extracted source distribution runs this test module outside Git."""
    names = (
        "benchmark/reports/followon_2026-09_cells.csv.gz",
        "benchmark/reports/stable_source_2026-09_cells.csv.gz",
        "benchmark/reports/sweep349_2026-09_cells.csv.gz",
    )
    manifest = (REPO / "MANIFEST.in").read_text()
    (tmp_path / "MANIFEST.in").write_text(manifest)
    files = {}
    for name in names:
        assert f"include {name}" in manifest.splitlines()
        data = _pack((name.encode() + b"\n") * 101)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[name] = data

    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    monkeypatch.setattr(leak_check, "tracked_paths", Mock(side_effect=AssertionError("no Git metadata")))
    scan = Mock(wraps=leak_check.scan_file)
    monkeypatch.setattr(leak_check, "scan_file", scan)
    test_the_tracked_compressed_exports_are_read_through()
    assert sorted(item.args for item in scan.call_args_list) == sorted(files.items())


def test_repository_scan_still_checks_new_compressed_exports(tmp_path):
    name = "benchmark/reports/extra.csv.gz"
    allowlist = _init_repo(tmp_path, {name: _pack(b"column\n" + _secret() + b"\n")})
    result = leak_check.scan_repository(tmp_path, allowlist)
    assert [(f.path, f.line, f.uncompressed) for f in result.findings] == [(name, 2, True)]


def test_the_tracked_compressed_exports_are_read_through():
    """The repository's own compressed files reach the rules as text."""
    names = {
        "benchmark/reports/followon_2026-09_cells.csv.gz",
        "benchmark/reports/stable_source_2026-09_cells.csv.gz",
        "benchmark/reports/sweep349_2026-09_cells.csv.gz",
    }
    manifest = (REPO / "MANIFEST.in").read_text().splitlines()
    assert all(f"include {name}" in manifest for name in names)
    # The extracted source distribution has no Git metadata.
    if (REPO / ".git").exists():
        tracked = {name for name in leak_check.tracked_paths(REPO) if name.endswith(".gz")}
        assert names <= tracked
        names = tracked
    for name in sorted(names):
        data = (REPO / name).read_bytes()
        layers = leak_check.uncompressed_layers(name, data)
        assert len(layers) == 1 and layers[0].count(b"\n") > 100
        assert leak_check.scan_file(name, data) == []
