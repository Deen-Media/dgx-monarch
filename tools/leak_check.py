#!/usr/bin/env python3
"""Fail closed when tracked working-tree files contain private identifiers.

The checker reads the working-tree copy of every path ``git ls-files`` lists, so
uncommitted edits are scanned and untracked files are not. It does not inspect
index blobs, skip binary files, or print the matched value: CI diagnostics
identify only the path, line, column, and rule. The scan includes the bytes
on disk and gzip streams starting at the file or at a member's output
boundary. Unreadable streams, more than three layers or more than 1 GiB
expanded per layer stop the check. A second pass reports
digests of private home paths; ``PATH_DIGEST_RULE`` explains its reach.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import ipaddress
import os
import re
import stat
import subprocess
import sys
import tomllib
import zlib
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath


class LeakCheckError(RuntimeError):
    """The repository or allowlist could not be scanned safely."""


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[bytes]
    description: str
    # For a rule whose pattern only finds candidates: yields the real matches.
    decide: Callable[[bytes], Iterator[re.Match[bytes]]] | None = None

    def matches(self, data: bytes) -> Iterator[re.Match[bytes]]:
        """This rule's matches in ``data``, in order and without overlap."""
        return self.decide(data) if self.decide else self.pattern.finditer(data)

    def redact(self, data: bytes, replacement: bytes) -> bytes:
        """``data`` with ``replacement`` in place of every match."""
        pieces: list[bytes] = []
        cursor = 0
        for match in self.matches(data):
            pieces.extend((data[cursor:match.start()], replacement))
            cursor = match.end()
        pieces.append(data[cursor:])
        return b"".join(pieces)


# Rules match the shape of a private identifier, not its value, so the scanner
# itself holds no private user name, host name or key file name. Home paths
# under these placeholder account names pass; tests and examples use them.
_PLACEHOLDER_ACCOUNT = rb"(?:alice|example|operator|runner|u|user|worker)"
_ACCOUNT_BOUNDARY = rb"(?:[^A-Za-z0-9._-]|$)"
# What a value may follow although it ends in a letter or a digit: an escape such
# as the \n of a quoted log, a terminal colour code or a percent escape.
_AFTER_AN_ESCAPE = rb"(?<=\\[nrt])|(?<=[\[0-9;]m)|(?<=%[0-9A-Fa-f]{2})"
# A string in JSON or source code doubles each backslash, and one quoted inside
# another doubles them again. Some systems keep the homes in /var, and WSL shows
# a Windows drive under /mnt.
_PRIVATE_HOME_PATH = re.compile(
    rb"(?:(?<![A-Za-z0-9._-])|" + _AFTER_AN_ESCAPE + rb"|(?<=/var)|(?<=/mnt/[A-Za-z]))(?:"
    rb"/root(?=/)"
    rb"|/home/(?!" + _PLACEHOLDER_ACCOUNT + _ACCOUNT_BOUNDARY + rb")[A-Za-z0-9._-]+"
    rb"|/Users/(?!" + _PLACEHOLDER_ACCOUNT + _ACCOUNT_BOUNDARY + rb")[A-Za-z0-9._-]+"
    rb"|(?:[A-Za-z]:[\\/]{1,4}|\\{2,8}[A-Za-z0-9._-]+\\{1,4})Users[\\/]{1,4}(?!"
    + _PLACEHOLDER_ACCOUNT
    + _ACCOUNT_BOUNDARY
    + rb")[A-Za-z0-9._-]+"
    rb")",
    re.IGNORECASE,
)
_RIG_HOSTNAME = re.compile(
    rb"(?:(?<![A-Za-z0-9])|" + _AFTER_AN_ESCAPE + rb")(?:dgx|edge|spark)[A-Za-z0-9-]*?"
    rb"(?=[0-9a-f]{4,}(?![A-Za-z0-9]))(?=[0-9a-f]*[0-9])[0-9a-f]{4,}"
    rb"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CUSTOM_PRIVATE_KEY_FILENAME = re.compile(
    rb"(?:(?<![A-Za-z0-9])|" + _AFTER_AN_ESCAPE + rb")id_(?:rsa|dsa|ecdsa|ed25519)"
    rb"(?:[_-][A-Za-z0-9.-]+)+(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(block)
    for block in (
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",  # RFC 1918
        "100.64.0.0/10",  # carrier-grade NAT, Tailscale among its users
        "169.254.0.0/16", "fe80::/10",  # link-local
        "fc00::/7",  # IPv6 unique local
    )
)
# A block's own name defines a range and is no machine's address, so code and
# docs may write these seven exact names. Any other prefix length is reported.
_BLOCK_NAMES = frozenset(str(network).encode() for network in _PRIVATE_NETWORKS)

_IPV4_OCTET = rb"(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})"
_IPV4 = _IPV4_OCTET + rb"(?:\." + _IPV4_OCTET + rb"){3}(?![0-9])"
_HEXTET = rb"[0-9A-Fa-f]{1,4}"
# Text shaped like an address. ``_is_private_address`` decides whether it is
# one of a private network. An IPv6 candidate may end in a dotted IPv4 address
# and may carry a zone. It starts a word or follows an escape.
# An address written another way, such as the hexadecimal of /proc/net/tcp or
# with its colons percent-encoded, is no candidate. The first line only saves
# time: every address opens with at most four digits and a colon or a dot.
_ADDRESS_CANDIDATE = re.compile(
    rb"(?=[0-9A-Fa-f]{0,4}[:.])"
    rb"(?:(?:(?<![0-9A-Za-z_])|" + _AFTER_AN_ESCAPE + rb")(?P<ipv6>"
    rb"(?:" + _HEXTET + rb":){7}" + _HEXTET
    + rb"|(?:" + _HEXTET + rb":){6}" + _IPV4
    + rb"|(?:" + _HEXTET + rb"(?::" + _HEXTET + rb"){0,6})?::(?:(?:" + _HEXTET + rb":){0,5}" + _IPV4
    + rb"|" + _HEXTET + rb"(?::" + _HEXTET + rb"){0,6})?"
    + rb")(?![0-9A-Za-z_]|::)(?P<zone>%[0-9A-Za-z_.-]{0,63}[0-9A-Za-z])?"
    + rb"|(?:(?<![0-9])|(?<=%[0-9A-Fa-f]{2}))(?P<ipv4>" + _IPV4 + rb"))"
    + rb"(?=(?P<prefix>/[0-9]{1,3}(?![0-9]))?)"
)
# What marks four dotted numbers as part of a version: a "v" or another number
# before them, or a pre-release, development or build part after them. Only a
# build tag counts after a plus sign: in a URL's query a plus sign is a space.
_VERSION_BEFORE = re.compile(rb"(?<![0-9A-Za-z_-])(?:[vV]|[vV]?[0-9]{1,4}\.)\Z")
_VERSION_AFTER = re.compile(rb"(?:a|b|rc|\.dev|\.post|\+cu|\+rocm)[0-9]")


def _is_private_address(match: re.Match[bytes]) -> bool:
    text = match["ipv6"] or match["ipv4"]
    if not match["zone"] and (text + (match["prefix"] or b"")).lower() in _BLOCK_NAMES:
        return False
    address: ipaddress.IPv4Address | ipaddress.IPv6Address
    if match["ipv4"]:
        address = ipaddress.IPv4Address(bytes(map(int, text.split(b"."))))
        # Of the private ranges, only these two open like a version number. A
        # bare four-part version in them still reads as an address.
        if address.packed[0] in (10, 172) and (
            _VERSION_BEFORE.search(match.string[max(0, match.start() - 7):match.start()])
            or _VERSION_AFTER.match(match.string, match.end())
        ):
            return False
    else:
        try:
            parsed = ipaddress.IPv6Address(text.decode("ascii"))
        except ipaddress.AddressValueError:
            return False
        # An IPv4-mapped address is the IPv4 address it carries.
        address = parsed.ipv4_mapped or parsed
    return any(address in network for network in _PRIVATE_NETWORKS)


def _private_addresses(data: bytes) -> Iterator[re.Match[bytes]]:
    """Every private address in ``data``, in order and without overlap."""
    position = 0
    while match := _ADDRESS_CANDIDATE.search(data, position):
        if _is_private_address(match):
            yield match
            position = match.end()
        elif match["ipv4"]:
            position = match.start() + 1
        else:
            # An address may follow a line number or a time and its colon, and
            # the last group may open a dotted IPv4 address. No other part of
            # a public address is an address of its own.
            first = match["ipv6"].partition(b":")[0]
            position = match.start() + (
                len(first) if first.isdigit() else match["ipv6"].rindex(b":")
            ) + 1


_PEM_PRIVATE_KEY = re.compile(
    b"-----BEGIN "
    + rb"(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?"
    + b"PRIVATE KEY-----"
)
_RESERVED_EMAIL_DOMAIN = (
    rb"(?:"
    rb"(?:[A-Za-z0-9-]+\.)*example\.(?:com|net|org)"
    rb"|(?:[A-Za-z0-9-]+\.)+(?:example|invalid|test)"
    rb")"
)

RULES = (
    Rule(
        "rig-hostname",
        _RIG_HOSTNAME,
        "rig-style hostname with a hexadecimal suffix",
    ),
    Rule(
        "private-home",
        _PRIVATE_HOME_PATH,
        "home path of an account that is not a placeholder",
    ),
    Rule(
        "key-filename",
        _CUSTOM_PRIVATE_KEY_FILENAME,
        "SSH private-key filename with a custom suffix",
    ),
    Rule(
        "network-address",
        _ADDRESS_CANDIDATE,
        "private, link-local or carrier-grade NAT address",
        _private_addresses,
    ),
    Rule(
        "machine-hostname",
        re.compile(
            rb"examplebox-[0-9A-Fa-f]{4}",
            re.IGNORECASE,
        ),
        "fictional fixture hostname outside the allowlist",
    ),
    Rule(
        "email-address",
        re.compile(
            rb"(?<![A-Za-z0-9._%+-])"
            rb"[A-Za-z0-9._%+-]+@"
            # A reserved domain ends where no longer domain goes on from it:
            # "-style" is a word behind it, "-company.io" a part of the name.
            # An address ends wherever its last label does. A full stop may
            # follow both, and no domain is longer than 253 characters.
            # An underscore and a letter after it make a Python name, such as
            # a decorator's.
            rb"(?!" + _RESERVED_EMAIL_DOMAIN + rb"(?![A-Za-z0-9]|[A-Za-z0-9.-]{0,253}\.[A-Za-z0-9]))"
            rb"[A-Za-z0-9.-]+\.[A-Za-z]{2,63}"
            rb"(?!_?[A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "email address outside the reserved example and test domains",
    ),
    Rule(
        "github-token",
        # p: personal access, o: OAuth (what `gh auth token` prints), u: user to
        # server, s: server to server, r: refresh. An installation token (s)
        # may also be an app id, an underscore and three dotted parts, so that
        # prefix takes GitHub's own wider pattern first. That pattern alone
        # also reads a long snake_case name in which a word ends in "ghs"
        # (`..._weighs_...`) as a token, so the run must hold a digit: a
        # dotted token does, and a token of the older form that holds none is
        # letters only, which the second alternative takes. The digit must be
        # among the run's first 128 characters: a look with no bound read the
        # rest of a long run again from every prefix in it.
        re.compile(
            rb"ghs_(?=[A-Za-z._-]{0,127}[0-9])[A-Za-z0-9._-]{36,}"
            rb"|gh[pousr]_[A-Za-z0-9]{20,}"
        ),
        "GitHub credential token",
    ),
    Rule(
        "github-fine-grained-token",
        re.compile(
            rb"(?:(?<![A-Za-z0-9_])|" + _AFTER_AN_ESCAPE + rb")github_pat_[A-Za-z0-9]{22}_"
            rb"[A-Za-z0-9]{59}"
            rb"(?![A-Za-z0-9_])"
        ),
        "GitHub fine-grained credential token",
    ),
    Rule(
        "huggingface-token",
        re.compile(
            rb"(?:(?<![A-Za-z0-9_])|" + _AFTER_AN_ESCAPE + rb")hf_[A-Za-z0-9]{34}(?![A-Za-z0-9_])"
        ),
        "Hugging Face credential token",
    ),
    Rule(
        "aws-access-key-id",
        re.compile(
            rb"(?:(?<![A-Za-z0-9_])|" + _AFTER_AN_ESCAPE + rb")AKIA[A-Z0-9]{16}(?![A-Za-z0-9_])"
        ),
        "AWS access-key identifier",
    ),
    Rule(
        "api-key",
        re.compile(
            b"sk-" + rb"(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}"
        ),
        "API credential token",
    ),
    Rule(
        "slack-token",
        re.compile(rb"xox[a-z]-[A-Za-z0-9-]{10,}"),
        "Slack credential token",
    ),
    Rule("private-key", _PEM_PRIVATE_KEY, "PEM private-key header"),
    Rule(
        "gpu-identifier",
        # The dash after the eight hex digits lets a bare fixture prefix such as `GPU-deadbeef` pass.
        re.compile(
            rb"GPU-[0-9A-Fa-f]{8}-[A-Za-z0-9-]*",
            re.IGNORECASE,
        ),
        "GPU UUID-shaped identifier",
    ),
)
_RULES_BY_NAME = {rule.name: rule for rule in RULES}
_APPROVED_ALLOWLIST_VALUES = {
    # The author's address in the copyright line of clsx, which its licence
    # asks every copy to repeat.
    "email-address": frozenset({"luke*gmail.com"}),
    "gpu-identifier": frozenset({"GPU-deadbeef*"}),
    "machine-hostname": frozenset({"examplebox-*"}),
}

# A SHA-256 of a private home path leaks the path to anyone who can guess it,
# and no pattern tells such a digest from a content hash. The scanner holds no
# path, so it hashes the private paths this interpreter can name without a
# filesystem walk and reports a 64-hex token equal to one of them. That catches
# a digest only where the path is visible, such as the host that wrote the
# fixture; CI sees placeholder homes only. The rule cannot be allowlisted.
PATH_DIGEST_RULE = "path-digest"
PATH_DIGEST_DESCRIPTION = "SHA-256 of a private home path this interpreter can name"
_HEX_DIGEST = re.compile(rb"(?<![0-9A-Fa-f])[0-9a-f]{64}(?![0-9A-Fa-f])")


def _children(directory: Path) -> list[Path]:
    try:
        return sorted(Path(entry.path) for entry in os.scandir(directory))
    except OSError:
        return []


def candidate_paths(seeds: Sequence[Path]) -> set[str]:
    """Each seed, resolved and as given, with its entries and their package files.

    A seed's entries cover a site-packages directory's packages and modules;
    a package's ``__init__.py`` and native ``*.so`` files cover the module
    origins a runtime snapshot records.
    """
    paths: set[str] = set()
    for seed in seeds:
        try:
            roots = {seed.absolute(), seed.resolve()}
        except (OSError, RuntimeError):
            continue
        for root in roots:
            paths.add(str(root))
            for child in _children(root):
                paths.add(str(child))
                for grandchild in _children(child):
                    if grandchild.name == "__init__.py" or grandchild.suffix == ".so":
                        paths.add(str(grandchild))
    return paths


def path_digests(paths: Sequence[str] | set[str]) -> frozenset[bytes]:
    """Hex SHA-256 digests of the paths under a non-placeholder home."""
    return frozenset(
        hashlib.sha256(raw).hexdigest().encode("ascii")
        for raw in map(os.fsencode, paths)
        if _PRIVATE_HOME_PATH.match(raw)
    )


def visible_path_digests(root: Path, tracked: Sequence[str]) -> frozenset[bytes]:
    """Digests of the private paths this interpreter and checkout can name."""
    seeds = [Path(sys.prefix), Path(sys.base_prefix), root]
    try:
        seeds.append(Path.home())
    except RuntimeError:  # no HOME and no password entry: nothing to add
        pass
    seeds.extend(Path(entry) for entry in sys.path if entry)
    paths = candidate_paths(seeds)
    paths.update(str(root.joinpath(*PurePosixPath(relative).parts)) for relative in tracked)
    return path_digests(paths)


@dataclass(frozen=True, repr=False)
class Allowance:
    ordinal: int
    identifier: str
    rule: str
    path_glob: str
    value_glob: str
    expected_matches: int
    reason: str


@dataclass(frozen=True)
class Finding:
    path: str = field(repr=False)
    line: int
    column: int
    rule: str
    description: str
    matched: bytes = field(repr=False, compare=False)
    is_filename: bool = False
    # The line and column count in the text inside a compressed file.
    uncompressed: bool = False

    @property
    def location(self) -> str:
        marker = " (filename)" if self.is_filename else " (uncompressed)" if self.uncompressed else ""
        return f"{_display_path(self.path)}:{self.line}:{self.column}{marker}"


@dataclass(frozen=True)
class ScanResult:
    findings: tuple[Finding, ...]
    scanned_files: int


def _display_path(value: str) -> str:
    """Redact rule matches and escape controls before a path reaches CI logs."""
    raw = os.fsencode(value)
    spans: list[tuple[int, int]] = []
    for rule in RULES:
        spans.extend((match.start(), match.end()) for match in rule.matches(raw))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if merged:
        pieces: list[bytes] = []
        cursor = 0
        for start, end in merged:
            pieces.extend((raw[cursor:start], b"[redacted]"))
            cursor = end
        pieces.append(raw[cursor:])
        raw = b"".join(pieces)
    decoded = os.fsdecode(raw)
    return decoded.encode("unicode_escape", "backslashreplace").decode("ascii")


def _allowlist_error(path: Path, detail: str) -> LeakCheckError:
    return LeakCheckError(f"invalid allowlist {_display_path(str(path))}: {detail}")


def load_allowlist(path: Path) -> tuple[Allowance, ...]:
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise LeakCheckError(
            f"cannot read allowlist {_display_path(str(path))}: {type(exc).__name__}"
        ) from exc
    except UnicodeError as exc:
        raise _allowlist_error(path, "allowlist must be UTF-8 text") from exc
    except tomllib.TOMLDecodeError as exc:
        raise _allowlist_error(path, "malformed TOML") from exc

    if set(payload) != {"version", "allow"}:
        raise _allowlist_error(path, "top-level keys must be exactly version and allow")
    version = payload["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise _allowlist_error(path, "unsupported version; set version = 1")
    raw_entries = payload["allow"]
    if not isinstance(raw_entries, list):
        raise _allowlist_error(path, "allow must be an array of tables")

    required = {
        "id",
        "rule",
        "path_glob",
        "value_glob",
        "expected_matches",
        "reason",
    }
    entries: list[Allowance] = []
    identifiers: set[str] = set()
    for index, raw in enumerate(raw_entries, 1):
        if not isinstance(raw, dict) or set(raw) != required:
            raise _allowlist_error(
                path, f"allow entry {index} must be a table with exactly the keys id, rule, path_glob, "
                "value_glob, expected_matches and reason"
            )
        if not all(isinstance(raw[key], str) for key in required - {"expected_matches"}):
            raise _allowlist_error(path, f"allow entry {index} has a non-string field")
        expected = raw["expected_matches"]
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
            raise _allowlist_error(path, f"allow entry {index} expected_matches must be a positive integer")
        identifier = raw["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", identifier):
            raise _allowlist_error(
                path, f"allow entry {index} id must be lowercase letters, digits and dashes, not starting with a dash"
            )
        if identifier in identifiers:
            raise _allowlist_error(path, f"allow entry {index} duplicates an earlier id")
        identifiers.add(identifier)
        rule_name = raw["rule"]
        if rule_name not in _RULES_BY_NAME:
            raise _allowlist_error(path, f"allow entry {index} names an unknown rule")
        approved_values = _APPROVED_ALLOWLIST_VALUES.get(rule_name)
        if approved_values is None:
            raise _allowlist_error(path, f"allow entry {index} names a non-allowlistable rule")
        path_glob = raw["path_glob"]
        value_glob = raw["value_glob"]
        reason = raw["reason"].strip()
        parsed_path = PurePosixPath(path_glob)
        if (
            not path_glob
            or "\n" in path_glob
            or "\r" in path_glob
            or "\\" in path_glob
            or any(char in path_glob for char in "*?[]")
            or parsed_path.is_absolute()
            or ".." in parsed_path.parts
            or parsed_path.as_posix() != path_glob
        ):
            raise _allowlist_error(
                path, f"allow entry {index} path_glob must be an exact repository path"
            )
        literal_value = re.sub(r"[?*\[\]]", "", value_glob)
        if len(literal_value) < 4 or "\n" in value_glob or "\r" in value_glob:
            raise _allowlist_error(
                path, f"allow entry {index} value_glob needs four or more literal characters on one line"
            )
        if value_glob not in approved_values:
            raise _allowlist_error(path, f"allow entry {index} value_glob is not approved")
        if not reason:
            raise _allowlist_error(path, f"allow entry {index} needs a reason")
        entries.append(
            Allowance(
                ordinal=index,
                identifier=identifier,
                rule=rule_name,
                path_glob=path_glob,
                value_glob=value_glob,
                expected_matches=expected,
                reason=reason,
            )
        )
    return tuple(entries)


def _git_root(candidate: Path) -> Path:
    result = subprocess.run(
        ["git", "-C", str(candidate), "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise LeakCheckError("cannot resolve a Git working tree")
    return Path(os.fsdecode(result.stdout.rstrip(b"\n"))).resolve()


def tracked_paths(root: Path) -> tuple[str, ...]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise LeakCheckError("git ls-files failed")

    paths: list[str] = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        relative = os.fsdecode(raw)
        parsed = PurePosixPath(relative)
        if parsed.is_absolute() or ".." in parsed.parts:
            raise LeakCheckError("git ls-files returned an unsafe path")
        paths.append(relative)
    return tuple(sorted(set(paths)))


def _read_tracked_file(root: Path, relative: str) -> bytes:
    path = root.joinpath(*PurePosixPath(relative).parts)
    try:
        mode = os.lstat(path).st_mode
        if stat.S_ISLNK(mode):
            return os.fsencode(os.readlink(path))
        if not stat.S_ISREG(mode):
            raise LeakCheckError(
                f"tracked path {_display_path(relative)} is not a regular file or symlink"
            )
        return path.read_bytes()
    except LeakCheckError:
        raise
    except OSError as exc:
        raise LeakCheckError(
            f"cannot read tracked path {_display_path(relative)}: {type(exc).__name__}"
        ) from exc


# A gzip member opens with these two bytes and the deflate method byte.
_GZIP_MAGIC = b"\x1f\x8b\x08"
# A layer is the text inside a compressed file; that text may be compressed
# again. Past these limits the file is not read whole, and the check stops.
MAX_COMPRESSED_LAYERS = 3
MAX_UNCOMPRESSED_BYTES = 1 << 30
_SLICE = 4096
_NOT_ZERO = re.compile(rb"[^\0]")


def _inflate(
    relative: str, data: bytes, offset: int, boundaries: list[int], spent: int,
) -> tuple[bytes, list[int], int]:
    """Read adjacent gzip members. A separate outer member may hold plain text."""
    pieces: list[bytes] = []
    starts = [0]
    total = 0
    try:
        while offset < len(data):
            member = zlib.decompressobj(wbits=31)
            # Hand the member one small slice at a time: what it leaves unread
            # is copied, so handing it the whole rest made the read quadratic
            # in the number of members.
            while not member.eof:
                if offset >= len(data):
                    raise LeakCheckError(
                        f"compressed tracked path {_display_path(relative)} ends before its data does"
                    )
                piece = data[offset:offset + _SLICE]
                chunk = member.decompress(piece, MAX_UNCOMPRESSED_BYTES - spent - total + 1)
                total += len(chunk)
                if spent + total > MAX_UNCOMPRESSED_BYTES:
                    raise LeakCheckError(
                        f"compressed tracked path {_display_path(relative)} holds more than "
                        f"{MAX_UNCOMPRESSED_BYTES} bytes"
                    )
                if chunk:
                    pieces.append(chunk)
                offset += len(piece) - len(member.unconsumed_tail) - len(member.unused_data)
            if total != starts[-1]:
                starts.append(total)
            # After zero padding a new gzip member may follow. Plain bytes
            # can only resume at a boundary in the enclosing stream.
            following = _NOT_ZERO.search(data, offset)
            next_byte = following.start() if following else len(data)
            if next_byte < len(data) and not data.startswith(_GZIP_MAGIC, next_byte):
                # Padding can touch leading zeros of the next plain member.
                boundary = bisect_left(boundaries, offset)
                if boundary < len(boundaries) and boundaries[boundary] <= next_byte:
                    break
            offset = next_byte
    except zlib.error as exc:
        raise LeakCheckError(
            f"cannot read compressed tracked path {_display_path(relative)}: {type(exc).__name__}"
        ) from exc
    return b"".join(pieces), starts, offset


def uncompressed_layers(relative: str, data: bytes) -> list[bytes]:
    """Join adjacent members for scanning, retaining their starts for nested reads."""
    layers: list[bytes] = []
    pending = [(data, [0])]
    depth = 0
    while pending:
        children: list[tuple[bytes, list[int]]] = []
        spent = 0
        for content, starts in pending:
            consumed = 0
            for start in starts:
                if start < consumed or not content.startswith(_GZIP_MAGIC, start):
                    continue
                if depth == MAX_COMPRESSED_LAYERS:
                    raise LeakCheckError(
                        f"compressed tracked path {_display_path(relative)} is nested more than "
                        f"{MAX_COMPRESSED_LAYERS} deep"
                    )
                text, members, consumed = _inflate(relative, content, start, starts, spent)
                spent += len(text)
                layers.append(text)
                children.append((text, members))
        pending = children
        depth += 1
    return layers


def _positions(
    data: bytes, matches: Iterable[re.Match[bytes]],
) -> Iterator[tuple[re.Match[bytes], int, int]]:
    """Track one rule's ordered matches without storing an offset per line."""
    line = 1
    line_start = previous = 0
    for match in matches:
        offset = match.start()
        # Start at the previous match's first byte so any newline in it counts.
        newlines = data.count(b"\n", previous, offset)
        if newlines:
            line += newlines
            line_start = data.rfind(b"\n", previous, offset) + 1
        previous = offset
        yield match, line, offset - line_start + 1


def scan_bytes(
    relative: str, data: bytes, digests: frozenset[bytes] = frozenset()
) -> list[Finding]:
    """Rule matches in the path and contents, plus any digest in ``digests``."""
    candidates: list[Finding] = []
    path_bytes = os.fsencode(relative)
    for rule in RULES:
        for match in rule.matches(path_bytes):
            candidates.append(
                Finding(
                    path=relative,
                    line=1,
                    column=match.start() + 1,
                    rule=rule.name,
                    description=rule.description,
                    matched=match.group(),
                    is_filename=True,
                )
            )
        for match, line, column in _positions(data, rule.matches(data)):
            candidates.append(
                Finding(
                    path=relative,
                    line=line,
                    column=column,
                    rule=rule.name,
                    description=rule.description,
                    matched=match.group(),
                )
            )
    if digests:
        known = (m for m in _HEX_DIGEST.finditer(data) if m.group() in digests)
        for match, line, column in _positions(data, known):
            candidates.append(
                Finding(
                    path=relative,
                    line=line,
                    column=column,
                    rule=PATH_DIGEST_RULE,
                    description=PATH_DIGEST_DESCRIPTION,
                    matched=match.group(),
                )
            )
    return candidates


def scan_file(
    relative: str, data: bytes, digests: frozenset[bytes] = frozenset()
) -> list[Finding]:
    """``scan_bytes`` over a tracked file's bytes and over the text inside a gzip file."""
    findings = scan_bytes(relative, data, digests)
    for layer in uncompressed_layers(relative, data):
        findings.extend(
            replace(finding, uncompressed=True)
            for finding in scan_bytes(relative, layer, digests)
            if not finding.is_filename  # the name was scanned with the bytes on disk
        )
    return findings


def _matches_allowance(finding: Finding, allowance: Allowance) -> bool:
    if finding.rule != allowance.rule:
        return False
    value = finding.matched.decode("ascii")
    return finding.path == allowance.path_glob and fnmatch.fnmatchcase(
        value, allowance.value_glob
    )


def _apply_allowlist(
    candidates: list[Finding], allowances: tuple[Allowance, ...]
) -> tuple[Finding, ...]:
    observed: dict[int, list[Finding]] = {item.ordinal: [] for item in allowances}
    findings: list[Finding] = []
    for candidate in candidates:
        matches = [item for item in allowances if _matches_allowance(candidate, item)]
        if len(matches) > 1:
            ordinals = ", ".join(str(item.ordinal) for item in matches)
            raise LeakCheckError(
                f"overlapping allowlist entries ({ordinals}) at {candidate.location}"
            )
        if not matches:
            findings.append(candidate)
            continue
        observed[matches[0].ordinal].append(candidate)

    for allowance in allowances:
        matches = observed[allowance.ordinal]
        if len(matches) != allowance.expected_matches:
            locations = ", ".join(item.location for item in matches) or "none"
            raise LeakCheckError(
                f"allowlist entry {allowance.ordinal} matched {len(matches)} candidate(s), "
                f"expected {allowance.expected_matches}; locations: {locations}"
            )
    return tuple(sorted(findings, key=lambda item: (item.path, item.line, item.column, item.rule)))


def scan_repository(root: Path, allowlist_path: Path) -> ScanResult:
    git_root = _git_root(root)
    allowances = load_allowlist(allowlist_path)
    paths = tracked_paths(git_root)
    digests = visible_path_digests(git_root, paths)
    candidates: list[Finding] = []
    for relative in paths:
        candidates.extend(
            scan_file(relative, _read_tracked_file(git_root, relative), digests)
        )
    return ScanResult(_apply_allowlist(candidates, allowances), len(paths))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="scan tracked working-tree files for private identifiers and credentials",
        epilog=(
            "The github-token rule finds gh and one of p, o, u, s or r, an underscore and 20 or "
            "more letters and digits, and also ghs_ and 36 or more letters, digits, dots, dashes "
            "and underscores with a digit among the first 128. Its known false alarms are names "
            'in which a word ends in "ghs" and is followed by a digit within 128 characters, or '
            "by a run of 20 or more letters and digits: rename them. "
            "The network-address rule reads a bare four-part version number in 10.0.0.0/8 or "
            "172.16.0.0/12 as an address: write it with a leading v. It also reads four numbers "
            "run together in SVG path data that way: put a space between them."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="path inside the Git working tree (default: repository containing this script)",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=None,
        help="allowlist TOML (default: <root>/tools/leak_allowlist.toml)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        root = _git_root(args.root)
        allowlist = args.allowlist or root / "tools" / "leak_allowlist.toml"
        if not allowlist.is_absolute():
            allowlist = root / allowlist
        result = scan_repository(root, allowlist)
    except LeakCheckError as exc:
        print(f"leak check error: {exc}", file=sys.stderr)
        return 2

    for finding in result.findings:
        print(
            f"{finding.location}: leak-check[{finding.rule}]: {finding.description}",
            file=sys.stderr,
        )
    if result.findings:
        print(
            f"leak check failed: {len(result.findings)} finding(s) in "
            f"{result.scanned_files} tracked file(s)",
            file=sys.stderr,
        )
        return 1
    print(f"leak check passed: {result.scanned_files} tracked file(s) scanned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
