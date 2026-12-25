"""Disclosure-safe operator-receipt note sanitization."""
from __future__ import annotations

import ipaddress
import re

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
_COMMAND = re.compile(r"\b(?:argv|command|cmd)\s*[:=]\s*.*$", re.IGNORECASE)
_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:password|passwd|secret|token|credential|api[_-]?key|ssh[_-]?key|"
    r"private[_-]?key|authorization)\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|\S+)",
    re.IGNORECASE,
)
_KNOWN_SECRET = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,}|"
    r"sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/-]{8,})\b",
    re.IGNORECASE,
)
_ENV_ASSIGNMENT = re.compile(
    r"\b[A-Z][A-Z0-9_]{2,}\s*=\s*(?:\"[^\"]*\"|'[^']*'|\S+)"
)
_KEYED_HOST = re.compile(
    r"\b(?:host(?:name)?|node|peer|address|endpoint)\s*[:=]\s*"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
    re.IGNORECASE,
)
_HOSTLIKE = re.compile(
    r"\b(?:worker|spark|dgx|node|host)[_-][A-Za-z0-9._-]+\b", re.IGNORECASE
)
_FQDN = re.compile(
    r"\b(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}\b"
)
# A whole path from its first character. It goes before the patterns below, which would cut out a part that reads
# as a host or as a relative path and leave the rest. It ends before an exception's own words, which the cleaner
# takes as one piece, and a drive letter stays for the Windows pattern.
_ABSOLUTE_PATH = re.compile(
    r"(?<![A-Za-z0-9._~/-])[~/](?:(?!\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure)\s*\()[^\s,;:'\"()])+(?!:\\)")
_POSIX_PATH = re.compile(r"(?<![A-Za-z0-9])(?:~|/)(?:[^\s,;:'\"()]+/?)+")
_RELATIVE_PATH = re.compile(
    r"(?<![A-Za-z0-9._~/])(?:\.\.?/)?(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+/?"
)
_WINDOWS_PATH = re.compile(r"\b[A-Za-z]:\\[^\s,;:'\"()]+")
_EXCEPTION_REPR = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure)\s*\([^)]*\)"
)
_IP_CANDIDATE = re.compile(
    # An IPv4 address may stand before a port, a colon, a date or the end of a sentence, and after a colon or
    # an ellipsis.
    r"(?<!\d)(?<!\d\.)\d{1,3}(?:\.\d{1,3}){3}(?!\d|\.\d{1,3}(?!\d))|"
    # An IPv6 address may too. Its last group can be a port, so it may have five digits here.
    r"(?<![0-9A-Fa-f:])(?<!\d\.)[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,5}){2,}"
    r"(?:%[A-Za-z0-9_.-]+|(?![0-9A-Fa-f:]|(?:\.\d{1,3}){3}))"
)
_SAFE_DOTTED = frozenset({
    "dgx_monarch.cli", "torch.bfloat16", "torch.float16", "torch.float32", "torch.nn",
})
# No country or generic domain has one of these names, so a file's name keeps every dot in it, as a version has.
_FILE_SUFFIXES = frozenset({
    "bin", "ckpt", "csv", "gguf", "json", "log", "pth", "safetensors", "sft", "toml", "txt", "yaml", "yml",
})
# Only a model's file ends so, and its name may read as anything. A log or a report can carry a host's whole name.
_MODEL_ONLY_SUFFIXES = frozenset({"ckpt", "gguf", "pth", "safetensors", "sft"})
# Two countries' domains: only a name of exactly two parts reads as a file. pt is a third: only a field that
# holds a model shows it.
_FILE_SUFFIXES_THAT_ARE_DOMAINS = frozenset({"md", "py"})
_MODEL_SUFFIXES = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin")
# An error type and its refusal class, as a gate row records them ("ActorError/class-C"), have a path's shape.
_REFUSAL_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_]*/(?:class-[CKPU]|untagged)")
_HOST_PREFIXES = ("dgx", "host", "node", "spark", "worker")
_IPV4_INSIDE = re.compile(r"(?<!\d)\d{1,3}(?:\.\d{1,3}){3}(?!\d)")


def _is_safe_dotted(candidate: str) -> bool:
    return candidate in _SAFE_DOTTED


def _redact_ip(match: re.Match[str]) -> str:
    candidate = match.group(0)
    text = candidate.partition("%")[0]
    before = ":" if text.startswith(":") and not text.startswith("::") else ""  # as in "tcp:" and an address
    text = text[len(before):]
    # The whole, or what stands before a colon, a port, or a port and a colon.
    shorter = text.rpartition(":")[0]
    for shown in (text, shorter, shorter.rpartition(":")[0]):
        try:
            address = ipaddress.ip_address(shown)
        except ValueError:
            continue
        if address.is_loopback or address.is_unspecified:
            return candidate  # every host has these, so they name none
        return f"{before}[network identity redacted]{text[len(shown):]}"
    return candidate


def _names_file(match: re.Match[str], labels: list[str]) -> bool:
    """Whether a dotted name is a file's: its ending is a file's and no part of it reads as a host's name."""
    if any(label.startswith(_HOST_PREFIXES) for label in labels):
        return False
    if len(labels) == 2:
        return labels[-1] in _FILE_SUFFIXES or labels[-1] in _FILE_SUFFIXES_THAT_ARE_DOMAINS
    # What stands before any other ending is judged on its own, also with a date or a number after the host's name.
    # A model file's index keeps any name too.
    stem = match.group(0).lower().rpartition(".")[0]
    if (labels[-1] not in _MODEL_ONLY_SUFFIXES and not stem.endswith(".safetensors.index")
            and _FQDN.search(stem)):
        return False
    # The match can begin or end inside a longer word, so an address or a further part may stand just outside it.
    start = re.search(r"[\w.-]*\Z", match.string[:match.start()])
    whole = (start.group(0) if start else "") + match.group(0)
    return (labels[-1] in _FILE_SUFFIXES and not _IPV4_INSIDE.search(whole)
            and not re.match(r"[\w-]", match.string[match.end():]))


def _redact_fqdn(match: re.Match[str]) -> str:
    """Preserve explicit file-like tokens while redacting arbitrary hosts."""
    candidate = match.group(0)
    if _is_safe_dotted(candidate) or _names_file(match, candidate.lower().split(".")):
        return candidate
    return "[network identity redacted]"


def _redact_relative_path(match: re.Match[str]) -> str:
    candidate = match.group(0)
    return candidate if _REFUSAL_CLASS.fullmatch(candidate) else "[path redacted]"


def _redact_hostlike(match: re.Match[str]) -> str:
    candidate = match.group(0)
    return candidate if _is_safe_dotted(candidate) else "[network identity redacted]"


def sanitize_note(value: str) -> str:
    """Return one bounded, single-line note with disclosure risks removed."""
    if not isinstance(value, str):
        raise TypeError("receipt notes must be strings, not exception or metadata objects")
    text = _CONTROL.sub(" ", value).strip()
    text = _COMMAND.sub("[command redacted]", text)
    text = _URL.sub("[url redacted]", text)
    text = _SECRET_ASSIGNMENT.sub("[secret redacted]", text)
    text = _KNOWN_SECRET.sub("[secret redacted]", text)
    text = _ENV_ASSIGNMENT.sub("[environment redacted]", text)
    text = _KEYED_HOST.sub("[network identity redacted]", text)
    text = _IP_CANDIDATE.sub(_redact_ip, text)
    text = _ABSOLUTE_PATH.sub("[path redacted]", text)
    text = _RELATIVE_PATH.sub(_redact_relative_path, text)
    text = _FQDN.sub(_redact_fqdn, text)
    text = _HOSTLIKE.sub(_redact_hostlike, text)
    text = _WINDOWS_PATH.sub("[path redacted]", text)
    text = _POSIX_PATH.sub("[path redacted]", text)
    text = _EXCEPTION_REPR.sub("[exception redacted]", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        text = "[redacted]"
    if len(text) > 240:
        text = f"{text[:227].rstrip()} [truncated]"
    return text


def sanitize_model_name(value: str) -> str:
    """Clean a field that holds a model file's name by definition, so a subfolder and a word such as node- stay.

    An absolute path keeps its last part at most. A value that is no plain file name is cleaned as a note is.
    """
    folder, slash, name = value.rpartition("/")
    if value.startswith(("/", "~")):
        shown = sanitize_note(name)
        return f"[path redacted]/{name}" if shown == name and _is_model_file(name) else sanitize_note(value)
    if len(value) > 240 or _ABSOLUTE_PATH.search(value) or not _is_model_file(name):
        return sanitize_note(value)
    if slash and not all(map(_is_model_folder, folder.split("/"))):
        return sanitize_note(value)
    return value


def _is_model_file(name: str) -> bool:
    return name.lower().endswith(_MODEL_SUFFIXES) and _is_plain_name(name)


def _is_model_folder(name: str) -> bool:
    return _FQDN.search(name) is None and _is_plain_name(name)


def _is_plain_name(name: str) -> bool:
    """One part of a relative path, with no address, secret or assignment in it."""
    return bool(name.strip(". ")) and len(name) <= 240 and not (
        re.search(r"[\\:=@\x00-\x1f\x7f]", name) or _IPV4_INSIDE.search(name) or _KNOWN_SECRET.search(name))
