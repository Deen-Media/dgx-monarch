"""Read-only repository observations shared by update controllers."""
from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from .receipt_sanitize import redact_secrets
from .update_types import RepoSnapshot

_LOGIN_IN_URL = re.compile(r"(?<=://)[^/@\s]+@")

# The two commands that talk to origin. They get what the account's own `git fetch` has to reach it: proxies,
# certificates, the ssh agent, and the account's and the system's git configuration with its proxy, its credential
# helper and its other names for origin. They only bring objects in; the commit they name is checked and confirmed
# later. A setting that changes what a checkout holds would act in the commands that write or read one, so those
# get none of this. A variable that points git at another repository, or that asks a question, goes to neither.
_NETWORK = ("ls-remote", "fetch")
_REACH = (
    "HOME", "XDG_CONFIG_HOME", "USER", "LOGNAME", "SSH_AUTH_SOCK", "GIT_SSH", "GIT_SSH_COMMAND", "GIT_SSH_VARIANT",
    "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM",
    "http_proxy", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY",
    "GIT_SSL_CAINFO", "GIT_SSL_CAPATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "CURL_CA_BUNDLE",
)


def _environment(command: str) -> dict[str, str]:
    # A status then leaves the index as it is and takes no lock; a merge still takes the locks it needs.
    base = {"GIT_OPTIONAL_LOCKS": "0", "GIT_NO_REPLACE_OBJECTS": "1", "LANG": "C", "LC_ALL": "C", "PATH": os.defpath}
    if command not in _NETWORK:
        return {**base, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    own = {name: os.environ[name] for name in _REACH if name in os.environ}
    # A credential helper or a proxy command can stand in a folder of the account's own.
    path = os.pathsep.join(filter(None, (os.defpath, os.environ.get("PATH"))))
    return {**own, **base, "PATH": path, "GIT_TERMINAL_PROMPT": "0"}


def git_said(text: str | None) -> str:
    """Git's own words on one line, printable and without credentials, at most 400 characters.

    From the first word on: the last line is often no reason, such as "Aborting" or the advice about a lock.
    """
    words = "".join(char if char.isprintable() else "?" for char in " ".join((text or "").split()))
    return _LOGIN_IN_URL.sub("", redact_secrets(words))[:400] or "nothing"


def git_command(repo: Path, runner: Callable[..., subprocess.CompletedProcess[str]], *args: str,
                cwd: Path | None = None, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    """Run one git command; one that does not end in time raises ``TimeoutError``, an ``OSError``."""
    try:
        return runner(
            ["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
             "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
             "-C", str(cwd or repo), *args],
            capture_output=True, text=True, errors="replace", timeout=timeout, env=_environment(args[0]),
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"git {args[0]} did not end within {timeout:g} s") from exc


def repository_snapshot(target_sha: str, git: Callable[..., subprocess.CompletedProcess[str]]) -> RepoSnapshot:
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", target_sha) is None:
        raise RuntimeError("update target is not a full commit")
    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none")
    assume = git("ls-files", "-v")
    sparse = git("ls-files", "-t")
    if any(result.returncode != 0 for result in (head, status, assume, sparse)):
        raise RuntimeError("repository state query failed")
    hidden = any(line[:1].islower() for line in assume.stdout.splitlines()) or any(
        line.startswith("S ") for line in sparse.stdout.splitlines())
    ff = git("merge-base", "--is-ancestor", head.stdout.strip(), target_sha)
    if ff.returncode not in (0, 1):
        raise RuntimeError("fast-forward query failed")
    return RepoSnapshot(current_sha=head.stdout.strip(), clean=not status.stdout.strip() and not hidden,
                        fast_forward=ff.returncode == 0)
