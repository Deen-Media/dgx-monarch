"""Resolve a fetched update target, including the remote default branch."""
from __future__ import annotations

import re
import subprocess
from collections.abc import Callable

from .update_repository import git_said
from .update_types import DEFAULT_TARGET, UpdatePreconditionError

_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def _from_origin(git: Callable[..., subprocess.CompletedProcess[str]], *args: str) -> subprocess.CompletedProcess[str]:
    """Run a command that needs origin; a failure is a refusal with git's own words, before any change."""
    try:
        result = git(*args, timeout=180)
        if result.returncode == 0:
            return result
        said = git_said(result.stderr)
    except TimeoutError as exc:
        said = git_said(str(exc))
    raise UpdatePreconditionError("target_fetch_failed", (
        f"origin could not be read, so nothing was changed. git said: {said}. This fetch uses your proxy, "
        "certificate and git settings and your ssh agent, but it can ask no question: a key with a passphrase must be "
        "in the agent, and a password must come from a credential helper. Once `git fetch origin` works in this "
        "checkout without a question, run the update again"))


def resolve_target(target_ref: str, git: Callable[..., subprocess.CompletedProcess[str]]) -> str:
    if (
        not target_ref or len(target_ref) > 256 or target_ref.startswith("-")
        or any(ord(ch) < 33 for ch in target_ref)
    ):
        raise RuntimeError("update target reference is invalid")
    if target_ref == DEFAULT_TARGET:
        advertised = _from_origin(git, "ls-remote", "--symref", "origin", "HEAD")
        lines = advertised.stdout.splitlines()
        refs = [line.removeprefix("ref: ").removesuffix("\tHEAD")
                for line in lines if line.startswith("ref: ") and line.endswith("\tHEAD")]
        shas = [line.removesuffix("\tHEAD") for line in lines
                if not line.startswith("ref: ") and line.endswith("\tHEAD")]
        if (
            len(refs) != 1 or len(shas) != 1
            or not refs[0].startswith("refs/heads/") or _SHA.fullmatch(shas[0]) is None
        ):
            raise RuntimeError("origin default branch was not advertised exactly")
        branch, expected = refs[0], shas[0]
        if git("check-ref-format", branch).returncode != 0:
            raise RuntimeError("origin default branch reference is invalid")
        _from_origin(git, "fetch", "--prune", "origin", branch)
        resolved = git("rev-parse", "--verify", "--end-of-options", "FETCH_HEAD^{commit}")
        if resolved.returncode != 0 or resolved.stdout.strip() != expected:
            raise RuntimeError("origin default branch changed during target resolution")
        return expected
    _from_origin(git, "fetch", "--prune", "origin")
    resolved = git("rev-parse", "--verify", "--end-of-options", f"{target_ref}^{{commit}}")
    target = resolved.stdout.strip()
    if resolved.returncode != 0 or _SHA.fullmatch(target) is None:
        raise RuntimeError("update target did not resolve exactly")
    return target
