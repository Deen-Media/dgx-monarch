"""Recognize and journal supported Worker installation layouts."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..config import ClusterConfig, HostConfig
from . import (
    lifecycle,
    update_installation_remote,
    update_installation_start,
    update_retire_proof,
    update_retire_remote,
)
from .lifecycle_generation import (
    _OPERATIONS_LIBRARY,
    SYSTEM_PYTHON,
    systemd_generation_invalidator,
    validate_generation,
)
from .lifecycle_lock import locked_script
from .lifecycle_managed import start_failure_detail, stderr_tail
from .lifecycle_scripts import foreign_loop_check_shell, start_checks_shell, unit_refused
from .lifecycle_systemd import (
    MANAGER_VIEW_UNKNOWN,
    MANAGER_VIEW_UNKNOWN_DETAIL,
    UNIT_NAME,
    hardened_worker_unit,
    systemd_worker_unit,
    unit_refusal,
)
from .loop_lookup import FOREIGN_ACCOUNT_LOOP, LOOKUP_UNKNOWN, LOOKUP_UNKNOWN_DETAIL
from .systemd_unit import quote
from .update_release_types import HostRunner
from .update_types import Certainty, UpdatePreconditionError
from .worker_health import _proc_listener_target


def installation_script(request: dict[str, Any]) -> str:
    source = Path(update_installation_remote.__file__).read_text(encoding="utf-8")
    encoded = base64.b64encode(json.dumps(request).encode()).decode()
    return "# DGXM_INSTALLATION_OPERATION=" + str(request["operation"]) + "\n" + SYSTEM_PYTHON + " -I -S -B - <<'DGXM_INSTALLATION'\n" + source + "\nmain(json.loads(base64.b64decode(" + repr(encoded) + ")))\nDGXM_INSTALLATION\n"


def recognized_unit(config: ClusterConfig, host: HostConfig, snapshot: dict[str, Any]) -> bool:
    """Match complete supported unit bytes, never an ownership comment alone.

    A unit whose only difference is an earlier, well-formed policy is stale, not
    foreign, even when this release refuses one of its values: the update
    renders the current policy, and compensation restores these exact bytes
    together with the release that accepted them.
    """
    try:
        unit = base64.b64decode(snapshot["unit"], validate=True).decode()
        site, home = snapshot["site"], snapshot["home"]
        if not all(isinstance(value, str) and value.startswith("/") and not any(ord(char) < 32 for char in value) for value in (site, home)):
            return False
        if hashlib.sha256(unit.encode()).hexdigest() != snapshot["sha256"]:
            return False
        from ..monarch_launch import worker_policy_args
        from .lifecycle_managed import without_policy_suffix

        policy_suffix = " " + " ".join(quote(arg) for arg in worker_policy_args(config, host))
        stale = without_policy_suffix(unit)

        def matches(template: str, *, extra_newlines: bool = False) -> bool:
            # Preserve exact pre-0.7 units as migration/rollback inputs. Any
            # other policy tail must be a canonical, well-formed earlier policy.
            legacy = template.replace(policy_suffix + "\n", "\n")
            return any(unit in (template + tail, legacy + tail) or stale == legacy + tail
                       for tail in ("\n" * extra for extra in range(3 if extra_newlines else 1)))

        local = lifecycle._is_local(host)
        if local is None:
            return False
        managed = home + "/.local/share/dgx-monarch/src"
        if not local and site != managed and not re.fullmatch(re.escape(home) + r"/\.local/share/dgx-monarch/releases/s-[0-9a-f]{16}-[1-9][0-9]*/site", site):
            return False
        if snapshot.get("site_packages"):
            legacy = hardened_worker_unit(config, host, source=site, site_packages=snapshot["site_packages"], home=home, user=snapshot["user"])
            candidates = [legacy]
            if not local and site == managed:
                candidates.append(hardened_worker_unit(config, host, source="%h/.local/share/dgx-monarch/src", site_packages=snapshot["site_packages"], home=home, user=snapshot["user"]))
            if any(matches(candidate, extra_newlines=True) for candidate in candidates):
                return True
        canonical = systemd_worker_unit(config, host, managed_source=True)
        environment = 'Environment="PYTHONPATH=%h/.local/share/dgx-monarch/src"'
        rendered_site = site if local else site.replace(home + "/", "%h/", 1)
        normal = canonical.replace(environment, "Environment=" + quote("PYTHONPATH=" + rendered_site, preserve_home_specifier=not local))
        if matches(normal) or matches(normal.removeprefix("# dgxm-managed-unit-v1\n")):
            return True
        match = re.match(r"# dgxm-update-token=(u-[0-9a-f]{12}-[0-9a-f]{16})\n", unit)
        if match and site == managed:
            target = snapshot["live"]
            expected = home + "/.local/share/dgx-monarch/releases/" + match[1] + "/site"
            actual = str((Path(managed).parent / target["target"]).resolve()) if target["kind"] == "symlink" else ""
            return actual == expected and matches(systemd_worker_unit(config, host, managed_source=True, update_token=match[1], site_packages=snapshot.get("site_packages") or None))
        setup = re.match(r"# dgxm-setup-token=(s-[0-9a-f]{16}) ordinal=([1-9][0-9]*) source=([0-9a-f]{64})\n", unit)
        if setup:
            body = normal.removeprefix("# dgxm-managed-unit-v1\n")
            invalidator = systemd_generation_invalidator() + "\n"
            body = body.replace(invalidator, "").replace("ExecStart=", invalidator + "ExecStart=")
            body = body.replace("RestartSec=3\n", "RestartSec=3\nTimeoutStopSec=20\n")
            return matches(setup[0] + body)
        return False
    except (KeyError, TypeError, ValueError, UnicodeError):
        return False


def require_own_address(config: ClusterConfig, host: HostConfig, run: HostRunner) -> None:
    """Refuse, while nothing has changed, a host where another account's Worker loop holds the address.

    A start refuses there too, but only after the update stopped every Worker. A host that
    gives no answer passes: the next step of the staging needs one from it as well.
    """
    try:
        result = run(config, host, foreign_loop_check_shell(lifecycle._loop_regex(host)), 30)
    except (OSError, subprocess.TimeoutExpired):
        return
    _refuse_taken_address(host, result)


def _refuse_taken_address(host: HostConfig, result: subprocess.CompletedProcess[str]) -> None:
    lines = result.stdout.splitlines()
    if FOREIGN_ACCOUNT_LOOP in lines:
        print(start_failure_detail(host.name, result), file=sys.stderr)
        raise UpdatePreconditionError(
            "worker_address_taken",
            "another account runs a Worker loop on the address of a host, named in the line above, so the new "
            "release could not start there; no Worker was stopped")
    if LOOKUP_UNKNOWN in lines:
        print(f"    {host.name}: UNKNOWN ({LOOKUP_UNKNOWN_DETAIL})", file=sys.stderr)
        raise UpdatePreconditionError(
            "worker_address_unread",
            "a host, named in the line above, could not say which Worker loops run there; no Worker was stopped")


def require_start_checks(config: ClusterConfig, host: HostConfig, run: HostRunner) -> None:
    """Right before the first stop, refuse a host where a start would refuse, as ``dgxm restart`` does.

    The staging takes minutes and the question to the user as long as it takes, so its answers can be old.
    A host that gives no answer refuses too: its Worker could not be stopped, and those before it would be.
    """
    script = locked_script(config.python_bin, start_checks_shell(lifecycle._loop_regex(host), UNIT_NAME))
    try:
        result = run(config, host, script, 30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        said = (f"no answer ({type(exc).__name__}); wait for any other Worker command there to end, or fix the "
                "host or SSH fault")
    else:
        if result.returncode == 0:
            return
        _refuse_taken_address(host, result)
        if unit_refused(result.stdout):
            print(f"    {host.name}: {unit_refusal(result.stdout)}", file=sys.stderr)
            raise UpdatePreconditionError(
                "worker_start_refused",
                "a Worker could not start again on a host, for the reason in the line above; no Worker was stopped")
        said = (MANAGER_VIEW_UNKNOWN_DETAIL if MANAGER_VIEW_UNKNOWN in result.stdout.splitlines()
                else f"exit {result.returncode} {stderr_tail(result.stderr)}".rstrip())
    print(f"    {host.name}: UNKNOWN ({said})", file=sys.stderr)
    raise UpdatePreconditionError(
        "worker_start_unread",
        "a host, named in the line above, could not say whether a Worker can start there; no Worker was stopped")


def capture_installation(config: ClusterConfig, host: HostConfig, run: HostRunner) -> dict[str, Any] | None:
    try:
        result = run(config, host, installation_script({"operation": "snapshot", "python_bin": config.python_bin, "address": host.address}), 30)
        if result.returncode:
            return None
        snapshot = json.loads(result.stdout)
        return snapshot if isinstance(snapshot, dict) and recognized_unit(config, host, snapshot) else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _change_request(config: ClusterConfig, host: HostConfig, token: str, snapshot: dict[str, Any], operation: str) -> dict[str, Any]:
    unit = systemd_worker_unit(config, host, managed_source=True, update_token=token, site_packages=snapshot.get("site_packages") or None)
    return {"operation": operation, "token": token, "prior": snapshot, "unit": base64.b64encode(unit.encode()).decode()}


def settle_installation(config: ClusterConfig, host: HostConfig, token: str, snapshot: dict[str, Any], run: HostRunner) -> Certainty:
    """Read back, under the activation's own locks, a switch whose reply was lost.

    SUCCEEDED: the host switched. FAILED: it holds a state compensation
    restores, or the switch never began and is now cancelled there. UNKNOWN:
    neither could be read.
    """
    request = _change_request(config, host, token, snapshot, "settle")
    try:
        result = run(config, host, locked_script(config.python_bin, installation_script(request), generation_fence=True), 60)
    except (OSError, subprocess.TimeoutExpired):
        return Certainty.UNKNOWN
    lines = result.stdout.splitlines()
    if result.returncode == 0 and "ACTIVATED" in lines:
        return Certainty.SUCCEEDED
    if result.returncode == 0 and "ACTIVATION_PROBE_PRIOR" in lines:
        return Certainty.FAILED
    return Certainty.UNKNOWN


def retire_script(config: ClusterConfig, host: HostConfig, token: str, snapshot: dict[str, Any]) -> str:
    """The host's retire run: the helper's text, then the two retire modules' in the same globals.

    It holds the lifecycle lock, like finalize, and not the generation fence,
    so a Worker restart meanwhile still passes its start check.
    """
    request = _change_request(config, host, token, snapshot, "retire")
    script = Path(update_installation_remote.__file__).read_text(encoding="utf-8")
    for module in (update_retire_proof, update_retire_remote):
        text, name = Path(str(module.__file__)).read_text(encoding="utf-8"), module.__name__.rpartition(".")[2]
        script += "\nexec(compile(" + repr(text) + ", " + repr(name) + ", 'exec'), globals())"
    payload = base64.b64encode(json.dumps(request).encode()).decode()
    script += "\nretire_installation(json.loads(base64.b64decode(" + repr(payload) + ")))\n"
    shell = "# DGXM_INSTALLATION_OPERATION=retire\n" + SYSTEM_PYTHON + " -I -S -B - <<'DGXM_RETIRE'\n" + script + "DGXM_RETIRE\n"
    return locked_script(config.python_bin, shell)


def change_installation(config: ClusterConfig, host: HostConfig, token: str, snapshot: dict[str, Any], run: HostRunner, *, compensate: bool = False, finalize: bool = False, preflight_script: str = "") -> Certainty:
    request = _change_request(config, host, token, snapshot, "finalize" if finalize else "compensate" if compensate else "activate")
    try:
        result = run(config, host, locked_script(config.python_bin, preflight_script + "\n" + installation_script(request), generation_fence=not finalize), 60)
    except (OSError, subprocess.TimeoutExpired):
        return Certainty.UNKNOWN
    lines = result.stdout.splitlines()
    if result.returncode == 0 and ("FINALIZED" if finalize else "COMPENSATED" if compensate else "ACTIVATED") in lines:
        return Certainty.SUCCEEDED
    if result.returncode == 0 and "ACTIVATION_PROBE_PRIOR" in lines:
        return Certainty.FAILED
    return Certainty.UNKNOWN


def stop_installation(config: ClusterConfig, host: HostConfig, snapshot: dict[str, Any], run: HostRunner, preflight_script: str) -> Certainty:
    request = {"operation": "stop", "prior": snapshot, "python_bin": config.python_bin, "address": host.address}
    script = locked_script(config.python_bin, preflight_script + "\n" + installation_script(request), generation_fence=True)
    try:
        result = run(config, host, script, 90)
    except (OSError, subprocess.TimeoutExpired):
        return Certainty.UNKNOWN
    return Certainty.SUCCEEDED if result.returncode == 0 and "STOPPED" in result.stdout.splitlines() else Certainty.UNKNOWN


def start_prior_installation(config: ClusterConfig, host: HostConfig, token: str, snapshot: dict[str, Any], run: HostRunner, preflight_script: str, generation: str, *, attempted: bool = True) -> Certainty:
    validate_generation(generation)
    proc_table, endpoint = _proc_listener_target(host.address)
    request = {"token": token, "prior": snapshot, "python_bin": config.python_bin, "address": host.address, "generation": generation, "pattern": lifecycle._loop_regex(host), "proc_table": proc_table, "endpoint": endpoint, "attempted": attempted}
    source = Path(update_installation_remote.__file__).read_text(encoding="utf-8")
    starter = Path(update_installation_start.__file__).read_text(encoding="utf-8")
    generation_source = _OPERATIONS_LIBRARY
    payload = base64.b64encode(json.dumps(request).encode()).decode()
    script = source + "\ninstallation_api = dict(globals())\ngeneration_api = {}\nexec(" + repr(generation_source) + ", generation_api)\nexec(" + repr(starter) + ", globals())\nstart_restored(json.loads(base64.b64decode(" + repr(payload) + ")), installation_api, generation_api)\n"
    shell = preflight_script + "\n# DGXM_INSTALLATION_OPERATION=start_prior\n" + SYSTEM_PYTHON + " -I -S -B - <<'DGXM_PRIOR_START'\n" + script + "DGXM_PRIOR_START\n"
    try:
        result = run(config, host, locked_script(config.python_bin, shell), 90)
    except (OSError, subprocess.TimeoutExpired):
        return Certainty.UNKNOWN
    return Certainty.SUCCEEDED if result.returncode == 0 and "STARTED_PRIOR" in result.stdout.splitlines() else Certainty.UNKNOWN
