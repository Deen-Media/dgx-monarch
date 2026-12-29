"""User-facing adapter for the plan-first guided setup backend."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import sys
from argparse import Namespace
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from .. import TORCHMONARCH_PIN
from ..config import FABRIC_PROFILES, unmapped_bind_ip
from ..config_schema import MAX_CLUSTER_HOSTS, MAX_GPUS_PER_HOST, MAX_WORLD_SIZE
from ..operator_profiles import PROFILE_NAMES, ProfileRefusal
from . import setup_command
from .ask import ask
from .legacy_init import dgxm_command
from .receipt_preflight import check_receipt_destination
from .setup_config_types import ConfigFileRefused
from .setup_models import CandidateHost, SetupOutcome, SetupPlan, SetupRequest
from .setup_services_report import PLACEMENT_ACTIONS, dropins_named

_DEFAULT_CONFIG = Path("~/.config/dgx-monarch/cluster.toml")
_INPUT_MESSAGE = "setup input is invalid; review the explicit host and setup options"
_IO_MESSAGE = "setup stopped before it finished: a local read or write failed, or an unexpected error occurred"
_PROFILE_MESSAGE = "the requested profile is unavailable for the observed hardware; use --profile balanced"
_CANCEL_MESSAGE = "setup was cancelled before completion"
_JSON_APPLY_MESSAGE = "JSON apply requires --yes so stdout remains a single machine-readable object"
_FABRIC_MESSAGE = (
    f"--fabric-profile must be one of {', '.join(sorted(FABRIC_PROFILES))}; single-node takes one host only"
)
_RECEIPT_MESSAGE = (
    "setup changed nothing, because no receipt can be written at --receipt: give an absolute path that does not "
    "exist yet, in a folder of this account where no folder above is a link, or is open to writing by its group or "
    "by others without the sticky bit, or leave --receipt out"
)
_HOME_MESSAGE = "setup input is invalid: a path names the home folder of an account that this host does not have"
_INPUT_MESSAGES = frozenset({_INPUT_MESSAGE, _JSON_APPLY_MESSAGE, _FABRIC_MESSAGE, _RECEIPT_MESSAGE, _HOME_MESSAGE})
_NO_ANSWER_ACTION = (
    "The setup probe did not finish on this host. Check first that this account can open an SSH session to it "
    "with no prompt (name, user, key and accepted host key), then rerun setup."
)
_BLOCKER_ACTIONS = {
    **PLACEMENT_ACTIONS,
    "probe_failed": _NO_ANSWER_ACTION,
    "transport_unavailable": _NO_ANSWER_ACTION,
    "rdma_port_not_active": (
        "No RDMA port is active on this host. Check its fabric cable and link, then rerun setup."
    ),
    "fabric_profile_not_inferred": (
        "Setup picks the fabric profile only when every host answers, each has an active RDMA port and all those "
        "ports share one link layer, Ethernet or InfiniBand. Fix the host that another blocker names, or compare "
        "link_layers in the probes, then rerun setup; or pass --fabric-profile. This plan shows generic-roce in "
        "its place."
    ),
    "profile_hardware_not_observed": (
        "The advanced profile needs the GPU facts of every host, and at least one host gave none. Fix the "
        "blockers that name a host, then rerun setup, or use --profile balanced. This plan shows balanced "
        "in its place."
    ),
    "config_folder_writable_by_others": (
        "Another account can write a folder on the path to the cluster config. Run `namei -l` on that path, "
        "take the write access away (chmod g-w,o-w, or setfacl -b for an access list), then rerun setup; "
        "or choose another place with --output."
    ),
    "config_folder_linked": (
        "A folder on the path to the cluster config is a symbolic link, which setup does not follow. "
        "Pass the real path with --output, then rerun setup."
    ),
    "config_folder_unusable": (
        "This account must own the folder that holds the cluster config and be able to read, write and enter it, "
        "or be able to make it, and every part of the path above it must be a folder this account can enter. "
        "Run `namei -l` on that path and correct it, or choose another place with --output, then rerun setup."
    ),
    "artifact_unreadable": (
        "At least one host has this file but could not read all of it, or it changed during the read. Let a "
        "running copy finish and make the file readable to the account setup uses there, then rerun setup."
    ),
    "python_unavailable": (
        "Make the configured interpreter executable on this host, or rerun setup with "
        "--python-bin pointing to Python 3.11 or newer."
    ),
    "python_version_unsupported": (
        "Install Python 3.11 or newer, then rerun setup with --python-bin pointing to that interpreter."
    ),
    "cuda_torch_unavailable": (
        "Install a CUDA-enabled PyTorch build in the configured interpreter, confirm CUDA is available, "
        "then rerun setup."
    ),
    "torchmonarch_pin_mismatch": (
        f"Install torchmonarch=={TORCHMONARCH_PIN} in the configured interpreter, then rerun setup."
    ),
    "comfy_missing": (
        "Install ComfyUI separately, then set --comfy-dir to its checkout and rerun setup; "
        "see docs/INSTALL.md."
    ),
    "comfy_runtime_marker_missing": (
        "Point --comfy-dir at a ComfyUI checkout containing comfy/sd.py, then rerun setup; "
        "see docs/INSTALL.md."
    ),
    # A re-apply keeps the existing file's operator tables; one that fails the
    # checks blocks it (setup_config_carry.py, docs/CLUSTER.md#re-running-setup).
    "existing_config_invalid_toml": (
        "Correct the existing cluster config's TOML syntax, or move the file aside, then rerun setup; "
        "setup must read the file to keep its override tables."
    ),
    "existing_config_fabric_invalid": (
        "Correct or remove each [fabric.<name>] table that refused_tables names in the existing "
        "cluster config, then rerun setup; see docs/CLUSTER.md#fabric-profiles."
    ),
    "existing_config_worker_args_invalid": (
        "Correct or remove your keys in the existing config's [worker_args] table, then rerun setup; "
        "with the profile's residency keys they must pass the [worker_args] checks."
    ),
    "existing_config_monarch_invalid": (
        "Correct or remove the existing config's [monarch] table, then rerun setup; each host_targets "
        "entry must name a host this setup lists."
    ),
    "existing_config_unknown_table": (
        "Correct the name of each table that refused_tables names in the existing cluster config, or remove the "
        "table, then rerun setup; no release knows it, so setup would drop it."
    ),
    "existing_config_studio_invalid": (
        "Correct or remove the existing config's [studio] table, then rerun setup; "
        "see docs/CLUSTER.md#studio-optional."
    ),
}


class SetupCliInputError(ValueError):
    """Invalid setup input, reported with one of a few fixed messages, a path-free reason and never the input itself."""

    def __init__(self, message: str = _INPUT_MESSAGE, reason: str = "") -> None:
        self.public_message = (message if message in _INPUT_MESSAGES else _INPUT_MESSAGE) + reason
        super().__init__(self.public_message)


def _prompt(label: str) -> str:
    """Prompt on stderr so an interactive JSON run keeps stdout parseable."""
    print(label, end="", file=sys.stderr, flush=True)
    return ask()


def _clean(value: object, *, required: bool = False) -> str:
    if not isinstance(value, str):
        raise SetupCliInputError(_INPUT_MESSAGE)
    text = value.strip()
    if required and not text:
        raise SetupCliInputError(_INPUT_MESSAGE)
    if len(text) > 4096 or any(ord(char) < 32 or ord(char) == 127 for char in text):
        raise SetupCliInputError(_INPUT_MESSAGE)
    return text


def _positive_int(value: object, maximum: int) -> int:
    if isinstance(value, bool):
        raise SetupCliInputError(_INPUT_MESSAGE)
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        number = int(value.strip())
    else:
        raise SetupCliInputError(_INPUT_MESSAGE)
    if not 1 <= number <= maximum:
        raise SetupCliInputError(_INPUT_MESSAGE)
    return number


def _literal_ip(value: object) -> str:
    text = _clean(value, required=True)
    try:
        address, mapped = unmapped_bind_ip(text)
    except ValueError as exc:
        raise SetupCliInputError(_INPUT_MESSAGE) from exc
    # The cluster.toml loader refuses an IPv4-mapped literal, so setup refuses
    # it too instead of writing the unwrapped address in its place.
    if mapped or address.is_unspecified or address.is_multicast:
        raise SetupCliInputError(_INPUT_MESSAGE)
    return address.compressed


def parse_host_spec(spec: object) -> CandidateHost:
    """Parse ``NAME,FABRIC_IP[,GPUS[,SSH_USER[,COMFY_DIR]]]`` strictly."""
    text = _clean(spec, required=True)
    fields = text.split(",")
    if not 2 <= len(fields) <= 5:
        raise SetupCliInputError(_INPUT_MESSAGE)
    fields.extend([""] * (5 - len(fields)))
    name = _clean(fields[0], required=True)
    if name.startswith("-") or any(char.isspace() for char in name):
        raise SetupCliInputError(_INPUT_MESSAGE)
    fabric_ip = _literal_ip(fields[1])
    gpus = 1 if not fields[2].strip() else _positive_int(fields[2], MAX_GPUS_PER_HOST)
    ssh_user = _clean(fields[3])
    if ssh_user and (ssh_user.startswith("-") or any(char.isspace() for char in ssh_user)):
        raise SetupCliInputError(_INPUT_MESSAGE)
    comfy_dir = _clean(fields[4])
    return CandidateHost(name, fabric_ip, gpus, ssh_user, comfy_dir)


def _string_list(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise SetupCliInputError(_INPUT_MESSAGE)
    if not all(isinstance(item, str) for item in value):
        raise SetupCliInputError(_INPUT_MESSAGE)
    return tuple(value)


def _interactive_hosts(ask: Callable[[str], str]) -> tuple[CandidateHost, ...]:
    count = _positive_int(ask(f"Host count [1..{MAX_CLUSTER_HOSTS}]: "), MAX_CLUSTER_HOSTS)
    hosts = []
    for ordinal in range(1, count + 1):
        name = _clean(ask(f"Host {ordinal} SSH name: "), required=True)
        address = _literal_ip(ask(f"Host {ordinal} fabric IP: "))
        raw_gpus = ask(f"Host {ordinal} GPU count [1]: ").strip()
        gpus = 1 if not raw_gpus else _positive_int(raw_gpus, MAX_GPUS_PER_HOST)
        ssh_user = _clean(ask(f"Host {ordinal} SSH user [current user]: "))
        comfy_dir = _clean(ask(f"Host {ordinal} ComfyUI directory [cluster default]: "))
        hosts.append(CandidateHost(name, address, gpus, ssh_user, comfy_dir))
    return tuple(hosts)


def collect_hosts(specs: object, *, ask: Callable[[str], str] | None = None) -> tuple[CandidateHost, ...]:
    """Use explicit specs, or ask for an explicit inventory without scanning."""
    raw = _string_list(specs)
    hosts = tuple(parse_host_spec(spec) for spec in raw) if raw else _interactive_hosts(ask or _prompt)
    if len(hosts) > MAX_CLUSTER_HOSTS or sum(host.gpus for host in hosts) > MAX_WORLD_SIZE:
        raise SetupCliInputError(_INPUT_MESSAGE)
    if len({host.name for host in hosts}) != len(hosts):
        raise SetupCliInputError(_INPUT_MESSAGE)
    return hosts


def _value(args: Namespace, name: str, default: object = None) -> object:
    return getattr(args, name, default)


def _flag(args: Namespace, name: str) -> bool:
    value = _value(args, name, False)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise SetupCliInputError(_INPUT_MESSAGE)
    return value


def _optional_text(args: Namespace, name: str, default: str = "") -> str:
    value = _value(args, name, default)
    if value is None:
        return default
    return _clean(value)


def _path(value: object, *, default: Path | None = None, absolute: bool = False) -> Path | None:
    if value is None or (isinstance(value, str) and value == ""):
        result = default
    elif isinstance(value, (str, Path)):
        result = Path(value)
    else:
        raise SetupCliInputError(_INPUT_MESSAGE)
    if result is None:
        return None
    expanded = os.path.expanduser(result)
    if expanded.startswith("~"):
        raise SetupCliInputError(_HOME_MESSAGE)
    if absolute and not os.path.isabs(expanded):
        raise SetupCliInputError(_INPUT_MESSAGE)
    return result


def request_from_args(args: Namespace, *, ask: Callable[[str], str] | None = None) -> SetupRequest:
    """Validate a parser namespace and construct the backend request."""
    ask = ask or _prompt
    raw_hosts = _value(args, "host", _value(args, "hosts"))
    hosts = collect_hosts(raw_hosts, ask=ask)
    client_value = _value(args, "client_ip")
    if client_value in (None, "") and not _string_list(raw_hosts):
        client_value = ask("Driver/client fabric IP: ")
    client_ip = _literal_ip(client_value)
    profile = _optional_text(args, "profile", "balanced") or "balanced"
    if profile not in PROFILE_NAMES:
        raise SetupCliInputError(_INPUT_MESSAGE)
    fabric = _optional_text(args, "fabric_profile") or None
    if fabric is not None and (fabric not in FABRIC_PROFILES or (fabric == "single-node" and len(hosts) > 1)):
        raise SetupCliInputError(_FABRIC_MESSAGE)
    configured = _value(args, "setup_config_path")
    if configured is None or (isinstance(configured, str) and not configured):
        configured = _value(args, "config")
    config_path = _path(configured, default=_DEFAULT_CONFIG)
    if config_path is None:  # the default above makes this defensive only
        raise SetupCliInputError(_INPUT_MESSAGE)
    receipt = _path(_value(args, "receipt"), absolute=True)
    if receipt is not None:  # found out only at the write, the hosts would be changed and no receipt left
        try:
            check_receipt_destination(receipt)
        except (ValueError, OSError) as exc:
            raise SetupCliInputError(_RECEIPT_MESSAGE, f" ({getattr(exc, 'strerror', None) or exc})") from exc
    artifacts = tuple(_clean(item, required=True) for item in _string_list(_value(args, "artifact")))
    return SetupRequest(
        hosts=hosts,
        client_ip=client_ip,
        config_path=config_path,
        profile=profile,
        fabric_profile=fabric,
        python_bin=_optional_text(args, "python_bin", "python3") or "python3",
        ssh_key=_optional_text(args, "ssh_key"),
        comfy_dir=_optional_text(args, "comfy_dir"),
        transport_security=("trusted_fabric" if _flag(args, "acknowledge_trusted_fabric") else ""),
        artifacts=artifacts,
        apply=_flag(args, "apply"),
        assume_yes=_flag(args, "yes"),
        install_service=_flag(args, "install_service"),
        start_workers=_flag(args, "start_worker_service"),
        verify=_flag(args, "verify"),
        privileged_process_inspection=_flag(args, "privileged_process_inspection"),
        receipt_path=receipt,
    )


def _blocker_kind(blocker: str) -> str:
    fields = blocker.split("_", 2)
    if len(fields) == 3 and fields[0] in {"host", "artifact"} and fields[1].isascii() and fields[1].isdigit():
        return fields[2] if fields[0] == "host" else f"artifact_{fields[2]}"
    return blocker


def _plan_payload(plan: SetupPlan) -> dict[str, object]:
    payload = plan.as_dict()
    raw_blockers = payload.get("blockers")
    blockers = raw_blockers if isinstance(raw_blockers, list) else []
    probes = payload.get("probes")
    said = {f"host_{probe['ordinal']}_probe_failed": f" Its last error line: {probe['error']}"
            for probe in (probes if isinstance(probes, list) else []) if "error" in probe}
    payload["remediations"] = [
        {"blocker": blocker, "action": _BLOCKER_ACTIONS[kind] + said.get(blocker, "")}
        for blocker in blockers
        if isinstance(blocker, str) and (kind := _blocker_kind(blocker)) in _BLOCKER_ACTIONS
    ]
    return payload


def print_plan(plan: SetupPlan, *, stream: TextIO | None = None) -> None:
    """Print sanitized facts followed by the exact, terminal-only config diff."""
    if stream is None:
        stream = sys.stdout
    print("setup plan (sanitized):", file=stream)
    print(json.dumps(_plan_payload(plan), indent=2, sort_keys=True), file=stream)
    print("config diff (exact; terminal only):", file=stream)
    if plan.diff:
        stream.write(plan.diff)
        if not plan.diff.endswith("\n"):
            stream.write("\n")
    else:
        print("(no config changes)", file=stream)


def _table_names(payload: dict[str, object], key: str) -> str:
    tables = payload.get(key)
    if not isinstance(tables, list):
        return ""
    return ", ".join(f"[{table}]" for table in tables if isinstance(table, str))


def _print_existing_tables(plan: SetupPlan, *, stream: TextIO | None = None) -> None:
    """Name the existing file's tables the plan keeps, and those that block it."""
    payload = plan.as_dict()
    kept = _table_names(payload, "kept_tables")
    refused = _table_names(payload, "refused_tables")
    if kept:
        print(f"  existing config tables kept: {kept}", file=stream or sys.stdout)
    if refused:
        print(
            f"  existing config tables refused: {refused}; correct or remove them in that file, "
            "then run setup again",
            file=stream or sys.stdout,
        )


def _result_payload(request: SetupRequest, outcome: SetupOutcome) -> dict[str, object]:
    """Build JSON only from backend disclosure-safe views, never the plan diff."""
    payload = {"operation": "setup", **outcome.as_dict()}
    payload["plan"] = _plan_payload(outcome.plan)
    if request.receipt_path is not None and not outcome.receipt_written:
        payload["status"] = "failed" if outcome.status == "planned" else "partial"
        if not payload.get("failure"):
            payload["failure"] = "receipt_write_unknown" if outcome.receipt_written is None else "receipt_write_failed"
    return payload


def _result_code(request: SetupRequest, outcome: SetupOutcome) -> int:
    if request.receipt_path is not None and not outcome.receipt_written:
        return 1
    if outcome.failure in {"confirmation_declined", "readiness_blocked"}:
        return 2
    if outcome.status in {"failed", "partial"}:
        return 1
    return 0


def _emit_error(code: str, message: str, *, as_json: bool, stream: TextIO | None = None) -> None:
    target = stream if stream is not None else (sys.stdout if as_json else sys.stderr)
    if as_json:
        print(
            json.dumps(
                {
                    "operation": "setup",
                    "status": "refused" if code != "setup_failed" else "failed",
                    "error": {"code": code, "message": message},
                },
                sort_keys=True,
            ),
            file=target,
        )
    else:
        print(f"setup: {message}", file=target)


def run(args: Namespace) -> int:
    """Build one frozen plan, present it, and apply that same plan if requested."""
    json_value = _value(args, "json", False)
    json_mode = json_value is True
    try:
        if json_value is not None and not isinstance(json_value, bool):
            raise SetupCliInputError(_INPUT_MESSAGE)
        request = request_from_args(args)
        if json_mode and request.apply and not request.assume_yes:
            raise SetupCliInputError(_JSON_APPLY_MESSAGE)
        capture = contextlib.redirect_stdout(io.StringIO()) if json_mode else contextlib.nullcontext()
        with capture:
            plan = setup_command.build_setup_plan(request)
        if not json_mode:
            print_plan(plan)
        with capture, dropins_named() as dropins:
            outcome = setup_command.run_setup(request, plan=plan)
    except ProfileRefusal:
        _emit_error("profile_refused", _PROFILE_MESSAGE, as_json=json_mode)
        return 2
    except SetupCliInputError as exc:
        _emit_error("input_invalid", exc.public_message, as_json=json_mode)
        return 2
    except ValueError:
        _emit_error("input_invalid", _INPUT_MESSAGE, as_json=json_mode)
        return 2
    except EOFError:
        _emit_error("cancelled", _CANCEL_MESSAGE, as_json=json_mode)
        return 2
    except KeyboardInterrupt:
        _emit_error("cancelled", _CANCEL_MESSAGE, as_json=json_mode)
        raise
    except OSError as exc:
        message = (f"setup stopped before it finished: {exc}; "
                   + exc.next_step("setup", "give its real path with --output")
                   if isinstance(exc, ConfigFileRefused) else _IO_MESSAGE)
        _emit_error("setup_failed", message, as_json=json_mode)
        return 1
    except Exception:
        _emit_error("setup_failed", _IO_MESSAGE, as_json=json_mode)
        return 1

    if json_mode:
        payload = _result_payload(request, outcome)
        print(json.dumps({**payload, **({"dropins": dropins} if dropins else {})}, indent=2, sort_keys=True))
    else:
        display_status = (
            "failed"
            if request.receipt_path is not None and not outcome.receipt_written and outcome.status == "planned"
            else outcome.status
        )
        print(f"setup: {display_status}")
        if outcome.failure:
            print(f"  result: {outcome.failure}")
        if outcome.unanswered:
            dgxm = dgxm_command(outcome.plan.config_path)
            print(f"  not verified: the doctor got no answer to: {', '.join(outcome.unanswered)}. No check failed and "
                  f"nothing was undone; run `{dgxm} doctor` to ask again")
        _print_existing_tables(outcome.plan)
        if outcome.receipt_written is None:
            where = f"at {request.receipt_path}" if request.receipt_path is not None else "in your receipts folder"
            print(f"  receipt: UNKNOWN (it may be on disk {where}; check it before you run setup again)")
        elif request.receipt_path is not None and not outcome.receipt_written:
            print("  receipt: FAILED (requested receipt was not written)")
        elif outcome.receipt_written:
            print("  receipt: written")
        if outcome.status == "succeeded" and _result_code(request, outcome) == 0:
            command = shlex.join([sys.executable, "-m", "dgx_monarch", "launcher", "--help"])
            print(f"  optional normal-terminal access: {command}")
    return _result_code(request, outcome)
