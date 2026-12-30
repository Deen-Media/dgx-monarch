"""Plan-first setup for explicit hosts, with all mutations behind ``SetupOps``."""

from __future__ import annotations

import functools
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from ..operator_profiles import ProfileRefusal, ProfileResolution, compile_profile
from . import operator_receipt
from .operator_receipt import publish_receipt, receipt_failure
from .setup_config_carry import KEPT_WARNING, CarriedCandidate, carry_existing_tables, config_diff, kept_counts
from .setup_config_io import (
    ConfigSnapshot,
    decode_snapshot,
    recommend_fabric,
    render_setup_config,
    setup_readiness,
)
from .setup_config_lock import SetupConfigLockUnavailable
from .setup_config_parent import FOLDER_LINKED, FOLDER_UNUSABLE, FOLDER_WRITABLE, config_parent_blocker
from .setup_config_types import ConfigFileRefused
from .setup_models import CandidateHost as CandidateHost
from .setup_models import (
    SetupOps,
    SetupOutcome,
    SetupPlan,
    SetupRequest,
)
from .setup_probe import HostProbe, compare_artifacts, probe_hosts, validate_artifact_paths
from .setup_services_report import PLACEMENT_ACTIONS, placement_blocker

FABRIC_BLOCKER = "fabric_profile_not_inferred"
PROFILE_BLOCKER = "profile_hardware_not_observed"
# Stands in for a fabric profile until the probes settle one, so the plan can still be rendered.
_STAND_IN_FABRIC = "generic-roce"


def build_setup_plan(request: SetupRequest, *, ops: SetupOps | None = None) -> SetupPlan:
    ops = ops or SetupOps()
    receipt_start = ops.begin_receipt()
    source = ops.source_snapshot()
    artifacts = validate_artifact_paths(request.artifacts)
    provisional_profile = compile_profile("balanced", observations=())
    provisional_fabric = request.fabric_profile or ("single-node" if len(request.hosts) == 1 else _STAND_IN_FABRIC)
    provisional_text = _render_candidate(request, provisional_fabric, provisional_profile)
    provisional = ops.roundtrip(provisional_text)
    probes = probe_hosts(provisional, artifacts=artifacts, runner=ops.run_host)
    resolution, fabric_profile, unsettled = _choices(request, probes)
    for ordinal, host in enumerate(provisional.hosts, 1):
        if (unplaced := placement_blocker(host, ops.is_local(host))) is not None:
            unsettled.append(f"host_{ordinal}_{unplaced}")
    snapshot = _existing_config(request, ops, unsettled)
    candidate = _carried_candidate(request, fabric_profile, resolution, snapshot)
    text = candidate.text
    config = ops.roundtrip(text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    diff = _config_diff(snapshot, text)
    changed = snapshot.digest != digest
    warning = _gate_warning(snapshot, changed)
    comparisons = compare_artifacts(probes, len(artifacts))
    blockers, warnings = setup_readiness(
        probes=probes,
        expected_gpus=[host.gpus for host in request.hosts],
        artifacts=comparisons,
        fabric_profile=fabric_profile,
        install_service=request.install_service,
        start_workers=request.start_workers,
        verify=request.verify,
        transport_security=request.transport_security,
    )
    blockers = sorted({*blockers, *candidate.blockers, *unsettled})
    warnings.extend(_existing_config_warnings(snapshot, changed, candidate))
    return SetupPlan(
        config_path=Path(request.config_path).expanduser().absolute(),
        config_text=text,
        config=config,
        snapshot=snapshot,
        receipt_start=receipt_start,
        source=source,
        request_binding=request.binding(),
        probes=probes,
        artifacts=comparisons,
        resolution=resolution,
        recommended_profile="balanced",
        fabric_profile=fabric_profile,
        topology="auto",
        config_digest=digest,
        current_digest=snapshot.digest,
        diff=diff,
        gate_context_changes=changed,
        gate_warning=warning,
        privileged_process_inspection=request.privileged_process_inspection,
        blockers=tuple(blockers),
        warnings=tuple(sorted(set(warnings))),
        kept_tables=candidate.kept,
        refused_tables=candidate.refused,
    )


def run_setup(request: SetupRequest, *, ops: SetupOps | None = None, plan: SetupPlan | None = None) -> SetupOutcome:
    ops = ops or SetupOps()
    plan = build_setup_plan(request, ops=ops) if plan is None else _validated_plan(request, plan, ops)
    builder = plan.receipt_start.materialize(
        ops.receipt_builder, request.profile, plan.config_digest, plan.source.manifest
    )
    reachable = sum(probe.reachable for probe in plan.probes)
    builder.add_step(
        "host_probe",
        "succeeded" if reachable == len(plan.probes) else "failed",
        counts={"hosts": len(plan.probes), "reachable": reachable},
    )
    builder.add_step(
        "profile_compile",
        "succeeded" if PROFILE_BLOCKER not in plan.blockers else "failed",
        counts={"hosts": len(plan.probes)},
    )
    builder.add_step(
        "config_plan",
        "succeeded" if not plan.blockers else "failed",
        counts={"blockers": len(plan.blockers), "warnings": len(plan.warnings)},
        notes=[
            plan.gate_warning,
            "Privileged process inspection: "
            + (
                "requested; an administrator must start the root process inspector on each host."
                if request.privileged_process_inspection
                else "not requested."
            ),
        ],
    )
    if plan.kept_tables:
        builder.add_step(KEPT_WARNING, "succeeded", counts=kept_counts(plan.kept_tables))
    if not request.apply:
        receipt = builder.finish("planned", notes=["No config or service change was requested."])
        written = publish_receipt(ops.write_receipt, receipt, request.receipt_path, required=False)
        return SetupOutcome("planned", plan, False, False, False, False, None, receipt, written)
    if plan.blockers:
        builder.add_step("readiness_blocked", "failed")
        receipt = builder.finish("failed", notes=["Setup refused before any change: readiness checks found blockers."])
        written = publish_receipt(ops.write_receipt, receipt, request.receipt_path, required=True)
        blocked_status: operator_receipt.ReceiptStatus = "failed" if written else "partial"
        failure = receipt_failure("readiness_blocked", written)
        return SetupOutcome(blocked_status, plan, False, False, False, False, failure, receipt, written)
    if not request.assume_yes and ops.confirm("Apply the reviewed setup plan? [y/N] ") is not True:
        receipt = builder.finish("planned", notes=["The operator did not confirm the plan."])
        written = publish_receipt(ops.write_receipt, receipt, request.receipt_path, required=False)
        return SetupOutcome("planned", plan, False, False, False, False, "confirmation_declined", receipt, written)
    from .setup_apply import run_confirmed_setup

    entered = False
    try:
        with ops.config_lock(plan.config_path):
            entered = True
            return run_confirmed_setup(request, ops, plan, builder)
    except BaseException as error:
        if entered:
            raise
        if isinstance(error, SetupConfigLockUnavailable):
            print(f"  this machine: setup changed nothing: {error}", file=sys.stderr)
        return _lock_failure(request, ops, plan, builder, error)


def _lock_failure(
    request: SetupRequest,
    ops: SetupOps,
    plan: SetupPlan,
    builder: Any,
    primary: BaseException,
) -> SetupOutcome:
    """Record a config-lock failure in a receipt; re-raise the first cancellation, if any, instead of returning."""
    interruption = primary if not isinstance(primary, Exception) else None
    receipt: dict[str, object] = {}
    try:
        builder.add_step("config_lock_unavailable", "failed")
        receipt = cast(
            dict[str, object],
            builder.finish("failed", notes=["The config lock was unavailable, so no config or service changed."]),
        )
    except BaseException as receipt_error:
        if interruption is None and not isinstance(receipt_error, Exception):
            interruption = receipt_error
    try:
        written = publish_receipt(ops.write_receipt, receipt, request.receipt_path, required=True)
    except BaseException as publish_error:
        written = False
        if interruption is None and not isinstance(publish_error, Exception):
            interruption = publish_error
    if interruption is not None:
        if interruption is primary:
            raise primary
        raise interruption from primary
    status: operator_receipt.ReceiptStatus = "failed" if written else "partial"
    failure = receipt_failure("config_lock_unavailable", written)
    return SetupOutcome(status, plan, False, False, False, False, failure, receipt, written)


def _choices(request: SetupRequest, probes: Sequence[HostProbe]) -> tuple[ProfileResolution, str, list[str]]:
    """Return the plan's profile and fabric, and the blockers for what this machine and the probes leave unsettled.

    A host that did not answer leaves the fabric, and the advanced profile, undecided, and hosts whose ports differ
    leave the fabric so. A stand-in then fills the plan and a blocker says so, beside any blocker that names a host.
    """
    folder = config_parent_blocker(request.config_path.expanduser().absolute().parent)
    blockers = [folder] if folder is not None else []
    try:
        resolution = compile_profile(
            request.profile, observations=tuple(probe.hardware_observation() for probe in probes)
        )
    except ProfileRefusal as refusal:
        if refusal.hardware_class != "unknown":
            raise  # the hosts answered, and their hardware rules the profile out
        resolution = compile_profile("balanced", observations=())
        blockers.append(PROFILE_BLOCKER)
    fabric = request.fabric_profile or recommend_fabric(probes)
    if fabric is None:
        fabric = _STAND_IN_FABRIC
        blockers.append(FABRIC_BLOCKER)
        blockers.extend(
            f"host_{probe.ordinal}_rdma_port_not_active"
            for probe in probes
            if probe.python_available and not probe.link_layers
        )
    return resolution, fabric, blockers


def _existing_config(request: SetupRequest, ops: SetupOps, unsettled: Sequence[str]) -> ConfigSnapshot:
    """Read the existing config. Where it cannot be read and its folder blocks the plan, show the config as new."""
    try:
        return ops.snapshot(request.config_path)
    except (PermissionError, NotADirectoryError, ConfigFileRefused):
        if {FOLDER_LINKED, FOLDER_UNUSABLE, FOLDER_WRITABLE}.isdisjoint(unsettled):
            raise
        return ConfigSnapshot(request.config_path.expanduser().absolute(), False, b"", None, None, None)


def _carried_candidate(
    request: SetupRequest, fabric_profile: str, resolution: ProfileResolution, snapshot: ConfigSnapshot
) -> CarriedCandidate:
    """Render the candidate and keep the existing file's operator tables in it."""
    return carry_existing_tables(
        functools.partial(_render_candidate, request, fabric_profile),
        decode_snapshot(snapshot) if snapshot.existed else None,
        resolution,
        [host.name for host in request.hosts],
    )


def _existing_config_warnings(snapshot: ConfigSnapshot, changed: bool, candidate: CarriedCandidate) -> list[str]:
    warnings = [KEPT_WARNING] if candidate.kept else []
    if snapshot.existed and changed:
        warnings.append("existing_config_replacement_planned")
    elif snapshot.existed and snapshot.mode != 0o600:
        warnings.append("config_mode_hardening_planned")
    return warnings


def _render_candidate(request: SetupRequest, fabric_profile: str, resolution: ProfileResolution) -> str:
    return render_setup_config(
        [(host.name, host.fabric_ip, host.gpus, host.ssh_user, host.comfy_dir) for host in request.hosts],
        client_ip=request.client_ip,
        fabric_profile=fabric_profile,
        resolution=resolution,
        ssh_key=request.ssh_key,
        python_bin=request.python_bin,
        comfy_dir=request.comfy_dir,
        transport_security=request.transport_security,
    )


def _validated_plan(request: SetupRequest, plan: SetupPlan, ops: SetupOps) -> SetupPlan:
    path = request.config_path.expanduser().absolute()
    if len(plan.probes) != len(request.hosts):
        raise ValueError("supplied setup plan does not match the current request")
    resolution, fabric, unsettled = _choices(request, plan.probes)
    # Where a host is stays as the plan found it: a name can resolve for the plan and fail a moment later, which says
    # nothing about the request. The service step looks it up anew before it changes anything.
    placed = {f"host_{ordinal}_{name}" for ordinal in range(1, len(request.hosts) + 1) for name in PLACEMENT_ACTIONS}
    unsettled.extend(placed.intersection(plan.blockers))
    candidate = _carried_candidate(request, plan.fabric_profile, resolution, plan.snapshot)
    rendered = candidate.text
    config = ops.roundtrip(rendered)
    comparisons = compare_artifacts(plan.probes, len(request.artifacts))
    blockers, warnings = setup_readiness(
        probes=plan.probes,
        expected_gpus=[host.gpus for host in request.hosts],
        artifacts=comparisons,
        fabric_profile=plan.fabric_profile,
        install_service=request.install_service,
        start_workers=request.start_workers,
        verify=request.verify,
        transport_security=request.transport_security,
    )
    blockers = sorted({*blockers, *candidate.blockers, *unsettled})
    warnings.extend(_existing_config_warnings(plan.snapshot, plan.gate_context_changes, candidate))
    mismatch = (
        plan.request_binding != request.binding()
        or plan.config_path != path
        or plan.snapshot.path != path
        or plan.current_digest != plan.snapshot.digest
        or plan.resolution != resolution
        or fabric != plan.fabric_profile
        or replace(config, source=plan.config.source) != plan.config
        or rendered != plan.config_text
        or hashlib.sha256(rendered.encode("utf-8")).hexdigest() != plan.config_digest
        or plan.diff != _config_diff(plan.snapshot, rendered)
        or plan.gate_context_changes != (plan.snapshot.digest != plan.config_digest)
        or plan.gate_warning != _gate_warning(plan.snapshot, plan.gate_context_changes)
        or plan.privileged_process_inspection != request.privileged_process_inspection
        or comparisons != plan.artifacts
        or tuple(blockers) != plan.blockers
        or tuple(sorted(set(warnings))) != plan.warnings
        or plan.kept_tables != candidate.kept
        or plan.refused_tables != candidate.refused
        or plan.topology != "auto"
        or plan.recommended_profile != "balanced"
    )
    if mismatch:
        raise ValueError("supplied setup plan does not match the current request")
    return plan


def _config_diff(snapshot: Any, text: str) -> str:
    return config_diff(decode_snapshot(snapshot), text)


def _gate_warning(snapshot: Any, changed: bool) -> str:
    if not changed:
        return "The config digest is unchanged, so the config does not change the Gate context."
    if not snapshot.existed:
        return "The new config starts a Gate context bound to its digest, and that context must validate before use."
    message = "The existing config will be replaced after confirmation; "
    return message + "its digest changes, so contextual Gate results must revalidate."
