from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import cast

from ..config import ClusterConfig
from . import comfy_ports
from .ask import confirmed
from .cluster_smoke import exact_pass_evidence
from .update_activity import activity_snapshot, privileged_actor_count
from .update_cancellation import run_finalizer_pair
from .update_check_outcome import TIMED_OUT, doctor_outcome, smoke_outcome
from .update_dependency_contract import require_candidate_dependencies
from .update_doctor_diagnostics import report_doctor_result
from .update_driver_pin import DriverPinError, DriverPinTransition
from .update_end_state import activation_not_sent
from .update_entrypoint import run_serialized_update
from .update_inspect import inspect_checkout as _inspect_checkout
from .update_pin_diagnostic import pin_refusal_message, prior_drift_message
from .update_release import CommandRunner, ReleaseLayoutError, ReleaseManager, ReleaseMetadata
from .update_release_report import say_merge_failed, say_settings_from_before
from .update_repository import git_command, repository_snapshot
from .update_site_probe import site_matches
from .update_stage_cleanup import settle_stage_failure
from .update_support import candidate_dependencies_available as _candidate_dependencies_available
from .update_support import comfy_candidate_count as _comfy_candidate_count
from .update_support import dependencies_available as _dependencies_available
from .update_support import marked_actor_count as _count_marked_actors
from .update_support import private_root as _private_root
from .update_support import runtime_env as _runtime_env
from .update_target import resolve_target as _resolve_target
from .update_transaction import (
    DEFAULT_TARGET,
    GATE_NOTE,
    ActivitySnapshot,
    Certainty,
    ExactReadback,
    OperationResult,
    RepoSnapshot,
    StagedRelease,
    UpdateOps,
    UpdatePreconditionError,
    UpdateRequest,
)
from .update_worker_lifecycle import (
    active_generation,
    operation_from_exit,
    prior_generation,
    refused_by_changed_config,
    relay,
    require_target_config,
    start_child_timeout_s,
    start_script,
    stop_active_generation,
)
from .update_worktree import remove_worktree

_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")

_OK = OperationResult(Certainty.SUCCEEDED)
_FAILED = OperationResult(Certainty.FAILED)
_CONFIG_CHANGED = OperationResult(Certainty.FAILED, "config_changed")
_UNKNOWN = OperationResult(Certainty.UNKNOWN)


class SystemUpdateOps(UpdateOps):
    def __init__(
        self,
        repo: Path,
        config: ClusterConfig,
        *,
        driver_host: str | None = None,
        privileged_process_inspection: bool = False,
        command_runner: CommandRunner = cast(CommandRunner, subprocess.run),
        release_manager: ReleaseManager | None = None,
        pin_transition: DriverPinTransition | None = None,
        worktree_root: Path | None = None,
    ) -> None:
        if type(privileged_process_inspection) is not bool:
            raise ValueError("invalid privileged process inspection selection")
        self.repo = repo.resolve()
        self._config_path = Path(config.source).expanduser().resolve()
        self.config = replace(config, source=str(self._config_path))
        self.driver_host = driver_host
        self.privileged_process_inspection = privileged_process_inspection
        self._run = command_runner
        self._releases = release_manager or ReleaseManager(self.config, command_runner=command_runner)
        self._pins = pin_transition or DriverPinTransition(command_runner=command_runner)
        self._worktree_root = worktree_root or Path.home() / ".local" / "state" / "dgx-monarch" / "update-worktrees"
        self._config_identity = hashlib.sha256(self._config_path.read_bytes()).digest() if self._config_path.is_file() else b""
        self._checkout: Path | None = None
        self._prior_sha = ""
        self._resolved = False
        self._dependency_roots: tuple[str, ...] | None = None

    def _git(self, *args: str, cwd: Path | None = None, timeout: float = 60) -> subprocess.CompletedProcess[str]:
        return git_command(self.repo, self._run, *args, cwd=cwd, timeout=timeout)

    def resolve_target(self, target_ref: str) -> str:
        if self._resolved:
            raise RuntimeError("update target resolution was repeated")
        self._resolved = True
        return _resolve_target(target_ref, self._git)

    def repo_snapshot(self, target_sha: str) -> RepoSnapshot:
        if _SHA.fullmatch(target_sha) is None:
            raise RuntimeError("update target is not a full commit")
        if not self._config_current():
            raise RuntimeError("cluster config changed during verified update")
        slot = getattr(self._releases, "slot", None)
        if slot is not None and slot.prior_metadata is not None and not slot.remote_activated and not self._releases.prior_hosts_match():
            raise UpdatePreconditionError("prior_worker_changed", "worker release changed after staging")
        snapshot = repository_snapshot(target_sha, self._git)
        if not self._prior_sha:
            self._prior_sha = snapshot.current_sha
        return snapshot

    def activity_snapshot(self) -> ActivitySnapshot:
        return activity_snapshot(self.driver_host, self._marked_actor_count(),
                                 comfy_ports, _comfy_candidate_count)

    def _marked_actor_count(self) -> int | None:
        count = _count_marked_actors(self.config)
        if self.privileged_process_inspection:
            privileged = privileged_actor_count(self.config)
            if count is None or privileged is None:
                return None
            count = max(count, privileged)
        return count

    def stage(self, target_sha: str) -> StagedRelease:
        checkout: Path | None = None
        release_started = False
        try:
            try:
                self._releases.ensure_supported()
            except ReleaseLayoutError:
                raise UpdatePreconditionError(
                    "release_layout_unsupported",
                    "verified update could not prove a supported Worker installation",
                ) from None
            _private_root(self._worktree_root)
            checkout = Path(tempfile.mkdtemp(prefix="update-", dir=self._worktree_root))
            added = self._git("worktree", "add", "--detach", str(checkout), target_sha, timeout=120)
            if added.returncode != 0:
                raise RuntimeError("detached update worktree creation failed")
            self._checkout = checkout
            metadata, dependencies = _inspect_checkout(checkout, target_sha)
            require_target_config(checkout / "src", self._config_path, self.repo, self._run)
            if _SHA.fullmatch(self._prior_sha) is None:
                raise RuntimeError("prior driver commit was not captured")
            prior_metadata, _prior_dependencies = _inspect_checkout(self.repo, self._prior_sha)
            if not _dependencies_available(self.config, dependencies, self._run):
                raise UpdatePreconditionError(
                    "target_dependencies_unsatisfied",
                    "the target's own dependencies are not satisfied on every interpreter; the lines "
                    "above name each requirement and the interpreter that failed it, and neither "
                    "update mode installs them")
            release_started = True
            slot = self._releases.prepare(checkout, metadata)
            try:
                self._pins.prepare(
                    slot.root, prior_metadata.torchmonarch_pin, metadata.torchmonarch_pin
                )
            except DriverPinError as exc:
                raise RuntimeError("driver pin artifacts could not be staged") from exc
            if not self._pins.matches_prior():
                raise UpdatePreconditionError(
                    "driver_pin_drift", pin_refusal_message(self._pins),
                )
            prior_payload = self._pins.prior_payload_digest
            if prior_payload is None or not self._releases.attest_prior(prior_metadata, prior_payload):
                raise UpdatePreconditionError("prior_worker_drift", prior_drift_message(self._releases))
            if not self._pins.target_matches_site(slot.site):
                raise RuntimeError("worker and driver target pin artifacts do not match")
            self._dependency_roots = dependencies
            self._require_dependencies()
            status = self._git("status", "--porcelain=v1", "--untracked-files=all", cwd=checkout)
            if status.returncode != 0 or status.stdout.strip():
                raise RuntimeError("staged checkout changed during release construction")
            staged = StagedRelease(
                target_sha=metadata.target_sha,
                version=metadata.version,
                torchmonarch_pin=metadata.torchmonarch_pin,
                source_manifest=metadata.source_manifest,
                dependency_manifest=metadata.dependency_manifest,
                detached_head=True,
                pin_staged_no_deps=True,
                dependencies_validated=True,
                driver_release_ready=slot.site.is_dir(),
                worker_releases_expected=len(self.config.hosts),
                worker_releases_staged=slot.remote_staged,
                ranks_expected=self.config.world_size,
            )
            return staged
        except BaseException as error:
            settle_stage_failure(
                error, release_started=release_started, cleanup_release=self._releases.cleanup,
                cleanup_worktree=lambda: self._remove_worktree(checkout),
            )

    def confirm(self, staged: StagedRelease) -> bool:
        print(
            f"activate {staged.target_sha} (dgx-monarch {staged.version}, "
            f"torchmonarch {staged.torchmonarch_pin}) on "
            f"{staged.worker_releases_staged} worker services?"
        )
        print(GATE_NOTE)
        return confirmed("continue? [y/N] ")

    def recheck_dependencies(self) -> None:
        """Refuse before service mutation if any target prerequisite drifted or a Worker could not start again."""
        self._require_dependencies()
        self._releases.require_start_checks()

    def _require_dependencies(self) -> None:
        require_candidate_dependencies(self.config, self._dependency_roots, self._pins,
                                       self._run, _candidate_dependencies_available)

    def stop_workers(self) -> OperationResult:
        try:
            return self._releases.stop_prior_workers()
        except (OSError, ReleaseLayoutError, subprocess.TimeoutExpired):
            return _UNKNOWN

    def stop_started_workers(self, staged: StagedRelease) -> OperationResult:
        return stop_active_generation(self.config, self._releases, staged)

    def activate(self, staged: StagedRelease) -> OperationResult:
        hosts = len(self.config.hosts)
        if not self._config_current():
            return activation_not_sent("config_changed", hosts)
        try:
            snapshot = self.repo_snapshot(staged.target_sha)
        except UpdatePreconditionError:
            return activation_not_sent("release_changed", hosts)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return activation_not_sent("checkout_unread", hosts)
        if snapshot.current_sha != self._prior_sha or not snapshot.clean or not snapshot.fast_forward:
            return activation_not_sent("checkout_changed", hosts)
        return self._releases.activate_workers()

    def compensate(self, staged: StagedRelease) -> OperationResult:
        return self._releases.compensate_workers() if self._driver_unmoved() else _UNKNOWN

    def start_target_workers(self, staged: StagedRelease) -> OperationResult:
        generation = active_generation(self._releases, staged)
        if generation is None:
            return _UNKNOWN
        script = start_script()
        try:
            if not self._config_current():
                return refused_by_changed_config(self.config, generation)
            self._releases.ensure_supported()
            site = self._runtime_site()
            result = self._run([sys.executable, "-c", script, str(self._config_path), generation], cwd=self.repo,
                               capture_output=True, text=True, timeout=start_child_timeout_s(len(self.config.hosts)),
                               env=_runtime_env(site))
        except subprocess.TimeoutExpired as exc:
            relay(exc.stdout)
            return _UNKNOWN
        except (OSError, ReleaseLayoutError):
            return _UNKNOWN
        relay(result.stdout)
        relay(result.stderr)
        return operation_from_exit(result.returncode)

    def start_prior_workers(self, staged: StagedRelease) -> OperationResult:
        generation = prior_generation(self._releases, staged)
        if generation is None:
            return _UNKNOWN
        if not self._config_current():
            say_settings_from_before("the old release's Workers start")
        try:
            return self._releases.start_prior_workers(generation)
        except (OSError, ReleaseLayoutError, subprocess.TimeoutExpired):
            return _UNKNOWN

    def doctor(self) -> OperationResult:
        if not self._config_current():
            return _CONFIG_CHANGED
        args = [sys.executable, "-m", "dgx_monarch", "--config", str(self._config_path), "doctor", "--json"]
        try:
            site = self._target_site()
            result = self._run(
                args, cwd=self.repo, capture_output=True, text=True, timeout=180,
                env=_runtime_env(site),
            )
        except subprocess.TimeoutExpired:
            return TIMED_OUT
        except (OSError, ReleaseLayoutError):
            return _UNKNOWN
        # Doctor exits 75 when no row failed but a critical probe never answered.
        # That is no reason to restore the prior release over a started target.
        report_doctor_result(result.returncode, result.stdout, tuple(host.name for host in self.config.hosts))
        return doctor_outcome(result.returncode)

    def cluster_smoke(self, staged: StagedRelease) -> OperationResult:
        if not self._config_current():
            return _CONFIG_CHANGED
        script = (
            "import sys; from dgx_monarch.cli.cluster_smoke import smoke_main; "
            "raise SystemExit(smoke_main(sys.argv[1]))"
        )
        try:
            site = self._target_site()
            result = self._run(
                [sys.executable, "-c", script, str(self._config_path)], cwd=self.repo,
                capture_output=True, text=True, timeout=600, env=_runtime_env(site),
            )
        except subprocess.TimeoutExpired:
            return TIMED_OUT
        except (OSError, ReleaseLayoutError):
            return _UNKNOWN
        outcome, self._smoke = smoke_outcome(result.returncode, result.stdout)
        return outcome

    def exact_readback(self, staged: StagedRelease) -> ExactReadback:
        smoke = getattr(self, "_smoke", None) or {}
        if not self._config_current():  # as for doctor and smoke, a definite failure: the old release comes back
            return ExactReadback(Certainty.FAILED, staged.ranks_expected, 0, cause="config_changed")
        try:
            if self._checkout is None:
                raise RuntimeError("staging state changed")
            live = repository_snapshot(staged.target_sha, self._git)
            metadata, _dependencies = _inspect_checkout(self._checkout, staged.target_sha)
            hosts_match = self._releases.readback_hosts()
            target_site = self._target_site()
            site_match = self._site_matches(target_site, staged)
            pin_site_match = self._pins.target_matches_site(target_site)
        except Exception:
            return ExactReadback(Certainty.UNKNOWN, staged.ranks_expected, 0)
        release_matches = (
            hosts_match
            and site_match
            and pin_site_match
            and live.current_sha == self._prior_sha
            and metadata == ReleaseMetadata(
                staged.target_sha, staged.version, staged.torchmonarch_pin,
                staged.source_manifest, staged.dependency_manifest,
            )
            and exact_pass_evidence(
                smoke, staged.ranks_expected, staged.source_manifest)
        )
        matched = staged.ranks_expected if release_matches and live.clean else 0
        certainty = Certainty.SUCCEEDED if matched else Certainty.FAILED
        return ExactReadback(
            certainty, staged.ranks_expected, matched, staged.target_sha, metadata.version,
            metadata.torchmonarch_pin, metadata.source_manifest,
            "checkout_changed" if release_matches and not matched else "",  # only where nothing else differs
        )

    def commit_driver(self, staged: StagedRelease) -> OperationResult:
        try:
            target_exact = self._pins.target_matches_site(self._target_site())
            workers_exact = self._releases.readback_hosts()
            before = repository_snapshot(staged.target_sha, self._git)  # last: the hosts' answers can take seconds
        except Exception:
            return _UNKNOWN
        if before.current_sha != self._prior_sha or not self._pins.matches_prior() or not target_exact or not workers_exact:
            return _UNKNOWN
        # Certain, and nothing on the driver changed yet: the old release comes back. From the promotion on, no
        # look asks for cluster.toml: a file saved then must not stop the Workers of a release that is in.
        if not before.clean or not self._config_current():
            return _CONFIG_CHANGED if before.clean else OperationResult(Certainty.FAILED, "checkout_changed")
        if (promoted := self._pins.promote()).certainty != Certainty.SUCCEEDED:
            return promoted
        try:
            merged = self._git("merge", "--ff-only", staged.target_sha, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            say_merge_failed(str(exc))
            return _UNKNOWN
        if merged.returncode == 0:
            return self._driver_at_target(staged)
        # The merge itself can have left changed files, so an unclean checkout is not named as the cause here.
        moved = None
        try:
            unchanged = repository_snapshot(staged.target_sha, self._git)
            moved = {self._prior_sha: False, staged.target_sha: True}.get(unchanged.current_sha)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return _UNKNOWN
        finally:  # git's reason is shown whatever ends the look
            say_merge_failed(merged.stderr, moved)
        if unchanged.current_sha == self._prior_sha and unchanged.clean:
            restored = self._pins.restore_prior()
            if restored.certainty == Certainty.SUCCEEDED and self._driver_prior_matches(staged):
                return _FAILED
        return _UNKNOWN

    def finalize(self, staged: StagedRelease) -> OperationResult:
        if (at_target := self._driver_at_target(staged)).certainty != Certainty.SUCCEEDED:
            return at_target
        if not self._config_current():
            say_settings_from_before("the new release's Workers run")
        return self._releases.finalize()

    def retire_releases(self, staged: StagedRelease) -> OperationResult:
        return self._releases.retire_releases()

    def prior_driver_readback(self, staged: StagedRelease) -> OperationResult:
        return _OK if self._driver_unmoved() else _UNKNOWN

    def _driver_unmoved(self) -> bool:
        """The old commit and pin, all that a restore of the hosts needs; a changed file in the checkout is no part of it."""
        try:
            head = self._git("rev-parse", "HEAD")
            return head.returncode == 0 and head.stdout.strip() == self._prior_sha and self._pins.matches_prior()
        except Exception:
            return False

    def _driver_at_target(self, staged: StagedRelease) -> OperationResult:
        try:
            if not repository_snapshot(staged.target_sha, self._git).clean:
                return OperationResult(Certainty.UNKNOWN, "checkout_changed")
            metadata, _dependencies = _inspect_checkout(self.repo, staged.target_sha)
            return _OK if metadata == ReleaseMetadata(
                staged.target_sha, staged.version, staged.torchmonarch_pin,
                staged.source_manifest, staged.dependency_manifest,
            ) and self._pins.matches_target() and self._site_matches(self.repo / "src", staged) else _UNKNOWN
        except Exception:
            return _UNKNOWN

    def _driver_prior_matches(self, staged: StagedRelease) -> bool:
        try:
            return repository_snapshot(staged.target_sha, self._git).clean and self._driver_unmoved()
        except Exception:
            return False

    def _site_matches(self, site: Path, staged: StagedRelease) -> bool:
        return site_matches(site, staged.version, staged.torchmonarch_pin, staged.source_manifest, self._run)

    def _runtime_site(self) -> Path:
        slot = self._releases.slot
        if slot is None:
            raise ReleaseLayoutError("release slot was not prepared")
        return slot.site if slot.remote_activated else self.repo / "src"

    def _target_site(self) -> Path:
        slot = self._releases.slot
        if slot is None or not slot.remote_activated or not self._releases.readback_hosts():
            raise ReleaseLayoutError("target release is not active")
        return slot.site

    def _config_current(self) -> bool:
        try:
            return bool(
                self._config_identity and self._config_path.is_file()
                and hashlib.sha256(self._config_path.read_bytes()).digest() == self._config_identity
            )
        except OSError:
            return False

    def cleanup_stage(self, staged: StagedRelease) -> OperationResult:
        release, worktree = run_finalizer_pair(
            self._releases.cleanup, lambda: self._remove_worktree(self._checkout)
        )
        if release.certainty == Certainty.UNKNOWN or worktree.certainty == Certainty.UNKNOWN:
            return _UNKNOWN
        if release.certainty == Certainty.FAILED or worktree.certainty == Certainty.FAILED:
            return _FAILED
        return _OK

    def _remove_worktree(self, checkout: Path | None) -> OperationResult:
        result = remove_worktree(checkout, self._worktree_root, self._git)
        if result.certainty == Certainty.SUCCEEDED:
            self._checkout = None
        return result


def run_verified_update(
    config: ClusterConfig,
    *,
    repo: Path,
    target_ref: str = DEFAULT_TARGET,
    assume_yes: bool = False,
    driver_host: str | None = None,
    privileged_process_inspection: bool = False,
    receipt_path: str | os.PathLike[str] | None = None,
    ops: UpdateOps | None = None,
) -> int:
    if ops is None:
        from .update_bootstrap import launch_verified_update

        return launch_verified_update(
            config, repo=repo, target_ref=target_ref, assume_yes=assume_yes,
            driver_host=driver_host, receipt_path=receipt_path,
            privileged_process_inspection=privileged_process_inspection,
        )
    return run_serialized_update(repo=repo, request=UpdateRequest(target_ref, assume_yes), ops=ops, receipt_path=receipt_path)
