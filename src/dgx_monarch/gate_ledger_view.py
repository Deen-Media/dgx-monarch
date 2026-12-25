"""An operation-local view of the Gate ledger, independent of process verdicts."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .gate_ledger import ArtifactSetSignature, GateLedgerLookup


class _Reader(Protocol):
    def entries_with_integrity(self) -> tuple[list[tuple[int, dict]], int]: ...


@dataclass(frozen=True, slots=True)
class GateLedgerView:
    """Keep several decisions on the same rows, damage boundary and build.

    The reader and each consumer get separate row objects, including nested
    details. A source error remains visible to every contextual trust query
    without hiding readable quarantines or context-free diagnostic rows.
    """

    _entries: tuple[tuple[int, dict], ...] = field(repr=False)
    last_damage_line: int
    protocol: int
    version: str
    _source: str | Exception = field(repr=False)

    @classmethod
    def from_ledger(cls, ledger: _Reader) -> GateLedgerView:
        from .gate_ledger import GATE_PROTOCOL_VERSION, __version__, runtime_provenance

        entries, damage = ledger.entries_with_integrity()
        rows = deepcopy(tuple(entries))
        source: str | Exception
        try:
            source = runtime_provenance.cached_dgx_source_manifest_sha256()
        except (OSError, RuntimeError, ValueError) as exc:
            source = copy(exc)
        return cls(rows, damage, GATE_PROTOCOL_VERSION, __version__, source)

    @property
    def entries(self) -> tuple[tuple[int, dict], ...]:
        """A consumer's own positioned rows, in original ledger order."""
        return deepcopy(self._entries)

    @property
    def source(self) -> str:
        """Return the captured source or propagate its failure without retrying."""
        if isinstance(self._source, Exception):
            raise copy(self._source)
        return self._source

    def lookup_with_integrity(
        self,
        key: str,
        artifacts: str | ArtifactSetSignature,
        commit: str,
        context: dict | str | None = None,
    ) -> GateLedgerLookup:
        """Use the same verdict rules as one direct ledger lookup."""
        result = evaluate(
            self._entries, self.last_damage_line, key, artifacts, commit, context,
            protocol=self.protocol, version=self.version, source=lambda: self.source)
        return deepcopy(result)


def evaluate(
    entries: Sequence[tuple[int, dict]],
    last_damage_line: int,
    key: str,
    artifacts: str | ArtifactSetSignature,
    commit: str,
    context: dict | str | None,
    *,
    protocol: int,
    version: str,
    source: Callable[[], str],
) -> GateLedgerLookup:
    """Select a verdict, reading the source only for a source-bound outcome."""
    from .gate_ledger import GateLedger, GateLedgerLookup

    key_entries = [
        (line, entry) for line, entry in entries if entry.get("key") == key
    ]
    if not key_entries:
        # No intact target row can grant; preserve the canonical state for
        # reproof while the integrity bit prevents a process PASS from
        # bridging unscoped damage.
        return GateLedgerLookup("unknown", None, not bool(last_damage_line))
    wanted_context = GateLedger._context_value(context)
    artifact_entries = [
        (line, entry) for line, entry in key_entries
        if GateLedger._artifact_matches(entry, artifacts)
    ]
    # Last writer wins for each artifact identity. Restoring the original
    # files must recover their quarantine even after another version ran.
    if wanted_context is None:
        latest_pair = artifact_entries[-1] if artifact_entries else None
    else:
        latest_pair = next((
            (line, entry) for line, entry in reversed(artifact_entries)
            if entry.get("gate_protocol") == protocol
            and entry.get("dgx_monarch") == version
            and (
                entry.get("capability_context") == wanted_context
                or (
                    entry.get("verdict") == "RETESTING"
                    and wanted_context in entry.get("blocked_contexts", ())
                )
            )
        ), None)
    if latest_pair is None:
        return GateLedgerLookup("stale", None, not bool(last_damage_line))
    latest_line, latest = latest_pair
    verdict = latest.get("verdict")
    if wanted_context is not None and verdict in ("PASS", "INCONCLUSIVE", "RETESTING"):
        current_source = source()
        if latest.get("dgx_source") != current_source:
            # Exact-context rows only: a RETESTING row has no context of its own.
            prior_boundary = next((pair for pair in reversed(artifact_entries)
                if pair[1].get("gate_protocol") == protocol
                and pair[1].get("dgx_monarch") == version
                and pair[1].get("capability_context") == wanted_context
                and (pair[1].get("verdict") == "FAIL" or (
                    pair[1].get("verdict") in ("PASS", "INCONCLUSIVE")
                    and pair[1].get("dgx_source") == current_source))), None)
            if (prior_boundary is not None
                    and prior_boundary[1].get("verdict") == "FAIL"):
                return GateLedgerLookup(
                    "fail", prior_boundary[1], last_damage_line <= prior_boundary[0])
            return GateLedgerLookup("stale", latest, False)
    session_pass_safe = last_damage_line <= latest_line
    recorded_commit = latest.get("comfy", "unknown")
    # FAIL is a safety quarantine, not a trust grant. Keep it sticky for
    # the same artifact bytes even when the Comfy commit is unknown or has
    # moved; an explicit identity ceremony can re-test and overwrite it.
    if verdict == "FAIL":
        return GateLedgerLookup("fail", latest, session_pass_safe)
    if verdict == "RETESTING":
        return GateLedgerLookup("inconclusive", latest, session_pass_safe)
    # Only positive authority is vulnerable to a concealed newer row.
    # Parseable negative evidence stays a denial, while a later exact row
    # (its line is newer than the damage) heals the ledger.
    if verdict == "PASS" and last_damage_line > latest_line:
        return GateLedgerLookup("error", latest, False)
    if commit == "unknown" or recorded_commit == "unknown" or recorded_commit != commit:
        return GateLedgerLookup("stale", latest, session_pass_safe)
    if verdict == "PASS":
        return GateLedgerLookup("pass", latest, session_pass_safe)
    if verdict == "INCONCLUSIVE":
        return GateLedgerLookup("inconclusive", latest, session_pass_safe)
    return GateLedgerLookup("unknown", latest, session_pass_safe)
