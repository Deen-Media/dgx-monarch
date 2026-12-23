"""Proof-cohort source attestation for the identity Gate."""
from __future__ import annotations

from typing import Any, cast

from .. import mesh_setup, runtime_provenance, worker_runtime


class GateProvenanceError(RuntimeError):
    """A provenance verdict this attestor decided from evidence in hand.

    Every raise below reads a value the driver already holds, so the refusal
    repeats on the same inputs. The ``provenance_baseline`` call keeps raising
    whatever the transport raises, which is how a caller tells a mismatch from
    a call that never came back.
    """


def _refuse_if_restarted(handle: Any, exc: Exception, boundary: str = "pre") -> None:
    """Answer a Gate call a fault of the fleet stopped as a pinned session's restart.

    The Gate's first call after `dgxm restart` is undeliverable. Its render
    session is pinned to the mesh it opened on, so ``refuse_pinned`` reads every
    loop's id: when all restarted it retires the stale fleet and refuses with
    "The Worker loops restarted; queue again", and otherwise it raises the
    refusal built here. A fleet with no hosts to read (a local one) keeps the
    error as raised. Either way the ceremony takes no lever (gate_retest).
    """
    from . import gate_retest

    if not gate_retest.fleet_fault(exc) or not getattr(getattr(handle, "config", None), "hosts", None):
        return
    from .. import restart_reattach
    from ..delivery_faults import WorkerDeliveryError
    from ..refusal import RefusalClass, refusal

    if boundary == "pre":
        message = (
            f"the identity gate's call to the Worker fleet failed ({type(exc).__name__}) before "
            "it could compare anything, and the Worker loops did not all report a restart, so "
            "this render did not attach again. Nothing was loaded, no verdict was recorded and "
            "no residency setting changed. Queue again; if it fails the same way, click Reset "
            "attached mesh in the DGX Monarch panel, and if that cannot stop the fleet, "
            "finish or stop every other render on these Workers, then run `dgxm restart`."
        )
    else:
        message = (
            f"the identity gate's call to the Worker fleet failed ({type(exc).__name__}) after "
            "the proof render, and the Worker loops did not all report a restart, so "
            "this render did not attach again. No PASS verdict was recorded. Queue again; if it fails "
            "the same way, click Reset attached mesh in the DGX Monarch panel, and if that cannot stop the "
            "fleet, finish or stop every other render on these Workers, then run `dgxm restart`."
        )
    refused = exc if isinstance(exc, WorkerDeliveryError) else WorkerDeliveryError(refusal(
        RefusalClass.CAPACITY,
        message,
        guard=restart_reattach.GUARD, waivable=False,
        troubleshooting=restart_reattach.TROUBLESHOOTING))
    if refused is not exc:
        refused.__cause__ = exc
    if boundary != "pre":
        try:
            refused._dgxm_loaded_nothing = False  # type: ignore[attr-defined]
        except Exception:
            pass
    restart_reattach.refuse_pinned(handle, refused)


class ProofCohortAttestor:
    """Bracket one ceremony with exact all-rank package-source and torch-build evidence."""

    def __init__(self, observer: Any = None) -> None:
        self._observer = observer
        self._setup_token: mesh_setup.SetupToken | None = None
        self._world: int | None = None
        self._source: str | None = None

    def __call__(
        self,
        boundary: str,
        handle: Any,
        setup_token: mesh_setup.SetupToken | None,
    ) -> None:
        if boundary not in {"pre", "post"}:
            raise GateProvenanceError(f"invalid Gate provenance boundary {boundary!r}")
        if not isinstance(setup_token, mesh_setup.SetupToken):
            raise GateProvenanceError("Gate provenance requires an exact setup token")
        token = setup_token
        world = getattr(handle, "world", None)
        if type(world) is not int or world < 1:
            raise GateProvenanceError("Gate provenance requires a positive worker world")
        source = runtime_provenance.cached_dgx_source_manifest_sha256()
        if (
            not isinstance(source, str)
            or len(source) != 64
            or any(character not in "0123456789abcdef" for character in source)
        ):
            raise GateProvenanceError("Gate provenance requires a canonical driver source digest")

        identity = (token, world, source)
        expected = (self._setup_token, self._world, self._source)
        if boundary == "pre":
            if self._setup_token is not None:
                raise GateProvenanceError("Gate provenance pre-attestation was repeated")
        elif self._setup_token is None:
            raise GateProvenanceError("Gate provenance post-attestation lacks a pre-attestation")
        elif identity != expected:
            raise GateProvenanceError("Gate provenance setup or driver source changed during proof")

        try:
            rows = handle.call_all(
                "provenance_baseline",
                token.generation,
                timeout_s=600,
                watch_delivery=True,
                **mesh_setup.token_kwargs(token),
            )
        except Exception as exc:
            _refuse_if_restarted(handle, exc, boundary)
            raise
        self._validate_rows(rows, world, token.generation, source, boundary)
        # Source alone is not the runtime: a Worker can change its torch on its own.
        mismatch = worker_runtime.mismatch(handle, cast(list, rows))
        if mismatch is not None:
            raise GateProvenanceError(f"Gate {boundary} provenance: {mismatch} {worker_runtime.FIX_TEXT}")
        if boundary == "pre":
            self._setup_token, self._world, self._source = identity
        if self._observer is not None:
            self._observer(boundary, handle)

    @staticmethod
    def _validate_rows(
        rows: object,
        world: int,
        generation: int,
        source: str,
        boundary: str,
    ) -> None:
        if not isinstance(rows, list) or len(rows) != world:
            raise GateProvenanceError(
                f"Gate {boundary} provenance lacks complete world coverage"
            )
        ranks: set[int] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise GateProvenanceError(f"Gate {boundary} provenance row is malformed")
            rank = row.get("rank")
            if type(rank) is not int or not 0 <= rank < world or rank in ranks:
                raise GateProvenanceError(f"Gate {boundary} provenance rank coverage is invalid")
            if type(row.get("world")) is not int or row["world"] != world:
                raise GateProvenanceError(f"Gate {boundary} provenance world is inconsistent")
            if (
                type(row.get("setup_generation")) is not int
                or row["setup_generation"] != generation
            ):
                raise GateProvenanceError(
                    f"Gate {boundary} provenance setup generation is inconsistent"
                )
            if row.get("source_manifest_sha256") != source:
                raise GateProvenanceError(
                    f"Gate {boundary} provenance package source does not match driver"
                )
            ranks.add(rank)
        if ranks != set(range(world)):
            raise GateProvenanceError(f"Gate {boundary} provenance rank coverage is incomplete")
