"""The sample endpoint's body as a fleet runs it: ``sample_protocol.run_sample`` with an FSDP vote.

FSDP takes no readiness exchange. A rank that fails or is cancelled before it
has made any exchange of this render votes once, one flag, in the first
exchange its peers reach (the compile agreement or the guard's), which reads
it as the peer's failure or cancel; a peer that raises before its own first
exchange votes too, so the two votes meet and neither waits. After a rank has
exchanged, its peers are past that point and it votes nothing. A whole-model
topology crosses its readiness flag instead, inside ``run_sample``.
"""
from __future__ import annotations

from typing import Any

from . import cancel_agreement, partial_load_guard


def run_sample_in_fleet(worker: Any, request: dict, progress_port: Any, cancel_event: Any, **seams: Any) -> dict:
    """``run_sample``, and this rank's vote where an FSDP fleet's peers would otherwise wait for it."""
    from .sample_protocol import run_sample

    partial_load_guard.begin_render()
    try:
        return run_sample(worker, request, progress_port, cancel_event, **seams)
    except Exception as exc:
        if (int(getattr(worker, "world", 0) or 0) > 1 and bool((getattr(worker, "topology", {}) or {}).get("fsdp"))
                and not partial_load_guard.exchanged()):
            from .sampling import RenderCancelledError

            if isinstance(exc, RenderCancelledError):
                cancel_agreement.cross_cancel(worker, exc)
            else:
                partial_load_guard.vote_prepare_failed(False)
        raise
