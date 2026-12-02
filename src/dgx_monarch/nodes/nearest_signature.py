"""The hint auto logs for a checkpoint header no signature row matched (nodes/common.py)."""
from __future__ import annotations

from ..adapters.detect import CheckpointSniffError, sniff_nearest_signatures
from ..log import get_logger

log = get_logger(__name__)


def warn_nearest_signature(path: str) -> None:
    """Name the row an unmatched header came closest to.

    It runs only when no row matched, so it never misnames a supported
    checkpoint, and it tells the operator which family_adapter value to try. A
    near miss identifies nothing, so the text suggests rather than asserts.
    """
    try:
        nearest = sniff_nearest_signatures(path)
    except (CheckpointSniffError, OSError):
        return
    if not nearest:
        return
    best = nearest[0]
    log.warning(
        "no signature matched this checkpoint header; the closest is %s (%d of %d "
        "key paths present, missing %s). If that is the architecture, name it in "
        "the Init node's family_adapter widget; auto has no table row or preflight "
        "for it.", best.family, best.present, best.total, ", ".join(best.missing))
