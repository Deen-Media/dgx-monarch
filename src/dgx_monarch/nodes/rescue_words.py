"""The words of the refusal that ends a consented slab load without one good certificate.

Three causes end so, and each has its own way out: the ranks verified different
copies of the file, they verified a copy that is not the one the consent names,
or a rank sent no certificate that this driver can read.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..refusal import RefusalClass, refusal
from ..restart_words import RESTART

COPIES_DIFFER = "copies differ"
ANOTHER_FILE = "another file"

_UNLOADED = "The driver asked the workers to unload their models. "


def copies_differ(rows: Sequence[Any], slot: str) -> bool:
    """Whether every rank certified its whole load, and not all of the same file."""
    from ..gate_audit import fold_rank_certificates

    copies = set()
    for row in rows:
        state = row.get(slot) if isinstance(row, Mapping) else None
        alone = fold_rank_certificates(
            [{"certificate": state.get("slab_certificate") if isinstance(state, Mapping) else None}], 1)
        if alone is None:
            return False
        copies.add((alone["artifact_signature"], alone["checkpoint_bytes"]))
    return len(copies) > 1


def refusal_text(unet_name: str, slot: str, cause: str) -> str:
    """The tagged class P text for ``cause``: ``COPIES_DIFFER``, ``ANOTHER_FILE`` or, for "", no certificate."""
    if cause == COPIES_DIFFER:
        return refusal(
            RefusalClass.PHYSICS,
            f"the consented pre-gate slab load of {unet_name} found different copies of that file: every "
            f"Worker compared a sample of each tensor of its {slot} weights with the copy it read (every byte "
            "under DGXM_SLAB_CERTIFY=full), and the copies are not the same, so the ranks would render one "
            "image with two checkpoints. No waiver can exist "
            f"for that. {_UNLOADED}What works instead: copy the right file over the other one, so every "
            "Spark holds the same bytes under this name, and queue again.",
            troubleshooting=54)
    if cause == ANOTHER_FILE:
        return refusal(
            RefusalClass.PHYSICS,
            f"the consented pre-gate slab load of {unet_name} read another file than the consent names: "
            f"every Worker compared a sample of each tensor of its {slot} weights with the copy it read (every "
            "byte under DGXM_SLAB_CERTIFY=full), and that copy is not the one this driver held when you "
            "consented, so the consent does not cover it. "
            f"{_UNLOADED}What works instead: put the file you consented to back on every Spark under this "
            "name, or queue again once every Spark holds the new one, and answer its own card.",
            troubleshooting=54)
    return refusal(
        RefusalClass.PHYSICS,
        f"the consented pre-gate slab load of {unet_name} came back with no "
        f"byte-verify certificate for the {slot} slot, so its weights were never checked "
        "against the checkpoint. Every pre-gate slab load is certified or refused, and a "
        "certificate this driver cannot read is a protocol skew rather than measured "
        "wrongness, so no waiver can exist for it. The usual cause is a Worker service older "
        f"than this driver. {_UNLOADED}What "
        f"works instead: {RESTART}, so both sides run one build, and queue again.",
        troubleshooting=54)
