"""Refuse a fleet whose Workers run two builds before any rank waits on the other.

The ranks of a render make collectives whose count and size follow the code:
the partial-load guard's exchange carries the pair's backup agreement beside
its own flag (``actor/partial_load_guard.py``, ``actor/backup_agreement.py``),
and a rank on a build that sends another count would leave its peer waiting
out the group's timeout with no message, or reading wrong values.

Each Worker reports a short digest of the package source it runs in its setup
reply (``actor/worker_env.setup_info``), and the driver keeps the replies on
the mesh handle (``mesh_setup.publish_worker_capabilities``). Before a load or
a render is dispatched to a fleet whose ranks share a collective (a world of
two or more), ``refuse_two_builds`` reads them and refuses, class P, where:

- two reports carry different digests; or
- one report carries the field and another does not have it at all. A Worker
  from before this check sends no such field, and that is the one mixed state
  a first deploy of this release can produce.

A report whose field is there and empty could not work its digest out: beside
a digest it makes no claim and refuses nothing. Beside a report with no field
at all it still proves one thing, that its Worker runs this check, so it counts
as a build of its own (``UNREADABLE_BUILD``) and the pair is refused as the
mixed deploy it is. A Fleet's actors each run a world of one
and share no collective, so they are not compared. A report is named by its
position in the replies, as ``worker_runtime.cohort_runtime`` names them: a
Fleet gives every actor rank 0.

The driver is compared too, and only warned about (``tell_driver_differs``): a
``git pull`` in ComfyUI's checkout moves the driver, and with it the Worker of
its own box where that one runs from the checkout (not from a release slot); on
plain source directories a pull and ``dgxm restart`` under a running ComfyUI
move every Worker without it.
"""
from __future__ import annotations

import logging
from typing import Any

from .log import get_logger
from .refusal import RefusalClass, refusal
from .restart_words import OTHERS_FIRST

log = get_logger(__name__)

SOURCE_FIELD = "source"
OLDER_BUILD = "a build from before this check"
UNREADABLE_BUILD = "a build with this check that could not read its own digest"
_DIGEST_CHARS = 16


class FleetTwoBuildsError(RuntimeError):
    """Typed refusal: the Workers of this fleet do not run the same package source."""


def source_digest() -> str | None:
    """The first characters of this process's package source digest, or None when it cannot be had.

    Read once a process. ComfyUI reads it as it loads the pack (the root
    ``__init__.py``), so a checkout pulled later does not read as the code it runs.
    A read that fails is not kept: the next call reads again, and a checkout pulled
    in between then does read as that code.
    """
    try:
        from .runtime_provenance import cached_dgx_source_manifest_sha256

        return str(cached_dgx_source_manifest_sha256())[:_DIGEST_CHARS]
    except Exception:
        return None


def builds(reports: Any) -> dict[str, list[int]]:
    """The reports that state each build, by position, among those whose ranks share a collective.

    A report with no source field at all is an older build (``OLDER_BUILD``);
    one whose field is empty is left out, unless an older build is there too
    (``UNREADABLE_BUILD``, the module docstring); one whose world is 1 shares
    no collective and is left out.
    """
    seen: dict[str, list[int]] = {}
    unreadable: list[int] = []
    for position, report in enumerate(reports if isinstance(reports, (list, tuple)) else ()):
        if not isinstance(report, dict):
            continue
        try:
            if int(report.get("world") or 0) < 2:
                continue
        except (TypeError, ValueError):
            continue
        if SOURCE_FIELD not in report:
            seen.setdefault(OLDER_BUILD, []).append(position)
            continue
        digest = report[SOURCE_FIELD]
        if isinstance(digest, str) and digest:
            seen.setdefault(digest, []).append(position)
        else:
            unreadable.append(position)
    if unreadable and OLDER_BUILD in seen:
        seen[UNREADABLE_BUILD] = unreadable
    return seen


def refuse_two_builds(handle: Any) -> None:
    """Raise where the fleet's Workers stated more than one build at setup."""
    seen = builds(getattr(handle, "worker_capabilities", None))
    if len(seen) < 2:
        return
    told = "; ".join(f"Worker(s) {', '.join(str(position) for position in sorted(positions))} run {build}"
                     for build, positions in sorted(seen.items()))
    raise FleetTwoBuildsError(refusal(
        RefusalClass.PHYSICS,
        "the Workers of this fleet run different builds of dgx-monarch (" + told + ", counted from 0 in "
        "the order the fleet names its boxes). The ranks of a render exchange messages whose count "
        "follows the code, so two builds would leave one rank waiting on the other until the group's "
        f"timeout. Nothing was dispatched. Use one release on every box: {OTHERS_FIRST}, then update "
        "each (dgxm update), restart its Worker, and reset the attached mesh.",
        waivable=False))


def tell_driver_differs(handle: Any) -> bool:
    """Say once an attach, in the log and the browser, that the Workers run another build than this driver.

    Every setup calls it with the Workers' replies on ``handle``, a Fleet's and a
    local mesh's included. It warns and never refuses, and never raises: driver
    and Workers share no collective, and a stray source file in a checkout moves
    the digest as an update does. A digest missing on either side makes no claim.
    """
    try:
        reports = getattr(handle, "worker_capabilities", None) or ()
        theirs = [report.get(SOURCE_FIELD) if isinstance(report, dict) else None for report in reports]
        if not any(theirs) or getattr(handle, "driver_build_told", False):
            return False
        own = source_digest()
        others = sorted({digest for digest in theirs if isinstance(digest, str) and digest and digest != own})
        if not own or not others:
            return False
        from . import box_names, first_render

        boxes = [box for box, _gpu in box_names.fleet_boxes(handle, len(theirs))]
        told = ", and ".join(
            f"build {digest} on " + box_names.join(dict.fromkeys(
                box for box, other in zip(boxes, theirs, strict=True) if other == digest))
            for digest in others)
        # A local mesh starts its Workers from the driver's own checkout, so only the driver can be behind.
        fix = ("Restart ComfyUI: its checkout changed after it started" if getattr(handle, "owns_hosts", True) is False
               else f"If the update came first, restart ComfyUI. Otherwise {OTHERS_FIRST}, then run `dgxm update`")
        handle.driver_build_told = True
        first_render.notice(
            "builds",
            f"ComfyUI and the Workers run different builds of dgx-monarch: ComfyUI runs build {own}, and the "
            f"Workers run {told}. Results are not tested in this state. {fix} (docs/TROUBLESHOOTING.md #8).",
            "ComfyUI and the Workers run different builds",
            severity="warn", summary="DGX Monarch: two builds", level=logging.WARNING)
        return True
    except Exception as exc:  # a warning must not fail a setup that worked
        log.debug("driver build comparison skipped: %r", exc)
        return False


__all__ = ["OLDER_BUILD", "SOURCE_FIELD", "UNREADABLE_BUILD", "FleetTwoBuildsError", "builds", "refuse_two_builds",
           "source_digest", "tell_driver_differs"]
