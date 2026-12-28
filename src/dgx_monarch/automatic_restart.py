"""The driver's own Worker restart, and what it tells the user when an attach failed for good.

The driver restarts the Worker services by itself in three places: before an
attach that finds a loop down, after the last failed attach (mesh_attach), and
once for a failed bring-up whose spawn may still be queued (failed_bring_up).
A restart ends every actor on every host, and another ComfyUI may be rendering
on the same Workers. So each of these goes ahead only while every host answers
and shows no live actor; this driver has none of its own there at that moment.
The hosts are asked first, and each again right before its own stop
(cli/lifecycle.restart). ``dgxm restart`` typed by a person asks nothing.

What is left is short: a driver whose fleet is still being built between the
last look and the stop loses that bring-up, never a render that runs.
"""
from __future__ import annotations

from typing import Any

from . import attach_trace
from .config import ClusterConfig
from .error_utils import failure_summary
from .restart_words import RESTART

# What to do once a restart did not go ahead. No waiting time: actors of a
# closed ComfyUI exit by themselves only while client leases are on.
REMEDY = RESTART[0].upper() + RESTART[1:]


def refusal(not_idle: dict[str, str]) -> str:
    """Name the hosts that kept a restart from going ahead, each with its reason."""
    from .cli import actor_liveness

    used = [address for address, reason in not_idle.items() if reason == actor_liveness.IN_USE]
    unread = [address for address in not_idle if address not in used]
    parts = [f"{', '.join(used)} {'is' if len(used) == 1 else 'are'} in use, with actors running"] if used else []
    if unread:
        parts.append(f"whether actors run on {', '.join(unread)} could not be read")
    return " and ".join(parts)


def run(config: ClusterConfig, logger: Any) -> bool | str | None:
    """Restart every Worker service, without a package sync, while no host has a live actor.

    Returns the lifecycle's own answer (True done, False failed, None
    unknown), or the reason as text when a host kept it from going ahead.
    """
    from .cli import lifecycle

    not_idle: dict[str, str] = {}
    done = lifecycle.restart(config, sync=False, not_idle=not_idle)
    if done is True or not not_idle:
        return done
    reason = refusal(not_idle)
    logger.warning("the automatic Worker restart did not go ahead, because %s. %s", reason, REMEDY)
    attach_trace.note(logger, "heal_refused", hosts=[f"{address}={why}" for address, why in not_idle.items()])
    return reason


def raise_attach(error_type: type[RuntimeError], addresses: list[str], exc: BaseException,
                 *, reread: str = "", restarted: bool | str | None = None) -> None:
    """Raise the stable operator-facing error after an ordinary attach fails for good.

    A released fleet fails fast through ``raise_released_attach`` instead.
    ``reread`` names the loops the reading after a failed first attempt found
    no id for; then no second attempt ran. ``restarted`` is the outcome of the
    driver's own restart, as ``restart_after_failed_attach`` returned it: only
    one that did not go ahead, failed or never ran leaves a restart to the user.
    """
    stop = (f"no second attempt ran, because the id reading after it found none for {reread}"
            if reread else "no further in-process retry runs")
    then = "If attaches still fail, rule out version skew (`dgxm doctor`)"
    if restarted is True:
        remedy = ("The driver has already restarted the Worker service on every host. "
                  f"Restart ComfyUI and render again. {then}")
    elif isinstance(restarted, str):
        remedy = (f"The automatic Worker restart did not go ahead, because {restarted}. "
                  f"{REMEDY} and restart ComfyUI. {then}")
    else:
        remedy = (f"Rule out version skew first (`dgxm doctor`), then a wedged Worker service: {RESTART} and "
                  "restart ComfyUI before retrying")
    raise error_type(
        f"attach to workers {addresses} failed ({failure_summary(exc)}); {stop}. "
        f"{remedy} (docs/TROUBLESHOOTING.md #1, #2)."
    ) from exc


def raise_released_attach(error_type: type[RuntimeError], addresses: list[str],
                          exc: BaseException, *, auto_heal: bool,
                          restarted: bool | str | None = None, reread: str = "") -> None:
    """Explain a failed attach after liveness-based fleet replacement.

    No second attempt ran, because no loop came back with a new id, or
    because the reading after the attempt found no id for the loops
    ``reread`` names. Name the supported recovery: restart both worker loops
    together, then start a fresh driver. Include the manual route when
    auto-heal is disabled or its restart did not go ahead.
    """
    if not auto_heal:
        restart_sentence = f"First {RESTART}."
    elif restarted is True:
        restart_sentence = "The worker loops were restarted together."
    elif isinstance(restarted, str):
        restart_sentence = f"The automatic Worker restart did not go ahead, because {restarted}. {REMEDY}."
    else:
        restart_sentence = ("The worker-loop restart did not confirm (see the log line "
                            f"above), so first {RESTART}.")
    why = (f"the id reading after it found none for {reread}" if reread
           else "no loop came back with a new id")
    raise error_type(
        f"attach to workers {addresses} failed ({failure_summary(exc)}) on a "
        f"fleet this driver released after proving the old workers gone, and {why}, "
        "so no in-process retry ran. A driver "
        "attaches again in the same process to a loop that came back within a day, "
        "unless its first config push to that loop was lost; after a longer outage "
        f"the driver's channel to that address stays closed. {restart_sentence} "
        "Restart ComfyUI and the "
        "next render attaches (docs/TROUBLESHOOTING.md #2, #101)."
    ) from exc
