"""Lift a failed cluster bring-up's transport poison once its spawned processes are proven gone.

When a Worker dies while the driver brings a fleet up, the bring-up's own
rollback stop often cannot confirm (Monarch's controller ends a stop of a lost
host without confirming it), and get_mesh poisons the session: no second fleet
may start beside processes whose stop is unknown. The transport itself is not
what that poison protects. Under the pinned Monarch a driver attaches to the
Worker loops again and spawns a fresh fleet in the same session after the
loops restarted (restart_reattach), and after a stop that timed out once the
liveness proof released it (mesh_liveness); nothing in a failed spawn closes
the process transport, which ``enable_transport`` binds once. What is unknown
is whether the processes the bring-up spawned still run. A bring-up whose
rollback stop completed without error, or that started no process, leaves
nothing unknown and records no poison (mesh_factory.left_nothing_running).

So the next render, and Reset attached mesh, ask every configured host the
liveness question the stop-timeout latch uses (mesh_liveness.probe_fleet): no
live actor, no live ledger row and no unreadable process. Only a fleet-wide
gone lifts the poison and retires the bring-up's cleanup claims; alive,
unknown or an unreachable host keep it, and the refusal says which. Only the
poisons a failed bring-up records qualify, only for a cluster fleet, and only
while every unresolved claim leaves nothing but its spawned processes unknown
(``_claims_to_prove``): an attach whose result handoff was interrupted
or a spawn callback whose removal is unconfirmed is a state no proof settles.
A local fleet's poison is left as it was.

A spawn that may still be queued needs more. Monarch's spawn_procs does not
block, so a bring-up that failed before Monarch reported every rank's proc
started (FleetHandoff.spawn_settled) may have left a spawn waiting in a Worker
loop that is frozen or stalled rather than dead: no actor exists yet, and the
spawn lands when the loop resumes. No actor now proves nothing about it. So
for such a bring-up every host must also show that the loop it attached to no
longer runs, since a queued spawn dies with its loop: the attach keeps each
dialed loop's listener generation (mesh_attach.read_dial), and the scan lists
the generation of every live Worker loop (actor_reaper.liveness). Where that
loop still runs, or the host cannot list its loops, the poison stays and the
refusal names the host with the remedy for its reason (_HOLD_WORDS): a Worker
service restart ends a spawn its loop still holds, and the next check lifts. A
published fleet needs no such rule: its handle exists only after every rank's
proc started.

Where ``auto_heal`` is on the driver makes that restart itself (_heal), as the
attach heal restarts a loop it saw down: once for a set of claims, and only
when every host answered gone and every held host still runs the loop the
bring-up dialed there. Then it asks every host once more. A host that cannot
list its loops, one the attach kept no loop for, a restart already made for
these claims, or ``auto_heal`` off restarts nothing, and a restart that does
not finish leaves the hold as the check stored it: the refusal and its remedy
stay as they were. While that restart runs no door asks the proof or lifts the
poison for those claims, and the refusal names the restart under way, so no
fleet is built between its stop and its start.
"""
from __future__ import annotations

import re
import threading
from types import SimpleNamespace
from typing import Any

from . import attach_trace, mesh_creation, mesh_factory, restart_words
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

# The poisons get_mesh and the creation finalizer record for a failed
# bring-up, as against an attach or transport failure (mesh_attach).
_BRING_UP_POISONS = ("actor spawn failed", "mesh creation failed")
_GENERATION = re.compile(r"[0-9a-f]{12}")  # a listener generation (cli/listener_generation)
# The last proof as one immutable triple: the claims it was taken for, its
# evidence, and the hosts a spawn that may be queued held it on. Every reader
# takes it in one read, so keys and evidence always come from the same call; it
# is replaced, and cleared only while it is still the triple the clearing call
# stored, under _PROOF_LOCK.
_LAST_PROOF: tuple[frozenset[object], Any, tuple[tuple[str, str], ...]] | None = None
_PROOF_LOCK = threading.Lock()
# The claims the driver last restarted the Worker services for (auto_heal): a
# set of claims gets one restart at most, finished or not. Replaced under _PROOF_LOCK.
_HEALED_FOR: frozenset[object] = frozenset()
# The claims whose restart runs now. No door asks the proof for them or lifts their
# poison meanwhile, so no fleet is built between that restart's stop and its start.
# Set under _MESH_LOCK and _PROOF_LOCK; emptied when the restart returns or raises.
_HEALING: frozenset[object] = frozenset()
# The claims whose restart did not go ahead because a host has actors or could not
# be read (automatic_restart), and that reason for the user. Replaced under _PROOF_LOCK.
_NOT_RESTARTED: tuple[frozenset[object], str] = (frozenset(), "")


# A spawn that failed before it called Monarch, outside the factory's own
# rollback: a spawn host that cannot be isolated (another torchmonarch than the
# pin) or a Worker module that will not import. Nothing started, and a retry in
# this process meets the same fault, so the refusal names it, not the generic poison.
# It stays restart-only though its text begins like a liftable bring-up poison
# (provable): the outer except in get_mesh confirms and pops this attempt's
# settled creation claim, so _claims_to_prove finds nothing left to prove and
# liftable() is False.
_BEFORE_ANY_PROCESS = "actor spawn failed before any process started"


def spawn_failure_poison(handoff: mesh_factory.FleetHandoff, primary: BaseException) -> str:
    """The poison get_mesh records for a spawn that failed outside the factory's rollback."""
    if handoff.proc_spawn_called:
        return "actor spawn failed; cleanup state unavailable"
    return f"{_BEFORE_ANY_PROCESS} ({mesh_factory.safe_failure_evidence(primary)})"


def provable(poison: object) -> bool:
    """Whether this poison is a failed bring-up's, which a liveness proof may lift."""
    return isinstance(poison, str) and poison.startswith(_BRING_UP_POISONS)


def _hosts_text(evidence: Any) -> str:
    return ",".join(f"{address}={answer}" for address, answer in getattr(evidence, "per_host", ()))


def _claims_to_prove() -> list[tuple[object, mesh_factory.FleetHandoff]] | None:
    """The unresolved creation claims, when the processes they spawned are their only unknown.

    None when any claim leaves more than that unknown: an attach whose result
    handoff was interrupted, a spawn callback whose removal is unconfirmed, a
    claim with no handoff, or a spawn with no hosts to ask (a local fleet).
    Those are states no liveness proof settles. Reads the creation claims under
    their own lock (mesh_factory owns them).
    """
    with mesh_factory._CREATION_CLEANUP_LOCK:
        pending = [(claim, handoff) for claim, handoff
                   in mesh_factory._CREATION_CLEANUP_CLAIMS.items()
                   if mesh_factory._cleanup_pending(handoff)]
    claims: list[tuple[object, mesh_factory.FleetHandoff]] = []
    for claim, handoff in pending:
        if (not isinstance(handoff, mesh_factory.FleetHandoff) or not handoff.failure_latched
                or not getattr(handoff.config, "hosts", ()) or handoff.callback_cleanup_unconfirmed
                or (handoff.attach_in_progress and not handoff.transport_failure_safe)):
            return None
        claims.append((claim, handoff))
    # One probe answers for every claim only when they all spawned on the same hosts.
    if len({_addresses(handoff.config) for _claim, handoff in claims}) > 1:
        return None
    return claims or None


def _addresses(config: Any) -> tuple[str, ...]:
    return tuple(str(getattr(host, "address", "")) for host in getattr(config, "hosts", ()))


def _retire_claims(claims: list[tuple[object, mesh_factory.FleetHandoff]]) -> bool:
    """Retire these claims once a proof showed their processes gone; False if any changed."""
    with mesh_factory._CREATION_CLEANUP_LOCK:
        held = mesh_factory._CREATION_CLEANUP_CLAIMS
        if any(held.get(claim) is not handoff for claim, handoff in claims):
            return False
        for claim, handoff in claims:
            handoff.cleanup_confirmed = True
            handoff.spawn_in_progress = False
            held.pop(claim, None)
        return True


def _queued_spawn(handoff: mesh_factory.FleetHandoff) -> bool:
    """Whether this bring-up issued a spawn Monarch never reported settled, so it may still be queued."""
    return handoff.proc_spawn_called and not handoff.spawn_settled


def _loops_holding(claims: list[tuple[object, mesh_factory.FleetHandoff]],
                   evidence: Any) -> tuple[tuple[str, str], ...]:
    """The hosts where a spawn that may still be queued could land, each with its reason.

    Such a host passes only when its scan listed every live Worker loop and none
    is the loop the bring-up dialed there. Otherwise it holds: ``running`` (that
    loop still runs), ``unlisted`` (the host answered without a complete list:
    an older package, a malformed list, a live loop the scan could not name) or
    ``unrecorded`` (the attach kept no generation for it). Read on a fleet-wide
    gone alone: an alive or unknown answer holds the poison by itself.
    """
    from . import mesh_liveness

    if evidence.answer != mesh_liveness.GONE:
        return ()
    listed = dict(getattr(evidence, "loops", ()) or ())
    held: dict[str, str] = {}
    for _claim, handoff in claims:
        for address in _addresses(handoff.config) if _queued_spawn(handoff) else ():
            dialed = handoff.loop_gens.get(address, "")
            if not _GENERATION.fullmatch(dialed):
                held.setdefault(address, "unrecorded")
            elif listed.get(address) is None:
                held.setdefault(address, "unlisted")
            elif dialed in listed[address]:
                held.setdefault(address, "running")
    return tuple(sorted(held.items()))


# A Worker restart ends every actor on every host, whoever started it, and nothing
# read here tells another ComfyUI's actors from the failed bring-up's.
_OTHERS_FIRST = "once no other ComfyUI renders on these Workers"
# Per hold reason: what holds, and the remedy a test shows lifts it.
_HOLD_WORDS = {
    "running": ("the Worker loop it attached to still runs on {hosts}",
                "restart the Worker service on {hosts} (dgxm restart), which ends the queued spawn "
                "with its loop"),
    # Two causes: a package too old to list loops, and a live loop the scan could
    # not name. dgxm up syncs the package and restarts every Worker service, so it
    # clears both; a Worker restart on that host clears only the second.
    "unlisted": ("{hosts} could not list its Worker loops",
                 "run dgxm up, which syncs the current package and restarts the Worker service "
                 "on every host (a Worker restart on {hosts} alone, dgxm restart, clears only a "
                 "live loop the check could not name)"),
    "unrecorded": ("the attach recorded no loop for {hosts}", "restart ComfyUI"),
}


def _store(proof: tuple[frozenset[object], Any, tuple[tuple[str, str], ...]] | None,
           *, only_if: object = None) -> None:
    """Replace the last proof, or with ``only_if`` clear it only while it is still that triple."""
    global _LAST_PROOF
    with _PROOF_LOCK:
        if only_if is None or _LAST_PROOF is only_if:
            _LAST_PROOF = proof


def _heal(runtime: dict[str, Any], poison: object, claims: list[tuple[object, mesh_factory.FleetHandoff]],
          held: tuple[tuple[str, str], ...]) -> bool:
    """Restart every Worker service for this hold (auto_heal); True only when the restart finished.

    Only where every held host still runs the loop the bring-up dialed, which
    the restart ends with the spawn it may hold, and once for a set of claims:
    they are marked before the call, so a restart that fails, raises or still
    runs when another door asks is never made twice. While it runs they are
    also marked as healing, under the lock the lift takes, so no door lifts
    the poison between its stop and its start (``restarting``). It restarts
    every configured loop, as the attach heal does (mesh_attach.heal_dead_loops),
    and like it only while no host has a live actor (automatic_restart).
    """
    global _HEALED_FOR, _HEALING, _NOT_RESTARTED
    from . import automatic_restart

    config: Any = claims[0][1].config
    if any(reason != "running" for _address, reason in held) or getattr(config, "auto_heal", False) is not True:
        return False
    keys = frozenset(claim for claim, _handoff in claims)
    with runtime["_MESH_LOCK"], _PROOF_LOCK:
        if (runtime["_TRANSPORT_POISON"] is not poison or runtime["_MESH_CREATING"]
                or not keys.isdisjoint(_HEALED_FOR)):
            return False
        _HEALED_FOR = _HEALING = keys
    try:
        attach_trace.note(log, "heal_restart", held=[address for address, _reason in held],
                          restarted=list(_addresses(config)), cause="queued_spawn")
        done: object = automatic_restart.run(config, log)
        if isinstance(done, str):
            with _PROOF_LOCK:
                _NOT_RESTARTED = (keys, done)
    except Exception as exc:
        done = f"raised {type(exc).__name__}"
    finally:
        with _PROOF_LOCK:
            _HEALING = frozenset()
    if done is True:
        return True
    log.warning("the Worker restart for a failed bring-up's queued spawn did not finish (%s); the hold stays",
                "failed" if done is False else "unknown" if done is None else done)
    return False


def release(runtime: dict[str, Any], *, runner: Any = None, fresh: bool = False) -> bool:
    """Lift the poison when every host shows the failed bring-up's processes gone.

    ``fresh`` asks every host again whatever the last answer was: the Reset
    passes it after stopping an attached fleet, whose own processes made any
    earlier answer alive. A hold that auto_heal may end restarts every Worker
    service once (_heal), and every host is then asked once more.
    """
    from . import driver_exit, mesh_liveness

    poison = runtime["_TRANSPORT_POISON"]
    if not provable(poison):
        return False
    with runtime["_MESH_LOCK"]:
        if runtime["_MESH_CREATING"]:
            return False
    claims = _claims_to_prove()
    if claims is None:
        return False
    # A proof answers only for the claims it was taken for: a later bring-up's
    # processes are newer than any earlier answer. One read of the triple.
    keys = frozenset(claim for claim, _handoff in claims)
    if not keys.isdisjoint(_HEALING):
        return False  # the driver's own restart for them runs: no host is asked until it ends
    last = _LAST_PROOF
    seen_keys, seen_evidence, seen_held = last if last is not None else (None, None, ())
    evidence = mesh_liveness._still_answers(seen_evidence) if seen_keys == keys and not fresh else None
    if evidence is not None and seen_held and evidence.age_s > mesh_liveness.PROBE_MIN_INTERVAL_S:
        evidence = None  # a loop hold is asked again, so a Worker restart there counts at once
    config = claims[0][1].config
    if evidence is None:
        evidence = mesh_liveness.probe_fleet(SimpleNamespace(config=config), runner=runner)
        if driver_exit.exiting():
            return False
    held = _loops_holding(claims, evidence)
    proof = (keys, evidence, held)
    _store(proof)
    if held and not driver_exit.exiting() and _heal(runtime, poison, claims, held):
        if driver_exit.exiting():  # an exit that began inside the restart asks no host
            return False
        evidence = mesh_liveness.probe_fleet(SimpleNamespace(config=config), runner=runner)
        if driver_exit.exiting():
            return False
        held = _loops_holding(claims, evidence)  # the one fresh proof after the restart
        proof = (keys, evidence, held)
        _store(proof)
    if evidence.answer != mesh_liveness.GONE:
        log.warning("a failed bring-up's processes are not proven gone (answer=%s hosts=%s); "
                    "this session still refuses a new fleet", evidence.answer, _hosts_text(evidence))
        return False
    if held:
        log.warning("a failed bring-up's spawn may still be queued in a Worker loop (held=%s); "
                    "this session still refuses a new fleet",
                    ",".join(f"{address}={reason}" for address, reason in held))
        return False
    with runtime["_MESH_LOCK"]:
        # A check that began before a restart for these claims was marked ends here.
        if (runtime["_TRANSPORT_POISON"] is not poison or runtime["_MESH_CREATING"]
                or not keys.isdisjoint(_HEALING) or not _retire_claims(claims)):
            return False
        runtime["_TRANSPORT_POISON"] = None
    _store(None, only_if=proof)
    # The Monarch state a liveness release leaves (a stop it never confirmed), so
    # the next attach takes the released fleet's rules (mesh_attach).
    from . import mesh_teardown

    mesh_teardown.note_liveness_release(addresses=list(_addresses(claims[0][1].config)))
    log.warning("a failed bring-up's poison lifted on liveness proof: the processes it spawned "
                "are gone on every host (hosts=%s); the next attach builds a fresh fleet",
                _hosts_text(evidence))
    return True


def settle(runtime: dict[str, Any]) -> None:
    """At every attach: reap abandoned creations, then lift a proven failed bring-up's poison."""
    mesh_creation.reap_abandoned_attempts(runtime)
    if runtime["_TRANSPORT_POISON"] is not None:
        release(runtime)


def liftable(poison: object) -> bool:
    """Whether a liveness proof can lift this poison: a failed cluster bring-up's, nothing else open."""
    return provable(poison) and _claims_to_prove() is not None


def held_hosts() -> tuple[tuple[str, str], ...]:
    """The (host, reason) pairs the last check of the current claims held on for a queued spawn."""
    last, claims = _LAST_PROOF, _claims_to_prove()
    if last is None or claims is None or last[0] != frozenset(claim for claim, _handoff in claims):
        return ()
    return last[2]


def _not_restarted(claims: list[tuple[object, mesh_factory.FleetHandoff]] | None) -> str:
    """Why the driver's own restart for these claims did not go ahead; empty when it ran or none was tried."""
    keys, reason = _NOT_RESTARTED
    return "" if keys.isdisjoint(claim for claim, _handoff in claims or []) else reason


def _spawn_tail(claims: list[tuple[object, mesh_factory.FleetHandoff]]) -> str:
    """What still replaces an unsettled spawn's Worker loop once the unleased actors are gone.

    With ``auto_heal`` off: only dgxm restart. With it on and no restart made
    for these claims yet: the next check makes one itself (_heal), but only
    when a loop that still runs is all that holds, so the words name that
    condition. Once that one restart was made (``_HEALED_FOR``), whatever its
    outcome, the driver makes no other: a restart that failed, raised or
    has no known outcome is never read as one that ended the loop.
    """
    config = claims[0][1].config if claims else None
    if getattr(config, "auto_heal", False) is not True:
        return (f"though {_OTHERS_FIRST}, an unsettled spawn still needs dgxm restart to replace its Worker "
                "loop before the next check can lift this")
    if refused := _not_restarted(claims):
        return (f"but the driver's one Worker restart for this bring-up (auto_heal) did not go ahead, because "
                f"{refused}, and it makes no other, so an unsettled spawn whose Worker loop still runs needs "
                "dgxm restart once the other renders are finished or stopped")
    if not frozenset(claim for claim, _handoff in claims).isdisjoint(_HEALED_FOR):
        return ("but the driver has already made its one Worker restart for this bring-up (auto_heal) "
                f"and makes no other, so {_OTHERS_FIRST}, an unsettled spawn whose Worker loop still runs "
                "needs dgxm restart to replace that loop before the next check can lift this")
    return ("and once they are gone, if all that still holds this is a Worker loop the bring-up "
            "attached to that still runs, the next check restarts every Worker service itself, once "
            "for this bring-up (auto_heal), so dgxm restart is not needed for it")


def keeps_them_remedy() -> str:
    """What ends the failed bring-up's processes on the hosts the last check read alive.

    A host reads alive for any actor, so what it shows can be another ComfyUI's
    render. No command that would end it comes before a look at who works there.
    On the pair a spawn that landed after its loop resumed ran on under that
    live loop; `dgxm restart` ended both in 9.6 s, and a ComfyUI restart ended
    neither. Such a process gets no client lease, so it also exits by
    itself at its first-lease deadline (actor_lifetime.NO_FIRST_LEASE); the
    tail then says what still replaces an unsettled spawn's loop (_spawn_tail).
    """
    from . import client_lease
    from .monarch_policy import MonarchPolicy

    last, claims = _LAST_PROOF, _claims_to_prove() or []
    alive = [address for address, answer in getattr(last[1] if last else None, "per_host", ())
             if answer == "alive"]
    where = f" ({', '.join(alive)})" if alive else ""
    policy = getattr(claims[0][1].config, "monarch", None) if claims else None
    bound = client_lease.first_lease_s(getattr(policy, "startup_timeout_s", MonarchPolicy().startup_timeout_s))
    tail = (f"; already-started unleased actors also exit by themselves within about {bound:.0f} s "
            f"of their start, {_spawn_tail(claims)}") if bound else ""
    return (f"if a host keeps them{where}, they may belong to another ComfyUI, which this check cannot tell "
            "apart, nor can dgxm status: look at every ComfyUI that uses these Workers, on any machine, and "
            f"{restart_words.OTHERS_FIRST}. Only then run dgxm restart, which ends what is left with its Worker "
            f"service; a ComfyUI restart does not, since they are children of the Worker loop{tail}")


def restarting() -> bool:
    """Whether the driver's own Worker restart for the current claims runs now (_heal)."""
    healing, claims = _HEALING, _claims_to_prove()
    return claims is not None and not healing.isdisjoint(claim for claim, _handoff in claims)


def hold_parts() -> list[tuple[str, str]]:
    """What holds and the remedy that lifts it, one pair per reason the last check held on.

    While the driver's own restart runs, the one pair names it, not a second restart.
    """
    held, parts = held_hosts(), []
    if restarting():
        hosts = ", ".join(address for address, _why in held) or "every host"
        return [(f"the driver is restarting every Worker service, which ends the loop that may hold it "
                 f"on {hosts}", "wait for that restart to finish")]
    for reason, (what, remedy) in _HOLD_WORDS.items():
        hosts = ", ".join(address for address, why in held if why == reason)
        if hosts:
            what, remedy = what.format(hosts=hosts), remedy.format(hosts=hosts)
            if reason == "running" and (refused := _not_restarted(_claims_to_prove())):
                what += f", and the driver's own restart did not go ahead, because {refused}"
                remedy = f"finish or stop the other renders, then {remedy}"
            elif reason != "unrecorded":  # both of these end every actor on every host
                remedy = f"{_OTHERS_FIRST}, {remedy}"
            parts.append((what, remedy))
    return parts


def fleet_attached(runtime: dict[str, Any] | None) -> bool:
    """Whether a fleet not yet stopped is cached: its processes keep every host busy for the proof.

    The liveness proof counts every actor process on a host, so while such a
    fleet runs no host can show the failed bring-up's processes gone. Only a
    Reset, which stops it first (nodes/recycle_drain), lets the proof lift.
    """
    return runtime is not None and any(
        not getattr(handle, "teardown_complete", False)
        for handle in list(dict(runtime.get("_MESHES") or {}).values()))


def refusal(poison: str, runtime: dict[str, Any] | None = None) -> str:
    """get_mesh's refusal while the session's transport is poisoned, with the remedy that works."""
    if poison.startswith(_BEFORE_ANY_PROCESS):
        return (f"the last bring-up could not start the Worker fleet: {poison}. Nothing of it "
                "runs, but a retry in this ComfyUI process meets the same fault: fix its cause (a "
                "torchmonarch other than the pin, or a dgx-monarch install that will not import; "
                "docs/INSTALL.md), then restart ComfyUI")
    if not liftable(poison):
        return ("this ComfyUI session's Monarch transport is not reusable after a partial "
                f"bring-up failure ({poison}); restart ComfyUI before retrying")
    parts = hold_parts()
    if parts:
        return (f"a failed bring-up may still have a spawn queued in a Worker loop ({poison}): "
                + "; ".join(f"{what}, so {remedy}" for what, remedy in parts)
                + ". The next render and Reset attached mesh check again and build a fresh fleet "
                "once no such loop can hold it")
    last = _LAST_PROOF
    tail = f"; the last check read {_hosts_text(last[1])}" if last is not None else ""
    if fleet_attached(runtime):
        return (f"a failed bring-up left processes the driver cannot yet prove gone ({poison}){tail}. "
                "The attached Worker fleet's own processes keep every host busy, so a render "
                "cannot lift it: press Reset attached mesh, which resets that fleet and then "
                f"checks every host; {keeps_them_remedy()}")
    return (f"a failed bring-up left processes the driver cannot yet prove gone ({poison}){tail}. "
            "It checks every host again at the next render and at Reset attached mesh, and "
            f"builds a fresh fleet once they are gone; {keeps_them_remedy()}")
