"""The question a specific Worker must answer, including its setup and load order."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import capacity_reply
from .loader_options import weight_dtype_from_options


def _slot(spec: dict) -> str:
    return str(spec["slot"]) if spec.get("slot") in capacity_reply.WORKER_SLOTS else "cond"


@dataclass(frozen=True)
class Load:
    slot: str
    name: str
    stack: bool
    cast: bool

    @classmethod
    def requested(cls, spec: dict) -> Load:
        return cls(_slot(spec), str(spec.get("unet_name") or ""), bool(spec.get("loras")),
                   weight_dtype_from_options(spec.get("options")) != "default")


@dataclass(frozen=True)
class Question:
    loads: tuple[Load, ...]
    world: int
    fsdp: bool
    managed: bool | None
    low_rss: bool | None
    slab: bool | str | None
    in_place: bool
    consent: bool
    bake_digest: str | None = None

    def accepts(self, reply: dict, quotes: tuple) -> bool:
        """A sealed quote must cover both loads on this operation."""
        from .dual_bake_prequote import BINDING, ECHO

        if BINDING in reply:
            return False
        if self.bake_digest is None:
            return ECHO not in reply
        return (type(reply.get(ECHO)) is str and len(reply[ECHO]) == 64 and reply[ECHO] == self.bake_digest
                and all(c in "0123456789abcdef" for c in reply[ECHO])
                and [q.slot for q in quotes] == ["cond", "uncond"]
                and all(q.verdict not in ("no_claim", "unpriced") for q in quotes))

    @classmethod
    def for_rank(cls, handle: Any, request: dict, rank: int) -> Question | None:
        from . import dual_bake_prequote

        permission = dual_bake_prequote.quoted_permission(request)
        digest = dual_bake_prequote.echo(request)
        specs = request.get("specs")
        if not specs:  # Transport probes ask no load question.
            return None
        topology = getattr(handle, "topology", None)
        world = capacity_reply.world_set_up(handle) or int(handle.world)
        owners = capacity_reply.slot_owners(topology, request) if world > 1 else None
        loads = tuple(Load.requested(spec) for spec in specs if not owners or owners[_slot(spec)] == rank)
        policy = getattr(handle, "active_worker_args", None)
        fsdp = bool(getattr(topology, "fsdp", False))
        if isinstance(policy, dict):
            from .mesh_setup_transition import residency_modes

            # These applying probes run only on integrated devices.
            slab, low_rss, managed = residency_modes(policy, integrated=True, fsdp=fsdp)
        else:
            return cls(loads, world, fsdp, None, None, None, permission, bool(request.get("rescue_consent")), digest)
        return cls(loads, world, fsdp, managed, low_rss, slab, permission, bool(request.get("rescue_consent")), digest)
