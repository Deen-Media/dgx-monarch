"""BasicScheduler prices. This evidence never grants a load or a residency waiver."""
from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .capacity_agreement import RankAnswer
    from .mesh_setup import SetupToken


def _require(valid: bool, fact: str) -> None:
    if not valid:
        from .capacity_agreement import _refuse_unavailable

        _refuse_unavailable(
            f"The scheduler could not confirm {fact} for this checkpoint. "
            "Nothing was loaded by this check. Queue again after checking the attached Workers.")


def _digest(value: object) -> str:
    """Use typed values, never equality of bool and int or a display string."""

    def typed(item: Any) -> Any:
        if type(item) is dict:
            _require(all(type(key) is str for key in item), "the names of the price inputs")
            return ["map", [[key, typed(item[key])] for key in sorted(item)]]
        if type(item) in (tuple, list):
            return [type(item).__name__, [typed(child) for child in item]]
        _require(item is None or type(item) in (bool, int, float, str), "the price input types")
        return item

    data = json.dumps(typed(value), allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _shape(key: tuple) -> dict:
    _require(type(key) is tuple and len(key) == 8
             and all(type(key[i]) is int and key[i] > 0 for i in (0, 1, 2, 3, 5))
             and type(key[4]) is bool and type(key[6]) is str and bool(key[6]) and type(key[7]) is bool
             and key[0] * key[1] * key[2] * key[3] == key[5], "the scheduler topology")
    return dict(zip(("ulysses", "ring", "cfg", "dp", "fsdp"), key[:5], strict=True))


def _worker_setup(worker: Any) -> tuple:
    """The actor key includes transport details. Only the driver shape crosses this boundary."""
    key = worker._setup_key
    rank, world, generation = worker.rank, worker.world, worker._setup_generation
    _require(type(key) is tuple and len(key) == 15 and type(rank) is int and type(world) is int
             and 0 <= rank < world and type(generation) is int and generation > 0
             and _digest(key[:3]) == _digest((generation, rank, world))
             and not getattr(worker, "_setup_cleanup_failed", False), "the Worker generation")
    degrees = tuple(worker.topology.get(name) for name in ("ulysses", "ring", "cfg", "dp", "fsdp"))
    setup = (*degrees, world, key[10], key[11])
    _require(_digest(key[5]) == _digest(tuple(sorted(_shape(setup).items())))
             and _digest(worker.topology) == _digest(_shape(setup)), "the Worker topology")
    return setup


def _driver_stamp(handle: Any, token: SetupToken) -> tuple:
    from . import box_names, capacity_reply, mesh_setup

    _require(isinstance(token, mesh_setup.SetupToken), "a completed setup")
    mesh_setup._require_setup_token(handle, token)
    shape = _shape(handle.setup_key)
    reports = getattr(handle, "worker_capabilities", None)
    world = handle.world
    _require(type(token.worker_args_key) is tuple and type(handle.worker_args_key) is tuple
             and type(token.generation) is int and token.generation > 0 and type(handle.setup_generation) is int
             and type(world) is int and world == token.key[5] and type(handle.active_worker_args) is dict
             and _digest(handle.setup_key) == _digest(token.key)
             and _digest(handle.worker_args_key) == _digest(token.worker_args_key)
             and _digest(handle.setup_key) == _digest(mesh_setup.nccl_setup_key(
                 handle.topology, token.key[6], token.key[7]))
             and not handle.defunct and not getattr(handle, "teardown_complete", False)
             and handle.setup_cleanup_state is None and handle.workers is not None
             and isinstance(reports, (list, tuple)) and len(reports) == world, "the current setup")
    if not isinstance(reports, (list, tuple)):
        _require(False, "the current setup")
        raise RuntimeError("unreachable")
    roles = []
    for rank, report in enumerate(reports):
        _require(isinstance(report, dict) and capacity_reply.actor_matches(
            handle, rank, report.get("host"), rank, world)
            and _digest(report.get("topology")) == _digest(shape), "the actor at each position")
        roles.append((report.get("cfg_rank"), report.get("source")))
    layout = box_names.actor_layout(handle)
    return (id(handle), id(handle.workers), layout, _digest(handle.worker_args_key), _digest(roles),
            _digest([(r["host"], r["rank"], r["world"]) for r in reports]))


def _split(key: tuple) -> bool:
    return key[:6] == (1, 1, 2, 1, False, 2)


def _role(worker: Any, spec: dict, key: tuple) -> tuple[int | None, str | None]:
    from .actor import sample_protocol
    from .adapters import base

    if not _split(key) or not sample_protocol._dual_model_cfg2_topology(worker):
        return None, None
    try:
        cfg = base.cfg_rank()
    except Exception:
        return None, None
    family = sample_protocol._sniff_request_family(worker, spec)
    return (cfg if type(cfg) is int else None), (family if type(family) is str else None)


def _eligible(cfg: object, family: object) -> bool:
    from .adapters import family_supports_dual_model_cfg

    return type(cfg) is int and cfg == 1 and type(family) is str and family_supports_dual_model_cfg(family)


@dataclass(frozen=True, slots=True)
class _Actor:
    rank: int
    host: str
    cfg_rank: int | None
    family: str | None
    effective_digest: str


@dataclass(frozen=True, slots=True)
class SigmaPrice:
    """One local decision. Never put the driver stamp or Worker policy on the wire."""

    world: int
    setup_stamp: tuple
    generation: int
    setup: tuple
    model_digest: str
    policy_digest: str
    operation: str
    actors: tuple[_Actor, ...] = ()
    skipped: tuple[int, ...] = ()
    family: str | None = None

    def require_current(self, handle: Any, model_request: dict, *, setup_token: SetupToken) -> None:
        stamp = _driver_stamp(handle, setup_token)
        _require(self.setup_stamp == stamp and self.model_digest == _digest(model_request)
                 and self.policy_digest == _digest(handle.active_worker_args),
                 "the same scheduler request, actors and policy after pricing")

    def wire(self) -> dict:
        body = {"version": 1, "world": self.world, "generation": self.generation, "setup": list(self.setup),
                    "skipped": list(self.skipped), "family": self.family, "model_digest": self.model_digest,
                    "policy_digest": self.policy_digest, "operation": self.operation,
                    "actors": [asdict(actor) for actor in self.actors]}
        return {**body, "binding": _digest(body)}


def _load_spec(model: dict) -> dict:
    from . import capacity_reply

    _require(type(model) is dict and type(model.get("unet_name")) is str and bool(model["unet_name"])
             and model.get("slot", "cond") == "cond", "the conditional checkpoint")
    return capacity_reply.quote_request([model])["specs"][0]


def _discount(handle: Any, answers: list[RankAnswer], actors: tuple[_Actor, ...]) -> str | None:
    """Only ignore a validated, measured shortfall of a proven non-computing actor."""
    if not actors or not _split(handle.setup_key):
        return None
    family = actors[1].family
    if not _eligible(1, family) or family != actors[0].family:
        return None
    for rank, answer in enumerate(answers):
        cfg = handle.worker_capabilities[rank].get("cfg_rank")
        if type(cfg) is not int or cfg != rank or actors[rank].cfg_rank != rank:
            return None
        row, = answer.quotes
        if (row.descriptor is not None or row.rung == "consented_rescue" or row.failed_load_cleanup_pending
                or row.retained_failed_load_slabs or row.would_load == "unknown" or row.checkpoint_bytes <= 0):
            return None
        if row.verdict == "fits":
            continue
        measured = row.slab_measured if row.use_slab else row.measured
        if (rank != 1 or not row.refuses() or not row.priced or not measured
                or measured["fits"] is not False or measured["headroom_bytes"] >= 0):
            return None
    return family


def _question(price: SigmaPrice, spec: dict) -> dict:
    return {"version": 1, "generation": price.generation, "setup": list(price.setup),
                "operation": price.operation, "model_digest": price.model_digest, "policy_digest": price.policy_digest,
                "spec_digest": _digest(spec)}


def _local_policy(worker: Any) -> str:
    """Also capture the store values resolved from local defaults and the setup policy."""
    from .actor.capacity_quote import compile_dit_active

    store = worker.store
    return _digest((worker._active_worker_args, store.family_override, store.lora_low_rss,
                    store.slab_weights, store.slab_blocked_reason, store.swap_verify,
                    compile_dit_active(), getattr(store, "uma_reserve_gb", None),
                    getattr(worker, "uma_reserve_gb", None), getattr(worker, "fsdp_prefetch_depth", None)))


def _witness(worker: Any, request: dict) -> tuple:
    spec, = request["specs"]
    key = _worker_setup(worker)
    question = request["sigma"]
    _require(type(question) is dict and type(worker._active_worker_args) is dict
             and _hex(question.get("operation"), 32) and _hex(question.get("model_digest"), 64)
             and request.get("rescue_consent") is None and request.get("in_place_bake_proven") is False
             and spec == _load_spec(spec), "the scheduler load question")
    expected = {"version": 1, "generation": worker._setup_generation, "setup": list(key),
                    "operation": question["operation"], "model_digest": question["model_digest"],
                    "policy_digest": _digest(worker._active_worker_args),
                    "spec_digest": _digest(spec)}
    _require(_digest(question) == _digest(expected), "the policy and setup on the answering Worker")
    return _digest(expected), worker.rank, _local_policy(worker), key


def worker_quote(worker: Any, request: dict, quote: Callable) -> dict:
    """Take the rank's ordinary price first. An uncertain role cannot remove its cost."""
    try:
        before = _witness(worker, request)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        before = None
    reply = quote(worker, request)
    if before is None:
        return reply
    try:
        spec, = request["specs"]
        cfg, family = _role(worker, spec, before[3])
        if before != _witness(worker, request):
            return reply
        skip = _eligible(cfg, family) and worker.rank == 1
        evidence = {"question": before[0], "rank": worker.rank, "host": reply["host"], "cfg_rank": cfg,
                        "family": family, "skip": skip, "rows": _digest(reply["quotes"]),
                        "operation": request["sigma"]["operation"], "effective_digest": before[2]}
        reply["sigma"] = evidence
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        return reply
    return reply


def _hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _attestations(answers: list[RankAnswer], question: dict) -> tuple[_Actor, ...]:
    """An omitted or contradictory witness cannot make a short rank disappear."""
    actors = []
    for answer in answers:
        evidence = answer.sigma
        if type(evidence) is not dict:
            return ()
        family = evidence.get("family")
        cfg = evidence.get("cfg_rank")
        effective = evidence.get("effective_digest")
        if ((cfg is not None and type(cfg) is not int) or (family is not None and type(family) is not str)
                or not isinstance(effective, str) or not _hex(effective, 64)):
            return ()
        actor = _Actor(answer.rank, answer.host, cfg, family, effective)
        expected = dict(question=_digest(question), operation=question["operation"],
                        skip=answer.rank == 1 and _eligible(cfg, family),
                        rows=_digest([q.to_row() for q in answer.quotes]), **asdict(actor))
        if _digest(evidence) != _digest(expected):
            return ()
        actors.append(actor)
    return tuple(actors)


def agree_sigma_load(handle: Any, model_request: dict, *, setup_token: SetupToken) -> SigmaPrice:
    """Ask the entire READY group once after setup, before artifact parity or allocation."""
    from . import capacity_agreement as agreement
    from . import capacity_reply, clear_replay, mesh_builds, old_model

    mesh_builds.refuse_two_builds(handle)
    stamp = _driver_stamp(handle, setup_token)
    model = deepcopy(model_request)
    spec = _load_spec(model)
    price = SigmaPrice(handle.world, stamp, setup_token.generation, setup_token.key,
                       _digest(model), _digest(handle.active_worker_args), secrets.token_hex(16))
    if price.world == 1:
        host = handle.worker_capabilities[0]["host"]
        return replace(price, actors=(_Actor(0, host, None, None, ""),))
    request = capacity_reply.quote_request([spec])
    question = _question(price, spec)
    request["sigma"] = deepcopy(question)
    answers = agreement.collect(handle, request, price.world)
    with agreement._observe_refusal(handle):
        terms = capacity_reply.slot_terms(handle, request)
        agreement._require_coverage(answers, price.world, agreement.CAPACITY_QUOTE_DEADLINE_S, **terms)
        price.require_current(handle, model_request, setup_token=setup_token)
        _require(_digest(request["sigma"]) == _digest(question)
                 and _digest(request["specs"]) == _digest([_load_spec(model_request)]), "the quoted inputs")
        _require(all(type(answer.rank) is int and answer.rank == rank and len(answer.quotes) == 1
                     and capacity_reply.actor_matches(handle, rank, answer.host, rank, price.world)
                     for rank, answer in enumerate(answers)), "all scheduler actor identities")
        # All ordinary replies, even the nonleader's, have passed the same
        # arithmetic, setup, inventory and cross-rank size checks as an eager load.
        actors = _attestations(answers, question)
        if not actors:
            # A missing witness can still establish an ordinary shortfall.
            # Never use a stale operation to offer a clear, rescue or admission.
            refusing = agreement._pairs(answers, agreement.VERDICT_REFUSE)
            if refusing:
                agreement._log_fleet(answers, "refused")
                agreement._refuse_shortfall(refusing, answers, price.world, spec["unet_name"])
            agreement._refuse_unavailable("The Workers did not confirm the same scheduler operation. "
                                           "No checkpoint was loaded. Check the Worker builds and queue again.")
        family = _discount(handle, answers, actors)
        if family:
            agreement._log_fleet(answers, "scheduler on CFG leader only")
            return replace(price, actors=actors, skipped=(1,), family=family)
        agreement.decide(answers, price.world, unet_name=spec["unet_name"],
                         allow_clear=clear_replay.supports_request(answers, request, handle),
                         keep=old_model.named_in([spec]) | old_model.graph_names(), **terms)
        _require(not _split(price.setup) or all(actor.cfg_rank == actor.rank for actor in actors),
                 "the current CFG rank on each Worker")
        return replace(price, actors=actors)


def _use(worker: Any, model: dict, wire: dict) -> bool:
    """Called under the GPU lock. The dispatching scope owns the single use.

    The digest detects accidental mixing within a trusted fleet. It does not
    authenticate the transport or reject an identical malicious retransmission.
    """
    key = _worker_setup(worker)
    rank, world = worker.rank, worker.world
    spec = _load_spec(model)
    cfg, family = _role(worker, spec, key)
    actors = wire["actors"]
    _require(type(actors) is list and len(actors) == world and _hex(wire["operation"], 32),
             "the physical scheduler group")
    for index, actor in enumerate(actors):
        _require(type(actor) is dict and type(actor["host"]) is str and bool(actor["host"].strip())
                 and type(actor["rank"]) is int and actor["rank"] == index
                 and (actor["cfg_rank"] is None or type(actor["cfg_rank"]) is int)
                 and (actor["family"] is None or type(actor["family"]) is str)
                 and (_hex(actor["effective_digest"], 64) if world > 1 else actor["effective_digest"] == ""),
                 "a scheduler actor")
    participants = tuple(_Actor(**actor) for actor in actors)
    local = participants[rank]
    _require((not _split(key) or cfg == rank) and local.cfg_rank == cfg and local.family == family
             and (world == 1 or local.effective_digest == _local_policy(worker)),
             "the same actor role, family and local residency policy at use")
    skipped = bool(wire["skipped"])
    if skipped:
        _require(_split(key) and _eligible(1, family)
                 and all(actor.cfg_rank == actor.rank and actor.family == family for actor in participants),
                 "the scheduler nonleader")
    expected = SigmaPrice(world, (), worker._setup_generation, key, _digest(model),
                          _digest(worker._active_worker_args), wire["operation"], participants,
                          (1,) if skipped else (), family if skipped else None)
    _require(_digest(wire) == _digest(expected.wire()), "the same price at dispatch and use")
    return rank in expected.skipped


def require_worker_price(worker: Any, model_request: dict, wire: dict) -> bool:
    """True requires the Worker to skip. False still requires normal authorization."""
    try:
        return _use(worker, model_request, wire)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        from .capacity_quote_errors import FleetQuoteUnavailableError
        from .refusal import RefusalClass, refusal

        raise FleetQuoteUnavailableError(refusal(
            RefusalClass.CAPACITY,
            "The scheduler price cannot be verified on this Worker. Check that all Workers run the same build.",
            guard="cross_rank_capacity",
            waivable=False,
        )) from exc
