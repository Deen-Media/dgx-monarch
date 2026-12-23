"""What auto read for one render, carried beside the resolved topology.

``resolve_topology`` returns ``(topology, sage, reason)``. Its auto path
returns a ``ResolvedTopology``, which unpacks to the same three values and
also carries ``facts``: the table row, the family, quant kind and latent
megapixels auto matched on, the CFG and cfg++ flag it read, the cfg evidence
row that admitted cfg2 or the cfg row auto passed over (for missing evidence,
or for an equal pair where it leaves ranks the batch cannot split), the
batch, and whether the prompt pair's text rows differ. The render's progress record keeps them, so a reader of
/dgxm/telemetry can audit the table against measured times. Nothing decides
on them. A preset reads no checkpoint header, so it carries no facts,
and neither does a test double that returns a plain tuple.

``data_parallel_degree`` answers one question about that topology before the
submit resolves it: how many ranks split the batch, for the render-site memory
checks (``nodes/render_preflight``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..topology import Topology


@dataclass(frozen=True)
class TopologyFacts:
    row: int | None  # None when no table row applied (world size 1)
    quant: str
    megapixels: float
    family: str | None = None  # row 99 serves every family without a row
    cfg: float | None = None
    keeps_uncond: bool | None = None  # the cfg++ tag the latent carried
    evidence_row: int | None = None  # the record that admitted cfg-parallel
    skipped_cfg_row: int | None = None  # a cfg row passed over (AutoDecision.skipped_cfg)
    batch: int | None = None
    pair_differs: bool | None = None  # the pair tag the latent carried (cfg_pair)


class ResolvedTopology(tuple[Topology, bool, str]):
    """``(topology, sage, reason)`` that also carries the auto facts."""

    facts: TopologyFacts | None

    def __new__(cls, topology: Topology, sage: bool, reason: str,
                facts: TopologyFacts | None = None) -> ResolvedTopology:
        resolved = super().__new__(cls, (topology, sage, reason))
        resolved.facts = facts
        return resolved

    def __reduce__(self) -> tuple[Any, ...]:
        # tuple's own reduce would rebuild through __new__ with one argument.
        return (type(self), (*self, self.facts))


def data_parallel_degree(model: Any, request: Any, latent: Any) -> int:
    """The data-parallel ranks that split this render's batch, or 1.

    The submit's own resolution (``common._resolve_topology_for_latent``) on
    the fleet the render will use, with the CFG as the sampler nodes put it in
    the request. A batch of one splits over nothing, and a topology that cannot
    be resolved yet answers 1: the whole batch on one rank, the larger price.
    A batch the degree does not divide still answers the degree. The submit
    refuses that render, and until then its slice is priced rounded up
    (``render_memory_price.rank_latent_shape``).
    """
    from .. import box_names

    try:
        if int(latent["samples"].shape[0]) <= 1:
            return 1
        world = int(getattr(box_names.pricing_handle(model.mesh), "world", None) or model.mesh.world)
        if world <= 1:
            return 1
        from .common import _resolve_topology_for_latent

        guider = request.get("guider")
        # A basic guider's spec names no CFG: its node runs the positive pass alone, at 1.0.
        cfg = guider.get("cfg", 1.0) if isinstance(guider, dict) else request.get("cfg")
        return max(int(_resolve_topology_for_latent(model, latent, cfg, world)[0].dp), 1)
    except Exception:
        return 1


_AUDIT_FIELDS = ("family", "cfg", "keeps_uncond", "evidence_row", "skipped_cfg_row", "batch",
                 "pair_differs")


def auto_facts(decision: object, *, world: int, quant: str, megapixels: float,
               family: str, cfg: float | None, keeps_uncond: bool,
               batch: int, pair_differs: bool = False) -> TopologyFacts:
    """What auto read and chose for one render, from its AutoDecision.

    World 1 consults no table row, whatever the decision's rule field holds,
    so the row facts stay None there. A test double without the fields reads
    as no row and no cfg-parallel.
    """
    from ..topology_cfg_evidence import cfg_evidence_for

    table = world > 1
    rule = getattr(decision, "rule", None) if table else None
    cfg_parallel = int(getattr(getattr(decision, "topology", None), "cfg", 1) or 1) > 1
    evidence = cfg_evidence_for(rule) if cfg_parallel else None
    skipped = getattr(decision, "skipped_cfg", None) if table else None
    return TopologyFacts(
        row=getattr(rule, "row", None), quant=quant, megapixels=megapixels,
        family=family, cfg=None if cfg is None else float(cfg),
        keeps_uncond=bool(keeps_uncond), evidence_row=getattr(evidence, "row", None),
        skipped_cfg_row=getattr(skipped, "row", None), batch=int(batch),
        pair_differs=bool(pair_differs))


def telemetry_facts(resolved: object) -> dict[str, Any]:
    """The progress record's auto facts, each None when ``resolved`` has none."""
    facts = getattr(resolved, "facts", None)
    if not isinstance(facts, TopologyFacts):
        return {"auto_row": None, "megapixels": None, "quant": None,
                **dict.fromkeys(_AUDIT_FIELDS)}
    return {
        "auto_row": facts.row,
        "megapixels": round(facts.megapixels, 3),
        "quant": facts.quant,
        **{name: getattr(facts, name) for name in _AUDIT_FIELDS},
    }
