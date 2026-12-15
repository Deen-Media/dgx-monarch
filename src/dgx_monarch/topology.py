"""Topology model and benchmark-backed auto-mode table (DESIGN.md §5.4).

Rules are ordered data (topology_table) keyed by model family, quantization,
megapixels, and world size. Each decision logs its matching row and rationale.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .log import get_logger
from .refusal import RefusalClass, refusal
from .topology_cfg_evidence import cfg_evidence_for, cfg_row_is_eligible
from .topology_table import _FALLBACK_RULE, AUTO_TABLE, AutoRule

log = get_logger(__name__)


@dataclass(frozen=True)
class Topology:
    ulysses: int = 1
    ring: int = 1
    cfg: int = 1
    dp: int = 1
    fsdp: bool = False
    world: int = 1

    @property
    def sequence_parallel(self) -> int:
        return self.ulysses * self.ring

    @property
    def model_parallel(self) -> int:
        return self.sequence_parallel * self.cfg

    def validate(self) -> None:
        for name, v in (("ulysses", self.ulysses), ("ring", self.ring), ("cfg", self.cfg),
                        ("dp", self.dp), ("world", self.world)):
            if v < 1:
                raise ValueError(f"topology degree {name}={v} must be >= 1")
        if self.world % self.model_parallel != 0:
            raise ValueError(
                f"world size {self.world} is not divisible by ulysses*ring*cfg = "
                f"{self.ulysses}*{self.ring}*{self.cfg} = {self.model_parallel}"
            )
        if self.fsdp and self.ring > 1:
            raise ValueError(refusal(
                RefusalClass.KNOWN_WRONG,
                "ring sequence parallelism cannot combine with FSDP: a model "
                "reload changes ring attention output (measured 2026-08-27 on "
                "flux1-dev bf16: resident ring2 render-unload-render read NRMS "
                "0.004436 while uly2 stayed exact under the same sequence; issue #340), so the "
                "clean-reload gate can never certify the combination and every "
                "first-use ceremony on it fails. There is no waiver for this refusal. "
                "Use uly2+fsdp, which read bit-identical to resident on 19 image rows "
                "of the 2026-08-26 FSDP census, or resident ring2 without FSDP."))
        # Validate xFuser's exact world product before its opaque assertion.
        derived_dp = self.world // self.model_parallel
        if self.dp != derived_dp:
            raise ValueError(
                f"world size {self.world} != dp*ulysses*ring*cfg = "
                f"{self.dp}*{self.ulysses}*{self.ring}*{self.cfg}; set dp={derived_dp} "
                "(with_derived_dp) or adjust the degrees"
            )

    def with_derived_dp(self) -> Topology:
        derived = self.world // self.model_parallel
        return replace(self, dp=max(derived, 1))

    def describe(self) -> str:
        parts = []
        if self.ulysses > 1:
            parts.append(f"uly{self.ulysses}")
        if self.ring > 1:
            parts.append(f"ring{self.ring}")
        if self.cfg > 1:
            parts.append(f"cfg{self.cfg}")
        if self.dp > 1:
            parts.append(f"dp{self.dp}")
        if self.fsdp:
            parts.append("fsdp")
        return "+".join(parts) if parts else "single"


# Node widget presets; "auto" resolves through AUTO_TABLE.
PRESETS: dict[str, dict[str, int | bool]] = {
    "single": {},
    "uly2": {"ulysses": 2},
    "uly4": {"ulysses": 4},
    "uly8": {"ulysses": 8},
    "ring2": {"ring": 2},
    "ring4": {"ring": 4},
    "cfg2": {"cfg": 2},
    "dp2": {"dp": 2},
    "uly2+cfg2": {"ulysses": 2, "cfg": 2},
    "uly2+fsdp": {"ulysses": 2, "fsdp": True},
    "ring2+fsdp": {"ring": 2, "fsdp": True},
    # Capacity presets that keep the cheaper parallelism at 1 MP and below. The
    # NCCL launch-order guard counts cfg as model parallelism
    # (actor/worker_env.nccl_launch_order_needed).
    "cfg2+fsdp": {"cfg": 2, "fsdp": True},
    "dp2+fsdp": {"dp": 2, "fsdp": True},
}


def declares_fsdp(preset: str) -> bool:
    """Whether a named preset shards the weights, without resolving a world.

    Three sites ask it: the comfy-managed policy refusal and the shard-build
    price in nodes/loader_preflight, and the LoRA lever rule in
    nodes/consent_rescue. "auto" answers False even though
    ``choose_auto_topology`` can add the flag to a row that does not fit
    resident: a preset is what an operator declared, and a caller that has not
    resolved the auto table must keep the answer that charges more, never the
    one that charges less.
    """
    return preset != "auto" and bool(PRESETS.get(preset, {}).get("fsdp"))


def topology_from_preset(preset: str, world: int) -> Topology:
    if preset == "auto":
        raise ValueError("resolve 'auto' via choose_auto_topology()")
    if preset not in PRESETS:
        raise ValueError(f"unknown topology preset {preset!r}; choices: auto, {', '.join(PRESETS)}")
    topo = Topology(world=world, **PRESETS[preset])  # type: ignore[arg-type]
    topo = topo.with_derived_dp()
    topo.validate()
    return topo


# Family -> {target Ulysses degree: every sharded query and KV head count that
# degree must divide}. The project's own evidence validates the degree-2 rows
# and no fold of data-parallel ranks into a larger Ulysses degree; add one
# entry per family and degree a campaign validates.
#
# One entry rests on community reports instead (issue #188, 2026-11-13), as
# an exception the maintainer allowed (CONTRIBUTING.md, reports from clusters
# larger than ours). Without it, MiniMax H3 at world 4 and batch 1 folds into
# uly2+ring2, a fold no record shows rendering, where the adapter refuses
# every packed total that does not divide 4 inside the first model call; it
# also checks the live head count at injection. Community four-Spark users
# reported uly4: in one report a ref2v graph
# whose latent was bit-identical to their pair's uly2; in another, three rows
# within the 0.10 one-step limit of one GPU, a closeness check rather than an
# identical latent (docs/BENCHMARKS.md, 2026-10-27). uly4 runs the same Ulysses
# code and pad exclusion as uly2, and 56 heads, the only count H3's one sharded
# attention has, split four ways. This
# project's two Sparks have not run it. The grant is keyed by family, so
# p-h3-image, which reads as minimax_h3, takes it too with no reading of its
# own; MiniMax-H3-Image is a family of its own and keeps the ring fold.
VALIDATED_ULYSSES_FOLDS: dict[str, dict[int, tuple[int, ...]]] = {
    "minimax_h3": {4: (56,)},
}
# What a fold that rests on anything but the project's own runs adds to the
# logged reason, only where the fold runs, so a pair's line speaks of the pair.
VALIDATED_ULYSSES_FOLD_NOTES: dict[tuple[str, int], str] = {
    ("minimax_h3", 4): (
        "uly4 rests on what community four-Spark users reported (one latent "
        "bit-identical to a pair's uly2, and one-step checks within 0.10 of one "
        "GPU), which this project's two Sparks have not reproduced"),
}


def _presets_tiling(world: int) -> list[str]:
    """Preset names whose degrees multiply to ``world``, so dp stays at one.

    The operator's escape from an auto refusal: every one of these runs the
    whole world on model parallelism, whatever the batch size is.
    """
    names = []
    for name, degrees in PRESETS.items():
        product = 1
        for key in ("ulysses", "ring", "cfg"):
            product *= int(degrees.get(key, 1))
        if product == world:
            names.append(name)
    return names


def _strands_ranks(topo: Topology, batch_size: int) -> bool:
    """Whether ``topo`` leaves data-parallel ranks that this batch cannot split."""
    return topo.dp > 1 and batch_size % topo.dp != 0


def cfg_row_strands(rule: AutoRule, world: int, batch_size: int) -> int:
    """The data-parallel ranks a cfg row leaves at this world that this batch
    cannot split, where auto refuses the row; 0 where the row runs (an odd
    world runs it as pure ring)."""
    topo = Topology(world=world, **rule.topology)  # type: ignore[arg-type]
    if world % topo.model_parallel:
        return 0
    topo = topo.with_derived_dp()
    return topo.dp if _strands_ranks(topo, batch_size) else 0


def _stranded_clause(rule: AutoRule, world: int, batch_size: int, spare: int) -> str:
    """Why the file's kind could not keep an equal pair on ``rule``."""
    return (f"cfg2 table row {rule.row} would keep this equal pair, but at world {world} it "
            f"leaves {spare} data-parallel ranks that batch {batch_size} cannot split, so "
            "the pair takes the row its scope sends an equal pair to")


def _unpadded_clause(rule: AutoRule) -> str:
    return (f"cfg2 table row {rule.row} cannot equalize this pair's prompt lengths on a "
            "pixel-space latent, where the Worker would refuse it")


@dataclass(frozen=True)
class AutoDecision:
    topology: Topology
    sage: bool
    reason: str
    rule: AutoRule = field(repr=False, default=_FALLBACK_RULE)
    # The cfg row that matched the render's shape but lacked evidence for its
    # quant or band, or that only a lift kept for an equal pair where it does
    # not tile the world at this batch, so the walk went on to a later row;
    # None when none did.
    skipped_cfg: AutoRule | None = field(repr=False, default=None)


def sampler_keeps_uncond_at_cfg1(name: object) -> bool:
    """Whether this sampler keeps the unconditional pass at CFG 1.0.

    ComfyUI drops that pass at CFG 1.0 unless ``disable_cfg1_optimization`` is
    set (comfy/samplers.py). In ComfyUI e8665ca8 every sampler that sets it
    is a cfg++ sampler named with a ``cfg_pp`` suffix
    (comfy/k_diffusion/sampling.py). The seam canary checks that the shortcut
    reads the flag and that every suffixed sampler sets it; the other way round
    it probes only plain euler. A sampler that set the flag without the suffix
    would cost speed, not fidelity: auto would skip a cfg row it could take.
    Kept, cond and uncond fold into one call of batch 2, which a cfg topology
    splits; adapters/cfg_parallel.py states the same rule in its batch-1
    refusal. An unknown name answers False, so auto keeps skipping cfg rows at
    CFG 1.0 when it cannot tell.
    """
    return isinstance(name, str) and name.endswith("cfg_pp")


def choose_auto_topology(
    family: str,
    quant_kind: str,
    megapixels: float,
    world: int,
    cfg_value: float | None = None,
    fits_resident: bool = True,
    batch_size: int = 1,
    keeps_uncond: bool = False,
    variant: str | None = None,
    pair_differs: bool = False,
    views: bool = False,
    pair_kind: str | None = None,
    sequence_refused: bool = False,
    cfg_refused: bool = False,
) -> AutoDecision:
    """Resolve ``auto`` and log the selected row and rationale.

    Auto skips a CFG-parallel row for a CFG-1 render unless ``keeps_uncond``
    says the sampler keeps the unconditional pass there
    (``sampler_keeps_uncond_at_cfg1``), and skips any cfg row with no passing
    evidence (topology_cfg_evidence), including a row whose record excludes the
    checkpoint ``variant`` (``checkpoint_variant``) and a row whose record
    covers only prompt pairs of different text rows when ``pair_differs``
    does not say this render's pair is one (``cfg_pair``), for the kinds that
    record scopes (``pair_kind``, read from the file; the quant kind when the
    caller names none). ``sequence_refused`` says the family's sharded forward
    refuses what this pair carries (reference_preflight.sequence_split_refused),
    so an equal pair keeps the cfg2 row rather than fall to a Ulysses row that
    would refuse it. A kind the scope leaves out never keeps an equal pair on
    a row whose spare ranks this batch cannot split (``cfg_row_strands``): the
    pair falls back as the scope sends it, so the kind never turns a route
    into a refusal. A ``sequence_refused`` pair has no sequence route to fall
    to, so it meets that refusal, which names what runs it. ``cfg_refused``
    says the Worker would refuse this pair on any cfg row
    (``cfg_parallel.pixel_space_pad_refused``: a pair of different rows on a
    pixel-space latent), so auto skips the cfg rows unless the pair is
    ``sequence_refused`` too and has no route to fall to. ``fits_resident=False``
    adds FSDP for capacity. Spare ranks use data parallel only when the batch
    divides evenly; otherwise a pure sequence-parallel row folds them in, and
    a cfg row raises UnsupportedModelError. ``views`` says the conditioning
    carries UltraTex view inputs (adapters/flux_views.py): for the Flux
    families that read them auto skips every cfg row, whose split would cut a
    sample's views apart, and refuses where data parallelism or ring would
    remain.
    """
    if views:
        from .adapters.flux_views import VIEW_FAMILIES

        views = family in VIEW_FAMILIES
    if world <= 1:
        topo = Topology(world=max(world, 1))
        return AutoDecision(topo, False, "auto: single; world size 1", _FALLBACK_RULE)

    chosen: AutoRule | None = None
    skipped_cfg: AutoRule | None = None
    skipped_views: AutoRule | None = None
    unpadded: AutoRule | None = None  # a cfg row the Worker could not pad this pair on
    untiled: str | None = None  # why a lift could not keep this pair on its cfg row
    for rule in AUTO_TABLE:
        if rule.family != family:
            continue
        if rule.quants and quant_kind not in rule.quants:
            continue
        if not (rule.mp_min <= megapixels < rule.mp_max):
            continue
        if world < rule.world_min:
            continue
        if (rule.topology.get("cfg", 1) != 1 and cfg_value is not None
                and abs(cfg_value - 1.0) < 1e-6 and not keeps_uncond):
            continue  # cfg-parallel has no uncond pass to parallelize at cfg 1.0
        if rule.topology.get("cfg", 1) != 1 and views:
            skipped_views = rule
            continue
        if (rule.topology.get("cfg", 1) != 1 and cfg_refused and not sequence_refused
                and world % rule.topology["cfg"] == 0):  # an odd world runs it as pure ring
            unpadded = rule
            continue
        if rule.topology.get("cfg", 1) != 1 and not cfg_row_is_eligible(
                rule, quant_kind, variant, pair_differs or sequence_refused, pair_kind):
            skipped_cfg = rule
            continue
        spare = cfg_row_strands(rule, world, batch_size) if rule.topology.get("cfg", 1) != 1 else 0
        if (spare and not pair_differs and not sequence_refused
                and getattr(cfg_evidence_for(rule), "pairs", None) == "unequal"):
            # Only the kind kept this equal pair here, and auto would refuse
            # the row for its spare ranks, so the pair falls back as the scope
            # sends it. A pair the sequence forward refuses has no route there
            # either, so it stays and meets the refusal, which says so.
            skipped_cfg = rule
            untiled = _stranded_clause(rule, world, batch_size, spare)
            continue
        chosen = rule
        break
    note = None
    if chosen is None:
        chosen = _FALLBACK_RULE
        # Detect whether CFG-1 alone excluded an otherwise matching row. A
        # sampler that keeps the uncond pass excluded none that way.
        cfg_skipped = not keeps_uncond and any(
            rule.family == family
            and (not rule.quants or quant_kind in rule.quants)
            and rule.mp_min <= megapixels < rule.mp_max
            and world >= rule.world_min
            and rule.topology.get("cfg", 1) != 1
            for rule in AUTO_TABLE
        )
        if skipped_views is not None:
            note = (f"cfg2 table row {skipped_views.row} would split the batch that holds each "
                    "UltraTex sample's views; uly2 is the proven topology for view conditioning")
        elif unpadded is not None:
            note = f"{_unpadded_clause(unpadded)}; uly2 is the conservative supported fallback"
        elif untiled is not None:
            note = f"{untiled}; uly2 is the conservative supported fallback"
        elif skipped_cfg is not None:
            record = cfg_evidence_for(skipped_cfg)
            if record is None:
                detail = "has no exact-row evidence record"
            elif variant is not None and variant in record.excludes:
                detail = f"was measured on this {variant} checkpoint and does not grant it"
            elif record.quants and quant_kind not in record.quants:
                detail = f"has no passing {quant_kind} result"
            elif record.scopes_pairs(pair_kind or quant_kind) and not pair_differs:
                # The clause the Ulysses-row branch below appends, word for word.
                detail = ("was measured on prompt pairs whose text rows differ, and this "
                          "pair's rows are equal or unread")
            else:
                detail = "has no passing in-band speed-and-fidelity result"
            note = (f"cfg2 table row {skipped_cfg.row} {detail}; uly2 is the "
                    "conservative supported fallback")
        elif cfg_skipped:
            note = f"{family} at cfg 1.0 skips cfg-parallel rows; uly2 is the USP default"
        elif any(rule.family == family for rule in AUTO_TABLE):
            # Known family with no matching quant, resolution, or world row.
            note = (f"no {family} table row matches this quant/megapixels/world shape; "
                    f"uly2 is the conservative default")
        elif family == "unknown":
            # No signature matched, so every family-keyed preflight fails its
            # equality test and stays disarmed. The note says so rather than
            # leave it to the fallback row's generic text.
            note = ("no signature matched this checkpoint header, so no table row "
                    "and no family preflight applies; uly2 is the conservative "
                    "default. Name the architecture in the Init node's "
                    "family_adapter widget to restore both (docs/MODELS.md)")
        else:
            # Any other family with no AUTO_TABLE row lands here, such as
            # mage_flow or qwen_image21, and so does any unregistered name. The
            # note names the family: the "unknown" note says no family preflight
            # applies, but a registered family still arms its preflights.
            note = (f"family {family!r} has no auto table row, so the generic "
                    "fallback applies; uly2 is the conservative default")
    if note is None and skipped_views is not None:
        note = (f"{chosen.note}; cfg2 table row {skipped_views.row} would split the batch "
                "that holds each UltraTex sample's views")
    if note is None:
        note = chosen.note if unpadded is None else f"{chosen.note}; {_unpadded_clause(unpadded)}"
        excluded = cfg_evidence_for(skipped_cfg) if skipped_cfg is not None else None
        if untiled is not None:
            note = f"{note}; {untiled}"
        elif excluded is not None and variant in excluded.excludes:
            note = (f"{note}; cfg2 table row {excluded.row} was measured on this "
                    f"{variant} checkpoint and does not grant it")
        elif excluded is not None and excluded.permits(skipped_cfg, quant_kind, variant, True,
                                                       pair_kind):
            # Only the pair kept the row: say so, as the variant clause does.
            note = (f"{note}; cfg2 table row {excluded.row} was measured on prompt pairs "
                    "whose text rows differ, and this pair's rows are equal or unread")
        held = cfg_evidence_for(chosen) if chosen.topology.get("cfg", 1) != 1 else None
        if (held is not None and sequence_refused and not pair_differs
                and held.scopes_pairs(pair_kind or quant_kind)
                and world % chosen.topology["cfg"] == 0):  # an odd world runs pure ring
            note = (f"{note}; this pair's rows are equal or unread, but the family's "
                    "sequence-parallel forward refuses what the pair carries, so it keeps cfg2")

    topo_kwargs = dict(chosen.topology)
    if not fits_resident:
        topo_kwargs["fsdp"] = True
    topo = Topology(world=world, **topo_kwargs)  # type: ignore[arg-type]

    if world % topo.model_parallel != 0:
        # Odd worlds cannot tile degree-2 rows. Pure Ring avoids head constraints
        # and keeps data parallel at one for batch-1 renders.
        topo = Topology(world=world, ring=world, fsdp=topo.fsdp)
        note = f"{note}; world {world} does not tile the row's degrees; pure ring{world}"

    topo = topo.with_derived_dp()
    if _strands_ranks(topo, batch_size):
        # Fold unusable DP ranks into sequence parallelism. Prefer Ulysses when
        # every head count tiles the validated target because Ring cannot exclude
        # divisibility pads; otherwise Ring is the head-count-free fallback.
        target_uly = topo.ulysses * topo.dp
        heads = VALIDATED_ULYSSES_FOLDS.get(family, {}).get(target_uly, ())
        # Grow only a pure-Ulysses row. Folding a CFG row would create an
        # unvalidated Ulysses-plus-CFG composite.
        if (topo.ring == 1 and topo.cfg == 1 and heads
                and all(h % target_uly == 0 for h in heads)):
            topo = replace(topo, ulysses=target_uly, dp=1)
            note = (f"{note}; batch {batch_size} cannot split dp; folded into "
                    f"ulysses{target_uly} (heads tile; keeps exact pad exclusion)")
            standing = VALIDATED_ULYSSES_FOLD_NOTES.get((family, target_uly))
            if standing:
                note = f"{note}; {standing}"
        elif topo.cfg > 1:
            # A ring fold fails the same way a Ulysses fold does: either builds
            # a cfg-plus-sequence composite no row names, so auto refuses rather
            # than resolve a shape nothing measured. World 2 never reaches
            # this: a cfg2 row leaves no spare rank there.
            from .adapters.base import UnsupportedModelError

            choices = "" if sequence_refused else ", ".join(_presets_tiling(world))
            if sequence_refused:  # every preset that tiles the world splits the sequence
                clause = (f"render at world 2 or on one GPU: every preset that tiles world "
                          f"{world} splits the sequence, and {family}'s sharded forward "
                          "refuses what this pair carries")
            elif choices:
                clause = f"pick an explicit preset that tiles world {world}: {choices}"
            else:
                clause = (f"no shipped preset tiles world {world} exactly, so render this "
                          "at a world size one of them tiles")
            # DESIGN 5.9: a waiver is an expert choice about a typed topology,
            # so this auto refusal is class K with no guard.
            owned = (
                "That list names what tiles the world, not what auto would "
                "grant: a typed preset is the operator's choice, and one of "
                "them can be the composite auto just declined to derive. "
                if choices else "")
            raise UnsupportedModelError(refusal(
                RefusalClass.KNOWN_WRONG,
                f"auto matched table row {chosen.row} for {family}, which is "
                f"cfg{topo.cfg}, and batch {batch_size} cannot split the "
                f"{topo.dp} data-parallel rank(s) world {world} leaves over. "
                "Folding them into ulysses or ring would build a "
                "cfg-plus-sequence topology no auto table row names and no "
                f"fidelity matrix has measured. Either {clause}, or send a "
                f"batch size that is a multiple of {topo.dp}. {owned}There is "
                "no waiver for this refusal: auto resolves measured rows only.",
            ))
        else:
            topo = replace(topo, ring=topo.ring * topo.dp, dp=1)
            note = f"{note}; batch {batch_size} cannot split dp; folded into ring{topo.ring}"
    if views:
        from .adapters.flux_views import refuse_auto_views

        refuse_auto_views(family, topo, world)
    topo.validate()

    reason = (
        f"auto: {topo.describe()}; {family} {quant_kind or 'bf16'} at {megapixels:.2f} MP, "
        f"world {world}, table row {chosen.row} ({note})"
    )
    if topo.cfg > 1:
        if keeps_uncond and cfg_value is not None and abs(cfg_value - 1.0) < 1e-6:
            reason = f"{reason}; the cfg++ sampler keeps the uncond pass at cfg 1.0"
        # The row picked cfg-parallel, so the line names the evidence record
        # that admitted it and that record's scope.
        record = cfg_evidence_for(chosen)
        if record is not None:
            reason = f"{reason}; {record.clause()}"
    log.info(reason)
    return AutoDecision(topo, chosen.sage, reason, chosen, skipped_cfg)
