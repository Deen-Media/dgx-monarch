"""Topology dataclass + auto-mode table behavior."""
import hashlib
import itertools

import pytest

from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.topology import (
    AUTO_TABLE,
    PRESETS,
    Topology,
    choose_auto_topology,
    topology_from_preset,
)


def test_validate_divisibility():
    Topology(ulysses=2, world=2).validate()
    Topology(ulysses=2, world=4).with_derived_dp().validate()
    with pytest.raises(ValueError):
        Topology(ulysses=3, world=4).validate()
    with pytest.raises(ValueError):
        Topology(ulysses=0, world=2).validate()


def test_validate_rejects_undersubscribed_dp():
    # world != dp*ulysses*ring*cfg would only fail later in an xfuser assert.
    with pytest.raises(ValueError):
        Topology(ulysses=2, world=4).validate()


def test_derived_dp():
    topo = Topology(ulysses=2, world=4).with_derived_dp()
    assert topo.dp == 2
    assert topo.model_parallel == 2


def test_describe():
    assert Topology(world=1).describe() == "single"
    assert Topology(ulysses=2, cfg=2, world=4).describe() == "uly2+cfg2"


def test_presets_all_valid_at_world_8():
    for name in PRESETS:
        if name == "ring2+fsdp":
            continue  # refuses by design since 2026-08-27, pinned below
        topo = topology_from_preset(name, 8)
        topo.validate()


def test_ring_fsdp_refuses_typed():
    """A ring render after a reload differed from the one before it (measured
    2026-08-27: NRMS 0.004436 on flux1 bf16 with uly2 exact). The pair was not
    measured again, so the topology still refuses it before any load, and the
    refusal says that and no more."""
    from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag

    with pytest.raises(ValueError) as raised:
        topology_from_preset("ring2+fsdp", world=2)
    tag = parse_leading_refusal_tag(str(raised.value))
    assert tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG
    # Guard-less on purpose: registering a guard needs a frozen-vocabulary
    # kind, a new kind burns the current protocol number and must ship the
    # next one, and no waiver is designed.
    assert tag.guard is None
    assert "uly2+fsdp" in str(raised.value) and "NRMS 0.004436" in str(raised.value)
    assert "was not measured again" in str(raised.value) and "never" not in str(raised.value)


def test_auto_rejects_unresolved():
    with pytest.raises(ValueError):
        topology_from_preset("auto", 2)


# Rules seeded from the benchmarks in docs/DESIGN.md Appendix A.

def test_krea2_crossover():
    low = choose_auto_topology("krea2", "fp8", 1.0, 2, cfg_value=4.0)
    assert low.topology.cfg == 1 and low.topology.ulysses == 2
    high = choose_auto_topology("krea2", "fp8", 2.4, 2, cfg_value=4.0)
    assert high.topology.ulysses == 2 and high.topology.cfg == 1


def test_cfg_parallel_skipped_at_cfg_one():
    # cfg2 has no uncond pass to parallelize at cfg == 1.0.
    decision = choose_auto_topology("krea2", "fp8", 1.0, 2, cfg_value=1.0)
    assert decision.topology.cfg == 1
    assert decision.topology.sequence_parallel == 2


def test_a_cfg_pp_sampler_keeps_the_cfg_row_at_cfg_one():
    """The Krea2 template runs CFG 1 under euler_cfg_pp, which keeps the
    uncond pass, so row 15 stays eligible there; without the flag the same
    render keeps the uly2 row the CFG-1 skip leaves it."""
    kept = choose_auto_topology("krea2", "fp8", 1.5, 2, cfg_value=1.0, keeps_uncond=True)
    assert kept.topology.describe() == "cfg2" and kept.rule.row == 15
    assert "table row 15" in kept.reason
    assert "cfg++ sampler keeps the uncond pass" in kept.reason
    dropped = choose_auto_topology("krea2", "fp8", 1.5, 2, cfg_value=1.0)
    assert dropped.topology.describe() == "uly2" and dropped.rule.row == 11
    assert "cfg++" not in dropped.reason
    chroma = choose_auto_topology("chroma", "bf16", 1.05, 2, cfg_value=1.0, keeps_uncond=True,
                                  pair_differs=True)
    assert chroma.topology.cfg == 2 and chroma.rule.row == 20


def test_the_cfg_one_note_still_fires_for_a_plain_sampler():
    """Chroma at 1.05 MP has only cfg row 20, so a plain CFG-1 render matches
    nothing and the note names the skip; a cfg++ render takes the row."""
    plain = choose_auto_topology("chroma", "bf16", 1.05, 2, cfg_value=1.0)
    assert plain.topology.describe() == "uly2" and plain.rule.row == 99
    assert "chroma at cfg 1.0 skips cfg-parallel rows" in plain.reason
    kept = choose_auto_topology("chroma", "bf16", 1.05, 2, cfg_value=1.0, keeps_uncond=True,
                                  pair_differs=True)
    assert "skips cfg-parallel rows" not in kept.reason


# Every KSampler.SAMPLERS name at ComfyUI e8665ca8 that names cfg++; the seam
# canary checks the live list and that each one sets disable_cfg1_optimization.
_CFG_PP_SAMPLERS = (
    "euler_cfg_pp", "euler_ancestral_cfg_pp", "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_2m_cfg_pp", "res_multistep_cfg_pp", "res_multistep_ancestral_cfg_pp",
    "gradient_estimation_cfg_pp")


@pytest.mark.parametrize("name", _CFG_PP_SAMPLERS)
def test_every_cfg_pp_sampler_keeps_the_uncond_pass(name):
    from dgx_monarch.topology import sampler_keeps_uncond_at_cfg1

    assert sampler_keeps_uncond_at_cfg1(name)


@pytest.mark.parametrize("name", [
    "euler", "euler_ancestral", "dpmpp_2m", "res_multistep", "gradient_estimation",
    # A cfg++-style history sampler that never sets disable_cfg1_optimization,
    # so comfy drops its uncond pass at CFG 1.
    "cfgpp_ud10_ab", "", None, 3])
def test_a_plain_or_unknown_sampler_drops_it(name):
    from dgx_monarch.topology import sampler_keeps_uncond_at_cfg1

    assert not sampler_keeps_uncond_at_cfg1(name)


@pytest.mark.parametrize("megapixels", [1.2, 1.5, 1.76])
def test_qwen_image_fp8_band_takes_row_68(megapixels):
    # For a pair whose text rows differ (2026-11-24); an equal pair takes row 71.
    decision = choose_auto_topology("qwen_image", "fp8", megapixels, 2, cfg_value=4.0,
                                    pair_differs=True)
    assert decision.rule.row == 68 and decision.topology.describe() == "cfg2"
    assert decision.sage is False
    equal = choose_auto_topology("qwen_image", "fp8", megapixels, 2, cfg_value=4.0)
    assert equal.rule.row == 71 and equal.topology.describe() == "uly2"
    assert equal.skipped_cfg is not None and equal.skipped_cfg.row == 68


def test_sage_gate_fp8_only_high_res():
    fp8_high = choose_auto_topology("krea2", "fp8", 2.4, 2, cfg_value=4.0)
    assert fp8_high.sage is True
    bf16_high = choose_auto_topology("krea2", "bf16", 2.4, 2, cfg_value=4.0)
    assert bf16_high.sage is False
    fp8_low = choose_auto_topology("krea2", "fp8", 1.0, 2, cfg_value=4.0)
    assert fp8_low.sage is False


@pytest.mark.parametrize("megapixels", [1.77, 2.4, 8.0])
def test_qwen_image_fp8_auto_keeps_the_declared_kernel(megapixels):
    """In the 2026-09 campaign SAGE at Ulysses read 1-step NRMS 0.162 on the
    shipped graph (docs/VALIDATION.md, "Qwen-Image automatic kernel choice"),
    over the 0.10 floor, while TORCH_FLASH read 0.082. Row 71 keeps uly2 and
    leaves the Init node's kernel in place. Below 1.77 MP row 68 takes cfg2."""
    decision = choose_auto_topology(
        "qwen_image", "fp8", megapixels, 2, cfg_value=4.0)
    assert decision.rule.row == 71
    assert decision.topology.ulysses == 2 and decision.topology.cfg == 1
    assert decision.sage is False
    assert "table row 71" in decision.reason
    assert "f43477b46788" in decision.reason


@pytest.mark.parametrize("quant", ["fp8", "bf16"])
def test_ideogram_auto_uses_ulysses_never_cfg(quant):
    for mp in (0.5, 1.0, 2.4):
        decision = choose_auto_topology("ideogram4", quant, mp, 2, cfg_value=4.0)
        assert decision.topology.ulysses == 2
        assert decision.topology.ring == 1
        assert decision.topology.cfg == 1
        assert "NRMS 0.000" in decision.reason
        assert "tested fp8 pair only" in decision.reason


def test_zimage_cfg_auto_reason_matches_asymmetric_trim_contract():
    decision = choose_auto_topology("zimage", "bf16", 1.0, 2, cfg_value=4.0)
    assert decision.topology.cfg == 1 and decision.topology.sequence_parallel == 2
    assert "no zimage table row matches" in decision.reason


def test_zimage_ulysses_auto_reason_records_hardware_result():
    decision = choose_auto_topology("zimage", "bf16", 2.4, 2, cfg_value=4.0)
    assert decision.topology.ulysses == 2 and decision.topology.cfg == 1
    assert "NRMS 0.000" in decision.reason
    assert "pending benchmark" not in decision.reason


def test_lens_bf16_auto_reason_records_repaired_hardware_result():
    decision = choose_auto_topology("lens", "bf16", 2.4, 2, cfg_value=4.0)
    assert decision.topology.ulysses == 2 and decision.topology.cfg == 1
    assert "NRMS 0.060-0.061" in decision.reason
    assert "2026-10-06 bf16 uly2 bit-identical" in decision.reason
    assert "re-gate pending" not in decision.reason


@pytest.mark.parametrize(
    ("family", "quant", "megapixels", "evidence"),
    [
        ("flux", "bf16", 2.4, "2026-10-06 standard Flux 1 Dev uly2 bit-identical"),
        ("longcat", "bf16", 1.0, "NRMS 0.009"),
        ("longcat", "bf16", 2.4, "2026-10-06 LongCat BF16 uly2 bit-identical"),
        ("boogu", "fp8", 2.4, "2026-10-06 fp8 uly2 bit-identical"),
        ("qwen_image", "fp8", 2.4, "2026-10-06 base 2512 FP8 uly2 bit-identical"),
        ("krea2", "fp8", 2.4, "2026-10-06 Turbo fp8 uly2 on TORCH_FLASH bit-identical"),
        ("krea2", "bf16", 2.4, "2026-10-06 RAW BF16 and INT8 uly2 bit-identical"),
        ("ideogram4", "fp8", 2.4, "2026-10-06 fp8 conditional model uly2 at CFG 1 bit-identical"),
        ("hunyuan", "fp8", 2.4, "2026-10-06 Image 2.1 FP8 and Video 1.5 FP16 uly2 bit-identical"),
        ("ernie", "bf16", 2.4, "2026-10-06 BF16 uly2 bit-identical"),
    ],
)
def test_recent_hardware_auto_reasons_are_not_stale(
    family, quant, megapixels, evidence
):
    decision = choose_auto_topology(family, quant, megapixels, 2, cfg_value=4.0)
    assert evidence in decision.reason
    assert "pending" not in decision.reason


def test_video_families_usp():
    for family in ("ltx", "wan"):
        decision = choose_auto_topology(family, "fp8", 0.8, 2, cfg_value=4.0)
        assert decision.topology.sequence_parallel == 2


@pytest.mark.parametrize(
    ("family", "evidence"),
    [
        ("hunyuan", "HW-vouched for Image 2.1, refiner, and Video 1.5"),
        ("kandinsky5", "HW-vouched for Image and Video Lite"),
    ],
)
def test_hw_promoted_family_auto_reasons_are_not_stale(family, evidence):
    decision = choose_auto_topology(family, "fp8", 1.0, 2, cfg_value=4.0)
    assert decision.topology.ulysses == 2
    assert "unbenchmarked" not in decision.reason
    assert evidence in decision.reason


@pytest.mark.parametrize("quant", ["bf16", "fp16"])
def test_fsdp_only_for_capacity(quant):
    fits = choose_auto_topology("wan", quant, 1.0, 2, cfg_value=4.0, fits_resident=True)
    assert fits.topology.fsdp is False
    capacity = choose_auto_topology("wan", quant, 1.0, 2, cfg_value=4.0, fits_resident=False)
    assert capacity.topology.fsdp is True


def test_world_one_is_single():
    decision = choose_auto_topology("krea2", "fp8", 1.0, 1, cfg_value=4.0)
    assert decision.topology.describe() == "single"


def test_auto_batch_one_never_derives_dp():
    # Batch-1 renders are the default; spare ranks fold into ring, not dp.
    for world in (2, 4, 8):
        decision = choose_auto_topology("krea2", "fp8", 2.4, world, cfg_value=4.0, batch_size=1)
        assert decision.topology.dp == 1, f"world {world} derived dp"
        decision.topology.validate()


def test_auto_divisible_batch_keeps_dp():
    decision = choose_auto_topology("krea2", "fp8", 2.4, 4, cfg_value=4.0, batch_size=2)
    assert decision.topology.dp == 2


def test_auto_odd_world_falls_back_to_ring():
    decision = choose_auto_topology("krea2", "fp8", 2.4, 3, cfg_value=4.0, batch_size=1)
    assert decision.topology.ring == 3
    assert decision.topology.dp == 1
    decision.topology.validate()


def test_auto_cfg_one_reason_names_the_family():
    decision = choose_auto_topology("krea2", "fp8", 1.0, 2, cfg_value=1.0)
    assert "unknown family" not in decision.reason
    assert "krea2" in decision.reason
    assert decision.topology.ulysses == 2


def test_auto_no_matching_row_reason_does_not_blame_cfg_when_cfg_is_not_the_cause():
    # A negative megapixels value matches no krea2 row (mp_min <= megapixels
    # fails for every row), and the cfg == 1.0 guard excludes none, so the
    # reason must not blame cfg 1.0.
    decision = choose_auto_topology("krea2", "bf16", -1.0, 2, cfg_value=None)
    assert "unknown family" not in decision.reason
    assert "cfg 1.0" not in decision.reason
    assert "krea2" in decision.reason
    assert "no krea2 table row matches" in decision.reason
    assert decision.topology.ulysses == 2  # still the safe uly2 fallback


def test_auto_int8_never_selects_sage():
    decision = choose_auto_topology("krea2", "int8", 2.4, 2, cfg_value=4.0)
    assert decision.sage is False
    chroma = choose_auto_topology("chroma", "int8", 2.4, 2, cfg_value=4.0)
    assert chroma.sage is False


def test_every_rule_reason_carries_row_number():
    decision = choose_auto_topology("chroma", "bf16", 0.5, 2, cfg_value=4.0)
    assert "table row 20" in decision.reason


def test_pixeldit_auto_routes_to_validated_uly2_on_even_batch():
    decision = choose_auto_topology("pixeldit_comfy", "bf16", 4.0, 2, cfg_value=1.0, batch_size=2)
    assert decision.topology.dp == 1
    assert decision.topology.ulysses == 2
    assert decision.topology.cfg == 1
    assert "table row 31" in decision.reason
    assert "NRMS 0.000" in decision.reason


def test_pixeldit_auto_routes_to_validated_uly2_on_batch_one():
    decision = choose_auto_topology(
        "pixeldit_comfy", "bf16", 4.0, 2, cfg_value=1.0, batch_size=1
    )
    assert decision.topology.ulysses == 2
    assert decision.topology.dp == 1


def test_pixeldit_auto_uses_generic_ring_fallback_on_odd_world():
    decision = choose_auto_topology(
        "pixeldit_comfy", "bf16", 4.0, 3, cfg_value=1.0, batch_size=1
    )
    assert decision.topology.ring == 3
    assert decision.topology.dp == 1


@pytest.mark.parametrize("quant", ["bf16", "fp8", "fp16", "int8"])
@pytest.mark.parametrize("megapixels", [0.1, 0.26, 1.03, 4.0, 12.0])
@pytest.mark.parametrize("cfg_value", [None, 1.0, 4.0])
def test_minimax_h3_auto_is_uly2_everywhere(quant, megapixels, cfg_value):
    """Row 53 is one full-range, quant-agnostic row: no measurement splits H3
    by megapixels. Every world-2 resolution must land on plain uly2 whatever
    the quant, the area, or the CFG scale.
    """
    decision = choose_auto_topology(
        "minimax_h3", quant, megapixels, 2, cfg_value=cfg_value)
    assert decision.topology.ulysses == 2
    assert decision.topology.ring == 1
    assert decision.topology.cfg == 1
    assert decision.topology.dp == 1
    assert decision.sage is False
    assert "table row 53" in decision.reason
    decision.topology.validate()


@pytest.mark.parametrize("world", [2, 3, 4, 8])
def test_minimax_h3_auto_never_emits_cfg_or_dp(world):
    """The DiT caps batch at 1 and the AV latent is a packed NestedTensor, so
    cfg-parallel and data-parallel both typed-refuse for this family. Auto
    must resolve batch 1 on every world without folding spare ranks into dp,
    and there is no cfg row to select.
    """
    decision = choose_auto_topology(
        "minimax_h3", "bf16", 1.0, world, cfg_value=4.0, batch_size=1)
    assert decision.topology.cfg == 1
    assert decision.topology.dp == 1
    assert decision.topology.sequence_parallel == world
    decision.topology.validate()


def test_minimax_h3_auto_fold_takes_uly4_at_world_4_and_ring_above():
    """H3's one fold grant is degree 4 (issue #188, community runs, not
    reproduced here). World 4 batch 1 therefore folds to uly4, which drops
    pad rows exactly; world 8 has no grant and still folds into ring, where
    the driver refuses a padded packed sequence before setup
    (nodes/h3_ring_pad.py).
    """
    decision = choose_auto_topology(
        "minimax_h3", "bf16", 1.0, 4, cfg_value=4.0, batch_size=1)
    assert (decision.topology.ulysses, decision.topology.ring) == (4, 1)
    assert "folded into ulysses4" in decision.reason
    decision = choose_auto_topology(
        "minimax_h3", "bf16", 1.0, 8, cfg_value=4.0, batch_size=1)
    assert (decision.topology.ulysses, decision.topology.ring) == (2, 4)
    assert "folded into ring4" in decision.reason


def test_minimax_h3_auto_reason_carries_the_refusal_provenance():
    decision = choose_auto_topology("minimax_h3", "bf16", 1.0, 2, cfg_value=4.0)
    assert "packed video+audio single sequence" in decision.reason
    assert "typed-refuse on the driver" in decision.reason


def test_rules_are_well_formed():
    rows = [r.row for r in AUTO_TABLE]
    assert len(rows) == len(set(rows)), "duplicate table row ids"
    for rule in AUTO_TABLE:
        assert rule.mp_min < rule.mp_max
        assert rule.note


def test_an_unknown_family_note_names_the_miss_and_the_fix():
    """"unknown" means no signature matched, which is a renamed or absent key
    path. It is never a prefix the table failed to recognize: needles match at
    dotted boundaries wherever they fall, so an export under an unlisted
    wrapper still detects. The note must not tell the operator to look for a
    prefix."""
    decision = choose_auto_topology("unknown", "bf16", 1.0, 2)
    assert "no signature matched" in decision.reason
    assert "family_adapter" in decision.reason
    assert "prefix" not in decision.reason
    assert decision.topology.ulysses == 2


def test_a_family_without_a_table_row_says_so():
    """mage_flow, qwen_image21, flux3 and moss_image have no auto table rows and
    reach this branch. A family without a row must not borrow the unknown text,
    because a registered family still arms its preflights. The set is pinned
    so a new row-less family is a reviewed edit."""
    from dgx_monarch.adapters import SELECTABLE_FAMILIES

    tabled = {rule.family for rule in AUTO_TABLE}
    rowless = set(SELECTABLE_FAMILIES) - tabled
    assert rowless == {"mage_flow", "qwen_image21", "flux3", "moss_image"}
    for family in (*sorted(rowless), "not_a_registered_family"):
        assert family not in tabled
        decision = choose_auto_topology(family, "bf16", 1.0, 2)
        assert f"family {family!r} has no auto table row" in decision.reason
        assert "no signature matched" not in decision.reason
        assert decision.topology.ulysses == 2


def test_world_one_takes_no_note():
    decision = choose_auto_topology("unknown", "bf16", 1.0, 1)
    assert decision.reason == "auto: single; world size 1"


# Auto never resolves a cfg-plus-sequence composite.

def _auto_rows(world: int) -> list[str]:
    """Each sampled auto decision at this world, as one sortable line each.

    A pair whose text rows differ (the sampler's tag) adds a line marked
    ``|pair1``; untagged lines read as before the tag existed.
    """
    families = sorted({rule.family for rule in AUTO_TABLE} | {"unknown"})
    rows = []
    for family in families:
        for quant in ("bf16", "fp8", "int8"):
            for megapixels in (0.26, 0.79, 1.05, 1.19, 1.5, 2.4, 8.0):
                for cfg in (1.0, 3.5):
                    for batch in (1, 2):
                        for pair in (False, True):
                            decision = choose_auto_topology(
                                family, quant, megapixels, world,
                                cfg_value=cfg, batch_size=batch, pair_differs=pair)
                            rows.append(
                                f"{family}|{quant}|{megapixels}|{cfg}|{batch}="
                                f"{decision.topology.describe()}|row{decision.rule.row}"
                                f"|sage{int(decision.sage)}" + ("|pair1" if pair else ""))
    return rows


def test_two_spark_pair_auto_rows_match_the_scoped_cfg_policy():
    """The digest pins the world-2 auto decision for every family, quant,
    megapixels, cfg and batch value in the _auto_rows grid, so a policy change
    is a reviewed digest edit."""
    # 2026-11-24: an equal pair leaves cfg2 only where its fallback is bytes
    # equal, so the four untagged cfg 3.5 cells at 1.5 MP for Krea2 BF16 and
    # Qwen-Image FP8 moved to rows 12 and 71; Krea2 FP8 stays on row 15. Then
    # by the same rule the two untagged cfg 3.5 Chroma FP8 cells at 1.5 MP moved
    # from row 21's SAGE route back to row 19.
    digest = hashlib.sha256("\n".join(_auto_rows(2)).encode()).hexdigest()
    assert digest == "b4308e14e612eddcb674fe80d1e640677ac69dd0eea5ea87a04489e8a5fd60b9"


def test_auto_never_resolves_cfg_plus_sequence():
    """No world, batch or family reaches a composite the table never names.

    A pair whose halves differ, so that the cfg rows are reached at all."""
    cfg_rows = refused = 0
    for world, family, batch in itertools.product(
            (2, 3, 4, 6, 8, 16), sorted({rule.family for rule in AUTO_TABLE}), (1, 2, 3, 4)):
        for quant, megapixels in (("fp8", 1.0), ("fp8", 1.5), ("bf16", 1.0)):
            try:
                topology = choose_auto_topology(family, quant, megapixels, world, cfg_value=3.5,
                                                batch_size=batch, pair_differs=True).topology
            except UnsupportedModelError:
                refused += 1
                continue
            cfg_rows += topology.cfg > 1
            assert topology.cfg == 1 or topology.sequence_parallel == 1, (
                f"{family} {quant} {megapixels} MP world {world} batch {batch}: {topology.describe()}")
    assert cfg_rows > 40 and refused > 20, (cfg_rows, refused)


@pytest.mark.parametrize("world", [4, 8])
def test_leftover_dp_on_a_cfg_row_refuses_instead_of_folding(world: int):
    # Folding the leftover dp here would build ringN+cfg2, a composite no
    # AUTO_TABLE row names; both worlds resolved it before 2026-08-20.
    with pytest.raises(UnsupportedModelError) as excinfo:
        choose_auto_topology("chroma", "bf16", 1.0, world, cfg_value=3.5, batch_size=1,
                             pair_differs=True)
    message = str(excinfo.value)
    assert "[dgxm:K]" in message
    assert "There is no waiver for this refusal" in message
    assert f"multiple of {world // 2}" in message


def test_the_auto_refusal_names_presets_that_tile_the_world():
    with pytest.raises(UnsupportedModelError) as excinfo:
        choose_auto_topology("chroma", "bf16", 1.0, 4, cfg_value=3.5, batch_size=1, pair_differs=True)
    message = str(excinfo.value)
    for preset in ("uly4", "ring4", "uly2+cfg2"):
        assert preset in message
        assert preset in PRESETS
        assert topology_from_preset(preset, 4).dp == 1
    assert "not what auto would grant" in message


def test_the_escape_list_keeps_the_cfg_composite_and_says_who_owns_it():
    """uly2+cfg2 stays in the escape list although auto refuses that shape,
    and the message says why it can.

    Every preset that tiles world 4 is unmeasured at world 4 on a two-rank
    rig, so dropping only the composite would imply the other two carry
    evidence they do not have (docs/TROUBLESHOOTING.md #21 offers uly4 as an
    operator choice the same way). uly2+cfg2 also keeps ring at 1, as uly4
    does, where a padded Krea2 sequence gets the exact ulysses
    exclusion instead of the ring refusal in
    adapters/base.assert_ulysses_only_padding. docs/DESIGN.md section 5.9 puts
    a typed preset on the operator; auto still refuses to derive it.
    """
    with pytest.raises(UnsupportedModelError) as excinfo:
        choose_auto_topology("chroma", "bf16", 1.0, 4, cfg_value=3.5, batch_size=1, pair_differs=True)
    message = str(excinfo.value)
    assert "uly2+cfg2" in message
    assert "the operator's choice" in message
    assert "declined to derive" in message
    assert topology_from_preset("uly2+cfg2", 4).ring == 1
    assert topology_from_preset("ring4", 4).ring == 4


def test_a_divisible_batch_still_keeps_dp_on_a_cfg_row():
    decision = choose_auto_topology("chroma", "bf16", 1.0, 4, cfg_value=3.5, batch_size=2, pair_differs=True)
    assert decision.topology.describe() == "cfg2+dp2"


def test_a_non_cfg_row_still_folds_leftover_dp_into_ring():
    decision = choose_auto_topology("krea2", "fp8", 2.4, 4, cfg_value=3.5, batch_size=1)
    assert decision.topology.cfg == 1
    assert decision.topology.dp == 1
    assert decision.topology.ring == 2


# Families whose shipped files pin comfy-kitchen's attention kernels per block:
# the FLUX.3 Klein and MOSS-Image INT8 ConvRot files (docs/MODELS.md), and every
# MiniMax-H3-Image DiT file.
_PINNING_FAMILIES = ("flux3", "moss_image", "minimax_h3_image")


@pytest.mark.parametrize("family", _PINNING_FAMILIES)
@pytest.mark.parametrize("quant", ["bf16", "int8", "w4a8"])
@pytest.mark.parametrize("megapixels", [0.5, 1.0, 2.0, 4.2])
def test_auto_never_resolves_a_pinning_family_into_the_pin_guard(family, quant, megapixels):
    """On one rank a checkpoint's own pins ask nothing, so auto may give single; on
    the pair cfg2 and dp2 run the pins and refuse class K (TROUBLESHOOTING #117),
    so auto must never pick them for a family whose files pin. Today no such family
    has a cfg or dp row; a row added later for one fails here first."""
    assert not [rule.row for rule in AUTO_TABLE if rule.family == family
                and (rule.topology.get("cfg", 1) > 1 or rule.topology.get("dp", 1) > 1)]
    assert choose_auto_topology(family, quant, megapixels, 1).topology.world == 1
    for cfg_value in (1.0, 3.5):
        topology = choose_auto_topology(family, quant, megapixels, 2, cfg_value=cfg_value).topology
        assert topology.cfg == 1 and topology.dp == 1, (family, quant, megapixels, cfg_value)
        assert topology.ulysses * topology.ring > 1


def test_fits_resident_false_refuses_ring_with_fsdp_and_keeps_valid_fsdp_routes():
    from dgx_monarch.adapters.base import UnsupportedModelError
    from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

    # World 2 ring row with fits_resident=False refuses typed class K.
    ring_rule = next(r for r in AUTO_TABLE if r.topology.get("ring", 1) > 1)
    mp = (ring_rule.mp_min + min(ring_rule.mp_max, ring_rule.mp_min + 1.0)) / 2.0
    quant = next(iter(ring_rule.quants)) if ring_rule.quants else "bf16"
    with pytest.raises(UnsupportedModelError) as exc_info:
        choose_auto_topology(ring_rule.family, quant, mp, 2, fits_resident=False)
    assert parse_refusal_tag(str(exc_info.value)).refusal_class is RefusalClass.KNOWN_WRONG

    # Odd world 3 with fits_resident=False falls back to pure ring3 and refuses with class K.
    with pytest.raises(UnsupportedModelError) as exc_info:
        choose_auto_topology("krea2", "fp8", 2.4, 3, cfg_value=3.5, batch_size=1, fits_resident=False)
    assert parse_refusal_tag(str(exc_info.value)).refusal_class is RefusalClass.KNOWN_WRONG

    # World 4 batch 1 folding leftover DP into ring with fits_resident=False refuses with class K.
    with pytest.raises(UnsupportedModelError) as exc_info:
        choose_auto_topology("krea2", "fp8", 2.4, 4, cfg_value=3.5, batch_size=1, fits_resident=False)
    assert parse_refusal_tag(str(exc_info.value)).refusal_class is RefusalClass.KNOWN_WRONG

    # Valid fits_resident=False routes remain accepted.
    valid_w2 = choose_auto_topology("krea2", "fp8", 2.4, 2, cfg_value=3.5, batch_size=1, fits_resident=False)
    assert valid_w2.topology.describe() == "uly2+fsdp"
    valid_w4_b2 = choose_auto_topology("krea2", "fp8", 2.4, 4, cfg_value=3.5, batch_size=2, fits_resident=False)
    assert valid_w4_b2.topology.describe() == "uly2+dp2+fsdp"
    valid_h3_w4 = choose_auto_topology("minimax_h3", "bf16", 1.0, 4, cfg_value=4.0, batch_size=1, fits_resident=False)
    assert valid_h3_w4.topology.describe() == "uly4+fsdp"


def test_topology_from_preset_logs_note_only_when_derived_dp_differs(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="dgx_monarch.topology"):
        for preset, world, expected_dp in (
            ("single", 2, 2),
            ("dp2", 4, 4),
            ("dp2", 1, 1),
            ("dp2+fsdp", 1, 1),
        ):
            caplog.clear()
            topo = topology_from_preset(preset, world)
            assert topo.dp == expected_dp
            assert any("derived dp=" in rec.getMessage() for rec in caplog.records)

        for preset, world in (("dp2", 2), ("dp2+fsdp", 2), ("uly2", 2), ("single", 1)):
            caplog.clear()
            topology_from_preset(preset, world)
            assert not any("derived dp=" in rec.getMessage() for rec in caplog.records)
