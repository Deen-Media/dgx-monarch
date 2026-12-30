"""comfy-kitchen's spark kernel as a per-module pin (ComfyUI 834c9a9f, 0.48.0).

ComfyUI binds spark through Sol's function with ``spark_topk_ratio``, the
share of key blocks it keeps, so the pack names it by that keyword and records
the share it reads at the pin. No waiver covers it yet: spark has no card, risk
framing, rank agreement, stamp or use evidence (``attention_pins.UNWAIVABLE_KERNELS``).
Canary seam 39 holds the binding and the reading against the real tree.
"""
from __future__ import annotations

import functools
import sys
import types
from pathlib import Path

import pytest
import torch

from attention_pin_helpers import Attention, Block, attention_comfy_kitchen_sol, make_patcher, sol, spark
from dgx_monarch import accuracy_waiver, attention_pins, consent_descriptor
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag

SOL_KIND = "waive-known-wrong:sol-attn"
SPARK = attention_pins.SPARK
PATH = "diffusion_model.blocks.0.self_attn.comfy_attention"


@pytest.fixture(autouse=True)
def _clean_waiver_scope():
    accuracy_waiver.clear()
    yield
    accuracy_waiver.clear()


def _worker(**topology):
    full = {"ulysses": 1, "ring": 1, "cfg": 1, "dp": 1, "fsdp": False, **topology}
    return types.SimpleNamespace(topology=full)


def _loaded(*modules):
    patcher = make_patcher([Block(module) for module in modules])
    attention_pins.scan_loaded(patcher)
    return patcher


def test_a_bound_spark_pin_reads_as_spark_with_the_share_bound_at_the_pin():
    assert attention_pins.block_pin(spark(30)) == attention_pins.BlockPin(SPARK, bound=True, keep=30.0)
    assert attention_pins.block_pin(spark(30)).label == "comfy_kitchen_spark keep=30%"
    # The binding's value is what runs, whatever the config says beside it.
    module = Attention({"attention": SPARK, "keep_percent": 30},
                       functools.partial(attention_comfy_kitchen_sol, spark_topk_ratio=0.125))
    assert attention_pins.block_pin(module).label == "comfy_kitchen_spark keep=12.5%"
    # Sol bound with tau is still Sol.
    assert attention_pins.block_pin(sol(0.7)).label == "comfy_kitchen_sol tau=0.7"


@pytest.mark.parametrize("keep", [7, 14, 28, 29, 55, 58])
def test_a_bound_share_that_drifts_in_binary_reads_back_as_written(keep):
    # ComfyUI binds keep / 100, and 0.07 * 100 is 7.000000000000001.
    assert (keep / 100) * 100 != keep
    bound, written = attention_pins.block_pin(spark(keep)), attention_pins.block_pin(spark(keep, bound=False))
    assert bound == attention_pins.BlockPin(SPARK, bound=True, keep=float(keep))
    assert bound.keep == written.keep == keep
    assert bound.label == written.label == f"comfy_kitchen_spark keep={keep}%"


def test_an_unbound_spark_pin_reads_the_share_comfyui_would_bind():
    assert attention_pins.block_pin(spark(12.5, bound=False)) == attention_pins.BlockPin(
        SPARK, bound=False, keep=12.5)
    # ComfyUI binds 20 when the config leaves the share out.
    assert attention_pins.block_pin(Attention({"attention": SPARK})).keep == 20.0
    summary = attention_pins.summarize([_loaded(spark(), spark(), sol())], sequence_parallel=False)
    assert summary.kernels == {"comfy_kitchen_spark keep=30%": 2, "comfy_kitchen_sol tau=0.7": 1}
    assert attention_pins.describe(attention_pins.merge([{attention_pins.RESULT_KEY: summary.public()}])) == (
        "pinned: comfy_kitchen_sol tau=0.7 x 1 module, comfy_kitchen_spark keep=30% x 2 modules, kept")


def test_a_comfyui_that_predates_spark_ignores_it_and_so_does_the_reader(monkeypatch):
    """ComfyUI 0.45 to 0.47 log an unknown method and try the next entry."""
    old = types.ModuleType("comfy_045_attention")

    def attention_comfy_kitchen_sol(q, k, v, heads, *, tau=1.0, **kwargs):  # no spark keyword
        raise AssertionError("not run")

    class ComfyAttention(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config, self.function = config, None

    ComfyAttention.__module__ = old.__name__
    old.attention_comfy_kitchen_sol = attention_comfy_kitchen_sol
    monkeypatch.setitem(sys.modules, old.__name__, old)
    assert attention_pins.block_pin(ComfyAttention({"attention": SPARK})) is None
    listed = ComfyAttention([{"attention": SPARK}, {"attention": "comfy_kitchen_sol", "tau": 0.6}])
    assert attention_pins.block_pin(listed) == attention_pins.BlockPin(
        "comfy_kitchen_sol", 0.6, bound=False)
    # A config read from a header names no tree, and reads as the newest ComfyUI.
    header = types.SimpleNamespace(config={"attention": SPARK, "keep_percent": 40})
    assert attention_pins.block_pin(header).label == "comfy_kitchen_spark keep=40%"


def _refused(summary, topology, **kwargs) -> str:
    with pytest.raises(UnsupportedModelError) as caught:
        attention_pins.assert_waived(summary, topology, **kwargs)
    return str(caught.value)


@pytest.mark.parametrize("topology,label", [({"cfg": 2}, "cfg2"), ({"dp": 2}, "dp2"),
                                            ({"cfg": 2, "fsdp": True}, "cfg2+fsdp")])
def test_a_spark_pin_that_would_run_refuses_with_no_card_even_under_a_granted_waiver(
        topology, label):
    accuracy_waiver.activate(None)
    accuracy_waiver._scope().grants[SOL_KIND] = {
        "id": "f" * 32, "kind": SOL_KIND, "consent_source": "panel",
        "kernel": "pin:comfy_kitchen_sol:tau=0.7"}
    accuracy_waiver.bind_model("pinned.safetensors", {}, [], topology, 2, dispatch=True)
    summary = attention_pins.render_summary(_worker(**topology), [_loaded(spark(), sol())])
    message = _refused(summary, topology)
    tag = parse_leading_refusal_tag(message)
    assert tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG
    assert tag.guard is None and not tag.waivable
    assert consent_descriptor.parse(message) is None  # no card
    assert "comfy_kitchen_spark keep=30% on 1 attention module" in message
    assert f"Topology {label} runs no sequence parallelism" in message
    assert "This refusal cannot be waived yet, so no card is offered" in message
    # Both ways out: sequence parallelism drops the pin, and one GPU runs the checkpoint's own.
    assert "Pick a sequence-parallel topology such as uly2, where dgx-monarch drops the pin" in message
    assert ("or render on one GPU with no LoRA that sets a pin, where the checkpoint's own pins "
            "run as stock runs them.") in message
    # The Sol grant was never read: no stamp, no ledger row.
    assert accuracy_waiver.stamps() == []
    # Without spark the same grant lets Sol run, as before.
    attention_pins.assert_waived(
        attention_pins.render_summary(_worker(**topology), [_loaded(sol())]), topology)


def test_where_nothing_runs_the_spark_pin_nothing_refuses():
    patcher = _loaded(spark())
    # Sequence parallelism drops it.
    attention_pins.assert_waived(attention_pins.render_summary(_worker(ulysses=2), [patcher]),
                                 {"ulysses": 2})
    # On one GPU the checkpoint's own pin runs as stock runs it.
    alone = attention_pins.render_summary(_worker(), [patcher])
    assert alone.checkpoint_only
    attention_pins.assert_waived(alone, {}, alone=True)


def test_on_one_gpu_a_lora_that_sets_a_spark_pin_refuses_with_no_card():
    patcher = _loaded(sol())
    patcher.object_patches[PATH] = spark()
    summary = attention_pins.render_summary(_worker(), [patcher])
    message = _refused(summary, {}, alone=True)
    assert "this stack's LoRA changes the checkpoint's pins" in message
    assert consent_descriptor.parse(message) is None


def test_a_live_spark_module_whose_share_differs_from_the_scan_counts_as_a_lora_pin():
    patcher = _loaded(spark(30))
    patcher.model.diffusion_model.blocks[0].self_attn.comfy_attention = spark(20)
    assert not attention_pins.render_summary(_worker(), [patcher]).checkpoint_only


@pytest.mark.parametrize("entry,fails", [
    ({"attention": SPARK}, False), ({"attention": SPARK, "keep_percent": 99.5}, False),
    ({"attention": SPARK, "keep_percent": 0}, True), ({"attention": SPARK, "keep_percent": 100}, True),
    ({"attention": SPARK, "keep_percent": "20"}, True),
    ({"attention": SPARK, "keep_percent": True}, False), ({"attention": SPARK, "keep_percent": False}, True),
])
def test_the_sweep_predicts_comfyuis_spark_load(entry, fails):
    """ComfyUI raises at load unless 0 < keep_percent < 100, and on a share that is not a number.
    Its comparison reads a JSON true as 1 and a false as 0."""
    repo = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from benchmark.sweep import matrix

    assert matrix._comfy_load_fails(entry) is fails
    assert matrix._comfy_load_fails([entry, {"attention": "comfy_kitchen_int8"}]) is fails


def _write_fake_comfy_attention(root: Path, *, with_spark: bool) -> Path:
    path = root / "comfy" / "ldm" / "modules" / "attention.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    sig = "q, k, v, heads, *, tau=1.0, spark_topk_ratio=0.0, **kwargs" if with_spark else "q, k, v, heads, *, tau=1.0, **kwargs"
    path.write_text(f"def attention_comfy_kitchen_sol({sig}):\n    return None\n", encoding="utf-8")
    return root


def test_spark_capability_distinguishes_modern_older_and_unavailable_evidence(tmp_path, monkeypatch):
    # Unavailable header namespace returns None, not True.
    header = types.SimpleNamespace(config={"attention": SPARK, "keep_percent": 30})
    assert attention_pins._comfy_binds_spark(header) is None
    assert attention_pins.comfy_supports_spark(None) is None
    assert attention_pins.comfy_supports_spark(tmp_path / "missing") is None
    no_fn = tmp_path / "no_fn"
    p = no_fn / "comfy" / "ldm" / "modules" / "attention.py"
    p.parent.mkdir(parents=True)
    p.write_text("x = 1\n", encoding="utf-8")
    assert attention_pins.comfy_supports_spark(no_fn) is None

    old_tree = _write_fake_comfy_attention(tmp_path / "old045", with_spark=False)
    new_tree = _write_fake_comfy_attention(tmp_path / "new049", with_spark=True)
    assert attention_pins.comfy_supports_spark(old_tree) is False
    assert attention_pins.comfy_supports_spark(new_tree) is True

    # Live module detection matches.
    modern = types.ModuleType("comfy_049_attention")

    def modern_sol(q, k, v, heads, *, tau=1.0, spark_topk_ratio=0.0, **kwargs):
        raise AssertionError("not run")

    class ModernAttn(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config, self.function = config, None

    ModernAttn.__module__ = modern.__name__
    modern.attention_comfy_kitchen_sol = modern_sol
    monkeypatch.setitem(sys.modules, modern.__name__, modern)
    assert attention_pins._comfy_binds_spark(ModernAttn({"attention": SPARK})) is True


@pytest.mark.parametrize("share", [0, 30, 100, -5, 150, "20", True])
@pytest.mark.parametrize("with_sol", [False, True])
def test_older_vs_supporting_spark_configs_at_all_shares(share, with_sol):
    repo = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from benchmark.sweep import matrix

    spark_entry = {"attention": SPARK, "keep_percent": share}
    cfg = [spark_entry, {"attention": "comfy_kitchen_sol", "tau": 0.7}] if with_sol else spark_entry
    header = types.SimpleNamespace(config=cfg)

    # Older ComfyUI (0.45-0.47): ignores spark regardless of share, falls through to none or Sol.
    assert matrix._comfy_load_fails(cfg, binds_spark=False) is False
    old_pin = attention_pins.block_pin(header, binds_spark=False)
    if with_sol:
        assert old_pin == attention_pins.BlockPin("comfy_kitchen_sol", 0.7, bound=False)
    else:
        assert old_pin is None

    # Supporting ComfyUI (0.48+): rejects endpoints, out-of-range shares and text; binds 30, and
    # true at one percent. Until the model is loaded the driver reads a true as a pin of unknown share.
    valid_share = share in (30, True)
    assert matrix._comfy_load_fails(cfg, binds_spark=True) is (not valid_share)
    if valid_share:
        assert attention_pins.block_pin(header, binds_spark=True) == attention_pins.BlockPin(
            SPARK, bound=False, keep=None if share is True else 30.0)

    # Unavailable target evidence: load prediction fails closed on any config reaching spark.
    assert matrix._comfy_load_fails(cfg, binds_spark=None) is True
