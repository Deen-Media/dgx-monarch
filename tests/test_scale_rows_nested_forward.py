"""A forward of the whole model starts with no row scope, whoever called it.

A sharded forward names its real rows around each block call
(adapters/scale_rows.py). A patch or a wrapper that runs inside a block may
run a whole model once more: the same model, or another one. That forward's
entry layers (an input projection, a time embedding, a final layer) read the
whole, unsharded input, and its own block loop names its own rows. So the
rows the outer block named must not reach it: under them an entry layer the
role table does not know would refuse, a layer of another model would be
checked against a table that is not its own, and Mage-Flow's row scope would
cut an input it was never set for.

CPU only and no ComfyUI: the layer below stands for comfy's NVFP4 Linear with
no static scale, as in tests/test_nvfp4_shard_scale.py, and the toy forward
opens its scope the way the Flux forward does. The families' own forwards run
the same case in tests/test_scale_rows_nested_families.py.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch.adapters import mage_nvfp4_scale, scale_rows
from dgx_monarch.adapters import quant_activation_scale as qas
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.adapters.flux_family import FLUX_SCALE_ROLES

ROWS, REAL = 4, 3   # one pad row at the tail of the image stream
# Every method a forward of the whole model can start at.
ENTRIES = ("forward", "_forward", "forward_orig")


class _Layer(torch.nn.Module):
    """comfy's quantized Linear, reduced to what the shared scale reads of it."""

    layout_type = "TensorCoreNVFP4Layout"

    def forward(self, value):
        return value


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.img_attn = torch.nn.Module()
        self.img_attn.qkv = _Layer()

    def forward(self, img, patch):
        if patch is not None:
            patch()
        return self.img_attn.qkv(img)


class _FluxShaped(torch.nn.Module):
    """An input projection, one double block under the Flux role table, a final layer."""

    def __init__(self):
        super().__init__()
        self.img_in = _Layer()
        self.double_blocks = torch.nn.ModuleList([_Block()])
        self.final_layer = torch.nn.Module()
        self.final_layer.linear = _Layer()
        self.forwards = 0

    def forward(self, img, patch=None):
        return self._forward(img, patch)

    def _forward(self, img, patch=None):
        return self.forward_orig(img, patch)

    def forward_orig(self, img, patch=None):
        self.forwards += 1
        img = self.img_in(img)
        image = scale_rows.stream((REAL, ROWS), rank=0, world=1)
        with scale_rows.real_rows(FLUX_SCALE_ROLES, {"image": image}):
            img = self.double_blocks[0](img, patch)
        return self.final_layer.linear(img)


class _Other(torch.nn.Module):
    """Another model: no path of it is a row of the Flux table."""

    def __init__(self):
        super().__init__()
        self.proj_in = _Layer()
        # A path Mage-Flow's own row scope reads as an image projection.
        self.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
        self.transformer_blocks[0].attn = torch.nn.Module()
        self.transformer_blocks[0].attn.to_q = _Layer()

    def forward(self, value):
        return self.transformer_blocks[0].attn.to_q(self.proj_in(value))


@pytest.fixture
def reduced(monkeypatch):
    """Install the shared scale on a model; every reduced amax lands in the list."""
    monkeypatch.setenv(qas.ENABLE_ENV, "1")
    monkeypatch.delenv(qas.LOG_ENV, raising=False)
    seen: list[float] = []

    def reduce(value):
        seen.append(float(value))
        return value

    def install(model):
        coverage = qas.install(model, {"ulysses": 2}, family="test", reducers={"sp": reduce})
        assert coverage.wrapped > 0
        return model

    return install, seen


def _image(pad: float, top: float = 2.0) -> torch.Tensor:
    """Real rows that peak at ``top``, and a pad row that holds ``pad``."""
    value = torch.ones(1, ROWS, 2)
    value[0, 0, 0] = top
    value[0, REAL:, :] = pad
    return value


def test_one_forward_counts_its_entry_layers_whole_and_its_block_rows_real(reduced):
    install, seen = reduced
    model = install(_FluxShaped())
    model(_image(pad=9.0))
    # img_in and the final layer take the whole input; the block's projection its real rows.
    assert seen == [9.0, 2.0, 9.0]
    assert scale_rows._SCOPE.get() is None


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_model_reentered_inside_a_block_counts_its_entry_layers_whole(reduced, entry):
    """The inner forward's input projection and final layer count the whole input,
    as they do in a forward nobody nests, and both block loops keep their own rows."""
    install, seen = reduced
    model = install(_FluxShaped())
    inner = _image(pad=7.0, top=3.0)
    model(_image(pad=9.0), lambda: getattr(model, entry)(inner))
    assert seen == [9.0, 7.0, 3.0, 7.0, 2.0, 9.0]
    assert scale_rows._SCOPE.get() is None


def test_another_model_entered_inside_a_block_is_read_under_no_scope(reduced):
    """Its layers are no rows of the outer table and read no stream the outer block
    named, so every one of them counts its whole input."""
    install, seen = reduced
    model, other = install(_FluxShaped()), install(_Other())
    model(_image(pad=9.0), lambda: other(_image(pad=7.0)))
    assert seen == [9.0, 7.0, 7.0, 2.0, 9.0]


def test_a_model_entered_inside_a_mage_block_keeps_every_row(reduced):
    """Mage-Flow's row scope cuts a ``transformer_blocks`` projection to its real rows;
    a model entered inside that block call was never sharded by it."""
    install, seen = reduced
    other = install(_Other())
    mage_nvfp4_scale.call(lambda: other(_image(pad=7.0)), text_original=1, text_local=1,
                          image_original=REAL, image_local=ROWS, rank=0)
    assert seen == [7.0, 7.0]
    assert mage_nvfp4_scale._ROWS.get() is None


def test_the_outer_rows_come_back_when_the_inner_forward_raises(reduced):
    install, seen = reduced
    model = install(_FluxShaped())

    def patch():
        def broken():
            raise RuntimeError("the inner patch failed")
        with pytest.raises(RuntimeError, match="the inner patch failed"):
            model(_image(pad=7.0), broken)

    model(_image(pad=9.0), patch)
    # The inner forward got as far as its input projection; the outer block's
    # projection still counts real rows only.
    assert seen == [9.0, 7.0, 2.0, 9.0]
    assert scale_rows._SCOPE.get() is None


def test_a_path_the_table_does_not_know_still_refuses_inside_a_block(reduced):
    """Only a whole forward starts clean: a layer a patch calls by itself inside a
    block is still read under that block's rows, and refuses when no row names it."""
    install, _seen = reduced
    model = install(_FluxShaped())
    with pytest.raises(UnsupportedModelError, match=r"img_in .*role table does not know"):
        model(_image(pad=9.0), lambda: model.img_in(_image(pad=7.0)))
    assert scale_rows._SCOPE.get() is None


def test_a_second_install_and_a_rebound_forward_wrap_each_entry_once(reduced):
    install, seen = reduced
    model = install(_FluxShaped())
    first = {name: getattr(model, name) for name in ENTRIES}
    install(model)
    assert all(getattr(model, name) is bound for name, bound in first.items())
    # An adapter that binds its forward again (a repeated load) drops the wrapper;
    # the install that follows puts it back on the new function.
    import types

    def rebound(self, img, patch=None):
        return type(self).forward_orig(self, img, patch)

    model.forward_orig = types.MethodType(rebound, model)
    install(model)
    assert model.forward_orig.__func__ is not rebound
    assert model.forward_orig.__wrapped__ is rebound
    inner = _image(pad=7.0, top=3.0)
    model(_image(pad=9.0), lambda: model.forward_orig(inner))
    assert seen == [9.0, 7.0, 3.0, 7.0, 2.0, 9.0]


def test_install_leaves_the_signature_each_entry_reports(reduced):
    """A reader of a model's forward, a custom node or a later check, sees the
    signature each entry had before install: the class's own method, one an
    adapter bound on the instance, and a plain callable set on the instance."""
    import inspect
    import types

    install, seen = reduced
    model = _FluxShaped()

    def adapter_forward_orig(self, img, patch=None, control=None):
        return type(self).forward_orig(self, img, patch)

    def plain_forward(img, patch=None, *, transformer_options=None):
        return model._forward(img, patch)

    model.forward_orig = types.MethodType(adapter_forward_orig, model)
    model.forward = plain_forward
    before = {name: inspect.signature(getattr(model, name)) for name in ENTRIES}
    assert str(before["_forward"]) == "(img, patch=None)"
    install(model)
    assert all(name in vars(model) for name in ENTRIES)   # each one wrapped
    assert {name: inspect.signature(getattr(model, name)) for name in ENTRIES} == before
    model(_image(pad=9.0))
    assert (model.forwards, seen) == (1, [9.0, 2.0, 9.0])


def test_a_copy_of_a_wrapped_model_runs_its_own_forward(reduced):
    import copy

    install, _seen = reduced
    model = install(_FluxShaped())
    twin = copy.deepcopy(model)
    twin(_image(pad=9.0))
    assert (twin.forwards, model.forwards) == (1, 0)


def _carrying_forward(self, x, timestep, context, transformer_options=None, minimax_payload=None):
    """An outer forward with the constants and the name MiniMax H3's check reads."""
    transformer_options = transformer_options or {}
    scale = float((minimax_payload or {}).get("audio_scale", 1.0))
    shifts = (transformer_options.get("minimax_h3_sigma_shift_video", 12.0),
              transformer_options.get("minimax_h3_sigma_shift_audio", 3.0))
    return time_shift_sigma(timestep, *shifts) * scale


def time_shift_sigma(sigma, _from_shift, _to_shift):
    return sigma


def test_the_h3_audio_carry_check_reads_the_stock_forward_behind_the_wrapper():
    """MiniMax H3 refuses a carried-audio payload unless the model's outer forward holds
    the matching conversion, which it reads from that forward's code. The wrapper names
    the forward it wraps, and the check reads through it."""
    from dgx_monarch.adapters.minimax_h3_features import _has_current_audio_carry_outer

    class _H3(torch.nn.Module):
        forward = _carrying_forward

    model = _H3()
    assert _has_current_audio_carry_outer(model.forward)
    scale_rows.clear_at_model_entry(model)
    assert "forward" in vars(model)
    assert _has_current_audio_carry_outer(model.forward)
    assert not _has_current_audio_carry_outer(_FluxShaped().forward)


def test_a_model_with_no_shared_scale_layer_keeps_its_own_forward(monkeypatch):
    monkeypatch.setenv(qas.ENABLE_ENV, "1")
    model = _FluxShaped()
    for module in model.modules():
        if isinstance(module, _Layer):
            module.layout_type = "TensorCoreFP8Layout"
    qas.install(model, {"ulysses": 2}, family="test", reducers={"sp": lambda value: value})
    assert not any(name in vars(model) for name in ENTRIES)
