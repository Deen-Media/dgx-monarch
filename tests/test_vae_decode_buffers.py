"""Buffers omitted from the state dictionary must still agree before an independent decode."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env


class _Layer(torch.nn.Module):
    def forward(self, x):
        return x * self.scale


class _Decoder(torch.nn.Module):
    def decode(self, x):
        return self.left(x) + self.right(x)


def _model(a, b):
    decoder = _Decoder()
    decoder.left = _Layer()
    decoder.right = _Layer()
    decoder.left.register_buffer("scale", a, persistent=False)
    decoder.right.register_buffer("scale", b, persistent=False)
    return SimpleNamespace(first_stage_model=decoder)


def _example(value=2.0):
    return _model(torch.tensor(value), torch.tensor(1.0))


def test_nonpersistent_data_is_compared_again_on_every_driver_check():
    driver, other = _example(), _example()
    first, reason = code.for_driver(driver, pytest.fail)
    assert first and not reason and first == code.census(other)
    decoder = driver.first_stage_model
    assert decoder.state_dict() == other.first_stage_model.state_dict() == {}
    assert decoder.decode(3).item() == 9
    decoder.left.scale.add_(1)
    assert decoder.decode(3).item() == 12
    second, reason = code.for_driver(driver, pytest.fail)
    assert second and not reason
    assert code.differences(first, second) == ["nonpersistent buffers"]
    assert code.digest(first) != code.digest(second)
    decoder.left.scale.sub_(1)
    assert first == code.census(driver)


def test_direct_unit_proof_rechecks_the_same_object_before_each_unit():
    from dgx_monarch.actor import vae_decode

    driver, worker = _example(), _example()
    proof = code.census(driver)
    reply = {}
    vae_decode._same_code({"census": proof}, worker, reply)
    assert reply == {"census": code.digest(proof)}
    worker.first_stage_model.right.scale.fill_(7)
    with pytest.raises(env.Decline, match="nonpersistent buffers"):
        vae_decode._same_code({"census": proof}, worker, reply)
    assert reply["census"] != code.digest(proof)
    worker.first_stage_model.right.scale = torch.empty(1, device="meta")
    with pytest.raises(env.Decline):
        vae_decode._same_code({"census": proof}, worker, reply)
    assert reply == {"census": ""}


@pytest.mark.parametrize("kind", ["bytes", "dtype", "shape", "stride", "offset", "owner", "name", "order",
                                  "zero", "nan", "view", "alias", "empty", "absent", "none"])
def test_registration_and_logical_content_are_unambiguous(kind):
    def side(changed):
        a = torch.full((2, 2), 3.0)
        b = torch.full((2, 2), 4.0)
        if kind == "empty":
            a = torch.empty(0, 2 if changed else 1)
        if kind == "zero":
            a = torch.tensor(-0.0 if changed else 0.0)
        if kind == "nan":
            a = torch.tensor(0x7fc00002 if changed else 0x7fc00001, dtype=torch.int32).view(torch.float32)
        if kind in ("view", "alias"):
            b = a.clone() if not changed else a if kind == "alias" else a.view_as(a)
        if changed:
            if kind == "bytes":
                a[0, 1] += 1
            if kind == "dtype":
                a = a.to(torch.float64)
            if kind == "shape":
                a = a.flatten()
            if kind == "stride":
                a = a.t()
            if kind == "offset":
                a = torch.full((3, 2), 3.0)[1:]
            if kind == "owner":
                a, b = b, a
        vae = _model(a, b)
        layer = vae.first_stage_model.left
        if kind == "order":
            if changed:
                del layer.scale
            layer.register_buffer("extra", torch.tensor(0), persistent=False)
            if changed:
                layer.register_buffer("scale", a, persistent=False)
        if kind in ("absent", "name") and changed:
            del layer.scale
            if kind == "name":
                layer.register_buffer("different", a, persistent=False)
        if kind == "none":
            layer.scale = None if changed else torch.empty(0)
        return code.digest(code.census(vae))

    assert side(False) == side(False) != side(True)


@pytest.mark.parametrize("inference", [False, True])
def test_a_view_that_repeats_one_value_counts_as_its_copy_on_the_gpu(inference):
    """LTX's decoder holds expanded buffers; a driver reads its census before ComfyUI places the VAE, a Worker after."""
    with torch.inference_mode(inference):
        views = [torch.tensor([0.5, 2.0]).unsqueeze(1).expand(2, 32), torch.tensor([3.0]).expand(4)]
        copies = [torch.empty_like(view).copy_(view) for view in views]
        assert [view.stride() for view in views] == [(1, 0), (0,)] and [copy.stride() for copy in copies] == [(32, 1), (1,)]
        before, after = (code.digest(code.census(_model(*pair))) for pair in (views, copies))
        assert before == after
        copies[0][1, 5] += 1
        assert code.digest(code.census(_model(*copies))) != before


def test_none_empty_and_absent_are_distinct():
    vae = _model(None, None)
    layer = vae.first_stage_model.left
    first = code.digest(code.census(vae))
    layer.scale = torch.empty(0)
    second = code.digest(code.census(vae))
    del layer.scale
    third = code.digest(code.census(vae))
    assert len({first, second, third}) == 3


@pytest.mark.parametrize("kind", ["subclass", "meta", "sparse", "foreign", "set", "key", "missing", "quantized"])
def test_unprovable_nonpersistent_state_is_refused(kind):
    class Trap(torch.Tensor):
        @classmethod
        def __torch_function__(cls, *args, **kwargs):
            pytest.fail("called an extension while reading a buffer")

    vae = _example()
    layer = vae.first_stage_model.left
    if kind == "subclass":
        layer._buffers["scale"] = torch.ones(1).as_subclass(Trap)
    elif kind == "meta":
        layer.scale = torch.empty(3, device="meta")
    elif kind == "sparse":
        layer.scale = torch.ones(3).to_sparse()
    elif kind == "foreign":
        layer._buffers["scale"] = object()
    elif kind == "set":
        layer._non_persistent_buffers_set = ["scale"]
    elif kind == "key":
        layer._non_persistent_buffers_set = {1}
    elif kind == "missing":
        layer._non_persistent_buffers_set = {"lost"}
    else:
        layer.scale = torch.quantize_per_tensor(torch.ones(2), 0.1, 2, torch.quint8)
    with pytest.raises(code.NoCensus):
        code.census(vae)


def test_supported_buffer_views_are_read_logically_without_mutation():
    owner = torch.arange(100000, dtype=torch.float32)
    view = owner[-8:].view(2, 4).t()
    expanded = owner[:1].expand(128)
    vae = _model(view, expanded)
    first = code.census(vae)
    assert torch.equal(owner, torch.arange(100000, dtype=torch.float32))
    owner[1] = 100
    assert code.census(vae) == first
    owner[-1] = 100
    assert code.census(vae) != first


@pytest.mark.parametrize("shape,stride,offset,width,size,fits", [
    ((), (), 3, 4, 16, True),
    ((), (), 3, 4, 15, False),
    ((0,), (8192,), 0, 4, 0, True),
    ((2, 0), (32, 2), 17, 4, 0, True),
    ((4, 2), (1, 4), 2, 2, 20, True),
    ((4, 2), (1, 4), 2, 2, 19, False),
    ((256,), (0,), 2, 2, 6, True),
    ((256,), (0,), 2, 2, 5, False),
    ((3,), (1 << 62,), 0, 8, 1 << 63, False),
])
def test_storage_range_is_checked_with_integer_arithmetic(shape, stride, offset, width, size, fits):
    from dgx_monarch.vae_decode_buffers import _fits

    assert _fits(shape, stride, offset, width, size) is fits


def test_the_aggregate_and_each_chunk_are_bounded_before_copy(monkeypatch):
    vae = _model(torch.zeros(65536, dtype=torch.uint8), torch.empty(0))
    root = vae.first_stage_model
    for i in range(31):
        root.register_buffer(str(i), torch.zeros(65536, dtype=torch.uint8), persistent=False)
    assert code.census(vae)

    def fail(*args, **kwargs):
        pytest.fail("started a copy before the aggregate size check")

    monkeypatch.setattr("dgx_monarch.vae_decode_buffers._read", fail)
    root.right.scale = torch.zeros(1, dtype=torch.uint8)
    with pytest.raises(code.NoCensus, match="buffer"):
        code.census(vae)
    root.right.scale = None
    root.left.scale = torch.tensor(2).expand(8193)
    with pytest.raises(code.NoCensus, match="buffer"):
        code.census(vae)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_copy_errors_decline_and_cancellation_propagates(monkeypatch, error):
    vae = _example()

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr("dgx_monarch.vae_decode_buffers._read", fail)
    with pytest.raises(code.NoCensus if error is RuntimeError else KeyboardInterrupt):
        code.census(vae)


def test_count_limit_includes_none_and_empty_registrations():
    vae = _model(None, torch.empty(0))
    for index in range(254):
        vae.first_stage_model.register_buffer(str(index), None, persistent=False)
    assert code.census(vae)
    vae.first_stage_model.register_buffer("another", None, persistent=False)
    with pytest.raises(code.NoCensus, match="buffer"):
        code.census(vae)


def test_the_census_does_not_sample_persistent_tensors(monkeypatch):
    vae = _model(None, None)
    root = vae.first_stage_model
    root.register_buffer("permanent", torch.ones(2))
    root.weight = torch.nn.Parameter(torch.ones(2))

    def fail(*args, **kwargs):
        pytest.fail("sampled a persistent weight")

    monkeypatch.setattr("dgx_monarch.vae_decode_buffers._read", fail)
    with monkeypatch.context() as patch:
        patch.setattr(code, "check_library", lambda *found: None)  # it refuses the replaced method below
        patch.setattr(torch.Tensor, "cpu", fail)
        assert code.census(vae)
    root.left.scale = root.permanent
    with pytest.raises(code.NoCensus):
        code.census(vae)


@pytest.mark.parametrize("kind", ["dispatch", "function"])
def test_tensor_interception_is_refused_without_calling_the_mode(kind):
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode

    class Dispatch(TorchDispatchMode):
        def __torch_dispatch__(self, *args, **kwargs):
            pytest.fail("invoked a dispatch mode")

    class Override(TorchFunctionMode):
        def __torch_function__(self, *args, **kwargs):
            pytest.fail("invoked a function override")

    vae = _example()
    mode = Dispatch() if kind == "dispatch" else Override()
    with mode, pytest.raises(code.NoCensus):
        code.census(vae)
