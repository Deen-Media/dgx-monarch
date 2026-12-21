"""Scalar stand-ins for quantized settlement and the last check before a swap."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from dgx_monarch.actor import slab_quant, store_bake

_NAME = "layer.weight"
_KEY = "diffusion_model." + _NAME


@dataclass(frozen=True)
class _Storage:
    pointer: int
    size: int

    def data_ptr(self):
        return self.pointer

    def nbytes(self):
        return self.size


@dataclass
class _Bytes:
    backing: _Storage
    failures: int = 0

    @property
    def shape(self):
        return (self.numel(),)

    def untyped_storage(self):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("storage unavailable")
        return self.backing

    def storage_offset(self):
        return 0

    def data_ptr(self):
        return self.backing.data_ptr()

    def numel(self):
        return self.backing.nbytes()

    def element_size(self):
        return 1

    def is_contiguous(self):
        return True


@dataclass(frozen=True)
class _Params:
    orig_shape: tuple[int, ...]
    scale: _Bytes


class _Layout:
    @staticmethod
    def state_dict_tensors(payload, params):
        return {"": payload, "_scale": params.scale}

    @staticmethod
    def get_storage_shape(shape):
        return ((shape[0] + 7) // 8 * 8,)


class _Slab(slab_quant.QuantReabsorb):
    def __init__(self, region_size):
        self.key_map = {}
        self.regions = {_NAME: SimpleNamespace(nbytes=region_size)}
        self._strays = {}

    def contains(self, ptr):
        return 4096 <= ptr < 8192

    @staticmethod
    def _live(module, name):
        while name.count(".") > 1:
            owner, _, name = name.partition(".")
            module = getattr(module, owner)
        assert name == _NAME
        return module.layer.weight


@pytest.fixture
def geometry(monkeypatch):
    quant_ops = SimpleNamespace(get_layout_class=lambda name: _Layout)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(quant_ops=quant_ops))
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", quant_ops)
    monkeypatch.setattr(slab_quant, "torch", SimpleNamespace(Tensor=_Bytes))
    monkeypatch.setattr(store_bake.store_identity, "swapped_stat_keys", lambda *args: (None, None))


def _resident(region, payload, scale):
    # A file can hold the original shape. The layout always pads to eight.
    weight = SimpleNamespace(_layout_cls="aligned", _qdata=payload, _params=_Params((region,), scale))
    return SimpleNamespace(layer=SimpleNamespace(weight=weight))


@pytest.mark.parametrize(
    ("region", "outside_payload", "outside_scale", "reload"),
    [
        pytest.param(8, 0, 0, False, id="resident-fit"),
        pytest.param(8, 0, 1, False, id="scale-only-fit"),
        pytest.param(9, 0, 0, True, id="resident-needs-padding"),
        pytest.param(9, 0, 1, True, id="scale-only-needs-padding"),
        pytest.param(9, 12, 1, True, id="outside-too-small"),
        pytest.param(9, 16, 1, False, id="outside-same-size"),
    ],
)
def test_swap_checks_payload_space_before_writing(geometry, region, outside_payload, outside_scale, reload):
    slab = _Slab(region)
    payload = _Bytes(_Storage(128, outside_payload) if outside_payload else _Storage(4096, region))
    scale = _Bytes(_Storage(256 if outside_scale else 4352, 1))
    dm = _resident(region, payload, scale)
    before = dm.layer.weight
    assert slab.reabsorb_key(dm, _NAME) == 0
    assert dm.layer.weight is before
    assert slab._strays.get(_NAME, 0) == outside_payload + outside_scale
    assert slab.baked_payload_fits(dm, _NAME) is (region == 8)

    model = SimpleNamespace(diffusion_model=dm)
    active = SimpleNamespace(model=model, patches={_KEY: ["delta"]})
    previous = object()
    stored = SimpleNamespace(
        slab=slab, base_patcher=SimpleNamespace(model=model), active_patcher=previous,
        unbake=None, quant_kind="fp8",
    )
    writes = []
    store = SimpleNamespace(
        _stored=lambda slot: stored,
        _drop_failed=set(),
        _build_active=lambda base, stack: active,
        _lazy_swap=lambda resident, patcher, name: writes.append(tuple(patcher.patches)),
    )
    result = store_bake.lazy_swap_transition(
        store, "cond", "base", [{"name": "patch", "strength": 1.0}], ("base", ()), {},
        request_artifact_identity=lambda *args: {}, logger=logging.getLogger(__name__),
    )
    assert store._drop_failed == set()
    if reload:
        assert writes == []
        assert result is None
        assert stored.active_patcher is previous
    else:
        assert writes == [(_KEY,)]
        assert result == (active, store_bake.TRANSITION_HOT_SWAP)
        assert stored.active_patcher is active


@pytest.mark.parametrize("failures", [1, 2], ids=["remeasured", "unmeasurable"])
def test_failed_move_cannot_clear_outside_accounting(geometry, failures):
    slab = _Slab(9)
    payload = _Bytes(_Storage(128, 16))
    dm = _resident(9, payload, _Bytes(_Storage(256, 1)))
    assert slab.reabsorb_key(dm, _NAME) == 0
    assert slab._strays[_NAME] == 17

    payload.failures = failures
    assert slab.reabsorb_key(dm, _NAME) == 0
    assert payload.failures == 0
    assert slab.strays(_NAME)
    if failures == 1:
        assert slab._strays[_NAME] == 17

    dm.layer.weight._params = _Params((9,), _Bytes(_Storage(4352, 1)))
    assert slab.reabsorb_key(dm, _NAME) == 0
    assert slab._strays[_NAME] == 16
    dm.layer.weight._qdata = _Bytes(_Storage(4096, 9))
    assert slab.reabsorb_key(dm, _NAME) == 0
    assert not slab.strays(_NAME)


def _misfits(slab, dm):
    stored = SimpleNamespace(slab=slab, base_patcher=SimpleNamespace(model=SimpleNamespace(diffusion_model=dm)))
    return store_bake.slab_misfits(stored, SimpleNamespace(patches={_KEY: ["delta"]}))


def test_unknown_first_measurement_never_funds_a_swap(geometry):
    slab = _Slab(9)
    dm = _resident(9, _Bytes(_Storage(128, 16), failures=2), _Bytes(_Storage(256, 1)))
    slab.reabsorb_key(dm, _NAME)
    assert slab.strays(_NAME)
    assert slab.stray_bytes is None
    assert _misfits(slab, dm) == [_KEY]
    slab.reabsorb_key(dm, _NAME)
    assert slab.stray_bytes == 17
    assert _misfits(slab, dm) == []
    dm.layer.weight._qdata = _Bytes(_Storage(384, 16))
    assert _misfits(slab, dm) == [_KEY]


def test_multiple_scales_never_fund_a_payload_even_when_their_sum_would_fit(geometry):
    @dataclass(frozen=True)
    class Scales(_Params):
        block_scale: _Bytes

    slab = _Slab(9)
    scale = _Storage(256, 10)
    dm = _resident(9, _Bytes(_Storage(4096, 9)), _Bytes(scale))
    weight = dm.layer.weight
    for backing, total in [(scale, 10), (_Storage(384, 10), 20)]:
        weight._params = Scales((9,), _Bytes(scale), _Bytes(backing))
        slab.reabsorb_key(dm, _NAME)
        assert slab.stray_bytes == total
        assert _misfits(slab, dm) == [_KEY]


def test_shared_payload_is_not_two_replacement_budgets(geometry):
    slab = _Slab(9)
    shared = _Storage(128, 16)
    dm = _resident(9, _Bytes(shared), _Bytes(_Storage(4352, 1)))
    dm.other = _resident(9, _Bytes(shared), _Bytes(_Storage(4608, 1)))
    slab.reabsorb_key(dm, _NAME)
    slab.reabsorb_key(dm.other, _NAME, prefix="other.")
    assert slab.stray_bytes == 16
    assert _misfits(slab, dm) == [_KEY]
    dm.other = _resident(9, _Bytes(_Storage(384, 16)), _Bytes(_Storage(4608, 1)))
    slab.reabsorb_key(dm.other, _NAME, prefix="other.")
    assert slab.stray_bytes == 32
    assert _misfits(slab, dm) == []
