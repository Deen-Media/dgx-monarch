"""Exercise slab swap admission with scalar descriptions of storage and views."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from dgx_monarch.actor import slab_quant, store_slab_settle
from dgx_monarch.actor.unbake_record import QuantSpec, UnbakeRecord

_NAME = "layer.weight"
_KEY = "diffusion_model." + _NAME


@dataclass(frozen=True)
class _Storage:
    base: int
    size: int
    readable: bool = True

    def data_ptr(self):
        if not self.readable:
            raise RuntimeError("unknown storage")
        return self.base

    def nbytes(self):
        return self.size


@dataclass(frozen=True)
class _View:
    backing: _Storage
    length: int
    offset: int = 0
    readable: bool = True

    def untyped_storage(self):
        return self.backing

    def storage_offset(self):
        return self.offset

    def data_ptr(self):
        if not self.readable:
            raise RuntimeError("unknown view")
        return self.backing.base + self.offset

    def numel(self):
        return self.length

    @property
    def shape(self):
        return (self.length,)

    def element_size(self):
        return 1

    def is_contiguous(self):
        return True


@dataclass(frozen=True)
class _Params:
    orig_shape: tuple[int, ...]
    scale: _View


class _Unpadded:
    @staticmethod
    def state_dict_tensors(payload, params):
        return {"": payload, "_scale": params.scale}


class _Aligned(_Unpadded):
    @staticmethod
    def get_storage_shape(shape):
        return ((shape[0] + 7) // 8 * 8,)


class _Slab(slab_quant.QuantReabsorb):
    def __init__(self, region):
        self.key_map = {}
        self.regions = {_NAME: SimpleNamespace(nbytes=region)}
        self._strays = {}

    def contains(self, ptr):
        return 4096 <= ptr < 8192

    @staticmethod
    def _live(module, name):
        layer, field = name.split(".")
        return getattr(getattr(module, layer), field)

    @staticmethod
    def _wrap(*args, **kwargs):
        pytest.fail("projection attempted a copy")


@pytest.fixture
def layouts(monkeypatch):
    entries = {"aligned": _Aligned, "plain": _Unpadded}
    ops = SimpleNamespace(
        get_layout_class=entries.get,
        QUANT_ALGOS={"mxfp8": {"comfy_tensor_layout": "aligned"}},
    )
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(quant_ops=ops))
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", ops)
    monkeypatch.setattr(slab_quant, "torch", SimpleNamespace(Tensor=_View))
    return entries


def _layer(payload, scale, layout="aligned", original=(9,)):
    weight = SimpleNamespace(_qdata=payload, _params=_Params(original, scale), _layout_cls=layout)
    return SimpleNamespace(weight=weight, _orig_shape=original)


def _misfits(slab, dm, *, record=None, keys=(_KEY,)):
    model = SimpleNamespace(diffusion_model=dm)
    stored = SimpleNamespace(slab=slab, base_patcher=SimpleNamespace(model=model), unbake=record)
    active = SimpleNamespace(model=model, patches={key: ["delta"] for key in keys})
    return store_slab_settle.slab_misfits(stored, active)


@pytest.mark.parametrize(
    ("offset", "shares"),
    [
        pytest.param(0, True, id="same-start"),
        pytest.param(8, True, id="overlapping-views"),
        pytest.param(16, True, id="disjoint-views"),
        pytest.param(0, False, id="independent-equal-size"),
    ],
)
def test_other_key_keeps_its_storage_during_a_swap(layouts, offset, shares):
    slab = _Slab(9)
    storage = _Storage(128, 32 if shares else 16)
    other = storage if shares else _Storage(256, 16)
    scale = _View(_Storage(4096, 1), 1)
    dm = SimpleNamespace(
        layer=_layer(_View(storage, 16), scale),
        peer=_layer(_View(other, 16, offset), scale),
    )
    for name in (_NAME, "peer.weight"):
        assert slab.reabsorb_key(dm, name) == 0
    # The untouched peer retains even a disjoint slice's entire allocation.
    assert _misfits(slab, dm) == ([_KEY] if shares else [])


@pytest.mark.parametrize("settled_together", [True, False], ids=["already-shared", "became-shared"])
def test_payload_cannot_be_released_while_another_scale_keeps_it(layouts, settled_together):
    slab = _Slab(9)
    storage = _Storage(128, 16)
    shared = _View(storage, 1)
    separate = _View(_Storage(256, 1), 1)
    dm = SimpleNamespace(
        layer=_layer(_View(storage, 16), _View(_Storage(4096, 1), 1)),
        peer=_layer(_View(_Storage(4352, 9), 9), shared if settled_together else separate),
    )
    for name in (_NAME, "peer.weight"):
        slab.reabsorb_key(dm, name)
    if not settled_together:
        assert _misfits(slab, dm) == []
        dm.peer.weight._params = _Params((9,), shared)
    assert _misfits(slab, dm) == [_KEY]


def test_view_must_still_have_a_readable_backing_when_the_stack_changes(layouts):
    """The same view over the same storage, which can no longer be read; readable again, it is trusted again."""
    slab = _Slab(9)
    storage = _Storage(128, 16)
    dm = SimpleNamespace(layer=_layer(_View(storage, 16), _View(_Storage(4096, 1), 1)))
    slab.reabsorb_key(dm, _NAME)
    assert _misfits(slab, dm) == []
    object.__setattr__(storage, "readable", False)  # the stand-in is frozen; its identity must not change
    assert _misfits(slab, dm) == [_KEY]
    object.__setattr__(storage, "readable", True)
    assert _misfits(slab, dm) == []


def test_exact_region_needs_no_outside_replacement_even_with_a_shared_peer(layouts):
    slab = _Slab(16)
    scale = _View(_Storage(4096, 1), 1)
    storage = _Storage(128, 9)
    dm = SimpleNamespace(
        layer=_layer(_View(storage, 9), scale),
        peer=_layer(_View(storage, 9), scale),
    )
    for name in (_NAME, "peer.weight"):
        slab.reabsorb_key(dm, name)
    assert _misfits(slab, dm) == []


@pytest.mark.parametrize(
    ("storage", "length", "readable"),
    [
        pytest.param(_Storage(0, 16), 16, True, id="null-pointer"),
        pytest.param(_Storage(128, 0), 16, True, id="no-extent"),
        pytest.param(_Storage(128, 15), 16, True, id="uncovered-tail"),
        pytest.param(_Storage(128, 16, False), 16, True, id="unreadable-storage"),
        pytest.param(_Storage(128, 16), 16, False, id="unreadable-view"),
        pytest.param(_Storage(128, 0), 0, True, id="empty-view"),
    ],
)
def test_unproved_backing_cannot_replace_a_payload(layouts, storage, length, readable):
    slab = _Slab(9)
    dm = SimpleNamespace(layer=_layer(_View(storage, length, readable=readable), _View(_Storage(4096, 1), 1)))
    slab.reabsorb_key(dm, _NAME)
    assert _misfits(slab, dm) == [_KEY]


def test_unrelated_unknown_does_not_prevent_an_exact_region_fit(layouts):
    slab = _Slab(16)
    scale = _View(_Storage(4096, 1), 1)
    dm = SimpleNamespace(
        layer=_layer(_View(_Storage(4352, 16), 16), scale),
        peer=_layer(_View(_Storage(128, 16), 16, readable=False), scale),
    )
    for name in (_NAME, "peer.weight"):
        slab.reabsorb_key(dm, name)
    assert slab.stray_bytes is None
    assert _misfits(slab, dm, keys=(_KEY, "diffusion_model.peer.weight")) == ["diffusion_model.peer.weight"]


@pytest.mark.parametrize(
    ("layout", "fits"),
    [
        pytest.param("plain", True, id="registered-unpadded"),
        pytest.param("aligned", False, id="padded"),
        pytest.param("missing", False, id="missing-layout"),
        pytest.param("invalid", False, id="invalid-projector"),
    ],
)
def test_only_a_known_layout_may_take_the_live_shape(layouts, layout, fits):
    class Invalid(_Unpadded):
        get_storage_shape = 7

    layouts["invalid"] = Invalid
    slab = _Slab(9)
    dm = SimpleNamespace(layer=_layer(_View(_Storage(4352, 9), 9), _View(_Storage(4096, 1), 1), layout))
    slab.reabsorb_key(dm, _NAME)
    assert _misfits(slab, dm) == ([] if fits else [_KEY])


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((), id="empty"),
        pytest.param((0,), id="zero"),
        pytest.param((True,), id="boolean"),
        pytest.param((-1,), id="negative"),
        pytest.param((1.5,), id="fractional"),
        pytest.param(None, id="absent"),
    ],
)
def test_invalid_projection_never_spends_outside_bytes(layouts, shape):
    class Invalid(_Unpadded):
        @staticmethod
        def get_storage_shape(original):
            return shape

    layouts["invalid"] = Invalid
    slab = _Slab(9)
    dm = SimpleNamespace(layer=_layer(_View(_Storage(128, 16), 16), _View(_Storage(4096, 1), 1), "invalid"))
    slab.reabsorb_key(dm, _NAME)
    assert _misfits(slab, dm) == [_KEY]


@pytest.mark.parametrize(
    ("covered", "owner_shape", "expected"),
    [
        pytest.param(False, (9,), [], id="novel-live-only"),
        pytest.param(True, (9,), [], id="restore-matches"),
        pytest.param(True, (17,), [_KEY], id="restore-grows"),
    ],
)
def test_preflight_considers_the_shape_used_to_restore_a_covered_key(layouts, covered, owner_shape, expected):
    slab = _Slab(9)
    dm = SimpleNamespace(layer=_layer(_View(_Storage(128, 16), 16), _View(_Storage(4096, 1), 1)))
    dm.layer.quant_format = "mxfp8"
    dm.layer._orig_shape = owner_shape
    record = UnbakeRecord(path="", file_size=0, file_mtime_ns=0)
    if covered:
        # Only the recipe is observed. No file or restore operation is involved.
        record.quant[_KEY] = QuantSpec(
            "diffusion_model.layer", {"format": "mxfp8"},
            resident={"weight": _View(_Storage(640, 9), 9), "weight_scale": _View(_Storage(768, 1), 1)},
        )
    slab.reabsorb_key(dm, _NAME)
    assert slab.baked_payload_fits(dm, _NAME) is False
    assert _misfits(slab, dm, record=record) == expected
