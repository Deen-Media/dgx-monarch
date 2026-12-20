"""Wan reentry must restore the rows consumed by the very next attention."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch.adapters import base, wan_family
from dgx_monarch.refusal import RefusalClass, parse_refusal_tag


class Interrupted(BaseException):
    """An interruption must propagate without leaving the nested rows active."""


def _identity(value):
    return value


def _plain(monkeypatch):
    # The injected forward imports these two operations at call time.
    time_module = ModuleType("comfy.ldm.wan.model")
    time_module.sinusoidal_embedding_1d = lambda dim, t: t[:, None]
    rope_module = ModuleType("comfy.ldm.flux.math")
    rope_module.apply_rope1 = lambda x, freqs: x
    for module in (time_module, rope_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    # Every input row is zero. Repeat the local chunk for the missing peer.
    def gather(x, orig_len, dim):
        return torch.cat((x, x), dim=dim).narrow(dim, 0, orig_len)

    monkeypatch.setattr(wan_family, "sp_gather", gather)
    seen = []

    def record(q, k, v, *, heads, drop_rows):
        seen.append(drop_rows)
        return v

    attention = SimpleNamespace(num_heads=2, head_dim=1, q=_identity, k=_identity,
                                v=_identity, o=_identity, norm_q=_identity, norm_k=_identity)

    class Block:
        self_attn = attention

        def __call__(self, x, *, freqs, **kwargs):
            return self.self_attn.forward(x, freqs)

    shell = SimpleNamespace(
        blocks=[Block()], dim=2, num_heads=2, freq_dim=1, ref_conv=None,
        patch_embedding=_identity, time_embedding=_identity, text_embedding=_identity,
        time_projection=lambda e: e.expand(-1, -1, 12),
        head=lambda x, e: x, unpatchify=lambda x, grid: x,
    )
    wan_family.WanAdapter().inject_usp(shell, base.InjectionContext(2, record))

    def read():
        attention.forward(torch.zeros(1, 4, 2), None)
        return seen.pop()

    def run(rows, body):
        def patch(args, extra):
            body()
            return extra["original_block"](args)

        options = {"patches_replace": {"dit": {("double_block", 0): patch}}}
        result = shell.forward_orig(torch.zeros(1, 2, 1, 1, rows), torch.zeros(1),
                                    None, transformer_options=options)
        assert result.shape == (1, rows, 2)
        assert seen.pop() == ([rows] if rows % 2 else None)
        assert not seen

    return run, read


@pytest.fixture(params=["plain", "variant"])
def entrance(request, monkeypatch):
    monkeypatch.setattr(base, "sp_world", lambda: 2)
    monkeypatch.setattr(base, "sp_rank", lambda: 0)
    monkeypatch.setattr(wan_family, "_ring_degree", lambda: 2)
    monkeypatch.setattr(wan_family.accuracy_waiver, "waived", lambda guard: False)
    if request.param == "plain":
        return _plain(monkeypatch)

    pads = [None]

    def run(rows, body):
        with wan_family.named_pads(pads, rows, (rows + 1) // 2, "scail", 2):
            body()

    return run, lambda: pads[0]


@pytest.mark.parametrize("outer", [8, 5])
@pytest.mark.parametrize("event", ["refusal", "entry", "body", "success"])
def test_nested_rows(monkeypatch, entrance, outer, event):
    run, read = entrance
    expected = None if outer == 8 else [5]
    signal = Interrupted()

    def admission(guard):
        assert guard == base.RING_PAD_GUARD
        if event == "entry":
            raise signal
        return event != "refusal"

    def inner():
        assert event in ("body", "success")
        assert read() == [7]
        if event == "body":
            raise signal

    def nested():
        assert read() == expected
        with monkeypatch.context() as patch:
            patch.setattr(wan_family.accuracy_waiver, "waived", admission)
            if event == "refusal":
                with pytest.raises(base.UnsupportedModelError) as caught:
                    run(7, inner)
                tag = parse_refusal_tag(str(caught.value))
                assert tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG
                assert tag.guard == base.RING_PAD_GUARD and tag.waivable
            elif event == "success":
                run(7, inner)
            else:
                with pytest.raises(Interrupted) as interrupted:
                    run(7, inner)
                assert interrupted.value is signal
        assert read() == expected

    # A waived outer call has real state to restore. Clearing it is also wrong.
    monkeypatch.setattr(wan_family.accuracy_waiver, "waived", lambda guard: outer == 5)
    run(outer, nested)
    assert read() is None
    monkeypatch.setattr(wan_family.accuracy_waiver, "waived", lambda guard: False)
    run(8, lambda: None)
    assert read() is None
