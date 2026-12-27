"""How the finished chunks of a split MiniMax H3 decode get into the picture.

ComfyUI's loop copies each part from the GPU into its frames of the picture, and torch takes such a copy through a new host
buffer: 1.9 s for 211 MB on a DGX Spark. So a split hands the loop each part in host memory, through one buffer. ComfyUI's
class and its loop are real here. The tiles come from a small stand-in, and the parts only say that they are on a GPU.
Skipped where ComfyUI is not importable.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_route
from dgx_monarch.vae_decode_families import H3_CHUNK
from test_vae_decode_repeated_checks import _OnGpu
from test_vae_decode_repeated_checks import copied as copied  # the fixtures a test asks for by name
from test_vae_decode_split_comfy import _h3, _Ranks, _route, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_split_comfy import ranks as ranks
from vae_decode_witness import h3_example

NAME = "_finalize_pixels"


class _Decode:
    """One decode of ``tokens`` latent frames, by ComfyUI alone and split with a Worker."""

    def __init__(self, comfy, monkeypatch, ranks, tokens=27, dtype=torch.float32):
        self.latent = torch.randn(1, 24, tokens, 6, 7, generator=torch.Generator().manual_seed(3)).to(dtype)
        self.fsm, self.alone, worker = (_h3(comfy, dtype) for _ in range(3))
        self.shape = self.fsm.decode_output_shape(self.latent.shape)
        self.ranks = ranks(_Ranks(lambda window: type(worker)._adaptive_decode(worker, window)))
        self.parts, self.failing, self.checked = [], None, []
        stock = vars(type(self.fsm))[NAME]

        def finalize(fsm, part):
            """ComfyUI's own, whose result says that it is on the GPU. ``failing``: a part and the error it ends with."""
            if self.failing is not None and len(self.parts) == self.failing[0]:
                raise self.failing[1]
            out = stock(fsm, part)
            self.parts.append((out.numel(), NAME in vars(fsm)))
            return out.as_subclass(_OnGpu)

        monkeypatch.setattr(type(self.fsm), NAME, finalize)
        self.route = _route(SimpleNamespace(first_stage_model=self.fsm), H3_CHUNK, [1])
        h3_example(monkeypatch, self.route.vae, self.ranks)
        check = vae_decode_route.review_driver

        def checked(*args, **kwargs):
            self.checked.append((len(self.parts), NAME in vars(self.fsm)))
            return check(*args, **kwargs)

        monkeypatch.setattr(vae_decode_route, "review_driver", checked)

    def picture(self, dtype=torch.float32):
        return torch.full(self.shape, float("nan"), dtype=dtype)

    def split(self, picture):
        """The picture of a split in which the Worker decoded at least one chunk."""
        self.parts.clear()
        self.checked.clear()
        self.fsm.arm_slow_first()
        with torch.inference_mode():
            return self.route.run(lambda: self.fsm.decode(self.latent, output_buffer=picture))

    def comfyuis(self, picture):
        with torch.inference_mode():
            return self.alone.decode(self.latent, output_buffer=picture)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [27, 8, 13, 25], ids=["whole chunks", "short", "odd", "odd and longer"])
def test_the_picture_is_comfyuis_own_and_all_parts_go_through_one_buffer(comfy, ranks, monkeypatch, copied, tokens, dtype):
    decode = _Decode(comfy, monkeypatch, ranks, tokens, dtype)
    alone = decode.comfyuis(decode.picture())
    assert copied == []
    image = decode.split(decode.picture())
    assert same_bytes(image, alone) and not image.isnan().any()
    assert sum(decode.route.record.remote.values()) >= 1 and not decode.route.record.failures, decode.route.record
    # The first part is the longest, so it makes the buffer, and every later part goes through it too.
    assert len(decode.parts) == decode.fsm._decode_temporal_chunks(tokens)[1] + 1 and all(held for _, held in decode.parts)
    assert copied == [(max(size for size, _ in decode.parts), torch.float32)]


def test_the_stand_in_is_gone_before_the_check_after_the_decode(comfy, ranks, monkeypatch):
    decode = _Decode(comfy, monkeypatch, ranks)
    decode.split(decode.picture())
    assert decode.parts and all(held for _, held in decode.parts)
    assert decode.checked[0] == (0, False) and decode.checked[-1] == (len(decode.parts), False), decode.checked


@pytest.mark.parametrize("part", [0, 3], ids=["in the first part", "later"])
@pytest.mark.parametrize("error", ["an exception", "an interrupt"])
def test_the_stand_in_is_gone_after_a_decode_that_ended_early(comfy, ranks, monkeypatch, error, part):
    """The interrupt is ComfyUI's own, which is no ``Exception``. The same decoder then splits the next decode."""
    decode = _Decode(comfy, monkeypatch, ranks)
    alone = decode.comfyuis(decode.picture())
    cancel = comfy.sd.model_management.InterruptProcessingException
    ended = torch.OutOfMemoryError("no room") if error == "an exception" else cancel()
    decode.failing = (part, ended)
    with pytest.raises(type(ended)):
        decode.split(decode.picture())
    assert len(decode.parts) == part and NAME not in vars(decode.fsm)
    decode.failing = None
    decode.route = _route(decode.route.vae, H3_CHUNK, [1])
    assert same_bytes(decode.split(decode.picture()), alone)
    assert sum(decode.route.record.remote.values()) >= 1 and NAME not in vars(decode.fsm)


@pytest.mark.parametrize("case", ["fp16", "on the GPU", "made by the loop"])
def test_another_picture_stays_with_comfyuis_own_copy(comfy, ranks, monkeypatch, copied, case):
    """With ``--fp16-intermediates`` that copy also rounds, on the GPU. Here the CPU would, and could round otherwise."""
    decode = _Decode(comfy, monkeypatch, ranks)

    def picture():
        if case == "made by the loop":
            return None
        return decode.picture(torch.float16) if case == "fp16" else decode.picture().as_subclass(_OnGpu)

    alone, image = decode.comfyuis(picture()), decode.split(picture())
    assert same_bytes(image.as_subclass(torch.Tensor), alone.as_subclass(torch.Tensor))
    assert image.dtype == (torch.float16 if case == "fp16" else torch.float32)
    assert sum(decode.route.record.remote.values()) >= 1, decode.route.record
    assert copied == [] and decode.parts and not any(held for _, held in decode.parts)
