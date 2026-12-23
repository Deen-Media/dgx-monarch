"""FLUX blocks on a rank's rows, in the pieces stock cuts from the whole stream.

ComfyUI 0.47.0 and later set ``transformer_options["chunk_tokens"]`` when
UltraTex token masks drop background tokens (adapters/flux_views.py). Stock's
double block then runs the image q|k|v projection and MLP, and its single block
both joint projections, over 16,384 rows at a time once the stream is longer,
and normalizes and rotates q and k in one in-place call. Two results depend on
where those cuts fall: an NVFP4 layer with no static scale quantizes each piece
against its own amax, and the fused norm picks its kernel by a call's rows
(adapters/flux3_adaln_parity.py).

A rank's rows are part of the stream. Stock's block, handed them alone, decides
and cuts by the rank's own count. So ``bind_flux_norm_parity`` sends a call
here when stock would cut the whole stream, and these two forwards do what
stock's do there with the pieces taken from the whole stream
(``scale_rows.stock_pieces``): the same scale a piece, the fused norm at the
piece's size, and never more than one piece's wide activations at a time. A
stream stock runs in one call stays with stock's own forward, on any rank.

The ``flux row pieces`` canary seam holds both to stock's blocks. Stock's
``chunked_attention_override`` is not read here: ComfyUI sets it only beside an
attention override of its own, which the sharded forward refuses
(``base.usp_options``).
"""
from __future__ import annotations

import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from . import scale_rows
from .flux3_adaln_parity import NORM_GLOBAL, at_stock_rows

# Stock's rule, a global of the module its blocks live in; none before 0.47.0.
_RULE_GLOBAL = "chunk_tokens"


def stock_runs_pieces(stock_forward: types.FunctionType, options: Any, rows: int) -> bool:
    """Whether ``stock_forward`` cuts a stream of ``rows`` rows under ``options``.

    Stock's own function answers, on a tensor of the whole stream's row count.
    The sharded forward refuses the one input with modulation spans, so none is
    passed.
    """
    rule = stock_forward.__globals__.get(_RULE_GLOBAL)
    return rule is not None and bool(rule(torch.empty(1, rows, device="meta"), options, None))


def _cut(rows: torch.Tensor) -> Sequence[torch.Tensor]:
    """Stock's cut of a stream it runs in pieces."""
    from comfy.ldm.flux import layers as stock

    size = getattr(stock, "CHUNK_TOKENS", None)
    assert size is not None, (
        "flux-family row pieces: ComfyUI cuts this stream but no longer names the size of a "
        "piece; the flux row pieces seam names the change against an installed ComfyUI")
    return rows.split(size)


def _pieces(layer: torch.nn.Module, stream: str,
            value: torch.Tensor) -> scale_rows.StockPieces | None:
    return scale_rows.stock_pieces(layer, stream, value, _cut, any_layer=True)


def _normed(value: torch.Tensor, piece: scale_rows.Piece, norm: Any, mod: Any) -> torch.Tensor:
    """This rank's rows of one piece through the fused norm, at the piece's size.

    Only real rows are normalized. A pad row stays zero, and so does the one row
    a rank stands in with on a piece it holds none of: the shared scale counts
    neither, and nothing reads their result.
    """
    from comfy.ldm.flux import layers as stock

    def launch(rows: torch.Tensor) -> torch.Tensor:
        return stock.modulated_norm(rows, norm, mod.scale, mod.shift)

    count = piece.rows or 1
    real = value[:, piece.first:piece.first + piece.real]
    if piece.real == count:
        return at_stock_rows(launch, real, piece.size)
    out = value.new_zeros((value.shape[0], count, value.shape[2]))
    if piece.real:
        out[:, :piece.real] = at_stock_rows(launch, real, piece.size)
    return out


def _project(pieces: scale_rows.StockPieces,
             call: Callable[[scale_rows.Piece], Sequence[torch.Tensor]], *outs: torch.Tensor) -> None:
    """What ``call`` returns for each piece, written to this rank's rows of ``outs``."""
    def step(piece: scale_rows.Piece) -> None:
        values = call(piece)
        if piece.rows:
            for out, value in zip(outs, values, strict=True):
                out[:, piece.first:piece.first + piece.rows] = value

    pieces.visit(step)


def _in_place(layer: Callable[[torch.Tensor], torch.Tensor],
              pieces: scale_rows.StockPieces, value: torch.Tensor) -> torch.Tensor:
    pieces.run(lambda rows: rows.copy_(layer(rows)), value)
    return value


def _attend(block: Any, operands: list, pe, attn_mask, transformer_options: Mapping,
            extra: dict, patches: Mapping) -> torch.Tensor:
    """Stock's attention call and the two hooks around it, the same in both blocks.

    Empties ``operands``, so that q, k and v go free inside the call, as stock's do.
    """
    from comfy.ldm.flux import layers as stock

    q, k, v = operands
    operands.clear()
    for patch in patches.get("attn1_patch", ()):
        out = patch(q, k, v, pe=pe, attn_mask=attn_mask, extra_options=extra)
        q, k, v = out.get("q", q), out.get("k", k), out.get("v", v)
        pe, attn_mask = out.get("pe", pe), out.get("attn_mask", attn_mask)
    q, k, v = (stock.AttentionTensorContainer(value) for value in (q, k, v))
    attn = stock.attention(q, k, v, pe=pe, mask=attn_mask,
                           transformer_options=transformer_options,
                           preferred_attention=block.comfy_attention)
    for patch in patches.get("attn1_output_patch", ()):
        attn = patch(attn, extra)
    return attn


def double_block(routed: types.FunctionType, self: Any, img, txt, vec, pe, attn_mask=None,
                 modulation_dims_img=None, modulation_dims_txt=None, transformer_options={}):
    """Stock's DoubleStreamBlock.forward where it cuts the whole image stream.

    ``routed`` is that forward with its norms at stock's row counts. It takes
    any call this one cannot place: rows that are not the block loop's stream.
    """
    project = _pieces(self.img_attn.qkv, "image", img)
    feed = _pieces(self.img_mlp, "image", img)
    if project is None or feed is None or not (
            modulation_dims_img is None and modulation_dims_txt is None):
        return routed(self, img, txt, vec, pe, attn_mask, modulation_dims_img,
                      modulation_dims_txt, transformer_options)
    from comfy.ldm.flux import layers as stock

    norm = routed.__globals__[NORM_GLOBAL]
    if self.modulation:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = self.img_mod(vec), self.txt_mod(vec)
    else:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec
    patches = transformer_options.get("patches", {})
    extra = transformer_options.copy()

    n_txt = txt.shape[1]
    qkv = img.new_empty((img.shape[0], n_txt + img.shape[1], 3 * self.hidden_size))
    qkv[:, :n_txt] = self.txt_attn.qkv(norm(txt, self.txt_norm1, txt_mod1.scale, txt_mod1.shift))
    if "attn1_patch" in patches:  # stock projects the image in one call then
        qkv[:, n_txt:] = self.img_attn.qkv(
            norm(img, self.img_norm1, img_mod1.scale, img_mod1.shift))
    else:
        _project(project, lambda piece: (self.img_attn.qkv(
            _normed(img, piece, self.img_norm1, img_mod1)),), qkv[:, n_txt:])
    q, k, v = qkv.view(qkv.shape[0], qkv.shape[1], 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    del qkv
    streams = ((self.txt_attn.norm, slice(None, n_txt)), (self.img_attn.norm, slice(n_txt, None)))
    if "attn1_patch" in patches:
        pairs = [norms(q[:, :, at], k[:, :, at], v[:, :, at]) for norms, at in streams]
        q, k = (torch.cat(rows, dim=2) for rows in zip(*pairs, strict=True))
        del pairs
    else:
        for norms, at in streams:
            norms.norm_rope_(q[:, :, at], k[:, :, at], pe[:, :, at])
        pe = None

    extra["img_slice"] = [n_txt, q.shape[2]]
    operands = [q, k, v]
    del q, k, v
    attn = _attend(self, operands, pe, attn_mask, transformer_options, extra, patches)
    txt_attn, img_attn = attn[:, :n_txt], attn[:, n_txt:]
    del attn

    img += stock.apply_mod(self.img_attn.proj(img_attn), img_mod1.gate)
    del img_attn
    mlp = norm(img, self.img_norm2, img_mod2.scale, img_mod2.shift)
    img += stock.apply_mod(_in_place(self.img_mlp, feed, mlp), img_mod2.gate)
    del mlp

    txt += stock.apply_mod(self.txt_attn.proj(txt_attn), txt_mod1.gate)
    del txt_attn
    txt += stock.apply_mod(
        self.txt_mlp(norm(txt, self.txt_norm2, txt_mod2.scale, txt_mod2.shift)), txt_mod2.gate)
    if txt.dtype == torch.float16:
        txt = torch.nan_to_num(txt, nan=0.0, posinf=65504, neginf=-65504)
    return img, txt


def single_block(routed: types.FunctionType, self: Any, x, vec, pe, attn_mask=None,
                 modulation_dims=None, transformer_options={}):
    """Stock's SingleStreamBlock.forward where it cuts the whole joint stream."""
    project = _pieces(self.linear1, "joint", x)
    merge = _pieces(self.linear2, "joint", x)
    if project is None or merge is None or modulation_dims is not None:
        return routed(self, x, vec, pe, attn_mask, modulation_dims, transformer_options)
    from comfy.ldm.flux import layers as stock

    mod = self.modulation(vec)[0] if self.modulation else vec
    patches = transformer_options.get("patches", {})
    extra = transformer_options.copy()

    batch, rows, _width = x.shape
    qkv = x.new_empty((batch, rows, 3 * self.hidden_size))
    mlp = x.new_empty((batch, rows, self.mlp_hidden_dim))

    def heads_and_mlp(piece: scale_rows.Piece) -> tuple[torch.Tensor, torch.Tensor]:
        heads, hidden = self.linear1(_normed(x, piece, self.pre_norm, mod)).split(
            [3 * self.hidden_size, self.mlp_hidden_dim_first], dim=-1)
        return heads, self.mlp_activation(hidden)

    _project(project, heads_and_mlp, qkv, mlp)
    q, k, v = qkv.view(batch, rows, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    del qkv
    if "attn1_patch" in patches:
        q, k = self.norm(q, k, v)
    else:
        self.norm.norm_rope_(q, k, pe)
        pe = None

    operands = [q, k, v]
    del q, k, v
    attn = _attend(self, operands, pe, attn_mask, transformer_options, extra, patches)
    merge.run(lambda a, m: a.copy_(self.linear2(torch.cat((a, m), 2))), attn, mlp)
    x += stock.apply_mod(attn, mod.gate)
    if x.dtype == torch.float16:
        x = torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
    return x
