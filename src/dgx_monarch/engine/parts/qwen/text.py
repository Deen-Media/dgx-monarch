"""The text half: token rows through the layers, in one pass or in pieces."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from ...rows import spans
from ..weights import NamedTensors, TableTensors
from .layers import (
    FullState,
    LayerState,
    LinearState,
    Take,
    Turns,
    feed_forward,
    full_attention,
    linear_attention,
    rms_norm,
)
from .rotary import text_turns
from .sizes import LINEAR, TextSizes

ROOT = "model.language_model."


@dataclass(frozen=True)
class Manner:
    """How the layers are calculated. All of it belongs into the record of a clip."""

    block: int  # rows in one block of the memory rule
    at_once: int  # rows in a wide matrix or an attention table at the same time
    piece: int | None = None  # rows that go through a layer together; None is one pass
    state: torch.dtype = torch.bfloat16
    keep_small: bool = False  # keep the two small vectors of linear attention in FP32, as stored
    joined: bool = True  # torch's joined attention kernel; False writes the scores out

    def __post_init__(self) -> None:
        if min(self.block, self.at_once, self.block if self.piece is None else self.piece) < 1:
            raise ValueError(f"row counts must be positive: {self}")
        if (self.piece or self.block) % self.block:
            raise ValueError(f"a piece of {self.piece} rows would cut a block of {self.block}; use a multiple of it")
        if self.state not in (torch.bfloat16, torch.float32):
            raise ValueError(f"the state can be BF16 or FP32, not {self.state}")


def token_rows(ids: torch.Tensor, weights: TableTensors, kind: torch.dtype) -> torch.Tensor:
    """Take the table row of each id, [rows, width]. Nothing scales it and no position is added."""
    return weights.rows(f"{ROOT}embed_tokens.weight", ids).to(device=ids.device, dtype=kind)


def run_layers(
    rows: torch.Tensor,
    positions: torch.Tensor,
    weights: NamedTensors,
    sizes: TextSizes,
    manner: Manner,
    layers: range,
    *,
    states: dict[int, LayerState] | None = None,
    after_layer: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Send rows [rows, width] through ``layers`` and return the last one's output, without a closing norm.

    ``positions`` is [3, rows], time, height and width. Weights are asked for
    layer by layer, each tensor once. With ``manner.piece`` the rows of a layer
    go through it in pieces, and only that layer's state is alive.

    ``states`` is for a prompt that arrives in several calls: give the same
    dictionary each time, empty at first, and positions that go on. It gets
    the new states of all layers together, behind the last one, so a call that
    fails or is stopped leaves it as it was and can be made again. Until then
    the old states stay in memory beside the new ones (``costs.handed_on``).
    ``after_layer`` sees each output and may raise to stop.
    """
    if positions.shape != (3, rows.shape[0]):
        raise ValueError(f"{tuple(positions.shape)} positions for {rows.shape[0]} rows")
    if rows.shape[0] == 0:
        raise ValueError("there are no rows to read")
    if layers.step != 1 or layers.start < 0 or layers.stop > len(sizes.kinds):
        raise ValueError(f"{layers} are not neighbouring layers of {len(sizes.kinds)}")
    rows = rows.to(manner.state)
    turns = Turns(*text_turns(positions, sizes.turned, sizes.base, sizes.sections, manner.state))
    new: dict[int, LayerState] = {}
    for layer in layers:
        known = states.get(layer) if states is not None else None
        state = known if known is not None else first_state(layer, sizes, manner.state, rows.device)
        rows, state = _one_layer(rows, turns, state, _taker(weights, layer, rows), sizes, manner)
        if states is not None:
            new[layer] = state
        if after_layer is not None:
            after_layer(layer, rows)
    if states is not None:
        states.update(new)
    return rows


def first_state(layer: int, sizes: TextSizes, kind: torch.dtype, device: torch.device) -> LayerState:
    """Return the state in front of the first row: an empty memory, or no keys."""
    if sizes.kinds[layer] == LINEAR:
        return LinearState(
            torch.zeros(sizes.kernel - 1, sizes.asked_width, dtype=kind, device=device),
            torch.zeros(sizes.linear_value_heads, sizes.linear_key_width, sizes.linear_value_width, device=device))
    none = torch.zeros(0, sizes.key_heads, sizes.head_width, dtype=kind, device=device)
    return FullState(none, none)


def _one_layer(
    rows: torch.Tensor, turns: Turns, state: LayerState, take: Take, sizes: TextSizes, manner: Manner
) -> tuple[torch.Tensor, LayerState]:
    """Both steps of a layer, each added to the rows. Attention and feed-forward never share memory."""
    offset = take("input_layernorm.weight")
    done = []
    once = _once(take)
    for start, end in spans(rows.shape[0], manner.piece):
        piece = slice(start, end)
        normed = rms_norm(rows[piece], offset, sizes.eps)
        if isinstance(state, LinearState):
            change, state = linear_attention(
                normed, state, once, sizes, block=manner.block, at_once=manner.at_once, keep_small=manner.keep_small)
        else:
            change, state = full_attention(
                normed, Turns(turns.cos[piece], turns.sin[piece]), state, once, sizes,
                at_once=manner.at_once, joined=manner.joined)
        done.append(rows[piece] + change)
    del once
    rows = torch.cat(done)
    del done
    return rows + feed_forward(
        rms_norm(rows, take("post_attention_layernorm.weight"), sizes.eps), take, manner.at_once), state


def _taker(weights: NamedTensors, layer: int, rows: torch.Tensor) -> Take:
    """Ask for one layer's tensors by their short names, in the state's type where they meet the rows."""
    small = ("linear_attn.A_log", "linear_attn.norm.weight")  # the layer itself decides how these are rounded

    def take(name: str) -> torch.Tensor:
        found = weights[f"{ROOT}layers.{layer}.{name}"].to(rows.device)
        return found if name in small else found.to(rows.dtype)

    return take


def _once(take: Take) -> Take:
    """Hold what was asked for, so that the pieces of a prompt do not ask again."""
    held: dict[str, torch.Tensor] = {}

    def again(name: str) -> torch.Tensor:
        if name not in held:
            held[name] = take(name)
        return held[name]

    return again
