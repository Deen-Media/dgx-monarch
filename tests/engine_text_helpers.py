"""A tiny text encoder in files as the published one has them, and ranks as threads."""
from __future__ import annotations

import json
import struct
import threading
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from dgx_monarch.engine.models.magi2.encoder_files import EncoderFiles
from dgx_monarch.engine.parts.qwen.sizes import TextSizes
from test_engine_part_qwen_input import _write
from test_engine_part_qwen_text import SIZES as PART_SIZES
from test_engine_part_qwen_text import _shapes

SIZES = replace(PART_SIZES, width=64, inner=300)
LAYERS = 3  # of the four, so that one stays unread as in the published folder
TOKENS = 248_100  # the closing marks of a prompt have numbers up to 248,046
TABLE = "model.language_model.embed_tokens.weight"
CPU = torch.device("cpu")
_NAMES = {torch.bfloat16: "BF16", torch.float32: "F32"}


def config(sizes: TextSizes = SIZES) -> dict:
    """The settings as the published file has them."""
    return {"text_config": {
        "hidden_size": sizes.width, "intermediate_size": sizes.inner, "layer_types": list(sizes.kinds),
        "num_attention_heads": sizes.query_heads, "num_key_value_heads": sizes.key_heads, "head_dim": sizes.head_width,
        "rope_parameters": {"partial_rotary_factor": sizes.turned / sizes.head_width + 1e-9, "rope_theta": sizes.base,
                            "mrope_section": list(sizes.sections)},
        "linear_num_key_heads": sizes.linear_key_heads, "linear_num_value_heads": sizes.linear_value_heads,
        "linear_key_head_dim": sizes.linear_key_width, "linear_value_head_dim": sizes.linear_value_width,
        "linear_conv_kernel_dim": sizes.kernel, "rms_norm_eps": sizes.eps}}


def tensors(sizes: TextSizes = SIZES, tokens: int = TOKENS) -> dict[str, torch.Tensor]:
    """Random weights: BF16, and FP32 where the published files have it."""
    made = {}
    for at, (name, shape) in enumerate(_shapes(sizes).items()):
        shape = (tokens, sizes.width) if name == TABLE else shape
        value = torch.randn(shape, generator=torch.Generator().manual_seed(at)) * (0.3 if len(shape) > 1 else 0.2)
        made[name] = value if name.endswith(("A_log", "attn.norm.weight")) else value.bfloat16()
    return made


def write_encoder(folder: Path, weights: dict[str, torch.Tensor] | None = None, *, gap: int = 2,
                  sizes: TextSizes = SIZES) -> Path:
    """Write the folder. Neighbours in a layer lie in different files, ``gap`` bytes behind each other.

    With an even gap every number starts on the grid of its type, as in the published files, FP32 ones first.
    """
    folder.mkdir(exist_ok=True)
    _write(folder)
    (folder / "config.json").write_text(json.dumps(config(sizes)))
    weights = tensors(sizes) if weights is None else weights
    shards: list[dict[str, torch.Tensor]] = [{}, {}, {}]
    for at, (name, value) in enumerate(sorted(weights.items(), key=lambda item: item[1].dtype != torch.float32)):
        shards[at % 3][name] = value
    where = {}
    for number, shard in enumerate(shards):
        file = f"model-{number + 1}.safetensors"
        where |= dict.fromkeys(shard, file)
        _write_shard(folder / file, shard, gap)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    return folder


def _write_shard(path: Path, shard: dict[str, torch.Tensor], gap: int) -> None:
    header, data = {}, b""
    for name, value in shard.items():
        if value.dtype != torch.float32:
            data += bytes(gap)
        raw = value.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": _NAMES[value.dtype], "shape": list(value.shape),
                        "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def opened(folder: Path) -> EncoderFiles:
    return EncoderFiles(folder, LAYERS)


class ThreadLink:
    """Ranks that are threads of this process."""

    def __init__(self, rank: int, world: int, room: dict) -> None:
        self.rank, self.world, self._room = rank, world, room
        self.crossed: list[tuple[int, ...]] = []

    def _all(self, mine: object) -> list:
        self._room["held"][self.rank] = mine
        self._room["barrier"].wait(60)
        found = [self._room["held"][at] for at in range(self.world)]
        self._room["barrier"].wait(60)
        return found

    def gather_rows(self, mine: torch.Tensor, rows: Sequence[int], /) -> torch.Tensor:
        assert len(mine) == rows[self.rank]
        self.crossed.append(tuple(rows))
        return torch.cat(self._all(mine))

    def gather_notes(self, mine: bytes, /) -> list[bytes]:
        return self._all(mine)


def in_threads(world: int, work) -> list:
    """Run ``work(link)`` on every rank and return what each gave, an error included."""
    room = {"held": {}, "barrier": threading.Barrier(world)}
    found: list = [None] * world

    def one(rank: int) -> None:
        try:
            found[rank] = work(ThreadLink(rank, world, room))
        except BaseException as error:
            found[rank] = error

    threads = [threading.Thread(target=one, args=(rank,)) for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    return found
