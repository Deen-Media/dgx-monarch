"""Merge the blocks of a ring with a plain function, so that every render rounds alike.

Under ring attention a rank attends to one block of keys at a time, and yunchang merges
each block into the running output in a function under ``torch.jit.script``. Torch runs
such a function operation by operation the first time and may run it as one fused GPU
kernel from then on, which rounds in another way. A later ring render of a process could
then differ from the first one with the same seed (docs/VALIDATION.md, "ring2-later-render").

``bind_plain_merge`` puts the same formula, as an ordinary function, in the place of
yunchang's. xFuser's ring and yunchang's own find it there by name on every call.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..log import get_logger

log = get_logger(__name__)

_MERGE = "_update_out_and_lse"


# yunchang's own lines: the comparison below asks for the same program, names included.
def _update_out_and_lse(out: torch.Tensor, lse: torch.Tensor, block_out: torch.Tensor,
                        block_lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)
    out = out - F.sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - F.logsigmoid(lse - block_lse)
    return out, lse


def bind_plain_merge() -> bool:
    """Give this process's yunchang the plain merge; whether its merge is a plain one now.

    Only the loaded module changes, for the life of the process, and no file does. A
    yunchang that merges by another formula keeps its own function, and the log says so.
    """
    try:
        from yunchang.ring import utils
    except Exception:
        # Without yunchang there is no ring. One that is there can also fail to load: torch 2.16
        # has no torch.jit.script, which yunchang 0.6.4 decorates with, an AttributeError.
        return False
    # Asked for by name, since a torch may lack either: a yunchang that loads there merges plainly.
    jit = getattr(torch, "jit", None)
    script, scripted = getattr(jit, "script", None), getattr(jit, "ScriptFunction", ())
    found: Any = getattr(utils, _MERGE, None)
    if callable(found) and not isinstance(found, scripted):
        return True
    if found is None or script is None or found.code != script(_update_out_and_lse).code:
        log.warning("yunchang merges the blocks of a ring in a way this release does not know, "
                    "so it stays as it is: a later ring render may differ from the first one of "
                    "this process with the same seed")
        return False
    setattr(utils, _MERGE, _update_out_and_lse)
    return True
