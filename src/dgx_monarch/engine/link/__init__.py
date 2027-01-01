"""The exchange between ranks: gather rows, swap heads, and pass short notes.

``NoLink`` serves one process and ``CpuLink`` several, over torch.distributed
with gloo. Both take unequal parts. The small agreements in agree.py are built
from the notes, which never touch a GPU.
"""

from .agree import add_up, any_rank, from_first, same_on_all
from .base import Link, LinkError, NoLink, WorldSizeError
from .cpu import CpuLink
from .parts import check_parts, part_range

__all__ = [
    "CpuLink",
    "Link",
    "LinkError",
    "NoLink",
    "WorldSizeError",
    "add_up",
    "any_rank",
    "check_parts",
    "from_first",
    "part_range",
    "same_on_all",
]
