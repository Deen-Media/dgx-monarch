"""MiniMax H3's tiles, and how many of them go through the decoder in one call.

ComfyUI decodes the tiles of a row in groups, and sizes a group by the memory
that is free on its own machine at that moment
(``MiniMaxH3VideoVAE._decode_tile_row``). In half precision the result can
depend on the size of the group. A split takes memory of its own on the driver,
so it could make the driver's groups smaller than they are without a split. The
driver therefore splits only with room for all of it (``room``), and then keeps
ComfyUI's largest groups from the first chunk to the last. It sends their sizes
with each chunk, and a Worker whose decode uses others declines that chunk. The
driver counts again before each chunk (``changed``), and where another program
has taken its memory, the split ends.
ComfyUI's rule is not repeated here: the driver runs ComfyUI's own loop over
tiles without content, and the Worker counts in its real decode. ComfyUI reads
the free memory again for each row of tiles, and from the second row on it holds
the chunk's canvas by then. The count takes those bytes off each reading.

``joined_in_host_memory`` is how a split's finished chunks get into the picture.
"""
from __future__ import annotations

import math
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .vae_decode_env import Decline
from .vae_decode_host_memory import in_host_memory_in_turn

FIELD = "tiles_per_call"
# Free bytes that a split asks for each latent of the batch, beyond everything that ``room`` counts. ComfyUI's largest
# group, four tiles of a clip, needs 4 x 128 MiB free for each (_decode_tile_row). Twice that leaves the other half for
# what nobody counts, such as a reply while it arrives, and for a loop that asks for a little more one day.
SPARE_BYTES = 1 << 30
# Free bytes that the count before a chunk leaves out. torch can hand out larger blocks than it was asked for, and with the
# allocator cudaMallocAsync a block that was just freed can still count as used. A count that is too low only ends the split
# early, and the driver decodes the rest by itself.
MARGIN_BYTES = 256 << 20
_GIB = 1 << 30


def room(vae: Any, plan: list[Any], z: Any, output_buffer: Any) -> tuple[int, int]:
    """The free bytes with which this driver keeps ComfyUI's largest groups through a whole split, and the free bytes now.

    Counted is all that the split and the decode still take on this driver, as if they took it at once: the weights that
    are not loaded yet, one call of the decoder as ComfyUI prices it, the picture and the replies that wait for their turn.
    A decode without a split takes less, so with this room it has the largest groups too. What is held between two calls is
    smaller than the price of one, so it needs no part of its own: for each pixel of a frame, 168 bytes for the canvas of
    ComfyUI's loop in fp16 and 204 for the buffer of ``joined_in_host_memory``, where ComfyUI's price is 587 for 30 frames
    or more. What torch keeps idle on the GPU is free for the decode there and not for host memory, so no more of it counts
    than the decode can use.
    """
    import torch
    from comfy import model_management

    from .driver_uma_memory import integrated_total_bytes
    from .vae_decode_plan import h3_canvas_shape
    from .vae_decode_remote import REPLY_BUDGET_BYTES

    fsm, batch, width = vae.first_stage_model, int(z.shape[0]), model_management.dtype_size(vae.vae_dtype)
    # An encoder counts too, although no decode loads it: the patcher does not say which part of the weights is loaded.
    weights = sum(tensor.numel() * max(tensor.element_size(), width) for tensor in fsm.state_dict().values())
    device = max(0, weights - int(vae.patcher.loaded_size()))
    device += batch * (int(vae.memory_used_decode(z.shape, vae.vae_dtype)) + SPARE_BYTES)  # ComfyUI's price is for one latent
    reply = math.prod(h3_canvas_shape(fsm, plan[0])) * z.element_size()
    host = min(len(plan) * reply, max(REPLY_BUDGET_BYTES, reply))
    if output_buffer is None:  # ComfyUI's loop makes the picture, in fp32
        picture, place = 4 * math.prod(fsm.decode_output_shape(z.shape)), model_management.intermediate_device()
    else:  # it exists, but in host memory it takes its room only when it is written
        place = output_buffer.device
        picture = output_buffer.numel() * output_buffer.element_size() if place.type == "cpu" else 0
    if place.type == "cpu":
        host += picture
    else:
        device += picture
    free, idle = model_management.get_free_memory(z.device, True)
    if z.device.type in ("cpu", "mps"):  # ComfyUI calls all of the free memory torch's own there
        idle = 0
    elif integrated_total_bytes(torch, z.device) is None:  # a GPU with memory of its own
        host = 0
    return device + host, int(free) - max(0, int(idle) - device)


def largest_groups(route: Any, plan: list[Any], z: Any, output_buffer: Any) -> list[int] | None:
    """The sizes that this driver uses for each chunk of ``z`` to the end, or None after a note on why it decodes alone.

    Asked once, on the decode's own thread, before the split has taken any memory. One list serves all chunks, since
    ComfyUI pads the last one to the shape of the others.
    """
    try:
        need, free = room(route.vae, plan, z, output_buffer)
        if free >= need:
            return tiles_per_call(route.vae.first_stage_model, plan[0], z.device)
        route.note(f"a split of this MiniMax H3 decode needs {need / _GIB:.2f} GiB free on this driver, "
                   f"and {free / _GIB:.2f} GiB is free")
    except Exception as exc:
        route.note(f"this driver could not tell how it groups MiniMax H3's tiles ({type(exc).__name__}: {exc})")
    return None


def changed(fsm: Any, chunk: Any, sizes: list[int]) -> str | None:
    """Why the split ends before ``chunk``, or None while this driver would still group its tiles in ``sizes``.

    ``sizes`` were counted without the margin. They are the same with it, because ``room`` asked for 1 GiB and the price of
    a call then: the first is more than the largest groups and the margin need, the second more than what the loop holds.
    """
    try:
        if tiles_per_call(fsm, chunk, chunk.device, MARGIN_BYTES) == sizes:
            return None
    except Exception as exc:
        return f"this driver could not tell how it groups MiniMax H3's tiles ({type(exc).__name__}: {exc})"
    return ("less memory is free on this driver than when the split began, and ComfyUI could now decode fewer of "
            "MiniMax H3's tiles at a time")


def cleared(output_buffer: Any) -> None:
    """Write the picture's pages from the CPU before the first chunk, so that it takes its memory then and not chunk by chunk.

    This makes no copy from the GPU faster. ComfyUI's loop copies into a place that is not one piece of memory, and torch
    takes such a copy through a host buffer of its own (``joined_in_host_memory``).
    """
    if output_buffer is not None and output_buffer.device.type == "cpu":
        output_buffer.zero_()


@contextmanager
def joined_in_host_memory(fsm: Any, output_buffer: Any) -> Iterator[None]:
    """Give ComfyUI's loop each finished part in host memory while the block runs, all through one buffer.

    The loop copies a part from the GPU into its frames of the picture. They are not one piece of memory, so torch copies
    through a host buffer of its own, and with ``MIMALLOC_PURGE_DELAY=0`` that has new pages each time
    (vae_decode_host_memory.py). From here the loop copies on the CPU. The bytes are the same: ComfyUI's own
    ``_finalize_pixels`` has made the part on the GPU, and both copies keep its type. The buffer is free again for the next
    part, because the loop copies a part at once and keeps none; the check of the decoder's code admits no other loop.

    A picture that is not in host memory, or not in fp32 as the parts are, stays with ComfyUI's own copy. For
    ``--fp16-intermediates`` the GPU rounds there, and here the CPU would.
    """
    import torch

    from .vae_decode_plan import instance_attribute

    if output_buffer is None or output_buffer.device.type != "cpu" or output_buffer.dtype != torch.float32:
        yield
        return
    finalize, read = fsm._finalize_pixels, in_host_memory_in_turn()

    def finished(part: Any) -> Any:
        out = finalize(part)
        return read(out.contiguous().view(-1)).view(out.shape)

    with instance_attribute(fsm, "_finalize_pixels", finished):
        yield


def tiles_per_call(fsm: Any, latent: Any, device: Any, margin: int = 0) -> list[int]:
    """How many tiles this process would now put into each call of the decoder for ``latent``, in order.

    Nothing is decoded: the tiles have no channels, so they hold no value and
    take no memory. They lie on the decode ``device``, whose free memory counts.
    When ComfyUI's ``tiled_decode`` starts a row after the first, it holds the
    canvas and the strip that this row overlaps. Nothing is allocated for them
    here either, since that could fail or push weights out: ComfyUI's function
    runs with a reading that is less by their bytes, and by ``margin`` in every row.
    """
    import torch
    from comfy import model_management

    from .vae_decode_plan import h3_canvas_shape

    calls: list[int] = []
    held, readings = 0, 0

    def count(part: Any) -> Any:
        calls.append(int(part.shape[0]))
        return part

    def left(of: Any) -> int:
        nonlocal readings
        readings += 1
        return int(model_management.get_free_memory(of)) - held

    batch, _channels, frames, height, width = latent.shape
    ratio = int(fsm.vae_ratio)
    empty = torch.empty((batch, 0, frames, height, width), dtype=latent.dtype, device=device)
    loop = types.SimpleNamespace(vae_ratio=fsm.vae_ratio, _decode_pixels=count)
    stock = type(fsm)._decode_tile_row
    reading = types.SimpleNamespace(model_management=types.SimpleNamespace(get_free_memory=left))
    decode_row = types.FunctionType(stock.__code__, {**stock.__globals__, "comfy": reading}, stock.__name__,
                                    stock.__defaults__, stock.__closure__)
    starts, sizes, overlaps = fsm.split_tiles(height * ratio)
    columns = fsm.split_tiles(width * ratio)[:2]
    out, channels, length, lines, line = h3_canvas_shape(fsm, latent)
    line *= out * channels * length * latent.element_size()  # the bytes of one line of the canvas, over all its frames
    for row, (start, size) in enumerate(zip(starts, sizes, strict=True)):
        held = margin + (line * (lines + overlaps[row - 1]) if row else 0)
        for _tile in decode_row(loop, empty[..., start // ratio:(start + size) // ratio, :], *columns):
            pass
        if readings != row + 1:
            raise RuntimeError("ComfyUI did not read the free memory once for each row of tiles")
    return calls


def asked(request: dict[str, Any]) -> list[int]:
    """The driver's sizes, out of its request for a MiniMax H3 chunk."""
    sizes = request.get(FIELD)
    if type(sizes) is not list or not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise Decline("the request carries no readable list of the MiniMax H3 tiles the driver decodes in each call")
    return sizes


@contextmanager
def held_to(fsm: Any, sizes: list[int] | None) -> Iterator[None]:
    """Decline a chunk when the block decodes its tiles in other sizes than ``sizes``. None: a unit without such tiles.

    The first call that differs ends the decode. The count stands in front of
    ComfyUI's function during the block only, so the checks before each unit
    never meet it. What else is put in its place meanwhile stays there for them.
    """
    if sizes is None:
        yield
        return
    own, decode, expected = vars(fsm), fsm._decode_pixels, iter(sizes)

    def compare(here: int) -> None:
        there = next(expected, 0)
        if here != there:
            raise Decline(f"this host decodes MiniMax H3's tiles {here} at a time where the driver decodes them {there} "
                          "at a time, because another amount of memory is free here, and the result can round differently")

    def counted(part: Any) -> Any:
        compare(int(part.shape[0]))
        return decode(part)

    own["_decode_pixels"] = counted
    try:
        yield
    finally:
        if own.get("_decode_pixels") is counted:
            del own["_decode_pixels"]
    compare(0)  # and no call is left
