"""Queue evidence shared by both guards on a Studio update stop."""
from __future__ import annotations

from contextlib import AsyncExitStack
from ipaddress import ip_address
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .contracts import StudioError

if TYPE_CHECKING:
    from .comfy import ComfyClient

DRIVER_BUSY = ("ComfyUI has {running} running and {queued} queued prompts, so Studio did not stop it and nothing "
               "changed; review the update again once its queue is empty.")
DRIVER_UNREAD = ("Studio could not read ComfyUI's queue, so it did not stop the driver and nothing changed; review "
                 "the update again once ComfyUI answers, or stop the driver service yourself first.")


class QueueRefusal(StudioError):
    """The update has not issued a stop."""

    def __init__(self, message: str = DRIVER_UNREAD):
        super().__init__("update_driver_busy", message, 409)


def _destination(origin: str, identity: dict[str, Any]) -> tuple[str | None, int]:
    """A numeric URL already fixes the peer. Pin localhost to one reviewed family."""
    parts = urlsplit(origin)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    listen = identity.get("config", {}).get("listen")
    if not listen or listen["scheme"] != parts.scheme or listen["port"] != port:
        raise QueueRefusal()
    host = parts.hostname or ""
    candidates = ("127.0.0.1", "::1") if host == "localhost" else (host,)
    for candidate in candidates:
        target = ip_address(candidate)
        for address in listen["addresses"]:
            try:
                bound = ip_address(address)
            except ValueError:
                continue  # A listen name alone does not prove a family.
            # The unit inspection already checks local ownership for wildcard listeners.
            if bound == target or (bound.is_unspecified and bound.version == target.version):
                return (candidate if host == "localhost" else None), port
    raise QueueRefusal()


async def check_initial_queue(client: ComfyClient | None, origin: str, identity: dict[str, Any]) -> None:
    import aiohttp

    try:
        async with AsyncExitStack() as responses:
            await require_idle(client, origin, identity, responses)
    except (aiohttp.ClientError, OSError, RuntimeError) as exc:
        raise QueueRefusal() from exc


async def require_idle(client: ComfyClient | None, origin: str, identity: dict[str, Any], stack: AsyncExitStack,
                       *, worker: bool = False) -> None:
    # A Monarch render stays in queue_running until the prompt ends.
    import aiohttp

    from .comfy import ComfyClient, loopback_session

    if client is None or client.origin != origin:
        raise QueueRefusal()
    try:
        peer, port = _destination(origin, identity)
        if peer is not None:
            # Reusing a localhost pool could select an existing connection to another listener.
            if not worker and (client.session is None or client.session.closed):
                raise QueueRefusal()
            client = ComfyClient(origin)
            client.session = await stack.enter_async_context(loopback_session(peer, port))
        elif worker:
            client.session = await stack.enter_async_context(aiohttp.ClientSession())
        queue = await stack.enter_async_context(client.update_queue())
    except (aiohttp.ClientError, ValueError, OSError, RuntimeError, OverflowError) as exc:
        raise QueueRefusal() from exc
    running = queue.get("queue_running") if isinstance(queue, dict) else None
    pending = queue.get("queue_pending") if isinstance(queue, dict) else None
    if not isinstance(running, list) or not isinstance(pending, list):
        raise QueueRefusal()
    if running or pending:
        raise QueueRefusal(DRIVER_BUSY.format(running=len(running), queued=len(pending)))
