"""The Worker's I/O thread: slow lock-free reads, off the actor's event loop.

torchmonarch runs a ``@concurrent_endpoint`` body as a task on the actor's
event loop, and the body runs there until its first ``await``; a plain
``@endpoint`` holds the loop until it returns. ``cancel_sample``,
``renew_client_lease`` and ``ack_latent_handoff`` run on that same loop. So a
read that blocks inside an endpoint body (a checkpoint header or the family
memo on slow storage, ``nvidia-smi`` under its 3 s timeout, the source-tree
hash of the first ``status``) would hold cancel, the lease heartbeat and the
RDMA acknowledgement behind it.

``artifact_identity``, ``capacity_quote`` and ``status`` therefore hand their
bodies to this thread and await them. It is one thread per actor, so those
three still run one at a time among themselves, as they did on the loop, and
the caches they share see no new concurrency; beside the GPU thread they run
as before. The thread is made at first use, so an actor that never answers
one of them makes none.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
from typing import Any

_ATTR = "_io_exec"


def executor(worker: Any) -> concurrent.futures.ThreadPoolExecutor:
    """This actor's I/O thread, made at first use (only the loop thread calls this)."""
    pool = getattr(worker, _ATTR, None)
    if pool is None:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="dgxm-io")
        setattr(worker, _ATTR, pool)
    return pool


async def off_loop(worker: Any, fn: Any, *args: Any) -> Any:
    """Run ``fn(*args)`` on the I/O thread, in this actor's context, and await it.

    run_in_executor does not copy contextvars; the copy is the one
    asyncio.to_thread makes, as ``GPUWorker._on_gpu`` does for the GPU thread.
    """
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    return await loop.run_in_executor(executor(worker), functools.partial(ctx.run, fn, *args))
