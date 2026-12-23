"""One HTTP opener for the ``dgxm`` commands' reads of ComfyUI, which never go through a proxy.

``urllib.request.urlopen`` follows ``http_proxy`` for a loopback address too,
unless ``no_proxy`` names it. The proxy then answers in ComfyUI's place: its
403 or 404 reads as the driver's own, and a running driver looks absent. An
address given with ``--host`` is read the same way.
"""
from __future__ import annotations

import urllib.request
from typing import Any

# Process lifetime, read-only after import: urllib's default handlers and an empty proxy table.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def urlopen(url: str | urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen`` without the environment's proxy: same response, same errors."""
    return _DIRECT.open(url, timeout=timeout)
