"""The words that come before every Worker restart this package advises.

``dgxm restart``, ``dgxm up`` and ``dgxm install-service``, which restart a loop
that already runs, and the restart in a plain ``dgxm update`` end every actor on
every host, whoever started it, and another ComfyUI may be rendering on the same
Workers. Advice to run one of them therefore names those renders first, unless no
Worker can be running then.
``dgxm update --verify`` needs no such words: it refuses while an actor runs.
"""
from __future__ import annotations

OTHERS_FIRST = "finish or stop every other render on these Workers"
RESTART = f"{OTHERS_FIRST}, then run `dgxm restart`"
START = f"{OTHERS_FIRST}, then run `dgxm up`"
