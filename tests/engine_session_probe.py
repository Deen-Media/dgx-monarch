"""The session command in a process of its own, with the small MAGI-2 in the place of the published one.

Its arguments are those of the command. SIGNAL_AT=COUNT:NAME sends this process a
signal when the job asks for the COUNT-th time whether it shall stop: before
every layer, after the last step and before every frame. Started as a script by
tests/test_engine_session_ends.py, and by hand for a run on a GPU; it runs as
soon as it is loaded, so nothing imports it.
"""
from __future__ import annotations

import os
import signal
import sys

from dgx_monarch.engine.session import command, watch
from engine_session_helpers import put_small_magi2_in_place

put_small_magi2_in_place(setattr)
if given := os.environ.get("SIGNAL_AT"):
    count, name = given.split(":")
    real, asked = watch.Watch.asked, []

    def counted(self: watch.Watch) -> bool:
        asked.append(1)
        if len(asked) == int(count):
            os.kill(os.getpid(), signal.Signals[name])
        return real(self)

    watch.Watch.asked = counted  # type: ignore[method-assign]
sys.exit(command.main())
