"""The slab-lifetime isolation reset that store and slab suites call, from a
fixture or mid-test before a second load, to clear the retained-failed-load
bookkeeping in dgx_monarch.actor.slab_lifetime. Each global returns to its
value at import. Also the arena's descriptors, recorded on any Python build:
some, uv's among them, lack os.memfd_create, and the arena then calls the C
library's own.
"""
from __future__ import annotations

import os


def reset_slab_lifetime(monkeypatch):
    """Zero the retained-failed-load bookkeeping slab_lifetime owns."""
    from dgx_monarch.actor import slab_lifetime

    monkeypatch.setattr(slab_lifetime, "_RETAINED_FAILED_LOAD_SLABS", [])
    monkeypatch.setattr(slab_lifetime, "_RETAINED_FAILED_LOAD_RESOURCES", [])
    monkeypatch.setattr(slab_lifetime, "_FAILED_LOAD_CLEANUP_POISONED", False)
    monkeypatch.setattr(slab_lifetime, "_PROVISIONAL_CLEAR_WHEN_EMPTY", False)
    monkeypatch.setattr(slab_lifetime, "_OWNERSHIP_LOST", False)


def without_python_memfd(monkeypatch):
    """This Python as uv builds it: no os.memfd_create and no os.MFD_CLOEXEC."""
    monkeypatch.delattr(os, "memfd_create", raising=False)
    monkeypatch.delattr(os, "MFD_CLOEXEC", raising=False)


def record_memfds(monkeypatch) -> list[int]:
    """Each descriptor an arena makes from here on, by the function this Python gives it."""
    from dgx_monarch.actor import slab_arena

    created: list[int] = []

    def recording(healthy):
        def create(*args):
            fd = healthy(*args)
            created.append(fd)
            return fd

        return create

    if hasattr(os, "memfd_create"):
        monkeypatch.setattr(os, "memfd_create", recording(os.memfd_create))
    else:
        from_libc = recording(slab_arena._memfd_from_libc())
        monkeypatch.setattr(slab_arena, "_memfd_from_libc", lambda: from_libc)
    return created
