"""An unchanged pread shim must keep the identity first returned to a reader."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import pytest

from dgx_monarch.actor import dual_open, pread_backend
from dgx_monarch.mesh_safety import ArtifactBindingError


@pytest.fixture
def reader(monkeypatch):
    def original(path, *, backend):
        pytest.fail("generation and pin verification must never invoke the loader")

    memory = SimpleNamespace(aimdo_enabled=False)
    module = SimpleNamespace(safe_open=original)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(memory_management=memory))
    monkeypatch.setitem(sys.modules, "comfy.memory_management", memory)
    monkeypatch.setitem(sys.modules, "safetensors", module)
    monkeypatch.setattr(pread_backend, "log", SimpleNamespace(info=lambda *args: None))
    monkeypatch.setattr(pread_backend, "_installed", WeakKeyDictionary())
    monkeypatch.setattr(dual_open, "_files", SimpleNamespace())
    state = SimpleNamespace(module=module, original=original, before_return=None, candidates=[], checks=[])

    def candidate(size):
        assert size == 16
        value = f"{len(state.candidates) + 1:032x}"
        state.candidates.append(value)
        # The caller already saw an empty generation. Finish another lookup
        # before the caller can publish this candidate.
        callback, state.before_return = state.before_return, None
        if callback is not None:
            callback()
        return value

    monkeypatch.setattr(pread_backend, "secrets", SimpleNamespace(token_hex=candidate))
    pread_backend._enable_pread_backend()
    assert module.safe_open is not original
    return state


def _pin(reader, identity):
    def verify(number, alias):
        reader.checks.append((number, alias))

    pin = dual_open.Pin(SimpleNamespace(verify=verify), identity)
    pin.fd, pin.alias = 7, "synthetic"
    return pin


def _overlap(reader):
    shim = reader.module.safe_open
    first = []

    def ordinary_load():
        identity = dual_open._backend()
        assert identity is not None and identity == dual_open._backend()
        first.append(identity)

    reader.before_return = ordinary_load
    prequote = dual_open._backend()
    assert reader.module.safe_open is shim
    assert len(first) == 1 and prequote is not None
    return first[0], prequote


def test_overlapping_first_lookups_return_the_same_generation(reader):
    first, prequote = _overlap(reader)
    assert (prequote, pread_backend.generation()) == (first, first)


def test_overlapping_prequote_keeps_the_first_load_identity_valid(reader):
    # Check the consumer separately so a bad return value cannot hide the
    # effect on an ordinary load that already selected its backend.
    first, _ = _overlap(reader)
    _pin(reader, first).verify()
    assert reader.checks == [(7, "synthetic")]


def test_an_initialized_reader_keeps_its_generation_without_another_candidate(reader):
    first = dual_open._backend()
    assert first is not None
    pin = _pin(reader, first)
    reader.before_return = lambda: pytest.fail("an initialized shim requested a new generation")
    pread_backend._enable_pread_backend()
    assert dual_open._backend() == first
    pin.verify()
    assert reader.checks == [(7, "synthetic")]


def test_reinstalling_over_the_same_original_invalidates_the_previous_identity(reader):
    previous = reader.module.safe_open
    first = dual_open._backend()
    assert first is not None
    pin = _pin(reader, first)
    pread_backend._disable_pread_backend()
    assert reader.module.safe_open is reader.original and dual_open._backend() is None
    pread_backend._enable_pread_backend()
    assert reader.module.safe_open is not previous
    assert reader.module.safe_open._dgxm_orig is reader.original
    current = dual_open._backend()
    assert current is not None and current != first
    with pytest.raises(ArtifactBindingError):
        pin.verify()
    assert not reader.checks
    _pin(reader, current).verify()
    assert reader.checks == [(7, "synthetic")]
