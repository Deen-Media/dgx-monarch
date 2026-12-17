"""A resident fits on both ranks even when neither could load the file again."""
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, capacity_fit, mesh_safety, quote_wait
from dgx_monarch.actor import actor_footprint, capacity_quote, model_store, worker_capacity
from quote_slot_helpers import quote_slots
from test_capacity_agreement import _FakeHandle, _Store, _worker

_NAME = "resident.safetensors"
_PATH = f"diffusion_models/{_NAME}"
_SIZE = 60 << 30
_AVAILABLE = _SIZE // 2


class _Condition:
    """The scheduler runs each reader inline, including nested publication."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def notify(self):
        pass

    notify_all = notify


def _virtual_checkpoint(patch):
    def resolve(kind, name):
        assert (kind, name) == ("diffusion_models", _NAME)
        return _PATH

    def options(raw):
        assert raw == {}
        return {}

    def size(path):
        assert path == _PATH
        return _SIZE

    metadata = SimpleNamespace(path=SimpleNamespace(exists=lambda path: path == _PATH, getsize=size))
    patch.setattr(capacity_quote, "os", metadata)
    patch.setattr(capacity_fit, "os", metadata)
    patch.setattr(model_store, "resolve_model_path", resolve)
    patch.setattr(model_store, "_to_comfy_model_options", options)
    patch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    patch.setattr(mesh_safety, "mem_available_bytes", lambda: _AVAILABLE)
    patch.setattr(capacity_quote.capacity_memory, "read_meminfo", lambda: {"Shmem": 0})
    patch.setattr(capacity_quote, "comfy_managed_active", lambda: False)
    patch.setattr(capacity_quote, "compile_dit_active", lambda: False)
    patch.setattr(actor_footprint, "arena_bytes", lambda: 0)
    patch.setattr(worker_capacity, "_pinned_staging", lambda: False)
    patch.setattr(worker_capacity, "_host", lambda: "local")


def _header(path):
    assert path == _PATH
    return SimpleNamespace(tensors={})


def _unexpected_header(path):
    pytest.fail(f"reuse attempted a fresh header read for {path}")


@pytest.mark.parametrize("slab_weights,residency", [(False, "stock"), (True, "slab")])
def test_resident_quote_reuses_without_load(monkeypatch, slab_weights, residency):
    _virtual_checkpoint(monkeypatch)
    monkeypatch.setattr(capacity_fit, "read_safetensors_header", _header)
    fresh = capacity_fit.slab_load_fit(_PATH, {}) if slab_weights else capacity_fit.stock_load_fit(_PATH, {})
    assert fresh.applies and not fresh.fits
    assert fresh.avail_bytes == _AVAILABLE < fresh.required_bytes
    monkeypatch.setattr(capacity_fit, "read_safetensors_header", _unexpected_header)

    monkeypatch.setattr(quote_wait, "os", SimpleNamespace(getpid=lambda: 1))
    monkeypatch.setattr(quote_wait, "threading", SimpleNamespace(Condition=_Condition))
    quote_slots(monkeypatch)
    outcomes = []
    monkeypatch.setattr(capacity_agreement, "log", SimpleNamespace(
        info=lambda _format, outcome, _rows: outcomes.append(outcome)))

    model = {"unet_name": _NAME, "options": {}, "loras": []}
    handle = _FakeHandle(2, {})
    send = handle._send

    def quote(rank, request):
        assert request["specs"] == [dict(model, slot="cond")]
        assert request["rescue_consent"] is None
        snapshot = {
            "cond": {"request_key": repr((_NAME, (), (), None)), "quant": None, "residency": residency},
            "uncond": None, "cleanup_failed_slots": [],
            "failed_load_cleanup_pending": False, "retained_failed_load_slabs": 0,
        }
        store = _Store(slab_weights=slab_weights, snapshot=snapshot)
        envelope = worker_capacity.quote(_worker(rank=rank, store=store), request)
        assert (envelope["rank"], envelope["world"], envelope["setup"]) == (rank, 2, True)
        row, = envelope["quotes"]
        assert row["would_load"] == "reuse", row["reason"]
        assert row["holds_resident"]["cond"] == residency
        assert row["verdict"] == "fits", row["reason"]
        assert row["use_slab"] is slab_weights and row["priced"] is False
        assert row["checkpoint_bytes"] == _SIZE
        block = row["slab_measured" if slab_weights else "measured"]
        assert block["probe"] == capacity_quote.PROBE_REUSE
        assert block["required_bytes"] == 0
        assert block["headroom_bytes"] == block["mem_available_bytes"] == _AVAILABLE
        handle.replies[rank] = envelope
        return send(rank, request)

    handle._send = quote
    capacity_agreement.agree_sample(handle, {"model": model})
    assert set(handle.replies) == {0, 1}
    assert outcomes == ["admitted"]
