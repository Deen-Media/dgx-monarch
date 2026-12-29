"""Attached-mesh reset: shutdown + eviction semantics, no monarch needed."""

import re

import pytest

from topology_transition_helpers import _named_lease


def _idle_handle(mesh_mod, *, stop):
    import threading
    import types

    handle = mesh_mod.MeshHandle.__new__(mesh_mod.MeshHandle)
    handle.defunct = False
    handle.teardown_complete = False
    handle.replacement_blocked = None
    handle.setup_key = None
    handle.setup_generation = 0
    handle.setup_cleanup_state = None
    handle.sample_leases = {}
    handle.abandoned_sample_leases = {}
    handle.lock = threading.RLock()
    handle.procs = types.SimpleNamespace(stop=stop)
    return handle


def test_recycle_marks_defunct_and_evicts(monkeypatch):
    import threading
    import types

    from dgx_monarch import mesh as mesh_mod

    calls = []

    class _F:
        def get(self, timeout=None):
            return None

    handle = mesh_mod.MeshHandle.__new__(mesh_mod.MeshHandle)
    handle.defunct = False
    handle.setup_key = ("topo",)
    handle.lock = threading.RLock()
    handle.workers = types.SimpleNamespace(teardown_group=types.SimpleNamespace(
        call=lambda **flags: calls.append(("teardown", flags)) or _F()))
    handle.procs = types.SimpleNamespace(stop=lambda reason: calls.append("stop") or _F())
    monkeypatch.setattr(mesh_mod, "_MESHES", {("k",): handle})
    outcome = handle.recycle_detailed()
    assert outcome.status is mesh_mod.RecycleStatus.RECYCLED
    assert outcome.already_recycled is False
    assert outcome.as_dict()["ok"] is True
    # The stop frees the weights, so the workers are told to skip their unload.
    done = [("teardown", {"release_models": False}), "stop"]
    assert calls == done
    assert handle.setup_key is None
    # A second recycle succeeds as a no-op and does not stop the procs again.
    second = handle.recycle_detailed()
    assert second.ok is True
    assert second.already_recycled is True
    assert "Attached mesh" in second.detail
    assert calls == done
    assert handle.defunct is True
    assert mesh_mod._MESHES == {}  # evicted, so the next get_mesh spawns a fresh fleet


def test_recycle_reports_failure_when_proc_stop_raises(monkeypatch):
    import threading
    import types

    from dgx_monarch import mesh as mesh_mod

    class _F:
        def get(self, timeout=None):
            return None

    handle = mesh_mod.MeshHandle.__new__(mesh_mod.MeshHandle)
    handle.defunct = False
    handle.setup_key = None
    handle.lock = threading.RLock()

    def boom(reason):
        raise RuntimeError("stop hung")

    handle.procs = types.SimpleNamespace(stop=boom)
    monkeypatch.setattr(mesh_mod, "_MESHES", {("k",): handle})
    outcome = handle.recycle_detailed()
    assert outcome.status is mesh_mod.RecycleStatus.PROC_STOP_FAILED
    assert outcome.ok is False
    assert handle.defunct is True
    assert handle.replacement_blocked
    assert mesh_mod._MESHES == {("k",): handle}  # replacement over live procs is blocked
    assert handle.recycle() is False


def test_detailed_recycle_reports_active_lease_without_stopping_procs(monkeypatch):
    from dgx_monarch import mesh as mesh_mod

    stops = []
    handle = _idle_handle(
        mesh_mod, stop=lambda reason: stops.append(reason))
    handle.sample_leases = {7: 1}
    monkeypatch.setattr(mesh_mod, "_MESHES", {("k",): handle})

    outcome = handle._recycle_detailed_impl()

    assert outcome.status is mesh_mod.RecycleStatus.ACTIVE_WORK
    assert outcome.retryable is True
    assert outcome.ok is False
    assert stops == []
    assert handle.defunct is False


def test_a_reset_sent_while_an_interrupt_lands_waits_for_it(monkeypatch):
    """A Reset 3 ms after an interrupt was refused at once on the pair, though the
    interrupt landed 5 to 6 s later and a Reset then recycled. It
    waits for the interrupt, holding no lock, and then resets."""
    import threading
    import time

    from dgx_monarch import cancel_landing, mesh_rpc
    from dgx_monarch import mesh as mesh_mod

    class _Stop:
        def get(self, timeout=None):
            return None

    handle = _idle_handle(mesh_mod, stop=lambda reason: _Stop())
    interrupted = _named_lease(handle, 7, "render-1")
    monkeypatch.setattr(mesh_mod, "_MESHES", {("k",): handle})
    mesh_rpc.cancel_sample(handle, "render-1", 10.0, False, mesh_rpc.log)  # the user's interrupt
    started = time.monotonic()
    threading.Timer(0.4, interrupted.release).start()
    outcome = handle._recycle_detailed_impl()

    assert time.monotonic() - started >= 0.3
    assert outcome.status is mesh_mod.RecycleStatus.RECYCLED and handle.defunct is True
    # Not landed within its window: the refusal says the interrupt is on its way.
    stuck = _idle_handle(mesh_mod, stop=lambda reason: _Stop())
    _named_lease(stuck, 8, "render-2")
    monkeypatch.setattr(cancel_landing, "LANDING_S", 0.3)
    stuck.cancel_sample("render-2", wait=False)
    outcome = stuck._recycle_detailed_impl()
    assert outcome.status is mesh_mod.RecycleStatus.ACTIVE_WORK
    assert re.search(r"the interrupt this driver sent \d+ s ago has not landed yet", outcome.detail)
    # With no interrupt sent, the refusal keeps its words.
    quiet = _idle_handle(mesh_mod, stop=lambda reason: _Stop())
    quiet.sample_leases = {9: 1}
    assert "sample/result ownership" in quiet._recycle_detailed_impl().detail


def test_a_lease_taken_after_the_interrupt_is_never_laid_on_it(monkeypatch):
    """A render queued after the interrupt holds a lease the interrupt never touched:
    the Reset neither waits for it nor blames the interrupt."""
    import time

    from dgx_monarch import cancel_landing
    from dgx_monarch import mesh as mesh_mod

    class _Stop:
        def get(self, timeout=None):
            return None

    handle = _idle_handle(mesh_mod, stop=lambda reason: _Stop())
    old = _named_lease(handle, 7, "first")
    handle.cancel_sample("first", wait=False)
    assert cancel_landing.landing(handle)
    old.release()
    other = _named_lease(handle, 8, "second")
    started = time.monotonic()
    outcome = handle._recycle_detailed_impl()
    assert time.monotonic() - started < 0.5
    assert outcome.status is mesh_mod.RecycleStatus.ACTIVE_WORK
    assert "sample/result ownership" in outcome.detail and "interrupt" not in outcome.detail
    other.release()
    _named_lease(handle, 7, "third")
    _named_lease(handle, 7, "fourth")
    assert "interrupt" not in handle._recycle_detailed_impl().detail


def test_a_lease_on_the_same_setup_after_the_interrupted_render_retired_is_never_laid_on_it():
    """The interrupted render's lease retires, then the next render on the same setup
    takes one: the counts match the interrupt's again, but that lease is the new
    render's, so the Reset neither waits up to 15 s nor blames the interrupt."""
    import time

    from dgx_monarch import cancel_landing
    from dgx_monarch import mesh as mesh_mod

    class _Stop:
        def get(self, timeout=None):
            return None

    handle = _idle_handle(mesh_mod, stop=lambda reason: _Stop())
    interrupted = _named_lease(handle, 7, "first")
    handle.cancel_sample("first", wait=False)
    assert cancel_landing.landing(handle)
    interrupted.release()  # it landed; its lease retires through the real retirement
    assert handle.sample_leases == {}
    _named_lease(handle, 7, "second")
    started = time.monotonic()
    outcome = handle._recycle_detailed_impl()
    assert time.monotonic() - started < 0.5
    assert outcome.status is mesh_mod.RecycleStatus.ACTIVE_WORK
    assert "sample/result ownership" in outcome.detail and "interrupt" not in outcome.detail


def test_detailed_recycle_reports_rooted_rdma_job_as_active_work(monkeypatch):
    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch import rdma_read_job

    stops = []
    handle = _idle_handle(
        mesh_mod, stop=lambda reason: stops.append(reason))
    assert handle.sample_leases == {}
    monkeypatch.setattr(
        rdma_read_job,
        "pending_job_count_for_handle",
        lambda candidate: int(candidate is handle),
    )

    outcome = handle._recycle_detailed_impl()

    assert outcome.status is mesh_mod.RecycleStatus.ACTIVE_WORK
    assert outcome.retryable is True
    assert "sample/result ownership" in outcome.detail
    assert stops == []
    assert handle.defunct is False


def test_detailed_recycle_keeps_lock_contention_distinct_from_active_work():
    import threading

    from dgx_monarch import mesh as mesh_mod

    stops = []
    handle = _idle_handle(
        mesh_mod, stop=lambda reason: stops.append(reason))
    handle.lock = threading.Lock()
    handle.lock.acquire()
    try:
        outcome = handle._recycle_detailed_impl(lock_timeout_s=0.001)
    finally:
        handle.lock.release()

    assert outcome.status is mesh_mod.RecycleStatus.LIFECYCLE_BUSY
    assert outcome.retryable is True
    assert stops == []
    assert handle.defunct is False


def test_detailed_recycle_reports_active_render_session_without_stopping_procs(
        monkeypatch):
    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch import mesh_session

    stops = []
    handle = _idle_handle(
        mesh_mod, stop=lambda reason: stops.append(reason))
    monkeypatch.setattr(
        mesh_session,
        "require_mutation_authority",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            mesh_session.ConcurrentRenderSessionError(
                "another render session owns this mesh handle")),
    )

    outcome = handle._recycle_detailed_impl()

    assert outcome.status is mesh_mod.RecycleStatus.ACTIVE_WORK
    assert outcome.retryable is True
    assert "render session" in outcome.detail
    assert stops == []


@pytest.mark.parametrize("held_by", ["lease", "session", "lock", "cleanup", "unknown_stop", "no_time"])
def test_a_refused_reset_logs_the_sentence_its_reply_carries(monkeypatch, held_by):
    """The driver's log named the internal error while the panel showed another sentence,
    so the line for a refused Reset could not be found by the words the user read."""
    import contextlib
    import threading
    import time

    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch import mesh_recycle, mesh_session, mesh_teardown

    handle = _idle_handle(mesh_mod, stop=lambda reason: pytest.fail("a refused Reset stops nothing"))
    monkeypatch.setattr(mesh_mod, "_MESHES", {("k",): handle})
    lock, bound = contextlib.nullcontext(), contextlib.nullcontext()
    if held_by == "lease":
        handle.sample_leases = {7: 1}
    elif held_by == "session":
        def refuse(*_args, **_kwargs):
            raise mesh_session.ConcurrentRenderSessionError("another render session owns this mesh handle")
        monkeypatch.setattr(mesh_session, "require_mutation_authority", refuse)
    elif held_by in ("lock", "cleanup"):
        lock = handle.lock = threading.Lock()
        monkeypatch.setattr(mesh_teardown, "cleanup_running", lambda *_args: held_by == "cleanup")
    elif held_by == "unknown_stop":
        monkeypatch.setattr(mesh_mod.mesh_safety, "token_present", lambda token: token == id(handle))
    else:
        bound = mesh_recycle.recycle_deadline(time.monotonic() - 1.0)
    logged: list[str] = []
    for level in ("warning", "error"):
        monkeypatch.setattr(mesh_recycle.log, level, lambda text, *args: logged.append(text % args))

    with lock, bound:
        outcome = handle._recycle_detailed_impl(lock_timeout_s=0.001)

    assert not outcome.ok and len(logged) == 1, logged
    assert logged[0].startswith(outcome.detail)
    if held_by == "cleanup":
        assert "the driver is still stopping the previous Worker fleet" in logged[0]


def test_detailed_recycle_distinguishes_prior_unknown_from_new_stop_failure(
        monkeypatch):
    from dgx_monarch import mesh as mesh_mod

    stops = []
    prior = _idle_handle(
        mesh_mod, stop=lambda reason: stops.append(reason))
    monkeypatch.setattr(
        mesh_mod.mesh_safety, "token_present", lambda token: token == id(prior))
    outcome = prior._recycle_detailed_impl()
    assert outcome.status is mesh_mod.RecycleStatus.PRIOR_TEARDOWN_UNKNOWN
    assert stops == []

    class _TimedOut:
        def get(self, timeout=None):
            raise TimeoutError("no acknowledgement")

    failing = _idle_handle(
        mesh_mod,
        stop=lambda reason: stops.append(reason) or _TimedOut(),
    )
    monkeypatch.setattr(mesh_mod.mesh_safety, "token_present", lambda _token: False)
    monkeypatch.setattr(mesh_mod, "_MESHES", {("k",): failing})
    outcome = failing._recycle_detailed_impl()
    assert outcome.status is mesh_mod.RecycleStatus.PROC_STOP_TIMED_OUT
    assert outcome.retryable is False
    assert stops == ["dgx-monarch recycle"]
    assert failing.replacement_blocked


def test_clear_vram_node_busy_recycle_does_not_mutate_workers_or_driver(monkeypatch):
    import json
    import types

    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch.nodes import ops

    class _Handle:
        outcome = None

        def recycle_detailed(self):
            return self.outcome

        def call_all(self, *_args, **_kwargs):
            raise AssertionError("busy recycle must not issue worker RPCs")

    handle = _Handle()
    monkeypatch.setattr(ops, "ensure_live", lambda _handle: handle)
    monkeypatch.setattr(
        ops, "_free_driver_models",
        lambda _level: (_ for _ in ()).throw(
            AssertionError("busy recycle must not unload driver models")),
    )
    for status in (
        mesh_mod.RecycleStatus.ACTIVE_WORK,
        mesh_mod.RecycleStatus.LIFECYCLE_BUSY,
    ):
        handle.outcome = mesh_mod.RecycleOutcome(
            status, "recycle is busy", retryable=True)
        response = ops.DGXMonarchClearVRAM().clear(
            types.SimpleNamespace(handle=handle), "recycle", include_driver=True)
        payload = json.loads(response["result"][0])

        assert payload["recycle"]["status"] == status.value
        assert payload["recycle"]["retryable"] is True
        assert payload["driver"].startswith("not freed")


def test_clear_vram_recycle_forwards_exact_latent_after_resolved_handle_cleanup(monkeypatch):
    import types

    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch.nodes import ops, recycle_drain

    stale = object()
    replacement = types.SimpleNamespace(
        recycle_detailed=lambda: mesh_mod.RecycleOutcome(
            mesh_mod.RecycleStatus.RECYCLED, "done"))
    drained = []
    samples = {"samples": object(), "batch_index": [0]}
    monkeypatch.setattr(ops, "ensure_live", lambda handle: replacement if handle is stale else None)
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda *_fleet: drained.append(True))

    response = ops.DGXMonarchClearVRAM().clear(
        types.SimpleNamespace(handle=stale), "recycle", include_driver=False,
        samples=samples)

    assert response["result"][1] is samples
    assert drained == [True]
    assert ops.DGXMonarchClearVRAM.RETURN_TYPES == ("STRING", "LATENT")
    assert ops.DGXMonarchClearVRAM.RETURN_NAMES == ("status", "samples")


@pytest.mark.parametrize("attached", [
    "nothing", "a stopped fleet still cached", "a newer fleet", "a newer fleet not yet published",
    "a stop not confirmed", "a stopped fleet a cleanup may hold", "a fleet coming up", "a failed bring-up",
    "another file's fleet", "another file's fleet not yet published", "another file's fleet coming up"])
def test_clear_vram_recycle_starts_no_fleet_only_to_stop_it(monkeypatch, attached):
    """A re-queue whose sampler ComfyUI kept meets the fleet its last run stopped. With that stop confirmed the
    latent goes on at once, also with the Worker services down, and whatever another cluster file's fleet does;
    any other state of the node's own fleet resolves it first."""
    import types

    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch import reconcile_running
    from dgx_monarch.mesh_runtime import mesh_cache_key
    from dgx_monarch.nodes import ops, recycle_drain

    stopped = _idle_handle(mesh_mod, stop=lambda _reason: types.SimpleNamespace(get=lambda timeout: None))
    other = attached.startswith("another file's")
    key = mesh_cache_key("cluster.toml", "", True)
    for name, value in (("_MESHES", {key: stopped}), ("_MESH_PENDING", {}), ("_MESH_CREATING", {}),
                        ("_TRANSPORT_POISON", None)):
        monkeypatch.setattr(mesh_mod, name, value)
    assert stopped.recycle_detailed().ok and stopped.teardown_complete and mesh_mod._MESHES == {}
    config = stopped.config = types.SimpleNamespace(source="cluster.toml", hosts=("a",))
    if other:
        config = types.SimpleNamespace(source="other.toml", hosts=("b",))
        key = mesh_cache_key("other.toml", "", True)
    fresh = types.SimpleNamespace(config=config, defunct=False, teardown_complete=False,
                                  recycle_detailed=lambda: mesh_mod.RecycleOutcome(
                                      mesh_mod.RecycleStatus.RECYCLED, "done"))
    if attached in ("a newer fleet", "another file's fleet"):
        mesh_mod._MESHES[key] = fresh
    elif attached.endswith("fleet not yet published"):
        mesh_mod._MESH_PENDING[key] = fresh
    elif attached.startswith("a stopped fleet"):
        mesh_mod._MESHES[key] = types.SimpleNamespace(config=config, defunct=True, teardown_complete=True)
        if attached.endswith("a cleanup may hold"):
            monkeypatch.setattr(reconcile_running, "unfinished_abort", lambda _fleet: "a cleanup has not ended")
    elif attached == "a stop not confirmed":
        stopped.teardown_complete = False
    elif attached.endswith("fleet coming up"):
        mesh_mod._MESH_CREATING[key] = object()
    elif attached == "a failed bring-up":
        mesh_mod._TRANSPORT_POISON = "actor spawn failed: x"
    resolved: list = []
    monkeypatch.setattr(ops, "ensure_live", lambda handle: resolved.append(handle) or fresh)
    monkeypatch.setattr(recycle_drain, "drop_residency_memos", lambda *_fleet: None)
    samples = {"samples": object()}
    response = ops.DGXMonarchClearVRAM().clear(
        types.SimpleNamespace(handle=stopped), "recycle", include_driver=False, samples=samples)
    assert response["result"][1] is samples
    assert resolved == ([] if other or attached in ("nothing", "a stopped fleet still cached") else [stopped])


@pytest.mark.parametrize("level", ["soft", "hard"])
def test_only_recycle_skips_the_attach(monkeypatch, level):
    """``soft`` and ``hard`` ask a live fleet; the stopped one has no actor to answer."""
    import types

    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch.nodes import ops, pending_load_relief

    stopped = _idle_handle(mesh_mod, stop=lambda _reason: types.SimpleNamespace(get=lambda timeout: None))
    monkeypatch.setattr(mesh_mod, "_MESHES", {"mesh": stopped})
    assert stopped.recycle_detailed().ok
    asked: list = []
    fresh = types.SimpleNamespace(call_all=lambda *_args, **_kwargs: [])
    monkeypatch.setattr(pending_load_relief, "all_ranks_unload",
                        lambda handle, *_args, **_kwargs: asked.append(handle) or [])
    monkeypatch.setattr(ops, "ensure_live", lambda _handle: asked.append("ensure_live") or fresh)
    ops.DGXMonarchClearVRAM().clear(types.SimpleNamespace(handle=stopped), level, include_driver=False)
    assert asked[0] == "ensure_live"


def test_clear_vram_recycle_refuses_latent_forward_before_driver_cleanup(monkeypatch):
    import types

    from dgx_monarch import mesh as mesh_mod
    from dgx_monarch.nodes import ops, recycle_drain

    handle = types.SimpleNamespace(outcome=None)
    handle.recycle_detailed = lambda: handle.outcome
    monkeypatch.setattr(ops, "ensure_live", lambda _handle: handle)
    monkeypatch.setattr(
        ops, "_free_driver_models",
        lambda _level: (_ for _ in ()).throw(
            AssertionError("failed recycle must not unload driver models")),
    )
    monkeypatch.setattr(
        recycle_drain, "drop_residency_memos",
        lambda *_fleet: (_ for _ in ()).throw(
            AssertionError("failed recycle must not drain residency memos")),
    )

    for status in mesh_mod.RecycleStatus:
        if status is mesh_mod.RecycleStatus.RECYCLED:
            continue
        handle.outcome = mesh_mod.RecycleOutcome(status, "recycle failed")
        with pytest.raises(RuntimeError, match="cannot forward samples"):
            ops.DGXMonarchClearVRAM().clear(
                types.SimpleNamespace(handle=object()), "recycle", include_driver=True,
                samples={"samples": object(), "metadata": {"kept": True}})


def test_clear_vram_cache_callback_accepts_appended_samples():
    from dgx_monarch.nodes import ops

    assert str(ops.DGXMonarchClearVRAM.IS_CHANGED(
        object(), "recycle", include_driver=False, samples={"samples": object()})) == "nan"


def test_panel_presents_retryable_recycle_conflicts():
    from pathlib import Path

    panel = (Path(__file__).parents[1] / "web/js/dgx_monarch_panel.js").read_text()
    assert 'body.status === "active_work"' in panel
    assert 'actionState.recycle.label = "render session active; wait"' in panel
    assert 'body.status === "lifecycle_busy"' in panel
    assert 'actionState.recycle.label = "attached mesh changing; wait"' in panel
    assert 'actionState.recycle.label = "mesh outcome unknown; inspect"' in panel
    assert 'actionState.recycle.label = "request outcome unknown; inspect"' in panel
    assert "Persistent DGX Monarch worker services stay " in panel
    assert "Active work is refused " in panel
    assert "without stopping the mesh" in panel
