"""Setup-token dispatch authority and mutation dirty-latch regressions."""
from __future__ import annotations

import threading

import pytest

from dgx_monarch import mesh as mesh_mod
from dgx_monarch import mesh_setup
from dgx_monarch.mesh import MeshHandle
from dgx_monarch.nodes.render_session import RenderSession, mutation_render_session
from topology_transition_helpers import (
    _acks,
    _Endpoint,
    _Future,
    _handle,
    _ValueMesh,
    _Workers,
)


@pytest.mark.parametrize(
    "endpoint", ["setup", "teardown_group", "apply_worker_args", "sample"])
def test_generic_dispatch_refuses_lifecycle_internal_endpoints(endpoint):
    handle, _old, _new = _handle(_Workers([]))

    with pytest.raises(RuntimeError, match=r"lifecycle-internal|lease-bound"):
        handle.call_all(endpoint)


def test_setup_bound_dispatch_requires_and_accepts_exact_token():
    workers = _Workers([])
    workers.compute_sigmas = _Endpoint(_Future(_ValueMesh(["rank0", "rank1"])))
    handle, _old, _new = _handle(workers)

    with pytest.raises(RuntimeError, match="requires a SetupToken"):
        handle.call_all("compute_sigmas")
    token = mesh_setup.current_setup_token(handle)

    assert handle.call_all("compute_sigmas", setup_token=token) == ["rank0", "rank1"]
    assert len(workers.compute_sigmas.calls) == 1


def test_provenance_baseline_dispatch_requires_exact_setup_token():
    workers = _Workers([])
    workers.provenance_baseline = _Endpoint(
        _Future(_ValueMesh([
            {"rank": 0, "setup_generation": 1},
            {"rank": 1, "setup_generation": 1},
        ]))
    )
    handle, _old, _new = _handle(workers)

    with pytest.raises(RuntimeError, match="requires a SetupToken"):
        handle.call_all("provenance_baseline", 1)
    token = mesh_setup.current_setup_token(handle)

    assert handle.call_all(
        "provenance_baseline", token.generation, setup_token=token
    ) == [
        {"rank": 0, "setup_generation": 1},
        {"rank": 1, "setup_generation": 1},
    ]
    assert workers.provenance_baseline.calls == [((1,), {})]


def test_timed_out_mutation_latches_dirty_until_recycle():
    running = threading.Event()
    release = threading.Event()

    class TimedOutMutation:
        def get(self, timeout=None):
            raise TimeoutError("mutation completion remains unknown")

    class RunningEndpoint:
        def __init__(self):
            self.thread = None

        def call(self, *args, **kwargs):
            def remote():
                running.set()
                release.wait(timeout=1)

            self.thread = threading.Thread(target=remote)
            self.thread.start()
            assert running.wait(timeout=1)
            return TimedOutMutation()

    workers = _Workers([])
    endpoint = RunningEndpoint()
    workers.load_model = endpoint
    handle, _old, _new = _handle(workers)
    token = mesh_setup.current_setup_token(handle)

    with pytest.raises(TimeoutError, match="completion remains unknown"):
        handle.call_all(
            "load_model", "model.safetensors", {}, [], timeout_s=0.01,
            setup_token=token)

    assert running.is_set() and not release.is_set()
    state = handle.setup_cleanup_state
    assert state is not None
    assert state.outcome is mesh_setup.SetupCleanupOutcome.TIMEOUT_UNKNOWN
    assert state.phase == "load_model RPC completion"
    contender = RenderSession(timeout_s=0)
    with pytest.raises(mesh_setup.TopologyTransitionError):
        contender.bind(handle)
    release.set()
    endpoint.thread.join(timeout=1)


def test_timed_out_provenance_baseline_remains_read_only_and_clean():
    class TimedOutBaseline:
        def get(self, timeout=None):
            raise TimeoutError("baseline completion remains unknown")

    workers = _Workers([])
    workers.provenance_baseline = _Endpoint(TimedOutBaseline())
    handle, _old, _new = _handle(workers)
    token = mesh_setup.current_setup_token(handle)

    with pytest.raises(TimeoutError, match="baseline completion remains unknown"):
        handle.call_all(
            "provenance_baseline", token.generation,
            timeout_s=0.01, setup_token=token)

    assert handle.setup_cleanup_state is None
    contender = RenderSession(timeout_s=0)
    contender.bind(handle)
    contender.close()


def test_accepted_then_raised_mutation_dispatch_latches_dirty():
    accepted = []

    class AmbiguousEndpoint:
        def call(self, *args, **kwargs):
            accepted.append((args, kwargs))
            raise RuntimeError("dispatch return lost after acceptance")

    workers = _Workers([])
    workers.unload = AmbiguousEndpoint()
    handle, _old, _new = _handle(workers)

    with pytest.raises(RuntimeError, match="return lost"):
        handle.call_all("unload", timeout_s=1)

    assert len(accepted) == 1
    state = handle.setup_cleanup_state
    assert state is not None
    assert state.outcome is mesh_setup.SetupCleanupOutcome.REPORTED_FAILURE
    assert state.phase == "unload RPC completion"
    with pytest.raises(mesh_setup.TopologyTransitionError):
        RenderSession(timeout_s=0).bind(handle)


def test_mutation_latch_publication_interruption_clears_before_dispatch(
    monkeypatch,
):
    """When an interrupt lands just after the pre-dispatch latch is published, dispatch
    clears the latch before any send, retries an interrupted clear and re-raises the interrupt."""
    class StopNow(BaseException):
        pass

    class CleanupStop(BaseException):
        pass

    primary = StopNow("interrupted after mutation latch publication")
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(_ValueMesh([{}, {}])))
    handle, _old, _new = _handle(workers)
    original_setattr = MeshHandle.__setattr__
    armed = True

    def interrupt_after_dirty_publication(self, name, value):
        nonlocal armed
        original_setattr(self, name, value)
        if (
            self is handle
            and name == "setup_cleanup_state"
            and value is not None
            and value.outcome is mesh_setup.SetupCleanupOutcome.IN_PROGRESS
            and value.phase == "unload RPC completion"
            and armed
        ):
            armed = False
            raise primary

    monkeypatch.setattr(
        MeshHandle, "__setattr__", interrupt_after_dirty_publication)
    actual_clear = mesh_mod.mesh_rpc._clear_confirmed_mutation
    clear_calls = []

    def interrupt_first_clear(candidate, endpoint_name):
        clear_calls.append(True)
        if len(clear_calls) == 1:
            raise CleanupStop("first mutation latch clear interrupted")
        actual_clear(candidate, endpoint_name)

    monkeypatch.setattr(
        mesh_mod.mesh_rpc,
        "_clear_confirmed_mutation",
        interrupt_first_clear,
    )

    with pytest.raises(StopNow, match="mutation latch publication") as caught:
        handle.call_all("unload", timeout_s=1)

    assert caught.value is primary
    assert clear_calls == [True, True]
    assert any("latch clear attempt 1" in note for note in primary.__notes__)
    assert workers.unload.calls == []
    assert handle.setup_cleanup_state is None
    assert handle.call_all("unload", timeout_s=1) == [{}, {}]
    assert len(workers.unload.calls) == 1
    assert clear_calls == [True, True, True]
    assert handle.setup_cleanup_state is None


def test_successful_mutation_clear_interruption_retries_then_propagates(
    monkeypatch,
):
    """A completed RPC clears DIRTY before its clear interruption escapes."""
    class StopNow(BaseException):
        pass

    primary = StopNow("successful mutation latch clear interrupted")
    values = _ValueMesh([{}, {}])
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(values), _Future(values))
    handle, _old, _new = _handle(workers)
    actual_clear = mesh_mod.mesh_rpc._clear_confirmed_mutation
    clear_calls = []

    def interrupt_first_clear(candidate, endpoint_name):
        clear_calls.append(True)
        if len(clear_calls) == 1:
            raise primary
        actual_clear(candidate, endpoint_name)

    monkeypatch.setattr(
        mesh_mod.mesh_rpc,
        "_clear_confirmed_mutation",
        interrupt_first_clear,
    )

    with pytest.raises(StopNow, match="successful mutation latch clear") as caught:
        handle.call_all("unload", timeout_s=1)

    assert caught.value is primary
    assert clear_calls == [True, True]
    assert len(workers.unload.calls) == 1
    assert handle.setup_cleanup_state is None
    assert handle.call_all("unload", timeout_s=1) == [{}, {}]
    assert len(workers.unload.calls) == 2
    assert handle.setup_cleanup_state is None


def test_successful_mutation_ordinary_clear_failure_recovers_on_retry(
    monkeypatch,
):
    """A recovered ordinary clear failure must not replace RPC success."""
    values = _ValueMesh([{}, {}])
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(values), _Future(values))
    handle, _old, _new = _handle(workers)
    actual_clear = mesh_mod.mesh_rpc._clear_confirmed_mutation
    clear_calls = []

    def fail_first_clear(candidate, endpoint_name):
        clear_calls.append(True)
        if len(clear_calls) == 1:
            raise RuntimeError("first mutation latch clear failed")
        actual_clear(candidate, endpoint_name)

    monkeypatch.setattr(
        mesh_mod.mesh_rpc,
        "_clear_confirmed_mutation",
        fail_first_clear,
    )

    assert handle.call_all("unload", timeout_s=1) == [{}, {}]
    assert clear_calls == [True, True]
    assert len(workers.unload.calls) == 1
    assert handle.setup_cleanup_state is None
    assert handle.call_all("unload", timeout_s=1) == [{}, {}]
    assert len(workers.unload.calls) == 2
    assert handle.setup_cleanup_state is None


def test_successful_mutation_second_clear_cancellation_outranks_first_error(
    monkeypatch,
):
    """A later cancellation cannot be masked by an ordinary clear failure."""
    class StopNow(BaseException):
        pass

    primary = StopNow("second mutation latch clear cancelled")
    values = _ValueMesh([{}, {}])
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(values), _Future(values))
    handle, _old, _new = _handle(workers)
    actual_clear = mesh_mod.mesh_rpc._clear_confirmed_mutation
    clear_calls = []

    def fail_then_cancel(candidate, endpoint_name):
        clear_calls.append(True)
        if len(clear_calls) == 1:
            raise RuntimeError("first mutation latch clear failed")
        actual_clear(candidate, endpoint_name)
        if len(clear_calls) == 2:
            raise primary

    monkeypatch.setattr(
        mesh_mod.mesh_rpc,
        "_clear_confirmed_mutation",
        fail_then_cancel,
    )

    with pytest.raises(StopNow, match="second mutation latch clear") as caught:
        handle.call_all("unload", timeout_s=1)

    assert caught.value is primary
    assert clear_calls == [True, True]
    assert len(workers.unload.calls) == 1
    assert handle.setup_cleanup_state is None
    assert handle.call_all("unload", timeout_s=1) == [{}, {}]
    assert len(workers.unload.calls) == 2
    assert handle.setup_cleanup_state is None


def test_successful_mutation_falsey_first_cancellation_outranks_retry_error(
    monkeypatch,
):
    """A falsey cancellation remains authoritative when both clears fail."""
    class StopNow(BaseException):
        def __bool__(self):
            return False

    primary = StopNow("first mutation latch clear cancelled")
    retry = RuntimeError("second mutation latch clear failed")
    values = _ValueMesh([{}, {}])
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(values))
    handle, _old, _new = _handle(workers)
    failures = [primary, retry]
    clear_calls = []

    def fail_both_clears(_candidate, _endpoint_name):
        clear_calls.append(True)
        raise failures.pop(0)

    monkeypatch.setattr(
        mesh_mod.mesh_rpc,
        "_clear_confirmed_mutation",
        fail_both_clears,
    )

    with pytest.raises(StopNow) as caught:
        handle.call_all("unload", timeout_s=1)

    assert caught.value is primary
    assert clear_calls == [True, True]
    assert len(workers.unload.calls) == 1
    assert handle.setup_cleanup_state is not None
    assert handle.setup_cleanup_state.outcome is mesh_setup.SetupCleanupOutcome.IN_PROGRESS
    assert any(repr(retry) in note for note in primary.__notes__)


def test_successful_mutation_repeated_clear_errors_preserve_first(
    monkeypatch,
):
    """Two ordinary clear failures report the first and retain the latch."""
    primary = RuntimeError("first mutation latch clear failed")
    retry = ValueError("second mutation latch clear failed")
    values = _ValueMesh([{}, {}])
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(values))
    handle, _old, _new = _handle(workers)
    failures = [primary, retry]
    clear_calls = []

    def fail_both_clears(_candidate, _endpoint_name):
        clear_calls.append(True)
        raise failures.pop(0)

    monkeypatch.setattr(
        mesh_mod.mesh_rpc,
        "_clear_confirmed_mutation",
        fail_both_clears,
    )

    with pytest.raises(RuntimeError) as caught:
        handle.call_all("unload", timeout_s=1)

    assert caught.value is primary
    assert clear_calls == [True, True]
    assert len(workers.unload.calls) == 1
    assert handle.setup_cleanup_state is not None
    assert handle.setup_cleanup_state.outcome is mesh_setup.SetupCleanupOutcome.IN_PROGRESS
    assert any(repr(retry) in note for note in primary.__notes__)


def test_dirty_mutation_cannot_be_overwritten_inside_active_session():
    first = TimeoutError("first unload completion unknown")
    workers = _Workers([])
    workers.unload = _Endpoint(
        _Future(error=first),
        _Future(_ValueMesh([{}, {}])),
    )
    handle, _old, _new = _handle(workers)

    with mutation_render_session(handle):
        with pytest.raises(TimeoutError) as caught:
            handle.call_all("unload", timeout_s=0.01)
        original = handle.setup_cleanup_state
        with pytest.raises(mesh_setup.TopologyTransitionError):
            handle.call_all("unload", timeout_s=0.01)

    assert caught.value is first
    assert len(workers.unload.calls) == 1
    assert handle.setup_cleanup_state is original
    assert original is not None
    assert original.phase == "unload RPC completion"


def test_ambiguous_rpc_latch_retries_without_masking_primary(monkeypatch):
    primary = TimeoutError("mutation completion unknown")
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(error=primary))
    handle, _old, _new = _handle(workers)
    actual_latch = handle._latch_ambiguous_mutation
    calls = []

    def interrupt_first_latch(endpoint_name, timeout_s, exc):
        calls.append(True)
        if len(calls) == 1:
            raise KeyboardInterrupt("latch call interrupted")
        actual_latch(endpoint_name, timeout_s, exc)

    monkeypatch.setattr(handle, "_latch_ambiguous_mutation", interrupt_first_latch)

    with pytest.raises(TimeoutError) as caught:
        handle.call_all("unload", timeout_s=0.01)

    assert caught.value is primary
    assert calls == [True, True]
    assert handle.setup_cleanup_state is not None
    assert any("latch attempt 1" in note for note in primary.__notes__)


def test_mutation_is_pessimistically_dirty_before_ambiguous_latch_cleanup(
    monkeypatch,
):
    primary = TimeoutError("mutation completion unknown")
    workers = _Workers([])
    workers.unload = _Endpoint(_Future(error=primary))
    handle, _old, _new = _handle(workers)
    latch_calls = []

    def interrupt_every_latch(*_args):
        latch_calls.append(True)
        raise KeyboardInterrupt("latch cleanup interrupted")

    monkeypatch.setattr(
        handle, "_latch_ambiguous_mutation", interrupt_every_latch)

    with pytest.raises(TimeoutError) as caught:
        handle.call_all("unload", timeout_s=0.01)

    assert caught.value is primary
    assert latch_calls == [True, True]
    state = handle.setup_cleanup_state
    assert state is not None
    assert state.outcome is mesh_setup.SetupCleanupOutcome.IN_PROGRESS
    assert state.phase == "unload RPC completion"
    with pytest.raises(mesh_setup.TopologyTransitionError):
        RenderSession(timeout_s=0).bind(handle)


def test_ambiguous_rpc_logging_never_masks_published_dirty_state():
    primary = TimeoutError("mutation completion unknown")

    class BrokenLogger:
        @staticmethod
        def error(*_args, **_kwargs):
            raise KeyboardInterrupt("logger interrupted")

    workers = _Workers([])
    workers.unload = _Endpoint(_Future(error=primary))
    handle, _old, _new = _handle(workers)
    handle._latch_ambiguous_mutation = lambda endpoint, timeout, exc: (
        mesh_mod.mesh_rpc.latch_ambiguous_mutation(
            handle, endpoint, timeout, exc, logger=BrokenLogger()))

    with pytest.raises(TimeoutError) as caught:
        handle.call_all("unload", timeout_s=0.01)

    assert caught.value is primary
    assert handle.setup_cleanup_state is not None
    assert any("logging also failed" in note for note in primary.__notes__)


def test_setup_token_rejects_replaced_generation_before_send():
    workers = _Workers([_Future(_acks())])
    workers.compute_sigmas = _Endpoint(_Future(_ValueMesh(["rank0", "rank1"])))
    handle, _old, new = _handle(workers)
    token = mesh_setup.current_setup_token(handle)

    handle.ensure_setup(new, "TORCH_FLASH")

    with pytest.raises(mesh_setup.StaleSetupGenerationError):
        handle.call_all("compute_sigmas", setup_token=token)
    assert workers.compute_sigmas.calls == []


def test_setup_token_rejects_policy_drift_without_generation_change():
    workers = _Workers([])
    workers.compute_sigmas = _Endpoint(_Future(_ValueMesh(["rank0", "rank1"])))
    handle, _old, _new = _handle(workers)
    token = mesh_setup.current_setup_token(handle)
    handle.worker_args_key = (("slab_weights", "False"),)

    with pytest.raises(mesh_setup.StaleSetupGenerationError):
        handle.call_all("compute_sigmas", setup_token=token)
    assert workers.compute_sigmas.calls == []


def test_interrupted_policy_broadcast_invalidates_old_setup_token():
    class StopNow(BaseException):
        pass

    workers = _Workers([])
    workers.apply_worker_args = _Endpoint(_Future(error=StopNow()))
    workers.compute_sigmas = _Endpoint(_Future(_ValueMesh(["rank0", "rank1"])))
    handle, _old, _new = _handle(workers)
    token = mesh_setup.current_setup_token(handle)

    with pytest.raises(StopNow):
        handle.apply_worker_args({"slab_weights": False})

    assert handle.worker_args_key is None and handle.active_worker_args == {}
    assert handle.setup_cleanup_state is not None
    assert (
        handle.setup_cleanup_state.outcome
        is mesh_setup.SetupCleanupOutcome.INTERRUPTED
    )
    with pytest.raises(mesh_setup.TopologyTransitionError):
        handle.call_all("compute_sigmas", setup_token=token)
    assert workers.compute_sigmas.calls == []


def test_timed_out_policy_broadcast_latches_dirty_before_remote_completion():
    workers = _Workers([])
    workers.apply_worker_args = _Endpoint(
        _Future(error=TimeoutError("policy completion unknown")))
    handle, _old, _new = _handle(workers)

    with pytest.raises(TimeoutError, match="policy completion unknown"):
        handle.apply_worker_args({"slab_weights": False})

    assert handle.worker_args_key is None and handle.active_worker_args == {}
    state = handle.setup_cleanup_state
    assert state is not None
    assert state.outcome is mesh_setup.SetupCleanupOutcome.TIMEOUT_UNKNOWN
    with pytest.raises(mesh_setup.TopologyTransitionError):
        RenderSession(timeout_s=0).bind(handle)


def test_interrupted_policy_restore_does_not_mask_body_failure():
    class StopNow(BaseException):
        pass

    workers = _Workers([])
    workers.apply_worker_args = _Endpoint(
        _Future(_ValueMesh([{}, {}])), _Future(error=StopNow()))
    handle, _old, _new = _handle(workers)

    with pytest.raises(RuntimeError, match="render root failure"):
        with handle.temporary_worker_args({}, {"slab_weights": False}):
            raise RuntimeError("render root failure")

    assert handle.worker_args_key is None and handle.active_worker_args == {}


def test_watch_delivery_ends_at_first_matching_poll_and_never_leaks_keyword(monkeypatch):
    from types import SimpleNamespace

    from dgx_monarch import delivery_faults, mesh_helpers, restart_reattach

    class _StepFuture:
        def __init__(self, steps, on_step=None):
            self._steps = list(steps)
            self._on_step = on_step
            self.calls = 0

        def get(self, timeout=None):
            del timeout
            self.calls += 1
            if self._on_step is not None:
                self._on_step(self.calls)
            if not self._steps:
                raise AssertionError("unexpected extra poll step")
            nxt = self._steps.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    addr = "tcp://192.0.2.10:26600"
    other = "tcp://192.0.2.11:26600"
    uid = "mesh-uid-1"

    def _make_handle(future, *, with_config=True, mesh_name="dgxm_worker-mesh-uid-1"):
        workers = _Workers([])
        workers.provenance_baseline = _Endpoint(future)
        if mesh_name is not None:
            workers._name = _Future(mesh_name)
        handle, _old, _new = _handle(workers)
        handle.config = (
            SimpleNamespace(hosts=(SimpleNamespace(name="spark-a", address=addr),))
            if with_config else None
        )
        return handle, workers

    delivery_faults.clear()
    try:
        monkeypatch.setattr(delivery_faults, "POLL_S", 0.01)
        monkeypatch.setattr(mesh_helpers, "get_off_loop", lambda fut, timeout_s: fut.get(timeout=timeout_s))

        # 1. Matching delivery failure recorded during first poll ends immediately without keyword leakage.
        fut1 = _StepFuture(
            [TimeoutError("step1")],
            on_step=lambda n: n == 1 and assert_recorded(
                f"undeliverable message to {addr} dgxm_worker<{uid}>"),
        )

        def assert_recorded(text):
            assert delivery_faults.record(text) is True

        h1, w1 = _make_handle(fut1)
        tok1 = mesh_setup.current_setup_token(h1)
        with pytest.raises(delivery_faults.WorkerDeliveryError, match="provenance_baseline"):
            h1.call_all("provenance_baseline", tok1.generation, timeout_s=600.0,
                        setup_token=tok1, watch_delivery=True)
        assert fut1.calls == 1
        assert w1.provenance_baseline.calls == [((tok1.generation,), {})]

        # 2. Unrelated delivery events recorded DURING polling (after since) do not stop the call.
        delivery_faults.clear()

        def record_unrelated(n):
            if n == 1:
                assert_recorded(f"undeliverable message to {other} dgxm_worker<{uid}>")
                assert_recorded(f"undeliverable message to {addr} dgxm_worker<other-uid>")

        fut2 = _StepFuture(
            [TimeoutError("step1"), _ValueMesh([{"rank": 0}, {"rank": 1}])],
            on_step=record_unrelated,
        )
        h2, w2 = _make_handle(fut2)
        tok2 = mesh_setup.current_setup_token(h2)
        assert h2.call_all("provenance_baseline", tok2.generation, timeout_s=600.0,
                           setup_token=tok2, watch_delivery=True) == [{"rank": 0}, {"rank": 1}]
        assert fut2.calls == 2
        assert w2.provenance_baseline.calls == [((tok2.generation,), {})]

        # 3. Absent metadata (no watched hosts or unreadable mesh uid) falls back cleanly.
        fut3 = _StepFuture([_ValueMesh([{"rank": 0}, {"rank": 1}])])
        h3, w3 = _make_handle(fut3, with_config=False)
        tok3 = mesh_setup.current_setup_token(h3)
        assert h3.call_all("provenance_baseline", tok3.generation, timeout_s=600.0,
                           setup_token=tok3, watch_delivery=True) == [{"rank": 0}, {"rank": 1}]
        assert w3.provenance_baseline.calls == [((tok3.generation,), {})]

        fut4 = _StepFuture([_ValueMesh([{"rank": 0}, {"rank": 1}])])
        h4, _w4 = _make_handle(fut4, mesh_name="not-a-worker-mesh")
        tok4 = mesh_setup.current_setup_token(h4)
        assert h4.call_all("provenance_baseline", tok4.generation, timeout_s=600.0,
                           setup_token=tok4, watch_delivery=True) == [{"rank": 0}, {"rank": 1}]

        # 4. Non-allowlisted endpoints (including load_model, cancel_sample, and ack_latent_handoff)
        #    refuse watch_delivery so mutating or ownership calls never route through restart watching.
        workers_m = _Workers([])
        workers_m.load_model = _Endpoint(_Future(_ValueMesh([{}])))
        workers_m.cancel_sample = _Endpoint(_Future(_ValueMesh([{}])))
        workers_m.ack_latent_handoff = _Endpoint(_Future(_ValueMesh([{}])))
        h_mut, _old_m, _new_m = _handle(workers_m)
        tok_m = mesh_setup.current_setup_token(h_mut)
        for ep_name, ep_args, ep_kw in (
            ("load_model", ("m.safetensors", {}, []), {"setup_token": tok_m}),
            ("cancel_sample", ("rid-1",), {}),
            ("ack_latent_handoff", (1, "tok-1"), {}),
            ("custom_unknown", (), {}),
        ):
            with pytest.raises(ValueError, match="approved read-only endpoints"):
                h_mut.call_all(ep_name, *ep_args, watch_delivery=True, **ep_kw)
        assert workers_m.load_model.calls == []
        assert workers_m.cancel_sample.calls == []
        assert workers_m.ack_latent_handoff.calls == []

        # 5. SupervisionError: full restart raises WorkerDeliveryError unevicted; partial restart evicts and re-raises.
        class _FakeSupervision(RuntimeError):
            pass

        monkeypatch.setattr(restart_reattach, "_supervised", lambda exc: isinstance(exc, _FakeSupervision))
        monkeypatch.setattr(restart_reattach, "read_moves", lambda *_a, **_k: restart_reattach.Moves(moved=(addr,)))
        fut5 = _StepFuture([_FakeSupervision("actor died")])
        h5, _w5 = _make_handle(fut5)
        tok5 = mesh_setup.current_setup_token(h5)
        with pytest.raises(delivery_faults.WorkerDeliveryError, match="provenance_baseline") as raised5:
            h5.call_all("provenance_baseline", tok5.generation, timeout_s=600.0,
                        setup_token=tok5, watch_delivery=True)
        assert "Nothing was loaded" not in str(raised5.value)
        assert getattr(raised5.value, "moves", None).verdict == restart_reattach.ALL
        assert h5.defunct is False

        monkeypatch.setattr(
            restart_reattach, "read_moves",
            lambda *_a, **_k: restart_reattach.Moves(moved=(addr,), kept=(other,)),
        )
        fut6 = _StepFuture([_FakeSupervision("partial restart")])
        h6, _w6 = _make_handle(fut6)
        tok6 = mesh_setup.current_setup_token(h6)
        evicted: list[BaseException] = []
        monkeypatch.setattr(mesh_helpers, "mark_defunct_preserving_primary",
                            lambda _h, exc, **_k: evicted.append(exc))
        with pytest.raises(_FakeSupervision, match="partial restart"):
            h6.call_all("provenance_baseline", tok6.generation, timeout_s=600.0,
                        setup_token=tok6, watch_delivery=True)
        assert len(evicted) == 1
    finally:
        delivery_faults.clear()
