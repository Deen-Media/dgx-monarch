"""A Cancel that meets a submit ends as ComfyUI's own interrupt.

The progress monitor sends a Cancel to the Workers as soon as the submit starts
it, before the sample is sent. The price round of a pair that may bake in place
then refuses, because its render is already cancelled, and the refusal's words
speak of changed files. ComfyUI would report a failed node, and Studio a failed
job, for a render the user stopped.

Two errors stay what they are, because the session's owner acts on them by their
type: a lost fleet, in a session that a KSampler Pipeline or an identity check
holds, and a class-tagged refusal in an identity check.

CPU only: a stand-in for ComfyUI's flag, no Monarch and no Worker. The lost fleets
come from the rigs of test_quote_refusal_pipeline and test_restart_reattach, the
identity checks from those of test_gate_fsdp_proof.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import comfy_interrupt_helpers
import dgx_monarch.nodes.common as common
import dgx_monarch.nodes.render_submit as submit_mod
from dgx_monarch import capacity_agreement, mesh_setup, restart_reattach, telemetry
from dgx_monarch import mesh as mesh_mod
from dgx_monarch.actor import dual_bake_receipts
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes import gate, gate_identity, gate_session, pending
from dgx_monarch.nodes.pending import PendingRenderHandoff
from dgx_monarch.nodes.render_session import RenderSession
from gate_orchestration_helpers import (
    _clear_process_gate_verdicts,  # noqa: F401  # an autouse fixture
    _cross_mode_rig,
    _run,
)
from render_sessions_helpers import _real_handle, _stub_direct_submit
from test_gate_fsdp_proof import _capture_retractions, _ceremony, _class_p_card, _sol_attn_card
from test_quote_refusal_pipeline import _abort_record, _refused_for_a_lost_worker, _Run
from test_quote_refusal_stop import _quote_refusal
from test_restart_reattach import (
    SOURCE,
    _check_error,
    _delivery_error,
    _pinned_rig,
    _pinned_submit,
    driver,  # noqa: F401  # a fixture, used by name
)

_READS_THE_FLAG = pending._throw_if_comfy_interrupted


def _flag(monkeypatch) -> comfy_interrupt_helpers.InterruptFlag:
    """ComfyUI's flag, read as in production: the shared submit stand-ins leave the reading out."""
    monkeypatch.setattr(pending, "_throw_if_comfy_interrupted", _READS_THE_FLAG)
    return comfy_interrupt_helpers.install(monkeypatch)


class _Submit:
    """The real submit up to its dispatch, which raises ``failure`` after an optional Cancel."""

    def __init__(self, monkeypatch, failure: Exception, *, cancelled: bool) -> None:
        self.failure, self.sent, self.evicted, self.healed = failure, 0, [], []
        self.handle = _real_handle()

        def dispatch(*_args, **_kwargs):
            self.sent += 1
            if cancelled:
                self.flag.interrupt_current_processing()
            raise failure

        self.spec = _stub_direct_submit(monkeypatch, self.handle, dispatch)
        self.flag = _flag(monkeypatch)
        self.tracker = telemetry.RenderProgress()
        monkeypatch.setattr(telemetry, "render_progress", self.tracker)
        monkeypatch.setattr(submit_mod, "mark_defunct_on_supervision_failure",
                            lambda handle, exc: self.evicted.append((handle, exc)))
        monkeypatch.setattr(submit_mod, "_heal_abandoned_wedge_once",
                            lambda *_args: self.healed.append(True))

        def attach_again(*_args):
            self.healed.append(True)
            raise failure

        monkeypatch.setattr(submit_mod, "_attempt_after_restart", attach_again)

    def run(self) -> None:
        common.submit_render(self.spec, {}, {"samples": object()}, cfg_value=1.0, steps_hint=2,
                             handoff=PendingRenderHandoff())

    def assert_retired(self) -> None:
        assert self.sent == 1
        assert self.tracker.snapshot()["active"] is False
        # The fleet hook read the failure itself, so a fleet that died is still evicted.
        assert self.evicted == [(self.handle, self.failure)]
        contender = RenderSession(timeout_s=0)
        contender.bind(self.handle)  # the submit's session is closed
        contender.close()


def test_a_refusal_of_a_cancelled_submit_ends_as_the_interrupt(monkeypatch):
    refusal = ArtifactBindingError("the dual bake receipt no longer matches this Worker and sample.")
    submit = _Submit(monkeypatch, refusal, cancelled=True)

    with pytest.raises(comfy_interrupt_helpers.InterruptProcessingException) as caught:
        submit.run()

    assert caught.value.__context__ is refusal
    assert not submit.flag.processing_interrupted()  # taken, so it stops no later prompt
    submit.assert_retired()


def test_a_refusal_without_a_cancel_stays_what_it_was(monkeypatch):
    refusal = ArtifactBindingError("the dual bake receipt no longer matches this Worker and sample.")
    submit = _Submit(monkeypatch, refusal, cancelled=False)

    with pytest.raises(ArtifactBindingError) as caught:
        submit.run()

    assert caught.value is refusal
    submit.assert_retired()


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("failure", [
    mesh_setup.LifecycleBusyError("abandoned leases block this dispatch"),
    WorkerDeliveryError("the Worker loops restarted under this mesh"),
], ids=["abandoned_leases", "restarted_workers"])
def test_a_cancelled_submit_heals_nothing(monkeypatch, failure, cancelled):
    # Both heals start new Worker processes, for a retry that nobody wants any more.
    submit = _Submit(monkeypatch, failure, cancelled=cancelled)

    with pytest.raises(comfy_interrupt_helpers.InterruptProcessingException if cancelled else type(failure)):
        submit.run()

    assert submit.healed == ([] if cancelled else [True])
    submit.assert_retired()


@pytest.mark.parametrize("refuse", [
    lambda: dual_bake_receipts._require(False),
    # The price names a rank that refused a cancelled render as one that failed to answer.
    lambda: capacity_agreement._refuse_unavailable("rank 1 failed to answer (ActorError)"),
], ids=["receipt", "price"])
def test_a_cancelled_submit_in_a_held_session_ends_as_the_interrupt(monkeypatch, refuse):
    with pytest.raises((ArtifactBindingError, capacity_agreement.FleetQuoteUnavailableError)) as raised:
        refuse()
    refused = raised.value  # the product's own refusal, its class tag included
    submit = _Submit(monkeypatch, refused, cancelled=True)
    session = RenderSession()
    session.bind(submit.handle)
    try:
        with session.activate(), pytest.raises(comfy_interrupt_helpers.InterruptProcessingException) as caught:
            submit.run()
    finally:
        session.close()

    assert caught.value.__context__ is refused
    submit.assert_retired()


@pytest.mark.parametrize("fate", ["stuck", "done", "lost"])
@pytest.mark.parametrize("refused", [_quote_refusal, _refused_for_a_lost_worker])
def test_a_cancel_during_a_refused_quote_waits_for_no_render_in_flight(
        driver, monkeypatch, refused, fate):  # noqa: F811
    """The KSampler Pipeline leaves its cleanup to a thread only for the refusal itself. Behind an
    interrupt it waited for the renders in flight and then for the lost fleet's stop."""
    def refusal():
        flag.interrupt_current_processing()
        return refused()

    run = _Run(monkeypatch, depth=2, order="quote_evicts", fate=fate, refuse_at=2, refusal=refusal)
    flag = _flag(monkeypatch)
    run.start()
    try:
        waited = run.returned_while_held()
    finally:
        run.finish()
    assert waited is not None and waited < 2.0
    assert run.steps == ["handoff abort", "handed over"] and run.drains == 0
    assert isinstance(run.error, capacity_agreement.FleetQuoteUnavailableError)
    assert _abort_record(run.handle).outcome == "done"


@pytest.mark.parametrize("route", [_check_error, _delivery_error])
def test_a_cancel_in_a_held_session_still_retires_a_restarted_fleet(driver, monkeypatch, route):  # noqa: F811
    """Otherwise the next run meets the same restart again."""
    flag = _flag(monkeypatch)
    handle = mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)

    refusal, _events = _pinned_submit(
        monkeypatch, handle, route(driver), during=flag.interrupt_current_processing)

    assert "The Worker loops restarted; queue again" in str(refusal)
    assert handle.defunct and mesh_mod.ensure_live(handle) is not handle


def test_a_cancel_in_an_identity_check_pushes_nothing_to_a_restarted_fleet(driver, monkeypatch):  # noqa: F811
    """The check of a lost fleet takes no lever, and there is no Worker left to push one to."""
    flag = _flag(monkeypatch)
    handle = mesh_mod.get_mesh(mode="cluster", config_path=SOURCE)
    pushed: list = []
    handle.call_all = lambda *args, **_kwargs: pushed.append(args)
    render_submit, _events = _pinned_rig(
        monkeypatch, handle, _check_error(driver), during=flag.interrupt_current_processing)
    levers: list = []
    monkeypatch.setattr(gate_identity, "quarantine_unproven_paths",
                        lambda _model, cause=None, uncond=None: levers.append(cause))
    monkeypatch.setattr(common, "_bind_packed_render_model", lambda model, *_args, **_kwargs: (model, handle))
    model = SimpleNamespace(mesh=SimpleNamespace(handle=handle, topology_preset="auto"), loras=())
    runtime = {"ensure_live": lambda target: target, "RenderSession": RenderSession,
               "_run_identity_ceremony_bound": lambda *_args, **_kwargs: render_submit.submit_render(
                   None, {}, {}, None, 1),
               "_force_stock_quarantine": gate_identity.force_stock_quarantine,
               "_close_gate_session": gate._close_gate_session, "log": restart_reattach.log}

    with pytest.raises(WorkerDeliveryError, match="queue again"):
        gate_session.run_identity_ceremony(
            model, {}, {}, 4.5, 10, "auto_first_use", "run1", runtime=runtime)

    assert (levers, pushed) == ([], [])
    assert mesh_mod.ensure_live(handle) is not handle


def _check_that_submits(monkeypatch, handle, error, *, cancelled: bool) -> None:
    """The proof renders of an identity check on ``handle`` meet ``error`` in the real submit."""
    flag = _flag(monkeypatch)
    render_submit, _events = _pinned_rig(
        monkeypatch, handle, error, during=flag.interrupt_current_processing if cancelled else None)
    monkeypatch.setattr(gate, "run_render",
                        lambda *_args, **_kwargs: render_submit.submit_render(None, {}, {}, None, 1))


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_cancel_in_an_identity_check_keeps_an_accuracy_refusal_free_of_cost(monkeypatch, tmp_path, cancelled):
    """Behind an interrupt the check turned both settings off and sent the Workers a stock policy."""
    asked = {"lora_low_rss": True, "slab_weights": True}
    handle, _ledger, model = _cross_mode_rig(monkeypatch, tmp_path, [], dict(asked))
    refused = RuntimeError(_sol_attn_card())
    _check_that_submits(monkeypatch, handle, refused, cancelled=cancelled)

    with pytest.raises(RuntimeError) as caught:
        _run(model)

    assert caught.value is refused
    assert model.mesh.worker_args == asked
    assert "apply_worker_args" not in [method for method, _args in handle.calls]


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_cancel_in_an_fsdp_check_still_withdraws_the_denial_of_an_answered_refusal(
        monkeypatch, tmp_path, cancelled):
    """Behind an interrupt the denial stood, and the session refused the next render of that combination."""
    retracted = _capture_retractions(monkeypatch)
    handle, ledger, model, published = _ceremony(monkeypatch, tmp_path, renders=[])
    refused = RuntimeError(_class_p_card())
    _check_that_submits(monkeypatch, handle, refused, cancelled=cancelled)

    with pytest.raises(RuntimeError) as caught:
        _run(model)

    assert caught.value is refused
    assert retracted == [published[0][0]]
    assert [row[3] for row in ledger.records] == ["INCONCLUSIVE"]


def test_a_cancel_in_an_identity_check_ends_an_untyped_error_as_the_interrupt(monkeypatch, tmp_path):
    handle, _ledger, model = _cross_mode_rig(monkeypatch, tmp_path, [], {"slab_weights": True})
    error = RuntimeError("the sample could not be sent")
    _check_that_submits(monkeypatch, handle, error, cancelled=True)

    with pytest.raises(comfy_interrupt_helpers.InterruptProcessingException) as caught:
        _run(model)

    assert caught.value.__context__ is error
