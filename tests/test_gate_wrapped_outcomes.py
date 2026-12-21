"""Synthetic Gate comparisons. No endpoint calls or reads."""

from types import SimpleNamespace

import pytest
from monarch.actor import ActorError

from dgx_monarch import capacity_agreement as price
from dgx_monarch.actor.failure import CudaContextPoisonedError
from dgx_monarch.actor.worker_io import IoThreadStalled
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.nodes import gate_inconclusive, gate_retest
from dgx_monarch.nodes.gate_abort import settled_refusal_tag
from dgx_monarch.refusal import RefusalClass, refusal
from dgx_monarch.worker_loss import WorkerLostError


class _SpoofedEndpoint(RuntimeError):
    def __init__(self, inner):
        super().__init__("spoofed-marker")
        self.exception = inner


def _endpoint(inner):
    return ActorError(inner, "endpoint-marker")


def _wrap(inner):
    outer = RuntimeError("driver-marker")
    outer.__cause__ = inner
    return outer


def _stall():
    return _endpoint(IoThreadStalled("remote-marker"))


def _lost():
    return WorkerLostError("remote-marker")


def _quote(*errors):
    answers = [price.RankAnswer(rank, silent="failed to answer", failure=error)
               for rank, error in enumerate(errors)]
    with pytest.raises(price.FleetQuoteUnavailableError) as caught:
        price.decide(answers, len(answers))
    return caught.value


def test_wrapping_either_rank_or_the_price_preserves_classification():
    typed = _quote(_wrap(_stall()), _wrap(_lost()))
    assert type(typed) is price.FleetQuoteStalledError
    assert gate_retest.fleet_fault(_wrap(typed))
    assert settled_refusal_tag(typed).refusal_class is RefusalClass.CAPACITY
    assert "remote-marker" not in str(typed)
    assert str(typed) == str(_quote(TimeoutError(), TimeoutError()))


@pytest.mark.parametrize("first, second", [(_stall, _lost), (_lost, _stall)])
@pytest.mark.parametrize("wrap_rank", [False, True])
def test_display_names_each_fault_once_in_first_rank_order(first, second, wrap_rank, caplog):
    expected = ("IoThreadStalled, WorkerLostError" if first is _stall
                else "WorkerLostError, IoThreadStalled")
    errors = [factory() for factory in (first, second, first)]
    typed = _quote(*([_wrap(error) for error in errors] if wrap_rank else errors))
    # Isolate the two sites. Either ranks are wrapped or the complete quote is.
    error = typed if wrap_rank else _wrap(typed)
    _assert_display(error, expected, caplog)


def test_direct_mixed_quote_names_the_stall_and_loss(caplog):
    typed = _quote(_stall(), _lost(), _stall())
    assert type(typed) is price.FleetQuoteStalledError
    assert gate_retest.fleet_fault(typed)
    _assert_display(typed, "IoThreadStalled, WorkerLostError", caplog)


def _assert_display(error, expected, caplog):
    model = SimpleNamespace(unet_name="example")
    logger = gate_retest.log
    attach = not logger.propagate and caplog.handler not in logger.handlers
    if attach:
        logger.addHandler(caplog.handler)
    try:
        result = gate_retest.fleet_dispatch(model, None, error, fsdp=False)
    finally:
        if attach:
            logger.removeHandler(caplog.handler)
    assert result == gate_inconclusive.FLEET_FAULT_DISPATCH_VERDICT
    messages = [r.getMessage() for r in caplog.records if "stopped on a fault" in r.getMessage()]
    assert any(f"Worker fleet ({expected})" in message for message in messages)
    assert all("-marker" not in message for message in messages)
    assert gate_retest.fault_name(error) == expected


@pytest.mark.parametrize("bad", [
    TimeoutError, lambda: RuntimeError("IoThreadStalled"),
    lambda: _endpoint(_lost()), lambda: _endpoint(TimeoutError()),
    lambda: _SpoofedEndpoint(IoThreadStalled("spoofed")),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_one_unplaced_rank_vetoes_the_whole_price(bad, reverse):
    errors = [_wrap(_lost()), _wrap(bad())]
    error = _quote(*(errors[::-1] if reverse else errors))
    assert type(error) is price.FleetQuoteUnavailableError
    assert not gate_retest.fleet_fault(_wrap(error))


def test_a_settled_physics_refusal_with_a_lost_cause_keeps_its_own_decision():
    error = RuntimeError(refusal(RefusalClass.PHYSICS, "Use another topology."))
    error.__cause__ = _lost()
    assert not gate_retest.fleet_fault(error)
    assert not gate_retest.session_took_nothing(error, {})
    assert not gate_retest.recorded_nothing(error)


def test_preexisting_poison_qualifies_while_fresh_kernel_error_does_not():
    poison = CudaContextPoisonedError("remote-marker")
    fresh = RuntimeError("CUDA error: illegal memory access")
    assert settled_refusal_tag(poison) is None
    for error in (poison, _wrap(poison), _endpoint(poison), _wrap(_endpoint(poison))):
        assert gate_retest.fleet_fault(error)
        assert type(_quote(_lost(), error)) is price.FleetQuoteStalledError
    for error in (fresh, _wrap(fresh), _endpoint(fresh), _wrap(_endpoint(fresh))):
        assert not gate_retest.fleet_fault(error)
        assert type(_quote(_lost(), error)) is price.FleetQuoteUnavailableError
    assert gate_retest.fleet_fault(_wrap(_stall()))


@pytest.mark.parametrize("delivery", [True, False])
def test_before_dispatch_a_typed_fleet_refusal_keeps_its_remedy(delivery):
    error = (WorkerDeliveryError(refusal(
        RefusalClass.CAPACITY, "Queue again.", guard="cross_rank_capacity", waivable=False))
        if delivery else _quote(_stall(), _lost()))
    words = str(error)
    assert not gate_retest.recorded_nothing(error)
    assert gate_retest.session_took_nothing(error, {})
    assert gate_retest.recorded_nothing(error)
    with pytest.raises(type(error)) as caught:
        gate_retest.fleet_dispatch(SimpleNamespace(), None, error, fsdp=True)
    assert caught.value is error and str(error) == words
    assert settled_refusal_tag(error).refusal_class is RefusalClass.CAPACITY
