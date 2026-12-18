"""Each Fleet group has rank zero. Each reply still belongs to its physical target."""
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_agreement, mesh_setup
from dgx_monarch.topology import Topology
from quote_slot_helpers import quote_slots
from test_capacity_agreement import _FakeHandle, _price, _reply


def _ready():
    replies = {i: dict(_reply(0, _price("fits")), world=1, host=str(i)) for i in range(4)}
    handle = _FakeHandle(4, replies, gpus_per_host=2)
    handle.setup_key = (*mesh_setup.nccl_setup_key(Topology(world=1), "auto", True), "fleet")
    handle.setup_generation = 2
    handle.worker_capabilities = [
        {"rank": 0, "world": 1, "host": str(i)} for i in range(4)]
    return handle


def test_each_independent_reply_keeps_its_actor_index():
    handle = _ready()
    answers = capacity_agreement.collect(handle, {}, 4)
    assert [a.rank for a in answers if not a.silent] == list(range(4))


def test_only_the_selected_actors_are_asked(monkeypatch):
    quote_slots(monkeypatch, width=4)
    handle = _ready()
    answers = capacity_agreement.collect(handle, {}, 4, actor_indices=(2, 3))
    assert [a.rank for a in answers if not a.silent] == [2, 3]
    assert handle.events == [("send", 2), ("send", 3), ("await", 2), ("await", 3)]


@pytest.mark.parametrize("field,value", [
    ("rank", 2), ("rank", False), ("world", True), ("world", 4),
    ("host", "0"), ("setup", False), ("setup", None),
])
def test_independent_group_identity_must_match_setup(field, value):
    handle = _ready()
    handle.replies[2][field] = value
    answers = capacity_agreement.collect(handle, {}, 4)
    assert [a.rank for a in answers if a.silent] == [2]


@pytest.mark.parametrize("change", ["generation", "setup", "policy", "dirty", "retired"])
def test_a_change_during_the_quote_invalidates_all_replies(change):
    handle = _ready()
    wait = handle._await_or_evict

    def transition(future, timeout_s):
        if future == 3:
            if change == "generation":
                handle.setup_generation += 1
            elif change == "setup":
                handle.setup_key = None
            elif change == "policy":
                handle.worker_args_key = ("changed",)
            elif change == "dirty":
                handle.setup_cleanup_state = SimpleNamespace()
            else:
                handle.defunct = True
        return wait(future, timeout_s)

    handle._await_or_evict = transition
    answers = capacity_agreement.collect(handle, {}, 4)
    assert all(answer.silent and not answer.quotes for answer in answers)


def test_unrelated_hosts_do_not_end_the_selected_wait(monkeypatch):
    from dgx_monarch import delivery_faults, quote_wait

    handle = _ready()
    seen = []
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: ["first", "second"])
    observe = quote_wait.observe

    def record(target, futures, watched, **kwargs):
        seen.append((sorted(futures), list(watched)))
        return observe(target, futures, watched, **kwargs)

    monkeypatch.setattr(quote_wait, "observe", record)
    answers = capacity_agreement.collect(handle, {}, 4, actor_indices=(2, 3))
    assert [a.rank for a in answers if not a.silent] == [2, 3]
    assert seen == [([2, 3], ["second"])]


def test_a_late_reply_and_the_remaining_targets_both_miss_the_deadline(monkeypatch):
    clock = quote_slots(monkeypatch, width=4, cutoff=2.0)
    handle = _ready()
    wait = handle._await_or_evict

    def late(future, timeout_s):
        clock.now = 2.1
        return wait(future, timeout_s)

    handle._await_or_evict = late
    answers = capacity_agreement.collect(handle, {}, 4, actor_indices=(2, 3), deadline_s=2)
    assert [a.rank for a in answers if a.silent and not a.quotes] == [2, 3]
    assert handle.events == [("send", 2), ("send", 3), ("await", 2)]


@pytest.mark.parametrize("mutation", ["no_report", "empty_host", "missing_host", "other_box", "alias"])
def test_a_quote_needs_the_actor_that_answered_setup(mutation):
    handle = _ready()
    handle.config = SimpleNamespace(hosts=[SimpleNamespace(name=name) for name in ("a", "b")])
    if mutation == "no_report":
        handle.worker_capabilities = None
    elif mutation == "missing_host":
        del handle.worker_capabilities[2]["host"]
    else:
        raw = {"alias": "actor", "empty_host": "", "other_box": "a"}[mutation]
        handle.worker_capabilities[2]["host"] = handle.replies[2]["host"] = raw
    answers = capacity_agreement.collect(handle, {}, 4, actor_indices=(2,))
    assert bool(answers[0].silent) is (mutation != "alias")
