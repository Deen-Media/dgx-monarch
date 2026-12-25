"""Which explicit-on slab sibling contexts a ceremony revokes, and what it leaves behind.

A ceremony under explicit slab_weights=off (or comfy-managed residency) never
runs the slab path, so it neither revokes nor stamps the slab_weights=on
contexts: an earlier PASS there stands. Under auto the preflight revokes the
on siblings (docs/TRUST.md, decided), and a final verdict that does not cover
them lifts their process denial, so their first render runs its own ceremony
instead of taking a session-long stock answer from a ceremony that never ran
slab residency. Their RETESTING row still says they are untested.
"""
from __future__ import annotations

import torch

from dgx_monarch.nodes import gate_process_state
from dgx_monarch.nodes.gate_slab_siblings import equivalent_slab_mode_contexts
from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
    _cross_mode_rig,
    _run,
)

OFF = {"lora_low_rss": True, "slab_weights": False}


def _on_contexts(contexts):
    return [context for context in contexts
            if context["worker_args"].get("slab_weights") is True]


def test_an_explicit_off_ceremony_opens_no_retest_on_the_on_contexts(monkeypatch, tmp_path):
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1)], dict(OFF))

    assert _run(model)["verdict"] == "PASS"

    assert _on_contexts(ledger.retests[0][3]) == []
    assert gate_process_state._PROCESS_GATE_DENIALS == {}


def test_an_explicit_off_ceremony_with_no_lora_writes_nothing_on_the_on_contexts(
        monkeypatch, tmp_path):
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1)], dict(OFF))
    model.loras = ()

    _run(model)

    assert [record for record in ledger.records
            if isinstance(record[5], dict)
            and record[5].get("worker_args", {}).get("slab_weights") is True] == []


def test_an_auto_pass_without_slab_lifts_its_siblings_session_denial(monkeypatch, tmp_path):
    """The siblings' RETESTING row stays (decided); their process denial does not."""
    _handle, ledger, model = _cross_mode_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1)], {"lora_low_rss": True})

    assert _run(model)["verdict"] == "PASS"

    assert len(_on_contexts(ledger.retests[0][3])) == 2  # still revoked in the ledger
    assert gate_process_state._PROCESS_GATE_DENIALS == {}
    assert common_session() == {}


def common_session() -> dict:
    from dgx_monarch.nodes import common

    return {token: verdict for token, verdict in common._AUTO_GATE_SESSION.items()
            if verdict != "PASS"}


def test_explicit_off_and_comfy_managed_name_no_sibling():
    from types import SimpleNamespace

    proof = SimpleNamespace(active=True, family="krea2", expected=True)
    for policy in ({"slab_weights": False}, {"comfy_managed": True}):
        for verdict in ("INCONCLUSIVE", "PASS", "FAIL", "ERROR"):
            assert equivalent_slab_mode_contexts(
                None, None, proof, verdict, {"verdict": "FAIL"}, policy) == []
