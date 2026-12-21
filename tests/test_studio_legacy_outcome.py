"""Check the Studio receipt with an inactive driver and a virtual legacy repository."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dgx_monarch.cli import legacy_update, main
from dgx_monarch.studio import management_update as updates
from dgx_monarch.studio import update_controller as controller


class _Repository:
    def __truediv__(self, key):
        assert key == ".git"
        return SimpleNamespace(is_dir=lambda: True)


@pytest.mark.parametrize("drift", [True, False], ids=["target-moved", "fetch-failed"])
def test_parent_reports_legacy_fetch_outcome(monkeypatch, drift):
    repo = _Repository()
    target = "a" * 40
    reviewed = {
        "mode": "legacy", "token": "case", "driver_identity": {"state": "inactive"},
        "legacy_candidate": [target, True], "release": {"target_sha": target, "source_manifest": "c" * 64},
    }
    events = []

    def fetch(candidate_repo):
        assert candidate_repo is repo
        events.append("fetch")
        return ("b" * 40, True) if drift else None

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected external effect after a simulated fetch")

    monkeypatch.setattr(main, "_driver_probe", lambda host: (None, True))
    monkeypatch.setattr(legacy_update, "_contract_edited", lambda path: False)
    monkeypatch.setattr(legacy_update, "_fetch_candidate", fetch)
    monkeypatch.setattr(legacy_update, "subprocess", SimpleNamespace(run=unexpected, CalledProcessError=RuntimeError))
    monkeypatch.setattr(legacy_update, "dependency_preflight", unexpected)

    def run(prepared):
        assert prepared == {"virtual": True}
        events.append("run")
        return controller._legacy({"driver_host": None}, reviewed, repo, None)

    async def inline(fn, *args):
        assert fn in (run, cleanup)
        return fn(*args)

    def cleanup(prepared):
        assert prepared == {"virtual": True}
        events.append("cleanup")

    manager = updates.Updates(None, object(), "", None)
    monkeypatch.setattr(manager, "operations", lambda parameters: SimpleNamespace(repo=repo))
    monkeypatch.setattr(manager, "admit", AsyncMock(return_value={"virtual": True}))
    monkeypatch.setattr(updates, "update_lock", lambda path: nullcontext(SimpleNamespace(fileno=lambda: -1)))
    monkeypatch.setattr(updates, "blocking", inline)
    monkeypatch.setattr(updates, "check_initial_queue", unexpected)
    monkeypatch.setattr(controller, "run", run)
    monkeypatch.setattr(controller, "stderr_tail", lambda prepared: [])
    monkeypatch.setattr(controller, "receipt_publication", lambda *args: None)
    monkeypatch.setattr(controller, "cleanup", cleanup)

    checkpoints = []
    state, receipt = asyncio.run(manager.execute({"restore_driver": True}, reviewed, checkpoints.append))
    assert [entry["phase"] for entry in checkpoints if "phase" in entry] == [
        "controller_prepared", "legacy_update_requested",
    ]
    assert "driver_stop" not in receipt and "driver_restore" not in receipt
    assert receipt["update"]["reviewed_target"] == target
    if not drift:
        assert events == ["run", "fetch"]
        assert (state, receipt["settlement"], receipt["result_code"]) == ("unknown", "unknown", "legacy_incomplete")
        assert receipt["update"]["exit_code"] == 1
        assert "unknown" in receipt["recovery"].lower()
        return

    assert events == ["run", "fetch", "cleanup"]
    assert (state, receipt["settlement"], receipt["result_code"]) == ("failed", "refused", "legacy_refused")
    assert receipt["update"]["exit_code"] == 2 and receipt["controller_cleaned"] is True
    for field in ("result_message", "recovery"):
        text = receipt[field].lower()
        assert "changed anything" not in text and "nothing changed" not in text
        assert "before it fetched" not in text and "nothing was fetched" not in text
        assert all(word in text for word in ("checkout", "packages", "workers"))
