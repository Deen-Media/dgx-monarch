"""The optional status setting must not cost the other report fields."""
from __future__ import annotations

import json

import pytest

from dgx_monarch.fp8_compute import DEFAULT_SOURCE, WORKER_ARG_SOURCE
from dgx_monarch.studio.management_reports import command_report


def _status(setting):
    siblings = {"hosts": [{"ready": True}], "mesh": {"state": "idle"}, "readiness": {"state": "ready", "lifecycle": {"worker_service": "running"}}}
    payload = {**siblings, "fp8_matrix_mult": setting, "unexpected": "ignored"}
    return command_report("status", json.dumps(payload).encode()), siblings


@pytest.mark.parametrize("field", ["source", "value"])
@pytest.mark.parametrize("bad", [[], {}], ids=["array", "object"])
def test_container_field_drops_only_the_setting(field, bad):
    setting = {"value": "on", "source": WORKER_ARG_SOURCE}
    report, siblings = _status({**setting, field: bad})
    assert report == siblings


@pytest.mark.parametrize(("mode", "source"), [("auto", DEFAULT_SOURCE), ("on", WORKER_ARG_SOURCE), ("off", WORKER_ARG_SOURCE)])
def test_valid_setting_survives_with_status_siblings(mode, source):
    setting = {"value": mode, "source": source}
    report, siblings = _status(setting)
    assert report == {**siblings, "fp8_matrix_mult": setting}
