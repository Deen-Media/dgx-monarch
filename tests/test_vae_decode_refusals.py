"""Declines keep the address of the request without doing numerical work."""
from __future__ import annotations

import pytest

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from dgx_monarch import vae_decode_remote as remote
from dgx_monarch.actor import vae_decode as actor
from dgx_monarch.vae_decode_protocol import require_evidence
from test_vae_decode_worker import _request, _worker
from vae_decode_wire_helpers import destination, environment


@pytest.mark.parametrize(("state", "reason"), [
    ({"_setup_key": None}, "setup"),
    ({"_cuda_context_poisoned": True}, "poisoned"),
    ({"_active_worker_args": {"comfy_managed": True}}, "comfy_managed"),
])
def test_an_early_refusal_identifies_the_same_request(monkeypatch, state, reason):
    def unexpected(*_):
        pytest.fail("an unavailable actor attempted a device or model check")

    request = _request(env=environment(comfy="a" * 12))
    require_evidence(request)
    for name in ("_validated", "_resident", "_decode", "_empty_cache"):
        monkeypatch.setattr(actor, name, unexpected)
    reply = actor.run(_worker(**state), request)
    assert reply["ok"] is False and reason in reply["reason"]
    accept = remote.acceptor(request["input"].dtype, lambda _: (), census=code.digest(request["census"]),
                             **destination())
    message = accept(reply, request["unit"])
    assert message and reason in message and "another decode" not in message
    for key, value in (("rank", 0), ("world", 1), ("unit", False), ("unit", 4), ("context", "b" * 32)):
        other = accept({**reply, key: value}, request["unit"])
        assert other and reason not in other, key


@pytest.mark.parametrize("value", ["unknown", "test", "g" * 12, "0" * 12, "1" * 13, "A" * 12, None])
def test_a_pair_of_bad_revisions_cannot_agree(value, monkeypatch):
    request = _request(env=environment(comfy=value))
    with pytest.raises(env.Decline):
        require_evidence(request)
    assert env.mismatches(request["env"], dict(request["env"]))
    monkeypatch.setattr(actor, "_resident", lambda *_: pytest.fail("a bad revision reached the model loader"))
    assert actor.run(_worker(), request)["ok"] is False


@pytest.mark.parametrize("unit", [False, None, 2, 4, 3.0, "3"])
@pytest.mark.parametrize("changed_code", [False, True])
def test_a_decline_for_a_different_unit_has_no_authority(unit, changed_code):
    request = _request(env=environment(comfy="a" * 12))
    digest = code.digest(request["census"])
    reported = []
    accept = remote.acceptor(request["input"].dtype, lambda _: (), census=digest,
                             differs=reported.append, **destination())
    reply = {"schema": request["schema"], **destination(), "ok": False, "unit": unit,
             "reason": "this actor is unavailable", "census": "b" * 32 if changed_code else digest}
    assert request["unit"] == 3
    result = accept(reply, request["unit"])
    assert result and "unit" in result and reply["reason"] not in result and not reported
    current = accept({**reply, "unit": request["unit"]}, request["unit"])
    assert current and reply["reason"] in current and bool(reported) == changed_code


def test_a_known_revision_is_required_on_each_side():
    known = environment(comfy="a" * 12)
    other = environment(comfy="b" * 12)
    unknown = environment(comfy="unknown")
    require_evidence(_request(env=known))
    assert not env.mismatches(known, dict(known))
    assert env.mismatches(known, other)
    assert env.mismatches(known, unknown)
    assert env.mismatches(unknown, known)
