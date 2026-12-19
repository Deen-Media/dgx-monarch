"""Mixed module and block choices must either apply together or leave every site alone."""
from __future__ import annotations

import pytest

from dgx_monarch import vae_decode_env as env
from test_vae_decode_bindings import _output, _side
from test_vae_decode_bindings import activate as activate


def test_a_late_mixed_site_failure_leaves_all_choices_intact(activate, monkeypatch):
    driver, worker = _side(False), _side(False)
    # The first block calls the module global, the second has its own choice.
    driver.optimized_attention = driver.model.blocks[1].optimized_attention = driver.alternate
    block = worker.model.blocks[1]
    block.optimized_attention = worker.attend
    original = worker.optimized_attention, block.optimized_attention
    expected = _output(driver)
    sent = activate(driver)
    global_key, last = sent["attention"]
    assert global_key == "global:unit_decoder" and last == "attr:optimized_attention:blocks.1"
    assert all(item["registry"] == "alternate" and item["code"] for item in sent["attention"].values())
    activate(worker)
    before = _output(worker)
    assert before != expected and worker.alternate is not original[0]

    def restored():
        assert worker.optimized_attention is original[0]
        assert block.optimized_attention is original[1]
        assert "optimized_attention" not in vars(worker.model.blocks[0])
        assert _output(worker) == before

    invalid = {key: dict(value) for key, value in sent["attention"].items()}
    invalid[last]["code"] = "0" * len(invalid[last]["code"])
    assert invalid[last]["code"] != sent["attention"][last]["code"]
    resolved = []
    resolve = env._resolve

    def record(binding, registry):
        # A plan that installs the first site before checking the last is unsafe.
        restored()
        resolved.append(binding)
        return resolve(binding, registry)

    with monkeypatch.context() as patch:
        patch.setattr(env, "_resolve", record)
        with pytest.raises(env.Decline, match="attention code differs") as error:
            with env.adopted(worker.model, {"attention": invalid}):
                pytest.fail("the Worker entered a decode with an unproven last block")
    assert last in str(error.value) and resolved == [invalid[global_key], invalid[last]]
    restored()
    with env.adopted(worker.model, sent):
        assert worker.optimized_attention is worker.alternate
        assert block.optimized_attention is worker.alternate
        assert _output(worker) == expected
    restored()
