"""The sweep touches only its own prompt and its own cards on a shared driver.

Another ComfyUI tab, Studio or a script can queue work on the driver a sweep
uses. A drain after a timeout removes and interrupts the sweep's prompt by its
id and leaves the rest of the queue alone; other work still queued at the
bound is named, so the session ends without anything being wiped. A consent
card is granted or dismissed only when it names a checkpoint of this cell and
the prompt of the leg whose refusal raised it.
Every test fakes ComfyUI's queue and consent routes and makes the driver's opener raise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import driver  # noqa: E402

from dgx_monarch.refusal import GUARDS  # noqa: E402


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a test reached the network")
    monkeypatch.setattr(driver, "_open", refuse)


class FakeComfy:
    """ComfyUI's /queue, /interrupt and consent routes as server.py implements them."""

    def __init__(self, running=(), pending=(), cards=(), finishes=()):
        self.running, self.pending = list(running), list(pending)
        self.cards, self.finishes = list(cards), set(finishes)
        self.posts: list[tuple[str, dict]] = []
        self.clock = 0.0

    def post(self, url, body, headers=None, timeout=120.0):
        route = url.rsplit("/", 1)[-1]
        self.posts.append((route, body))
        if route == "queue":
            if body.get("clear"):
                self.pending = []  # PromptQueue.wipe_queue
            self.pending = [p for p in self.pending if p not in body.get("delete", [])]
        elif route == "interrupt" and body.get("prompt_id") in self.running:
            self.running.remove(body["prompt_id"])
        elif route == "consent":
            held = len(self.cards)
            self.cards = [card for card in self.cards if card["key"] != body["key"]]
            if body.get("action") == "dismiss":  # what consent_routes.handle_action answers
                return {"ok": True, "dismissed": len(self.cards) < held}
            return {"ok": True}
        return {}

    def get(self, url, timeout=60.0):
        if url.endswith("/queue"):
            # Work another client queued finishes while the drain waits.
            self.running = [p for p in self.running if p not in self.finishes]
            return {"queue_running": [[0, p, {}, {}, []] for p in self.running],
                    "queue_pending": [[1, p, {}, {}, []] for p in self.pending]}
        if url.endswith("/dgxm/consents"):
            return {"pending": list(self.cards), "active": []}
        raise AssertionError(url)

    def monotonic(self) -> float:
        return self.clock

    def sleep(self, seconds: float) -> None:
        self.clock += seconds


@pytest.fixture
def comfy_factory(monkeypatch):
    def make(**kwargs) -> FakeComfy:
        comfy = FakeComfy(**kwargs)
        monkeypatch.setattr(driver, "post", comfy.post)
        monkeypatch.setattr(driver, "get", comfy.get)
        monkeypatch.setattr(driver.time, "monotonic", comfy.monotonic)
        monkeypatch.setattr(driver.time, "sleep", comfy.sleep)
        return comfy
    return make


@pytest.mark.parametrize("where", ["running", "pending"])
def test_a_drain_stops_its_own_prompt_and_spares_another_clients(comfy_factory, where):
    comfy = comfy_factory(**{where: ["p-sweep"]}, pending=["p-other-tab"]) if where == "running" \
        else comfy_factory(pending=["p-sweep", "p-other-tab"])
    answer = driver.drain("http://fake", "p-sweep", bounded_s=30.0)
    assert comfy.pending == ["p-other-tab"] and "p-sweep" not in comfy.running
    assert not [body for route, body in comfy.posts if route == "queue" and body.get("clear")]
    # The other work is still queued at the bound: not drained, and named.
    assert answer != "drained" and "another client's work" in answer


def test_a_drain_waits_out_other_work_that_finishes_inside_the_bound(comfy_factory):
    comfy = comfy_factory(running=["p-sweep", "p-other-tab"], finishes=["p-other-tab"])
    assert driver.drain("http://fake", "p-sweep", bounded_s=30.0) == "drained"
    assert comfy.running == []


def test_a_drain_with_a_blank_prompt_id_takes_no_action(comfy_factory):
    comfy = comfy_factory(running=["p-other-tab"], pending=["p-other-pending"])
    for blank in ("", "  \t"):
        assert driver.drain("http://fake", blank, bounded_s=30.0) == "no prompt id"
    assert comfy.posts == []
    assert comfy.running == ["p-other-tab"] and comfy.pending == ["p-other-pending"]


def test_a_drain_whose_own_prompt_will_not_leave_says_still_busy(comfy_factory, monkeypatch):
    comfy = comfy_factory(running=["p-sweep"])
    monkeypatch.setattr(comfy, "post", lambda url, body, headers=None, timeout=120.0: {})
    monkeypatch.setattr(driver, "post", comfy.post)
    assert driver.drain("http://fake", "p-sweep", bounded_s=30.0) == "still busy"


def test_a_cache_reset_behind_other_work_names_that_work(comfy_factory):
    # The sweep queues nothing while it resets the cache, so whatever is still
    # on the queue at the bound is another client's, named as the drain names it.
    comfy_factory(running=["p-other-tab"])
    answer = driver.free_cache("http://fake", bounded_s=30.0)
    assert answer == driver.other_work(1)
    assert "restart" not in answer


def test_a_cache_reset_waits_out_other_work_that_finishes(comfy_factory):
    comfy_factory(running=["p-other-tab"], finishes=["p-other-tab"])
    assert driver.free_cache("http://fake", bounded_s=30.0) == "idle"


@pytest.mark.parametrize("wait", ["drain", "cache reset", "idle"])
def test_a_queue_read_that_fails_ends_the_wait_at_once(comfy_factory, monkeypatch, wait):
    # Only the wait before a fleet replacement keeps what an earlier read found.
    # A drain or a cache reset that did so would poll a dead driver to its bound
    # and then blame the work it saw first, not the driver.
    comfy = comfy_factory(running=["p-other-tab"])
    reads: list[str] = []

    def get(url, timeout=60.0):
        reads.append(url)
        if len(reads) > 1:
            raise ConnectionError("the driver did not answer")
        return comfy.get(url, timeout)

    monkeypatch.setattr(driver, "get", get)
    if wait == "idle":
        with pytest.raises(ConnectionError, match="the driver did not answer"):
            driver.idle("http://fake", 30.0)
    else:
        answer = driver.drain("http://fake", "p-sweep", bounded_s=30.0) if wait == "drain" \
            else driver.free_cache("http://fake", bounded_s=30.0)
        assert answer == "ConnectionError: the driver did not answer"
    assert len(reads) == 2


def _session_meeting_other_work(monkeypatch, tmp_path, raised: Exception,
                                at_open: bool = False,
                                rejected_first: bool = False) -> tuple[int, dict]:
    from benchmark.sweep import run

    def meet(cell, *_args, **_kwargs):
        if cell["template"] == "r":
            # The validator names a node of this template's own: only it is skipped.
            return {"observed": "graph-rejected", "verdict": "FINDING", "legs": {},
                    "findings": [], "rejection": json.dumps(
                        {"node_errors": {"7": {"class_type": "KSampler"}}})}
        raise raised

    def meet_at_open(*_args, **_kwargs):
        raise raised

    out = tmp_path / "out"
    (out / "graphs").mkdir(parents=True)
    cells = []
    for template, cell_id in ((("r", "rej123"),) if rejected_first else ()) + (("t", "abc123"),):
        (out / "graphs" / f"{template}.json").write_text("{}")
        cells.append({"id": cell_id, "template": template, "session": "cluster",
                      "sampled_out": False, "label": "render", "klass": "image", "levers": {},
                      "preset": "auto", "mode": "cluster", "attention": "TORCH_FLASH",
                      "waiver": False, "waiver_guards": [],
                      "reference": {"kind": "none", "bar": "reference"}})
    (out / "cells.jsonl").write_text("".join(json.dumps(cell) + "\n" for cell in cells))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path}"\n')
    monkeypatch.setattr(run, "session_pin", lambda config: {})
    monkeypatch.setattr(driver, "get", lambda url, timeout=60.0: {})  # an empty queue
    monkeypatch.setattr(run, "recycle", lambda driver: "ok")
    monkeypatch.setattr(run.SessionWatch, "mesh_block", lambda self: {})
    monkeypatch.setattr(run, "probe_transport",
                        meet_at_open if at_open else lambda *args, **kwargs: "cluster")
    monkeypatch.setattr(run, "run_cell", meet)
    monkeypatch.setattr(run, "reset_fleet", lambda *args, **kwargs: {"recycle": "ok"})
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    code = run.main(["--config", str(config), "--session", "cluster"])
    return code, json.loads((out / "run_summary_cluster.json").read_text())


def test_a_session_that_meets_other_work_says_so_apart_from_a_wedge(monkeypatch, tmp_path):
    # The outer shell restarts the driver on a wedge; on other clients' work a
    # restart would kill the work the drain spared, so the two never share a
    # key or an exit code.
    from benchmark.sweep import run

    reason = f"abc123 warm: the queue would not clear ({driver.other_work(1)})"
    code, summary = _session_meeting_other_work(monkeypatch, tmp_path,
                                                driver.OtherClientWork(reason))
    assert code == run.OTHER_WORK_EXIT and code not in (0, 1)
    assert summary["wedged"] == "" and "another client's work" in summary["other_work"]


def test_other_work_keeps_its_exit_after_an_earlier_template_was_rejected(monkeypatch, tmp_path):
    # A rejected template alone exits 1, but the session also ended on another
    # client's work, and a shell that restarts on 1 would kill that work.
    from benchmark.sweep import run

    monkeypatch.setattr(run, "close_recycle", lambda driver_url: "ok")
    reason = f"abc123 warm: the queue would not clear ({driver.other_work(1)})"
    code, summary = _session_meeting_other_work(monkeypatch, tmp_path,
                                                driver.OtherClientWork(reason),
                                                rejected_first=True)
    assert summary["rejected_templates"] == ["r"]
    assert summary["other_work"] and summary["wedged"] == ""
    assert code == run.OTHER_WORK_EXIT


def test_a_session_ending_on_other_work_leaves_the_fleet_to_that_work(monkeypatch, tmp_path):
    # A render of the other client holds the lease, so the driver would refuse
    # the close recycle with a 409; recycling the fleet under queued work
    # would take it from that work. The session skips it and still exits 3.
    from benchmark.sweep import run

    asked = []
    monkeypatch.setattr(run, "close_recycle",
                        lambda driver_url: asked.append(driver_url) or "http 409")
    reason = f"abc123 probe: the cache reset before this leg did not settle ({driver.other_work(1)})"
    code, summary = _session_meeting_other_work(monkeypatch, tmp_path,
                                                driver.OtherClientWork(reason))
    assert code == run.OTHER_WORK_EXIT
    assert asked == []
    assert summary["close_recycle"] == run.CLOSE_LEFT_TO_OTHER_WORK
    assert summary["wedged"] == "" and summary["other_work"]


def test_a_wedged_session_still_recycles_at_close(monkeypatch, tmp_path):
    from benchmark.sweep import run

    asked = []
    monkeypatch.setattr(run, "close_recycle",
                        lambda driver_url: asked.append(driver_url) or "ok")
    code, summary = _session_meeting_other_work(
        monkeypatch, tmp_path, driver.SessionWedged("abc123 warm: the queue would not clear"))
    assert code == 1 and len(asked) == 1 and summary["close_recycle"] == "ok"


@pytest.mark.parametrize("raised, code, key", [
    (driver.OtherClientWork(f"the transport probe did not leave the queue "
                            f"({driver.other_work(1)})"), 3, "other_work"),
    (driver.SessionWedged("the driver would not open a cluster mesh (timeout)"), 1, "wedged"),
])
def test_the_session_open_probe_keeps_other_work_apart_from_a_wedge(
        monkeypatch, tmp_path, raised, code, key):
    got, summary = _session_meeting_other_work(monkeypatch, tmp_path, raised, at_open=True)
    assert got == code
    assert summary[key] == str(raised)
    assert summary["other_work" if key == "wedged" else "wedged"] == ""


@pytest.mark.parametrize("answer, other", [
    (driver.other_work(1), True),
    ("still busy", False),
])
def test_a_transport_probe_behind_other_work_says_so(monkeypatch, answer, other):
    from benchmark.sweep import run

    monkeypatch.setattr(run, "clear_graph", lambda driver_url, mode: {})
    monkeypatch.setattr(run, "queue_and_wait",
                        lambda *args, **kwargs: (300.0, None, "timeout", "p-probe"))
    drained = []
    monkeypatch.setattr(run, "drain",
                        lambda driver_url, prompt_id: drained.append(prompt_id) or answer)
    with pytest.raises(driver.SessionWedged) as raised:
        run.probe_transport({"driver": "http://fake"}, "cluster", "client")
    assert drained == ["p-probe"]
    assert isinstance(raised.value, driver.OtherClientWork) is other
    assert ("another client's work" in str(raised.value)) is other


def test_run_cell_raises_other_work_for_a_drain_or_cache_answer_naming_it():
    from benchmark.sweep import run

    for answer in (driver.other_work(2), "<urlopen error timed out>"):
        wedged = run.cache_wedge({"id": "abc123"}, "probe", answer)
        error = run.session_end(wedged)
        assert isinstance(error, driver.SessionWedged)
        assert isinstance(error, driver.OtherClientWork) == (answer == driver.other_work(2))


@pytest.mark.parametrize("opening", [
    "{family}: reference latents use the 'index_timestep_zero' method",
    "minimax_h3: the packed forward received batch 2, and this family runs batch 1 only.",
])
def test_a_worker_refusal_with_no_readable_opening_is_known_by_its_type(opening):
    # Their raise opens with a value or a name, so the walk over the raise
    # sites finds no literal there, and the refusal read as a crash.
    line = opening.format(family="flux")
    framed = ("A remote actor call has failed.\nTraceback (most recent call last):\n"
              '  File "actor/worker.py", line 1, in sample\n'
              f"dgx_monarch.adapters.base.UnsupportedModelError: {line}\n")

    def entry(message: str, kind: str) -> dict:
        return {"status": {"status_str": "error", "messages": [
            ["execution_error", {"exception_message": message, "exception_type": kind}]]}}

    assert driver.classify_history(entry(framed, "monarch._src.actor.actor_mesh.ActorError")) == (
        "refuse:untyped", framed)
    # A name in the middle of a line, and a crash under a refusal's type, are no refusal.
    for text in ("ValueError: caught UnsupportedModelError: flux", "CUDA error: device-side assert triggered"):
        assert driver.classify_history(entry(text, "dgx_monarch.adapters.base.UnsupportedModelError"))[0] == "crash"


PROMPT = "the-sweeps-own-prompt"


def _card(key: str, kind: str, artifact: str, prompt: str | None = PROMPT) -> dict:
    """A pending card as GET /dgxm/consents lists it; ``prompt`` None is a card that names none."""
    return {"id": f"p-{key}", "key": key, "kind": kind, "class": "K", "artifact": artifact,
            **({"prompt_id": prompt} if prompt is not None else {})}


GUARD = "sol_attn:checkpoint_pin"
KIND = GUARDS[GUARD].consent_kind
CELL = {"waiver_guards": [GUARD], "unets": {"4": "mine.safetensors"}}


def test_a_grant_refuses_a_card_for_another_checkpoint(comfy_factory):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "someone_elses.safetensors")])
    answer = driver.grant_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer["granted"] is False and comfy.posts == []


def test_a_grant_takes_this_cells_card_beside_another_checkpoints(comfy_factory):
    cell = dict(CELL, unets={"4": "sub/mine.safetensors"})
    comfy = comfy_factory(cards=[_card("k-1", KIND, "someone_elses.safetensors"),
                                 _card("k-2", KIND, "sub/mine.safetensors")])
    answer = driver.grant_pending_consent("http://fake", cell, prompt_id=PROMPT)
    assert answer["granted"] is True and answer["key"] == "k-2"
    assert comfy.posts == [("consent", {"action": "accept", "key": "k-2", "id": "p-k-2",
                                        "prompt_id": PROMPT})]


# A card names the checkpoint as the graph did, folder included (a refusal's
# unet_name), or by its file name alone when the refusal named none.
FOLDERED = dict(CELL, unets={"4": "mine/model.safetensors"})


def test_the_same_file_name_in_another_folder_is_another_checkpoint(comfy_factory):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "other/model.safetensors")])
    answer = driver.grant_pending_consent("http://fake", FOLDERED, prompt_id=PROMPT)
    assert answer["granted"] is False and comfy.posts == []
    assert driver.dismiss_pending_consent("http://fake", FOLDERED, prompt_id=PROMPT)["dismissed"] == []
    assert [card["key"] for card in comfy.cards] == ["k-1"]


def test_a_card_naming_only_the_file_name_is_not_taken_for_a_checkpoint_in_a_folder(
        comfy_factory):
    # Any folder's model.safetensors could have raised it, so the match would be a guess.
    comfy = comfy_factory(cards=[_card("k-1", KIND, "model.safetensors")])
    answer = driver.grant_pending_consent("http://fake", FOLDERED, prompt_id=PROMPT)
    assert answer["granted"] is False and comfy.posts == []
    assert "1 card(s) name only the file name" in answer["detail"]
    assert driver.dismiss_pending_consent("http://fake", FOLDERED, prompt_id=PROMPT)["dismissed"] == []
    assert [card["key"] for card in comfy.cards] == ["k-1"]


def test_a_card_with_the_same_relative_name_in_either_slash_is_this_cells(comfy_factory):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine\\model.safetensors")])
    answer = driver.grant_pending_consent("http://fake", FOLDERED, prompt_id=PROMPT)
    assert answer["granted"] is True and answer["key"] == "k-1"
    assert comfy.posts == [("consent", {"action": "accept", "key": "k-1", "id": "p-k-1",
                                        "prompt_id": PROMPT})]


def test_a_dismissal_spares_a_card_for_another_checkpoint(comfy_factory):
    comfy = comfy_factory(cards=[_card("k-1", "waive-known-wrong:ring-pad", "someone_elses.safetensors"),
                                 _card("k-2", "waive-known-wrong:ring-pad", "mine.safetensors")])
    answer = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer["dismissed"] == ["waive-known-wrong:ring-pad"]
    assert [card["key"] for card in comfy.cards] == ["k-1"]
    assert comfy.posts == [("consent", {"action": "dismiss", "key": "k-2", "id": "p-k-2",
                                        "prompt_id": PROMPT})]


# A card names the prompt that raised it. The sweep acts only on a card that
# names the prompt of the leg whose refusal it is answering.


@pytest.mark.parametrize("prompt", ["another-clients-prompt", None])
def test_a_sole_card_another_prompt_raised_or_that_names_none_is_left_alone(comfy_factory, prompt):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors", prompt)])
    answer = driver.grant_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer["granted"] is False
    assert "1 card(s) for this checkpoint name another prompt or none" in answer["detail"]
    assert driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)["dismissed"] == []
    assert comfy.posts == [] and [card["key"] for card in comfy.cards] == ["k-1"]


def test_a_grant_takes_its_own_prompts_card_beside_another_prompts(comfy_factory):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors", "another-clients-prompt"),
                                 _card("k-2", KIND, "mine.safetensors"),
                                 _card("k-3", KIND, "mine.safetensors", None)])
    answer = driver.grant_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer["granted"] is True and answer["key"] == "k-2"
    assert comfy.posts == [("consent", {"action": "accept", "key": "k-2", "id": "p-k-2",
                                        "prompt_id": PROMPT})]


def test_a_dismissal_takes_only_its_own_prompts_cards(comfy_factory):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors", "another-clients-prompt"),
                                 _card("k-2", KIND, "mine.safetensors"),
                                 _card("k-3", KIND, "mine.safetensors", None)])
    answer = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer["dismissed"] == [KIND]
    assert [card["key"] for card in comfy.cards] == ["k-1", "k-3"]
    assert comfy.posts == [("consent", {"action": "dismiss", "key": "k-2", "id": "p-k-2",
                                        "prompt_id": PROMPT})]


def test_a_dismissal_completes_only_when_the_driver_answers_literal_true(
        comfy_factory, monkeypatch):
    comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors")])
    sent: list[dict] = []

    def answered(url, body, headers=None, timeout=120.0):
        sent.append(body)
        return {"ok": True, "dismissed": True}

    monkeypatch.setattr(driver, "post", answered)
    monkeypatch.setattr(driver, "action_headers", lambda *_args: {})
    answer = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer == {"dismissed": [KIND]}
    assert len(sent) == 1 and sent[0]["action"] == "dismiss"


@pytest.mark.parametrize("reply", [
    {"ok": True},
    {"ok": True, "dismissed": False},
    {"ok": True, "dismissed": 1},
    {"ok": True, "dismissed": "true"},
])
def test_a_dismissal_the_driver_answers_with_nothing_dismissed_is_not_recorded_as_done(
        comfy_factory, monkeypatch, reply):
    """Only literal boolean true completes a dismissal; absent, false, 1 and string fail."""
    comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors")])
    sent: list[dict] = []

    def answered(url, body, headers=None, timeout=120.0):
        sent.append(body)
        return reply

    monkeypatch.setattr(driver, "post", answered)
    monkeypatch.setattr(driver, "action_headers", lambda *_args: {})
    answer = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)
    assert answer["dismissed"] == [] and len(sent) == 1
    assert answer["failed"] == [
        f"{KIND}: the driver answered {reply!r} and dismissed nothing"]


@pytest.mark.parametrize("blank", ["", "  \t"])
def test_a_leg_with_no_prompt_id_takes_no_card(comfy_factory, blank):
    """Without a prompt id no card can be known to be the leg's own, so none is touched."""
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors"),
                                 _card("k-2", KIND, "mine.safetensors", None)])
    answer = driver.grant_pending_consent("http://fake", CELL, prompt_id=blank)
    assert answer == {"granted": False, "detail": driver.NO_PROMPT}
    dismissed = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=blank)
    assert dismissed == {"dismissed": [], "detail": driver.NO_PROMPT}
    assert comfy.posts == [] and len(comfy.cards) == 2


def _conflict_error(url: str, body: bytes | None):
    import io
    import urllib.error

    fp = None if body is None else io.BytesIO(body)
    return urllib.error.HTTPError(url, 409, "Conflict", None, fp)


MISSING_PROMPT_DETAIL = (
    "this consent card names no prompt (it was raised where the driver could not tell "
    "which prompt asked), so a request that names one cannot answer it; nothing was "
    "changed, and the card stays for the panel")
TAKEOVER_DETAIL = (
    "this consent card now belongs to another prompt that asked the same question, "
    "so nothing was changed; the card stays for that prompt")


@pytest.mark.parametrize("action", ["accept", "dismiss"])
@pytest.mark.parametrize("detail", [MISSING_PROMPT_DETAIL, TAKEOVER_DETAIL])
def test_a_conflict_records_the_drivers_json_detail_for_both_actions_without_retry(
        comfy_factory, monkeypatch, action, detail):
    """Both accept and dismiss retain distinct 409 JSON detail on a single attempt."""
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors")])
    sent: list[dict] = []
    raw = json.dumps({"ok": False, "detail": detail}).encode("utf-8")

    def conflict(url, body, headers=None, timeout=120.0):
        sent.append(body)
        raise _conflict_error(url, raw)

    monkeypatch.setattr(driver, "post", conflict)
    monkeypatch.setattr(driver, "action_headers", lambda *_args: {})
    if action == "accept":
        answer = driver.grant_pending_consent("http://fake", CELL, prompt_id=PROMPT)
        assert answer == {"granted": False, "detail": f"http 409: {detail}"}
    else:
        answer = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)
        assert answer == {"dismissed": [], "failed": [f"{KIND}: http 409: {detail}"]}
    assert len(sent) == 1 and sent[0]["action"] == action
    assert [card["key"] for card in comfy.cards] == ["k-1"]


@pytest.mark.parametrize("action", ["accept", "dismiss"])
@pytest.mark.parametrize("raw", [
    None,
    b"",
    b"not-json",
    b"\xff\xfe",
    b'["list"]',
    b'{"ok": false}',
    b'{"ok": false, "detail": 7}',
    b'{"ok": false, "detail": " \r\n\t\x00 "}',
    json.dumps({"ok": False, "detail": "x" * 5000}).encode("utf-8"),
])
def test_a_conflict_with_a_malformed_or_oversized_body_falls_back_to_the_http_reason(
        comfy_factory, monkeypatch, action, raw):
    comfy = comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors")])
    sent: list[dict] = []

    def conflict(url, body, headers=None, timeout=120.0):
        sent.append(body)
        raise _conflict_error(url, raw)

    monkeypatch.setattr(driver, "post", conflict)
    monkeypatch.setattr(driver, "action_headers", lambda *_args: {})
    if action == "accept":
        answer = driver.grant_pending_consent("http://fake", CELL, prompt_id=PROMPT)
        assert answer == {"granted": False, "detail": "http 409: Conflict"}
    else:
        answer = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)
        assert answer == {"dismissed": [], "failed": [f"{KIND}: http 409: Conflict"]}
    assert len(sent) == 1 and [card["key"] for card in comfy.cards] == ["k-1"]


@pytest.mark.parametrize("action", ["accept", "dismiss"])
def test_a_conflict_sanitizes_control_bytes_and_bounds_long_json_detail(
        comfy_factory, monkeypatch, action):
    comfy_factory(cards=[_card("k-1", KIND, "mine.safetensors")])
    dirty = "\x1b[31mcard\x00\r\ntaken\u2028over " + ("a" * 500)
    raw = json.dumps({"ok": False, "detail": dirty}).encode("utf-8")
    sent: list[dict] = []

    def conflict(url, body, headers=None, timeout=120.0):
        sent.append(body)
        raise _conflict_error(url, raw)

    monkeypatch.setattr(driver, "post", conflict)
    monkeypatch.setattr(driver, "action_headers", lambda *_args: {})
    if action == "accept":
        recorded = driver.grant_pending_consent("http://fake", CELL, prompt_id=PROMPT)["detail"]
    else:
        recorded = driver.dismiss_pending_consent("http://fake", CELL, prompt_id=PROMPT)["failed"][0]
        assert recorded.startswith(f"{KIND}: ")
        recorded = recorded.removeprefix(f"{KIND}: ")
    assert len(sent) == 1 and recorded.startswith("http 409: card taken over ")
    detail = recorded.removeprefix("http 409: ")
    assert len(detail) <= driver._CONSENT_ERR_DETAIL_LIMIT and detail.endswith("...")
    assert not any(ch in detail for ch in ("\r", "\n", "\x00", "\x1b", "\u2028"))
