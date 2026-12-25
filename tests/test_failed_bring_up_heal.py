"""With auto_heal on, the driver itself ends a failed bring-up's spawn that a running Worker loop may still hold.

A bring-up that failed before every rank's process started may have left its
spawn queued in a Worker loop that stalled rather than died. Every host can
answer gone while that loop still runs, and the spawn lands when it resumes,
so the poison holds and the refusal names the host and `dgxm restart`, which
ends the spawn with its loop. Where auto_heal is on the driver makes that
restart itself, once per set of claims, under one rule: every held host holds
for that reason alone (the dialed loop is listed live), every host answered
gone, and no restart was made for these claims yet. Anything less, and a
restart that fails, leaves today's hold and refusal. The restart is a stand-in
here: no host is reached.
"""
from __future__ import annotations

import threading

import pytest

from dgx_monarch import attach_trace, driver_exit, failed_bring_up, mesh_factory, mesh_liveness
from dgx_monarch.cli import lifecycle
from test_failed_bring_up import (
    ADDRESS_A,
    ADDRESS_B,
    DIALED,
    POISON,
    Runner,
    _config,
    _failed_spawn,
    _line,
    _queued_spawn_session,
    _runtime,
)

NEW_LOOP = "0123456789ab"  # the generation a restarted loop lists


class _Log:
    """Records what the bring-up check logs, so a test reads its trace lines."""

    def __init__(self):
        self.lines: list[str] = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args)

    warning = info

    def traced(self, event):
        parsed = [attach_trace.parse(line) for line in self.lines]
        return [fields for fields in parsed if fields and fields["event"] == event]


@pytest.fixture(autouse=True)
def _fresh_claims_proof_and_heal(monkeypatch):
    monkeypatch.setattr(mesh_factory, "_CREATION_CLEANUP_CLAIMS", {})
    monkeypatch.setattr(failed_bring_up, "_LAST_PROOF", None)
    monkeypatch.setattr(failed_bring_up, "_HEALED_FOR", frozenset(), raising=False)
    monkeypatch.setattr(failed_bring_up, "_HEALING", frozenset(), raising=False)
    monkeypatch.setattr(failed_bring_up, "_NOT_RESTARTED", (frozenset(), ""), raising=False)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)


@pytest.fixture
def log(monkeypatch):
    record = _Log()
    monkeypatch.setattr(failed_bring_up, "log", record)
    return record


class _Restart:
    """Stands in for lifecycle.restart: records each call, then moves box-a's loop unless told not to."""

    def __init__(self, runner, *, answer=True, moves=True, during=None, not_idle=None):
        self.runner, self.answer, self.moves, self.during = runner, answer, moves, during
        self.not_idle = not_idle or {}
        self.calls: list[tuple[object, bool]] = []
        self.proof_during = None

    def __call__(self, config, sync=True, not_idle=None):
        self.calls.append((config, sync))
        self.proof_during = failed_bring_up._LAST_PROOF
        if self.not_idle:
            not_idle.update(self.not_idle)
            return False
        if self.during is not None and len(self.calls) == 1:
            self.during()
        if isinstance(self.answer, BaseException):
            raise self.answer
        if self.moves:
            self.runner.answers[ADDRESS_A] = _line(loop_gens=[NEW_LOOP])
        return self.answer


def _held_on_a(monkeypatch, *, auto_heal=True, answers=None, gens=None, **restart):
    """A spawn never reported settled whose dialed loop still runs on box-a; box-b's is gone."""
    config = _config(ADDRESS_A, ADDRESS_B)
    if auto_heal is not None:
        config.auto_heal = auto_heal
    _failed_spawn(config, spawn_settled=False, loop_gens=dict(DIALED) if gens is None else gens)
    runner = Runner(**(answers or {ADDRESS_A: _line(loop_gens=[DIALED[ADDRESS_A]]),
                                   ADDRESS_B: _line(loop_gens=[])}))
    stand_in = _Restart(runner, **restart)
    monkeypatch.setattr(lifecycle, "restart", stand_in)
    return config, runner, stand_in


def test_a_spawn_a_running_loop_may_hold_is_ended_by_one_worker_restart(monkeypatch, log):
    """The restart ends the queued spawn with its loop; one fresh check then lifts the poison."""
    config, runner, restart = _held_on_a(monkeypatch)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is True

    assert restart.calls == [(config, False)]  # every Worker service, no package sync
    assert runtime["_TRANSPORT_POISON"] is None and mesh_factory.creation_cleanup_pending() is False
    assert runner.asked == [ADDRESS_A, ADDRESS_B, ADDRESS_A, ADDRESS_B]  # the check, then one fresh proof
    assert restart.proof_during[2] == ((ADDRESS_A, "running"),)  # the hold is readable while it runs
    (note,) = log.traced("heal_restart")
    assert note["held"] == ADDRESS_A and note["restarted"] == f"{ADDRESS_A},{ADDRESS_B}"
    assert note["cause"] == "queued_spawn"
    assert failed_bring_up.held_hosts() == ()


@pytest.mark.parametrize("auto_heal", [False, None], ids=["off", "unset"])
def test_without_auto_heal_nothing_restarts_and_the_refusal_names_dgxm_restart(monkeypatch, auto_heal):
    _cfg, runner, restart = _held_on_a(monkeypatch, auto_heal=auto_heal)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert restart.calls == [] and runtime["_TRANSPORT_POISON"] == POISON
    assert failed_bring_up.held_hosts() == ((ADDRESS_A, "running"),)
    assert "restart the Worker service on box-a (dgxm restart)" in failed_bring_up.refusal(POISON)


@pytest.mark.parametrize(("answers", "gens", "held"), [
    ({ADDRESS_A: _line(), ADDRESS_B: _line(loop_gens=[])}, None, ((ADDRESS_A, "unlisted"),)),
    ({ADDRESS_A: _line(loop_gens=[]), ADDRESS_B: _line(loop_gens=[])}, {},
     ((ADDRESS_A, "unrecorded"), (ADDRESS_B, "unrecorded"))),
    ({ADDRESS_A: _line(loop_gens=[DIALED[ADDRESS_A]]), ADDRESS_B: _line()}, None,
     ((ADDRESS_A, "running"), (ADDRESS_B, "unlisted"))),
], ids=["unlisted", "unrecorded", "running_beside_unlisted"])
def test_a_hold_a_worker_restart_may_not_end_restarts_nothing(monkeypatch, answers, gens, held):
    """A host that cannot list its loops, or a loop the attach never recorded: no restart."""
    _cfg, runner, restart = _held_on_a(monkeypatch, answers=answers, gens=gens)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert restart.calls == [] and runtime["_TRANSPORT_POISON"] == POISON
    assert failed_bring_up.held_hosts() == held


@pytest.mark.parametrize("answer", [_line(actors=1, loop_gens=[DIALED[ADDRESS_A]]),
                                    _line(unreadable=1, loop_gens=[DIALED[ADDRESS_A]])],
                         ids=["alive", "unknown"])
def test_no_restart_unless_every_host_answers_gone(monkeypatch, answer):
    """A host that still shows a process, or one it cannot read, is no ground for a restart."""
    _cfg, runner, restart = _held_on_a(
        monkeypatch, answers={ADDRESS_A: answer, ADDRESS_B: _line(loop_gens=[])})
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert restart.calls == [] and runtime["_TRANSPORT_POISON"] == POISON
    assert "dgxm restart" in failed_bring_up.refusal(POISON)


def test_one_set_of_claims_gets_one_restart_even_when_the_hold_stays(monkeypatch, log):
    """A loop the restart did not replace keeps the hold, and the next door does not restart again."""
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    _cfg, runner, restart = _held_on_a(monkeypatch, moves=False)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False
    assert len(runner.asked) == 4  # the restart reported done, so one fresh proof ran
    assert failed_bring_up.release(runtime, runner=runner) is False

    assert len(restart.calls) == 1 and len(log.traced("heal_restart")) == 1
    assert runtime["_TRANSPORT_POISON"] == POISON
    assert failed_bring_up.held_hosts() == ((ADDRESS_A, "running"),)
    assert "restart the Worker service on box-a (dgxm restart)" in failed_bring_up.refusal(POISON)


@pytest.mark.parametrize(("not_idle", "why"), [
    ({ADDRESS_B: "in-use"}, "box-b is in use, with actors running"),
    ({ADDRESS_A: "unread"}, "whether actors run on box-a could not be read"),
])
def test_a_restart_that_did_not_go_ahead_names_the_host_and_the_command(monkeypatch, log, not_idle, why):
    """An actor came after every host answered gone, or its record cannot be read: nothing was
    stopped, the session still refuses, and its words say why and what a person does."""
    _cfg, runner, restart = _held_on_a(monkeypatch, not_idle=not_idle)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert runtime["_TRANSPORT_POISON"] == POISON and runner.asked == [ADDRESS_A, ADDRESS_B]
    text = failed_bring_up.refusal(POISON)
    assert f"the driver's own restart did not go ahead, because {why}" in text
    assert "finish or stop the other renders, then restart the Worker service on box-a (dgxm restart)" in text
    (note,) = log.traced("heal_refused")
    assert note["hosts"] == ",".join(f"{address}={reason}" for address, reason in not_idle.items())
    assert failed_bring_up.restarting() is False

    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    assert failed_bring_up.release(runtime, runner=runner) is False
    assert len(restart.calls) == 1  # once for a bring-up, gone ahead or not


def test_a_later_bring_up_does_not_carry_an_earlier_ones_reason(monkeypatch):
    """Another ComfyUI kept the restart for the first bring-up from going ahead; the second asked for none yet."""
    config, runner, _restart = _held_on_a(monkeypatch, not_idle={ADDRESS_B: "in-use"})
    assert failed_bring_up.release(_runtime(), runner=runner) is False
    assert "did not go ahead" in failed_bring_up.refusal(POISON)

    monkeypatch.setattr(mesh_factory, "_CREATION_CLEANUP_CLAIMS", {})
    _failed_spawn(config, spawn_settled=False, loop_gens=dict(DIALED))
    assert failed_bring_up._not_restarted(failed_bring_up._claims_to_prove()) == ""
    assert "did not go ahead" not in failed_bring_up.refusal(POISON) + failed_bring_up.keeps_them_remedy()


def test_the_remedy_tail_says_the_drivers_restart_did_not_go_ahead(monkeypatch, tmp_path):
    refusal, remedy, made = _shown(monkeypatch, tmp_path, auto_heal=True, restart={ADDRESS_B: "in-use"})

    assert made == [False]
    for text in (refusal, remedy):
        assert "did not go ahead, because box-b is in use, with actors running, and it makes no other" in text
        assert text.endswith("needs dgxm restart once the other renders are finished or stopped")
        assert TAIL_SPENT not in text and TAIL_HEALS not in text


@pytest.mark.parametrize("answer", [False, None, RuntimeError("ssh: connect to host box-a")],
                         ids=["failed", "unknown", "raised"])
def test_a_restart_that_does_not_finish_leaves_the_hold_as_it_was(monkeypatch, log, answer):
    """No fresh proof, the stored check untouched, and no second restart at the next door."""
    _cfg, runner, restart = _held_on_a(monkeypatch, answer=answer, moves=False)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert runner.asked == [ADDRESS_A, ADDRESS_B]
    assert failed_bring_up._LAST_PROOF is restart.proof_during
    assert runtime["_TRANSPORT_POISON"] == POISON and mesh_factory.creation_cleanup_pending() is True
    assert "restart the Worker service on box-a (dgxm restart)" in failed_bring_up.refusal(POISON)
    assert any("the hold stays" in line for line in log.lines)
    assert failed_bring_up.restarting() is False  # the in-flight mark is freed

    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    assert failed_bring_up.release(runtime, runner=runner) is False
    assert len(restart.calls) == 1 and len(runner.asked) == 4  # the next door asks again


def test_a_door_that_asks_while_the_restart_runs_does_not_restart_again(monkeypatch):
    runtime = _runtime()
    inner: list[bool] = []
    _cfg, runner, restart = _held_on_a(
        monkeypatch, during=lambda: inner.append(failed_bring_up.release(runtime, runner=runner)))

    assert failed_bring_up.release(runtime, runner=runner) is True

    assert inner == [False] and len(restart.calls) == 1
    assert runtime["_TRANSPORT_POISON"] is None


STOPPED = {ADDRESS_A: _line(loop_gens=[]), ADDRESS_B: _line(loop_gens=[])}  # every loop down, none started


def test_a_door_between_the_restarts_stop_and_its_start_asks_no_host_and_names_the_restart(monkeypatch):
    """Every loop is stopped and none started yet: a proof now would read gone with nothing held."""
    from dgx_monarch import mesh_health

    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)  # that door comes more than 2 s later
    runtime, seen = _runtime(), {}

    def stop_then_a_second_door():
        runner.answers.update(STOPPED)
        door = Runner(**STOPPED)
        row = mesh_health.health_of([], poison=POISON)
        seen.update(lifted=failed_bring_up.release(runtime, runner=door), asked=list(door.asked),
                    poison=runtime["_TRANSPORT_POISON"], refusal=failed_bring_up.refusal(POISON),
                    reason=row.reason, remedy=row.remedy)  # read now: the row reads the live state

    _cfg, runner, restart = _held_on_a(monkeypatch, during=stop_then_a_second_door)

    assert failed_bring_up.release(runtime, runner=runner) is True  # the restart's own door, after its start

    assert seen["lifted"] is False and seen["asked"] == [] and seen["poison"] == POISON
    assert ("the driver is restarting every Worker service, which ends the loop that may hold it on box-a, "
            "so wait for that restart to finish") in seen["refusal"]
    assert "dgxm restart" not in seen["refusal"]
    assert "the driver is restarting every Worker service" in seen["reason"]
    assert seen["remedy"].startswith("wait for that restart to finish")
    assert len(restart.calls) == 1 and failed_bring_up.restarting() is False


def test_a_check_already_asking_when_the_restart_is_marked_does_not_lift(monkeypatch):
    """A door that began its check before the restart and reads every loop stopped still lifts nothing."""
    runtime, outcome = _runtime(), []
    asking, go = threading.Event(), threading.Event()

    class _Late(Runner):
        def __call__(self, config, host, script, timeout=None):
            if not self.asked:
                asking.set()
                go.wait(10.0)
            self.answers = STOPPED  # read after the restart's stop
            return super().__call__(config, host, script, timeout)

    door = threading.Thread(target=lambda: outcome.append(failed_bring_up.release(runtime, runner=_Late())))
    _cfg, runner, restart = _held_on_a(monkeypatch, during=lambda: (go.set(), door.join(10.0)))
    door.start()
    assert asking.wait(10.0)

    assert failed_bring_up.release(runtime, runner=runner) is True

    door.join(10.0)
    assert outcome == [False] and len(restart.calls) == 1


@pytest.mark.parametrize("change", ["lifted", "creating"])
def test_no_restart_once_another_door_lifted_the_poison_or_creates(monkeypatch, change):
    """Read again under the lock the lift takes: a restart then would stop a fleet being built."""
    runtime = _runtime()

    def another_door():
        if failed_bring_up._LAST_PROOF is not None and not runtime.get("changed"):
            runtime["changed"] = True
            if change == "lifted":
                runtime["_TRANSPORT_POISON"] = None
            else:
                runtime["_MESH_CREATING"]["key"] = object()
        return False

    monkeypatch.setattr(driver_exit, "exiting", another_door)
    _cfg, runner, restart = _held_on_a(monkeypatch)

    assert failed_bring_up.release(runtime, runner=runner) is False
    assert restart.calls == []


def test_a_render_in_the_restarts_gap_is_refused_and_the_next_one_builds_the_fleet(monkeypatch, tmp_path):
    """Through the doors: a Reset restarts every Worker service while a render arrives after its stop."""
    from dgx_monarch.nodes import recycle_drain

    scans, (mesh, fresh, calls, _asked) = _queued_spawn_session(monkeypatch, tmp_path)
    calls[0].config.auto_heal = True
    scans.loops = {ADDRESS_A: [(6001, 4000, "T")], ADDRESS_B: [(7002, 5000, "S")]}
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    stopped, start = threading.Event(), threading.Event()
    restarts: list[bool] = []

    def restart(config, sync=True, not_idle=None):
        restarts.append(sync)
        scans.loops = {ADDRESS_A: [], ADDRESS_B: []}  # down(): every loop stopped
        stopped.set()
        start.wait(10.0)  # up(): still to come
        scans.loops = {ADDRESS_A: [(7001, 5000, "S")], ADDRESS_B: [(7003, 5000, "S")]}
        return True

    monkeypatch.setattr(lifecycle, "restart", restart)
    answers: list[object] = []
    reset = threading.Thread(target=lambda: answers.append(recycle_drain.recycle_attached_mesh()))
    reset.start()
    assert stopped.wait(10.0)

    with pytest.raises(mesh.MeshAttachError, match="the driver is restarting every Worker service"):
        mesh.get_mesh(mode="cluster")
    assert len(calls) == 1 and reset.is_alive()  # no fleet built while the restart runs

    start.set()
    reset.join(10.0)
    assert answers[0][0]["status"] == "poison_released"
    assert mesh.get_mesh(mode="cluster").procs is fresh
    assert restarts == [False] and len(calls) == 2


def test_no_restart_once_the_driver_is_exiting(monkeypatch):
    """An exit that begins after the check stored its hold and before the restart: nothing restarts."""
    monkeypatch.setattr(driver_exit, "exiting", lambda: failed_bring_up._LAST_PROOF is not None)
    _cfg, runner, restart = _held_on_a(monkeypatch)
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert restart.calls == [] and runtime["_TRANSPORT_POISON"] == POISON


@pytest.mark.parametrize("when", ["inside_the_restart", "inside_the_fresh_check"])
def test_an_exit_that_begins_once_the_restart_started_asks_no_more_and_lifts_nothing(monkeypatch, when):
    """The restart runs to its end; an exit begun inside it asks no host, and one begun inside the fresh check lifts nothing."""
    exit_begun = threading.Event()
    monkeypatch.setattr(driver_exit, "exiting", exit_begun.is_set)
    _cfg, runner, restart = _held_on_a(monkeypatch, during=exit_begun.set if when == "inside_the_restart" else None)
    runtime = _runtime()

    def ask(config, host, script, timeout=None):
        answer = runner(config, host, script, timeout=timeout)
        if when == "inside_the_fresh_check" and len(runner.asked) > 2:
            exit_begun.set()
        return answer

    assert failed_bring_up.release(runtime, runner=ask) is False

    assert len(restart.calls) == 1
    assert len(runner.asked) == (2 if when == "inside_the_restart" else 4)
    assert runtime["_TRANSPORT_POISON"] == POISON and mesh_factory.creation_cleanup_pending() is True


def test_a_fresh_check_that_holds_for_another_reason_is_the_hold_the_refusal_names(monkeypatch):
    """After a finished restart box-a cannot list its loops: the refusal names that, not the restart it had."""
    _cfg, runner, restart = _held_on_a(monkeypatch, moves=False)
    restart.during = lambda: runner.answers.update({ADDRESS_A: _line()})
    runtime = _runtime()

    assert failed_bring_up.release(runtime, runner=runner) is False

    assert len(restart.calls) == 1 and len(runner.asked) == 4
    assert failed_bring_up.held_hosts() == ((ADDRESS_A, "unlisted"),)
    text = failed_bring_up.refusal(POISON)
    assert "box-a could not list its Worker loops" in text and "run dgxm up" in text
    assert "the Worker loop it attached to still runs" not in text


def test_a_restart_is_not_marked_while_another_door_lifts_the_poison(monkeypatch):
    """The mark and the lift take the same lock: a restart marked inside a lift would stop the fleet built next."""
    runtime, outcome = _runtime(), {}
    paused, go = threading.Event(), threading.Event()
    _cfg, gone, restart = _held_on_a(monkeypatch, answers={ADDRESS_A: _line(loop_gens=[NEW_LOOP]),
                                                          ADDRESS_B: _line(loop_gens=[])})

    class _Paused(Runner):
        """The healing door's check: box-a still runs the dialed loop; it pauses before its hold is read."""

        def __call__(self, config, host, script, timeout=None):
            answer = super().__call__(config, host, script, timeout)
            if len(self.asked) == 2:
                paused.set()
                go.wait(10.0)
            return answer

    healing = _Paused(**{ADDRESS_A: _line(loop_gens=[DIALED[ADDRESS_A]]), ADDRESS_B: _line(loop_gens=[])})
    door = threading.Thread(target=lambda: outcome.update(healed=failed_bring_up.release(runtime, runner=healing)))
    real = failed_bring_up._retire_claims

    def lifting(claims):
        go.set()  # the healing door reads its hold and tries to mark its restart now
        door.join(1.0)
        return real(claims)

    monkeypatch.setattr(failed_bring_up, "_retire_claims", lifting)
    door.start()
    assert paused.wait(10.0)

    assert failed_bring_up.release(runtime, runner=gone, fresh=True) is True  # the lifting door

    door.join(10.0)
    assert outcome == {"healed": False} and restart.calls == []
    assert runtime["_TRANSPORT_POISON"] is None and failed_bring_up.restarting() is False


def test_a_spawn_that_settled_lifts_with_no_restart(monkeypatch):
    """Nothing can still be queued, so the same loops running hold nothing."""
    config = _config(ADDRESS_A, ADDRESS_B)
    config.auto_heal = True
    _failed_spawn(config, loop_gens=dict(DIALED))
    line = _line(loop_gens=[DIALED[ADDRESS_A], DIALED[ADDRESS_B]])
    runner = Runner(**{ADDRESS_A: line, ADDRESS_B: line})
    restart = _Restart(runner)
    monkeypatch.setattr(lifecycle, "restart", restart)

    assert failed_bring_up.release(_runtime(), runner=runner) is True
    assert restart.calls == []


@pytest.mark.parametrize("door", ["render", "reset"])
def test_the_next_render_or_reset_restarts_the_workers_once_and_a_fresh_fleet_follows(
        monkeypatch, tmp_path, door):
    """Through the doors: the loop box-a's spawn was queued in still runs, frozen, until the restart."""
    from dgx_monarch.nodes import recycle_drain

    scans, (mesh, fresh, calls, _asked) = _queued_spawn_session(monkeypatch, tmp_path)
    calls[0].config.auto_heal = True
    scans.loops = {ADDRESS_A: [(6001, 4000, "T")], ADDRESS_B: [(7002, 5000, "S")]}
    restarts: list[bool] = []

    def restart(config, sync=True, not_idle=None):
        restarts.append(sync)
        scans.loops[ADDRESS_A] = [(7001, 5000, "S")]
        return True

    monkeypatch.setattr(lifecycle, "restart", restart)

    if door == "reset":
        payload, _status = recycle_drain.recycle_attached_mesh()
        assert payload["status"] == "poison_released"
    assert mesh.get_mesh(mode="cluster").procs is fresh
    assert restarts == [False] and len(calls) == 2


# What a check that read a host alive tells the reader about an unsettled spawn, by what the
# driver will still do for it (keeps_them_remedy's tail, shown in get_mesh's refusal and the mesh row).
TAIL_OFF = ("though once no other ComfyUI renders on these Workers, an unsettled spawn still needs "
            "dgxm restart to replace its Worker loop before the next check can lift this")
TAIL_HEALS = ("and once they are gone, if all that still holds this is a Worker loop the bring-up "
              "attached to that still runs, the next check restarts every Worker service itself, once "
              "for this bring-up (auto_heal), so dgxm restart is not needed for it")
TAIL_SPENT = ("but the driver has already made its one Worker restart for this bring-up (auto_heal) "
              "and makes no other, so once no other ComfyUI renders on these Workers, an unsettled spawn "
              "whose Worker loop still runs needs dgxm restart to replace that loop before the next check "
              "can lift this")
PROMISE = "restarts every Worker service itself"
NOT_YET = object()  # no check has held on a loop yet, so no restart was asked


class _OlderPackage:
    """A host's real scan as a package too old to list its loops prints it: no loop list."""

    def __init__(self, scans, hosts):
        self.scans, self.hosts, self.asked = scans, hosts, scans.asked

    def __call__(self, config, host, script, timeout=None):
        import json
        from types import SimpleNamespace

        answer = self.scans(config, host, script, timeout=timeout)
        if host.address not in self.hosts:
            return answer
        line = json.loads(answer.stdout)
        line.pop("loop_gens", None)
        return SimpleNamespace(returncode=0, stdout=json.dumps(line), stderr="")


def _shown(monkeypatch, tmp_path, *, auto_heal, restart=NOT_YET, alive=True, unlisted=(), recorded=True):
    """A queued spawn whose frozen loop still runs on box-a, read through get_mesh and the mesh row.

    With ``restart`` the first check holds on that loop and the driver's restart answers
    it (``made`` records each one); then, with ``alive``, box-b reads a live process, so the
    words shown are the remedy tail. Returns the refusal, the row's remedy and ``made``.
    """
    from dgx_monarch import mesh_health

    scans, (mesh, _fresh, calls, _asked) = _queued_spawn_session(monkeypatch, tmp_path)
    if auto_heal is not None:
        calls[0].config.auto_heal = auto_heal
    if not recorded:
        calls[0].loop_gens = {}
    if unlisted:
        monkeypatch.setattr(lifecycle, "run_on_host", _OlderPackage(scans, unlisted))
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    made: list[bool] = []

    def stand_in(_config, sync=True, not_idle=None):
        made.append(sync)
        if isinstance(restart, BaseException):
            raise restart
        if isinstance(restart, dict):
            not_idle.update(restart)
            return False
        return restart

    monkeypatch.setattr(lifecycle, "restart", stand_in)
    scans.loops = {ADDRESS_A: [(6001, 4000, "T")], ADDRESS_B: [(7002, 5000, "S")]}
    if restart is not NOT_YET:
        with pytest.raises(mesh.MeshAttachError, match="still runs on box-a"):
            mesh.get_mesh(mode="cluster")
        assert made == [False]  # the driver's one restart, of every Worker service
    if alive:
        scans.zombie_leaders = {ADDRESS_B: "2"}  # a process box-b's scan cannot rule out
    with pytest.raises(mesh.MeshAttachError) as refused:
        mesh.get_mesh(mode="cluster")
    row = mesh_health.health_of([], poison=mesh._TRANSPORT_POISON)
    return str(refused.value), row.remedy, made


@pytest.mark.parametrize("auto_heal", [False, None], ids=["off", "unset"])
def test_without_auto_heal_the_remedy_tail_says_dgxm_restart_replaces_the_loop(monkeypatch, tmp_path, auto_heal):
    refusal, remedy, made = _shown(monkeypatch, tmp_path, auto_heal=auto_heal)

    assert made == []
    for text in (refusal, remedy):
        assert text.endswith(TAIL_OFF) and PROMISE not in text


def test_before_any_restart_the_remedy_tail_says_the_driver_makes_it_and_on_what_condition(monkeypatch, tmp_path):
    """auto_heal on and nothing asked of it yet: the reader need not run dgxm restart for the spawn."""
    refusal, remedy, made = _shown(monkeypatch, tmp_path, auto_heal=True)

    assert made == []  # a host read alive: no ground for a restart yet
    for text in (refusal, remedy):
        assert text.endswith(TAIL_HEALS) and TAIL_OFF not in text
        assert "may belong to another ComfyUI" in text and "Only then run dgxm restart" in text


@pytest.mark.parametrize("restart", [False, None, RuntimeError("ssh: connect to host box-a"), True],
                         ids=["failed", "unknown", "raised", "done_but_the_loop_stays"])
def test_once_the_drivers_one_restart_is_spent_the_remedy_tail_says_dgxm_restart_is_needed(
        monkeypatch, tmp_path, restart):
    """A restart that failed, raised, has no known outcome or left the loop: never read as one that worked."""
    refusal, remedy, made = _shown(monkeypatch, tmp_path, auto_heal=True, restart=restart)

    assert made == [False]  # the check that read box-b alive made no second restart
    for text in (refusal, remedy):
        assert text.endswith(TAIL_SPENT) and TAIL_HEALS not in text


@pytest.mark.parametrize(("unlisted", "recorded", "remedies"), [
    ((ADDRESS_A, ADDRESS_B), True, ["run dgxm up"]),
    ((), False, ["restart ComfyUI"]),
    ((ADDRESS_B,), True, ["restart the Worker service on box-a (dgxm restart)", "run dgxm up"]),
], ids=["unlisted", "unrecorded", "running_beside_unlisted"])
def test_a_hold_for_another_reason_names_its_own_remedy_and_promises_no_restart(
        monkeypatch, tmp_path, unlisted, recorded, remedies):
    """auto_heal on, every host gone: the driver restarts nothing, and no word shown says it will."""
    refusal, remedy, made = _shown(monkeypatch, tmp_path, auto_heal=True, alive=False,
                                   unlisted=unlisted, recorded=recorded)

    assert made == []
    assert "may still have a spawn queued in a Worker loop" in refusal
    for text in (refusal, remedy):
        assert all(words in text for words in remedies)
        # A command that ends every actor waits for the other renders; a ComfyUI restart ends none of them.
        first = "once no other ComfyUI renders on these Workers, "
        assert text.count(first) == len([words for words in remedies if "ComfyUI" not in words])
        assert PROMISE not in text and "auto_heal" not in text
