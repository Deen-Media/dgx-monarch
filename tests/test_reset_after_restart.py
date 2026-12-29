"""Reset attached mesh after every Worker loop restarted under the attached fleet.

docs/TROUBLESHOOTING.md #2 and #87. After `dgxm restart` the old fleet's actors
died with their loops, but the Reset holds the deliberate-teardown token, so no
supervision event records that death. Its stop then asked no liveness proof,
Monarch could end it with a timeout, and that timeout was read as one with no
death behind it: a latch nothing but a ComfyUI restart lifts. The Reset now reads
every loop's id first, as the render's restart heal does, and when every loop
serves a new id it records the death, so its stop ends on the fleet-wide
liveness proof and a timeout is the after-death one the proof releases.

A Reset pressed while `dgxm restart` still ran, or after one host's restart, finds
not every loop moved and keeps that rule. Its timeout is read again at each door
that asks the proof: once every loop serves a new id it becomes the after-death
one, so `dgxm restart` on every host heals it with no ComfyUI restart.

CPU only. The id reading, the host scan and Monarch's stop are stood in; the
Reset transaction, the stop's proof slots, the latch and its release are the
real code.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from dgx_monarch import (
    mesh_attach,
    mesh_liveness,
    mesh_recycle,
    mesh_safety,
    mesh_stop,
    mesh_teardown,
    restart_evidence,
    restart_reattach,
)
from dgx_monarch.cli import listener_generation
from dgx_monarch.mesh_recycle import RecycleStatus

A, B = "tcp://192.0.2.1:26600", "tcp://192.0.2.2:26600"
OLD = {A: "aaaaaaaaaaaa0001", B: "bbbbbbbbbbbb0001"}
NEW = {A: "aaaaaaaaaaaa0002", B: "bbbbbbbbbbbb0002"}
STOP_BOUND_S = 0.5


class NeverAcknowledged:
    """A stop sent to actors whose loops restarted: nothing at the old ids answers."""

    def __init__(self) -> None:
        self.reasons: list[str] = []

    def stop(self, reason):
        self.reasons.append(reason)

        def get(timeout):
            time.sleep(timeout)
            raise TimeoutError("stop acknowledgement timed out")

        return SimpleNamespace(get=get)


def _config():
    return SimpleNamespace(
        hosts=(SimpleNamespace(address=A, name="h1"), SimpleNamespace(address=B, name="h2")),
        python_bin="~/venv/bin/python", worker_args={}, source="")


def _handle(config=None):
    from dgx_monarch.mesh import MeshHandle

    return MeshHandle(
        config=_config() if config is None else config, hosts=None,
        procs=NeverAcknowledged(), workers=None, world=2, gpus_per_host=1, n_hosts=2,
        comfy_dir="", owns_hosts=True)


def _evidence(answer: str):
    return mesh_liveness.LivenessEvidence(answer, ((A, answer), (B, answer)), time.monotonic())


@pytest.fixture
def fleet(monkeypatch):
    """Two dialed loops, a short stop, and stand-ins for the reading and the scans."""
    monkeypatch.setattr(mesh_safety, "_TEARDOWN_STATE", ({}, float("-inf"), 0))
    monkeypatch.setattr(mesh_attach, "_LAST_DIALED", dict(OLD))
    state = SimpleNamespace(ids=dict(NEW), reads=[], proofs=[], gone_in_stop=True,
                            after="gone", probes=0, handle=None)

    def read(_config, **kwargs):
        owned = getattr(getattr(state.handle, "lock", None), "_is_owned", lambda: False)
        state.reads.append((kwargs.get("timeout"), owned()))
        return {address: {"proc_id": value} for address, value in state.ids.items()}

    def fleet_gone(handle, **_kwargs):
        state.proofs.append(handle)
        return state.gone_in_stop

    def probe(_handle, **_kwargs):
        state.probes += 1
        return _evidence(state.after)

    monkeypatch.setattr(listener_generation, "fleet", read)
    monkeypatch.setattr(mesh_liveness, "fleet_gone", fleet_gone)
    monkeypatch.setattr(mesh_liveness, "probe_fleet", probe)
    monkeypatch.setattr(mesh_teardown, "proc_stop_bound_s", lambda: STOP_BOUND_S)
    monkeypatch.setattr(mesh_stop, "ACTOR_STOP_S", 0.05)
    monkeypatch.setattr(mesh_stop, "PROOF_AT_S", (0.05,))
    monkeypatch.setattr(mesh_stop, "PROOF_EVERY_S", 0.1)
    monkeypatch.setattr(mesh_stop, "PROOF_BUDGET_S", 0.2)
    monkeypatch.setattr(mesh_stop, "PROOF_MIN_S", 0.02)
    return state


def _reset(state, handle):
    state.handle = handle
    calls: list[str] = []
    outcome = mesh_recycle.recycle_detailed_impl(
        handle, lambda: calls.append("retire"), lambda: calls.append("evict"))
    return outcome, calls


def test_a_reset_after_every_loop_restarted_ends_on_the_liveness_proof(fleet):
    """H8: the stop is never acknowledged, and every host shows the old processes gone."""
    handle = _handle()
    outcome, calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.RECYCLED, outcome.detail
    assert calls == ["evict"]
    assert fleet.proofs == [handle]
    assert handle.teardown_complete is True and handle.replacement_blocked is None
    assert handle._supervision_death_report.startswith("worker restart: ")


def test_a_reset_reads_the_ids_its_own_fleet_dialed(fleet, monkeypatch):
    """Another fleet on the same loops attached again after the restart, so this process's
    last dial already names the new ids."""
    monkeypatch.setattr(mesh_attach, "_LAST_DIALED", dict(NEW))
    handle = _handle()
    handle.dialed_ids = dict(OLD)
    outcome, _calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.RECYCLED, outcome.detail
    assert handle._supervision_death_report.startswith("worker restart: ")


def test_a_reset_whose_stop_times_out_after_a_restart_is_released_by_the_proof(fleet):
    """The proof never read gone inside the stop; Monarch ended it with a timeout.
    That timeout has the restart behind it, so the proof the Reset asks next releases it."""
    fleet.gone_in_stop = False
    handle = _handle()
    outcome, calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.RECYCLED, outcome.detail
    assert calls == ["retire"]
    assert fleet.probes == 1
    assert handle.teardown_complete is True


def test_a_restart_timeout_the_proof_cannot_release_yet_heals_at_the_next_attach(fleet):
    """Old processes still answer when the Reset asks: it says the next render checks
    again, and that render's door releases the latch once every host reads gone."""
    fleet.gone_in_stop, fleet.after = False, "alive"
    handle = _handle()
    outcome, _calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.PROC_STOP_TIMED_OUT
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
    assert mesh_teardown.sentence_for_cause(
        mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH) in outcome.detail
    assert "answered alive" in outcome.detail
    handle._liveness_evidence = None
    fleet.after = "gone"
    assert mesh_liveness.try_release(handle) is True
    assert handle.teardown_complete is True


@pytest.mark.parametrize("now", [
    dict(OLD),
    {A: NEW[A], B: OLD[B]},
    {A: NEW[A], B: "not-an-id"},
], ids=["no_loop_moved", "one_loop_moved", "one_id_unreadable"])
def test_without_every_loop_on_a_new_id_the_reset_keeps_the_deliberate_rule(fleet, now):
    """An unknown is never read as a death: the stop asks no proof, and its timeout
    stays the one no probe releases (TROUBLESHOOTING #87)."""
    fleet.ids = now
    handle = _handle()
    outcome, _calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.PROC_STOP_TIMED_OUT
    assert fleet.proofs == [] and fleet.probes == 0
    assert getattr(handle, "_supervision_death_report", None) is None
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE
    assert mesh_teardown.sentence_for_cause(
        mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE) in outcome.detail
    assert mesh_liveness.try_release(handle) is False


def test_the_ids_are_read_once_before_the_lock_with_the_short_bound(fleet):
    handle = _handle()
    _reset(fleet, handle)
    assert fleet.reads == [(restart_reattach.PRECHECK_PROBE_S, False)]


def test_a_refused_reset_records_no_death(fleet):
    """Every loop moved, but a render still holds a sample lease: the Reset refuses
    as before, stops nothing and leaves the handle as it found it."""
    handle = _handle()
    handle.sample_leases = {"render": 1}
    outcome, calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.ACTIVE_WORK
    assert calls == [] and handle.procs.reasons == []
    assert getattr(handle, "_supervision_death_report", None) is None


class _Group:
    """The NCCL group teardown no actor answers once its loop restarted."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def call(self, **_flags):
        def get(timeout):
            self.waits.append(timeout)
            raise RuntimeError("monitor stopped before reporting a failure")

        return SimpleNamespace(get=get)


@pytest.mark.parametrize(("now", "wait_s"), [
    (dict(NEW), restart_reattach.STOP_BOUND_S),
    (dict(OLD), mesh_recycle.GROUP_TEARDOWN_S),
], ids=["every_loop_moved", "no_loop_moved"])
def test_the_group_teardown_waits_the_restart_heals_bound_only_after_a_restart(fleet, now, wait_s):
    fleet.ids = now
    handle = _handle()
    group = _Group()
    handle.workers = SimpleNamespace(teardown_group=group)
    handle.setup_key = ("topology",)
    _reset(fleet, handle)
    assert group.waits == [wait_s]
    assert handle.setup_key is None


@pytest.mark.parametrize("shape", ["no_hosts", "blocked", "defunct"])
def test_no_reading_for_a_fleet_that_is_not_live_and_cluster(fleet, shape):
    """A local fleet has no loops to read; a blocked or defunct one keeps its own path.
    (A stop timeout with no death is read by the door instead: the tests below.)"""
    handle = _handle(config=SimpleNamespace(hosts=()) if shape == "no_hosts" else None)
    if shape == "blocked":
        handle.replacement_blocked = "an earlier stop failed"
        handle._block_cause = mesh_teardown.TAG_STOP_REPORTED_FAILURE
    if shape == "defunct":
        handle.defunct = True
    _reset(fleet, handle)
    assert fleet.reads == []


def test_an_exit_during_the_reading_records_no_death(fleet, monkeypatch):
    from dgx_monarch import driver_exit

    monkeypatch.setattr(driver_exit, "_EXITING", threading.Event())
    real = listener_generation.fleet

    def read_then_exit(config, **kwargs):
        driver_exit._EXITING.set()
        return real(config, **kwargs)

    monkeypatch.setattr(listener_generation, "fleet", read_then_exit)
    handle = _handle()
    with pytest.raises(driver_exit.DriverExitingError):
        _reset(fleet, handle)
    assert getattr(handle, "_supervision_death_report", None) is None
    assert handle.procs.reasons == []


# ------------------------- a stop that timed out with no worker death behind it


def _deliberate(fleet, monkeypatch, now=None):
    """A Reset that found no loop moved, then timed out: the latch a probe alone never lifts.

    The doors below read the loops after it; a zero reuse window lets each one read."""
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    fleet.ids = dict(OLD)
    handle = _handle()
    outcome, _calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.PROC_STOP_TIMED_OUT
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE
    fleet.reads.clear()
    fleet.ids = dict(NEW) if now is None else now
    return handle


def test_dgxm_restart_after_a_deliberate_timeout_lets_the_next_render_replace_the_fleet(
        fleet, monkeypatch):
    """The render's door reads every loop on a new id, records the death, and releases
    on the fleet-wide proof. The reading holds no lock and uses the first read's bound."""
    handle = _deliberate(fleet, monkeypatch)
    assert mesh_liveness.try_release(handle) is True
    assert handle.teardown_complete is True and handle.replacement_blocked is None
    assert handle._supervision_death_report.startswith(restart_evidence.REPORT_PREFIX)
    assert fleet.reads == [(restart_reattach.PRECHECK_PROBE_S, False)]
    assert fleet.probes == 1


def test_a_reset_after_dgxm_restart_clears_a_deliberate_latch(fleet, monkeypatch):
    handle = _deliberate(fleet, monkeypatch)
    outcome, calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.RECYCLED and outcome.already_recycled is True
    assert calls == ["retire"]


class _RestartDuringTheStop(NeverAcknowledged):
    """`dgxm restart` finishes while the Reset's stop waits: every loop moves meanwhile."""

    def __init__(self, fleet) -> None:
        super().__init__()
        self.fleet = fleet

    def stop(self, reason):
        self.fleet.ids = dict(NEW)
        return super().stop(reason)


def test_a_reset_pressed_during_dgxm_restart_is_released_once_its_restart_ends(
        fleet, monkeypatch):
    """The Reset read the old ids, so its stop asked no proof and timed out. When it
    asks once more after the stop, every loop is new and every host reads gone."""
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    fleet.ids = dict(OLD)
    handle = _handle()
    handle.procs = _RestartDuringTheStop(fleet)
    outcome, calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.RECYCLED, outcome.detail
    assert calls == ["retire"] and fleet.proofs == []
    assert [owned for _timeout, owned in fleet.reads] == [False, False]


@pytest.mark.parametrize("now", [
    dict(OLD),
    {A: NEW[A], B: OLD[B]},
    {A: NEW[A], B: "not-an-id"},
], ids=["no_loop_moved", "one_host_restarted", "one_id_unreadable"])
def test_a_deliberate_latch_stays_while_not_every_loop_moved(fleet, monkeypatch, now):
    """One host restarted, none, or an id that cannot be read: nothing is recorded and no
    probe runs, so the latch stays, and both doors still name `dgxm restart`."""
    handle = _deliberate(fleet, monkeypatch, now)
    assert mesh_liveness.try_release(handle) is False
    outcome, _calls = _reset(fleet, handle)
    assert outcome.status is RecycleStatus.PRIOR_TEARDOWN_UNKNOWN
    assert "`dgxm restart`" in outcome.detail
    assert fleet.probes == 0 and len(fleet.reads) == 2
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE
    assert getattr(handle, "_supervision_death_report", None) is None


def test_every_loop_moved_but_a_host_still_holds_them_keeps_the_latch(fleet, monkeypatch):
    """The reading alone lifts nothing: the proof reads a host alive, so the latch stays
    with the after-death words and that host's answer."""
    handle = _deliberate(fleet, monkeypatch)
    fleet.after = "alive"
    assert mesh_liveness.try_release(handle) is False
    assert handle.teardown_complete is False
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH
    text = mesh_teardown.blocked_refusal(handle, mesh_teardown.ENSURE_LIVE_DOOR)
    assert mesh_teardown.sentence_for_cause(mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH) in text
    assert "answered alive" in text


def test_the_reading_is_reused_inside_the_probe_window(fleet, monkeypatch):
    handle = _deliberate(fleet, monkeypatch, dict(OLD))
    assert mesh_liveness.try_release(handle) is False
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 60.0)
    fleet.ids = dict(NEW)
    for _ in range(3):
        assert mesh_liveness.try_release(handle) is False
    assert len(fleet.reads) == 1
    monkeypatch.setattr(mesh_liveness, "PROBE_MIN_INTERVAL_S", 0.0)
    assert mesh_liveness.try_release(handle) is True
    assert len(fleet.reads) == 2


def test_a_loop_this_driver_never_dialed_is_not_read(fleet, monkeypatch):
    handle = _deliberate(fleet, monkeypatch)
    monkeypatch.setattr(mesh_attach, "_LAST_DIALED", {A: OLD[A]})
    assert mesh_liveness.try_release(handle) is False
    assert fleet.reads == []


@pytest.mark.parametrize("cause", [
    mesh_teardown.TAG_STOP_REPORTED_FAILURE,
    mesh_teardown.TAG_STOP_INTERRUPTED,
    mesh_teardown.TAG_SETUP_ROLLBACK_INTERRUPTED,
    mesh_teardown.TAG_CREATION_CLEANUP_UNCONFIRMED,
])
def test_only_a_timeout_with_no_death_is_read_again(fleet, monkeypatch, cause):
    handle = _deliberate(fleet, monkeypatch)
    handle._block_cause = cause
    assert mesh_liveness.try_release(handle) is False
    assert fleet.reads == [] and mesh_teardown.block_cause(handle) == cause


def test_an_exit_during_the_doors_reading_changes_nothing(fleet, monkeypatch):
    from dgx_monarch import driver_exit

    handle = _deliberate(fleet, monkeypatch)
    monkeypatch.setattr(driver_exit, "_EXITING", threading.Event())
    real = listener_generation.fleet

    def read_then_exit(config, **kwargs):
        driver_exit._EXITING.set()
        return real(config, **kwargs)

    monkeypatch.setattr(listener_generation, "fleet", read_then_exit)
    assert mesh_liveness.try_release(handle) is False
    assert mesh_teardown.block_cause(handle) == mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE
    assert getattr(handle, "_supervision_death_report", None) is None


@pytest.mark.parametrize("change", ["released", "another_cause"])
def test_a_latch_that_changed_during_the_reading_is_left_as_it_is(fleet, monkeypatch, change):
    """The reading holds no lock, so the latch is checked again under it before any write."""
    handle = _deliberate(fleet, monkeypatch)
    real = listener_generation.fleet

    def read_then_change(config, **kwargs):
        if change == "released":
            handle.teardown_complete, handle.replacement_blocked = True, None
        else:
            handle._block_cause = mesh_teardown.TAG_STOP_REPORTED_FAILURE
        return real(config, **kwargs)

    monkeypatch.setattr(listener_generation, "fleet", read_then_change)
    assert restart_evidence.retag(handle) is False
    assert getattr(handle, "_supervision_death_report", None) is None
    assert getattr(handle, "_block_cause", None) != mesh_teardown.TAG_STOP_TIMEOUT_AFTER_DEATH


def test_the_deliberate_words_name_dgxm_restart_and_promise_no_heal():
    sentence = mesh_teardown.sentence_for_cause(mesh_teardown.TAG_STOP_TIMEOUT_DELIBERATE)
    assert "To clear this, finish or stop every other render on these Workers, then run `dgxm restart`: once" in sentence
    assert "restart ComfyUI" in sentence
    assert "the next attach" not in sentence
