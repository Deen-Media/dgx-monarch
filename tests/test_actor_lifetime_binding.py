"""Actor lifetime binding: what arms the actor-side reaper and what holds it off.

The sibling file ``test_actor_reaper.py`` covers the other half, the CLI sweep
and its procfs identity rules. The client lease renewer, the reap ledger and
the mesh publication boundary each have a file of their own beside this one.

Everything here is CPU only, and no process is signalled. The reaper's tick
body is a pure function over an injected clock and ppid. The tests of the start
command run it in real processes, and one test blocks a real marker thread:
these wait on the wall clock, for seconds at most.
"""
from __future__ import annotations

import dis
import inspect
import io
import sys
from types import SimpleNamespace

import pytest

from actor_lifetime_helpers import _Recorder
from dgx_monarch import actor_lifetime, client_lease, mesh_safety
from instruction_helpers import is_call


class _ExplodingSink:
    def write(self, _text: str) -> int:
        raise BrokenPipeError("host agent is gone")

    def flush(self) -> None:
        raise BrokenPipeError("host agent is gone")


def _lifetime() -> actor_lifetime.ActorLifetime:
    return actor_lifetime.ActorLifetime(getpid=lambda: 4242)


def test_an_actor_that_was_never_leased_never_reaps_itself_under_a_live_parent():
    # Version skew fails open: a worker newer than its driver gets no renewals,
    # and only a renewal arms the lease trigger, so it never fires.
    state = _lifetime()
    for moment in (0.0, 1.0, 600.0, 86_400.0):
        assert state.observe(now=moment, ppid=100) is None
    assert state.armed is False


def test_a_never_leased_actor_does_reap_itself_when_its_spawner_dies():
    # Unlike the lease trigger, parent loss arms at bind and fires without any
    # lease. Monarch already asks the kernel to SIGKILL on the same event
    # (pdeathsig, on by default); this covers the window before that prctl runs
    # inside the child.
    state = _lifetime()
    assert state.bind(100) == 100
    assert state.armed is False
    assert state.observe(now=0.0, ppid=100) is None
    assert state.observe(now=actor_lifetime.PARENT_LOSS_GRACE_S, ppid=1) is None
    verdict = state.observe(now=2 * actor_lifetime.PARENT_LOSS_GRACE_S, ppid=1)
    assert verdict is not None and verdict.trigger == actor_lifetime.PARENT_LOSS
    assert state.armed is False


def test_the_first_renewal_arms_and_the_lease_expires_once():
    state = _lifetime()
    state.observe(now=0.0, ppid=100)
    state.renew(actor_lifetime.REAP_GRACE_S, now=0.0)
    assert state.armed is True
    assert state.observe(now=actor_lifetime.REAP_GRACE_S - 0.5, ppid=100) is None
    verdict = state.observe(now=actor_lifetime.REAP_GRACE_S, ppid=100)
    assert verdict is not None
    assert verdict.trigger == actor_lifetime.LEASE_EXPIRY
    assert "300s" in verdict.detail

    exits: list[int] = []
    assert state.fire(verdict, sink=io.StringIO(), exit_hook=exits.append) is True
    # Idempotent: one process exits once, and a later tick returns no verdict.
    assert state.fire(verdict, sink=io.StringIO(), exit_hook=exits.append) is False
    assert state.observe(now=1e6, ppid=100) is None
    assert exits == [actor_lifetime.REAP_EXIT_CODE]


def test_renewals_hold_the_reaper_off_indefinitely():
    state = _lifetime()
    now = 0.0
    for _tick in range(1000):
        state.renew(actor_lifetime.REAP_GRACE_S, now=now)
        for _inner in range(int(client_lease.RENEW_INTERVAL_S // actor_lifetime.TICK_S)):
            now += actor_lifetime.TICK_S
            assert state.observe(now=now, ppid=100) is None


def test_a_zero_lease_disarms_both_triggers():
    state = _lifetime()
    state.observe(now=0.0, ppid=100)
    state.renew(actor_lifetime.REAP_GRACE_S, now=0.0)
    state.renew(0.0, now=1.0)
    assert state.disabled is True
    assert state.armed is False
    # Parent loss is suppressed too: the driver said do not reap this process.
    assert state.observe(now=2.0, ppid=1) is None
    assert state.observe(now=1e6, ppid=1) is None


@pytest.mark.parametrize(("lease", "expected"), [
    (1.0, actor_lifetime.MIN_LEASE_S),
    (actor_lifetime.MIN_LEASE_S, actor_lifetime.MIN_LEASE_S),
    (600.0, 600.0),
    (1e9, actor_lifetime.MAX_LEASE_S),
    ("nonsense", None),
    (float("nan"), None),
])
def test_leases_are_clamped_and_junk_disarms(lease, expected):
    state = _lifetime()
    state.renew(lease, now=100.0)
    if expected is None:
        assert state.armed is False
        assert state.disabled is True
    else:
        assert state.deadline == pytest.approx(100.0 + expected)


def test_parent_loss_fires_after_its_own_grace():
    state = _lifetime()
    # The baseline is bound at install, not at the first tick: if the loop dies
    # inside the first interval, a first-tick baseline would record its adopter
    # and parent loss would never fire. The first bind wins.
    assert state.bind(100) == 100
    assert state.bind(999) == 100
    assert state.observe(now=0.0, ppid=100) is None
    assert state.observe(now=10.0, ppid=1) is None
    assert state.observe(
        now=10.0 + actor_lifetime.PARENT_LOSS_GRACE_S - 1.0, ppid=1) is None
    verdict = state.observe(now=10.0 + actor_lifetime.PARENT_LOSS_GRACE_S, ppid=1)
    assert verdict is not None
    assert verdict.trigger == actor_lifetime.PARENT_LOSS


def test_parent_loss_defers_to_a_client_that_is_still_renewing():
    # A live client renewing this actor outranks a dead spawning process:
    # killing a fleet somebody is using is worse than the leak.
    state = _lifetime()
    state.observe(now=0.0, ppid=100)
    now = 0.0
    while now < 4 * actor_lifetime.PARENT_LOSS_GRACE_S:
        state.renew(actor_lifetime.REAP_GRACE_S, now=now)
        now += client_lease.RENEW_INTERVAL_S
        assert state.observe(now=now, ppid=1) is None
    # Renewals stop; now the latched parent loss resolves it.
    verdict = state.observe(now=now + actor_lifetime.REAP_GRACE_S, ppid=1)
    assert verdict is not None
    assert verdict.trigger == actor_lifetime.PARENT_LOSS


def _expired_lease() -> tuple[actor_lifetime.ActorLifetime, actor_lifetime.Verdict]:
    state = _lifetime()
    state.observe(now=0.0, ppid=100)
    state.renew(actor_lifetime.REAP_GRACE_S, now=0.0)
    verdict = state.observe(now=actor_lifetime.REAP_GRACE_S, ppid=100)
    assert verdict is not None and verdict.trigger == actor_lifetime.LEASE_EXPIRY
    return state, verdict


@pytest.mark.parametrize("late_lease", [actor_lifetime.REAP_GRACE_S, 0.0, "junk"])
def test_expiry_is_terminal_at_the_tick_that_observes_it(late_lease):
    """The tick that returns a verdict is the terminal point. A renewal, or a
    cancel, that lands between that tick and the exit changes nothing: the
    process exits, and the reap state does not pretend the late call took."""
    state, verdict = _expired_lease()
    deadline = state.deadline
    state.renew(late_lease, now=actor_lifetime.REAP_GRACE_S + 1.0)
    assert state.deadline == deadline
    assert state.armed and not state.disabled
    # A repeated tick reports the same claimed verdict until the exit runs.
    assert state.observe(now=actor_lifetime.REAP_GRACE_S + 2.0, ppid=100) == verdict
    exits: list[int] = []
    assert state.fire(verdict, sink=io.StringIO(), exit_hook=exits.append) is True
    assert exits == [actor_lifetime.REAP_EXIT_CODE]


def test_parent_loss_is_terminal_at_the_tick_that_observes_it():
    state = _lifetime()
    state.observe(now=0.0, ppid=100)
    state.observe(now=1.0, ppid=1)
    verdict = state.observe(now=1.0 + actor_lifetime.PARENT_LOSS_GRACE_S, ppid=1)
    assert verdict is not None and verdict.trigger == actor_lifetime.PARENT_LOSS
    state.renew(actor_lifetime.REAP_GRACE_S, now=2.0 + actor_lifetime.PARENT_LOSS_GRACE_S)
    assert not state.armed and state.deadline is None
    exits: list[int] = []
    assert state.fire(verdict, sink=io.StringIO(), exit_hook=exits.append) is True
    assert exits == [actor_lifetime.REAP_EXIT_CODE]


def test_a_renewal_before_the_deadline_tick_still_holds_the_reaper_off():
    """Only a tick that returns a verdict is terminal: a renewal that lands
    before it moves the deadline as it always did."""
    state = _lifetime()
    state.observe(now=0.0, ppid=100)
    state.renew(actor_lifetime.REAP_GRACE_S, now=0.0)
    state.renew(actor_lifetime.REAP_GRACE_S, now=actor_lifetime.REAP_GRACE_S - 1.0)
    assert state.observe(now=actor_lifetime.REAP_GRACE_S, ppid=100) is None


def test_fire_writes_exactly_one_marker_line_naming_pid_and_trigger():
    state = _lifetime()
    sink = io.StringIO()
    state.fire(
        actor_lifetime.Verdict(actor_lifetime.LEASE_EXPIRY, "no client lease for 300s"),
        sink=sink,
        exit_hook=lambda _code: None,
    )
    lines = sink.getvalue().splitlines()
    assert len(lines) == 1
    assert actor_lifetime.REAP_MARKER in lines[0]
    assert "pid=4242" in lines[0]
    assert actor_lifetime.LEASE_EXPIRY in lines[0]


def test_a_broken_log_pipe_still_reaches_the_exit():
    # The stream is inherited from a host agent, which may be the process that
    # died. A BrokenPipeError must not prevent the exit.
    state = _lifetime()
    exits: list[int] = []
    state.fire(
        actor_lifetime.Verdict(actor_lifetime.PARENT_LOSS, "gone"),
        sink=_ExplodingSink(),
        exit_hook=exits.append,
    )
    assert exits == [actor_lifetime.REAP_EXIT_CODE]


def test_a_process_no_client_ever_spoke_to_exits_at_its_first_lease_deadline():
    """A failed bring-up's spawn that landed after its loop resumed (measured on the
    pair) ran for the rest of the session and beyond: no client ever leased it and
    its parent loop lived on. Given the driver's first-lease bound, it exits itself."""
    state = _lifetime()
    state.expect_first_lease(360.0, now=0.0)
    assert state.observe(now=359.0, ppid=100) is None
    verdict = state.observe(now=360.0, ppid=100)
    assert verdict is not None and verdict.trigger == actor_lifetime.NO_FIRST_LEASE
    assert "within 360s of its start" in verdict.detail


@pytest.mark.parametrize("first", [actor_lifetime.MAX_LEASE_S, 0.0], ids=["positive", "disabling"])
def test_any_word_from_the_client_ends_the_first_lease_deadline(first):
    """A renewal, even one that disables reaping, is the client speaking: from then on
    only the lease and parent rules apply, as before."""
    state = _lifetime()
    state.expect_first_lease(360.0, now=0.0)
    state.renew(first, now=10.0)
    assert state.observe(now=361.0, ppid=100) is None
    state.expect_first_lease(360.0, now=400.0)  # too late: a client already spoke
    assert state.observe(now=800.0, ppid=100) is None


@pytest.mark.parametrize("value", [None, "", "0", "-5", "nan", "inf", "soon"])
def test_no_usable_first_lease_bound_sets_no_deadline(value):
    state = _lifetime()
    state.expect_first_lease(value, now=0.0)
    assert state.observe(now=86_400.0, ppid=100) is None


def _start(tmp_path, body: str, lease_s: str | None, package: str | None = None):
    """Run the actors' start arguments with a stand-in for Monarch's module; no Monarch starts.

    ``package`` is the source root whose dgx_monarch the stand-in imports (the host's
    package); this checkout's by default.
    """
    import os
    import subprocess
    from pathlib import Path

    (tmp_path / "stand_in_bootstrap.py").write_text(body)
    args = actor_lifetime.start_args()
    args[args.index(actor_lifetime.ACTOR_MODULE)] = "stand_in_bootstrap"
    env = {key: value for key, value in os.environ.items() if key != actor_lifetime.FIRST_LEASE_ENV}
    env["PYTHONPATH"] = os.pathsep.join(
        (str(tmp_path), package or str(Path(actor_lifetime.__file__).parents[1])))
    if lease_s is not None:
        env[actor_lifetime.FIRST_LEASE_ENV] = lease_s
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, timeout=60)


def test_the_start_command_arms_the_deadline_before_any_setup_and_keeps_the_module_on_its_command_line():
    """Monarch runs the pack's bootstrap only through its SetupActor, once the whole proc
    mesh resolves, so a failed bring-up's late spawn never reached install(). The start
    command itself arms the deadline; its command line still reads -m and the module."""
    from dgx_monarch.cli import proc_identity

    args = actor_lifetime.start_args()
    assert proc_identity.has_module_argv(("python", *args), proc_identity.ACTOR_MODULE)
    assert args[:3] == ["-P", "-s", "-B"] and "import dgx_monarch" not in actor_lifetime.EARLY_ENTRY


def test_a_process_started_by_that_command_with_no_setup_exits_at_a_scaled_deadline(tmp_path):
    import time

    started = time.monotonic()
    result = _start(tmp_path, "import time\ntime.sleep(30)\n", "0.5")
    assert result.returncode == actor_lifetime.REAP_EXIT_CODE, result.stderr[-2000:]
    assert time.monotonic() - started < 15.0
    assert f"{actor_lifetime.REAP_MARKER} actor pid=" in result.stderr
    assert actor_lifetime.NO_FIRST_LEASE in result.stderr


def test_the_module_runs_as_python_m_would_and_no_deadline_without_the_variable(tmp_path):
    body = ("import sys\nassert __name__ == '__main__' and __spec__.name == 'stand_in_bootstrap'\n"
            "assert sys.argv[0].endswith('stand_in_bootstrap.py') and len(sys.argv) == 1\n"
            "import time\ntime.sleep(1.0)\n")
    for lease_s in (None, "0", "nan", "inf"):
        result = _start(tmp_path, body, lease_s)
        assert result.returncode == 0, (lease_s, result.stderr[-2000:])


def test_install_adopts_the_start_commands_deadline_and_a_lease_then_holds_it(tmp_path):
    """The SetupActor's install() takes the deadline over, counted from the start; a
    renewal then holds the process past it, as before."""
    body = ("import sys, time\nfrom dgx_monarch import actor_lifetime\n"
            "assert actor_lifetime.install() is True\n"
            "assert sys.modules[actor_lifetime.EARLY_MODULE].adopted.is_set()\n"
            "actor_lifetime.renew(600.0)\ntime.sleep(1.5)\n")
    result = _start(tmp_path, body, "0.8")
    assert result.returncode == 0, result.stderr[-2000:]


def test_a_worker_on_an_older_package_keeps_its_healthy_actor_past_the_deadline(tmp_path):
    """The start command comes from the driver, install() from the host's package. A
    Worker on an older package installs its own watcher and takes renewals but never
    adopts the deadline: its healthy actors exited at 360 s, every fleet. The watcher
    stands down in any process that imported the pack; the older lease then governs."""
    older = tmp_path / "older"
    (older / "dgx_monarch").mkdir(parents=True)
    (older / "dgx_monarch" / "__init__.py").write_text("")
    (older / "dgx_monarch" / "actor_lifetime.py").write_text(
        "def install():\n    return True\n\n\ndef renew(lease_s):\n    return None\n")
    body = ("import time\nfrom dgx_monarch import actor_lifetime\n"
            "assert actor_lifetime.install() is True and not hasattr(actor_lifetime, 'EARLY_MODULE')\n"
            "actor_lifetime.renew(600.0)\ntime.sleep(1.5)\nprint('survived', flush=True)\n")
    result = _start(tmp_path, body, "0.5", package=str(older))
    assert result.returncode == 0 and "survived" in result.stdout, result.stderr[-2000:]
    assert actor_lifetime.NO_FIRST_LEASE not in result.stderr
    # A process the pack never reached still exits, whatever package its host has.
    result = _start(tmp_path, "import time\ntime.sleep(30)\n", "0.5", package=str(older))
    assert result.returncode == actor_lifetime.REAP_EXIT_CODE, result.stderr[-2000:]


@pytest.mark.parametrize(("now", "fires"), [
    (115.0, True),    # held up past the deadline before the pack's setup ran
    (110.0, True),    # exactly at it: nothing left
    (104.0, False),   # time left: kept, to the second
])
def test_an_adopted_deadline_counts_from_the_start_and_one_already_passed_fires(now, fires):
    """The adoption took the deadline less the time since the start, and a remainder of
    zero or less set no deadline at all: the early watcher stood down, and a process
    held up past its deadline before its bootstrap ran had no exit left."""
    import threading
    from types import SimpleNamespace

    state = _lifetime()
    early = SimpleNamespace(within=10.0, started=100.0, adopted=threading.Event())
    actor_lifetime.adopt_first_lease(state, early)
    assert early.adopted.is_set()
    verdict = state.observe(now=now, ppid=100)
    if fires:
        assert verdict is not None and verdict.trigger == actor_lifetime.NO_FIRST_LEASE
        assert verdict.detail == "no client spoke to this process within 10s of its start"
    else:
        assert verdict is None
        assert state.observe(now=109.9, ppid=100) is None
        assert state.observe(now=110.0, ppid=100).trigger == actor_lifetime.NO_FIRST_LEASE


def test_a_process_whose_setup_ran_after_its_deadline_still_exits(tmp_path):
    """The start command's deadline passed while the process was held up; the pack's
    install() then adopted it and the early watcher stood down. It exits at the next tick."""
    body = ("import sys, time\nsys.modules['dgxm_first_lease'].started -= 10.0\n"
            "from dgx_monarch import actor_lifetime\n"
            "assert actor_lifetime.install(tick_s=0.2) is True\ntime.sleep(5.0)\n")
    result = _start(tmp_path, body, "3.0")
    assert result.returncode == actor_lifetime.REAP_EXIT_CODE, result.stderr[-2000:]
    assert "no client spoke to this process within 3s of its start" in result.stderr


def test_the_driver_gives_every_actor_a_first_lease_bound_above_a_healthy_bring_up(monkeypatch):
    from dgx_monarch import monarch_launch
    from dgx_monarch.monarch_policy import MonarchPolicy

    monkeypatch.delenv(client_lease.DISABLE_ENV, raising=False)
    monkeypatch.delenv(client_lease.GRACE_ENV, raising=False)
    bound = client_lease.first_lease_s(180.0)
    assert bound == 180.0 + 2 * client_lease.RENEW_INTERVAL_S + client_lease.FIRST_LEASE_MARGIN_S
    assert bound >= client_lease.DEFAULT_LEASE_S
    config = SimpleNamespace(monarch=MonarchPolicy(), rdma_latent_return=False)
    env = monarch_launch.actor_environment(config, "")
    assert float(env[actor_lifetime.FIRST_LEASE_ENV]) == client_lease.first_lease_s(
        MonarchPolicy().startup_timeout_s)
    monkeypatch.setenv(client_lease.GRACE_ENV, "900")  # an operator's longer grace holds from the start
    assert monarch_launch.actor_environment(config, "")[actor_lifetime.FIRST_LEASE_ENV] == "900"
    monkeypatch.setenv(client_lease.DISABLE_ENV, "1")  # reaping off: no deadline either
    assert monarch_launch.actor_environment(config, "")[actor_lifetime.FIRST_LEASE_ENV] == "0"


def test_a_log_stream_nobody_drains_still_reaches_the_exit():
    """The marker was written before the exit, so a full pipe or a socket whose
    reader stopped blocked the write and the actor kept its GPU memory past its
    lease. The exit now waits for the write at most MARKER_WAIT_S."""
    import fcntl
    import os
    import threading
    import time

    read_end, write_end = os.pipe()
    flags = fcntl.fcntl(write_end, fcntl.F_GETFL)
    fcntl.fcntl(write_end, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    try:
        while True:
            os.write(write_end, b"x" * 4096)
    except BlockingIOError:
        pass
    fcntl.fcntl(write_end, fcntl.F_SETFL, flags)  # blocking again, as an inherited stderr is
    sink = os.fdopen(write_end, "w", buffering=1)
    exits: list[int] = []
    verdict = actor_lifetime.Verdict(actor_lifetime.LEASE_EXPIRY, "no client lease for 300s")
    firing = threading.Thread(target=_lifetime().fire, args=(verdict,),
                              kwargs={"sink": sink, "exit_hook": exits.append}, daemon=True)
    firing.start()
    firing.join(actor_lifetime.MARKER_WAIT_S + 1.5)
    reached = list(exits)
    os.set_blocking(read_end, False)  # drain so every blocked writer finishes and leaves nothing behind
    deadline = time.monotonic() + 5.0
    while (firing.is_alive() or any(t.name == "dgxm-reap-marker" and t.is_alive()
                                    for t in threading.enumerate())) and time.monotonic() < deadline:
        try:
            os.read(read_end, 65536)
        except BlockingIOError:
            time.sleep(0.01)
    os.close(read_end)
    assert reached == [actor_lifetime.REAP_EXIT_CODE], "the exit waited on a stream nobody drains"


def test_the_grace_ladder_keeps_the_armor_and_monarch_ahead_of_us():
    # The protective inequality is the grace minus one renewal interval: the
    # last renewal can land a full interval before a teardown token is minted.
    effective = actor_lifetime.REAP_GRACE_S - client_lease.RENEW_INTERVAL_S
    assert effective > mesh_safety.TOKEN_AUTHORITY_S
    assert effective > 135.0  # s, a dead peer's own clearing (docs/VALIDATION.md)
    # The same inequality must hold for the shortest lease a driver can put on
    # the wire, or DGXM_REAP_GRACE_S could make a rank exit while an in-flight
    # teardown still holds authority to resolve its stop.
    floor = actor_lifetime.MIN_LEASE_S - client_lease.RENEW_INTERVAL_S
    assert floor > mesh_safety.TOKEN_AUTHORITY_S
    assert floor > 135.0
    # Monarch's own reapers (keepalive verdict ~75 s, orphan sweep 60 s) act
    # first on the parent-loss path too.
    assert actor_lifetime.PARENT_LOSS_GRACE_S > 135.0
    assert actor_lifetime.PARENT_LOSS_GRACE_S < actor_lifetime.REAP_GRACE_S
    assert actor_lifetime.TICK_S <= 10.0
    assert actor_lifetime.MIN_LEASE_S > actor_lifetime.TICK_S
    assert client_lease.RENEW_INTERVAL_S * 2 < actor_lifetime.REAP_GRACE_S


def test_the_watcher_is_one_daemon_thread_started_once():
    recorder = _Recorder()
    previous = actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING
    try:
        actor_lifetime._WATCHER = None
        actor_lifetime._WATCHER_STARTING = False
        assert actor_lifetime.install(thread_factory=recorder, state=_lifetime()) is True
        assert actor_lifetime.install(thread_factory=recorder, state=_lifetime()) is False
    finally:
        actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING = previous
    assert len(recorder.created) == 1
    assert recorder.created[0]["daemon"] is True
    assert recorder.created[0]["name"] == "dgxm-actor-lifetime"


@pytest.mark.parametrize(
    "boundary",
    [RuntimeError("watcher liveness failed"),
     KeyboardInterrupt("watcher liveness cancelled")],
    ids=["ordinary", "cancellation"],
)
def test_established_watcher_requires_proven_liveness(boundary):
    class Existing:
        def is_alive(self):
            raise boundary

    previous = actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING
    try:
        actor_lifetime._WATCHER = Existing()
        actor_lifetime._WATCHER_STARTING = False
        if isinstance(boundary, Exception):
            with pytest.raises(RuntimeError, match="liveness could not be confirmed"):
                actor_lifetime.install(state=_lifetime())
        else:
            with pytest.raises(type(boundary)) as failure:
                actor_lifetime.install(state=_lifetime())
            assert failure.value is boundary
    finally:
        actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING = previous


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="requires Python 3.12")
def test_watcher_start_instruction_handoff_never_starts_a_duplicate():
    class StartAbort(BaseException):
        pass

    class Candidate:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.starts = 0
            self.alive = False

        def start(self):
            self.starts += 1
            self.alive = True

        def is_alive(self):
            return self.alive

    created: list[Candidate] = []

    def factory(**kwargs):
        candidate = Candidate(**kwargs)
        created.append(candidate)
        return candidate

    instructions = list(dis.get_instructions(actor_lifetime.install))
    load_index = next(
        index for index, instruction in enumerate(instructions)
        if instruction.opname == "LOAD_ATTR" and instruction.argval == "start"
    )
    call_index = next(
        index for index in range(load_index + 1, len(instructions))
        if is_call(instructions[index])
    )
    target = instructions[call_index + 1]
    assert target.opname == "POP_TOP"
    assert any(
        instruction.opname == "STORE_GLOBAL"
        and instruction.argval == "_WATCHER"
        for instruction in instructions[:load_index]
    )
    primary = StartAbort("watcher start return instruction interrupted")
    monitoring = sys.monitoring
    tool_id = next(index for index in range(6)
                   if monitoring.get_tool(index) is None)

    def interrupt(_code, instruction_offset):
        if instruction_offset == target.offset:
            monitoring.set_local_events(
                tool_id, actor_lifetime.install.__code__, 0)
            raise primary

    previous = actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING
    actor_lifetime._WATCHER = None
    actor_lifetime._WATCHER_STARTING = False
    monitoring.use_tool_id(tool_id, "dgxm-actor-watcher-start-handoff-test")
    monitoring.register_callback(
        tool_id, monitoring.events.INSTRUCTION, interrupt)
    monitoring.set_local_events(
        tool_id, actor_lifetime.install.__code__, monitoring.events.INSTRUCTION)
    with pytest.raises(StartAbort) as failure:
        try:
            actor_lifetime.install(thread_factory=factory, state=_lifetime())
        finally:
            monitoring.set_local_events(
                tool_id, actor_lifetime.install.__code__, 0)
            monitoring.register_callback(
                tool_id, monitoring.events.INSTRUCTION, None)
            monitoring.free_tool_id(tool_id)
    try:
        assert failure.value is primary
        assert len(created) == 1 and created[0].starts == 1
        assert actor_lifetime._WATCHER is created[0]
        assert actor_lifetime._WATCHER_STARTING is False
        assert actor_lifetime.install(
            thread_factory=factory, state=_lifetime()) is False
        assert len(created) == 1 and created[0].starts == 1
    finally:
        actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING = previous


def test_ambiguous_watcher_start_is_retained_and_blocks_replacement():
    class StartAbort(BaseException):
        pass

    class Candidate:
        def start(self):
            raise StartAbort("native start outcome unavailable")

        def is_alive(self):
            raise RuntimeError("liveness unavailable")

    created: list[Candidate] = []

    def factory(**_kwargs):
        candidate = Candidate()
        created.append(candidate)
        return candidate

    previous = actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING
    try:
        actor_lifetime._WATCHER = None
        actor_lifetime._WATCHER_STARTING = False
        with pytest.raises(StartAbort):
            actor_lifetime.install(thread_factory=factory, state=_lifetime())
        assert actor_lifetime._WATCHER is created[0]
        assert actor_lifetime._WATCHER_STARTING is True
        with pytest.raises(RuntimeError, match="unresolved outcome"):
            actor_lifetime.install(thread_factory=factory, state=_lifetime())
        assert len(created) == 1
    finally:
        actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING = previous


def test_confirmed_dead_watcher_start_can_retry():
    class Candidate:
        def __init__(self, fails: bool):
            self.fails = fails
            self.alive = False

        def start(self):
            if self.fails:
                raise RuntimeError("thread was not started")
            self.alive = True

        def is_alive(self):
            return self.alive

    created: list[Candidate] = []

    def factory(**_kwargs):
        candidate = Candidate(not created)
        created.append(candidate)
        return candidate

    previous = actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING
    try:
        actor_lifetime._WATCHER = None
        actor_lifetime._WATCHER_STARTING = False
        with pytest.raises(RuntimeError, match="not started"):
            actor_lifetime.install(thread_factory=factory, state=_lifetime())
        assert actor_lifetime._WATCHER is None
        assert actor_lifetime._WATCHER_STARTING is False
        assert actor_lifetime.install(
            thread_factory=factory, state=_lifetime()) is True
        assert actor_lifetime._WATCHER is created[1]
        assert created[1].alive is True
    finally:
        actor_lifetime._WATCHER, actor_lifetime._WATCHER_STARTING = previous


def test_the_watch_loop_survives_a_failing_tick_and_fires_once():
    fired: list[actor_lifetime.Verdict] = []
    verdict = actor_lifetime.Verdict(actor_lifetime.LEASE_EXPIRY, "no client lease")
    answers = [OSError("procfs hiccup"), None, verdict]

    class _Stub:
        def observe(self):
            answer = answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        def fire(self, value):
            fired.append(value)

    naps: list[float] = []
    actor_lifetime._watch(_Stub(), actor_lifetime.TICK_S, naps.append)
    assert fired == [verdict]
    assert naps == [actor_lifetime.TICK_S] * 3


def test_renew_client_lease_is_a_plain_lock_free_endpoint(monkeypatch):
    from dgx_monarch.actor.worker import GPUWorker

    prop = GPUWorker.renew_client_lease
    # Plain @endpoint, like cancel_sample(): @concurrent_endpoint rewrites the
    # method to an explicit response port and a different property type.
    assert type(prop) is type(GPUWorker.cancel_sample)
    assert getattr(prop, "_explicit_response_port", False) is False
    body = getattr(prop._method, "__wrapped__", prop._method)
    assert inspect.iscoroutinefunction(body)

    seen: list[float] = []
    monkeypatch.setattr(actor_lifetime, "renew", seen.append)
    worker = GPUWorker.__new__(GPUWorker)  # no _gpu_lock, no store, no state

    import asyncio

    assert asyncio.run(body(worker, 300.0)) is None
    assert seen == [300.0]


def test_bootstrap_proc_arms_the_reaper_after_the_source_path_insertion(monkeypatch):
    # The one piece of dgx-monarch that already runs inside every spawned proc.
    from dgx_monarch import mesh_runtime, monarch_capabilities, monarch_diagnostics, monarch_policy, runtime_provenance

    monkeypatch.setenv(monarch_policy.POLICY_ENV, monarch_policy.encode_policy(monarch_policy.MonarchPolicy()))
    monkeypatch.setattr(monarch_capabilities, "assert_supported_runtime", lambda: None)
    monkeypatch.setattr(monarch_policy, "apply_policy", lambda *_a, **_kw: None)
    monkeypatch.setattr(monarch_policy, "activate_native_policy", lambda: None)
    monkeypatch.setattr(monarch_diagnostics, "configure_policy", lambda *_a: None)
    monkeypatch.setattr(runtime_provenance, "enforce_source_only_imports", lambda: None)
    source = inspect.getsource(mesh_runtime.bootstrap_proc)
    assert source.index("sys.path.insert") < source.index("actor_lifetime")

    armed: list[bool] = []
    original = actor_lifetime.install
    actor_lifetime.install = lambda: bool(armed.append(True))
    try:
        mesh_runtime.bootstrap_proc()
    finally:
        actor_lifetime.install = original
    assert armed == [True]
