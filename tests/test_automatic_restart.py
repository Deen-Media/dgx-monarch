"""The driver restarts the Worker services by itself only while no host has a live actor.

A restart ends every actor on every host, so one that a failed attach asked for
could end a render of another ComfyUI on the same Workers. The hosts here are
stand-ins that keep what runs on them; the look, the stop order, the refusals
and the words are the real ones. ``actor_reaper --idle`` itself is tested in
test_actor_reaper.py.
"""
from __future__ import annotations

import subprocess
import types

import pytest

from dgx_monarch import mesh_attach, mesh_teardown, worker_proc_id
from dgx_monarch.cli import actor_sweep, lifecycle, lifecycle_scripts, listener_generation, worker_health
from dgx_monarch.config import ClusterConfig, HostConfig

ONE, TWO = "tcp://192.0.2.10:26600", "tcp://192.0.2.11:26600"
SWEEP = "ACTOR_SWEEP reaped=0 killed=0 left=0 tracked=0 gib=0.0 pids=-"


def _config(*, auto_heal: bool = True) -> ClusterConfig:
    return ClusterConfig(hosts=(HostConfig("one", ONE), HostConfig("two", TWO)), client_bind="tcp://192.0.2.10:0",
                         auto_heal=auto_heal, transport_security="trusted_fabric")


class _Fleet:
    """Two hosts: their loops, the actors on them, and every script that reached them."""

    def __init__(self):
        self.actors: dict[str, list[str]] = {ONE: [], TWO: []}
        self.loops = {ONE: "loop-1", TWO: "loop-2"}
        self.asked: list[tuple[str, str]] = []
        self.answers: dict[str, object] = {}
        self.arrives: dict[str, str] = {}
        self.stop_ends: dict[str, object] = {}  # how a host's stop ends, where it does not end as done

    @property
    def stops(self) -> list[str]:
        return [address for kind, address in self.asked if kind == "stop"]

    def run_on_host(self, _config, host, script, timeout=60):
        address = host.address
        looks = "actor_reaper --idle" in script
        if lifecycle_scripts.STOP_BEGAN not in script:
            assert looks, "only the look and the stop reach a host here"
            self.asked.append(("look", address))
            answer = self.answers.get(address)
            if isinstance(answer, BaseException):
                raise answer
            if answer is not None:
                return subprocess.CompletedProcess([], *answer, "")
            return self._refused(address) or subprocess.CompletedProcess([], 0, "idle\n", "")
        if address in self.arrives:
            self.actors[address].append(self.arrives.pop(address))
        self.asked.append(("stop", address))
        if looks and (refused := self._refused(address)):
            return refused
        if address in self.stop_ends:
            ends = self.stop_ends[address]
            if isinstance(ends, BaseException):
                raise ends
            return subprocess.CompletedProcess([], *ends, "")
        self.actors[address], self.loops[address] = [], ""
        return subprocess.CompletedProcess([], 0, f"{lifecycle_scripts.STOP_BEGAN}\nDONE_SYSTEMD\n{SWEEP}\n", "")

    def _refused(self, address):
        return subprocess.CompletedProcess([], 1, "NOT_IDLE in-use\n", "") if self.actors[address] else None

    def preflight(self, _config, _runner):
        """The start checks read each host too, so they refuse for one that gives no answer."""
        return not any(isinstance(answer, BaseException) or answer[0] == 255 for answer in self.answers.values())

    def up(self, config, *, sync, only=None):
        assert sync is False
        for host in config.hosts:
            if only is None or host.address in only:
                self.asked.append(("start", host.address))
                self.loops[host.address] = f"new loop on {host.name}"
        return True


@pytest.fixture
def fleet(monkeypatch):
    fleet = _Fleet()
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    monkeypatch.setattr(lifecycle, "refuse_local_other_account", lambda _config: False)
    monkeypatch.setattr(lifecycle, "start_preflight", lambda _config: True)
    monkeypatch.setattr(lifecycle, "restart_preflight", fleet.preflight)
    monkeypatch.setattr(lifecycle, "run_on_host", fleet.run_on_host)
    monkeypatch.setattr(lifecycle, "up", fleet.up)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda _seconds: None)
    return fleet


def test_every_host_is_asked_before_any_is_stopped_and_an_idle_fleet_restarts_once(fleet):
    not_idle: dict[str, str] = {}
    assert lifecycle.restart(_config(), sync=False, not_idle=not_idle) is True
    assert not_idle == {}
    assert fleet.asked == [("look", ONE), ("look", TWO), ("stop", ONE), ("stop", TWO), ("start", ONE), ("start", TWO)]


@pytest.mark.parametrize(("answer", "reason"), [
    ((1, "NOT_IDLE in-use\n"), "in-use"),
    ((1, "NOT_IDLE unread\n"), "unread"),
    ((255, ""), "unread"),
    ((255, "idle\n"), "unread"),
    ((0, ""), "unread"),
    ((0, "idle\ncut short"), "unread"),
    ((0, "NOT_IDLE in-use\nidle\n"), "in-use"),
    (subprocess.TimeoutExpired("ssh", 20), "unread"),
    (OSError("no ssh"), "unread"),
], ids=["in-use", "unread", "lost", "lost-late", "silent", "not-last", "contradicts", "no-answer", "no-transport"])
def test_one_host_that_is_not_provably_idle_stops_nothing(fleet, capsys, answer, reason):
    fleet.answers[TWO] = answer
    not_idle: dict[str, str] = {}
    assert lifecycle.restart(_config(), sync=False, not_idle=not_idle) is False
    assert not_idle == {TWO: reason}
    assert fleet.asked == [("look", ONE), ("look", TWO)]
    assert "stopped no Worker service" in capsys.readouterr().out


def test_a_login_shell_that_prints_a_line_of_its_own_does_not_count_as_unread(fleet):
    fleet.answers[TWO] = (0, "welcome\nidle\n")
    assert lifecycle.restart(_config(), sync=False, not_idle={}) is True
    assert fleet.stops == [ONE, TWO]


@pytest.mark.parametrize("late", [ONE, TWO])
def test_an_actor_that_arrives_after_the_look_keeps_its_worker(fleet, capsys, late):
    """Each host looks again right before its own stop, and a Worker already stopped starts again."""
    fleet.arrives[late] = "another driver's actor"
    not_idle: dict[str, str] = {}
    assert lifecycle.restart(_config(), sync=False, not_idle=not_idle) is False
    assert not_idle == {late: "in-use"}
    assert fleet.actors[late] == ["another driver's actor"]
    assert fleet.loops[late] == {ONE: "loop-1", TWO: "loop-2"}[late]
    assert fleet.asked[2:] == ([("stop", ONE)] if late == ONE else [("stop", ONE), ("stop", TWO), ("start", ONE)])
    assert "in use, an actor is running; its Worker was left as it was" in capsys.readouterr().out


BEGAN = lifecycle_scripts.STOP_BEGAN


@pytest.mark.parametrize(("ends", "started_again"), [
    ((1, f"{BEGAN}\nLOOP_STILL_THERE 12\nFAILED_NOHUP_ACTIVE\n"), False),
    (subprocess.TimeoutExpired("ssh", 200, output=f"{BEGAN}\n".encode()), True),
    ((75, "UNKNOWN_LOOP_LOOKUP\n"), False),
    ((75, f"{BEGAN}\nUNKNOWN_LOOP_LOOKUP\n"), True),
    ((255, f"{BEGAN}\n"), True),
], ids=["still-there", "timed-out", "lookup-failed-before", "lookup-failed-after", "connection-lost"])
def test_a_dead_worker_on_a_later_host_starts_whatever_became_of_an_earlier_stop(fleet, ends, started_again):
    """Only a host with an actor ends the restart; a stop that did not confirm says nothing of the next host."""
    fleet.stop_ends[ONE], fleet.loops[TWO] = ends, ""
    not_idle: dict[str, str] = {}
    assert lifecycle.restart(_config(), sync=False, not_idle=not_idle) is not True
    assert not_idle == {}
    assert fleet.stops == [ONE, TWO] and fleet.loops[TWO] == "new loop on two"
    assert (("start", ONE) in fleet.asked) is started_again


def test_a_restart_a_person_asks_for_looks_at_nothing_and_ends_every_actor(fleet):
    fleet.actors[TWO] = ["an actor"]
    assert lifecycle.restart(_config(), sync=False) is True
    assert fleet.asked == [("stop", ONE), ("stop", TWO), ("start", ONE), ("start", TWO)]
    assert fleet.actors[TWO] == []


def test_the_look_is_all_an_automatic_stop_adds_to_the_script():
    config = _config()
    host = config.hosts[0]
    build = {"pattern": "a loop", "required_generation": None, "unit_name": "dgxm-worker.service"}
    typed = lifecycle_scripts.build_stop_script(config, host, **build)
    automatic = lifecycle_scripts.build_stop_script(config, host, idle_only=True, **build)
    look = actor_sweep.idle_check_script(config, host)
    assert automatic.replace(look, "") == typed and automatic.count(look) == 1
    assert "--idle" not in typed and "NOT_IDLE" not in typed
    before, after = automatic.split(look)
    assert after.startswith(f"echo {lifecycle_scripts.STOP_BEGAN}\n")
    assert "systemctl --user stop" not in before and "worker-generation" not in before


@pytest.mark.parametrize(("package", "code", "said"), [
    ("echo idle", 0, "went on"),
    ("echo in-use", 1, "NOT_IDLE in-use"),
    ("echo unread", 1, "NOT_IDLE unread"),
    ("echo idle; exit 1", 1, "NOT_IDLE unread"),
    ("echo 'unrecognized arguments: --idle' >&2; exit 2", 1, "NOT_IDLE unread"),
    ("sleep 30; echo idle", 1, "NOT_IDLE unread"),
    ("true", 1, "NOT_IDLE unread"),
], ids=["idle", "in-use", "unread", "failed", "older-package", "hangs", "silent"])
def test_the_look_goes_on_only_past_a_clear_idle(monkeypatch, tmp_path, package, code, said):
    """The host's Python is a stand-in that answers as each package would; the script is the real one."""
    stand_in = tmp_path / "python"
    stand_in.write_text(f'#!/bin/sh\ncase " $* " in *" --idle --loop-address {ONE} "*) {package};; *) exit 3;; esac\n')
    stand_in.chmod(0o700)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(actor_sweep, "BEFORE_STOP_TIMEOUT_S", 1 if "sleep" in package else 10)
    host = HostConfig("one", ONE)
    config = ClusterConfig(hosts=(host,), python_bin=str(stand_in))
    result = subprocess.run(["bash", "-s"], input=actor_sweep.idle_check_script(config, host) + "echo went on\n",
                            capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})
    assert (result.returncode, result.stdout.strip()) == (code, said), result.stderr


@pytest.fixture
def driver(monkeypatch, fleet):
    """This ComfyUI's attach through mesh.py, with each dial's result queued and every loop's id read from the fleet."""
    import monarch.actor as monarch_actor

    from dgx_monarch import mesh
    from dgx_monarch.monarch_capabilities import loaded_version

    dials: list[object] = []
    results: list[object] = []
    state = types.SimpleNamespace(mesh=mesh, dials=dials, results=results, unread=False, released=False, down=[])

    def attach_once(addresses):
        dials.append(list(addresses))
        result = results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def ids(config, **_kwargs):
        if state.unread and dials:
            return {host.address: {"gen": "unknown", "proc_id": "unknown", "monarch": loaded_version()} for host in config.hosts}
        return {host.address: {"gen": "aaaaaaaaaaaa", "proc_id": "aaaaaaaaaaaa0001", "monarch": loaded_version()}
                for host in config.hosts}

    monkeypatch.setattr(mesh, "_attach_once", attach_once)
    monkeypatch.setattr(mesh, "_TRANSPORT_POISON", None)
    monkeypatch.setattr(mesh, "_TRANSPORT_BIND", None)
    monkeypatch.setattr(monarch_actor, "enable_transport", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(listener_generation, "fleet", ids)
    monkeypatch.setattr(worker_proc_id, "prime", lambda _addresses: [])
    monkeypatch.setattr(mesh_attach.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(mesh_teardown, "released_predecessor_recently", lambda **_kwargs: state.released)
    monkeypatch.setattr(worker_health, "passive_worker_health", lambda _config, host, **_kwargs: {
        "healthy": host.address not in state.down or fleet.loops[host.address].startswith("new loop")})
    return state


BRANCHES = {"fails-twice": 2, "no-id-after-the-first": 1, "released-fleet": 1}


def _fail(driver, branch: str) -> str:
    driver.unread, driver.released = branch == "no-id-after-the-first", branch == "released-fleet"
    driver.results.extend([TimeoutError("reply timed out")] * BRANCHES[branch])
    with pytest.raises(driver.mesh.MeshAttachError) as raised:
        driver.mesh._attach_cluster(_config())
    assert len(driver.dials) == BRANCHES[branch]
    assert driver.mesh._TRANSPORT_POISON.startswith("cluster attach failed")
    return str(raised.value)


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("where", [(ONE, TWO), (TWO,)], ids=["both-hosts", "one-host"])
def test_a_failed_attach_never_ends_the_render_of_another_fleet(fleet, driver, branch, where):
    """The other fleet may be another ComfyUI's or this one's under another config: its actors look the same."""
    for address in where:
        fleet.actors[address] = ["an actor that renders"]
    text = _fail(driver, branch)
    assert fleet.stops == [] and fleet.loops == {ONE: "loop-1", TWO: "loop-2"}
    assert all(fleet.actors[address] == ["an actor that renders"] for address in where)
    assert f"did not go ahead, because {', '.join(where)} {'are' if len(where) == 2 else 'is'} in use" in text
    assert "Finish or stop every other render on these Workers, then run `dgxm restart`" in text and "estart ComfyUI" in text
    assert "restarted together" not in text and "did not confirm" not in text


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_failed_attach_beside_a_host_that_does_not_answer_restarts_nothing(fleet, driver, branch):
    fleet.actors[ONE], fleet.answers[TWO] = ["an actor that renders"], (255, "")
    text = _fail(driver, branch)
    assert fleet.stops == []
    assert f"{ONE} is in use, with actors running and whether actors run on {TWO} could not be read" in text
    assert "run `dgxm restart`" in text


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_wedged_worker_that_nothing_uses_still_repairs_itself(fleet, driver, branch):
    """Loops that look alive while every attach times out end only through this restart."""
    text = _fail(driver, branch)
    assert fleet.stops == [ONE, TWO] and all(loop.startswith("new loop") for loop in fleet.loops.values())
    assert "did not go ahead" not in text
    # Nothing is left for the user but a new ComfyUI: another restart could end a render that began since.
    assert "`dgxm restart`" not in text and "Restart ComfyUI and" in text
    assert ("The worker loops were restarted together" in text) is (branch == "released-fleet")
    assert ("The driver has already restarted the Worker service on every host" in text) is (branch != "released-fleet")


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("answer", [False, None])
def test_a_restart_that_failed_leaves_it_to_the_user(fleet, driver, monkeypatch, branch, answer):
    monkeypatch.setattr(lifecycle, "restart", lambda *_args, **_kwargs: answer)
    text = _fail(driver, branch)
    assert "finish or stop every other render on these Workers, then run `dgxm restart`" in text
    assert "has already restarted" not in text and "restarted together" not in text


def test_a_loop_down_beside_a_running_render_refuses_and_leaves_the_session_usable(fleet, driver):
    """Nothing dialed yet, so the same session attaches once the other render is done."""
    driver.down, fleet.actors[TWO] = [ONE], ["an actor that renders"]
    with pytest.raises(RuntimeError) as raised:
        driver.mesh._attach_cluster(_config())
    text = str(raised.value)
    assert f"the Worker service is down on ['{ONE}']" in text and f"because {TWO} is in use" in text
    assert "run `dgxm restart` and queue again; this ComfyUI session stays usable" in text
    assert "no worker attach was attempted" in text and "SSH" not in text  # no other instruction beside that one
    assert fleet.stops == [] and driver.dials == [] and driver.mesh._TRANSPORT_POISON is None
    assert fleet.actors[TWO] == ["an actor that renders"]

    fleet.actors[TWO] = []
    driver.results.append("HOSTS")
    assert driver.mesh._attach_cluster(_config()) == "HOSTS"
    assert fleet.stops == [ONE, TWO]


def test_a_refusal_after_the_dead_worker_is_back_attaches_at_once(fleet, driver):
    """The other render began on host two after the look; by then host one, the dead one, was restarted."""
    driver.down, fleet.arrives[TWO] = [ONE], "an actor that renders"
    driver.results.append("HOSTS")
    assert driver.mesh._attach_cluster(_config()) == "HOSTS"
    assert fleet.asked[2:] == [("stop", ONE), ("stop", TWO), ("start", ONE)]
    assert fleet.actors[TWO] == ["an actor that renders"] and fleet.loops[TWO] == "loop-2"


def test_with_auto_heal_off_no_host_is_asked(fleet, driver):
    driver.results.extend([TimeoutError("reply timed out")] * 2)
    with pytest.raises(driver.mesh.MeshAttachError, match="Rule out version skew first") as raised:
        driver.mesh._attach_cluster(_config(auto_heal=False))
    assert "finish or stop every other render on these Workers, then run `dgxm restart`" in str(raised.value)
    assert fleet.asked == []
