"""The RDMA return qualifier's active run, driven on CPU against a stand-in fleet.

``main()``, ``run()``, the probe actor, the Worker id read, the return descriptors,
the leases and the actors' own exit rule are the real ones. Only what would reach a
second machine or change this process's Monarch policy is a stand-in, and every call
to one is held to the real signature. Time is a number the tests move.
"""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from dgx_monarch import actor_lifetime, client_lease, transfer, worker_proc_id
from transfer_helpers import (  # noqa: F401  # autouse fixture import.
    _FakeRDMABuffer,
    _isolate_process_lifetime_rdma_poison,
)

REPO = Path(__file__).resolve().parents[1]
SHA, MANIFEST = "a" * 40, "b" * 64
ADDRESSES = ("tcp://192.0.2.1:26600", "tcp://192.0.2.2:26600")
IDS = ("1" * 16, "2" * 16)
# What assert_supported_runtime returns here: no real release, so a reading that
# passes proves that this value reached the comparison.
MONARCH = "0.0.7"
HELD_S = 1200.0


class HoldObserved(BaseException):
    """The HOLD lasted ``HELD_S`` seconds of the test's clock."""


class Settled:
    """A Monarch future that already has its answer."""

    def __init__(self, value=None, error=None):
        self.value, self.error = value, error

    def get(self, timeout=None):
        if self.error is not None:
            raise self.error
        return self.value


class Process:
    """One actor process: its own exit rule, armed at its start as a spawn arms it."""

    def __init__(self, fleet, environment):
        self.lifetime = actor_lifetime.ActorLifetime(clock=lambda: fleet.now, getppid=lambda: 1)
        self.lifetime.bind()
        self.lifetime.expect_first_lease(environment[actor_lifetime.FIRST_LEASE_ENV])
        self.actor = None


class Endpoint:
    def __init__(self, fleet, processes, name):
        self.fleet, self.processes, self.name = fleet, processes, name

    def answers(self, args):
        self.fleet.events.append(self.name)
        if self.name in self.fleet.unanswered:
            raise TimeoutError(f"{self.name} was not answered")
        return [self.fleet.deliver(process, self.name, args) for process in self.processes]

    def call(self, *args):
        try:
            rows = self.answers(args)
        except TimeoutError as error:
            return Settled(error=error)
        return Settled(SimpleNamespace(items=lambda: list(enumerate(rows))))

    def call_one(self, *args):
        (value,) = self.answers(args)
        return Settled(value)

    def broadcast(self, *args):
        self.fleet.casts.append(args)
        self.answers(args)


class Actors:
    def __init__(self, fleet, processes):
        self.fleet, self.processes = fleet, processes

    @property
    def initialized(self):
        return self.fleet.answer("actors ready")

    def slice(self, *, hosts):
        return Actors(self.fleet, self.processes[hosts:hosts + 1])

    def __getattr__(self, name):
        return Endpoint(self.fleet, self.processes, name)


def called_as(real, *args, **kwargs):
    """Refuse a call the real method would refuse; its arguments otherwise."""
    return inspect.signature(real).bind(*args, **kwargs).arguments


class Procs:
    def __init__(self, fleet, processes):
        self.fleet, self.processes = fleet, processes

    @property
    def initialized(self):
        return self.fleet.answer("procs ready")

    def spawn(self, name, actor_type, *args):
        from monarch._src.actor.proc_mesh import ProcMesh

        called_as(ProcMesh.spawn, self, name, actor_type, *args)
        for rank, process in enumerate(self.processes):
            self.fleet.rank = rank
            process.actor = actor_type(*args)
        return Actors(self.fleet, self.processes)

    def stop(self, *args):
        from monarch._src.actor.proc_mesh import ProcMesh

        called_as(ProcMesh.stop, self, *args)
        self.fleet.events.append("stop")
        return self.fleet.answer("stop")


class Hosts:
    initialized = Settled()

    def __init__(self, fleet):
        self.fleet = fleet

    def spawn_procs(self, **kwargs):
        from monarch._src.actor import proc_mesh
        from monarch._src.actor.host_mesh import HostMesh

        from dgx_monarch.monarch_launch import actor_environment

        assert called_as(HostMesh.spawn_procs, self, **kwargs)["per_host"] == {"procs": 1}
        self.fleet.processes = [Process(self.fleet, actor_environment(self.fleet.config, host.name))
                                for host in self.fleet.config.hosts]
        procs = Procs(self.fleet, self.fleet.processes)
        procs._host_mesh = self  # both as ProcMesh.from_host_mesh does
        for callback in proc_mesh._proc_mesh_spawn_callbacks:
            callback(procs)
        return procs


class Fleet:
    """Two Workers, the actors on them and the clock."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.now, self.rank = 0.0, 0
        self.events, self.dials, self.casts, self.exits = [], [], [], []
        self.unanswered = set()
        self.processes, self.threads = [], []
        self.config = None
        self.reads = 0
        self.down_from_read = None  # the first probe that finds the second Worker down
        self.attach_error = None
        self.renewals_lost = False  # as when the qualifier's process was killed

    def answer(self, name):
        late = TimeoutError(f"{name} was not answered") if name in self.unanswered else None
        return Settled(error=late)

    def deliver(self, process, name, args):
        """Run one endpoint of one actor in its own process state."""
        method = next(vars(cls)[name] for cls in type(process.actor).__mro__ if name in vars(cls))
        with self.monkeypatch.context() as patch:
            patch.setattr(actor_lifetime, "_LIFETIME", process.lifetime)
            value = asyncio.run(method._method(process.actor, *args))
        if name == "pack" and "parts" in value["latent"]:
            # The answer crosses to the driver as a copy; the actor keeps its own parts.
            latent = value["latent"]
            value["latent"] = {**latent, "parts": [dict(part) for part in latent["parts"]]}
        return value

    def run_on_host(self, _config, host, _script, *, timeout):
        index = ADDRESSES.index(host.address)
        self.reads += index == 0
        if index == 1 and self.down_from_read is not None and self.reads >= self.down_from_read:
            line = "listener_gen=none proc_id=none monarch=unknown"
        else:
            line = f"listener_gen={IDS[index][:12]} proc_id={IDS[index]} monarch={MONARCH}"
        return SimpleNamespace(returncode=0, stdout=line + "\n")

    def attach(self, *, ca, workers, name):
        self.events.append("attach")
        self.dials.append(list(workers))
        if self.attach_error is not None:
            raise self.attach_error
        return Hosts(self)

    def pass_time(self, seconds):
        """Move the clock and let every actor process look at its own exit rule."""
        self.now += seconds
        for process in self.processes:
            verdict = process.lifetime.observe(ppid=1)
            if verdict is not None:
                self.exits.append((self.now, verdict.trigger))
        if self.now >= HELD_S:
            raise HoldObserved

    def threading(self):
        """The qualifier's ``threading``: its waits move this clock, and a started thread
        runs once the main thread has nothing left to do but wait."""
        fleet = self

        class Event(threading.Event):
            def wait(self, timeout=None):
                while fleet.threads and not fleet.renewals_lost:
                    fleet.threads.pop()()
                fleet.pass_time(timeout)

        class Thread:
            def __init__(self, *, target, name, daemon):
                assert daemon, "a thread that is not a daemon would keep a finished run alive"
                self.target = target

            def start(self):
                fleet.events.append("renewals started")
                fleet.threads.append(self.target)

        return SimpleNamespace(Event=Event, Thread=Thread, Lock=threading.Lock,
                               RLock=threading.RLock)


@pytest.fixture
def fleet(monkeypatch, tmp_path):
    """The qualifier under test, a cluster.toml and the stand-in fleet behind it."""
    import monarch.actor

    from dgx_monarch import (
        monarch_capabilities,
        monarch_diagnostics,
        monarch_policy,
        runtime_provenance,
    )
    from dgx_monarch.cli import lifecycle

    monkeypatch.delenv(client_lease.DISABLE_ENV, raising=False)
    monkeypatch.delenv(client_lease.GRACE_ENV, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "dgxm_rdma_run_under_test", REPO / "benchmark" / "rdma_return_bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fleet = Fleet(monkeypatch)
    fleet.module, fleet.output = module, tmp_path / "evidence.json"
    monkeypatch.setattr(module, "threading", fleet.threading())
    monkeypatch.setattr(module, "signal", SimpleNamespace(
        SIGINT="SIGINT", SIGTERM="SIGTERM", SIG_IGN="ignored",
        signal=lambda number, action: fleet.events.append(f"{number} {action}")))
    from dgx_monarch import TORCHMONARCH_PIN
    monkeypatch.setattr(module, "source_facts", lambda: {
        "source_mode": "git", "source_sha": SHA, "source_manifest_sha256": MANIFEST,
        "torchmonarch": TORCHMONARCH_PIN})

    def stand_in(owner, name, result):
        monkeypatch.setattr(owner, name, create_autospec(
            getattr(owner, name), **({"side_effect": result} if callable(result)
                                     else {"return_value": result})))

    stand_in(runtime_provenance, "enforce_source_only_imports", None)
    stand_in(monarch_policy, "apply_policy", None)
    stand_in(monarch_policy, "activate_native_policy", {"role": "driver"})
    stand_in(monarch_policy, "verify_native_policy", lambda: {
        "transport_sha256": module.admit_config(fleet.config, fleet.mode)[fleet.rank],
        "rdma": {"target": "nic:mlx5_0"}})
    stand_in(monarch_diagnostics, "configure_policy", None)
    stand_in(monarch_capabilities, "assert_supported_runtime", MONARCH)
    stand_in(monarch.actor, "enable_transport",
             lambda _bind: fleet.events.append("enable_transport"))
    stand_in(monarch.actor, "attach_to_workers", fleet.attach)
    stand_in(monarch.actor, "current_rank", lambda: {"hosts": fleet.rank})
    stand_in(lifecycle, "run_on_host", fleet.run_on_host)
    monkeypatch.setattr(transfer, "is_ibverbs_available", lambda: True)

    def qualify(mode="message", *extra):
        from dgx_monarch.config import load_cluster_config

        path = tmp_path / "cluster.toml"
        path.write_text(
            f'[cluster]\nclient_bind = "tcp://192.0.2.1:0"\n'
            'fabric_profile = "generic-roce"\n'
            f'rdma_latent_return = {str(mode == "native").lower()}\n'
            '[monarch.rdma]\ntarget = "nic:mlx5_0"\n'
            + "".join(f'[[hosts]]\nname = "{name}"\naddress = "{address}"\n'
                      for name, address in zip(("one", "two"), ADDRESSES, strict=True)))
        fleet.config, fleet.mode = load_cluster_config(path), mode
        return module.main(["--source", str(REPO), "--expect-sha", SHA, "--expect-manifest", MANIFEST,
                            "--config", str(path), "--output", str(fleet.output),
                            "--return-mode", mode, *extra])

    fleet.qualify = qualify
    fleet.evidence = lambda: json.loads(fleet.output.read_text())
    yield fleet
    for owned in module.OWNED:
        if isinstance(owned, module.Evidence):
            os.close(owned.fd)


@pytest.mark.parametrize("mode", ["message", "native"])
def test_a_qualification_run_dials_the_ids_its_workers_serve_and_passes(fleet, mode):
    assert fleet.qualify(mode) == 0
    saved = fleet.evidence()
    assert saved["result"] == "PASS" and saved["reattach_cycles_completed"] == 2
    assert saved["ownership_started"] is False and saved["retained_owner"] is False
    assert [row["owned_stop_confirmed"] for row in saved["cycles"]] == [True, True]
    kinds = {case["kind"] for row in saved["cycles"] for case in row["cases"]}
    assert kinds == ({"message", "rdma"} if mode == "native" else {"message"})
    assert fleet.dials == [[worker_proc_id.proc_addr(address, value)
                            for address, value in zip(ADDRESSES, IDS, strict=True)]] * 2


def test_a_timed_run_passes_and_its_evidence_is_complete(fleet):
    assert fleet.qualify("native", "--timing", "--timing-position", "first",
                         "--timing-sizes-mib", "8", "--timing-repeats", "1") == 0
    saved = fleet.evidence()
    fleet.module.require_plan_complete(saved)


@pytest.mark.parametrize("read", [1, 2])
def test_a_worker_that_cannot_be_dialed_is_a_refusal_and_not_a_hold(fleet, capsys, read):
    """The id read leaves nothing on a Worker: before the first attach, or after the first
    cycle's confirmed stop. A HOLD there told the operator to leave healthy Workers alone."""
    fleet.down_from_read = read
    assert fleet.qualify() == 2
    saved = fleet.evidence()
    assert saved["error_type"] == "WorkerProcIdError" and saved["stage"] == "read_worker_ids"
    assert saved["result"] == "REFUSED" and saved["retained_owner"] is False
    assert fleet.events.count("attach") == fleet.events.count("stop") == read - 1
    printed = capsys.readouterr().out
    assert "REFUSED with nothing left on a Worker" in printed and "HOLD" not in printed


def test_a_transport_this_process_cannot_choose_is_a_refusal_and_not_a_hold(fleet):
    import monarch.actor

    monarch.actor.enable_transport.side_effect = RuntimeError("another transport is enabled")
    assert fleet.qualify() == 2
    saved = fleet.evidence()
    assert saved["result"] == "REFUSED" and saved["error_type"] == "RuntimeError"
    assert fleet.reads == 0 and "attach" not in fleet.events


def test_an_attach_that_fails_still_holds(fleet, capsys):
    """The Workers may have acted on an attach that raised."""
    fleet.attach_error = RuntimeError("attach outcome unknown")
    with pytest.raises(HoldObserved):
        fleet.qualify()
    saved = fleet.evidence()
    assert saved["result"] == "HOLD" and saved["error_type"] == "RuntimeError"
    assert saved["stage"] == "attach" and saved["ownership_started"] is True
    assert "HOLD: ownership retained" in capsys.readouterr().out


def test_a_hold_keeps_its_actors_and_the_buffers_they_staged(fleet):
    """A native return whose ACK is not answered: the HOLD outlasts every deadline an actor has."""
    fleet.unanswered.add("ack_latent_handoff")
    with pytest.raises(HoldObserved):
        fleet.qualify("native")
    assert fleet.evidence()["result"] == "HOLD"
    first_lease = client_lease.first_lease_s(fleet.config.monarch.startup_timeout_s)
    assert HELD_S > first_lease + actor_lifetime.REAP_GRACE_S
    assert fleet.exits == []
    assert sum(process.actor._latent_handoffs.live_count for process in fleet.processes) == 1
    assert "stop" not in fleet.events
    # The renewals are production's own: its lease, at its interval.
    assert set(fleet.casts) == {(client_lease.lease_seconds(),)}
    assert len(fleet.casts) == HELD_S / client_lease.RENEW_INTERVAL_S


def test_the_actors_of_a_hold_exit_by_themselves_once_its_process_is_gone(fleet):
    """The renewals are the only thing that keeps them: without one the first lease runs out."""
    fleet.unanswered.add("ack_latent_handoff")
    fleet.renewals_lost = True
    with pytest.raises(HoldObserved):
        fleet.qualify("native")
    assert fleet.exits[0] == (360.0, actor_lifetime.NO_FIRST_LEASE)


@pytest.mark.parametrize("unanswered, stage, exit_at", [
    ("procs ready", "spawn_owned_procs", (360.0, actor_lifetime.NO_FIRST_LEASE)),
    ("actors ready", "spawn_owned_procs", (360.0, actor_lifetime.NO_FIRST_LEASE)),
    ("stop", "owned_stop", (300.0, actor_lifetime.LEASE_EXPIRY))])
def test_the_help_names_the_holds_whose_actors_exit_by_themselves(
        fleet, unanswered, stage, exit_at):
    """No renewal runs before the actors are ready or after their stop went out. Nothing is
    staged at either point, and the help must not promise that those actors stay."""
    fleet.unanswered.add(unanswered)
    with pytest.raises(HoldObserved):
        fleet.qualify("native")
    saved = fleet.evidence()
    assert saved["result"] == "HOLD" and saved["stage"] == stage
    assert fleet.casts == [] and fleet.exits[:2] == [exit_at] * 2
    assert not any(process.actor._latent_handoffs.live_count
                   for process in fleet.processes if process.actor is not None)
    assert ("After a stop that was not confirmed, or when the actors never became ready, "
            "it renews nothing") in " ".join(fleet.module.__doc__.split())


def test_the_renewals_start_before_the_first_return_and_end_answered_before_the_stop(fleet):
    assert fleet.qualify() == 0
    marks = [event for event in fleet.events if event in (
        "attach", "renewals started", "pack", "renew_client_lease", "stop")]
    returns = marks.count("pack") // 2
    assert marks == ["attach", "renewals started", *["pack"] * returns,
                     "renew_client_lease", "stop"] * 2
    # Neither thread has anything left to cast at the actors its cycle stopped.
    sent = len(fleet.events)
    for thread in fleet.threads:
        thread()
    assert len(fleet.threads) == 2 and len(fleet.events) == sent


def test_the_last_renewal_waits_for_a_cast_that_is_on_its_way(fleet, monkeypatch):
    """With real threads: a cast that lands after the last renewal could meet the stop."""
    monkeypatch.setattr(fleet.module, "threading", threading)
    order, on_its_way, overtaken = [], threading.Event(), threading.Event()

    class Renewal:
        def broadcast(self, _lease_s):
            order.append("cast begins")
            on_its_way.set()
            overtaken.wait(0.5)  # time for a last renewal that does not wait for this cast
            order.append("cast sent")

        def call(self, _lease_s):
            order.append("last renewal")
            overtaken.set()
            return Settled()

    # An interval longer than the test: only the end can wake the thread again.
    renewals = fleet.module.LeaseRenewals(
        SimpleNamespace(renew_client_lease=Renewal()), 300.0, 3600.0)
    renewals.start()
    (thread,) = [each for each in threading.enumerate() if each.name == "qualifier-client-lease"]
    assert on_its_way.wait(10)
    renewals.end()
    thread.join(10)
    assert not thread.is_alive()
    assert order == ["cast begins", "cast sent", "last renewal"]


def test_an_unanswered_last_renewal_stops_nothing_and_holds(fleet):
    fleet.unanswered.add("renew_client_lease")
    with pytest.raises(HoldObserved):
        fleet.qualify()
    saved = fleet.evidence()
    assert saved["result"] == "HOLD" and saved["stage"] == "owned_stop"
    assert "stop" not in fleet.events
    # Every cast raised, and the thread went on casting.
    assert len(fleet.casts) == HELD_S / client_lease.RENEW_INTERVAL_S


def test_a_hold_ignores_an_interrupt_before_it_does_anything_else(fleet, monkeypatch):
    """Monarch interrupts the main thread when an actor is lost, which can be why the run holds."""
    fleet.attach_error = RuntimeError("attach outcome unknown")
    save = fleet.module.Evidence.save

    def recording_save(evidence):
        fleet.events.append(f"saved {evidence.data['result']}")
        save(evidence)

    monkeypatch.setattr(fleet.module.Evidence, "save", recording_save)
    with pytest.raises(HoldObserved):
        fleet.qualify()
    assert fleet.events[-3:] == ["SIGINT ignored", "SIGTERM ignored", "saved HOLD"]
