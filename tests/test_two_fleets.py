"""Two Worker fleets attached in one session: Reset, the Worker rows and the record.

A graph that names a second cluster file attaches a second fleet, and the first
stays attached (``mesh_creation``). Before these rules the status described the
worst of the two while the panel's Reset and its Worker rows took the one
attached first, and the record of what the Workers hold (``nodes/residency_record``)
had one set of slots for both: a model only one fleet had loaded was credited on
the other, and one the other did hold was charged again. The loader's own memo
of the files it priced (``loader_preflight._CLEARED_UNETS``) did the same.

CPU only: the loader node, its price, the memory checks' own questions,
``get_mesh``, the Reset route's body and the telemetry poll run as they are,
over stand-in Workers.
"""
from __future__ import annotations

import ast
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_residency_doors as doors
from dgx_monarch import (
    capacity_agreement,
    driver_footprint,
    failed_bring_up,
    mesh_health,
    mesh_safety,
    restart_evidence,
)
from dgx_monarch import mesh as mesh_mod
from dgx_monarch.adapters import detect
from dgx_monarch.nodes import loader_preflight, pending_load_relief, recycle_drain, residency_record, routes
from residency_status_helpers import ready_group, status_row
from test_capacity_old_model import _answer
from test_core_reliability import ATTACHABLE, _replaceable_fleet
from test_loader_swap_credit import _held
from test_recycle import _idle_handle

_fresh, loader = doors._fresh, doors.loader
_GIB = 2 ** 30
ONE, TWO = "one.safetensors", "two.safetensors"
_PRICE = loader_preflight.preflight_loader_footprint   # the ``loader`` rig stands it in
SRC = Path(__file__).resolve().parents[1] / "src" / "dgx_monarch"


class _Stopped:
    def get(self, timeout=None):
        return None


def _fleet(name: str) -> object:
    """A set-up fleet of two Workers built from its own cluster file; ``held`` is what they hold."""
    handle = _idle_handle(mesh_mod, stop=lambda reason: handle.stops.append(reason) or _Stopped())
    handle.stops, handle.asked, handle.held = [], 0, None
    handle.config = SimpleNamespace(
        source=f"/etc/dgxm/{name}.toml", hosts=(SimpleNamespace(name="head"), SimpleNamespace(name="sibling")))
    handle.world, handle.n_hosts, handle.gpus_per_host, handle.owns_hosts = 2, 2, 1, True
    handle.workers = SimpleNamespace(teardown_group=SimpleNamespace(call=lambda **_flags: _Stopped()))
    ready_group(handle)

    def call_all(endpoint, *args, **_kwargs):
        if endpoint == "load_model":
            handle.held = args[0]
            return [{"host": "host0", "transition": "load"}]
        if endpoint != "status":
            pytest.fail(f"unexpected call {endpoint}")
        handle.asked += 1
        key = None if handle.held is None else {"request_key": repr((handle.held, (), (), "int8"))}
        return [status_row(rank, 2, cond=key) for rank in range(2)]

    handle.call_all = call_all
    return handle


@pytest.fixture
def fleets(monkeypatch, loader):
    """The first fleet loaded ONE through the loader node, then the second loaded TWO."""
    monkeypatch.setattr("dgx_monarch.driver_footprint.host_is_local", lambda name: name == "head")
    first, second = _fleet("first"), _fleet("second")
    monkeypatch.setattr(mesh_mod, "_MESHES", {("first",): first, ("second",): second})
    monkeypatch.setattr(mesh_mod, "_MESH_PENDING", {})
    monkeypatch.setattr(mesh_mod, "_MESH_CREATING", {})
    monkeypatch.setattr(mesh_mod, "_TRANSPORT_POISON", None)
    monkeypatch.setattr(restart_evidence, "read", lambda _handle: None)  # no host to ask

    def load(handle, name):
        mesh = loader.mesh.__class__(handle=handle, topology_preset="uly2", attention="TORCH_FLASH",
                                     sync_ulysses=True)
        loader.loaders.DGXMonarchUNETLoader().load(mesh, name)

    load(first, ONE)
    load(second, TWO)
    return SimpleNamespace(first=first, second=second, load=load)


def _model(handle, name):
    return SimpleNamespace(mesh=SimpleNamespace(handle=handle), unet_name=name, options={})


# --- the record of what the Workers hold ----------------------------------------------------


def test_a_model_only_the_other_fleet_loaded_is_charged_and_its_load_is_still_to_come(fleets):
    """Back on the first file with the model the second one loaded: this fleet has to load it."""
    model = _model(fleets.first, TWO)
    assert pending_load_relief.load_pending(model, None), "the driver frees its idle models for the load"
    assert pending_load_relief.credit(model) == (False, "")


def test_a_fleet_keeps_the_credit_for_its_own_model_while_another_one_loads(fleets):
    """Its own Workers are asked once, and the other fleet's never."""
    first, second = fleets.first, fleets.second
    assert pending_load_relief.credit(_model(first, ONE)) == (True, "")
    assert (first.asked, second.asked) == (1, 0)
    assert not pending_load_relief.load_pending(_model(first, ONE), None)
    assert pending_load_relief.credit(_model(first, ONE)) == (True, "") and first.asked == 1
    assert pending_load_relief.credit(_model(second, TWO)) == (True, "")
    assert (first.asked, second.asked) == (1, 1)


def test_a_fleet_that_dropped_its_model_meanwhile_earns_no_credit(fleets):
    fleets.first.held = None
    assert pending_load_relief.credit(_model(fleets.first, ONE)) == (False, "")
    assert fleets.first.asked == 1


def test_a_fleet_that_does_not_answer_is_charged_with_a_note_that_says_why(fleets):
    fleets.first.call_all = lambda *_a, **_k: []
    credited, note = pending_load_relief.credit(_model(fleets.first, ONE))
    assert not credited and note == residency_record.DOUBT_NOTE
    assert "this session used another Worker fleet since" in note


def test_an_unload_empties_the_fleet_it_was_sent_to(fleets):
    """The hard Clear VRAM and every Gate unload go through ``all_ranks_unload``."""
    first, second = fleets.first, fleets.second
    status = first.call_all

    def call_all(endpoint, *args, **kwargs):
        if endpoint == "unload":
            first.held = None
            return [{"unloaded": True}] * 2
        return status(endpoint, *args, **kwargs)

    first.call_all = call_all
    pending_load_relief.all_ranks_unload(first)
    assert pending_load_relief.credit(_model(first, ONE)) == (False, "") and first.asked == 0
    assert pending_load_relief.credit(_model(second, TWO)) == (True, "")


def test_a_replaced_fleet_loses_its_credit_and_the_other_keeps_its_own(monkeypatch, isolated_environ, fleets):
    """The first file was edited while the second fleet was the one in use."""
    from dgx_monarch import monarch_launch

    events: list = []
    config = types.SimpleNamespace(
        source="/etc/dgxm/first.toml", hosts=(types.SimpleNamespace(gpus=1),), comfy_dir="/comfy",
        **ATTACHABLE)
    _replaceable_fleet(monkeypatch, config, events)
    mesh_mod._MESHES[("second",)] = fleets.second
    monkeypatch.setattr(monarch_launch, "prepare_driver", lambda _config: None)
    with pytest.raises(RuntimeError, match="replacement reached"):
        mesh_mod.get_mesh(mode="cluster")
    assert events[-1] == "spawn" and len(events) == 2, "the old fleet was stopped first"
    assert pending_load_relief.credit(_model(fleets.second, TWO)) == (True, "")
    assert pending_load_relief.credit(_model(fleets.first, ONE)) == (False, "")


def test_a_failed_render_of_a_fleet_already_marked_drains_that_fleet(fleets):
    """The supervision report marked it, then another node used the other fleet, then its render ends."""
    first, second = fleets.first, fleets.second
    fleets.load(first, ONE)
    recycle_drain.residency_doors.announce(recycle_drain.residency_doors.UNLOADED, first)
    first.defunct = first.teardown_complete = True
    fleets.load(second, TWO)
    recycle_drain.evict_render_fleet(first, RuntimeError("render stalled"))
    assert pending_load_relief.credit(_model(second, TWO)) == (True, "")
    assert pending_load_relief.credit(_model(first, ONE)) == (False, "")


@pytest.mark.parametrize("door", ["reset", "drain"])
def test_a_fleet_named_between_the_stop_and_the_drain_keeps_its_models(monkeypatch, fleets, door):
    """Another thread's render names the other fleet right after the stop, and the drain took that one's."""
    first, second = fleets.first, fleets.second
    fleets.load(first, ONE)
    if door == "reset":
        stop = first.recycle_detailed

        def stopped_then_rendered():
            outcome = stop()
            fleets.load(second, TWO)
            return outcome

        monkeypatch.setattr(first, "recycle_detailed", stopped_then_rendered, raising=False)
        assert recycle_drain.recycle_and_drain(first).ok
    else:
        fleets.load(second, TWO)
        recycle_drain.drop_residency_memos(first)
    assert pending_load_relief.credit(_model(second, TWO)) == (True, "")
    assert pending_load_relief.credit(_model(first, ONE)) == (False, "")


def test_attaching_a_second_fleet_keeps_what_the_first_one_holds(monkeypatch, isolated_environ, fleets):
    """``get_mesh`` announces that the new fleet holds nothing, not that every fleet does."""
    from dgx_monarch import monarch_launch

    events: list = []
    config = types.SimpleNamespace(
        source="/etc/dgxm/third.toml", hosts=(types.SimpleNamespace(gpus=1),), comfy_dir="/comfy",
        **ATTACHABLE)
    _replaceable_fleet(monkeypatch, config, events)
    monkeypatch.setattr(mesh_mod, "_MESHES", {("second",): fleets.second})
    monkeypatch.setattr(monarch_launch, "prepare_driver", lambda _config: None)
    with pytest.raises(RuntimeError, match="replacement reached"):
        mesh_mod.get_mesh(mode="cluster")
    assert events == ["spawn"]
    assert pending_load_relief.credit(_model(fleets.second, TWO)) == (True, "")


def _calls(tree: ast.AST, owner: str, names: set[str]):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names:
            base = node.func.value
            if (base.id if isinstance(base, ast.Name) else getattr(base, "attr", "")) == owner:
                yield node


def test_every_production_call_to_the_record_and_every_door_names_its_fleet():
    """A call without one means the fleet named last, which can be the other one."""
    unnamed, seen, unloads = [], 0, 0
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in _calls(tree, "residency_record", {"dispatched", "loading", "credit", "held"}):
            seen += 1
            if not any(keyword.arg == "fleet" for keyword in node.keywords):
                unnamed.append(f"{path.relative_to(SRC)}: {ast.unparse(node)}")
        for node in _calls(tree, "residency_doors", {"announce"}):
            seen += 1
            if len(node.args) != 2:
                unnamed.append(f"{path.relative_to(SRC)}: {ast.unparse(node)}")
        for node in ast.walk(tree):   # through either module, or by its bare name inside one
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                    "note_unloaded", "unload_unanswered", "all_ranks_unload", "drop_residency_memos"):
                unloads += 1
                if not node.args:
                    unnamed.append(f"{path.relative_to(SRC)}: {ast.unparse(node)}")
    assert unnamed == []
    assert seen > 10 and unloads > 10, "the scan reads the record's calls"


# --- the loader node's own price ------------------------------------------------------------


TIGHT = 14


@pytest.fixture
def priced(monkeypatch, tmp_path, fleets):
    """The loader node with its real price of a 22 GiB file, first on a box with room.

    On ``TIGHT`` a load the memo credits fits, and one it charges is 37 GiB short.
    """
    import sys

    box = {"gib": 114}
    for name in (ONE, TWO):
        (tmp_path / name).write_bytes(b"x")
    fake = types.ModuleType("folder_paths")
    fake.get_full_path = lambda _kind, name: str(tmp_path / name)  # type: ignore[attr-defined]
    fake.get_output_directory = lambda: str(tmp_path)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", fake)
    monkeypatch.delenv(driver_footprint.DRIVER_PREFLIGHT_DISABLE_ENV, raising=False)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: box["gib"] * _GIB)
    monkeypatch.setattr(driver_footprint, "file_size_bytes", lambda _path: 22 * _GIB)
    monkeypatch.setattr(detect, "sniff_checkpoint", lambda _path: ("minimax_h3", "bf16"))
    monkeypatch.setattr(capacity_agreement, "collect", lambda *_a, **_k: [])
    monkeypatch.setattr(loader_preflight, "preflight_loader_footprint", _PRICE)

    def refused(handle, name):
        held = handle.held
        with pytest.raises(driver_footprint.DriverFootprintCapacityError):
            fleets.load(handle, name)
        assert handle.held == held, "refused before the Workers were asked to load"

    return SimpleNamespace(first=fleets.first, second=fleets.second, load=fleets.load, refused=refused,
                           free=lambda gib: box.update(gib=gib))


def test_the_loader_charges_a_file_only_the_other_fleet_loaded(priced):
    """The graph names the second cluster file, so its loader node runs again for the same model."""
    priced.load(priced.first, ONE)
    priced.free(TIGHT)
    priced.refused(priced.second, ONE)
    priced.load(priced.first, ONE)   # its own Workers hold it


@pytest.mark.parametrize("stopped", ["first", "second"])
def test_a_reset_leaves_the_loader_its_word_on_the_other_fleet(priced, stopped):
    """The stopped fleet's file is charged again, and the file the other one holds is not."""
    gone, stays = ((priced.first, priced.second) if stopped == "first" else (priced.second, priced.first))
    for handle in (gone, stays):
        priced.load(handle, ONE)
    recycle_drain.recycle_attached_mesh(only=gone)
    assert gone.stops == ["dgx-monarch recycle"] and stays.stops == []
    priced.free(TIGHT)
    priced.load(stays, ONE)
    replacement = _fleet(stopped)   # attached later, from the same file
    priced.refused(replacement, ONE)


def test_a_swap_on_one_fleet_leaves_the_loader_its_word_on_the_other(monkeypatch, priced):
    """Both hold ONE; the second takes TWO in its place, on the credit for the drop."""
    priced.load(priced.first, ONE)
    priced.load(priced.second, ONE)
    priced.free(35)
    monkeypatch.setattr(capacity_agreement, "collect", lambda *_a, **_k: [
        _answer(rank, _held(ONE, 22.0)) for rank in range(2)])
    priced.load(priced.second, TWO)
    monkeypatch.setattr(capacity_agreement, "collect", lambda *_a, **_k: [])
    priced.free(TIGHT)
    priced.load(priced.first, ONE)
    priced.refused(priced.second, ONE)


# --- the panel's Reset ----------------------------------------------------------------------


def _abandoned(handle):
    handle.abandoned_sample_leases = {1: 1}


def _stopped(handle):
    handle.teardown_complete = handle.defunct = True


def _quiet(handle):
    del handle


@pytest.mark.parametrize(("first", "second", "target"), [
    (_quiet, _abandoned, "second"),
    (_abandoned, _quiet, "first"),
    (_quiet, _quiet, "second"),       # alike: the one attached last
    (_quiet, _stopped, "first"),      # a stopped fleet holds nothing to give back
    (_stopped, _quiet, "second"),
])
def test_reset_stops_the_fleet_the_status_describes(fleets, first, second, target):
    fleets.first.setup_generation, fleets.second.setup_generation = 3, 5
    first(fleets.first)
    second(fleets.second)
    described = mesh_health.mesh_health_snapshot()
    payload, status = recycle_drain.recycle_attached_mesh()
    stopped, other = ((fleets.first, fleets.second) if target == "first" else (fleets.second, fleets.first))
    assert (status, payload["ok"]) == (200, True)
    assert stopped.stops == ["dgx-monarch recycle"] and other.stops == []
    # The row the operator read was this fleet's.
    assert described["setup_generation"] == stopped.setup_generation
    assert described["state"] == ("dirty" if _abandoned in (first, second) else "ok")
    assert described["abandoned_samples"] == int(_abandoned in (first, second))


def test_reset_answers_for_the_rendering_fleet_and_leaves_the_idle_one(fleets):
    """The status counts a render in flight: Reset refuses for that render and stops neither fleet."""
    fleets.second.sample_leases = {1: 1}
    assert mesh_health.mesh_health_snapshot()["active_leases"] == 1
    payload, status = recycle_drain.recycle_attached_mesh()
    assert (status, payload["ok"], payload["status"]) == (409, False, "active_work")
    assert "others_attached" not in payload
    assert fleets.first.stops == [] and fleets.second.stops == []


def test_reset_names_the_fleet_that_stays_and_a_second_press_reaches_it(fleets):
    payload, _status = recycle_drain.recycle_attached_mesh()
    assert payload["others_attached"] == 1
    assert ("Another Worker fleet is still attached (from /etc/dgxm/first.toml) and keeps the models "
            "loaded there: press Reset attached mesh again to reset it too") in payload["detail"]
    assert mesh_mod._MESHES == {("first",): fleets.first}
    payload, _status = recycle_drain.recycle_attached_mesh()
    assert payload["ok"] and fleets.first.stops == ["dgx-monarch recycle"]
    assert "others_attached" not in payload and "still attached" not in payload["detail"]


def test_reset_beside_a_failed_bring_up_names_the_fleet_that_keeps_the_hosts_busy(monkeypatch, fleets):
    """The proof asks for no actor process on any host, so the second press is what can release it."""
    monkeypatch.setattr(mesh_mod, "_TRANSPORT_POISON", "a failed bring-up")
    monkeypatch.setattr(failed_bring_up, "release", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(failed_bring_up, "refusal", lambda *_args: "its processes are not proven gone")
    payload, _status = recycle_drain.recycle_attached_mesh()
    assert (payload["ok"], payload["status"], payload["others_attached"]) == (False, "poisoned", 1)
    assert "not proven gone. Another Worker fleet is still attached (from /etc/dgxm/first.toml)" in payload["detail"]


def test_a_reset_of_one_fleet_keeps_what_the_other_holds(fleets):
    assert pending_load_relief.credit(_model(fleets.first, ONE)) == (True, "")   # and is the one used last
    recycle_drain.recycle_attached_mesh()
    assert fleets.second.stops == ["dgx-monarch recycle"]
    assert pending_load_relief.credit(_model(fleets.first, ONE)) == (True, "")
    assert pending_load_relief.credit(_model(fleets.second, TWO)) == (False, "")


def test_a_card_reset_does_not_send_its_reader_to_the_panel(fleets):
    """Clear and retry names its own fleet, whatever else is attached."""
    payload, _status = recycle_drain.recycle_attached_mesh(only=fleets.first)
    assert fleets.first.stops and not fleets.second.stops
    assert "others_attached" not in payload and "still attached" not in payload["detail"]


# --- the panel's Worker rows ------------------------------------------------------------------


@pytest.fixture
def polled(monkeypatch, fleets):
    monkeypatch.setattr(routes, "_CACHE", {"t": 0.0, "workers": [], "inflight": False, "busy_note": None,
                                           "generation": 0, "fresh": False})

    def answer(handle, reply):
        def call_all(endpoint, **_kwargs):
            assert endpoint == "status"
            if isinstance(reply, Exception):
                raise reply
            return [{"host": reply}]
        handle.call_all = call_all

    def poll():
        routes._CACHE["t"] = 0.0   # the time to live has passed
        return routes._workers()

    answer(fleets.first, "first")
    answer(fleets.second, "second")
    return SimpleNamespace(poll=poll, answer=answer, first=fleets.first, second=fleets.second)


@pytest.mark.parametrize("rendering", ["first", "second"])
def test_the_worker_rows_show_the_fleet_that_renders(polled, rendering):
    getattr(polled, rendering).sample_leases = {1: 1}
    assert mesh_health.mesh_health_snapshot()["active_leases"] == 1
    assert polled.poll() == [{"host": rendering}]


def test_one_fleets_last_good_rows_never_stand_for_the_other(polled):
    """A poll of the fleet the row now describes fails: the rows say so."""
    polled.first.sample_leases = {1: 1}
    assert polled.poll() == [{"host": "first"}]
    polled.first.sample_leases = {}
    polled.answer(polled.second, RuntimeError("no answer"))
    assert polled.poll() == [{"status_error": "RuntimeError"}]


def test_one_fleets_own_last_good_rows_outlive_a_failed_poll(polled):
    assert polled.poll() == [{"host": "second"}]
    polled.answer(polled.second, RuntimeError("no answer"))
    assert polled.poll() == [{"host": "second"}]
