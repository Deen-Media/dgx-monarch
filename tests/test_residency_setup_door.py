"""A render whose own setup dropped the Workers' models is priced again before it loads.

``run_render`` prices a render before any mesh side effect, and credits a DiT
the record says this box's Workers hold. The setup inside the same submit can
then drop that DiT: a route change tears the process groups down, and a policy
change can make a Worker unload its resident. The load that follows costs what
any first load costs, so the price that left the DiT out no longer holds. The
submit reads the record's count of such drops, and where one came since the
price it runs the checks again before the dispatch, as the retry after a
Worker restart does (``nodes/reattach_retry``).

Driven through ``common.run_render`` down to the sample dispatch, on the rigs
of ``test_residency_doors`` and ``render_sessions_helpers``. CPU only.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import test_driver_unload as rig
import test_residency_doors as doors
from dgx_monarch import mesh_setup, residency_doors
from dgx_monarch.nodes import common, pending_load_relief, render_preflight, residency_record
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from render_sessions_helpers import _real_handle, _stub_direct_submit
from test_residency_doors import LTX, LTX_LATENT, _rendered

_isolated, box, ltx = rig._isolated, rig.box, doors.ltx
_GIB = 2 ** 30
ROOM = 64 * _GIB    # a reading that holds the DiT's load beside the render
CHARGED = r"DiT weights 22\.0 GiB \(a Worker on this box, not yet loaded\)"


@pytest.fixture
def render(monkeypatch, tmp_path, ltx, box):
    """The LTX pricing rig on the real submit path: one render through
    ``run_render``, with the setup step a stand-in each test supplies."""
    pending_load_relief.reset()
    # The submit's authorization reads the gate ledger under ComfyUI's output folder.
    monkeypatch.setattr(sys.modules["folder_paths"], "get_output_directory",
                        lambda: str(tmp_path), raising=False)
    handle = _real_handle()
    for name, value in vars(ltx.mesh.handle).items():
        setattr(handle, name, value)
    sent: list = []
    spec = _stub_direct_submit(monkeypatch, handle, lambda *_a, **_k: sent.append("sample") or object())
    handle.world, handle.collect_sample = 2, lambda *_a, **_k: []
    monkeypatch.setattr(mesh_setup, "release_sample", lambda _future: None)
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda _future: None)
    monkeypatch.setattr(pending_load_relief, "relieve", lambda *_a, **_k: None)
    monkeypatch.setattr(common, "_maybe_auto_gate", lambda *_a, **_k: "PASS")
    checks: list = []
    real = render_preflight.activation_footprint_preflight_for_request

    def counted(*args, **kwargs):
        checks.append(box.mem)
        return real(*args, **kwargs)

    monkeypatch.setattr(render_preflight, "activation_footprint_preflight_for_request", counted)
    model = ModelSpec(mesh=MeshSpec(handle=handle, topology_preset="uly2", attention="TORCH_FLASH",
                                    sync_ulysses=False, worker_args={}), unet_name=LTX)
    assert spec.mesh.handle is handle

    def run(setup=lambda: None, pipelined: bool = False):
        def ensure(*_a, **_k):
            setup()
            return object()

        monkeypatch.setattr(mesh_setup, "ensure_request_setup", ensure)
        if pipelined:
            return common.RenderPipeline(depth=2).push(model, {}, dict(LTX_LATENT), 1.0, 2)
        return common.run_render(model, {}, dict(LTX_LATENT), 1.0, 2)

    yield SimpleNamespace(run=run, sent=sent, checks=checks, box=box)
    pending_load_relief.reset()


def _teardown() -> None:
    """What a route change's teardown does (mesh_setup_transition): every rank's models go."""
    residency_doors.announce(residency_doors.UNLOADED)


def test_a_render_whose_setup_dropped_the_models_is_priced_again_and_refused(render):
    """The box reads 8 GiB with the 22 GiB DiT resident and credited. The
    setup drops it; the reading does not rise (the Workers keep their pools),
    so the load is charged and the render stops before its dispatch."""
    _rendered(LTX)
    with pytest.raises(render_preflight.driver_footprint.DriverFootprintCapacityError,
                       match=CHARGED):
        render.run(_teardown)
    assert render.sent == [], "nothing was dispatched"
    assert len(render.checks) == 2
    assert not residency_record.held(LTX)


def test_a_render_whose_setup_dropped_the_models_goes_on_where_the_load_fits(render):
    """The teardown returned the DiT's bytes: the second price charges the
    load against the new reading and the render dispatches."""
    _rendered(LTX)

    def teardown() -> None:
        _teardown()
        render.box.mem = ROOM

    render.run(teardown)
    assert render.sent == ["sample"] and render.checks == [8 * _GIB, ROOM]
    assert residency_record.held(LTX)


@pytest.mark.parametrize("pipelined", [False, True])
def test_a_render_whose_setup_dropped_nothing_is_priced_once(render, pipelined):
    _rendered(LTX)
    render.run(pipelined=pipelined)
    assert render.sent == ["sample"] and len(render.checks) == 1


def test_a_pipelined_render_whose_setup_dropped_the_models_is_priced_again(render):
    """The pipeline's push prices as ``run_render`` does and carries the same
    word to its own submit, so a drop inside that submit's setup is charged."""
    _rendered(LTX)
    with pytest.raises(render_preflight.driver_footprint.DriverFootprintCapacityError,
                       match=CHARGED):
        render.run(_teardown, pipelined=True)
    assert render.sent == [] and len(render.checks) == 2


def test_a_render_that_was_charged_in_full_is_not_priced_twice(render):
    """Nothing was credited, so a drop inside the setup changes no price."""
    render.box.mem = ROOM
    render.run(_teardown)
    assert render.sent == ["sample"] and len(render.checks) == 1


def test_an_unanswered_unload_inside_the_setup_prices_the_render_again(render):
    """A doubt counts as a drop: the second price asks the Workers, who name
    nothing here, and charges the load."""
    _rendered(LTX)
    with pytest.raises(render_preflight.driver_footprint.DriverFootprintCapacityError,
                       match="driver-side footprint preflight"):
        render.run(residency_record.unload_unanswered)
    assert render.sent == [] and len(render.checks) == 2


def test_a_retry_on_a_fleet_the_submit_reset_is_priced_again(monkeypatch, render):
    """The first attempt's setup is refused as busy and the submit resets the
    fleet (``_heal_abandoned_wedge_once``): the new Workers hold nothing, so
    the one retry is priced before it loads."""
    from dgx_monarch.nodes import recycle_drain, render_submit

    _rendered(LTX)
    attempts: list = []

    def setup() -> None:
        attempts.append(len(render.checks))
        if len(attempts) == 1:
            raise mesh_setup.LifecycleBusyError("abandoned leases block the setup")

    def heal(*_a, **_k) -> bool:
        recycle_drain.drop_residency_memos()   # every door that stops the processes runs this
        return True

    monkeypatch.setattr(render_submit, "_heal_abandoned_wedge_once", heal)
    with pytest.raises(render_preflight.driver_footprint.DriverFootprintCapacityError,
                       match=CHARGED):
        render.run(setup)
    assert attempts == [1, 1] and len(render.checks) == 2 and render.sent == []


def test_the_retry_after_a_worker_restart_carries_its_own_price(monkeypatch, render):
    """That retry is priced by ``reattach_retry`` before it runs, on a record
    the restart emptied. Its dispatch reads that price's word, not the first
    attempt's, so it is not priced a third time."""
    from dgx_monarch import restart_reattach
    from dgx_monarch.delivery_faults import WorkerDeliveryError

    _rendered(LTX)
    attempts: list = []

    def setup() -> None:
        attempts.append(len(render.checks))
        if len(attempts) == 1:
            render.box.mem = ROOM   # the old Workers' memory came back with their processes
            raise WorkerDeliveryError("[dgxm:C guard=cross_rank_capacity waivable=0] undeliverable")

    monkeypatch.setattr(restart_reattach, "heal",
                        lambda *_a, **_k: SimpleNamespace(handle=None, wall_s=0.0))
    render.run(setup)
    assert attempts == [1, 2] and render.checks == [8 * _GIB, ROOM]
    assert render.sent == ["sample"]
