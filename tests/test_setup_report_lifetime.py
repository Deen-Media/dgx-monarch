"""Setup identity follows the same readiness boundary as the collective."""
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_reply, gate_runtime, mesh_helpers, mesh_setup, worker_runtime
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import loader_relief, render_preflight
from dgx_monarch.topology import Topology
from test_residency_doors import _reply
from topology_transition_helpers import _acks, _Endpoint, _Future, _handle, _ValueMesh, _Workers


def _reports(host):
    return [{"rank": i, "world": 2, "host": host} for i in range(2)]


def _ready():
    workers = _Workers([_Future(_acks()), _Future(_acks())], [_Future(r) for r in _reports("now")])
    handle, _, new = _handle(workers)
    mesh_setup.publish_worker_capabilities(handle, _reports("then"))
    return handle, new


def test_the_first_ready_read_sees_this_generations_reports(monkeypatch):
    """Deliberately sample a lock-free reader immediately after READY publication."""
    handle, new = _ready()
    mesh = SimpleNamespace(handle=handle)
    prior = loader_relief.quote_guard(mesh)
    assert prior()
    publish = mesh_helpers.publish_setup_ready
    seen = []

    def ready(*args, **kwargs):
        publish(*args, **kwargs)
        seen.append((handle.setup_generation, handle.setup_cleanup_state,
                     list(handle.worker_capabilities), loader_relief.quote_guard(mesh)()))

    monkeypatch.setattr(mesh_helpers, "publish_setup_ready", ready)
    assert handle.ensure_setup(new, "TORCH_FLASH") == _reports("now")
    assert seen == [(2, None, _reports("now"), True)]
    assert not prior()


@pytest.mark.parametrize("stage", ["reports", "ready"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_publication_rolls_back_and_cannot_authorize_a_quote(monkeypatch, stage, failure):
    handle, new = _ready()
    reports = handle.worker_capabilities

    def stop(*args, **kwargs):
        raise failure("synthetic interruption")

    if stage == "reports":
        monkeypatch.setattr(mesh_setup, "publish_worker_capabilities", stop)
    else:
        monkeypatch.setattr(mesh_helpers, "publish_setup_ready", stop)
    with pytest.raises(failure, match="synthetic interruption"):
        handle.ensure_setup(new, "TORCH_FLASH")
    assert handle.setup_generation == 2
    assert handle.setup_key is None and handle.topology is None
    assert handle.worker_capabilities is reports and reports == _reports("then")
    assert len(handle.workers.teardown_group.calls) == 2
    assert (handle.setup_cleanup_state is None) is (failure is RuntimeError)
    assert not loader_relief.quote_guard(SimpleNamespace(handle=handle))()


def test_a_policy_push_keeps_the_reports_but_retires_the_price():
    handle, new = _ready()
    handle.ensure_setup(new, "TORCH_FLASH")
    reports = handle.worker_capabilities
    mesh = SimpleNamespace(handle=handle)
    before = loader_relief.quote_guard(mesh)
    handle.workers.apply_worker_args = _Endpoint(_Future(_ValueMesh([_reply(), _reply()])))
    assert handle.ensure_setup(new, "TORCH_FLASH", worker_args={"slab_weights": False}) == []
    assert handle.setup_generation == 2
    assert handle.worker_capabilities is reports and reports == _reports("now")
    assert len(handle.workers.teardown_group.calls) == 1
    assert len(handle.workers.apply_worker_args.calls) == 1
    assert not before()
    assert loader_relief.quote_guard(mesh)()


def test_the_returned_setup_rows_do_not_own_the_drivers_identity():
    """A direct MeshHandle caller can keep the endpoint results."""
    handle, new = _ready()
    returned = handle.ensure_setup(new, "TORCH_FLASH")
    assert returned == handle.worker_capabilities == _reports("now")
    returned[0].update(host="other", rank=1, world=True)
    returned.clear()
    assert handle.worker_capabilities == _reports("now")
    assert handle.ensure_setup(new, "TORCH_FLASH") == []
    assert handle.worker_capabilities == _reports("now")


def test_same_key_retry_after_a_report_fault_repeats_setup(monkeypatch):
    handle, new = _ready()
    publish = mesh_setup.publish_worker_capabilities
    generations = []

    def fail_once(current, results):
        generations.append(current.setup_generation)
        if len(generations) == 1:
            raise RuntimeError("synthetic report fault")
        publish(current, results)

    monkeypatch.setattr(mesh_setup, "publish_worker_capabilities", fail_once)
    with pytest.raises(RuntimeError, match="synthetic report fault"):
        handle.ensure_setup(new, "TORCH_FLASH")
    assert handle.ensure_setup(new, "TORCH_FLASH") == _reports("now")
    assert generations == [2, 3]
    assert capacity_reply.actor_matches(handle, 0, "now", 0, 2)
    assert not capacity_reply.actor_matches(handle, 0, "then", 0, 2)
    assert loader_relief.quote_guard(SimpleNamespace(handle=handle))()
    assert handle.setup_cleanup_state is None and handle.setup_generation == 3
    assert handle.worker_capabilities == _reports("now")
    assert [len(endpoint.envs) for endpoint in handle.workers.setup_endpoints] == [2, 2]
    assert len(handle.workers.teardown_group.calls) == 2


def test_a_rollback_fault_keeps_the_primary_report_error(monkeypatch):
    handle, new = _ready()
    handle.workers.teardown_group.futures[1] = _Future(error=TimeoutError("rollback"))
    stopped = []
    monkeypatch.setattr(mesh_setup, "stop_failed_setup_procs", lambda current: stopped.append(current))
    publish = mesh_setup.publish_worker_capabilities

    def interrupt_after_store(current, results):
        publish(current, results)
        raise KeyboardInterrupt("after the report store")

    monkeypatch.setattr(mesh_setup, "publish_worker_capabilities", interrupt_after_store)
    with pytest.raises(KeyboardInterrupt, match="after the report store"):
        handle.ensure_setup(new, "TORCH_FLASH")
    assert handle.setup_generation == 2
    assert handle.setup_cleanup_state is not None
    assert handle.defunct and handle.setup_key is None
    assert stopped == [handle] and len(handle.workers.teardown_group.calls) == 2


def test_a_package_installed_under_a_live_setup_is_read_only_by_a_new_one():
    """Why the sol-attn refusal names a reset: the same setup key sends the Workers no new setup."""
    def fleet(sol_attn):
        results = [_Future(dict(report, sol_attn=sol_attn)) for report in _reports("now")]
        handle, _, _ = _handle(_Workers([_Future(_acks()), _Future(_acks())], results))
        handle.setup_key = handle.topology = None
        return handle

    topology = Topology(ulysses=2, world=2)
    attached = fleet(False)
    attached.ensure_setup(topology, "TORCH_FLASH")
    for endpoint in attached.workers.setup_endpoints:
        endpoint.future = _Future({"sol_attn": True})  # the package is installed now
    for _queue in range(2):
        attached.ensure_setup(topology, "TORCH_FLASH")
        with pytest.raises(UnsupportedModelError, match="Reset attached mesh"):
            render_preflight.preflight_sol_attention(None, topology, "SOL_ATTN_TAU1.0", attached)
    assert [len(endpoint.envs) for endpoint in attached.workers.setup_endpoints] == [1, 1]

    fresh = fleet(True)  # what a reset or a ComfyUI restart attaches
    fresh.ensure_setup(topology, "TORCH_FLASH")
    render_preflight.preflight_sol_attention(None, topology, "SOL_ATTN_TAU1.0", fresh)


def test_last_known_kernel_and_build_faults_cannot_fund_a_new_group(monkeypatch):
    """The driver checks these two hardware facts before requesting setup."""
    handle, new = _ready()
    driver = {"torch": "1", "cuda": "1"}
    monkeypatch.setattr(gate_runtime, "runtime_build_identity", lambda: driver)
    handle.worker_capabilities[0].update(runtime=driver, sol_attn=True)
    handle.worker_capabilities[1].update(runtime={"torch": "2", "cuda": "1"}, sol_attn=False)

    def interrupt(*args, **kwargs):
        raise RuntimeError("before READY")

    monkeypatch.setattr(mesh_helpers, "publish_setup_ready", interrupt)
    with pytest.raises(RuntimeError, match="before READY"):
        handle.ensure_setup(new, "TORCH_FLASH")
    with pytest.raises(UnsupportedModelError, match="kernel is missing"):
        render_preflight.preflight_sol_attention(None, new, "SOL_ATTN_TAU1.0", handle)
    with pytest.raises(worker_runtime.WorkerRuntimeMismatch):
        worker_runtime.cohort_runtime(handle)
    assert not capacity_reply.actor_matches(handle, 0, "then", 0, 2)
    assert not capacity_reply.actor_matches(handle, 0, "now", 0, 2)
    assert not loader_relief.quote_guard(SimpleNamespace(handle=handle))()
