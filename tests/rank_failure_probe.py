"""One rank of a real two-rank fleet fails inside a render while the other waits (local, CPU).

For tests/test_rank_failure.py. The fleet is the pack's own (``mesh.get_mesh``)
and runs its GPUWorker with the real ``sample`` endpoint, real
``run_sample_in_fleet`` and a real progress channel. First every rank fails:
Monarch then has all its replies, and the render's own collect must raise the
Worker's error as it always did, with the fleet kept. Then rank 1 alone fails
and rank 0 holds its GPU thread, as a rank inside a collective its peer never
joins does, so Monarch never answers and only the report can end the wait.

Three seams, each named where it is set: the Worker's class adds the state a
setup leaves (a CPU box cannot run one) and a render body that fails or waits;
the grace and the poll slice are cut to seconds.

The last stdout line is a JSON object.
"""
from __future__ import annotations

import json
import os
import time

from monarch.actor import concurrent_endpoint, current_rank

from dgx_monarch.actor import GPUWorker
from exit_clean_probe import _actor_processes

HOLD_S = 60.0  # past the grace and well inside the runner's limit, so a broken fix still prints its record


class _HalfFleet(GPUWorker):
    """The pack's Worker, posed as one rank of a Ulysses pair whose render fails on the named ranks."""

    @concurrent_endpoint
    async def pose(self) -> int:
        self.rank, self.world = current_rank().rank, 2  # seam: what a setup leaves
        self.topology = {"ulysses": 2}
        return self.rank

    def _sample_impl(self, request: dict, progress_port=None, cancel_event=None) -> dict:
        from dgx_monarch.actor import sample_fleet, sample_protocol

        def body(worker, *_args, **_seams):  # seam: the render's body
            if worker.rank in request["fails"]:
                raise PermissionError(13, "Permission denied", f"/compile/rank{worker.rank}")
            time.sleep(HOLD_S)

        sample_protocol.run_sample = body
        return sample_fleet.run_sample_in_fleet(self, request, progress_port, cancel_event)


def main() -> None:
    import dgx_monarch.actor as actor_package
    from dgx_monarch import mesh, mesh_lease, rank_failure
    from dgx_monarch.progress import ProgressReceiver

    actor_package.GPUWorker = _HalfFleet  # seam: spawn_worker_fleet spawns the fleet's class from here
    rank_failure.GRACE_S, mesh_lease._STALL_SLICE_S = 5.0, 1.0  # seam: seconds in place of a render's
    handle = mesh.get_mesh(mode="local", gpus_per_host=2, comfy_dir=os.environ["PROBE_COMFY_DIR"])
    handle.workers.pose.call().get(timeout=60)
    record: dict = {"actors": _actor_processes()}
    for name, fails in (("both", [0, 1]), ("one", [1])):
        steps: list = []
        progress = ProgressReceiver(4, on_step=steps.append)
        with progress:
            started = time.monotonic()
            future = handle.workers.sample.call(
                {"_dgxm_render_id": name, "fails": fails, "model": {"unet_name": "m.safetensors", "options": {}}},
                progress_port=progress.port)
            try:
                mesh_lease.collect_sample(handle, future, HOLD_S, progress.activity, failures_fn=progress.failures)
                record[name] = {"error": None}
            except Exception as exc:
                reports = progress.failures()
                record[name] = {
                    "error": type(exc).__name__, "text": str(exc)[:900],
                    "inner": type(getattr(exc, "exception", None)).__name__,
                    "reported_rank": reports[0].rank if len(reports) == 1 else None,
                    "reported_after_s": round(reports[0].at - started, 1) if reports else None,
                    "collect_s": round(time.monotonic() - started, 1),
                    "defunct": bool(getattr(handle, "defunct", False)), "steps": len(steps)}
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
