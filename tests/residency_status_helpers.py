"""Worker status fixtures with the fields used by driver residency checks."""


def ready_group(handle):
    """Publish the ordinary group to which the synthetic rank replies belong."""
    from dgx_monarch import mesh_setup
    from dgx_monarch.topology import Topology

    world = handle.world
    handle.setup_generation = 1
    handle.setup_key = mesh_setup.nccl_setup_key(Topology(ulysses=world, world=world), "auto", False)
    mesh_setup.publish_worker_capabilities(handle, [
        {"host": f"host{rank}", "rank": rank, "world": world} for rank in range(world)])


def status_row(rank, world, **models):
    return {
        "rank": rank, "world": world, "host": f"host{rank}",
        "setup_in_progress": False, "setup_cleanup_failed": False,
        "models": {
            "cond": None, "uncond": None, "gpu_evicted": [], "cleanup_failed_slots": [],
            "failed_load_cleanup_pending": False, "retained_failed_load_slabs": 0,
            "retained_failed_load_resources": 0, **models,
        },
    }
