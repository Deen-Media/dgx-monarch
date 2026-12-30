"""The FSDP build on every rank of two and of four: each holds the file's own rows.

Real processes, a Gloo group and torch's real ``fully_shard``, driven by
``apply_fsdp_capacity_mode`` as a Worker drives it. The weights come from a
safetensors file with row counts that the ranks do not divide (7, 6 and 3
rows, the last leaving one of four ranks no row at all). Each process reports
the rows it holds, the file rows its build read and the whole weights its
forward computed on; the ranks' rows are put together here and compared with
the file.

BF16 takes the streaming build, which reads this rank's rows only
(adapters/fsdp_shard_build.py). Scaled FP8 and INT8 with a scale per row take
the direct wrap, which stages each block whole and leaves the split to the
wrapper of adapters/fsdp_quant.py. An NVFP4 file reaches neither: its layout has
no row split and the launch refuses it.
"""
from __future__ import annotations

import dataclasses
import types
from pathlib import Path

import pytest
import torch

WIDTH = 8
ROWS = {"blocks.0.lin": 7, "blocks.1.lin": 6, "blocks.2.lin": 3, "proj": 7}
QUANT = {"fp8": ("TensorCoreFP8Layout", "float8_e4m3fn"),
         "int8": ("TensorWiseINT8Layout", "int8_tensorwise")}


class _Block(torch.nn.Module):
    def __init__(self, rows: int, seen: list):
        super().__init__()
        self.lin = torch.nn.Linear(WIDTH, rows, bias=False, device="meta", dtype=torch.bfloat16)
        self.seen = seen

    def forward(self, x):
        weight = self.lin.weight
        self.seen.append(_stored(weight).clone())
        out = torch.nn.functional.linear(x, weight)
        return torch.nn.functional.pad(out, (0, WIDTH - out.shape[-1]))


class _Root(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen: list = []
        self.blocks = torch.nn.ModuleList(
            _Block(ROWS[f"blocks.{index}.lin"], self.seen) for index in range(3))
        self.proj = torch.nn.Linear(WIDTH, ROWS["proj"], bias=False, device="meta",
                                    dtype=torch.bfloat16)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        self.seen.append(_stored(self.proj.weight).clone())
        return torch.nn.functional.linear(x, self.proj.weight)


def _stored(weight) -> torch.Tensor:
    """The stored rows of a plain or a quantized weight."""
    return getattr(weight, "_qdata", weight)


def _bytes(rows: torch.Tensor) -> torch.Tensor:
    """The rows as bytes, so that equal means equal to the bit in every dtype."""
    return rows.contiguous().view(torch.uint8)


def _write_file(path: Path, kind: str) -> None:
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(17)
    state = {}
    for name, rows in ROWS.items():
        weight = torch.randn(rows, WIDTH, generator=generator).to(torch.bfloat16)
        if kind == "bf16":
            state[f"{name}.weight"] = weight
            continue
        from comfy_kitchen.tensor import QuantizedTensor

        options = {"per_channel": True} if kind == "int8" else {}
        quantized = QuantizedTensor.from_float(weight, QUANT[kind][0], **options)
        state[f"{name}.weight"] = quantized._qdata.contiguous()
        state[f"{name}.weight_scale"] = quantized._params.scale.contiguous()
    save_file(state, path)


def _load(path: Path, kind: str) -> tuple[_Root, dict[str, torch.Tensor]]:
    """The model on the file's own mapped tensors, as a loader leaves it."""
    from safetensors.torch import load_file

    state = load_file(path)
    model = _Root()
    for name in ROWS:
        module, weight = model.get_submodule(name), state[f"{name}.weight"]
        if kind != "bf16":
            from comfy_kitchen.tensor import QuantizedTensor

            layout, module.quant_format = QUANT[kind]
            shape = torch.zeros(1, WIDTH, dtype=torch.bfloat16)
            params = QuantizedTensor.from_float(
                shape, layout, **({"per_channel": True} if kind == "int8" else {}))._params
            weight = QuantizedTensor(weight, layout, dataclasses.replace(
                params, scale=state[f"{name}.weight_scale"], orig_shape=tuple(weight.shape)))
        module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return model, state


def _rank_worker(rank: int, world: int, kind: str, folder: str) -> None:
    import torch.distributed as dist
    import torch.distributed.fsdp as fsdp_api
    from torch.distributed.device_mesh import init_device_mesh

    from dgx_monarch.actor.store_detect import _detect_live_precision
    from dgx_monarch.adapters.fsdp import apply_fsdp_capacity_mode
    from dgx_monarch.adapters.fsdp_shard_build import DeviceCopier
    from rank_exit_helpers import leave

    torch.set_num_threads(1)
    model, state = _load(Path(folder) / "weights.safetensors", kind)
    x = torch.arange(2 * WIDTH, dtype=torch.bfloat16).reshape(2, WIDTH) / WIDTH
    with torch.no_grad():
        alone = model(x)
    model.seen.clear()

    # Which rows of the file each copy reads, from where they stand in it.
    places = {name: (state[f"{name}.weight"].data_ptr(),
                     state[f"{name}.weight"].nbytes // ROWS[name]) for name in ROWS}
    read: list[tuple[str, int, int]] = []
    real_copy = DeviceCopier.copy

    def copy(self, rows, device):
        for name, (start, width) in places.items():
            offset = _stored(rows).data_ptr() - start
            if rows.numel() and 0 <= offset < width * ROWS[name]:
                read.append((name, offset // width, offset // width + rows.shape[0]))
        return real_copy(self, rows, device)

    DeviceCopier.copy = copy  # type: ignore[method-assign]
    dist.init_process_group("gloo", init_method=f"file://{folder}/group", rank=rank,
                            world_size=world)
    mesh = init_device_mesh("cpu", (world,))
    real_shard = fsdp_api.fully_shard
    # The Worker's mesh is the default one, on its GPU; here it is the CPU's.
    fsdp_api.fully_shard = lambda module, **options: real_shard(module, mesh=mesh, **options)
    patcher = types.SimpleNamespace(
        model=types.SimpleNamespace(diffusion_model=model), size=0)
    evidence = dataclasses.replace(_detect_live_precision(patcher, "bf16"), checkpoint_kind=kind)
    apply_fsdp_capacity_mode(patcher, kind, None, evidence)

    held = {}
    for name in ROWS:
        weight = model.get_submodule(name).weight
        assert type(weight).__name__ == "DTensor", name
        assert tuple(weight.shape) == (ROWS[name], WIDTH), name
        held[name] = _stored(weight._local_tensor).clone()
    with torch.no_grad():
        outputs = [model(x), model(x)]
    again = {name: _stored(model.get_submodule(name).weight._local_tensor).clone()
             for name in ROWS}
    torch.save({"held": held, "again": again, "read": read, "seen": model.seen,
                "alone": alone, "outputs": outputs, "size": patcher.size},
               Path(folder) / f"rank-{rank}.pt")
    dist.destroy_process_group()
    leave()


def _split(rows: int, world: int) -> list[tuple[int, int]]:
    """The rows of each rank, written out: a full share each until none is left."""
    share = -(-rows // world)
    return [(min(rank * share, rows), min((rank + 1) * share, rows)) for rank in range(world)]


def test_the_split_the_other_tests_compare_with():
    assert _split(7, 2) == [(0, 4), (4, 7)]
    assert _split(7, 4) == [(0, 2), (2, 4), (4, 6), (6, 7)]
    assert _split(6, 4) == [(0, 2), (2, 4), (4, 6), (6, 6)]
    assert _split(3, 4) == [(0, 1), (1, 2), (2, 3), (3, 3)]


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("kind", ["bf16", "fp8", "int8"])
def test_the_ranks_rows_put_together_are_the_files(tmp_path, monkeypatch, kind, world):
    if kind != "bf16":
        pytest.importorskip("comfy_kitchen.tensor")
    import torch.multiprocessing as mp
    from safetensors.torch import load_file

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    _write_file(tmp_path / "weights.safetensors", kind)
    file = load_file(tmp_path / "weights.safetensors")
    mp.spawn(_rank_worker, args=(world, kind, str(tmp_path)), nprocs=world, join=True)
    ranks = [torch.load(tmp_path / f"rank-{rank}.pt") for rank in range(world)]

    for name, rows in ROWS.items():
        whole, split = file[f"{name}.weight"], _split(rows, world)
        for when in ("held", "again"):   # after the build, and after two forwards
            parts = [rank[when][name] for rank in ranks]
            assert [part.shape[0] for part in parts] == [stop - start for start, stop in split]
            assert torch.equal(torch.cat([_bytes(part) for part in parts]), _bytes(whole)), (
                name, when)
        if kind == "bf16":
            for index, rank in enumerate(ranks):
                got = [(start, stop) for read, start, stop in rank["read"] if read == name]
                assert got == ([split[index]] if split[index][0] < split[index][1] else []), (
                    f"rank {index} read rows {got} of {name}, its own are {split[index]}")

    # Every forward gathered the whole weights, with the rows that fill up a short
    # rank cut off again, and computed what one process computes.
    for rank in ranks:
        assert len(rank["seen"]) == 2 * len(ROWS)
        for index, weight in enumerate(rank["seen"]):
            assert torch.equal(
                _bytes(weight), _bytes(file[f"{list(ROWS)[index % len(ROWS)]}.weight"]))
        for output in rank["outputs"]:
            assert torch.equal(output, rank["alone"])
    assert all(torch.equal(rank["alone"], ranks[0]["alone"]) for rank in ranks)
