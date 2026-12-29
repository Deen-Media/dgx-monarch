"""Real-ComfyUI CPU harness for the per-family pad-row tests.

Each family test builds comfy's own model at toy size, runs the stock class
forward once on an unpatched model, then runs the adapter's bound forward on
deep copies, one rank thread each, through the real
``base.make_usp_attention`` dispatch and the real full-axis call. Only the
all-to-all, the sequence gather and the kernel are stubbed (the harness of
tests/test_flux_pad_exclusion.py), and the kernel is comfy's own attention on
the rows it is handed, so stock and every rank run one kernel.

The divisibility pad rows are filled with NaN instead of zeros (``nan_pads``).
Everything a sharded forward runs outside attention is row-wise, so a NaN pad
row stays in its own row until the gather trims it. If it reaches a real row's
softmax, or the shared activation scale, the output or the recorded scale is
NaN. A zero pad row would also be wrong there, but by an amount that can be
small; NaN cannot hide.

The ring cases install the same stubs with a ring degree of 2, where xfuser's
own call attends this rank's queries against every rank's keys, pads
included: what pure ring2 does with rows it cannot exclude.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import threading
import time
import types
from collections.abc import Callable, Sequence

import torch

from dgx_monarch.adapters import base
from rank_thread_helpers import take_torch_thread_count
from real_comfy_helpers import COMFY_DIR, real_comfy  # noqa: F401  (the family tests import both)
from test_flux_pad_exclusion import _LOCAL, _a_ranks_rows_back, _Harness, _install_stubs, _rank

WORLD = 2


def same(candidate: torch.Tensor, reference: torch.Tensor) -> bool:
    """The same shape and the same values to the dtype's rounding.

    A rank runs its Linears on its own row count, and a CPU BLAS can pick
    another kernel for another row count (tests/test_ernie_stock_equivalence.py
    records which shapes keep their bits on this rig), so against stock the
    claim is agreement to rounding. The pad rows are NaN, so an attended pad
    fails this by any tolerance. Rank against rank the tests use torch.equal.
    """
    if candidate.shape != reference.shape:
        return False
    if torch.equal(candidate, reference):
        return True
    tolerance = 1e-9 if candidate.dtype == torch.float64 else 2e-5
    return torch.allclose(candidate, reference, rtol=tolerance, atol=tolerance)


def fill_parameters(model: torch.nn.Module, seed: int, std: float = 0.2) -> None:
    """comfy builds parameters with torch.empty; a checkpoint load fills them.

    ComfyUI freezes every diffusion model's weights in comfy/model_base.py
    (BaseModel.__init__: self.diffusion_model.requires_grad_(False)); without
    that freeze torch folds every 3-D Linear input into one GEMM regardless of
    strides, hiding per-item GEMM behavior from CPU exactness tests.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator,
                                        dtype=parameter.dtype) * std)
    model.requires_grad_(False)


def nan_pads(monkeypatch) -> None:
    """Pad floating streams with NaN rows where ``shard_seq`` pads with zeros."""
    original = base.pad_seq_to_multiple

    def pad(t, multiple, dim=1):
        padded, orig = original(t, multiple, dim=dim)
        if padded.shape[dim] != orig and padded.is_floating_point():
            padded = padded.clone()
            padded.narrow(dim, orig, padded.shape[dim] - orig).fill_(float("nan"))
        return padded, orig

    monkeypatch.setattr(base, "pad_seq_to_multiple", pad)


def graph_pauses(monkeypatch) -> Callable[[], bool]:
    """Note ComfyUI's pauses of its allocation graph: whether this thread is inside one.

    The graph itself needs a GPU. What a forward returns or keeps for the next
    step has to be made inside a pause, as stock makes it.
    """
    import comfy.model_prefetch

    inside = threading.local()

    @contextlib.contextmanager
    def pause(sync=False):
        inside.depth = getattr(inside, "depth", 0) + 1
        try:
            yield
        finally:
            inside.depth -= 1

    monkeypatch.setattr(comfy.model_prefetch, "pause_malloc_graph", pause)
    return lambda: getattr(inside, "depth", 0) > 0


def plain(value):
    """The tensor behind comfy's AttentionTensorContainer, or the tensor itself."""
    return value if isinstance(value, torch.Tensor) else value.take()


class StockKernelHarness(_Harness):
    """Runs one given attention kernel on the rows each call hands it.

    ``kernel(q, k, v, heads)`` takes comfy's (B, L, H*D) layout. Every call is
    recorded per rank as (entry, q, k, v) in that layout. An ``xfuser`` entry
    (an unpadded call, or a ring call) holds only this rank's queries; they are
    gathered so the kernel sees stock's full rows, and this rank's share comes
    back.
    """

    def __init__(self, world: int, kernel: Callable) -> None:
        super().__init__(world, strict=False)
        self.kernel = kernel
        self.seen: dict[int, list] = {rank: [] for rank in range(world)}
        self.lock = threading.Lock()

    def attend(self, entry, q, k, v):
        rank = _rank()
        if entry == "xfuser":
            q = torch.cat(self.fabric.exchange(q), dim=1)
        batch, rows, heads, dim = q.shape
        flat = [t.reshape(t.shape[0], -1, heads * dim) for t in (q, k, v)]
        with self.lock:
            self.seen[rank].append((entry, *(t.clone() for t in flat)))
        out = self.kernel(*flat, heads).reshape(batch, rows, heads, dim)
        return _a_ranks_rows_back(out, self.world, rank) if entry == "xfuser" else out


def install(monkeypatch, kernel: Callable, *, ring_world: int = 1,
            world: int = WORLD) -> StockKernelHarness:
    """The stubbed fabric and kernel. Call before ``base.make_usp_attention``,
    which imports xfuser, and before any adapter binds a forward."""
    harness = StockKernelHarness(world, kernel)
    _install_stubs(monkeypatch, harness, ring_world=ring_world)
    return harness


def run_ranks(harness: StockKernelHarness, models: Sequence,
              call: Callable, *, timeout_s: float = 120.0) -> list:
    """Run ``call(model)`` on each rank's model in its own thread.

    The models must already carry the adapter's bound forward. All threads share
    one monotonic deadline, any failure aborts the fabric barrier, the first
    non-barrier error is re-raised, and any thread still alive past the deadline
    raises an explicit error naming the stuck ranks.
    """
    outputs: list = [None] * len(models)
    errors: list[BaseException | None] = [None] * len(models)

    def body(rank: int) -> None:
        take_torch_thread_count()
        try:
            _LOCAL.rank = rank
            with torch.no_grad():
                outputs[rank] = call(models[rank])
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            harness.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,), name=f"rank-{rank}") for rank in range(len(models))]
    started: list[threading.Thread] = []
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
    except BaseException as start_exc:
        harness.fabric.barrier.abort()
        cleanup_deadline = time.monotonic() + min(5.0, max(0.5, timeout_s / 4.0))
        for thread in started:
            thread.join(timeout=max(0.0, cleanup_deadline - time.monotonic()))
        stuck = [rank for rank, thread in enumerate(started) if thread.is_alive()]
        if stuck:
            raise AssertionError(
                f"rank thread(s) stayed alive after partial startup failure: {stuck}"
            ) from start_exc
        raise
    deadline = time.monotonic() + timeout_s
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    live = [rank for rank, thread in enumerate(threads) if thread.is_alive()]
    if live:
        harness.fabric.barrier.abort()
        reap_deadline = time.monotonic() + min(5.0, max(0.5, timeout_s / 4.0))
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=max(0.0, reap_deadline - time.monotonic()))
        live = [rank for rank, thread in enumerate(threads) if thread.is_alive()]
    raised = [error for error in errors if error is not None]
    if live:
        primary = next((error for error in raised if not isinstance(error, threading.BrokenBarrierError)),
                       raised[0] if raised else None)
        msg = f"rank thread(s) did not finish within {timeout_s}s: {live}"
        if primary is not None:
            raise AssertionError(msg) from primary
        raise AssertionError(msg)
    for error in raised:
        if not isinstance(error, threading.BrokenBarrierError):
            raise error
    for error in raised:
        raise error
    return outputs


def replicas(model: torch.nn.Module, world: int = WORLD) -> list:
    return [copy.deepcopy(model) for _ in range(world)]


NVFP4_LAYOUT = "TensorCoreNVFP4Layout"


class MixedPrecisionLinear(torch.nn.Module):
    """Stands for comfy's mixed-precision Linear, which every NVFP4 file loads
    through: a plain Module, not a ``torch.nn.Linear``, so the full-row text
    selectors (chroma_text, hunyuan, lens and qwen_image ``_text_modules``,
    boogu_ulysses.instruct_projections) skip it. It computes what the Linear it
    replaces did, with the same weight and bias."""

    def forward(self, input):
        return torch.nn.functional.linear(input, self.weight, self.bias)


_MIXED: dict[type, type] = {}


def _mixed_precision_class(cls: type) -> type:
    """``MixedPrecisionLinear`` carrying comfy's own class attributes of ``cls``
    (``comfy_cast_weights`` and the like), which some forwards read."""
    if cls not in _MIXED:
        carried = {}
        for parent in reversed(cls.__mro__):
            if parent.__module__.startswith("torch") or parent is object:
                continue
            carried.update({key: value for key, value in vars(parent).items()
                            if not key.startswith("__") and key not in ("forward", "_conv_forward")})
        _MIXED[cls] = type(f"MixedPrecision{cls.__name__}", (MixedPrecisionLinear,), carried)
    return _MIXED[cls]


class ScaleRecorder:
    """Every Linear of the models quantizes as NVFP4 with no static scale.

    ``install`` marks each ``torch.nn.Linear`` with the NVFP4 layout and wraps
    it with the shared activation scale (adapters/quant_activation_scale.py),
    whose sequence-parallel reducer is the harness fabric's max (``reduce``),
    or the identity for a one-GPU run. The wrapper still calls the plain
    Linear, which ignores the scale, so the forward's output is unchanged.
    Each call records, per rank, the Linear's path and the amax the group
    reduced to: the scale every rank quantizes against.
    """

    def __init__(self, monkeypatch) -> None:
        from dgx_monarch.adapters import quant_activation_scale as qas
        from dgx_monarch.adapters import scale_rows

        self.calls: dict[int, list[tuple[str, float]]] = {}
        self._paths: dict[int, list[str]] = {}
        self._lock = threading.Lock()
        original_spans = scale_rows.spans
        original_scale = qas.shared_activation_scale

        # Keyed by thread, so a family's own rank harness works too; take()
        # numbers the threads in the order they first quantized.
        def spans(path, value):
            with self._lock:
                self._paths.setdefault(threading.get_ident(), []).append(path)
            return original_spans(path, value)

        def shared(input, plan, divisor, trace=None, spans=None):
            record: list = []
            scale = original_scale(input, plan, divisor, record, spans=spans)
            with self._lock:
                path = self._paths[threading.get_ident()][-1]
                self.calls.setdefault(threading.get_ident(), []).append(
                    (path, float(record[1])))
            return scale

        monkeypatch.setattr(scale_rows, "spans", spans)
        monkeypatch.setattr(qas, "shared_activation_scale", shared)
        monkeypatch.setenv("DGXM_SHARED_ACT_SCALE", "1")
        monkeypatch.delenv("DGXM_LOG_ACT_SCALE", raising=False)

    def take(self) -> dict[int, list[tuple[str, float]]]:
        """The calls recorded so far, one entry per thread numbered from 0, and
        a clean slate for the next run."""
        with self._lock:
            calls, self.calls, self._paths = self.calls, {}, {}
        return dict(enumerate(calls.values()))

    @staticmethod
    def group_max(world: int = WORLD):
        """A max all-reduce over ``world`` rank threads, for a family whose own
        harness has no fabric to lend: each thread's n-th call meets the other
        threads' n-th call."""
        barrier = threading.Barrier(world, timeout=60)
        lock = threading.Lock()
        rounds: dict[int, list] = {}
        local = threading.local()

        def reduce(value):
            index = getattr(local, "calls", 0)
            local.calls = index + 1
            with lock:
                rounds.setdefault(index, []).append(value.detach().clone())
            barrier.wait()
            return torch.stack(rounds[index]).amax(dim=0)

        return reduce

    def on_inject(self, monkeypatch, adapter_cls, world: int = WORLD) -> None:
        """Wrap every model ``adapter_cls.inject_usp`` binds, with one group max
        shared by the ranks, so a family's own sharded harness runs the scale."""
        reduce = self.group_max(world)
        original = adapter_cls.inject_usp

        def inject_usp(adapter, diffusion_model, ctx):
            original(adapter, diffusion_model, ctx)
            assert_every_block_linear_named(diffusion_model, role_table_of(adapter_cls))
            ScaleRecorder.install(diffusion_model, reduce)

        monkeypatch.setattr(adapter_cls, "inject_usp", inject_usp)

    @staticmethod
    def install(model, reduce=None) -> int:
        """Wrap every Linear of ``model``; returns how many were wrapped.

        Each Linear becomes a ``MixedPrecisionLinear``, as an NVFP4 file loads
        it, so the full-row text selectors pass it by and it takes the real
        route: its own padded rows under the family's role table.
        """
        from dgx_monarch.adapters import quant_activation_scale as qas

        for module in list(model.modules()):
            if isinstance(module, torch.nn.Linear):
                original = type(module)
                module.__class__ = _mixed_precision_class(original)
                if hasattr(original, "forward_comfy_cast_weights"):
                    # A forward an adapter or a harness bound earlier may still call
                    # comfy's own Linear.forward; its cast path runs on this class.
                    module.comfy_cast_weights = True
                module.layout_type = NVFP4_LAYOUT
        coverage = qas.install(model, {"ulysses": 2}, family="test",
                               reducers={"sp": reduce or (lambda value: value)})
        return coverage.wrapped


def role_table_of(adapter_cls):
    """The role table the family's module defines or imports (its one ``*SCALE_ROLES``)."""
    import sys

    module = sys.modules[adapter_cls.__module__]
    tables = {id(value): value for name, value in vars(module).items()
              if name.endswith("SCALE_ROLES") and callable(value)}
    assert len(tables) == 1, (adapter_cls.__name__, sorted(tables))
    return next(iter(tables.values()))


def assert_every_block_linear_named(model, role) -> None:
    """Every Linear inside the model's block lists is a row of its role table.

    A stream or a deliberate None: a Linear no row names would refuse under the
    shared scale (scale_rows.UNLISTED), so the walk names the stock model's own
    modules against the table before any forward runs.
    """
    import re

    from dgx_monarch.adapters import scale_rows
    from dgx_monarch.adapters.fsdp_blocks import BLOCK_LIST_ATTRS

    unlisted = sorted({re.sub(r"\.\d+\.", ".N.", name, count=1)
                       for name, module in model.named_modules()
                       if isinstance(module, torch.nn.Linear)
                       and any(name.startswith(f"{attr}.") for attr in BLOCK_LIST_ATTRS)
                       and role(name) == scale_rows.UNLISTED})
    assert not unlisted, f"Linears no row of the role table names: {unlisted}"


def fabric_max(harness):
    """The sequence-parallel max all-reduce, over the harness fabric."""
    def reduce(value):
        return torch.stack(harness.fabric.exchange(value.clone())).amax(dim=0)
    return reduce


def assert_scales_match(stock: list[tuple[str, float]], ranks: dict[int, list], world: int,
                        stock_only: frozenset[str] = frozenset()) -> None:
    """Every rank reduced every Linear call to the amax one GPU took over the
    whole tensor, call for call per Linear: no pad row (NaN here) and no lost
    real row. ``stock_only`` names Linears stock calls and the sharded forward
    provably does not need (WanDancer's single-key audio attention)."""
    assert stock, "the one-GPU run quantized nothing"

    def by_path(calls):
        grouped: dict[str, list[float]] = {}
        for path, value in calls:
            grouped.setdefault(path, []).append(value)
        return grouped

    want = by_path(stock)
    for rank in range(world):
        got = by_path(ranks.get(rank, []))
        assert set(got) == set(want) - stock_only, (rank, sorted(set(got) ^ set(want)))
        for path, values in got.items():
            assert len(values) == len(want[path]), (rank, path)
            for value, expected in zip(values, want[path], strict=True):
                assert value == value, f"rank {rank}: {path} reduced a pad row into its scale"
                assert abs(value - expected) <= 1e-5 * max(1.0, abs(expected)), (
                    rank, path, value, expected)


def grant_ring_pad_waiver(monkeypatch) -> None:
    """Answer the ring_pad guard as an accepted per-render waiver would."""
    from dgx_monarch import accuracy_waiver

    original = accuracy_waiver.waived
    monkeypatch.setattr(accuracy_waiver, "waived",
                        lambda guard: guard == base.RING_PAD_GUARD or original(guard))


def assert_ring_pad_refusal(error: BaseException) -> None:
    """The typed class K refusal of the ring pad guard, with its waiver card."""
    from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

    assert isinstance(error, base.UnsupportedModelError)
    tag = parse_refusal_tag(str(error))
    assert tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG
    assert tag.guard == base.RING_PAD_GUARD and tag.waivable


class Reentered:
    """Each rank's model runs once more, inside its first block call under a row scope.

    A patch or a wrapper that runs inside a block may run the whole model
    again. Armed before a family's shared-scale test runs, this does so on
    every rank model the test wraps (``ScaleRecorder.install`` with a group
    reduce): the first module a rank calls while ``scale_rows`` holds a scope
    first runs the model again, with the arguments of the rank's own outermost
    call, through ``model(...)`` (``how`` "call") or through the very method
    the test entered (``how`` "entry"). The inner forward is a whole forward on
    the same inputs, so per Linear it adds one forward's calls at the point the
    outer one had reached; ``expected`` splices the one-GPU calls that way.
    """

    ENTRIES = ("forward", "_forward", "forward_orig")

    def __init__(self, monkeypatch, how: str) -> None:
        from dgx_monarch.adapters import scale_rows

        self.how = how
        self.at: dict[int, dict[str, int]] = {}   # thread: calls per Linear before it re-entered
        self.through: set[str] = set()
        self.entry_layers: set[str] = set()
        self._recorder: ScaleRecorder | None = None
        state = threading.local()
        original_init, original_install = ScaleRecorder.__init__, ScaleRecorder.install

        def init(recorder, *args, **kwargs):
            original_init(recorder, *args, **kwargs)
            self._recorder = recorder
            recorded = scale_rows.spans

            def spans(path, value):
                # A Linear the inner forward runs outside its own block loops.
                if getattr(state, "inner", False) and scale_rows._SCOPE.get() is None:
                    with recorder._lock:
                        self.entry_layers.add(path)
                return recorded(path, value)

            monkeypatch.setattr(scale_rows, "spans", spans)

        def watch(model, reduce=None):
            wrapped = original_install(model, reduce)
            if reduce is not None:
                for name in self.ENTRIES:
                    if callable(getattr(model, name, None)):
                        setattr(model, name, self._outermost(state, model, name))
            return wrapped

        def reenter(_module, _args):
            outer = getattr(state, "outer", None)
            if outer is None or scale_rows._SCOPE.get() is None:
                return
            state.outer = None   # once a rank
            model, name, args, kwargs = outer
            recorder = self._recorder
            assert recorder is not None
            with recorder._lock:
                counts: dict[str, int] = {}
                for path, _value in recorder.calls.get(threading.get_ident(), []):
                    counts[path] = counts.get(path, 0) + 1
                self.at[threading.get_ident()] = counts
                self.through.add(name)
            state.inner = True
            try:
                if self.how == "call":
                    assert name != "forward_orig", "the test entered below the model's own call"
                    model(*args, **kwargs)
                else:
                    getattr(model, name)(*args, **kwargs)
            finally:
                state.inner = False

        monkeypatch.setattr(ScaleRecorder, "__init__", init)
        monkeypatch.setattr(ScaleRecorder, "install", staticmethod(watch))
        handle = torch.nn.modules.module.register_module_forward_pre_hook(reenter)
        self.close = handle.remove

    @staticmethod
    def _outermost(state, model, name):
        bound = getattr(model, name)

        # It names what it wraps, as any wrapper of a model's forward should:
        # an adapter may read the stock method behind it (MiniMax H3 does).
        @functools.wraps(bound)
        def entry(_self, *args, **kwargs):
            if getattr(state, "depth", 0) == 0 and not getattr(state, "seen", False):
                state.seen, state.outer = True, (model, name, args, kwargs)
            state.depth = getattr(state, "depth", 0) + 1
            try:
                return bound(*args, **kwargs)
            finally:
                state.depth -= 1

        return types.MethodType(entry, model)

    def expected(self, stock: list[tuple[str, float]], world: int) -> list[tuple[str, float]]:
        """The one-GPU calls with one more forward's calls spliced in per Linear."""
        assert len(self.at) == world, f"{len(self.at)} of {world} ranks re-entered"
        assert self.entry_layers, "the inner forward ran no Linear outside its block loops"
        counts = list(self.at.values())
        assert all(count == counts[0] for count in counts), "the ranks re-entered at different calls"
        grouped: dict[str, list[float]] = {}
        for path, value in stock:
            grouped.setdefault(path, []).append(value)
        spliced = []
        for path, values in grouped.items():
            at = counts[0].get(path, 0)
            spliced += [(path, value) for value in values[:at] + values + values[at:]]
        return spliced
