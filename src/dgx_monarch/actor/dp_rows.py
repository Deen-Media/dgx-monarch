"""What a data-parallel rank takes from the full batch, not from its own rows.

Under data parallelism actor/sampling.py hands stock ComfyUI one rank's rows of
the latent batch, and stock reads those rows as a whole batch. Where stock's
result for one row depends on the full batch, the rank must be given the full
batch's answer:

* the noise drawn while sampling. Stock seeds one generator and draws every row
  at once, so ranks that draw only their own rows all get the first rows' noise;
* a conditioning tensor of another batch size, which stock cycles from row 0,
  or spreads over the batch when it is an image joined to the latent;
* whether the latent is empty. Stock leaves an all-zero latent as it is and
  brings any other into the model's space, with one answer for all rows, so a
  rank whose own rows are zero beside an encoded one must still convert them;
* a mask with no batch axis, which stock repeats over the rows;
* the area of a conditioning mask set to its bounds, which spans every row.
"""
from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import torch


class _WholeBatchDraws:
    """``torch`` as the ComfyUI modules that draw noise see it while a dp rank samples.

    ``randn`` and ``randn_like`` draw the rows of every rank and return this
    rank's rows. Every other name is torch's own.
    """

    def __init__(self, dp_rank: int, dp_world: int) -> None:
        self._dp_rank, self._dp_world = dp_rank, dp_world

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    def whole(self, x: torch.Tensor) -> torch.Tensor:
        """A full batch laid out in memory as one GPU's: this rank's rows, once per rank.

        randn_like fills a tensor along its memory, so the order of the axes
        there decides which value gets which number. torch.cat keeps only the
        orders torch has a name for; the strides give the others. The batch axis
        is outermost in a full batch, and its stride in a batch of one means
        nothing.
        """
        order = [0, *sorted(range(1, x.ndim), key=x.stride, reverse=True)]
        back = sorted(range(x.ndim), key=order.__getitem__)
        return torch.cat([x.permute(order)] * self._dp_world).permute(back)

    def rows(self, whole: torch.Tensor) -> torch.Tensor:
        count = whole.shape[0] // self._dp_world
        return whole.narrow(0, self._dp_rank * count, count)

    def noise(self, whole: torch.Tensor) -> torch.Tensor:
        rows = self.rows(whole)
        # sample_lcm clips its noise at a multiple of noise.std(), which on one
        # GPU is the deviation of the full batch.
        vars(rows)["std"] = whole.std
        return rows

    def randn(self, size: Sequence[int], **options: Any) -> torch.Tensor:
        return self.noise(torch.randn((size[0] * self._dp_world, *size[1:]), **options))

    def randn_like(self, x: torch.Tensor, **options: Any) -> torch.Tensor:
        return self.noise(torch.randn_like(self.whole(x), **options))

    def comfy_that_upscales_whole(self, comfy: Any) -> Any:
        """``comfy`` as LCM Upscale sees it: ``common_upscale`` upscales the full batch.

        ComfyUI's bislerp returns one row in another memory order than several,
        and LCM Upscale draws its next noise in that order.
        """
        def common_upscale(samples: torch.Tensor, *args: Any, **options: Any) -> torch.Tensor:
            return self.rows(comfy.utils.common_upscale(self.whole(samples), *args, **options))

        utils = SimpleNamespace(**{**vars(comfy.utils), "common_upscale": common_upscale})
        return SimpleNamespace(**{**vars(comfy), "utils": utils})


class _WholeLatentCount(_WholeBatchDraws):
    """The same for the modules that ask whether the latent is empty before they convert it.

    That is the only question they put to ``count_nonzero`` while sampling
    (``CFGGuider.inner_sample`` and ``Guider_DualModel.inner_sample``).
    """

    def __init__(self, dp_rank: int, dp_world: int, latent: torch.Tensor) -> None:
        super().__init__(dp_rank, dp_world)
        self._latent = latent

    def count_nonzero(self, _rows: torch.Tensor) -> torch.Tensor:
        return torch.count_nonzero(self._latent)


def _extra_node_modules(file_name: str) -> list[Any]:
    """Each loaded copy of one of ComfyUI's ``comfy_extras`` files.

    ComfyUI's loader names an extra node's module by its file path without the
    suffix, and an import by package name makes a second copy. A sampler object
    runs the copy it was built from. A Worker may have loaded neither.
    """
    return [module for name, module in list(sys.modules.items())
            if name.replace("/", ".").endswith(f"comfy_extras.{file_name}")
            and getattr(module, "torch", None) is torch]


@contextmanager
def whole_batch_answers(dp_rank: int, dp_world: int, latent: torch.Tensor) -> Iterator[None]:
    """Let stock sample this rank's rows as rows of the full batch, whose latent this is.

    A stock sampling call draws noise in four modules: ``comfy.k_diffusion.sampling``
    (``default_noise_sampler``, the s_churn samplers and the Brownian tree),
    ``comfy.samplers`` (the noise ddim keeps outside a mask),
    ``comfy.model_base`` (the noise the Hunyuan refiner and super resolution
    models add to their input image) and ``comfy_extras.nodes_advanced_samplers``
    (LCM Upscale). The names are replaced inside those modules, so a sampler
    from another package that calls ``default_noise_sampler`` or
    ``BrownianTreeNoiseSampler`` is covered too. One that draws its own noise is
    not (docs/MODELS.md, custom samplers).

    ``comfy.samplers`` and ``comfy_extras.nodes_custom_sampler`` (the guider of
    two models) also ask whether the latent is empty, which the full one answers.
    """
    if dp_world <= 1:
        yield
        return
    import comfy.k_diffusion.sampling as k_sampling
    import comfy.model_base
    import comfy.samplers

    draws = _WholeBatchDraws(dp_rank, dp_world)
    counts = _WholeLatentCount(dp_rank, dp_world, latent)
    stock_tree: Any = k_sampling.BatchedBrownianTree

    class WholeBatchTree(stock_tree):
        def __init__(self, x, *args, **kwargs):
            super().__init__(draws.whole(x), *args, **kwargs)

        def __call__(self, *args):
            return draws.noise(super().__call__(*args))

    advanced = _extra_node_modules("nodes_advanced_samplers")
    replaced: list[tuple[Any, str, Any]] = [
        (k_sampling, "BatchedBrownianTree", WholeBatchTree),
        *((module, "torch", draws) for module in (k_sampling, comfy.model_base, *advanced)),
        *((module, "torch", counts)
          for module in (comfy.samplers, *_extra_node_modules("nodes_custom_sampler"))),
        *((module, "comfy", draws.comfy_that_upscales_whole(module.comfy)) for module in advanced),
    ]
    stock = [(module, name, getattr(module, name)) for module, name, _ in replaced]
    for module, name, value in replaced:
        setattr(module, name, value)
    try:
        yield
    finally:
        for module, name, value in stock:
            setattr(module, name, value)


def tensor_rows(
    value: torch.Tensor, latent_batch: int, path: str, dp_rank: int, dp_world: int
) -> torch.Tensor:
    """Slice one batch-leading conditioning tensor for this DP rank.

    Stock ``CONDRegular.process_cond`` cycles or truncates any leading batch
    with ``repeat_to_batch_size``. Materialize that global batch before taking
    this rank's slice; repeating only after the split would restart the cycle at
    row zero on every DP rank and misalign prompts with latents.
    """
    if dp_world <= 1 or value.ndim == 0:
        return value
    if latent_batch % dp_world:
        raise RuntimeError(
            f"dp{dp_world} needs latent batch size divisible by {dp_world} (got {latent_batch})"
        )
    leading = int(value.shape[0])
    if leading == 1:
        return value
    if leading == 0:
        raise RuntimeError(
            f"dp{dp_world} cannot align empty conditioning tensor {path}"
        )
    if leading != latent_batch:
        import comfy.utils

        value = comfy.utils.repeat_to_batch_size(value, latent_batch)
    local_batch = latent_batch // dp_world
    return value.narrow(0, dp_rank * local_batch, local_batch)


def is_clip_vision_output(value: object) -> bool:
    """Whether this is ComfyUI's CLIP vision output, a plain object whose
    tensors hold one row per encoded image."""
    module = sys.modules.get("comfy.clip_vision")
    return module is not None and isinstance(value, module.Output)


def noise_mask_has_no_batch(mask: torch.Tensor, latent_ndim: int) -> bool:
    """Whether stock reads a latent noise mask as one mask for every row.

    ``comfy.utils.reshape_mask`` takes a mask under five axes on a video latent
    as the frames of one mask, and an [H, W] mask on an image latent as one row.
    """
    return mask.ndim < 5 if latent_ndim == 5 else mask.ndim == 2


def settle_entry(entry: Any, latent_shape: Sequence[int]) -> tuple[Any, frozenset[str]]:
    """Fix what stock reads from all rows of one conditioning entry before the cut.

    Returns the entry and the keys that must stay whole.

    An image joined to the latent, and its mask, is spread over the batch with
    ``resize_to_batch_size`` where every other tensor is cycled: two images over
    four latents are used 0, 0, 1, 1.

    Stock gives a ``mask`` with as many axes as the latent has after batch and
    channel a batch axis of one (``resolve_areas_and_cond_masks_multidim``), so
    [T, H, W] on a video latent of T frames is one mask over time. With another
    frame count that reading fails in stock; the rows are cut, one mask per
    latent. A mask set to its bounds gets the area stock takes over all its rows.
    """
    extras = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
    for key in ("concat_latent_image", "concat_mask"):
        value = extras.get(key)
        if torch.is_tensor(value) and value.ndim and value.shape[0] not in (0, 1, latent_shape[0]):
            import comfy.utils

            extras = {**extras, key: comfy.utils.resize_to_batch_size(value, latent_shape[0])}
            entry = [entry[0], extras, *entry[2:]]
    mask = extras.get("mask")
    if not torch.is_tensor(mask):
        return entry, frozenset()
    axes = latent_shape[2:]
    if mask.ndim == len(axes) and (mask.ndim < 3 or mask.shape[0] == axes[0]):
        return entry, frozenset({"mask"})
    if extras.get("set_area_to_bounds") and mask.shape[0] > 1:
        import comfy.samplers

        resolved = [{"mask": mask, "set_area_to_bounds": True}]
        comfy.samplers.resolve_areas_and_cond_masks_multidim(resolved, axes, mask.device)
        extras = {**extras, "area": resolved[0]["area"], "set_area_to_bounds": False}
        entry = [entry[0], extras, *entry[2:]]
    return entry, frozenset()
