"""Refuse start noise that has another number of rows than its latent, under data parallelism.

ComfyUI draws one row of start noise for each entry of a latent's ``batch_index``
list (``comfy.sample.prepare_noise``), and a node that changes the number of latents
can hand the old list on. On one GPU, two entries or more that do not fit then stop the
render, and one entry is stretched over every latent of a flow model and stops any other,
such as CogVideoX. Shared out over data-parallel groups, a wrong number of rows could fit
a rank's own latents and render without a word, so both places that know the rows refuse,
class P:

* the driver, from the list, in ``render_validation.validate_render_topology``: before
  the first-use check with its setup and load, and again as the render is sent. Only a
  render that draws its noise from the list is asked;
* the Workers, from the noise itself, as they share it out
  (``actor/sampling.split_noise_for_dp``). That is the only answer for a NOISE input
  that brings rows of its own, such as ComfyUI's VOIDWarpedNoiseSource.

Two samplings start from the latent and leave the noise out: ``img_to_img_flow``, which is
Wan FlowRVS's own, and ``img_to_img_velocity``. One GPU renders any list there, and so
would most data-parallel renders. They are refused all the same, because the sampling alone
does not say that a render is right: ComfyUI also spreads the images joined to a latent by
the noise's number of rows (``BaseModel.concat_cond`` and several models' ``extra_conds``),
so with several images the ranks would pair them differently from one GPU. FlowRVS is meant
to run without added noise, and then nothing is refused.

A render that runs no step is refused too, as the same graph is once that stage runs one: a
KSampler at denoise 0, whose latent one GPU returns with any list, and, by the driver alone,
Sampler Custom with the one sigma 0.0, where one GPU still lays the noise on and so stops or
stretches it as above. The remedy named lets both through. Sampler Custom's empty schedule is
not asked: the driver hands its latent back first (``nodes/empty_schedule.py``).
"""
from __future__ import annotations

from collections.abc import Mapping, Sized
from typing import Any, cast

from .refusal import RefusalClass, refusal

TROUBLESHOOTING = 16
# The class of ComfyUI's RandomNoise output, its only NOISE that draws from the list.
_DRAWS_FROM_THE_LIST = "Noise_RandomNoise"


def listed_rows(latent: Mapping[str, Any]) -> int | None:
    """How many rows of noise the latent's ``batch_index`` list asks for; None without a list."""
    listed = latent.get("batch_index")
    return None if listed is None else len(cast(Sized, listed))


def draws_from_the_list(request: Mapping[str, Any]) -> bool:
    """Whether ComfyUI draws this request's start noise from the latent's list."""
    noise = request.get("noise_object")
    if noise is not None:
        return type(noise).__name__ == _DRAWS_FROM_THE_LIST
    return bool(request.get("add_noise", True)) and (request.get("advanced") or {}).get("add_noise") is not False


def refuse(dp: int, rows: int, latents: int, *, listed: bool) -> None:
    """Raise the refusal of ``rows`` rows of start noise for ``latents`` latents."""
    from .adapters.base import UnsupportedModelError

    one_gpu = ("a topology that keeps the whole batch on every GPU, such as uly2 on two, which renders it "
               "as one GPU does, for a model that ComfyUI itself renders so")
    if listed:
        cause = (": the latent still carries the batch_index list it had before another node changed its "
                 "number of rows")
        remedy = ("ComfyUI's Latent Batch Seed Behavior node on the latent, right before the sampler: "
                  '"random" drops the list and gives each latent a noise of its own, and "fixed" gives every '
                  "latent the noise of the list's first entry")
        remedy += f". Or use {one_gpu}" if rows == 1 else ""
    else:
        cause = " from the NOISE input"
        remedy = "a NOISE input with one row for each latent" + (f", or {one_gpu}" if rows == 1 else "")
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"dp{dp} needs one row of start noise for each latent in the batch and got {rows} for {latents}"
        f"{cause}. Use {remedy}.",
        troubleshooting=TROUBLESHOOTING,
    ))


def refuse_list(request: Mapping[str, Any], batch_index: object, latents: int, dp: int) -> None:
    """The driver's refusal, from the list alone, for a render that draws its noise from it."""
    rows = listed_rows({"batch_index": batch_index})
    if dp > 1 and rows is not None and rows != latents and draws_from_the_list(request):
        refuse(dp, rows, latents, listed=True)
