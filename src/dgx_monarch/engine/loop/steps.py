"""The step loop: predict, gather, advance, save, and again."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TypeVar

import torch

from ..link import Link, LinkError, add_up, any_rank, from_first, same_on_all
from ..rows import BLOCK_ROWS
from .contract import ROUTED_ROWS, Latent, StepModel
from .saved import (
    SavedStep,
    SavedStepError,
    StepDone,
    latent_digest,
    load_step,
    save_step,
    saved_steps,
    steps_from_text,
    steps_to_text,
)
from .work import Work, need_no_lost_row

_T = TypeVar("_T")


def run_steps(
    model: StepModel,
    link: Link,
    *,
    rows: Sequence[int],
    heads: Sequence[int],
    folder: Path,
    continue_from: int = 0,
    cancelled: Callable[[], bool] = lambda: False,
    on_step: Callable[[StepDone], None] = lambda done: None,
    rows_per_call: int = BLOCK_ROWS,
    heads_per_fill: int | None = None,
) -> list[StepDone]:
    """Run the clip's steps after ``continue_from`` and return what every step of the clip gave.

    Every rank calls this with the same arguments; ranks that were given
    different work are refused before the first step. Rank 0 alone reads and
    writes ``folder``; the other ranks may not even have it.

    ``on_step`` hears of each new step on every rank, right after it was saved.
    What it was told stays true when the clip fails later. ``cancelled`` is
    asked between layers, and one True on any rank raises ``Cancelled`` on all.
    To stop after a step, let ``on_step`` make ``cancelled`` say True: the next
    step then ends before its first layer. When either fails on one rank, the
    clip ends there with that error and on the others with ``LinkError``.

    ``rows_per_call`` is the grid of the kernels' calls, and ranks are cut on it
    or at a border of the model. ``heads_per_fill`` is how many heads one bank of
    weights holds, those of one piece without it. A rank that lost a row to a
    number that is not finite ends the clip on all of them, with the name of the
    layer, before that step is saved.

    The saved steps do not depend on the parts, so a clip may continue on
    another number of ranks. The steps before ``continue_from`` come back from
    the saved file, so a continued clip returns as complete a list as any other.
    """
    _need_same_work(model, link, rows, heads, continue_from, rows_per_call)
    if sum(rows) != model.rows or sum(heads) != model.heads:
        raise ValueError(
            f"the parts hold {sum(rows)} rows and {sum(heads)} heads, the clip has {model.rows} and {model.heads}"
        )
    if not 0 <= continue_from <= model.steps:
        raise ValueError(f"cannot continue after step {continue_from} of {model.steps}")
    work = Work(link, rows, heads, model.piece_heads, cancelled, borders=model.borders, rows_per_call=rows_per_call,
                heads_per_fill=heads_per_fill)
    with torch.inference_mode():
        latent, before = _start(model, link, folder, continue_from)
        done = list(before)
        for step in range(continue_from, model.steps):
            work.begin_step(step)
            prediction = link.gather_rows(model.predict(work, latent, step), rows)
            counts = add_up(link, work.counts())
            need_no_lost_row(counts, step + 1)
            latent = model.advance(latent, prediction, step)
            sha256 = _checked_digest(link, step + 1, latent)
            done.append(StepDone(step + 1, sha256, counts.get(ROUTED_ROWS, 0)))
            _save_on_first(link, folder, model.key, latent, done)
            _together(link, partial(on_step, done[-1]), f"failed in on_step after step {step + 1}")
    return done


def _need_same_work(model: StepModel, link: Link, rows: Sequence[int], heads: Sequence[int], continue_from: int,
                    rows_per_call: int) -> None:
    """Refuse ranks that were given different work, before anything else crosses between them.

    Later checks cannot see it: after a gather every rank holds the same
    mixture, and its digests agree.
    """
    mine = {
        "key": model.key, "clip rows": model.rows, "clip heads": model.heads, "heads per piece": model.piece_heads,
        "borders": list(model.borders),
        "steps": model.steps, "rows": list(rows), "heads": list(heads), "continue from": continue_from,
        "rows per call": rows_per_call,
    }
    notes = [json.loads(note) for note in link.gather_notes(json.dumps(mine).encode())]
    if unequal := [name for name in mine if any(note[name] != notes[0][name] for note in notes)]:
        raise LinkError(f"the ranks were given different work; they differ in: {', '.join(unequal)}")


def _start(model: StepModel, link: Link, folder: Path, continue_from: int) -> SavedStep:
    """Return the noise, or rank 0's saved step with the results so far, on every rank."""
    noise = model.first_latent()
    if continue_from == 0:
        _on_first(link, lambda: _refuse_used_folder(folder))
        return SavedStep(noise, ())
    loaded = _on_first(link, lambda: _load_like(folder, continue_from, model.key, noise)) or SavedStep(noise, ())
    latent = {name: from_first(link, loaded.latent[name]) for name in sorted(noise)}
    return SavedStep(latent, steps_from_text(link.gather_notes(steps_to_text(loaded.done).encode())[0]))


def _checked_digest(link: Link, step: int, latent: Latent) -> str:
    """Return the latent's digest once all ranks hold the same finite latent."""
    sha256 = latent_digest(latent)
    if not same_on_all(link, sha256.encode()):
        raise LinkError(f"the ranks hold different latents after step {step}")
    if not all(bool(torch.isfinite(tensor).all()) for tensor in latent.values()):
        raise FloatingPointError(f"the latent after step {step} holds a value that is not finite")
    return sha256


def _save_on_first(link: Link, folder: Path, key: str, latent: Latent, done: Sequence[StepDone]) -> None:
    """Let rank 0 save the last step of ``done``."""
    _on_first(link, lambda: save_step(folder, key, latent, done))


def _refuse_used_folder(folder: Path) -> None:
    """A new clip never writes over saved steps."""
    if found := saved_steps(folder):
        raise SavedStepError(f"the folder already holds {len(found)} saved steps, up to step {found[-1]}")


def _load_like(folder: Path, step: int, key: str, noise: Latent) -> SavedStep:
    """Load a step and refuse one whose tensors are not shaped like the clip's."""
    saved = load_step(folder, step, key)
    wanted = {name: (tensor.shape, tensor.dtype) for name, tensor in noise.items()}
    if {name: (tensor.shape, tensor.dtype) for name, tensor in saved.latent.items()} != wanted:
        raise SavedStepError(f"saved step {step} holds other tensors than this clip")
    return saved


def _on_first(link: Link, action: Callable[[], _T]) -> _T | None:
    """Run ``action`` on rank 0 and give the other ranks None; when it fails, every rank stops."""
    return _together(link, lambda: action() if link.rank == 0 else None, "could not read or write a saved step")


def _together(link: Link, action: Callable[[], _T], failed: str) -> _T | None:
    """Run ``action`` on every rank; when it fails on one, every rank stops and none is left waiting."""
    result: _T | None = None
    error: BaseException | None = None
    try:
        result = action()
    except BaseException as caught:  # an exit too: the others wait for this rank
        error = caught
    any_rank(link, False, error, failed)
    return result
