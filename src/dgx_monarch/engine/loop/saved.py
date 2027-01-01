"""Saved steps: one file per finished step, with its latent and what every step so far gave."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save

from .contract import Latent

_NAME = re.compile(r"step-(\d{4,})\.safetensors")


class SavedStepError(RuntimeError):
    """A saved step is missing, damaged, or belongs to another clip."""


class OtherClipError(SavedStepError):
    """A saved step is whole, and it belongs to another clip."""


class StepDone(NamedTuple):
    """One finished step, counted from 1."""

    step: int
    sha256: str
    routed_rows: int  # expert rows on all ranks, counted while running


class SavedStep(NamedTuple):
    """A finished step read back: its latent, and what each step up to it gave."""

    latent: Latent
    done: tuple[StepDone, ...]


def latent_digest(latent: Mapping[str, torch.Tensor]) -> str:
    """Return the SHA-256 of a latent: names, dtypes, shapes and bytes, in name order.

    It covers the content and not the file, whose header may order its fields differently.
    """
    digest = hashlib.sha256()
    for name in sorted(latent):
        tensor = latent[name].detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode() + b"\n")
        if tensor.numel():
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def step_path(folder: Path, step: int) -> Path:
    """Return the file of a finished step, counted from 1."""
    return folder / f"step-{step:04d}.safetensors"


def saved_steps(folder: Path) -> list[int]:
    """Return the finished steps in ``folder``, lowest first."""
    if not folder.is_dir():
        return []
    return sorted(int(match[1]) for path in folder.iterdir() if (match := _NAME.fullmatch(path.name)))


def steps_to_text(done: Sequence[StepDone]) -> str:
    """Write finished steps as JSON, for a file or for the other ranks."""
    return json.dumps(done)


def steps_from_text(text: str | bytes) -> tuple[StepDone, ...]:
    """Read what ``steps_to_text`` wrote."""
    return tuple(StepDone(int(step), str(sha256), int(routed)) for step, sha256, routed in json.loads(text))


def _facts_digest(key: str, done: str) -> str:
    """Return the digest of what a file says besides its latent, so that no changed letter in it goes unseen."""
    return hashlib.sha256(f"{key}\n{done}".encode()).hexdigest()


def save_step(folder: Path, key: str, latent: Latent, done: Sequence[StepDone]) -> None:
    """Write the last step of ``done`` with its latent.

    Each file holds the results of every step so far, so a clip that is
    continued still has its whole record. The file gets its name only once it
    is complete on the disk: a crash leaves the step before it and never half a file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in latent.items()}
    said = steps_to_text(done)
    data = save(tensors, metadata={"key": key, "done": said, "facts": _facts_digest(key, said)})
    path = step_path(folder, done[-1].step)
    unfinished = path.with_suffix(".part")
    with open(unfinished, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(unfinished, path)
    entry = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(entry)
    finally:
        os.close(entry)


def load_step(folder: Path, step: int, key: str) -> SavedStep:
    """Read a finished step back; refuse any changed byte, and with ``OtherClipError`` the file of another clip."""
    path = step_path(folder, step)
    try:
        with safe_open(path, framework="pt") as file:
            facts = file.metadata() or {}
            latent = {name: file.get_tensor(name) for name in file.keys()}
        done = steps_from_text(facts.get("done", "[]"))
    except (OSError, SafetensorError, ValueError, TypeError) as error:
        raise SavedStepError(f"saved step {step} cannot be read: {error}") from error
    if facts.get("facts") != _facts_digest(facts.get("key", ""), facts.get("done", "[]")):
        raise SavedStepError(f"what saved step {step} says about its clip does not match its digest")
    if facts.get("key") != key:
        raise OtherClipError(f"saved step {step} belongs to another clip")
    if [row.step for row in done] != list(range(1, step + 1)):
        raise SavedStepError(f"the file of saved step {step} belongs to another step")
    if done[-1].sha256 != latent_digest(latent):
        raise SavedStepError(f"saved step {step} does not match its digest")
    return SavedStep(latent, done)
