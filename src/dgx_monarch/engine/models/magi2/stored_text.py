"""Finished text features of one prompt from a file, in the place of the text model.

Such a file holds the features of one prompt for several readings of the open
points O31, O32 and O34. Each tensor is named by the reading that it belongs to,
and the file by the digest of the prompt. Both are checked, so the features of
another prompt never reach a clip.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from .choices import Around
from .sheet import Magi2Sheet


def features_name(around: Around) -> str:
    """Return the name of the tensor for these choices: the form of the prompt, and how many closing rows are kept."""
    name = f"{around.prompt_form} | {around.closing_rows:g}"
    return name if around.split_characters == "on" else f"{name} | split off"


def read_features(file: Path, prompt: str, sheet: Magi2Sheet, around: Around) -> torch.Tensor:
    """Return [text rows, text channels] in FP32, or raise ValueError with what is wrong and what to do."""
    name = features_name(around)
    try:
        with safe_open(file, framework="pt") as stored:
            facts = json.loads((stored.metadata() or {}).get("record", "{}"))
            found = stored.get_tensor(name) if name in stored.keys() else None
    except (OSError, SafetensorError, ValueError) as error:
        raise ValueError(f"the text features in {file.name} cannot be read: {error}") from error
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    made_for = facts.get("caption_sha256") if isinstance(facts, dict) else None
    if made_for != digest:
        raise ValueError(f"{file.name} was made for the prompt with the digest {str(made_for)[:12]}, and the prompt of "
                         f"this job has {digest[:12]}. Give the text of the job letter for letter, or make the "
                         "features again")
    if found is None:
        raise ValueError(f"{file.name} has no features named '{name}', which the choices of this clip ask for. "
                         "Make them with the same choices")
    if found.dtype != torch.float32 or found.dim() != 2 or not len(found) or found.shape[1] != sheet.text_channels:
        raise ValueError(f"the features in {file.name} are {found.dtype} {tuple(found.shape)}, and the network takes "
                         f"FP32 [rows, {sheet.text_channels}]")
    return found
