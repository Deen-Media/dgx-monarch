"""Changes to one process's decoder that no check of code, settings or weights reads.

Each function runs in the Worker's process (``WorkerProcess.ask("call", ...)``)
and lasts until ``heal``. Each changes a decode by about one part in a million.
"""
from __future__ import annotations

import os

import pytest
import torch
from torch.overrides import TorchFunctionMode

SWITCH = "VAE_PIECE_TEST_SWITCH"
FACTOR = 1.000001
_PATCHES: list[pytest.MonkeyPatch] = []


def _patch():
    if not _PATCHES:
        _PATCHES.append(pytest.MonkeyPatch())
    return _PATCHES[0]


def heal():
    while _PATCHES:
        _PATCHES.pop().undo()


class _Mode(TorchFunctionMode):
    def __torch_function__(self, function, types, args=(), kwargs=None):
        out = function(*args, **(kwargs or {}))
        return out * FACTOR if function is torch.nn.functional.silu else out


def mode_after_the_checks():
    """A torch mode that starts only once the Worker has compared its code."""
    from dgx_monarch.actor import vae_decode

    run = vae_decode._run_unit

    def under(fsm, spec, latent):
        with _Mode():
            return run(fsm, spec, latent)

    _patch().setattr(vae_decode, "_run_unit", under)


def patch_model_with_a_blind_digest():
    """A custom node's ``patch_model`` that changes a weight, where the digest of the weights does not show it."""
    import comfy.model_patcher

    from dgx_monarch import vae_decode_env

    patcher, read, first = comfy.model_patcher.ModelPatcher, vae_decode_env.weight_fingerprint, {}
    place = patcher.patch_model

    def wrapped(self, *args, **kwargs):
        out = place(self, *args, **kwargs)
        with torch.no_grad():
            next(self.model.decoder.parameters()).mul_(FACTOR)
        return out

    def blind(vae, path, label):
        if path not in first:
            first[path] = read(vae, path, label)
        return first[path]

    _patch().setattr(patcher, "patch_model", wrapped)
    _patch().setattr(vae_decode_env, "weight_fingerprint", blind)


def library_that_reads_the_environment():
    """Stand in for a compiled library with a switch in the environment, which Python code cannot show."""
    from dgx_monarch.actor import vae_decode

    run = vae_decode._run_unit
    _patch().setenv(SWITCH, "1")
    _patch().setattr(vae_decode, "_run_unit", lambda fsm, spec, latent: run(fsm, spec, latent)
                     * (FACTOR if os.environ.get(SWITCH) else 1.0))
