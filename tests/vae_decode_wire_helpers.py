"""Small decode proofs for tests that isolate a single part of the wire contract."""
from __future__ import annotations

from dgx_monarch import vae_decode_env, vae_decode_flags
from dgx_monarch.vae_decode_protocol import SCHEMA


def environment(**changes):
    return {**dict.fromkeys(vae_decode_env.COMPARED, "test"), "comfy": "a" * 12, "vae_class": "Fake",
            "kitchen": vae_decode_env.kitchen(), **vae_decode_flags.chosen(),
            "attention": {}, "flags": vae_decode_env.backend_flags(), **changes}


def evidence():
    return {"schema": SCHEMA, "context": "a" * 32, "census": {"tree": "a" * 64, "class Fake": "b" * 64},
            "env": environment(), "vae": {"folder": "vae", "name": "test.safetensors",
                                          "signature": "test", "dtype": "torch.float32", "weight_fingerprint": "d" * 32}}


def destination():
    return {"rank": 1, "world": 2, "context": "a" * 32}
