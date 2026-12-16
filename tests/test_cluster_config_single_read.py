"""The attach reads cluster.toml once; its settings and its digest come from those bytes.

Every read of the file below the caller's seam is scripted here: the first
returns A, the second B, every later one A. A driver that read the file once
to hash it and again to parse it would see A, then B, then A, take the file
for unchanged, and stamp B's settings with A's digest, so a later attach would
reuse a fleet built from settings the file no longer holds.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import io
import pathlib

import pytest

from dgx_monarch import config, mesh_runtime

A = b'[cluster]\n\n[[hosts]]\nname = "a"\naddress = "tcp://192.0.2.1:26600"\ngpus = 1\n'
B = b'[cluster]\n\n[[hosts]]\nname = "b"\naddress = "tcp://192.0.2.2:26601"\ngpus = 1\n'

# The driver's own loader and digest, and stand-ins that call them, as tests do.
SEAMS = {
    "driver": (config.load_cluster_config, mesh_runtime.config_fingerprint),
    "stand_in": (lambda path, **kw: config.load_cluster_config(path, **kw),
                 lambda path, **kw: mesh_runtime.config_fingerprint(path, **kw)),
}


def _a_then_b_then_a(monkeypatch, cfg):
    reads: list[bytes] = []

    def serve() -> bytes:
        body = B if len(reads) == 1 else A
        reads.append(body)
        return body

    real_read_bytes, real_open = pathlib.Path.read_bytes, open

    def read_bytes(self):
        return serve() if pathlib.Path(self) == cfg else real_read_bytes(self)

    def scripted_open(path, mode="r", *args, **kwargs):
        if pathlib.Path(path) == cfg and "b" in mode:
            return io.BytesIO(serve())
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)
    monkeypatch.setattr(mesh_runtime, "open", scripted_open, raising=False)
    return reads


@pytest.mark.parametrize("seams", sorted(SEAMS))
def test_an_a_b_a_edit_cannot_stamp_the_settings_with_other_bytes_digest(tmp_path, monkeypatch, seams):
    cfg = tmp_path / "cluster.toml"
    cfg.write_bytes(A)
    reads = _a_then_b_then_a(monkeypatch, cfg)
    load, fingerprint = SEAMS[seams]

    loaded, digest = mesh_runtime.pinned_cluster_config(cfg, load, fingerprint, RuntimeError)

    parsed_from = A if loaded.hosts[0].name == "a" else B
    assert digest == hashlib.sha256(parsed_from).hexdigest(), (
        f"settings parsed from host {loaded.hosts[0].name!r} carry the digest of other bytes; reads={len(reads)}")
    assert reads == [A]


def test_a_file_that_cannot_be_read_is_refused_naming_it(tmp_path):
    missing = tmp_path / "cluster.toml"
    with pytest.raises(RuntimeError, match=r"cluster\.toml could not be read"):
        mesh_runtime.pinned_cluster_config(
            missing, config.load_cluster_config, mesh_runtime.config_fingerprint, RuntimeError)


def test_the_pin_takes_one_path_for_every_loader():
    """No branch picks out the driver's own loader or digest: test stand-ins run what the driver runs."""
    tree = ast.parse(inspect.getsource(mesh_runtime.pinned_cluster_config))
    compared = [node for node in ast.walk(tree) if isinstance(node, ast.Compare)
                and any(isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for op in node.ops)]
    assert compared == []
