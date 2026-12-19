"""A checkpoint the header reader cannot read refuses as the header gate, not
as a raw system error.

Every caller of ``read_safetensors_header`` takes ``SafetensorsHeaderError``
as the file's answer; an ``OSError`` from the stat or a read of an opened
file passed through as itself.
"""

from __future__ import annotations

import errno
import json
import os
import struct

import pytest

from dgx_monarch.refusal import parse_refusal_tag
from dgx_monarch.safetensors_header import SafetensorsHeaderError, read_safetensors_header


def _checkpoint(path) -> None:
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)


def test_a_sound_file_still_reads(tmp_path):
    path = tmp_path / "sound.safetensors"
    _checkpoint(path)
    assert set(read_safetensors_header(path).tensors) == {"w"}


def test_a_directory_at_the_path_refuses_as_the_header_gate(tmp_path):
    with pytest.raises(SafetensorsHeaderError):
        read_safetensors_header(tmp_path)


def test_a_read_error_on_a_regular_file_refuses_as_the_header_gate(tmp_path, monkeypatch):
    path = tmp_path / "failing.safetensors"
    _checkpoint(path)

    def fail(fd, length, offset):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(os, "pread", fail)
    with pytest.raises(SafetensorsHeaderError) as excinfo:
        read_safetensors_header(path)
    text = str(excinfo.value)
    assert "failing.safetensors: cannot read checkpoint" in text
    tag = parse_refusal_tag(text)
    assert tag is not None and tag.refusal_class.value == "P"
