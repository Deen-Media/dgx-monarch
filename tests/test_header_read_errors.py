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


@pytest.mark.parametrize("header", ['{"__metadata__":{"a":%s}}', '{"w":%s}', "%s"])
def test_a_header_nested_too_deep_refuses_with_the_files_name(tmp_path, header):
    path = tmp_path / "deep.safetensors"
    raw = (header % ("[" * 200_000 + "]" * 200_000)).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    with pytest.raises(SafetensorsHeaderError, match=r"deep.safetensors: could not parse"):
        read_safetensors_header(path)


def test_a_layer_record_nested_too_deep_gives_no_format(tmp_path, monkeypatch):
    from dgx_monarch.adapters import layer_records

    record = b"[" * 2000 + b"]" * 2000
    header = json.dumps({"a.comfy_quant": {
        "dtype": "U8", "shape": [len(record)], "data_offsets": [0, len(record)]}}).encode()
    path = tmp_path / "record.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + record)

    def too_deep(raw):
        raise RecursionError("maximum recursion depth exceeded")  # where a record's depth passes depends on Python

    monkeypatch.setattr(layer_records.json, "loads", lambda raw, **kw: too_deep(raw) if raw == record else (
        json.JSONDecoder(**kw).decode(raw.decode())))
    assert layer_records.sniff_layer_formats(path) is None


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
