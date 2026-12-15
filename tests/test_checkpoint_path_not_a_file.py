"""A checkpoint path that is not a regular file never blocks the driver.

A plain read-only open of a FIFO waits until some process opens it for
writing, so a FIFO left at a checkpoint's path would hang the driver at the
header sniff, the upstream gate's own read or the layer-record reader. Each
opens without blocking and refuses anything ``fstat`` does not call a regular
file, as it refuses any other file it cannot read. Each read runs in a thread
here; a read that blocks is released by opening the FIFO's write end, so a
failure cannot hang the run.
"""
from __future__ import annotations

import os
import threading

import pytest

from dgx_monarch import safetensors_header, upstream_gate
from dgx_monarch.adapters import detect, layer_records


def _bounded(read, path, seconds=5.0):
    """``read(path)``'s outcome, or a failure naming the read that blocked."""
    outcome: dict = {}

    def run():
        try:
            outcome["value"] = read(path)
        except BaseException as exc:  # the outcome is the test's subject
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        writer = os.open(path, os.O_WRONLY | os.O_NONBLOCK)  # releases the blocked open
        os.close(writer)
        thread.join(seconds)
        pytest.fail(f"{getattr(read, '__name__', read)} blocked on a FIFO at the checkpoint path")
    return outcome


@pytest.fixture
def fifo(tmp_path):
    path = tmp_path / "model.safetensors"
    os.mkfifo(path)
    return path


def test_the_header_reader_refuses_a_fifo_typed_and_at_once(fifo):
    outcome = _bounded(safetensors_header.read_safetensors_header, fifo)
    assert isinstance(outcome.get("error"), safetensors_header.SafetensorsHeaderError)
    assert "not a regular file" in str(outcome["error"])


def test_the_family_sniff_refuses_a_fifo_as_an_unreadable_checkpoint(fifo):
    outcome = _bounded(detect.sniff_checkpoint, fifo)
    assert isinstance(outcome.get("error"), detect.CheckpointSniffError)


def test_the_layer_record_reader_reads_nothing_from_a_fifo(fifo):
    assert _bounded(layer_records.sniff_layer_formats, fifo) == {"value": None}


def test_the_upstream_gates_own_read_takes_a_fifo_as_a_file_no_reader_opens(fifo):
    assert _bounded(upstream_gate._lenient_header, fifo) == {"value": None}


def test_the_gate_fingerprint_reads_a_fifo_as_unreadable(fifo):
    from dgx_monarch.gate_artifacts import artifact_signature

    assert _bounded(artifact_signature, str(fifo)) == {"value": "unreadable"}


def test_the_render_memory_price_raises_on_a_fifo_rather_than_wait(fifo):
    from dgx_monarch.render_memory_price import _meta_state_dict

    assert isinstance(_bounded(_meta_state_dict, str(fifo)).get("error"), OSError)


def test_a_directory_is_no_checkpoint_either(tmp_path):
    folder = tmp_path / "folder.safetensors"
    folder.mkdir()
    with pytest.raises(safetensors_header.SafetensorsHeaderError):
        safetensors_header.read_safetensors_header(folder)
    assert layer_records.sniff_layer_formats(folder) is None
    assert upstream_gate._lenient_header(str(folder)) is None
