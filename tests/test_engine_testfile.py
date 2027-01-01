"""The test file maker: right checksums, never too little space left, and nothing left behind."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import pytest

from dgx_monarch.engine.weights import testfile as maker
from dgx_monarch.engine.weights.buffers import ALIGN, BufferMemoryError

BLOCK = 4 * ALIGN
PLENTY = 1 << 50


@pytest.fixture
def path(tmp_path):
    probe = tmp_path / "probe"
    try:
        os.close(os.open(probe, os.O_RDWR | os.O_CREAT | os.O_DIRECT))
    except OSError:
        pytest.skip("this file system has no direct writes")
    probe.unlink()
    return tmp_path / "random.bin"


def _make(path, blocks=9, **changes):
    settings = {"block": BLOCK, "keep": 0, "free": lambda folder: PLENTY, **changes}
    return maker.make(path, blocks * BLOCK, **settings)


def test_the_record_holds_the_checksum_of_every_block(path):
    record = _make(path)
    data = path.read_bytes()
    assert len(data) == record.nbytes == 9 * BLOCK
    assert record.checksums == tuple(zlib.crc32(data[i * BLOCK:(i + 1) * BLOCK]) for i in range(9))
    assert maker.read_record(path) == record
    assert maker.check(path) == 9
    assert len({data[i:i + ALIGN] for i in range(0, len(data), ALIGN)}) == 36
    assert sorted(name.name for name in path.parent.iterdir()) == ["random.bin", "random.bin.record.json"]


def test_the_size_is_rounded_up_to_whole_blocks(path):
    assert maker.make(path, 2 * BLOCK + 1, block=BLOCK, keep=0).nbytes == 3 * BLOCK == path.stat().st_size


def test_the_standard_file_holds_whole_layers_of_whole_blocks():
    layer = 6_480_199_680
    assert maker.DEFAULT_BYTES == 31 * layer
    assert layer % maker.DEFAULT_BLOCK == 0
    assert maker.KEEP_FREE == 150 * maker.GIB


def test_too_little_space_is_refused_before_anything_is_written(path):
    keep = 100 * BLOCK
    with pytest.raises(maker.TestFileError, match="GiB are missing"):
        _make(path, keep=keep, free=lambda folder: 109 * BLOCK - 1)
    assert list(path.parent.iterdir()) == []
    _make(path, keep=keep, free=lambda folder: 109 * BLOCK)


def test_a_drive_that_fills_up_meanwhile_ends_the_writing_and_removes_the_file(path, monkeypatch):
    monkeypatch.setattr(maker, "SPACE_CHECK_EVERY", 2)
    answers = iter([PLENTY, PLENTY, 5])
    with pytest.raises(maker.TestFileError, match="another program"):
        _make(path, keep=10, threads=1, free=lambda folder: next(answers, 5))
    assert list(path.parent.iterdir()) == []


def test_an_interruption_removes_what_was_written(path):
    def stop(count):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _make(path, progress=stop)
    assert list(path.parent.iterdir()) == []


def test_writers_without_memory_never_make_a_whole_file(path, monkeypatch):
    def nothing(nbytes, memory):
        assert memory == "system"  # a program without a GPU writes the file
        raise BufferMemoryError("no memory")

    monkeypatch.setattr(maker, "HostBuffer", nothing)
    with pytest.raises(BufferMemoryError, match="no memory"):
        _make(path, threads=2)
    assert list(path.parent.iterdir()) == []


def test_no_writer_outlives_a_thread_that_cannot_be_started(path, monkeypatch):
    """The file is closed after the error, and its number may belong to another file by then."""
    real, seen, late = threading.Thread.start, [], []

    def start(thread):
        if thread.name == "test-file-2":
            raise RuntimeError("can't start new thread")
        seen.append(thread)
        real(thread)

    def slow(count):
        time.sleep(0.1)

    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda name, **options: (
        late.extend(one for one in seen if one.is_alive()), unlink(name, **options))[1])
    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(RuntimeError, match="new thread"):
        _make(path, blocks=50, threads=4, progress=slow)
    assert len(seen) == 2 and late == []
    assert list(path.parent.iterdir()) == []


def test_a_damaged_block_is_found(path):
    _make(path)
    with open(path, "r+b") as file:
        file.seek(5 * BLOCK + 17)
        byte = file.read(1)
        file.seek(5 * BLOCK + 17)
        file.write(bytes([byte[0] ^ 1]))
    with pytest.raises(maker.TestFileError, match="block 5"):
        maker.check(path)
    assert maker.check(path, every=4) == 3  # blocks 0, 4 and 8


def test_nothing_is_written_over_and_only_our_own_file_is_removed(path):
    path.write_bytes(b"somebody's work")
    with pytest.raises(maker.TestFileError, match="already exists"):
        _make(path)
    with pytest.raises(maker.TestFileError, match="not taken for a test file"):
        maker.remove(path)
    assert path.read_bytes() == b"somebody's work"
    path.unlink()
    _make(path)
    assert maker.remove(path) == ["random.bin", "random.bin.record.json"]
    assert list(path.parent.iterdir()) == []


KILLED = """
import os, signal, sys
from pathlib import Path
from dgx_monarch.engine.weights import testfile
testfile.make(Path(sys.argv[1]), 9 * 16384, block=16384, keep=0, threads=1,
              progress=lambda count: os.kill(os.getpid(), signal.SIGKILL))
"""


def test_what_a_killed_run_left_can_be_removed(path):
    source = str(Path(maker.__file__).resolve().parents[3])
    done = subprocess.run([sys.executable, "-c", KILLED, str(path)], env={**os.environ, "PYTHONPATH": source},
                          timeout=120)
    assert done.returncode == -9
    assert sorted(name.name for name in path.parent.iterdir()) == ["random.bin.partial", "random.bin.record.json"]
    with pytest.raises(maker.TestFileError, match="already exists"):
        _make(path)
    with pytest.raises(maker.TestFileError, match="never finished"):
        maker.read_record(path)
    path.write_bytes(b"somebody's work")  # it came after the kill, so it is not ours
    assert maker.remove(path) == ["random.bin.partial", "random.bin.record.json"]
    assert path.read_bytes() == b"somebody's work"


@pytest.mark.parametrize("mark", (None, '{"mine": 1}', "no JSON"))
def test_a_partial_file_or_a_record_of_somebody_else_is_left_alone(path, mark):
    maker.partial_path(path).write_bytes(b"a download")
    if mark is not None:
        maker.record_path(path).write_text(mark)
    before = sorted(path.parent.iterdir())
    with pytest.raises(maker.TestFileError, match="not taken for a test file"):
        maker.remove(path)
    assert sorted(path.parent.iterdir()) == before


def test_a_foreign_partial_file_beside_a_whole_one_stays(path):
    _make(path)
    maker.partial_path(path).write_bytes(b"a download")
    assert maker.remove(path) == ["random.bin", "random.bin.record.json"]
    assert maker.partial_path(path).read_bytes() == b"a download"


def test_a_file_that_appears_while_ours_is_written_is_not_written_over(path):
    with pytest.raises(maker.TestFileError, match="was left alone"):
        _make(path, progress=lambda count: path.write_bytes(b"somebody's work"))
    assert path.read_bytes() == b"somebody's work"
    assert list(path.parent.iterdir()) == [path]


def test_a_run_stopped_between_its_last_steps_can_be_removed(path, monkeypatch):
    """Killed after the link: the file has two names, and the record may or may not be the last one."""
    _make(path)
    os.link(path, maker.partial_path(path))
    assert maker.remove(path) == ["random.bin", "random.bin.partial", "random.bin.record.json"]
    _make(path)
    os.link(path, maker.partial_path(path))
    data = json.loads(maker.record_path(path).read_text())
    maker.record_path(path).write_text(json.dumps({**data, "state": "incomplete", "checksums": []}))
    assert maker.remove(path) == ["random.bin", "random.bin.partial", "random.bin.record.json"]

    def full(*_):
        raise OSError("no space")

    monkeypatch.setattr(maker, "_replace_record", full)
    with pytest.raises(OSError, match="no space"):
        _make(path)
    assert list(path.parent.iterdir()) == []


def test_a_file_that_took_the_place_of_ours_is_not_removed(path):
    _make(path)
    path.unlink()
    path.write_bytes(b"somebody's work")
    with pytest.raises(maker.TestFileError, match="another size"):
        maker.remove(path)
    assert path.exists()


def test_the_command_reports_a_refusal_and_works_from_end_to_end(path, capsys, monkeypatch):
    monkeypatch.setattr(maker, "KEEP_FREE", PLENTY)
    monkeypatch.setitem(maker.make.__kwdefaults__, "keep", PLENTY)
    assert maker.main(["make", "--path", str(path), "--gib", "0.01"]) == 2
    assert "refused:" in capsys.readouterr().err
    monkeypatch.setitem(maker.make.__kwdefaults__, "keep", 0)
    assert maker.main(["make", "--path", str(path), "--gib", "0.01"]) == 0
    assert maker.main(["check", "--path", str(path)]) == 0
    capsys.readouterr()
    path.rename(path.with_name("elsewhere"))
    assert maker.main(["check", "--path", str(path)]) == 2  # the record is there and the file is not
    assert "refused: random.bin cannot be opened" in capsys.readouterr().err
    path.with_name("elsewhere").rename(path)
    assert maker.main(["make", "--path", str(path.with_name("none")), "--gib", "0"]) == 2
    assert "refused: a test file needs a size" in capsys.readouterr().err
    assert maker.main(["remove", "--path", str(path)]) == 0
    assert list(path.parent.iterdir()) == []
