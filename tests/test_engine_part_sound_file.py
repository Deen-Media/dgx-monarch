"""The reader of torch weight files: it finds what torch wrote, and refuses all else without running any of it."""
from __future__ import annotations

import io
import pickletools
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.parts.sound import opcodes, torch_zip
from dgx_monarch.engine.parts.sound.torch_zip import TorchZip


def _tensors() -> OrderedDict[str, torch.Tensor]:
    numbers = torch.Generator().manual_seed(3)
    shared = torch.randn(5, generator=numbers)
    return OrderedDict(
        [(f"part.{at}", torch.randn(at + 1, 300, generator=numbers)) for at in range(90)]
        + [("first", shared), ("second", shared), ("deep", torch.randn(2, 3, 4, generator=numbers))])


def _saved(path: Path, what: object) -> Path:
    torch.save(what, path)
    return path


def _rewritten(path: Path, source: Path, change: dict[str, bytes | None], packing: int = zipfile.ZIP_STORED) -> Path:
    """Copy a zip with some parts replaced, added, or left out with None."""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(path, "w", packing) as new:
        top = old.namelist()[0].partition("/")[0]
        for name in old.namelist():
            short = name.partition("/")[2]
            data = change.get(short, old.read(name))
            if data is not None:
                new.writestr(name, data)
        for short, data in change.items():
            if f"{top}/{short}" not in old.namelist() and data is not None:
                new.writestr(f"{top}/{short}", data)
    return path


@pytest.fixture
def saved(tmp_path) -> Path:
    return _saved(tmp_path / "weights.pyt", _tensors())


def test_it_gives_the_tensors_that_torch_wrote(saved):
    wanted = _tensors()
    with TorchZip(saved) as found:
        assert found.shapes == {name: tuple(tensor.shape) for name, tensor in wanted.items()}
        assert list(found.shapes) == list(wanted)
        assert all(torch.equal(found[name], tensor) for name, tensor in wanted.items())
        assert found.place("first") == found.place("second") != found.place("deep")
        raw = saved.read_bytes()
        place = found.place("deep")
        assert raw[place.start:place.start + place.size] == struct.pack("<24f", *wanted["deep"].flatten().tolist())


def test_a_module_with_its_version_notes_is_read_too(tmp_path):
    module = torch.nn.Sequential(torch.nn.Conv1d(2, 3, 5), torch.nn.LayerNorm(4))
    with TorchZip(_saved(tmp_path / "module.pt", module.state_dict())) as found:
        assert all(torch.equal(found[name], tensor) for name, tensor in module.state_dict().items())


def test_the_short_list_has_24_opcodes_by_their_standard_names():
    names = {code.name for code in pickletools.opcodes if code.code.encode("latin-1") in opcodes._STEPS}
    assert names | {"PROTO", "STOP"} == set(
        "PROTO GLOBAL MARK EMPTY_TUPLE EMPTY_DICT TUPLE TUPLE1 TUPLE2 TUPLE3 BINUNICODE BININT BININT1 BININT2 NEWFALSE "
        "BINPUT LONG_BINPUT BINGET LONG_BINGET BINPERSID REDUCE SETITEM SETITEMS BUILD STOP".split())
    assert len(opcodes._STEPS) == 22


def _text(value: str) -> bytes:
    return b"X" + struct.pack("<I", len(value.encode())) + value.encode()


PAIRS = b"ccollections\nOrderedDict\n"
TENSOR = b"ctorch._utils\n_rebuild_tensor_v2\n"
KIND = b"ctorch\nFloatStorage\n"


def _tensor(block: bytes | None = None, start: bytes = b"K\x00", shape: bytes = b"K\x02K\x03\x86",
            strides: bytes = b"K\x03K\x01\x86", rest: bytes = b"\x89" + PAIRS + b")R") -> bytes:
    block = block or b"(" + _text("storage") + KIND + _text("0") + _text("cpu") + b"K\x06tQ"
    return TENSOR + b"(" + block + start + shape + strides + rest + b"tR"


def _listing(*pairs: bytes, end: bytes = b".") -> bytes:
    return b"\x80\x02" + PAIRS + b")R" + b"".join(pairs) + end


def test_a_list_written_by_hand_is_read():
    found = opcodes.read_listing(_listing(_text("a") + _tensor() + b"s", b"(" + _text("b") + _tensor() + b"u"))
    assert found == dict.fromkeys(("a", "b"), opcodes.TensorNote(opcodes.Block("0", 6), (2, 3)))


STORAGE = b"(" + _text("storage")
BAD_LISTINGS = {
    "calls a program": (b"\x80\x02cos\nsystem\n" + _text("touch here") + b"\x85R.", "asks for 'os system'"),
    "builtins": (b"\x80\x02c__builtin__\neval\n.", "asks for '__builtin__ eval'"),
    "stack global": (b"\x80\x02" + _text("os") + _text("system") + b"\x93.", "not on the short list"),
    "instance": (b"\x80\x02(ios\nsystem\n.", "not on the short list"),
    "new object": (b"\x80\x02" + PAIRS + b")\x81.", "not on the short list"),
    "protocol 4": (b"\x80\x04}.", "protocol 2"),
    "calls a storage": (b"\x80\x02" + KIND + b")R.", "calls 'torch FloatStorage'"),
    "calls a dictionary with arguments": (b"\x80\x02" + PAIRS + b"K\x01\x85R.", "calls 'collections OrderedDict'"),
    "calls a text": (b"\x80\x02" + _text("x") + b")R.", "no word of the list"),
    "no stop": (b"\x80\x02}", "ends too early"),
    "text too long": (b"\x80\x02X\xff\xff\xff\xff.", "ends too early"),
    "text not UTF-8": (b"\x80\x02X\x01\x00\x00\x00\xff.", "not UTF-8"),
    "more after the end": (_listing(end=b"..") , "one dictionary"),
    "two values": (b"\x80\x02}}.", "one dictionary"),
    "ends with a tuple": (b"\x80\x02).", "one dictionary"),
    "nothing": (b"\x80\x02.", "a value is missing"),
    "no mark": (b"\x80\x02}u.", "a mark is missing"),
    "takes a mark": (b"\x80\x02((\x85.", "a value is missing"),
    "recalls nothing": (b"\x80\x02h\x07.", "never kept"),
    "word without end": (b"\x80\x02c" + b"a" * 400, "no end"),
    "name twice": (_listing(_text("a") + _tensor() + b"s", _text("a") + _tensor() + b"s"), "comes twice"),
    "number as a name": (_listing(b"K\x01" + _tensor() + b"s"), "no text"),
    "a key alone": (_listing(b"(" + _text("a") + b"u"), "no value"),
    "pair in a tuple": (b"\x80\x02)" + _text("a") + b"K\x01s.", "no dictionary"),
    "no tensor": (_listing(_text("epoch") + b"K\x01s"), "'epoch' is no tensor"),
    "a dictionary inside": (_listing(_text("model") + b"}s"), "'model' is no tensor"),
    "start inside the block": (_listing(_text("a") + _tensor(start=b"K\x01") + b"s"), "start 0"),
    "needs a gradient hook": (_listing(_text("a") + _tensor(rest=b"\x89}" + _text("h") + b"K\x01s") + b"s"), "six plain"),
    "other strides": (_listing(_text("a") + _tensor(strides=b"K\x01K\x02\x86") + b"s"), "without gaps"),
    "strides missing": (_listing(_text("a") + _tensor(strides=b"K\x01\x85") + b"s"), "without gaps"),
    "negative shape": (_listing(_text("a") + _tensor(shape=b"J\xfe\xff\xff\xffK\x03\x86") + b"s"), "no plain shape"),
    "nine axes": (_listing(_text("a") + _tensor(shape=b"(" + b"K\x01" * 9 + b"t") + b"s"), "no plain shape"),
    "other count": (_listing(_text("a") + _tensor(shape=b"K\x03K\x03\x86") + b"s"), "9 numbers stands in a block of 6"),
    "on a graphics card": (_listing(_text("a") + _tensor(STORAGE + KIND + _text("0") + _text("cuda:0") + b"K\x06tQ") + b"s"),
                           "another form"),
    "a path as a block": (_listing(_text("a") + _tensor(STORAGE + KIND + _text("../0") + _text("cpu") + b"K\x06tQ") + b"s"),
                          "another form"),
    "state on a tensor": (_listing(_text("a") + _tensor() + b"}bs"), "outer dictionary"),
    "another state": (_listing(b"}" + _text("__class__") + b"K\x01sb"), "other than _metadata"),
    "state twice": (_listing((b"}" + _text("_metadata") + b"}sb") * 2), "outer dictionary"),
}


@pytest.mark.parametrize("case", BAD_LISTINGS)
def test_any_other_list_is_refused_by_name(case):
    data, words = BAD_LISTINGS[case]
    with pytest.raises(ValueError, match=words):
        opcodes.read_listing(data)


def test_a_dangerous_file_is_refused_and_does_nothing(tmp_path, saved):
    trace = tmp_path / "trace"

    class Danger:
        def __reduce__(self):
            return open, (str(trace), "w")

    with pytest.raises(ValueError, match="asks for"):
        TorchZip(_saved(tmp_path / "danger.pt", OrderedDict(a=Danger())))
    assert not trace.exists()


def test_other_types_and_wrappings_are_refused(tmp_path):
    for what, words in ((OrderedDict(a=torch.zeros(3, dtype=torch.float16)), "HalfStorage"),
                        ({"state_dict": _tensors()}, "is no tensor"), (OrderedDict(a=torch.zeros(4, 4).T), "without gaps"),
                        ([torch.zeros(3)], "short list")):
        with pytest.raises(ValueError, match=words):
            TorchZip(_saved(tmp_path / "other.pt", what))


@pytest.mark.parametrize(("change", "words"), [
    ({"byteorder": b"big"}, "little-endian"), ({"byteorder": None}, "'byteorder' is missing"),
    ({"data.pkl": None}, "'data.pkl' is missing"), ({"data.pkl": b"x" * (torch_zip.MOST_LISTING_BYTES + 1)}, "larger than"),
    ({"data/3": None}, "missing or have another size"), ({"data/3": b"1234"}, "missing or have another size"),
    ({"data/500": b"1234"}, "belongs to no tensor"), ({"code/run.py": b"pass"}, "belongs to no tensor")])
def test_parts_that_do_not_fit_are_refused(tmp_path, saved, change, words):
    with pytest.raises(ValueError, match=words):
        TorchZip(_rewritten(tmp_path / "changed.pyt", saved, change))


def test_a_compressed_or_foreign_zip_is_refused(tmp_path, saved):
    with pytest.raises(ValueError, match="compressed"):
        TorchZip(_rewritten(tmp_path / "packed.pyt", saved, {}, zipfile.ZIP_DEFLATED))
    with zipfile.ZipFile(tmp_path / "two.pyt", "w") as two:
        two.writestr("a/byteorder", b"little")
        two.writestr("b/data.pkl", b"")
    with pytest.raises(ValueError, match="2 top folders"):
        TorchZip(tmp_path / "two.pyt")
    (tmp_path / "text.pyt").write_bytes(b"\x80\x02}.")
    with pytest.raises(ValueError, match="no readable zip"):
        TorchZip(tmp_path / "text.pyt")
    with zipfile.ZipFile(tmp_path / "double.pyt", "w") as double, pytest.warns(UserWarning, match="Duplicate"):
        double.writestr("a/byteorder", b"little")
        double.writestr("a/byteorder", b"little")
    with pytest.raises(ValueError, match="comes twice"):
        TorchZip(tmp_path / "double.pyt")


def test_damaged_numbers_are_found_at_the_read_and_not_before(tmp_path, saved):
    with TorchZip(saved) as found:
        place = found.place("deep")
        digest = found.sha256()
    raw = bytearray(saved.read_bytes())
    raw[place.start + 5] ^= 1
    (tmp_path / "damaged.pyt").write_bytes(raw)
    with TorchZip(tmp_path / "damaged.pyt") as damaged:
        damaged["first"]
        with pytest.raises(ValueError, match="checksum of 'deep'"):
            damaged["deep"]
        assert damaged.sha256() != digest


def test_parts_that_lie_over_each_other_are_refused(tmp_path):
    """Two list entries on one place would let a small file claim a large one."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as made:
        made.writestr("a/byteorder", b"little")
        made.writestr("a/version", b"little")
        made.infolist()[1].header_offset = 0
    path = tmp_path / "over.pyt"
    path.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="over another part"):
        TorchZip(path)


def _directory_line(raw: bytes, part: bytes) -> int:
    """Where the zip's list at the end speaks of ``part``."""
    return raw.rindex(part, raw.index(b"PK\x01\x02")) - 46


@pytest.mark.parametrize("far", [1 << 40, (1 << 63) + 5, (1 << 64) - 1])
def test_a_part_said_to_lie_impossibly_far_is_refused(tmp_path, far):
    """A 64-bit offset can be larger than any number the system takes, which must not end in another error."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as made:
        made.writestr("a/byteorder", b"little")
        made.writestr("a/data.pkl", b"\x80\x02}.")
        made.infolist()[1].extra = struct.pack("<HHQ", 1, 8, far)
    raw = bytearray(buffer.getvalue())
    struct.pack_into("<L", raw, _directory_line(raw, b"a/data.pkl") + 42, 0xFFFFFFFF)
    (tmp_path / "far.pyt").write_bytes(raw)
    with pytest.raises(ValueError, match="no header of its own"):
        TorchZip(tmp_path / "far.pyt")


@pytest.mark.parametrize("most", [0, 4, 1 << 20, 0xFFFFFFFE])
def test_a_size_that_lies_is_refused_before_anything_is_read(tmp_path, saved, most):
    raw = bytearray(saved.read_bytes())
    at = _directory_line(raw, b"weights/data/7")
    struct.pack_into("<LL", raw, at + 20, most, most)
    (tmp_path / "lies.pyt").write_bytes(raw)
    with pytest.raises(ValueError, match=r"have another size|over another part or outside"):
        TorchZip(tmp_path / "lies.pyt")


def test_a_list_of_very_many_parts_is_refused_unread(tmp_path, saved, monkeypatch):
    """Each line of the list becomes an object ten times as large, so a long list would fill the memory."""
    monkeypatch.setattr(torch_zip, "MOST_DIRECTORY_BYTES", 20_000)
    TorchZip(saved).close()
    many = {f"x{at}": b"" for at in range(400)}
    with pytest.raises(ValueError, match="list of parts is longer"):
        TorchZip(_rewritten(tmp_path / "many.pyt", saved, many))


@pytest.mark.parametrize(("name", "words"), [
    ("../byteorder", "is no name"), ("/byteorder", "is no name"), ("./byteorder", "is no name"),
    ("a/../data/0", "belongs to no tensor"), ("a/data/../data/0", "belongs to no tensor"),
    ("a//etc/passwd", "belongs to no tensor"), ("a/data/0/", "belongs to no tensor")])
def test_a_path_out_of_the_folder_is_refused(tmp_path, name, words):
    """Nothing is ever written out of the zip; a name that tries it is still no weight file."""
    with zipfile.ZipFile(tmp_path / "path.pyt", "w") as made:
        made.writestr(name, b"little")
        if name.startswith("a/"):
            made.writestr("a/byteorder", b"little")
            made.writestr("a/data.pkl", b"\x80\x02}.")
    with pytest.raises(ValueError, match=words):
        TorchZip(tmp_path / "path.pyt")


def test_a_bomb_is_refused_without_unpacking_it(tmp_path, saved):
    bomb = _rewritten(tmp_path / "bomb.pyt", saved, {"data/0": bytes(50 << 20)}, zipfile.ZIP_DEFLATED)
    assert bomb.stat().st_size < 10 << 20
    with pytest.raises(ValueError, match="compressed"):
        TorchZip(bomb)
