"""Property checks for the allocation-bounded safetensors trust boundary."""
from __future__ import annotations

import json
import math
import struct

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag, untagged
from dgx_monarch.safetensors_header import (
    DTYPE_BITS,
    MAX_HEADER_BYTES,
    SafetensorsHeaderError,
    read_safetensors_header,
)


def _assert_parse_contract(path) -> None:
    try:
        parsed = read_safetensors_header(path)
    except SafetensorsHeaderError as error:
        assert untagged(str(error)).startswith(f"{path.name}: ")
        return

    assert 0 < parsed.header_len <= MAX_HEADER_BYTES
    assert parsed.file_size == path.stat().st_size
    assert all(isinstance(key, str) and isinstance(value, str)
               for key, value in parsed.metadata.items())

    data_start = 8 + parsed.header_len
    cursor = 0
    for descriptor in sorted(parsed.tensors.values(), key=lambda item: (item.begin, item.end)):
        assert descriptor.data_start == data_start
        assert 0 <= descriptor.begin <= descriptor.end
        assert descriptor.begin >= cursor
        assert descriptor.start >= data_start
        assert descriptor.data_start + descriptor.end <= parsed.file_size
        expected_bits = math.prod(descriptor.shape) * DTYPE_BITS[descriptor.dtype]
        assert expected_bits % 8 == 0
        assert descriptor.nbytes == expected_bits // 8
        cursor = descriptor.end


_PROPERTY_SETTINGS = settings(
    deadline=None,
    max_examples=100,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@_PROPERTY_SETTINGS
@given(payload=st.binary(max_size=2048))
def test_arbitrary_small_files_return_validated_headers_or_typed_errors(tmp_path, payload):
    path = tmp_path / "arbitrary.safetensors"
    path.write_bytes(payload)
    _assert_parse_contract(path)


_VALID_HEADER = json.dumps({
    "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
    "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
}).encode()
_VALID_CONTAINER = struct.pack("<Q", len(_VALID_HEADER)) + _VALID_HEADER + bytes(10)


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


# What random bytes almost never form: valid JSON, or nearly, with a value of the wrong
# kind or size where a descriptor keeps its own.
_ODD_VALUES = st.one_of(
    st.sampled_from(["null", "true", "{}", '""', "-1", "1.5", "1e999", "NaN", "9" * 5000]),
    st.integers(min_value=0, max_value=100_000).map(_nested),
)
_ODD_NUMBERS = st.one_of(_ODD_VALUES, st.integers(min_value=-2, max_value=10**40).map(str))
_ODD_LISTS = st.one_of(
    _ODD_VALUES,
    st.lists(_ODD_NUMBERS, max_size=4).map(lambda items: f"[{', '.join(items)}]"),
    st.tuples(st.integers(min_value=0, max_value=10**18), st.integers(min_value=1, max_value=400)).map(
        lambda shape: str([shape[0]] * shape[1])),
)


@_PROPERTY_SETTINGS
@given(dtype=st.one_of(st.sampled_from(['"U8"', '"F4"', '"F32"', '"F6_E2M3"']), _ODD_VALUES),
       shape=_ODD_LISTS, offsets=st.one_of(st.just("[0, 2]"), _ODD_LISTS),
       metadata=st.one_of(st.just("{}"), _ODD_VALUES), name=st.sampled_from(["a", "b", "__metadata__"]))
def test_a_descriptor_of_odd_values_gives_a_validated_header_or_the_files_name(
        tmp_path, dtype, shape, offsets, metadata, name):
    header = (f'{{"__metadata__": {metadata}, "a": {{"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}, '
              f'"{name}": {{"dtype": {dtype}, "shape": {shape}, "data_offsets": {offsets}}}}}').encode()
    path = tmp_path / "odd.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
    _assert_parse_contract(path)


@pytest.mark.parametrize("descriptor", [
    f'{{"dtype": "U8", "shape": {[10**18] * 300}, "data_offsets": [0, 2]}}',
    f'{{"dtype": "U8", "shape": {[3] * 200_000}, "data_offsets": [0, 2]}}',
    _nested(100_000),
])
def test_a_shape_beyond_the_file_and_nested_json_name_the_file(tmp_path, descriptor):
    header = f'{{"a": {descriptor}}}'.encode()
    path = tmp_path / "hostile.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
    with pytest.raises(SafetensorsHeaderError) as caught:
        read_safetensors_header(path)
    assert untagged(str(caught.value)).startswith("hostile.safetensors: ")


@pytest.mark.parametrize("header", [
    '{"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}, "a": {}}',
    '{"a": {"dtype": "U8", "shape": [3000], "data_offsets": [0, 2]}}',
], ids=["one name twice", "a shape beyond the file"])
def test_a_damaged_header_is_a_class_p_refusal_and_no_error_worth_a_retry(tmp_path, header):
    path = tmp_path / "damaged.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header.encode() + bytes(2))
    with pytest.raises(SafetensorsHeaderError, match="Use another copy of the checkpoint instead") as caught:
        read_safetensors_header(path)
    tag = parse_leading_refusal_tag(str(caught.value))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS


def test_an_empty_tensor_of_a_huge_shape_still_reads(tmp_path):
    header = json.dumps({"a": {"dtype": "F32", "shape": [10**18, 10**18, 0], "data_offsets": [0, 0]}}).encode()
    path = tmp_path / "empty.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    assert read_safetensors_header(path).tensors["a"].nbytes == 0


@_PROPERTY_SETTINGS
@given(
    prefix_len=st.integers(min_value=0, max_value=len(_VALID_CONTAINER)),
    mutations=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=len(_VALID_CONTAINER) - 1),
            st.integers(min_value=0, max_value=255),
        ),
        max_size=16,
    ),
    suffix=st.binary(max_size=32),
)
def test_byte_mangled_valid_containers_fail_typed_or_preserve_all_bounds(
        tmp_path, prefix_len, mutations, suffix):
    payload = bytearray(_VALID_CONTAINER)
    for index, value in mutations:
        payload[index] = value
    path = tmp_path / "mangled.safetensors"
    path.write_bytes(bytes(payload[:prefix_len]) + suffix)
    _assert_parse_contract(path)


@_PROPERTY_SETTINGS
@given(
    header_len=st.one_of(
        st.sampled_from([0, 1, MAX_HEADER_BYTES, MAX_HEADER_BYTES + 1, 2**64 - 1]),
        st.integers(min_value=0, max_value=2**64 - 1),
    ),
    suffix=st.binary(max_size=64),
)
def test_declared_u64_header_lengths_never_escape_the_typed_boundary(
        tmp_path, header_len, suffix):
    path = tmp_path / "declared-length.safetensors"
    path.write_bytes(struct.pack("<Q", header_len) + suffix)
    _assert_parse_contract(path)
