"""Before a decode is split, every instruction and constant of the decoder's compiled code is a known one.

The check follows a decoder's buffers through its bytecode. A step that it does not know could write to one
unseen, so such a decoder decodes on the driver, and the reason names the step. No ComfyUI is needed here.
"""
from __future__ import annotations

import dis
import sys

import pytest

from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_instructions import check_code, step
from dgx_monarch.vae_decode_pythons import PROVEN
from vae_decode_small_decoders import module, vae
from vae_decode_witness import stand_ins as stand_ins

pytestmark = pytest.mark.skipif(sys.version_info[:2] not in PROVEN, reason="no decode splits on this Python")

# What a compiler of these versions can write, or a person by hand, and the check turns down.
LEFT_OUT = {(3, 11): {"IMPORT_STAR", "PRINT_EXPR"}, (3, 12): {"INTERPRETER_EXIT", "RESERVED"},
            (3, 13): {"EXIT_INIT_CHECK", "INTERPRETER_EXIT", "RESERVED"},
            (3, 14): {"BUILD_INTERPOLATION", "BUILD_TEMPLATE", "EXIT_INIT_CHECK", "INTERPRETER_EXIT", "RESERVED"}}

# The last argument that the check knows of the instructions that do another thing for each.
KNOWN = {"BINARY_OP": 26 if sys.version_info >= (3, 14) else 25, "CALL_INTRINSIC_1": 11, "CALL_INTRINSIC_2": 4,
         "LOAD_COMMON_CONSTANT": 4, "LOAD_SPECIAL": 3}
# From Python 3.14 a slice of constants is a constant of the code, and the check reads its three parts.
UNREAD = slice(0, 2) if sys.version_info < (3, 14) else slice(0, 2, slice)
KIND = "slice" if sys.version_info < (3, 14) else "type"


@pytest.fixture
def decoder(stand_ins, monkeypatch):
    """A decoder that only reads its buffer, with ``edit`` applied to the compiled code of its forward."""
    def make(edit):
        made = module(monkeypatch, {"plain": "return x * 2 + self.counter"})
        forward = made.Block_plain.forward
        forward.__code__ = edit(forward.__code__)
        return vae(made, "plain")

    return make


def _with(*steps):
    """The code with these instructions after its last one, where they never run, and room for what Python caches there."""
    return lambda code: code.replace(co_code=code.co_code + bytes(steps) + bytes(64))


def test_the_decoder_as_compiled_is_read(decoder):
    assert census(decoder(lambda code: code))


def test_only_the_instructions_left_out_on_purpose_are_turned_down():
    turned_down = {}
    for name, number in dis.opmap.items():
        # The compiler's own, those a debugger puts in, and one that only the running code of a JIT holds: ``co_code`` never
        # shows it, and Python crashes when it is written into a code object by hand.
        if number > 255 or name.startswith("INSTRUMENTED_") or name == "ENTER_EXECUTOR":
            continue
        with_it = _with(number, 3 if name in KNOWN else 0)((lambda a: a).__code__)
        try:
            check_code(with_it)
        except NoCensus as exc:
            turned_down[name] = str(exc)
    assert turned_down == {
        name: f"the decoder's code holds the Python instruction {name}, which this check does not know"
        for name in LEFT_OUT[sys.version_info[:2]]}


@pytest.mark.parametrize("name", sorted(LEFT_OUT.get(sys.version_info[:2], ())))
def test_an_instruction_outside_the_list_keeps_the_decode_on_the_driver(decoder, name):
    with pytest.raises(NoCensus) as told:
        census(decoder(_with(dis.opmap[name], 0)))
    assert str(told.value) == f"the decoder's code holds the Python instruction {name}, which this check does not know"


@pytest.mark.parametrize("name", [
    "DELETE_NAME", "LOAD_BUILD_CLASS", "LOAD_CLASSDEREF", "LOAD_LOCALS", "LOAD_NAME", "SETUP_ANNOTATIONS", "STORE_NAME"])
def test_an_instruction_that_only_a_class_statement_needs_keeps_it_there_too(decoder, name):
    if name not in dis.opmap:
        pytest.skip("this Python has no such instruction")
    with pytest.raises(NoCensus) as told:
        census(decoder(_with(dis.opmap[name], 0)))
    assert str(told.value) == "the decoder makes a class while it decodes, and this check cannot read that class before"


@pytest.mark.parametrize("name,argument", [
    ("BINARY_OP", KNOWN["BINARY_OP"] + 1), ("BINARY_OP", 255), ("LOAD_COMMON_CONSTANT", 5), ("LOAD_SPECIAL", 4),
    ("CALL_INTRINSIC_1", 0), ("CALL_INTRINSIC_1", 1), ("CALL_INTRINSIC_1", 2), ("CALL_INTRINSIC_1", 12),
    ("CALL_INTRINSIC_2", 0), ("CALL_INTRINSIC_2", 5)])
def test_an_unknown_argument_of_an_instruction_that_does_many_things_keeps_it_there_too(decoder, name, argument):
    if name not in dis.opmap:
        pytest.skip("this Python has no such instruction")
    with pytest.raises(NoCensus, match=f"^the decoder's code holds the Python instruction {name} {argument}, which"):
        census(decoder(_with(dis.opmap[name], argument)))
    assert census(decoder(_with(dis.opmap[name], KNOWN[name])))
    with pytest.raises(NoCensus, match=f"instruction {name} "):  # 256 more than a known one
        census(decoder(_with(dis.EXTENDED_ARG, 1, dis.opmap[name], KNOWN[name])))


@pytest.mark.parametrize("constant,kind", [
    (UNREAD, KIND), ([1], "list"), ((1, (UNREAD,)), KIND), (frozenset({(1, object)}), "type"),
    (type("Own", (int,), {})(1), "Own")])
def test_a_constant_of_an_unknown_kind_keeps_the_decode_on_the_driver(decoder, constant, kind):
    with pytest.raises(NoCensus) as told:
        census(decoder(lambda code: code.replace(co_consts=(*code.co_consts, constant))))
    assert str(told.value) == f"the decoder's code holds a constant of a kind that this check does not know ({kind})"


def test_a_constant_of_every_known_kind_is_read(decoder):
    known = (None, True, 3, 1.5, 2j, "a", b"a", ..., (1, ("a", None)), frozenset({1, "a"}))
    assert census(decoder(lambda code: code.replace(co_consts=(*code.co_consts, *known))))


def test_a_step_of_an_unknown_name_is_never_passed_over():
    """``check_code`` meets such a name first. Should one get past it, the values it takes may not end as clean ones."""
    any_step = next(dis.get_instructions(lambda a: a))
    with pytest.raises(NoCensus, match=r"^the decoder's code holds the Python instruction NEWER_THAN_THIS, which this check"):
        step("NEWER_THAN_THIS", any_step, [], None)


def test_the_ends_of_a_slice_are_part_of_the_comparison(stand_ins, monkeypatch):
    """A slice of constants is one constant of the code since Python 3.14. Its kind alone says nothing of its ends."""
    bodies = ("return x[0:1] + self.counter[0:1]", "return x[0:1] + self.counter[0:2]", "return x[0:1] + self.counter[0:1:2]")
    entries = [census(vae(module(monkeypatch, {"cut": body}), "cut")) for body in bodies]
    assert len({str(sorted(found.items())) for found in entries}) == len(bodies)


@pytest.mark.skipif(sys.version_info < (3, 14), reason="these names are new in Python 3.14")
@pytest.mark.parametrize("body", [
    "h = []\nheapq.heappush_max(h, (1, self.counter))\nh[0][1].add_(1)\nreturn x",
    "h = [(3, x)]\nheapq.heappushpop_max(h, (1, self.counter))\nh[0][1].add_(1)\nreturn x",
    "h = [(3, x)]\nheapq.heapreplace_max(h, (1, self.counter))\nh[0][1].add_(1)\nreturn x"])
def test_a_buffer_in_a_heap_with_the_largest_first_keeps_the_decode_on_the_driver(stand_ins, monkeypatch, body):
    """The last line writes to the buffer that the heap holds."""
    with pytest.raises(NoCensus, match="unverified buffer use"):
        census(vae(module(monkeypatch, {"heap": body}, "import heapq\n"), "heap"))


@pytest.mark.skipif(sys.version_info < (3, 14), reason="these names are new in Python 3.14")
@pytest.mark.parametrize("factor", [3, 4])
def test_a_decoder_that_computes_with_an_annotation_keeps_the_decode_on_the_driver(stand_ins, monkeypatch, factor):
    """The comparison leaves annotations out, so two hosts that multiply by 3 and by 4 would count as equal."""
    made = module(monkeypatch, {"noted": "return x * self.noted.__annotate__(1)['o']"},
                  methods=f"def noted(self, o: {factor}):\n    return o\n")
    with pytest.raises(NoCensus, match="mutate attributes dynamically"):
        census(vae(made, "noted"))
