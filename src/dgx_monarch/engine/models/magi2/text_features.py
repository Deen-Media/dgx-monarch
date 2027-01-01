"""From a job's prompt to the text rows that MAGI-2 gets, with the published text encoder. Chapter 16.

The encoder is run layer by layer from its published files and is gone when the
features are there. Several ranks share the layers out, the lower ones on rank 0:
the rows of all tokens cross to the next rank behind each share, and the finished
rows go to every rank. Any cut between two layers is exact, so the number of ranks
changes no byte.

``read_text`` makes the features, ``stored_features`` takes them from a file, and
both give the same ``TextFeatures``. What cannot be done is refused before the
first layer is read, as a ``TextRefused`` with the record for a client.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from ....refusal import RefusalClass
from ...api import Basis, MemoryLine, Refusal
from ...parts.qwen import published
from ...parts.qwen.costs import Reading, text_peak
from ...parts.qwen.pictures import choose_frames
from ...parts.qwen.prompt import Features
from ...parts.qwen.text import Manner, run_layers, token_rows
from .choices import AROUND_FIRST, Around
from .encoder_files import EncoderFiles, LayersAhead, ReadCounts, TextRefused, refuse
from .prompt import EMPTY, PromptRows, TextSlot, lay_out_prompt

MANNER = Manner(block=published.MEMORY_BLOCK, at_once=published.ROWS_AT_ONCE)
READING = "B (library pattern)"  # S-TEXT-3 and O58
WIDE = 4  # bytes of an FP32 number
AHEAD = 2  # slots of a rank that works while it reads: one in use, one filling
# What CUDA, its kernels and its allocator take beside the tensors. In five GPU runs of 100 to 16,384 tokens, each
# in a fresh process, the machine lost 1.24 to 2.83 GiB more than the slot and the work of a layer.
LIBRARIES = 3 << 30


class Shown(NamedTuple):
    """A reference that the text encoder would see. A picture has one frame and no rate."""

    kind: str  # picture or video
    frames: int = 1
    per_second: float = 0.0


@dataclass(frozen=True)
class TextAsk:
    """Everything of a job that decides its text features, the encoder's files left out."""

    prompt: str
    negative: str = ""
    slot: TextSlot = EMPTY
    around: Around = AROUND_FIRST
    shown: tuple[Shown, ...] = ()


@dataclass(frozen=True)
class TextFeatures:
    """The rows that MAGI-2 gets, on the CPU: [kept rows, text channels] in FP32, each number one of BF16.

    ``record`` says what they were made from and how. It is the same for fresh
    and for stored features, so nothing behind this stage can tell them apart.
    """

    rows: torch.Tensor
    ids: tuple[int, ...]  # all that the encoder read
    kept: tuple[int, ...]  # the places among them whose rows these are
    record: Mapping[str, str]

    @property
    def digest(self) -> str:
        """The digest for the record of a clip, over ids, places, type, shape and numbers. Ranks compare it."""
        return Features(self.rows, list(self.ids), self.kept).digest


@dataclass
class TextCounts:
    """What one rank's part of the work came to, in seconds and bytes."""

    layers: range = range(0)
    slots: int = 0
    work_s: float = 0.0  # from a layer's arrival to the end of its last kernel
    whole_s: float = 0.0
    reading: ReadCounts = field(default_factory=ReadCounts)


class Exchange(Protocol):
    """What this stage asks of the link between ranks."""

    rank: int
    world: int

    def gather_rows(self, mine: torch.Tensor, rows: Sequence[int], /) -> torch.Tensor: ...

    def gather_notes(self, mine: bytes, /) -> list[bytes]: ...


def read_text(
    ask: TextAsk, encoder: EncoderFiles, device: torch.device, allowed_bytes: int, *, link: Exchange | None = None,
    cut: Sequence[int] | None = None, manner: Manner = MANNER, on_layer: Callable[[int], None] | None = None,
) -> tuple[TextFeatures, TextCounts]:
    """Run the encoder on the prompt and return its features, on every rank the same.

    ``allowed_bytes`` is the memory that this stage may take on this machine.
    ``cut`` names how many layers each rank takes, None for equal shares; a cut
    changes the time and no byte. A rank behind the first has nothing to work on
    while it waits for the rows, so it reads its layers ahead as far as the
    memory allows. ``on_layer`` hears of each finished layer and may raise to
    stop; then all ranks stop.
    """
    began = time.perf_counter()
    rank, world = (link.rank, link.world) if link else (0, 1)
    counts = TextCounts()
    with _told(link, lambda: f"{facts} {shares}"):
        facts, layout = facts_of(ask, encoder, manner), lay_out(ask, encoder)
        shares = _shares(encoder.layers, world, cut)
        counts.layers = shares[rank]
        counts.slots = _slots(encoder, layout, manner, device, allowed_bytes, counts.layers, waits=rank > 0)
    everyone, places = len(layout.ids), list(layout.kept)
    rows = torch.zeros((0, encoder.sizes.width), dtype=manner.state, device=device)
    positions = torch.arange(everyone, device=device).expand(3, -1)
    with LayersAhead(encoder, counts.layers, device, counts.slots, counts.reading) as weights:

        def finished(layer: int, _: torch.Tensor) -> None:
            counts.work_s += weights.done()
            if on_layer is not None:
                on_layer(layer)

        for sender in range(world):
            last = sender == world - 1
            with _told(link, lambda: "done"):
                if sender == rank:
                    if rank == 0:
                        rows = token_rows(torch.tensor(layout.ids, device=device), weights, manner.state)
                    rows = run_layers(rows, positions, weights, encoder.sizes, manner, counts.layers, after_layer=finished)
                    rows = rows[places] if last else rows
                else:
                    rows = rows[:0]
            if link:
                count = len(places) if last else everyone
                rows = link.gather_rows(rows, [count if at == sender else 0 for at in range(world)])
    kept = rows.float().cpu()
    del rows
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _need_finite(kept, "the text encoder gave")
    counts.whole_s = time.perf_counter() - began
    made = {"device": device.type, "torch": str(torch.__version__)}
    return TextFeatures(kept, layout.ids, layout.kept, facts | made), counts


def lay_out(ask: TextAsk, encoder: EncoderFiles) -> PromptRows:
    """Turn the prompt into ids and kept places, or refuse what this model cannot read."""
    if fault := check_ask(ask):
        raise TextRefused(fault)
    for text in (ask.prompt, *ask.slot):
        if marks := encoder.tokenizer.marks_in(text):
            refuse("prompt_holds_marks",
                   f"The prompt holds {', '.join(marks)}, which the text model reads as a command. Remove it.")
    found = lay_out_prompt(ask.prompt, encoder.tokenizer.encode, ask.slot, ask.around)
    if isinstance(found, Refusal):
        raise TextRefused(found)
    return found


def check_ask(ask: TextAsk) -> Refusal | None:
    """Return why this text cannot be read, as far as that shows without the encoder's files, or None."""
    if not ask.prompt.strip():
        return _cannot("prompt_empty", "The prompt is empty, and MAGI-2 makes a clip from its prompt alone. "
                                       "Describe what the clip should show and sound like.")
    if ask.negative.strip():  # S-SAMP-1
        return _cannot("negative_prompt", "MAGI-2 runs its network once for each step, so it has no place for a negative "
                                          "prompt. Leave it empty, and say in the prompt what the clip should show.")
    if halves := sorted({f"U+{ord(letter):04X}" for letter in ask.prompt if "\ud800" <= letter <= "\udfff"}):
        return _cannot("prompt_not_text", f"The prompt holds half a character ({', '.join(halves)}). Remove it.")
    for number, each in enumerate(ask.shown, start=1):
        if each.kind == "video" and len(choose_frames(
                each.frames, each.per_second, published.FRAMES_OF_A_CLIP)) == 1:
            return _cannot("film_of_one_frame", f"The text model would look at a single frame of the film that is "
                                                f"reference {number}. Give that frame as a picture.")
    if ask.shown:  # S-TEXT-9
        return _cannot("references_unknown", "How MAGI-2 names references inside its prompt is not known yet, so the text "
                                             "model cannot read them. Leave the references out.")
    return None


def facts_of(ask: TextAsk, encoder: EncoderFiles, manner: Manner = MANNER) -> dict[str, str]:
    """Return everything that decides the features, as far as it is known before a layer is read.

    The encoder's numbers are in it by samples. Two readings with the same facts
    differ in rounding only, unless a copy of the files is damaged beside the samples.
    """
    return {
        "caption_sha256": hashlib.sha256(ask.prompt.encode("utf-8", "surrogatepass")).hexdigest(),
        "reading_of_the_prompt": features_name(ask.around), "slot_sha256": ask.slot.sha256,
        "encoder": f"Qwen3.5-27B, output of layer {encoder.layers - 1} of 0 to {encoder.layers - 1}, no final norm",
        "index_sha256": encoder.index_sha256, "files_sha256": encoder.files_sha256,
        "tokenizer_reading": READING, "manner": str(manner), "state": str(manner.state)}


def memory_lines(
    encoder: EncoderFiles, rows: int, manner: Manner, slots: int, device: torch.device,
) -> tuple[MemoryLine, ...]:
    """Return what the stage holds at its worst moment: the slots, and the work of the largest layer."""
    wide = manner.state == torch.float32
    how = Reading(manner.block, manner.at_once, manner.piece, manner.joined, WIDE if wide else WIDE // 2)
    peak = text_peak(encoder.sizes, encoder.layers, rows, how)
    lines = [("text layers in read slots", slots * encoder.slot_bytes, Basis.ESTIMATED),
             ("text rows and the work of a layer", peak.work, Basis.ESTIMATED)]
    if wide or encoder.copies:  # otherwise a layer works with the numbers where they lie in the slot
        lines.append(("a copy of one text layer", peak.weights, Basis.ESTIMATED))
    if device.type == "cuda":
        lines.append(("CUDA and its kernels", LIBRARIES, Basis.MEASURED))
    return tuple(MemoryLine(*line) for line in lines)


def _slots(
    encoder: EncoderFiles, layout: PromptRows, manner: Manner, device: torch.device, allowed: int, layers: range,
    *, waits: bool,
) -> int:
    """Return how many layers may be in memory at once. One is enough; without room for that the stage is refused."""
    lines = memory_lines(encoder, len(layout.ids), manner, 1, device)
    needed = sum(line.bytes for line in lines)
    if needed > allowed:
        parts = " + ".join(f"{line.bytes / 2**30:.2f} for {line.name}" for line in lines)
        raise TextRefused(Refusal(
            RefusalClass.CAPACITY, "text_memory_short",
            f"Reading a prompt of {len(layout.ids):,} tokens needs {needed / 2**30:.2f} GiB: {parts}. "
            f"{allowed / 2**30:.2f} GiB may be used, {(needed - allowed) / 2**30:.2f} too few. "
            "End other programs on this machine, or shorten the prompt.",
            None, needed, max(0, allowed), lines))
    return max(1, min(1 + (allowed - needed) // encoder.slot_bytes, len(layers) if waits else AHEAD, len(layers)))


def _shares(layers: int, world: int, cut: Sequence[int] | None) -> list[range]:
    """Return each rank's layers, in the order of the ranks."""
    sizes = [layers * (at + 1) // world - layers * at // world for at in range(world)] if cut is None else list(cut)
    if len(sizes) != world or sum(sizes) != layers or min(sizes) < 1:
        raise ValueError(f"{sizes} does not share {layers} text layers out to {world} ranks with one or more for each")
    ends = [sum(sizes[: at + 1]) for at in range(world)]
    return [range(end - size, end) for end, size in zip(ends, sizes, strict=True)]


@contextmanager
def _told(link: Exchange | None, word: Callable[[], str]) -> Iterator[None]:
    """Do a piece of work, then hear from all ranks that theirs went well and came to the same ``word``.

    So no rank waits for rows that never come, and a rank that fails raises its own error.
    """
    failed = b"failed"
    try:
        yield
    except BaseException:
        if link:
            with suppress(Exception):  # where the other ranks are gone as well, the first error says more
                link.gather_notes(failed)
        raise
    if link is None:
        return
    mine = hashlib.sha256(word().encode()).hexdigest().encode()
    notes = link.gather_notes(mine)
    if failed in notes:
        refuse("other_rank_failed", f"Rank {notes.index(failed)} could not do its part of the text stage. Its own record "
                                    "says why. Nothing can go on without it.")
    if other := [at for at, note in enumerate(notes) if note != mine]:
        refuse("ranks_differ", f"Rank {other[0]} was given another prompt, other settings or other files of the text "
                               f"encoder than rank {link.rank}. Give both the same job, and copy the encoder's folder "
                               "again where its files differ.")


def features_name(around: Around) -> str:
    """Return the name of the tensor for these choices: the form of the prompt, and how many closing rows are kept."""
    name = f"{around.prompt_form} | {around.closing_rows:g}"
    return name if around.split_characters == "on" else f"{name} | split off"


def save_features(file: Path, features: TextFeatures) -> None:
    """Write features for a later job. The file appears when it is complete, and never in parts."""
    name = features.record["reading_of_the_prompt"]
    record = json.dumps({**features.record, "features_sha256": features.digest}, sort_keys=True)
    part = file.with_name(f"{file.name}.part")
    places = {"ids read": features.ids, "places kept": features.kept}
    save_file({name: features.rows.contiguous()} | {
        f"{name} | {what}": torch.tensor(numbers) for what, numbers in places.items()}, part, {"record": record})
    os.replace(part, file)


def stored_features(file: Path, ask: TextAsk, encoder: EncoderFiles, manner: Manner = MANNER) -> TextFeatures:
    """Return the features of this prompt from a file, or refuse one that was made from something else."""
    layout, name = lay_out(ask, encoder), features_name(ask.around)
    try:
        with safe_open(file, framework="pt") as stored:
            record = json.loads((stored.metadata() or {}).get("record", "{}"))
            held = {key: stored.get_tensor(key) for key in stored.keys() if key.startswith(name)}
    except (OSError, SafetensorError, ValueError) as error:
        refuse("text_file_unreadable", f"The text features in {file.name} cannot be read: {error}. Make them again.")
    if not isinstance(record, dict):
        record = {}
    _check_record(file, record, facts_of(ask, encoder, manner), ask)
    rows, ids, kept = (held.get(key) for key in (name, f"{name} | ids read", f"{name} | places kept"))
    if rows is None or ids is None or kept is None:
        refuse("text_file_other_settings", f"{file.name} has no features named '{name}', which this job asks for. "
                                           "Make them again with the settings of this job.")
    if (tuple(ids.tolist()), tuple(kept.tolist())) != (layout.ids, layout.kept):
        refuse("text_file_other_settings", f"{file.name} was made from other tokens than this prompt gives. "
                                           "Make the features again with the tokenizer of this encoder.")
    shape = (len(layout.kept), encoder.sizes.width)
    if rows.dtype != torch.float32 or tuple(rows.shape) != shape:
        refuse("text_file_damaged", f"The features in {file.name} are {rows.dtype} {tuple(rows.shape)}, and the prompt "
                                    f"gives FP32 {shape}. Make them again.")
    _need_finite(rows, f"{file.name} holds")
    found = TextFeatures(rows, layout.ids, layout.kept, {
        str(key): str(value) for key, value in record.items() if key != "features_sha256"})
    if (manner.state == torch.bfloat16 and not torch.equal(rows, rows.bfloat16().float())) or (
            record.get("features_sha256", found.digest) != found.digest):
        refuse("text_file_damaged", f"The numbers in {file.name} are not those that were written. Make them again.")
    return found


def _check_record(file: Path, record: Mapping[str, Any], wanted: Mapping[str, str], ask: TextAsk) -> None:
    """Compare what a file says about its making with what this job asks for.

    The first files of this kind hold several readings of one prompt and say
    neither which slot they were made with nor the digest over samples of the
    encoder's bytes. All of them have the empty slot, so they serve no other. The
    record that goes on to the clip then lacks that digest and shows it.
    """
    reasons = {"caption_sha256": ("text_file_other_prompt", "another prompt. Give the prompt letter for letter"),
               "index_sha256": ("text_file_other_encoder", "other files of the text encoder. Use those it was made with"),
               "files_sha256": ("text_file_other_encoder", "other files of the text encoder. Use those it was made with"),
               "encoder": ("text_file_other_encoder", "another text encoder or another layer of it. Use the same one")}
    for name, value in wanted.items():
        found = record.get(name)
        if name == "reading_of_the_prompt" or found == value:
            continue  # the name of the tensor says the reading
        if found is None and (name == "files_sha256" or (name == "slot_sha256" and ask.slot == EMPTY)):
            continue
        code, what = reasons.get(name, (
            "text_file_other_settings", f"other settings ({name.replace('_', ' ')}). Ask for the same ones"))
        refuse(code, f"{file.name} was made with {what}, or make the features again. It says {str(found)[:80]}, and "
                     f"this job has {value[:80]}.")


def _need_finite(rows: torch.Tensor, where: str) -> None:
    if not bool(torch.isfinite(rows).all()):
        refuse("text_not_finite", f"For this prompt {where} a value that is not finite, so a clip from it would be empty. "
                                  "Compare the encoder's files with the published ones, and copy them again.")


def _cannot(code: str, reason: str) -> Refusal:
    return Refusal(RefusalClass.PHYSICS, code, reason)

