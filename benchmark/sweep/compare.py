"""Compare sweep output pixels and audio envelopes.

Compare decoded PNG arrays: ComfyUI embeds prompt graphs in PNG metadata, so
file hashes can differ even when pixels match. Compare every video frame in
filename order. Unequal frame counts produce an error and an unproven
comparison (CHECK), not a fidelity finding. Audio follows the same rule: every
file is read, and a different file count, sample rate, channel count or length
is an error, not a correlation over what the two legs share.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

ENVELOPE_WINDOW = 512  # samples per envelope point


def frames_for(output_dir: Path, prefix: str) -> list[Path]:
    """Every PNG a leg saved, in the order comfy numbered them."""
    return sorted(Path(output_dir).glob(f"{prefix}_*.png"))


AUDIO_SUFFIXES = ("flac", "wav", "mp3", "opus")


def audio_for(output_dir: Path, prefix: str) -> list[Path]:
    return sorted(path for suffix in AUDIO_SUFFIXES
                  for path in Path(output_dir).glob(f"{prefix}_*.{suffix}"))


def scored_kind(name: str) -> str:
    """"frame" or "audio" for a file name a compare reads, "" for any other."""
    if name.endswith(".png"):
        return "frame"
    return "audio" if name.rsplit(".", 1)[-1] in AUDIO_SUFFIXES and "." in name else ""


class RecordMismatch(ValueError):
    """A file is not the one its leg's record names, or the record names it badly."""


def _recorded(digests: object, side: str) -> dict[str, dict] | None:
    """A leg record's file entries by name, or None where the caller gave no record."""
    if digests is None:
        return None
    if not isinstance(digests, list):
        raise RecordMismatch(f"the {side} leg's record names files the compare cannot read "
                             f"({type(digests).__name__})")
    by_name: dict[str, dict] = {}
    for entry in digests:
        name = entry.get("file") if isinstance(entry, dict) else None
        if (not isinstance(name, str) or not name or Path(name).name != name or name in by_name
                or type(entry.get("bytes")) is not int or entry["bytes"] < 0
                or not isinstance(entry.get("sha256"), str) or not entry["sha256"]):
            raise RecordMismatch(f"the {side} leg's record names a file the compare cannot read "
                                 f"({str(name)[:80]!r})")
        by_name[name] = entry
    return by_name


def _checked(path: Path, recorded: dict[str, dict] | None, side: str) -> bytes | None:
    """The file's bytes, read once and found to be the ones its record names.

    None where the caller gave no record: the file is then read by its path.
    The decode reads these bytes, never the path again, so a file replaced
    after the check cannot be the one scored.
    """
    if recorded is None:
        return None
    if path.name not in recorded:
        raise RecordMismatch(f"{side} file {path.name} is not one its leg's record names")
    raw = path.read_bytes()
    actual = {"file": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if recorded[path.name] != actual:
        raise RecordMismatch(f"{side} file {path.name} changed between check and decode")
    return raw


def recorded_files(output_dir: Path, prefix: str, digests: list[dict] | None,
                   side: str) -> tuple[list[Path], list[Path]]:
    """A leg's frames and audio files: the names its record holds, in the record's order.

    A leg with no record to read (``digests`` is None) is listed by its prefix.
    """
    if digests is None:
        return frames_for(output_dir, prefix), audio_for(output_dir, prefix)
    names = list(_recorded(digests, side) or {})
    return ([Path(output_dir) / name for name in names if scored_kind(name) == "frame"],
            [Path(output_dir) / name for name in names if scored_kind(name) == "audio"])


# Pillow modes the frame compare scores, by the bit depth of their samples. A
# palette frame is read through its palette and a one-bit frame as gray, so
# every frame is scored by what it shows. Any other mode is not scored.
EIGHT_BIT_MODES = frozenset({"L", "LA", "RGB", "RGBA"})
WIDE_MODES = frozenset({"I", "I;16", "I;16L", "I;16B", "I;16N"})
# PNG colour types Pillow opens at 8 bits per sample when the file holds 16,
# dropping the low byte; 16-bit gray (type 0) opens at full range.
NARROWED_PNG = {2: "RGB", 4: "gray and alpha", 6: "RGBA"}


def _png_depth(data: bytes) -> tuple[int, int] | None:
    """A PNG's bit depth and colour type from its IHDR, or None for another file."""
    if len(data) < 26 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    return data[24], data[25]


def _png_colour_key(data: bytes) -> tuple[int, ...] | None:
    """The samples of a PNG's tRNS chunk as the file stores them, or None where it has none.

    Read from the file's own bytes: what Pillow reports for a key differs by
    version and by bit depth (a 1-bit key comes back scaled, a 4-bit one not).
    """
    import struct

    at = 8
    while at + 8 <= len(data):
        (length,), kind = struct.unpack(">I", data[at:at + 4]), data[at + 4:at + 8]
        if kind in (b"IDAT", b"IEND"):
            return None
        if kind == b"tRNS":
            body = data[at + 8:at + 8 + length]
            if len(body) != length or length % 2:
                return None
            return struct.unpack(f">{length // 2}H", body)
        at += 12 + length
    return None


def _with_colour_key(image, data: bytes, name: str):
    """An 8-bit gray or RGB frame's samples with an alpha plane built from its colour key.

    A PNG of these types marks one colour as transparent (tRNS) and keeps no
    alpha plane, so two frames with the same samples and different keys show
    different pictures. The plane is built here from the key in the file's
    own sample units: a gray PNG of 1, 2 or 4 bits opens scaled to 0..255,
    so its key is scaled the same way.
    """
    import numpy as np

    header, key = _png_depth(data), _png_colour_key(data)
    samples = np.asarray(image.convert("L") if image.mode == "1" else image, dtype=np.int64)
    if header and header[1] == 2 and header[0] == 8 and key is not None and len(key) == 3:
        clear = (samples == np.asarray(key, dtype=np.int64)).all(axis=-1)
    elif header and header[1] == 0 and header[0] in (1, 2, 4, 8) and key is not None and len(key) == 1:
        clear = samples == key[0] * (255 // ((1 << header[0]) - 1))
    else:
        raise ValueError(f"{name} is a mode {image.mode} image with a transparent colour the "
                         "frame compare cannot read, so it does not score it")
    return np.dstack([samples, np.where(clear, 0, 255)])


def _pixels(path: Path, *, raw: bytes | None = None):
    """One frame's samples as int64, and its bit depth ("8-bit" or "wide").

    Every shipped template saves 8-bit RGB. A save node of an operator's own
    can write a palette or a 16-bit PNG, whose stored values are not what it
    shows or do not fit int16, so those are converted or widened here. A
    16-bit colour PNG is not: Pillow reads it at 8 bits and drops the low
    byte, so two different frames would read identical. Raises ValueError for
    such a file and for a mode the compare does not read.

    A gray or RGB frame that marks one colour transparent is scored with the
    alpha plane that colour gives it; a 16-bit gray frame that does so is not
    scored. ``raw`` is the file's bytes where the caller has already read and
    checked them; the frame is decoded from bytes either way, read once.
    """
    import numpy as np
    from PIL import Image

    data = raw if raw is not None else path.read_bytes()
    header = _png_depth(data)
    if header and header[0] == 16 and header[1] in NARROWED_PNG:
        raise ValueError(f"{path.name} is a 16-bit {NARROWED_PNG[header[1]]} PNG, which "
                         "Pillow reads at 8 bits, so the frame compare does not score it")
    with Image.open(io.BytesIO(data)) as image:
        mode = image.mode
        if mode in ("P", "PA"):
            keeps_alpha = mode == "PA" or "transparency" in image.info
            image = image.convert("RGBA" if keeps_alpha else "RGB")
        elif mode in ("1", "L", "RGB") and "transparency" in image.info:
            return _with_colour_key(image, data, path.name), "8-bit"
        elif mode == "1":
            image = image.convert("L")
        elif mode in WIDE_MODES and "transparency" in image.info:
            raise ValueError(f"{path.name} is a mode {mode} image with a transparent colour, "
                             "which the frame compare does not score")
        if image.mode in EIGHT_BIT_MODES:
            depth = "8-bit"
        elif image.mode in WIDE_MODES:
            depth = "wide"
        else:
            raise ValueError(f"{path.name} is a mode {mode} image, which the frame compare "
                             "does not score")
        return np.asarray(image, dtype=np.int64), depth


def compare_frames(candidate: list[Path], reference: list[Path], *,
                   candidate_digests: list[dict] | None = None,
                   reference_digests: list[dict] | None = None) -> dict:
    """Frame-set difference as NRMS and max_abs over the frames' own pixel values.

    A frame the compare cannot read, a mode it does not score, or a pair of
    frames of different bit depth is an error (an unproven compare), never a
    number. Where a side's ``..._digests`` are given (the file entries of its
    leg's record: frames, and audio files this compare passes over), each of
    its frames is read once into memory, found by its file name among those
    entries, held against the recorded size and SHA-256, and decoded from
    those bytes. A frame the record does not name, or whose bytes are not the
    recorded ones, is an error.
    """
    try:
        mine = _recorded(candidate_digests, "candidate")
        theirs = _recorded(reference_digests, "reference")
    except RecordMismatch as exc:
        return {"error": str(exc)}
    if not candidate or not reference:
        return {"error": f"missing frames ({len(candidate)} vs {len(reference)})"}
    if len(candidate) != len(reference):
        return {"error": f"frame count {len(candidate)} != reference {len(reference)}",
                "frames": len(candidate), "reference_frames": len(reference)}
    import_exc: ImportError | None = None
    try:
        import numpy as np
        import PIL.Image  # noqa: F401
    except ImportError as exc:
        import_exc = exc
    total = reference_energy = 0.0
    samples = max_abs = 0
    for left, right in zip(candidate, reference, strict=True):
        try:
            left_raw = _checked(left, mine, "candidate")
            right_raw = _checked(right, theirs, "reference")
        except RecordMismatch as exc:
            return {"error": str(exc)}
        except OSError as exc:
            return {"error": f"frame not scored: {type(exc).__name__}: {exc}"}
        if import_exc is not None:
            left_raw = right_raw = None
            continue
        try:
            first, first_depth = _pixels(left, raw=left_raw)
            left_raw = None
            second, second_depth = _pixels(right, raw=right_raw)
            right_raw = None
        except Exception as exc:  # a damaged file raises what its decoder likes, SyntaxError included
            return {"error": f"frame not scored: {type(exc).__name__}: {exc}"}
        if first_depth != second_depth:
            return {"error": f"bit depth {first_depth} ({left.name}) != reference "
                             f"{second_depth} ({right.name})"}
        if first.shape != second.shape:
            return {"error": f"shape {first.shape} != reference {second.shape}"}
        diff = first - second
        total += float((diff.astype(np.float64) ** 2).sum())
        reference_energy += float((second.astype(np.float64) ** 2).sum())
        samples += diff.size
        max_abs = max(max_abs, int(np.abs(diff).max()))
    if import_exc is not None:
        return {"error": f"frame not scored: {type(import_exc).__name__}: {import_exc}"}
    rms = (total / samples) ** 0.5
    reference_rms = (reference_energy / samples) ** 0.5 or 1.0
    return {"frames": len(candidate), "nrms": round(rms / reference_rms, 6),
            "max_abs": max_abs, "identical": max_abs == 0,
            "candidate_file": candidate[0].name, "reference_file": reference[0].name}


def _read_audio(path: Path, raw: bytes | None = None):
    """One file's samples as frames by channels, and the shape the compare keeps.

    ``raw`` is the file's checked bytes where its leg's record named it; the
    decode then reads those and not the path.
    """
    import numpy as np
    import soundfile

    data, rate = soundfile.read(io.BytesIO(raw) if raw is not None else str(path), always_2d=True)
    samples = np.asarray(data, dtype=np.float64)
    frames, channels = samples.shape
    return samples, {"file": path.name, "rate": int(rate), "channels": int(channels),
                     "frames": int(frames), "seconds": round(frames / rate, 3) if rate else 0.0}


def _envelope(channel):
    """Mean absolute amplitude over each ENVELOPE_WINDOW samples of one channel."""
    magnitude = abs(channel)
    usable = (magnitude.size // ENVELOPE_WINDOW) * ENVELOPE_WINDOW
    return magnitude if usable == 0 else magnitude[:usable].reshape(-1, ENVELOPE_WINDOW).mean(axis=1)


def _shape_mismatch(mine: dict, theirs: dict) -> str:
    """The first shape two paired files differ in, or ""."""
    for key, name in (("rate", "sample rate"), ("channels", "channels"), ("frames", "samples")):
        if mine[key] != theirs[key]:
            return (f"{mine['file']} {name} {mine[key]} != reference "
                    f"{theirs['file']} {theirs[key]}")
    return ""


def audio_compare_available() -> bool:
    """Whether this interpreter can score audio legs (soundfile is a dev extra)."""
    try:
        import soundfile  # noqa: F401
    except ImportError:
        return False
    return True


def compare_audio(candidate: list[Path], reference: list[Path], *,
                  candidate_digests: list[dict] | None = None,
                  reference_digests: list[dict] | None = None) -> dict:
    """Every audio file of both legs: its shape, and envelope correlation per channel.

    Files pair in the order comfy numbered them. Each keeps its rate, channel
    count and sample frames. A different file count, or a pair whose rate,
    channels or length differ, is an error: a shorter exact prefix, the same
    samples at another rate or a channel mix each correlate at 1.0 against
    audio that differs. On equal shapes each channel of each pair is
    correlated on its own and the lowest is the number; ``identical`` says
    every sample matched. A channel constant in both legs and equal adds no
    correlation; one constant in only one leg, or no channel to correlate at
    all, is "too short or too quiet". The correlation is not a calibrated
    fidelity threshold (docs/SWEEP.md section 5), so nothing scores on it.

    Where a side's ``..._digests`` are given (its leg record's file entries),
    each of its files is read once, held against the recorded size and
    SHA-256 by its name, and decoded from those bytes, as the frames are.
    That check needs no audio library, so it answers before the decode.
    """
    try:
        cand_named = _recorded(candidate_digests, "candidate")
        ref_named = _recorded(reference_digests, "reference")
        if not candidate or not reference:
            return {"error": f"missing audio ({len(candidate)} vs {len(reference)})"}
        mine_raw = [_checked(path, cand_named, "candidate") for path in candidate]
        their_raw = [_checked(path, ref_named, "reference") for path in reference]
    except RecordMismatch as exc:
        return {"error": str(exc)}
    except OSError as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    try:
        import numpy as np

        mine = [_read_audio(path, raw) for path, raw in zip(candidate, mine_raw, strict=True)]
        theirs = [_read_audio(path, raw) for path, raw in zip(reference, their_raw, strict=True)]
    except ImportError:
        return {"error": "soundfile is not installed on this rig"}
    except (OSError, ValueError, RuntimeError) as exc:
        # soundfile raises LibsndfileError, a RuntimeError, on a file it cannot decode.
        return {"error": f"{type(exc).__name__}: {exc}"}
    result: dict = {"files": len(mine), "reference_files": len(theirs),
                    "candidate": [shape for _, shape in mine],
                    "reference": [shape for _, shape in theirs]}
    if len(mine) != len(theirs):
        return {**result, "error": f"audio file count {len(mine)} != reference {len(theirs)}"}
    pairs = [(left, right) for (left, _), (right, _) in zip(mine, theirs, strict=True)]
    for (_, left), (_, right) in zip(mine, theirs, strict=True):
        if why := _shape_mismatch(left, right):
            return {**result, "error": why}
    result["identical"] = all(np.array_equal(left, right) for left, right in pairs)
    correlations: list[float] = []
    points: list[int] = []
    for left, right in pairs:
        for channel in range(left.shape[1]):
            mine_column, their_column = left[:, channel], right[:, channel]
            flat = mine_column.size == 0 or mine_column.min() == mine_column.max()
            if flat and np.array_equal(mine_column, their_column):
                continue
            first, second = _envelope(mine_column), _envelope(their_column)
            if first.size < 2 or first.std() == 0 or second.std() == 0:
                return {**result, "error": "audio too short or too quiet to correlate"}
            correlations.append(float(np.corrcoef(first, second)[0, 1]))
            points.append(int(first.size))
    if not correlations:
        return {**result, "error": "audio too short or too quiet to correlate"}
    return {**result, "envelope_correlation": round(min(correlations), 6),
            "envelope_points": min(points), "channels_correlated": len(correlations)}


def audio_line(audio: dict) -> str:
    """One line for an audio compare, for the record's notes and the report."""
    if audio.get("error"):
        return f"not compared: {audio['error']}"
    if "candidate" not in audio:  # written before the compare kept each file's shape
        return (f"envelope correlation {audio.get('envelope_correlation')} "
                f"({audio.get('candidate_file')}); shape not recorded")
    first = (audio.get("candidate") or [{}])[0]
    shape = (f"{audio.get('files')} file(s), the first {first.get('channels')} channel(s) "
             f"at {first.get('rate')} Hz for {first.get('seconds')} s")
    if audio.get("identical"):
        return f"identical samples; {shape}"
    # A correlation of 1.0 does not say the samples matched; a record that kept the flag says so.
    differ = "samples differ; " if audio.get("identical") is False else ""
    return (f"{differ}lowest channel envelope correlation {audio.get('envelope_correlation')} over "
            f"{audio.get('channels_correlated')} channel(s); {shape}")


def compare_outputs(output_dir: Path, candidate: str, reference: str,
                    audio: bool = False, *,
                    candidate_digests: list[dict] | None = None,
                    reference_digests: list[dict] | None = None) -> dict:
    """Score one leg against another: frames, and audio where the cell has it.

    ``..._digests`` are the file entries a leg's record holds
    (``frame_digests``: frames and audio). Where a side has them, the compare
    reads exactly the files they name, each held against its entry; a side
    with none is listed by its prefix and read by path.
    """
    try:
        frames, sound = recorded_files(output_dir, candidate, candidate_digests, "candidate")
        ref_frames, ref_sound = recorded_files(output_dir, reference, reference_digests,
                                               "reference")
    except RecordMismatch as exc:
        return {"error": str(exc)}
    result = compare_frames(frames, ref_frames, candidate_digests=candidate_digests,
                            reference_digests=reference_digests)
    if audio:
        result["audio"] = compare_audio(sound, ref_sound, candidate_digests=candidate_digests,
                                        reference_digests=reference_digests)
    return result
