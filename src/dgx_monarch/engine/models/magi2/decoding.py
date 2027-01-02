"""From the finished latents to 8-bit frames and 16-bit samples, chapters 20 and 21.

Both functions take what ``Magi2Clip.for_decoders`` returns: the statistics are
undone already, and nothing here undoes them again. What they give goes into
``output.mp4.write_movie`` as it is.

The files in the folder decide which picture decoder runs, and there is no other
switch for it. TurboVAED is the usual one. Its windows do not depend on each
other, so ranks share them out. The decoder of Wan 2.2 is the slow reference,
S-PIC-11. Each of its frames needs all frames before, so rank 0 makes all of them.
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol

import torch
from safetensors import safe_open

from ....safetensors_header import read_safetensors_header
from ...parts.picture import coder, window_decoder
from ...parts.picture.chain import window_tensors
from ...parts.picture.frames import levels
from ...parts.picture.layers import Manner
from ...parts.picture.names import name_table
from ...parts.picture.published import CODER, WINDOW_EPS
from ...parts.picture.sizes import CoderSizes, Statistics, WindowSizes
from ...parts.picture.windows import Window, deal, windows
from ...parts.shapes import check_shapes
from ...parts.sound import coder as sound_coder
from ...parts.sound.checks import check_file
from ...parts.sound.published import EAR_44K, FILE_SHA256, HELD_NUMBERS, PIECE
from ...parts.sound.samples import WholeSamples, to_16_bit
from ...parts.sound.torch_zip import TorchZip

WINDOW_KIND = torch.bfloat16  # of TurboVAED's weights and sums; its norms are FP32 always
CODER_KIND = torch.float32  # the reference is calculated in FP32
SLICES_AT_ONCE = 1  # of the slow decoder. It bounds the memory and changes no bit

Piece = tuple[int, torch.Tensor]  # the number of the first frame, and 8-bit [frames, height, width, 3] in main memory


class PictureDecoder(Protocol):
    """One of the two decoders with its weights on the device."""

    @property
    def notes(self) -> dict[str, str]:
        """What the record of a clip says about it."""
        ...

    def decode(self, latent: torch.Tensor, rank: int, world: int) -> Iterator[Piece]:
        """Give the frames that are this rank's, piece by piece, in their order."""
        ...


class WindowDecoder:
    """TurboVAED."""

    def __init__(self, weights: Mapping[str, str], file: Path, sizes: WindowSizes, how: Manner) -> None:
        self._weights, self._sizes, self._how = _OnDevice(file, weights, how), sizes, how
        # The part undoes the statistics itself. Here they are undone already, and x / 1 + 0 is x.
        self._undone = Statistics((0.0,) * sizes.latent, (1.0,) * sizes.latent)

    @property
    def notes(self) -> dict[str, str]:
        return _notes("TurboVAED", self._how)

    def decode(self, latent: torch.Tensor, rank: int, world: int) -> Iterator[Piece]:
        _check_latent(latent, self._sizes.latent, rank, world)
        cut = windows(latent.shape[1], self._sizes.window, self._sizes.frames_a_slice)
        return self._run(latent, deal(cut, world)[rank])

    def _run(self, latent: torch.Tensor, mine: tuple[Window, ...]) -> Iterator[Piece]:
        for window in mine:
            with _as_written(), torch.no_grad():
                frames = _to_frames(window_decoder.decode_window(
                    self._weights, latent, window, self._sizes, self._undone, self._how))
            yield window.at, frames


class SlowDecoder:
    """The decoder of Wan 2.2."""

    def __init__(self, weights: Mapping[str, str], file: Path, sizes: CoderSizes, how: Manner) -> None:
        self._weights, self._sizes, self._how = _OnDevice(file, weights, how), sizes, how

    @property
    def notes(self) -> dict[str, str]:
        return _notes("Wan 2.2", self._how)

    def decode(self, latent: torch.Tensor, rank: int, world: int) -> Iterator[Piece]:
        _check_latent(latent, self._sizes.latent, rank, world)
        return self._run(latent) if rank == 0 else iter(())

    def _run(self, latent: torch.Tensor) -> Iterator[Piece]:
        at, groups = 0, coder.decode(self._weights, latent, self._sizes, self._how)
        while True:
            with _as_written(), torch.no_grad():
                pixels = next(groups, None)
                if pixels is None:
                    return
                frames = _to_frames(pixels)
            del pixels
            yield at, frames
            at += len(frames)


def open_picture_decoder(folder: Path, device: torch.device, kind: torch.dtype | None = None) -> PictureDecoder:
    """Look at the files of ``folder`` and open the decoder that they belong to. ``kind`` is for measurements only."""
    files = sorted(Path(folder).glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"{Path(folder).name} holds {len(files)} safetensors files, and a picture decoder is one. "
                         "Give the folder of MAGI-2-TurboVAED, or that of the Wan 2.2 picture coder")
    shapes = {name: each.shape for name, each in read_safetensors_header(files[0]).tensors.items()}
    settings = Path(folder) / "config.json"
    config = json.loads(settings.read_bytes()) if settings.is_file() else {}
    if "decoder_spatio_temporal_scaling" in config:  # only the fast decoder has such a setting
        sizes = WindowSizes.from_config(config, eps=WINDOW_EPS)
        check_shapes(shapes, window_tensors(sizes), "picture decoder")
        return WindowDecoder({name: name for name in shapes}, files[0], sizes, Manner(kind or WINDOW_KIND, device, None))
    try:
        table = name_table(CODER, shapes)
    except ValueError as error:
        raise ValueError(f"{files[0].name} is not the Wan 2.2 picture coder ({error}), and no config.json of "
                         "MAGI-2-TurboVAED lies beside it. Copy the whole folder of one of the two") from error
    return SlowDecoder(table, files[0], CODER, Manner(kind or CODER_KIND, device, SLICES_AT_ONCE))


def decode_picture(latent: torch.Tensor, folder: Path, device: torch.device, rank: int, world: int) -> Iterator[Piece]:
    """Turn [channels, slices, height, width] into frames. Every rank gives the whole latent and gets its own windows.

    All ranks together have each frame once, with the same bytes as one rank
    alone. A piece leaves the GPU before the next one is calculated.
    """
    return open_picture_decoder(folder, device).decode(latent, rank, world)


def decode_sound(latent: torch.Tensor, file: Path, device: torch.device) -> torch.Tensor:
    """Turn [channels, rows] into 16-bit samples [2, 1024 x rows] in main memory. One rank does it alone, S-SND-7."""
    return decode_sound_counted(latent, file, device).samples


def decode_sound_counted(latent: torch.Tensor, file: Path, device: torch.device) -> WholeSamples:
    """The same, with the number of samples that were above the limit, for the record of the clip."""
    if latent.dim() != 2 or latent.shape[0] != EAR_44K.latent or not latent.shape[1]:
        raise ValueError(f"expected a sound latent [{EAR_44K.latent}, rows], got {tuple(latent.shape)}")
    _check_finite(latent, "sound")
    with TorchZip(file) as weights:
        if (found := weights.sha256()) != FILE_SHA256:
            raise ValueError(f"{Path(file).name} has the digest {found[:12]}, and not {FILE_SHA256[:12]}. "
                             "Fetch ear_vae_44k.pyt again; the file for 48 kHz belongs to another model")
        check_file(weights.shapes, weights, EAR_44K)
        with _as_written():
            sound = sound_coder.decode(weights, latent[None].to(device), EAR_44K, sound_coder.Manner(HELD_NUMBERS, PIECE))
    samples, limited = to_16_bit(sound[0])
    return WholeSamples(samples.cpu(), limited)


class _OnDevice:
    """Weights by the part's names. Each is read when it is first asked for and then stays, for the next window."""

    def __init__(self, file: Path, table: Mapping[str, str], how: Manner) -> None:
        self._file, self._table, self._how = file, table, how
        self._held: dict[str, torch.Tensor] = {}

    def __getitem__(self, name: str) -> torch.Tensor:
        if name not in self._held:
            with safe_open(self._file, framework="pt") as file:
                self._held[name] = file.get_tensor(self._table[name]).to(self._how.device, self._how.kind)
        return self._held[name]


def _as_written() -> AbstractContextManager[None]:
    """Convolutions in the type that is asked for. By itself torch rounds FP32 ones to fewer digits on a GPU."""
    return torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False)


def _to_frames(pixels: torch.Tensor) -> torch.Tensor:
    """Values [colours, frames, height, width] to bytes in the order of a film. The fraction is cut off, S-PIC-10."""
    return levels(pixels, nearest_level=False).permute(1, 2, 3, 0).contiguous().cpu()


def _notes(name: str, how: Manner) -> dict[str, str]:
    return {"picture decoder": name, "picture decoder type": str(how.kind).removeprefix("torch."),
            "picture to 8 bit": "fraction cut off"}


def _check_latent(latent: torch.Tensor, channels: int, rank: int, world: int) -> None:
    if not 0 <= rank < world:
        raise ValueError(f"there is no rank {rank} among {world}")
    if latent.dim() != 4 or latent.shape[0] != channels or not latent.numel():
        raise ValueError(f"expected a picture latent [{channels}, slices, height, width], got {tuple(latent.shape)}")
    _check_finite(latent, "picture")


def _check_finite(latent: torch.Tensor, what: str) -> None:
    if not bool(torch.isfinite(latent).all()):
        raise ValueError(f"the {what} latent holds values that are not finite, so the steps before went wrong")
