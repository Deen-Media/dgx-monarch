"""A15 without its decoders: how it tells the two layouts of a sound latent apart, and what it refuses before it starts."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from benchmark.engine import a15_decoders as a15
from safetensors.torch import save_file

from dgx_monarch.engine.loop import StepDone
from dgx_monarch.engine.loop.saved import latent_digest, save_step, step_path
from dgx_monarch.engine.parts.sound.published import EAR_44K

PICTURE = torch.randn(48, 1, 2, 2)


def sound_of(rows: int) -> torch.Tensor:
    """A latent [channels, rows] in which every number is another one."""
    return torch.arange(EAR_44K.latent * rows, dtype=torch.float32).view(EAR_44K.latent, rows)


@pytest.fixture(name="start")
def starter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[torch.Tensor]]:
    """Runs the command up to its decoders, and returns the sound that they would get."""
    got: list[torch.Tensor] = []
    save_file({"mean": torch.zeros(EAR_44K.latent), "std": torch.ones(EAR_44K.latent)}, tmp_path / "scale.safetensors")
    monkeypatch.setattr(a15.kb, "run", lambda module, args, argv, memory, minutes, body: body(None) or 0)
    monkeypatch.setattr(a15, "picture_case", lambda *given: torch.empty(0))
    monkeypatch.setattr(a15, "sound_case", lambda bench, latent, *given: got.append(latent))
    monkeypatch.setattr(a15, "film_case", lambda *given: None)

    def start(clip: Path, *more: Any) -> list[torch.Tensor]:
        got.clear()
        assert a15.main(["--role", "head", "--out", str(tmp_path / "out"), "--clip", str(clip), "--fast", "none", "--sound", "none", "--scale",
                         str(tmp_path / "scale.safetensors"), "--film", "none", "--cases", "film", *more]) == 0
        return got

    return start


def test_a_saved_step_and_a_file_with_the_rows_first_give_the_decoder_the_same_sound(
        tmp_path: Path, start: Callable[..., list[torch.Tensor]]) -> None:
    sound = sound_of(90)
    latent = {"picture": PICTURE, "sound": sound}
    save_step(tmp_path, "a clip", latent, [StepDone(1, latent_digest(latent), 0)])
    turned = tmp_path / "turned.safetensors"
    save_file({"picture": PICTURE, "sound": sound.T.contiguous()}, turned)
    for file in (step_path(tmp_path, 1), turned):
        (found,) = start(file)
        assert torch.equal(found, sound), file.name


def test_as_many_rows_as_channels_are_refused_until_the_layout_is_named(
        tmp_path: Path, start: Callable[..., list[torch.Tensor]], capsys: pytest.CaptureFixture[str]) -> None:
    sound, clip = sound_of(EAR_44K.latent), tmp_path / "square.safetensors"
    save_file({"picture": PICTURE, "sound": sound}, clip)
    with pytest.raises(SystemExit):
        start(clip)
    assert "its channels can be either side. Say which with --sound-layout channels-first" in capsys.readouterr().err
    for layout, wanted in (("channels-first", sound), ("rows-first", sound.T)):
        (found,) = start(clip, "--sound-layout", layout)
        assert torch.equal(found, wanted)


@pytest.mark.parametrize(("tensors", "more", "says"), [
    ({"sound": (63, 90)}, (), r"has the shape [63, 90]. It must be [64, rows] or [rows, 64]"),
    ({"sound": (1, 64, 90)}, (), "It must be [64, rows] or [rows, 64]"),
    ({"sound": (64, 0)}, (), "It must be [64, rows] or [rows, 64]"),
    ({"sound": (64, 90)}, ("--sound-layout", "rows-first"), "and that is channels-first, not rows-first"),
    ({"noise": (64, 90)}, (), "clip.safetensors has no tensor named sound"),
    (None, (), "--clip cannot be used"),
], ids=["no side of 64", "three sides", "no rows", "named wrongly", "no sound", "no file"])
def test_a_clip_that_does_not_fit_is_refused_before_anything_is_measured(
        tmp_path: Path, start: Callable[..., list[torch.Tensor]], capsys: pytest.CaptureFixture[str],
        tensors: dict[str, tuple[int, ...]] | None, more: tuple[str, ...], says: str) -> None:
    clip = tmp_path / "clip.safetensors"
    if tensors is not None:
        save_file({"picture": PICTURE} | {name: torch.zeros(shape) for name, shape in tensors.items()}, clip)
    with pytest.raises(SystemExit):
        start(clip, *more)
    assert says in " ".join(capsys.readouterr().err.split())
