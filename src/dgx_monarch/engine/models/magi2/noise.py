"""The noise a clip starts from. Chapter 14 of the specification."""
from __future__ import annotations

import torch

from .choices import AROUND_FIRST, Around

OUR_RULE = "magi2 noise 1: CPU, FP32, one generator, picture [channels, slices, rows, columns], then sound [channels, rows]"


def start_noise(
    seed: int, picture: tuple[int, int, int, int], sound: tuple[int, int], choices: Around = AROUND_FIRST
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw standard normal numbers for ``picture`` and ``sound``, S-NOISE-1, in the order of S-NOISE-3.

    The other orders and the GPU generator exist only to meet a recorded run of another program, S-NOISE-2.
    """
    device = torch.device(choices.noise_device)
    first = torch.Generator(device).manual_seed(seed)
    second = first if choices.noise_generators == "one" else torch.Generator(device).manual_seed(seed)
    shapes = {"picture": picture, "sound": sound if choices.noise_sound == "channels first" else sound[::-1]}
    order = ("picture", "sound") if choices.noise_first == "picture" else ("sound", "picture")
    drawn = {
        name: torch.randn(shapes[name], generator=generator, device=device, dtype=torch.float32).cpu()
        for name, generator in zip(order, (first, second), strict=True)
    }
    if choices.noise_sound == "rows first":
        drawn["sound"] = drawn["sound"].T.contiguous()
    return drawn["picture"], drawn["sound"]


def rule_name(choices: Around = AROUND_FIRST) -> str:
    """Return the name of the noise rule for the clip record."""
    asked = (choices.noise_device, choices.noise_first, choices.noise_sound, choices.noise_generators)
    first = AROUND_FIRST
    if asked == (first.noise_device, first.noise_first, first.noise_sound, first.noise_generators):
        return OUR_RULE
    return f"magi2 noise, another program's order: {', '.join(asked)}"
