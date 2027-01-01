"""EAR-VAE 44k: the numbers of the published sound coder, and this project's own choices for it.

The rule numbers belong to the specification of the decoders.
"""
from __future__ import annotations

from .sizes import SoundSizes

# S-SND-3, S-SND-4, S-SND-6.
EAR_44K = SoundSizes(
    sides=2, latent=64, wave=(128, 128, 256, 512, 1024, 2048), strides=(2, 4, 4, 4, 8), dilations=(1, 3, 9),
    kernel=7, last_kernel=3, depth=2, head=32, inner=256, turn_base=10_000.0, norm_eps=1e-5, snake_eps=1e-9)
RATE = 44_100

# S-SND-1: the published file, known by its bytes.
FILE_BYTES = 591_453_838
FILE_SHA256 = "0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5"

# Our choices. Both bound the memory: numbers of weights held at once, and latents in one piece of a long sound.
# A piece is near 1.5 seconds. Another length of the pieces can change the last bits where a kernel rounds otherwise.
HELD_NUMBERS = 4_000_000
PIECE = 64

# S-EAR-9: the filter for another sample rate, a sine under a Hann window. Zero crossings on each side, and the
# edge of the filter as a share of the lower of the two half rates.
CROSSINGS = 6
ROLLOFF = 0.99
