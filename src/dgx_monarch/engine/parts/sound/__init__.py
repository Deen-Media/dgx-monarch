"""The sound coder: from stereo samples to one latent for every 1,024 of them, and back.

This package loads no torch by itself, so a planner can ask it for sizes and costs.

- ``sizes``: the layers as a table, with their weight names, and how far one result looks
- ``published``: the numbers of the one published model. The only module that holds them
- ``costs``: bytes and arithmetic work, as formulas for the planner
- ``waves``: the convolution layers, run in groups and in pieces
- ``rows``: the two transformer layers in front of the decoder
- ``coder``: decoder, encoder, and the published scale of the latents
- ``checks``: whether a file holds the values that the part relies on
- ``opcodes``, ``torch_zip``: the published .pyt file, read without building anything from it
- ``samples``: to 16-bit samples, another sample rate, one channel to two, the fill at the end
- ``wav``: WAV files, written and read

A pass is one sound through one half of the coder, however many pieces it is cut into.
"""
