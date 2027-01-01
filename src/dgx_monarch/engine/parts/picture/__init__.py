"""Two picture coders: a slow one that looks back in time, and a fast decoder that works in windows.

This package loads no torch by itself, so a planner can ask it for sizes and costs.

- ``sizes``: the sizes of both coders and the statistics of the latent
- ``published``: the published numbers. The only module that names the models
- ``chain``: every layer in order, with the names and shapes of its tensors
- ``names``: the second set of names under which the first coder is published
- ``windows``: which slices each window of the fast decoder takes, and who decodes which
- ``costs``: bytes and arithmetic work, as formulas for the planner
- ``layers``: the operations that both coders share
- ``coder``: encoder and decoder of the first coder
- ``window_decoder``: the fast decoder
- ``tiles``: a cut in height and width, which is not exact
- ``latents``: into the space of the network and back
- ``geometry``: sizes, cuts and choices of frames in front of the encoder
- ``frames``: from a user's picture to the encoder, and from decoded values to 8 bits

A window of the fast decoder is one pass over its weights. So is a group of slices
in the other coder.
"""
