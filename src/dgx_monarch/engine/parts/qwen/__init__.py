"""The reader of text and pictures: a prompt goes in, one row of numbers for each token comes out.

This package loads no torch by itself, so a planner can ask it for sizes and costs.

- ``sizes``: the sizes, read from the published configuration files
- ``published``: what those files leave out. The only module that names the model
- ``costs``: bytes and arithmetic work, as formulas for the planner
- ``tokens``, ``chat``: from a prompt to token ids
- ``pictures``, ``vision``: from pixels to rows
- ``text``, ``layers``, ``memory_rule``, ``rotary``: the text layers
- ``prompt``: all of it in order

A pass is one run over the layers. The token table is asked for by rows only.
"""
