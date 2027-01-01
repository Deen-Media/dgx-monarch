"""The parts around a network: what reads the prompt, and what codes pictures and sound.

A part is plain functions over named tensors. It gets its weights from an object
that answers by name (``weights``), asks layer by layer, for each tensor once per
pass, and drops a layer before the next. So a part never has to fit into memory as
a whole. Its ``costs`` module gives its memory and its work as formulas. ``shapes``
checks a file against the tensors that a part needs.

There are three: the reader of text and pictures, the picture coders, and the sound
coder. Each folder's own ``__init__`` lists its modules.

The core does not import them. A model folder chooses its parts and hands them the
numbers of each part's ``published`` module, the only one that names a model.
"""
