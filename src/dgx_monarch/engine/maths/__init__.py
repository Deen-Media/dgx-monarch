"""The maths of a forward pass behind one interface, plain or fast for each operation.

``contract`` is what model code imports. ``plain`` will run on ``ops`` and is
the truth; the fast side will run on ``kernels`` and be held against it.
``choose`` picks for each operation what the plan names. Importing this package
loads none of them.
"""
