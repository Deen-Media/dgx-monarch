"""The engine's kernels, one card for each (``card.py``) and a slow plain twin (``plain.py``).

Importing this package loads neither torch.cuda nor Triton. Each kernel builds
itself at its first call.
"""
