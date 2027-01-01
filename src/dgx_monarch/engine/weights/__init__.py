"""Weights on their way from the drive to the GPU.

``buffers`` holds memory that the drive can fill and the GPU can address,
``slots`` says who may touch which buffer, ``reader`` fills them in order, and
``testfile`` makes the random file that the measurements read.
"""
