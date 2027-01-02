"""Weights on their way from the drive to the GPU.

``buffers`` holds memory that the drive can fill and the GPU can address,
``slots`` says who may touch which buffer, and ``reader`` fills them. ``fills``
says what one slot takes, ``fill_stream`` reads the fills of a clip ahead of the
GPU, and ``scale_bytes`` looks for scales that are no numbers. ``testfile`` makes
the random file that the measurements read.
"""
