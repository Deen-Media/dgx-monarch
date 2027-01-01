"""Stored weight formats: one card and one plain, slow reader for each.

A format is described by a ``FormatCard`` and read by a module that holds the
card, ``matches`` and ``slow``. ``registry`` asks every reader and takes the
one that says yes. Who published which files is in the
model's folder, ``engine/models/``.
"""
