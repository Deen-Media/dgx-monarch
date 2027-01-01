"""The engine: runs one video model across several machines without ComfyUI.

The core here knows no model. Names, sizes and step counts of a model live in
its own folder under ``models/`` and reach the core as data. Engine files
import the engine, the standard library and a short list of leaf modules;
tests/test_engine_boundaries.py holds that list.
"""
