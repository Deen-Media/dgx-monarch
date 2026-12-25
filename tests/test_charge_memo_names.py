"""The loader's memo of charged driver models tells two files of one name apart.

A second loader node credits the driver models an earlier one charged
(``loader_graph._CHARGED_STACK_ARTIFACTS``). The memo was keyed by the file's
base name, so a larger file of the same name in another folder took the
smaller one's credit and was charged nothing until the driver next unloaded.
It is keyed now by the name the loader widget shows, the path relative to the
model folder, which is what ComfyUI resolves; the twin search reads the same.

CPU only: file sizes are stubbed by name.
"""
from __future__ import annotations

import pytest

from dgx_monarch.nodes import loader_graph

GIB = 2 ** 30
SIZES = {"small/te.safetensors": 5 * GIB, "large/te.safetensors": 9 * GIB}


@pytest.fixture(autouse=True)
def _sizes(monkeypatch):
    monkeypatch.setattr(loader_graph, "_artifact_bytes", lambda _folders, name: SIZES.get(name, 0))
    loader_graph.reset_charged_artifacts()
    yield
    loader_graph.reset_charged_artifacts()


def _encoder(name: str) -> loader_graph.DriverStackTerms:
    return loader_graph.driver_stack_terms(
        {"4": {"class_type": "CLIPLoader", "inputs": {"clip_name": name, "type": "wan"}}})


def test_a_file_of_the_same_name_in_another_folder_takes_no_credit():
    loader_graph.note_stack_charged(_encoder("small/te.safetensors"))
    larger = loader_graph.credited_terms(_encoder("large/te.safetensors"))
    assert not larger.credited and larger.te_bytes == _encoder("large/te.safetensors").te_bytes > 9 * GIB
    again = loader_graph.credited_terms(_encoder("small/te.safetensors"))
    assert again.credited and again.te_bytes == 0, "the file charged before is still credited"


def test_the_charged_names_are_the_names_the_loader_widget_shows():
    assert _encoder("large/te.safetensors").models == ("large/te.safetensors",)
