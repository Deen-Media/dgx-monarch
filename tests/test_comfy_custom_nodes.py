"""Headless custom-node preloading logs why it loaded nothing."""
from __future__ import annotations

import sys
import types

import pytest

from dgx_monarch.actor import comfy_custom_nodes


def _capture_info(monkeypatch) -> list[str]:
    messages: list[str] = []

    def record(message: str, *args) -> None:
        messages.append(message % args)

    monkeypatch.setattr(comfy_custom_nodes.log, "info", record)
    return messages


def test_explicit_custom_node_opt_out_is_visible(monkeypatch):
    messages = _capture_info(monkeypatch)
    monkeypatch.setenv("DGXM_NO_CUSTOM_NODES", "1")

    comfy_custom_nodes.load_custom_node_modules()

    assert messages == ["custom node preload disabled by DGXM_NO_CUSTOM_NODES"]


@pytest.mark.parametrize("contents", [(), ("ComfyUI-Manager", ".hidden.py")])
def test_empty_or_all_skipped_preload_is_visible(tmp_path, monkeypatch, contents):
    messages = _capture_info(monkeypatch)
    monkeypatch.delenv("DGXM_NO_CUSTOM_NODES", raising=False)
    for name in contents:
        path = tmp_path / name
        if "." in name:
            path.write_text("")
        else:
            path.mkdir()

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_folder_paths = lambda _kind: [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(
        comfy_custom_nodes,
        "ensure_prompt_server_stub",
        lambda: True,
    )

    comfy_custom_nodes.load_custom_node_modules()

    assert messages == [
        "custom node preload found no eligible packs; custom-node directories "
        "were empty or every entry was skipped/disabled"
    ]


def _fake_comfy_nodes(monkeypatch, order: list[str], failed=()):
    """ComfyUI's two start-up steps the worker runs before its packs, recording their order."""
    nodes = types.ModuleType("nodes")

    async def init_public_apis():
        order.append("public apis")

    async def init_builtin_extra_nodes():
        order.append("extras")
        return list(failed)

    nodes.init_public_apis = init_public_apis
    nodes.init_builtin_extra_nodes = init_builtin_extra_nodes
    monkeypatch.setitem(sys.modules, "nodes", nodes)


def _packs_dir(tmp_path, monkeypatch, order: list[str], names=("pack_a", "pack_b")):
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(
            f"import sys\nsys.modules['_order'].append({name!r})\n")
    monkeypatch.setitem(sys.modules, "_order", order)
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_folder_paths = lambda _kind: [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(comfy_custom_nodes, "ensure_prompt_server_stub", lambda: True)
    monkeypatch.delenv("DGXM_NO_CUSTOM_NODES", raising=False)
    for name in names:
        monkeypatch.delitem(sys.modules, str(tmp_path / name).replace(".", "_x_"), raising=False)


def test_comfys_built_in_extras_load_once_before_the_first_pack(tmp_path, monkeypatch):
    """ComfyUI loads comfy_extras before any pack; a pack that imports one relies on it."""
    order: list[str] = []
    _fake_comfy_nodes(monkeypatch, order)
    _packs_dir(tmp_path, monkeypatch, order)
    try:
        comfy_custom_nodes.load_custom_node_modules()
    finally:
        for name in ("pack_a", "pack_b"):
            sys.modules.pop(str(tmp_path / name).replace(".", "_x_"), None)
    assert order == ["public apis", "extras", "pack_a", "pack_b"]


def test_no_pack_to_load_loads_no_extras(tmp_path, monkeypatch):
    order: list[str] = []
    _fake_comfy_nodes(monkeypatch, order)
    _packs_dir(tmp_path, monkeypatch, order, names=())
    comfy_custom_nodes.load_custom_node_modules()
    assert order == []


def test_an_extras_failure_never_stops_the_packs(tmp_path, monkeypatch):
    order: list[str] = []
    warnings: list[str] = []
    nodes = types.ModuleType("nodes")  # a ComfyUI whose loader raises

    async def init_builtin_extra_nodes():
        raise RuntimeError("extras loader broke")

    nodes.init_builtin_extra_nodes = init_builtin_extra_nodes
    monkeypatch.setitem(sys.modules, "nodes", nodes)
    monkeypatch.setattr(comfy_custom_nodes.log, "warning", lambda fmt, *a: warnings.append(fmt % a))
    _packs_dir(tmp_path, monkeypatch, order, names=("pack_a",))
    try:
        comfy_custom_nodes.load_custom_node_modules()
    finally:
        sys.modules.pop(str(tmp_path / "pack_a").replace(".", "_x_"), None)
    assert order == ["pack_a"]
    assert len(warnings) == 1 and "were not loaded before the custom node packs" in warnings[0]
