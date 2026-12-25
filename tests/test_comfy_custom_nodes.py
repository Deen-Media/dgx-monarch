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


def _failing_pack(tmp_path, monkeypatch, *, prestartup: bool,
                  source: str = "import a_module_only_the_script_provides\n") -> str:
    """The Worker's warning for a pack that fails to import, by default on a module it lacks."""
    warnings: list[str] = []
    _fake_comfy_nodes(monkeypatch, [])
    _packs_dir(tmp_path, monkeypatch, [], names=("pack_a",))
    (tmp_path / "pack_a" / "__init__.py").write_text(source)
    if prestartup:
        (tmp_path / "pack_a" / "prestartup_script.py").write_text(
            "raise AssertionError('a Worker must not run this')\n")
    monkeypatch.setattr(comfy_custom_nodes.log, "warning", lambda fmt, *a: warnings.append(fmt % a))
    comfy_custom_nodes.load_custom_node_modules()
    assert len(warnings) == 1, warnings
    assert "custom node pack pack_a failed to import in the worker" in warnings[0]
    return warnings[0]


def test_a_failed_pack_with_a_prestartup_script_is_told_that_a_worker_does_not_run_it(tmp_path, monkeypatch):
    warning = _failing_pack(tmp_path, monkeypatch, prestartup=True)
    assert "prestartup_script.py, which ComfyUI runs before it loads packs and a Worker does not run" in warning
    assert "python dependency is missing" not in warning


@pytest.mark.parametrize("source, cause", [
    pytest.param("from json import a_name_the_script_adds\n",
                 "the installed json has no a_name_the_script_adds", id="missing name"),
    pytest.param("raise ImportError(\"cannot import name 'a' from partially initialized module 'b'\")\n",
                 "a circular import: b was imported while it was still loading", id="circular import"),
    pytest.param("raise ImportError('libx.so: cannot open shared object file: No such file')\n",
                 "a compiled extension failed to load", id="shared object"),
    pytest.param("raise AttributeError(\"'PromptServer' object has no attribute 'a'\")\n",
                 "the pack uses PromptServer surface", id="server stub"),
])
def test_the_script_is_named_beside_the_cause_the_failure_itself_names(tmp_path, monkeypatch, source, cause):
    warning = _failing_pack(tmp_path, monkeypatch, prestartup=True, source=source)
    script = "this pack has a prestartup_script.py, which ComfyUI runs before it loads packs and a Worker"
    assert cause in warning and warning.index(cause) < warning.index(script)


def test_a_failed_pack_without_one_keeps_the_dependency_hint(tmp_path, monkeypatch):
    warning = _failing_pack(tmp_path, monkeypatch, prestartup=False)
    assert "python dependency is missing" in warning and "prestartup" not in warning


def test_comfys_inner_folder_goes_on_the_path_between_the_extras_and_the_packs(tmp_path, monkeypatch):
    """As in ComfyUI: first on the path when a pack loads, and not yet there for the extras.

    Nothing has imported ComfyUI's ``utils`` package before, so ``comfy/utils.py``
    would answer for it if the folder went on the path first.
    """
    order: list[str] = []
    paths: list[list[str]] = []
    package = tmp_path / "utils" / "__init__.py"
    for path in (package, tmp_path / "comfy" / "utils.py"):
        path.parent.mkdir()
        path.write_text("")
    packs = tmp_path / "custom_nodes"
    packs.mkdir()
    _fake_comfy_nodes(monkeypatch, order)
    _packs_dir(packs, monkeypatch, order, names=("pack_a",))
    (packs / "pack_a" / "__init__.py").write_text(
        "import sys\nimport utils\nsys.modules['_order'].append('pack_a')\n"
        "sys.modules['_paths'].append([*sys.path[:2], utils.__file__])\n")
    monkeypatch.setitem(sys.modules, "_paths", paths)
    sys.modules["folder_paths"].__file__ = str(tmp_path / "folder_paths.py")
    monkeypatch.setitem(sys.modules, "utils", None)  # so that monkeypatch puts back what was there
    del sys.modules["utils"]
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    extras = sys.modules["nodes"].init_builtin_extra_nodes

    async def watched():
        paths.append(list(sys.path))
        return await extras()

    sys.modules["nodes"].init_builtin_extra_nodes = watched
    try:
        comfy_custom_nodes.load_custom_node_modules()
    finally:
        sys.modules.pop(str(packs / "pack_a").replace(".", "_x_"), None)
    assert order == ["public apis", "extras", "pack_a"]
    assert paths[0][0] == str(tmp_path)
    assert paths[1] == [str(tmp_path.resolve() / "comfy"), str(tmp_path), str(package)]
