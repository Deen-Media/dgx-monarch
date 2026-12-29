"""Headless custom-node preloading logs why it loaded nothing."""
from __future__ import annotations

import re
import sys
import types

import pytest

from dgx_monarch.actor import comfy_custom_nodes, worker_switches

_SWITCH_FILE = worker_switches.FILE  # read here: conftest.py names another file while a test runs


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


def test_the_skip_hint_followed_to_the_letter_leaves_the_pack_out(tmp_path, monkeypatch, isolated_environ):
    """A managed unit clears its environment, so the hint names the one file a Worker reads."""
    home, packs, order = tmp_path / "home", tmp_path / "packs", []
    packs.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(worker_switches, "FILE", _SWITCH_FILE)
    monkeypatch.delenv("DGXM_SKIP_NODE_PACKS", raising=False)
    _fake_comfy_nodes(monkeypatch, order)
    _packs_dir(packs, monkeypatch, order, names=("my pack (old)", "pack_a", "pack_b"))
    hint = comfy_custom_nodes.preload_failure_hint(RuntimeError("pack initialization failed"))
    line, file, mode = re.search(
        r"write (\S+=)<the pack's folder name> into ~/(\S+) .*give that file mode (\d+)", hint).groups()
    (home / file).parent.mkdir(parents=True)
    (home / file).write_text(f"{line}pack_a, my pack (old)\n")
    (home / file).chmod(0o664)  # what a login whose umask is 0002 writes
    (home / file).chmod(int(mode, 8))

    assert worker_switches.apply() == (), "leaving a pack out is no diagnosis"
    try:
        comfy_custom_nodes.load_custom_node_modules()
    finally:
        sys.modules.pop(str(packs / "pack_b").replace(".", "_x_"), None)
    assert order == ["public apis", "extras", "pack_b"]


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


def _policy_build(monkeypatch, *, required=True, start=None, refusal=None):
    """A ComfyUI build with a pack policy, as app/governance.py ships it; the calls it took."""
    calls: list[str] = []
    governance = types.ModuleType("app.governance")
    governance.GOVERNANCE_REQUIRED = required

    def initialize():
        calls.append("initialize")
        if start is not None:
            raise start

    def pack_refusal(module_path):
        name = module_path.rsplit("/", 1)[-1]
        calls.append(f"ask {name}")
        return None if refusal is None else refusal(name)

    def pack_module_spec(name, path):
        calls.append(f"spec {path.rsplit('/', 2)[-2]}")
        return comfy_custom_nodes.importlib.util.spec_from_file_location(name, path)

    governance.initialize, governance.pack_refusal = initialize, pack_refusal
    governance.pack_module_spec = pack_module_spec
    app = types.ModuleType("app")
    app.governance = governance
    app.__path__ = []
    monkeypatch.setitem(sys.modules, "app", app)
    monkeypatch.setitem(sys.modules, "app.governance", governance)
    return calls


def _load_two_packs(tmp_path, monkeypatch):
    """The packs that ran, and the Worker's lines at each level."""
    order: list[str] = []
    said: dict[str, list[str]] = {"info": [], "warning": [], "error": []}
    for level, lines in said.items():
        monkeypatch.setattr(comfy_custom_nodes.log, level, lambda fmt, *a, _lines=lines: _lines.append(fmt % a))
    _fake_comfy_nodes(monkeypatch, order)
    _packs_dir(tmp_path, monkeypatch, order)
    try:
        comfy_custom_nodes.load_custom_node_modules()
    finally:
        for name in ("pack_a", "pack_b"):
            sys.modules.pop(str(tmp_path / name).replace(".", "_x_"), None)
    return [name for name in order if name.startswith("pack")], said


def test_a_pack_the_comfyui_build_refuses_does_not_load_in_a_worker(tmp_path, monkeypatch):
    calls = _policy_build(monkeypatch, refusal=lambda name: "pack_a is not permitted." if name == "pack_a" else None)
    loaded, said = _load_two_packs(tmp_path, monkeypatch)
    assert loaded == ["pack_b"]
    assert calls == ["initialize", "ask pack_a", "ask pack_b", "spec pack_b"]
    assert said["warning"] == ["pack_a is not permitted. This Worker does not load it either."]


def _no_digest(_name):
    raise ImportError("No module named 'blake3'")


@pytest.mark.parametrize("build", [
    pytest.param({"start": SystemExit(1)}, id="a policy ComfyUI would not start under"),
    pytest.param({"start": RuntimeError("unreadable")}, id="a policy that does not load"),
    pytest.param({"refusal": _no_digest}, id="a pack it cannot measure"),
])
def test_no_pack_loads_when_a_required_policy_cannot_be_asked(tmp_path, monkeypatch, build):
    _policy_build(monkeypatch, **build)
    loaded, said = _load_two_packs(tmp_path, monkeypatch)
    assert loaded == [] and len(said["error"]) == 1
    assert "requires its organization's custom-node policy" in said["error"][0]


def test_a_stock_build_is_asked_nothing(tmp_path, monkeypatch):
    calls = _policy_build(monkeypatch, required=False, refusal=lambda _name: "refused")
    loaded, said = _load_two_packs(tmp_path, monkeypatch)
    assert loaded == ["pack_a", "pack_b"] and calls == []
    assert said["info"] == ["preloaded 2 custom node pack(s) for by-reference deserialization"]


def test_a_comfyui_without_the_policy_module_loads_every_pack(tmp_path, monkeypatch):
    app = types.ModuleType("app")
    app.__path__ = []
    monkeypatch.setitem(sys.modules, "app", app)
    monkeypatch.delitem(sys.modules, "app.governance", raising=False)
    loaded, said = _load_two_packs(tmp_path, monkeypatch)
    assert loaded == ["pack_a", "pack_b"] and said["error"] == []
