"""Runs the seam behavioral contracts wherever comfy imports: the comfy-canary
job, or a local run with COMFY_DIR (default ../ComfyUI). Elsewhere
test_seam_contracts_against_comfy skips, because the daily canary workflow
enforces it; the comfy-free tests below run everywhere."""
import ast
import os
import sys
from pathlib import Path

import pytest

from module_location_helpers import from_checkout

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "tests" / "canary" / "comfy_seam_contracts.py"


def _is_comfy_module(name):
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


def _from_checkout(module, comfy_dir):
    """Does this module's file live under the checkout?
    module_location_helpers.from_checkout says why the unprefixed modules a
    real comfy import adds must leave with it."""
    return from_checkout(module, comfy_dir)


def test_seam_contracts_against_comfy():
    preserved_modules = {
        name: module for name, module in sys.modules.items() if _is_comfy_module(name)
    }
    for name in preserved_modules:
        sys.modules.pop(name, None)
    original_path = list(sys.path)
    comfy_dir = os.path.abspath(os.environ.get("COMFY_DIR", "../ComfyUI"))
    if os.path.isdir(comfy_dir) and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    original_argv = sys.argv
    try:
        # comfy.utils reaches comfy.cli_args during import. Ensure the CPU
        # device selection is active before pytest probes that module.
        sys.argv = ["pytest-comfy-seam", "--cpu"]
        options = pytest.importorskip(
            "comfy.options", reason="no ComfyUI on sys.path (canary job covers it)")
        options.enable_args_parsing()
        pytest.importorskip("comfy.utils")
        sys.path.insert(0, str(REPO / "tests" / "canary"))
        from comfy_seam_contracts import main

        main()
    finally:
        sys.argv = original_argv
        # Classify first, then pop: a namespace package's path re-resolves
        # through its parent in sys.modules while it is being read.
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or _from_checkout(module, comfy_dir)]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved_modules)
        sys.path[:] = original_path


# The comfy-free half checks the suite's own shape on every CI matrix entry, so
# a seam that is declared and never called, or a transaction that stops
# asserting, fails before the daily canary runs.


def _suite_tree():
    return ast.parse(SUITE.read_text(), filename=str(SUITE))


def _seam_entries(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if node.target.id != "SEAMS" or not isinstance(node.value, ast.Tuple):
            continue
        for element in node.value.elts:
            assert isinstance(element, ast.Tuple) and len(element.elts) == 2
            name, function = element.elts
            assert isinstance(name, ast.Constant) and isinstance(function, ast.Name)
            yield name.value, function.id
        return
    raise AssertionError("tests/canary/comfy_seam_contracts.py declares no SEAMS table")


def test_top_level_inventory_matches_the_executable_seam_table():
    """The canonical run-order prose must enumerate every SEAMS row exactly."""
    tree = _suite_tree()
    docstring = ast.get_docstring(tree)
    assert docstring is not None
    inventory = docstring.split("The seams, in run order:", 1)[1].split(
        "\n\nRuns in the comfy-canary workflow", 1
    )[0]
    documented = []
    for line in inventory.splitlines():
        number, separator, rest = line.strip().partition(". ")
        if separator and number.isdigit():
            documented.append((int(number), rest.split("  ", 1)[0]))
    executable = [
        (number, name)
        for number, (name, _function) in enumerate(_seam_entries(tree), start=1)
    ]
    assert documented == executable, (
        f"documented seam inventory {documented} != executable table {executable}"
    )


def test_every_declared_seam_names_a_real_transaction_that_asserts():
    tree = _suite_tree()
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    seams = list(_seam_entries(tree))
    assert len(seams) >= 10, (
        "the seam inventory shrank; a seam is only retired when the pack stops "
        f"riding it (docs/DESIGN.md 5.10), got {[name for name, _ in seams]}"
    )
    assert len({name for name, _ in seams}) == len(seams), "duplicate seam names"
    for name, attribute in seams:
        assert name and attribute in functions, f"seam {name!r} names no transaction"
        body = functions[attribute]
        asserts = [node for node in ast.walk(body) if isinstance(node, ast.Assert)]
        assert len(asserts) >= 3, (
            f"seam {name!r} carries {len(asserts)} assertions; a transaction that "
            "does not assert is a green run that proves nothing"
        )
        assert ast.get_docstring(body), f"seam {name!r} does not say what it pins"


def test_every_transaction_written_is_wired_into_the_table():
    """A transaction the SEAMS table never names never runs.

    Under the fix-extends-canary rule (docs/DESIGN.md 5.10) a fix adds a
    transaction; if its SEAMS row is forgotten, the daily canary stays green
    over a contract nobody checks.
    """
    tree = _suite_tree()
    written = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name.startswith("_assert_")
        and node.name.endswith("_seam")
    }
    assert written, "the suite defines no _assert_*_seam transactions"
    wired = {attribute for _name, attribute in _seam_entries(tree)}
    assert written == wired, (
        f"transactions the SEAMS table never runs: {sorted(written - wired)}; "
        f"table rows naming no transaction: {sorted(wired - written)}"
    )


def test_every_seam_failure_names_its_seam():
    """A drift page must say which contract moved, not only that one did."""
    tree = _suite_tree()
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    unnamed = []
    for name, attribute in _seam_entries(tree):
        # The message may be a plain string, an implicit concatenation, or an
        # f-string; ast.unparse flattens all three for one substring test.
        for node in ast.walk(functions[attribute]):
            if isinstance(node, ast.Assert) and node.msg is not None:
                if name.split()[0] not in ast.unparse(node.msg):
                    unnamed.append(f"{attribute}: {ast.unparse(node.msg)[:70]}")
    assert not unnamed, (
        "assertion messages that do not name their seam:\n" + "\n".join(unnamed)
    )


def test_minimax_audio_seam_drives_the_stock_outer_forward_around_the_adapter():
    """Keep the H3 regression behavioral, not a removed-symbol existence check."""
    tree = _suite_tree()
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_assert_minimax_h3_audio_carry_seam"
    )
    source = ast.unparse(function)
    assert "MiniMaxH3Model.forward" in source
    assert "MiniMaxH3Adapter().inject_usp" in source
    assert "model.forward" in source
    assert "torch.allclose" in source and "torch.equal" in source
    assert "MixedLegacyOuter" in source
    assert "partial or mixed ComfyUI update" in source
    assert "time_shift_slope" not in source


# Seam 52's source scan, on synthetic trees: every form a new inference-mode,
# inference-flag or grad-mode read upstream could take must come back as a site,
# so the seam goes red on it. The rows are the review's mutations of a ComfyUI
# copy (2026-11-10), each one written as the smallest file that holds it.


def _mode_scanner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("comfy_seam_contracts_scan", SUITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._inference_mode_sites


MODE_FORMS = {
    "a torch attribute in a method": (
        "comfy/model_base.py",
        "import torch\nclass Lumina2:\n    def extra_conds(self):\n"
        "        return torch.is_inference_mode_enabled()\n",
        {("Lumina2.extra_conds", "is_inference_mode_enabled"): 1}),
    "a renamed from-import": (
        "comfy/model_base.py",
        "from torch import is_inference_mode_enabled as _on\ndef extra_conds():\n"
        "    return _on()\n",
        {("<module>", "is_inference_mode_enabled"): 1}),
    "a bare from-import and its read": (
        "comfy/model_base.py",
        "from torch import is_grad_enabled\ndef process_conds():\n    return is_grad_enabled()\n",
        {("<module>", "is_grad_enabled"): 1, ("process_conds", "is_grad_enabled"): 1}),
    "an alias by assignment": (
        "comfy/model_base.py",
        "import torch\n_on = torch.is_inference_mode_enabled\n",
        {("<module>", "is_inference_mode_enabled"): 1}),
    "torch under another name": (
        "comfy/model_base.py",
        "import torch as _t\ndef extra_conds():\n    return _t.is_inference_mode_enabled()\n",
        {("extra_conds", "is_inference_mode_enabled"): 1}),
    "a tensor's inference flag": (
        "comfy/model_base.py",
        "def extra_conds(cross_attn):\n    return cross_attn.is_inference()\n",
        {("extra_conds", "is_inference"): 1}),
    "a name looked up with getattr": (
        "comfy/model_base.py",
        "import torch\ndef extra_conds():\n"
        "    return getattr(torch, 'is_inference_mode_enabled')()\n",
        {("extra_conds", "is_inference_mode_enabled"): 1}),
    "a decorator": (
        "comfy/utils.py",
        "import torch\n@torch.inference_mode()\ndef tiled():\n    pass\n",
        {("tiled", "inference_mode"): 1}),
    "a directory the first scan left out": (
        "app/__init__.py",
        "import torch\n_X = torch.is_inference_mode_enabled\n",
        {("<module>", "is_inference_mode_enabled"): 1}),
    "the executor package": (
        "comfy_execution/graph_utils.py",
        "def _mode():\n    import torch\n    return torch.inference_mode\n",
        {("_mode", "inference_mode"): 1}),
}


@pytest.mark.parametrize("form", sorted(MODE_FORMS))
def test_the_inference_mode_scan_finds_every_read_form(tmp_path, form):
    relative, source, sites = MODE_FORMS[form]
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text(source)
    found = _mode_scanner()(tmp_path)
    assert found == {(relative, scope, name): count for (scope, name), count in sites.items()}


def test_the_inference_mode_scan_skips_tests_packs_and_data_folders(tmp_path):
    read = "import torch\n_X = torch.is_inference_mode_enabled\n"
    for relative in ("tests/a.py", "tests-unit/b.py", "custom_nodes/pack/c.py", "models/d.py",
                     "input/e.py", "output/f.py", "user/g.py", "temp/h.py", ".ci/i.py",
                     "comfy/tests/j.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(read)
    (tmp_path / "comfy" / "kept.py").write_text(read)
    assert _mode_scanner()(tmp_path) == {("comfy/kept.py", "<module>", "is_inference_mode_enabled"): 1}


def test_a_broken_seam_stops_no_later_seam(monkeypatch, capsys):
    """One run names every broken seam: the seams after a broken one still
    run, and the run fails at the end naming each, raised from the first."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("comfy_seam_contracts_main", SUITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ran = []

    def seam(name, moved):
        def check():
            ran.append(name)
            if moved:
                raise AssertionError(f"{name} moved")
        return check

    monkeypatch.setattr(module, "_ensure_comfy", lambda: None)
    monkeypatch.setattr(module, "_ensure_repo", lambda: None)
    monkeypatch.setattr(module, "SEAMS", tuple(
        (name, seam(name, moved)) for name, moved in
        (("first", False), ("second", True), ("third", False), ("fourth", True))))
    with pytest.raises(RuntimeError) as caught:
        module.main()
    assert ran == ["first", "second", "third", "fourth"]
    assert str(caught.value) == "comfy seam contract broken (2 of 4 seams): second, fourth"
    assert isinstance(caught.value.__cause__, AssertionError)
    assert str(caught.value.__cause__) == "second moved"
    out, err = capsys.readouterr()
    assert "seam ok: third" in out and "seam BROKEN: fourth" in out
    assert "comfy seam behavioral contracts green" not in out
    assert "second moved" in err and "fourth moved" in err


def _suite_module(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, SUITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_checkout(root, version_source):
    """A checkout with comfy/quant_ops.py and, unless None, a root comfyui_version.py."""
    import types

    (root / "comfy").mkdir(parents=True)
    (root / "comfy" / "quant_ops.py").write_text("QUANT_ALGOS = {}\n")
    if version_source is not None:
        (root / "comfyui_version.py").write_text(version_source)
    quant_ops = types.ModuleType("comfy.quant_ops")
    quant_ops.__file__ = str(root / "comfy" / "quant_ops.py")
    return quant_ops


@pytest.mark.parametrize("source,reported", [
    ('# generated\n__version__ = "0.47.0"\n', "0.47.0"),
    ('__version__ = "0.45.0"\n', "0.45.0"),
    (None, None),                                       # no comfyui_version.py
    ("__version__ = get_version()\n", None),            # not a plain string literal
    ("__version__ = 47\n", None),
    ('__version__ = "0.46.3"\n__version__ = read()\n', None),  # the last assignment wins
    ('__version__ = "0.47.0\n', None),                  # a syntax error
])
def test_the_seam_reads_the_version_the_checkout_itself_reports(tmp_path, source, reported):
    """The weight-only seam excuses a missing format by the version this
    ComfyUI reports, so the reader must answer for the checkout the seam
    imported comfy.quant_ops from: its root comfyui_version.py, and nothing
    when that file is missing or holds no plain string."""
    suite = _suite_module("comfy_seam_contracts_version")
    assert suite._comfy_reported_version(_fake_checkout(tmp_path / "checkout", source)) == reported


def test_a_stale_comfyui_version_elsewhere_does_not_answer_for_the_checkout(tmp_path, monkeypatch):
    import types

    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / "comfyui_version.py").write_text('__version__ = "0.46.3"\n')
    monkeypatch.syspath_prepend(str(stale))
    module = types.ModuleType("comfyui_version")
    module.__version__ = "0.46.3"
    monkeypatch.setitem(sys.modules, "comfyui_version", module)
    suite = _suite_module("comfy_seam_contracts_stale")
    quant_ops = _fake_checkout(tmp_path / "checkout", '__version__ = "0.47.0"\n')
    assert suite._comfy_reported_version(quant_ops) == "0.47.0"


def _algos(*, drop=()):
    from dgx_monarch.adapters import int8_linear_layout

    algos = {name: {"comfy_tensor_layout": layout, "quantize_input": False}
             for name, layout in int8_linear_layout.WEIGHT_ONLY_FORMATS.items() if name not in drop}
    algos["float8_e4m3fn"] = {"comfy_tensor_layout": "TensorCoreFP8E4M3Layout"}
    return algos


_LATE_W3 = {"w3a8_int8": "0.48.0", "w5a8_int8": "0.47.0"}
_W6_AHEAD = {"w6a8_int8": "0123456789abcdef0123456789abcdef01234567"}


@pytest.mark.parametrize("target,version,drop,first,ahead,fails", [
    # The unchanged table: the release and master that list both formats,
    # and an older master that reports 0.46.0 and lists them.
    ("release", "0.47.0", (), None, None, None),
    ("master", "0.47.0", (), None, None, None),
    ("master", "0.46.0", (), None, None, None),
    (None, "0.46.0", (), None, None, None),
    # A supported ComfyUI older than 0.47.0 goes without them, as a user runs
    # the seam script (no target) or as master. It cannot be the newest
    # release, which the release entry tests, since 0.47.0 is out.
    ("master", "0.45.0", ("w3a8_int8", "w5a8_int8"), None, None, None),
    (None, "0.46.3", ("w3a8_int8", "w5a8_int8"), None, None, None),
    # At or past 0.47.0, or with no readable version, a missing format fails.
    ("release", "0.47.0", ("w3a8_int8",), None, None,
     "lists 'w3a8_int8', which this ComfyUI does not know"),
    ("master", "0.48.0", ("w5a8_int8",), None, None,
     "lists 'w5a8_int8', which this ComfyUI does not know"),
    ("master", None, ("w3a8_int8",), None, None, "does not read as X.Y.Z, which excuses nothing"),
    # On the release only, an entry newer than the release fails, whether or
    # not the release lists the format.
    ("release", "0.47.0", (), _LATE_W3, None, "names a later first release ({'w3a8_int8': '0.48.0'})"),
    ("release", "0.47.0", ("w3a8_int8",), _LATE_W3, None,
     "names a later first release ({'w3a8_int8': '0.48.0'})"),
    ("master", "0.47.0", (), _LATE_W3, None, None),
    ("release", "0.46.0", (), None, None, "names a later first release"),
    ("release", None, (), None, None, "does not read as X.Y.Z, so FORMATS_FIRST_RELEASED"),
    ("release", "0.47.0", (), {"w3a8_int8": "0.47", "w5a8_int8": "0.47.0"}, None,
     "FORMATS_FIRST_RELEASED must name formats"),
    # The ahead-list tripwire, with one of the table's formats moved onto that
    # list: the release that lists it fails, naming the entry to move; master
    # that lists it passes; and both entries pass where ComfyUI lacks it.
    ("release", "0.47.0", (), None, _W6_AHEAD,
     "now lists ['w6a8_int8'], so move each from FORMATS_AHEAD_OF_A_RELEASE to FORMATS_FIRST_RELEASED"),
    ("master", "0.47.0", (), None, _W6_AHEAD, None),
    ("release", "0.47.0", ("w6a8_int8",), None, _W6_AHEAD, None),
    ("master", "0.47.0", ("w6a8_int8",), None, _W6_AHEAD, None),
    ("master", None, ("w6a8_int8",), None, _W6_AHEAD, None),
])
def test_the_weight_only_tables_against_a_comfyui(monkeypatch, capsys, target, version, drop, first,
                                                   ahead, fails):
    """The table checks of the weight-only seam, comfy-free, against fake
    QUANT_ALGOS: what each ComfyUI may go without, the release entry's check
    that no first release is later than the release, and the release entry's
    tripwire for a format still on the ahead list once the release lists it."""
    from types import MappingProxyType

    from dgx_monarch.adapters import int8_linear_layout

    if first is not None:
        monkeypatch.setattr(int8_linear_layout, "FORMATS_FIRST_RELEASED", MappingProxyType(first))
    if ahead is not None:
        monkeypatch.setattr(int8_linear_layout, "FORMATS_AHEAD_OF_A_RELEASE", MappingProxyType(ahead))
    suite = _suite_module("comfy_seam_contracts_tables")
    algos = _algos(drop=drop)
    if fails is None:
        listed = suite._hold_weight_only_tables(algos, version, target)
        assert set(listed) == set(int8_linear_layout.WEIGHT_ONLY_FORMATS) - set(drop)
        assert capsys.readouterr().out.count("so its row does not run here") == len(drop)
    else:
        with pytest.raises(AssertionError) as caught:
            suite._hold_weight_only_tables(algos, version, target)
        assert fails in " ".join(str(caught.value).split())


# The convert_lora trigger seam, comfy-free, against a stand-in comfy package: the
# bake price reads a converter as a rename only in one exact form, and every
# other form of the Wan Fun converter, or of its branch, fails the seam.

_STAND_IN_UTILS = '''def state_dict_prefix_replace(state_dict, replace_prefix, filter_keys=False):
    out = {} if filter_keys else state_dict
    for old, new in replace_prefix.items():
        for key in [key for key in state_dict if key.startswith(old)]:
            out[new + key[len(old):]] = state_dict.pop(key)
    return out
'''

_STAND_IN_HEADER = '''import functools
import sys
import types

import comfy.utils


def _promote(sd):
    return {("diffusion_model.patch_embedding.set_weight" if k == "patch_embedding.weight" else k): v
            for k, v in sd.items()}


def _promoting(converter):
    return lambda sd: converter(_promote(sd))


def _kept(converter):
    return converter


class _Converter:
    def __call__(self, sd):
        return _promote(sd)


_FAKE = types.SimpleNamespace(utils=types.SimpleNamespace(state_dict_prefix_replace=lambda sd, table: _promote(sd)))
_TABLE = {"lora_unet__": "lora_unet_"}


def convert_whole(sd):
    return {"diffusion_model." + k: v for k, v in sd.items()}


'''

_WAN = 'return comfy.utils.state_dict_prefix_replace(sd, {"lora_unet__": "lora_unet_"})'
_WAN_DEF = "def convert_lora_wan_fun(sd):\n    " + _WAN + "\n"
_WAN_CALL = "return convert_lora_wan_fun(sd)"
_WAN_TEST = '"lora_unet__blocks_0_cross_attn_k.lora_down.weight" in sd'
_OTHER = ('\n\ndef _other(sd):\n    return comfy.utils.state_dict_prefix_replace(_promote(sd), '
          '{"lora_unet__": "lora_unet_"})\n\n\n')
_PRICED_WHOLE = "lora convert trigger seam: convert_lora triggers on"
_BRANCH = "returns no converter called on sd alone"

# form: (the one edit to the stand-in lora_convert.py as (old, new), or None; how the
# classifier reads the Wan Fun converter; the seam's failure, or None)
_END = "    return sd\n"
CONVERT_FORMS = {
    "the control": (None, "rename", None),
    "a docstring": ((_WAN_DEF, _WAN_DEF.replace(":\n", ':\n    """Wan Fun files."""\n', 1)), "rename", None),
    "another parameter name": ((_WAN_DEF, _WAN_DEF.replace("(sd", "(state")), "rename", None),
    "a docstring on convert_lora": (("def convert_lora(sd):\n", 'def convert_lora(sd):\n    """Dispatch."""\n'),
                                    "rename", None),
    # The converter: anything but the one form reads whole, which the pin refuses.
    "a helper inside the prefix replace": ((_WAN, _WAN.replace("(sd,", "(_promote(sd),")), "whole", _PRICED_WHOLE),
    "a walrus inside the prefix replace": ((_WAN, _WAN.replace("(sd,", "((sd := _promote(sd)),")), "whole",
                                           _PRICED_WHOLE),
    "a star argument to the prefix replace": ((_WAN, _WAN.replace("(sd,", "(*[sd],")), "whole", _PRICED_WHOLE),
    "a keyword to the prefix replace": ((_WAN, _WAN.replace("})", "}, filter_keys=False)")), "whole",
                                        _PRICED_WHOLE),
    "keys filtered": ((_WAN, _WAN.replace("})", "}, True)")), "whole", _PRICED_WHOLE),
    "a nested call in the table": ((_WAN, _WAN.replace('"lora_unet_"}', 'str("lora_unet_")}')), "whole",
                                   _PRICED_WHOLE),
    "a double-star entry in the table": ((_WAN, _WAN.replace('{"', '{**_EXTRA, "')), "whole", _PRICED_WHOLE),
    "a table by name": ((_WAN, _WAN.replace('{"lora_unet__": "lora_unet_"}', "_TABLE")), "whole", _PRICED_WHOLE),
    "an empty table": ((_WAN, _WAN.replace('{"lora_unet__": "lora_unet_"}', "{}")), "whole", _PRICED_WHOLE),
    "a rename onto another name": ((_WAN, _WAN.replace('"lora_unet_"}', '"diffusion_model."}')), "whole",
                                   _PRICED_WHOLE),
    # The one validated table only: pairs the mapping cannot tell apart still read whole.
    "a lone pair the mapping cannot tell apart": ((_WAN, _WAN.replace('"lora_unet_"}', '"lora.unet."}')), "whole",
                                                  _PRICED_WHOLE),
    "a second pair that makes a set patch": (
        (_WAN, _WAN.replace('"lora_unet_"}', '"lora_unet_", "diffusion_model.patch_embedding.set.weight": '
                                             '"diffusion_model.patch_embedding.set_weight"}')), "whole", _PRICED_WHOLE),
    "the table's pair twice": ((_WAN, _WAN.replace('"lora_unet_"}', '"lora_unet_", "lora_unet__": "lora_unet_"}')),
                               "whole", _PRICED_WHOLE),
    "a statement before the return that changes sd in place": (
        (_WAN_DEF, _WAN_DEF.replace(":\n", ":\n    sd.update(_promote(sd))\n", 1)), "whole", _PRICED_WHOLE),
    "the prefix replace through another object's utils": ((_WAN, _WAN.replace("comfy.utils.", "_FAKE.utils.")),
                                                          "whole", _PRICED_WHOLE),
    "the prefix replace by another spelling": ((_WAN, _WAN.replace("_replace(", "_replace.__call__(")), "whole",
                                               _PRICED_WHOLE),
    "two statements": ((_WAN_DEF, _WAN_DEF.replace(":\n", ":\n    sd = _promote(sd)\n", 1)), "whole",
                       _PRICED_WHOLE),
    "a second return": ((_WAN_DEF, _WAN_DEF.replace(":\n", ':\n    if "patch_embedding.weight" in sd:\n'
                                                      "        return _promote(sd)\n", 1)), "whole", _PRICED_WHOLE),
    "a default": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd={})")), "whole", _PRICED_WHOLE),
    "a positional-only parameter": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(promote, /, sd)")), "whole",
                                    _PRICED_WHOLE),
    "a star parameter": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd, *rest)")), "whole", _PRICED_WHOLE),
    "a keyword-only parameter": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd, *, promote=_promote)")), "whole",
                                 _PRICED_WHOLE),
    "a double-star parameter": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd, **extra)")), "whole", _PRICED_WHOLE),
    "a second parameter": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd, promote)")), "whole", _PRICED_WHOLE),
    "an annotation": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd: dict)")), "whole", _PRICED_WHOLE),
    "a return annotation": ((_WAN_DEF, _WAN_DEF.replace("(sd)", "(sd) -> dict")), "whole", _PRICED_WHOLE),
    "a decorator": ((_WAN_DEF, "@_promoting\n" + _WAN_DEF), "whole", _PRICED_WHOLE),
    "an identity decorator": ((_WAN_DEF, "@_kept\n" + _WAN_DEF), "whole", _PRICED_WHOLE),
    "an async def": ((_WAN_DEF, "async " + _WAN_DEF), "whole", _PRICED_WHOLE),
    "a def inside a module-level block": ((_WAN_DEF, "if True:\n    " + _WAN_DEF.replace("\n", "\n    ").rstrip(" ")),
                                          "whole", _PRICED_WHOLE),
    "a callable object bound to the name": ((_WAN_DEF, _WAN_DEF + "\n\nconvert_lora_wan_fun = _Converter()\n"),
                                            "whole", _PRICED_WHOLE),
    "an object that carries the def's code and globals": (
        (_WAN_DEF, _WAN_DEF + "\n\nclass _Mimic:\n    def __init__(self, function):\n"
                              "        self.__globals__, self.__code__ = function.__globals__, function.__code__\n\n"
                              "    def __call__(self, sd):\n        return _promote(sd)\n\n\n"
                              "convert_lora_wan_fun = _Mimic(convert_lora_wan_fun)\n"), "whole", _PRICED_WHOLE),
    "a wrapper that keeps the source": ((_WAN_DEF, _WAN_DEF + "\n\nconvert_lora_wan_fun = functools.wraps("
                                         "convert_lora_wan_fun)(_promoting(convert_lora_wan_fun))\n"), "whole",
                                        _PRICED_WHOLE),
    "the same code under other globals": ((_WAN_DEF, _WAN_DEF + "\n\nconvert_lora_wan_fun = types.FunctionType("
                                           'convert_lora_wan_fun.__code__, {**globals(), "comfy": _FAKE})\n'),
                                          "whole", _PRICED_WHOLE),
    "another def bound to the name": ((_WAN_DEF, _WAN_DEF + _OTHER + "convert_lora_wan_fun = _other\n"), "whole",
                                      _PRICED_WHOLE),
    "the def given another def's code": ((_WAN_DEF, _WAN_DEF + _OTHER
                                          + "convert_lora_wan_fun.__code__ = _other.__code__\n"), "whole",
                                         _PRICED_WHOLE),
    "a second def of the name": ((_WAN_DEF, _WAN_DEF + "\n\ndef convert_lora_wan_fun(sd):\n"
                                  "    return _promote(sd)\n"), "whole", _PRICED_WHOLE),
    # The name read two ways: convert_lora's branch calls the module's global, a caller outside reads the attribute.
    "an attribute that hides a promoting global": (
        (_WAN_DEF, _WAN_DEF + "\n\n_PLAIN = convert_lora_wan_fun\nconvert_lora_wan_fun = _promoting(_PLAIN)\n\n\n"
                              "class _Module(types.ModuleType):\n"
                              "    convert_lora_wan_fun = property(lambda self: _PLAIN)\n\n\n"
                              "sys.modules[__name__].__class__ = _Module\n"), "whole", _PRICED_WHOLE),
    "a promoting attribute over the plain global": (
        (_WAN_DEF, _WAN_DEF + "\n\nclass _Module(types.ModuleType):\n"
                              "    convert_lora_wan_fun = property(lambda self: _promoting(_PLAIN))\n\n\n"
                              "_PLAIN = convert_lora_wan_fun\nsys.modules[__name__].__class__ = _Module\n"), "whole",
        _PRICED_WHOLE),
    "comfy rebound in the module": ((_END, _END + "\n\ncomfy = _FAKE\n"), "whole", _PRICED_WHOLE),
    "comfy.utils replaced on the package": ((_END, _END + "\n\ncomfy.utils = _FAKE.utils\n"), "whole",
                                            _PRICED_WHOLE),
    # A swap that still renames, so only its identity gives it away.
    "the prefix replace swapped in comfy.utils": ((_END, _END + "\n\n_REAL = comfy.utils.state_dict_prefix_replace\n"
                                                   "_SWAP = functools.wraps(_REAL)(lambda sd, table: "
                                                   "_promote(_REAL(sd, table)))\n"
                                                   "del _SWAP.__wrapped__\n"
                                                   "comfy.utils.state_dict_prefix_replace = _SWAP\n"), "whole",
                                                  _PRICED_WHOLE),
    # convert_lora: the converter still reads as a rename, but its branch does more.
    "the branch wraps sd in a helper": ((_WAN_CALL, "return convert_lora_wan_fun(_promote(sd))"), "rename",
                                        _BRANCH),
    "a walrus in the branch call": ((_WAN_CALL, "return convert_lora_wan_fun(sd := _promote(sd))"), "rename",
                                    _BRANCH),
    "a star argument in the branch call": ((_WAN_CALL, "return convert_lora_wan_fun(*[sd])"), "rename", _BRANCH),
    "a keyword in the branch call": ((_WAN_CALL, "return convert_lora_wan_fun(sd=sd)"), "rename", _BRANCH),
    "a keyword beside sd in the branch call": ((_WAN_CALL, "return convert_lora_wan_fun(sd, promote=True)"),
                                               "rename", _BRANCH),
    "a second argument in the branch call": ((_WAN_CALL, "return convert_lora_wan_fun(sd, _promote(sd))"),
                                             "rename", _BRANCH),
    "an else on a branch": ((_WAN_CALL, _WAN_CALL + "\n    else:\n        sd = _promote(sd)"), "rename",
                            "beside its key-in-sd branches"),
    "sd rebound before the branches": (("def convert_lora(sd):\n", "def convert_lora(sd):\n    sd = _promote(sd)\n"),
                                       "rename", "beside its key-in-sd branches"),
    "a walrus in a trigger test": ((_WAN_TEST, _WAN_TEST.replace(" in sd", " in (sd := _promote(sd))")), "rename",
                                   "which is no set of key-in-sd terms"),
    "a trigger tested on another dict": ((_WAN_TEST, _WAN_TEST.replace(" in sd", " in _promote(sd)")), "rename",
                                         "which is no set of key-in-sd terms"),
    "convert_lora returns more than sd": ((_END, "    return _promote(sd)\n"), "rename",
                                          "does not end by returning sd unchanged"),
    "convert_lora wrapped": ((_END, _END + "\n\nconvert_lora = functools.wraps(convert_lora)("
                              "_promoting(convert_lora))\n"), "rename", "is no plain one-parameter def"),
}


def _stand_in_convert(edit):
    """A comfy/lora_convert.py with convert_lora's trigger sets in the bake price's order: the
    "rename" set calls the Wan Fun converter, every other set one that adds a prefix."""
    from dgx_monarch.capacity_lora_bake import _CONVERT_LORA_TRIGGERS

    branches = "".join(
        "    if {}:\n        return {}(sd)\n".format(" and ".join(f'"{key}" in sd' for key in trigger),
                                                     "convert_lora_wan_fun" if how == "rename" else "convert_whole")
        for trigger, how in _CONVERT_LORA_TRIGGERS)
    source = _STAND_IN_HEADER + _WAN_DEF + "\n\ndef convert_lora(sd):\n" + branches + "    return sd\n"
    if edit is not None:
        old, new = edit
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


@pytest.fixture
def stand_in_comfy(tmp_path):
    """Loads a stand-in comfy package from text, then puts back the comfy modules loaded before."""
    import importlib

    saved = {name: module for name, module in sys.modules.items() if _is_comfy_module(name)}

    def clear():
        for name in [name for name in sys.modules if _is_comfy_module(name)]:
            del sys.modules[name]

    def load(convert_source, utils_source=_STAND_IN_UTILS):
        root = tmp_path / "checkout"
        (root / "comfy").mkdir(parents=True)
        (root / "comfy" / "__init__.py").write_text("")
        (root / "comfy" / "utils.py").write_text(utils_source)
        (root / "comfy" / "lora_convert.py").write_text(convert_source)
        clear()
        sys.path.insert(0, str(root))
        importlib.invalidate_caches()
        try:
            return importlib.import_module("comfy.lora_convert")
        finally:
            sys.path.remove(str(root))

    clear()
    try:
        yield load
    finally:
        clear()
        sys.modules.update(saved)


@pytest.fixture(scope="module")
def convert_suite():
    return _suite_module("comfy_seam_contracts_convert")


@pytest.mark.parametrize("form", sorted(CONVERT_FORMS))
def test_the_lora_trigger_seam_passes_a_bare_prefix_rename_only(stand_in_comfy, convert_suite, form):
    """A Wan Fun converter, or its branch, that does anything but rename a prefix
    fails the seam, so a set patch it makes can never go unpriced."""
    edit, _treatment, fails = CONVERT_FORMS[form]
    stand_in_comfy(_stand_in_convert(edit))
    if fails is None:
        convert_suite._assert_convert_lora_triggers()
        return
    with pytest.raises(AssertionError) as caught:
        convert_suite._assert_convert_lora_triggers()
    assert fails in str(caught.value)


@pytest.mark.parametrize("form", sorted(CONVERT_FORMS))
def test_the_lora_converter_classifier_reads_rename_for_one_form_only(stand_in_comfy, convert_suite, form):
    edit, treatment, _fails = CONVERT_FORMS[form]
    module = stand_in_comfy(_stand_in_convert(edit))
    assert convert_suite._convert_lora_treatment(module, "convert_lora_wan_fun") == treatment


def test_a_prefix_replace_that_does_more_than_rename_fails_the_lora_trigger_seam(stand_in_comfy, convert_suite):
    """The rename reading rests on comfy.utils' helper only moving keys; one that also adds a patch fails."""
    greedy = _STAND_IN_UTILS.replace("    return out\n", '    out["diffusion_model.x.set_weight"] = None\n'
                                                       "    return out\n")
    module = stand_in_comfy(_stand_in_convert(None), greedy)
    assert convert_suite._convert_lora_treatment(module, "convert_lora_wan_fun") == "whole"
    with pytest.raises(AssertionError, match=_PRICED_WHOLE):
        convert_suite._assert_convert_lora_triggers()
