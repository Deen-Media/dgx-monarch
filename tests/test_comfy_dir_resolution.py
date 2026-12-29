"""Unified COMFY_DIR / COMFYUI_DIR checkout resolution across tests and canaries."""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

import real_comfy_helpers
import test_auto_latent_downscale as auto_downscale_mod
import test_bake_equivalence as bake_wrapper
import test_comfy_seam_contracts as seam_wrapper
import test_krea2_comfy_exactness as krea2_exactness
import test_lora_cast_time as lora_cast_wrapper
import test_ltx_comfy_exactness as ltx_exactness
import test_minimax_h3_image_comfy_detection as detection_mod
import test_moss_image_support as moss_support_mod
import test_render_memory_price as render_price_mod
import test_slab_hook_canary as slab_wrapper
from checkout_dir_helpers import (
    COMFY_ENV_VARS,
    DEFAULT_COMFY_DIR,
    ComfyDirError,
    comfy_dir_configured,
    has_comfy_options,
    optional_comfy_dir,
    require_comfy_dir,
    resolve_comfy_dir,
)

REPO = Path(__file__).resolve().parents[1]
CANARY_SCRIPTS = (
    "tests/canary/bake_equivalence_canary.py",
    "tests/canary/comfy_entrypoint_canary.py",
    "tests/canary/comfy_seam_contracts.py",
    "tests/canary/import_canary.py",
    "tests/canary/slab_hook_canary.py",
    "tests/canary/template_widget_canary.py",
    "tests/canary/video_export_canary.py",
)


def _child_env(overrides: dict[str, str | None]) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("COMFY_DIR", "COMFYUI_DIR", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def _make_comfy_checkout(path: Path) -> Path:
    """Create the minimal directory marker ``comfy/options.py`` of a ComfyUI checkout."""
    options = path / "comfy" / "options.py"
    options.parent.mkdir(parents=True, exist_ok=True)
    options.write_text("def enable_args_parsing(enable=True):\n    return None\n", encoding="utf-8")
    return path


def test_accepts_comfy_dir_alone_and_comfyui_dir_alone(tmp_path):
    checkout = _make_comfy_checkout(tmp_path / "ComfyUI")

    assert comfy_dir_configured(env={"COMFY_DIR": str(checkout)}) is True
    assert comfy_dir_configured(env={"COMFYUI_DIR": str(checkout)}) is True
    assert comfy_dir_configured(env={}) is False

    assert require_comfy_dir(env={"COMFY_DIR": str(checkout)}) == checkout
    assert optional_comfy_dir(env={"COMFY_DIR": str(checkout)}) == checkout
    assert require_comfy_dir(env={"COMFYUI_DIR": str(checkout)}) == checkout
    assert optional_comfy_dir(env={"COMFYUI_DIR": str(checkout)}) == checkout


def test_both_set_agree_across_symlinks_and_relative_paths(tmp_path, monkeypatch):
    real_dir = _make_comfy_checkout(tmp_path / "real_comfy")
    link_dir = tmp_path / "link_comfy"
    link_dir.symlink_to(real_dir)
    monkeypatch.chdir(tmp_path)

    env = {"COMFY_DIR": "./link_comfy", "COMFYUI_DIR": str(real_dir)}
    assert require_comfy_dir(env=env) == real_dir
    assert optional_comfy_dir(env=env) == real_dir


def test_symlink_with_parent_traversal_resolves_symlinks_before_dotdot(tmp_path):
    wrong_target = _make_comfy_checkout(tmp_path / "target")
    nest = tmp_path / "nest"
    real_target = _make_comfy_checkout(nest / "target")
    sub = nest / "sub"
    sub.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(sub)

    via_link = str(link / ".." / "target")
    assert wrong_target != real_target
    assert require_comfy_dir(env={"COMFY_DIR": via_link}) == real_target
    assert optional_comfy_dir(env={"COMFY_DIR": via_link, "COMFYUI_DIR": str(real_target)}) == real_target


def test_both_set_pointing_to_different_directories_fail_explicitly(tmp_path):
    first = _make_comfy_checkout(tmp_path / "comfy_a")
    second = _make_comfy_checkout(tmp_path / "comfy_b")
    env = {"COMFY_DIR": str(first), "COMFYUI_DIR": str(second)}

    with pytest.raises(ComfyDirError, match="Conflicting COMFY_DIR"):
        require_comfy_dir(env=env)
    with pytest.raises(ComfyDirError, match="Conflicting COMFY_DIR"):
        optional_comfy_dir(env=env)


def test_unset_uses_default_when_present_and_respects_must_exist(tmp_path):
    default_dir = tmp_path / "default_comfy"
    assert optional_comfy_dir(env={}, default=default_dir) is None
    with pytest.raises(ComfyDirError, match="does not exist"):
        require_comfy_dir(env={}, default=default_dir)

    # An existing non-ComfyUI default directory returns None for optional resolution.
    default_dir.mkdir()
    assert optional_comfy_dir(env={}, default=default_dir) is None
    with pytest.raises(ComfyDirError, match="does not exist"):
        require_comfy_dir(env={}, default=default_dir)

    _make_comfy_checkout(default_dir)
    assert optional_comfy_dir(env={}, default=default_dir) == default_dir
    assert require_comfy_dir(env={}, default=default_dir) == default_dir
    assert resolve_comfy_dir(env={}, default=None, must_exist=False) is None
    assert DEFAULT_COMFY_DIR == "~/ComfyUI"
    assert set(COMFY_ENV_VARS) == {"COMFY_DIR", "COMFYUI_DIR"}


@pytest.mark.parametrize("var_name", COMFY_ENV_VARS)
def test_explicit_non_comfy_directory_fails_instead_of_skipping(tmp_path, var_name):
    empty_dir = tmp_path / "not_comfy"
    empty_dir.mkdir()

    with pytest.raises(ComfyDirError, match="not a ComfyUI checkout"):
        optional_comfy_dir(env={var_name: str(empty_dir)})
    with pytest.raises(ComfyDirError, match="not a ComfyUI checkout"):
        require_comfy_dir(env={var_name: str(empty_dir)})


def test_has_comfy_options_checks_filesystem_without_importing_comfy(tmp_path, monkeypatch):
    preserved = {n: m for n, m in sys.modules.items() if n == "comfy" or n.startswith("comfy.")}
    for n in preserved:
        sys.modules.pop(n, None)
    try:
        empty = tmp_path / "empty"
        empty.mkdir()
        monkeypatch.setattr(sys, "path", [str(empty)])
        assert has_comfy_options(empty) is False
        assert "comfy" not in sys.modules

        checkout = _make_comfy_checkout(tmp_path / "with_comfy")
        (checkout / "comfy" / "__init__.py").write_text("raise RuntimeError('should not import')\n", encoding="utf-8")
        assert has_comfy_options(checkout) is True
        assert "comfy" not in sys.modules
        monkeypatch.setattr(sys, "path", [str(checkout)])
        assert has_comfy_options(None) is True
        assert "comfy" not in sys.modules
    finally:
        sys.modules.update(preserved)


def test_minimax_h3_image_detection_version_helper_returns_comparable_tuple(tmp_path):
    root = _make_comfy_checkout(tmp_path / "comfy_v45")
    (root / "comfyui_version.py").write_text('__version__ = "0.45.0"\n', encoding="utf-8")
    ver = detection_mod._comfy_version(str(root))
    assert ver == (0, 45, 0)
    assert not (ver < (0, 45, 0))

    (root / "comfyui_version.py").write_text('__version__ = "0.44.9"\n', encoding="utf-8")
    older = detection_mod._comfy_version(str(root))
    assert older == (0, 44, 9)
    assert older < (0, 45, 0)

    (root / "comfyui_version.py").unlink()
    assert detection_mod._comfy_version(str(root)) is None
    assert detection_mod._comfy_version(None) is None


def test_standalone_checkout_resolution_files_satisfy_comfy_leak_guard(tmp_path):
    """Standalone runs that actively execute checkout resolution must satisfy conftest's comfy_* guard.

    The checkout names a release below the oldest supported one: only there may a missing stock module skip.
    """
    checkout = _make_comfy_checkout(tmp_path / "minimal_comfy")
    (checkout / "comfy" / "ops.py").write_text("", encoding="utf-8")
    (checkout / "comfyui_version.py").write_text('__version__ = "0.44.1"\n', encoding="utf-8")
    for idx, (nodeid, expected_outcome, expected_reason) in enumerate((
        (
            "tests/test_comfy_dir_resolution.py::test_accepts_comfy_dir_alone_and_comfyui_dir_alone",
            "1 passed",
            None,
        ),
        (
            "tests/test_comfy_version_helpers.py::test_broken_comfy_options_in_default_checkout_errors_instead_of_skipping",
            "6 passed",
            None,
        ),
        (
            "tests/test_cfg_pad_rows.py::test_krea2_runs_a_padded_zeroed_negative_as_stock_runs_it",
            "2 skipped",
            "comfy.ldm.krea2.model",
        ),
        (
            "tests/test_scale_rows_families.py::test_minimax_h3",
            "3 skipped",
            "comfy.ldm.minimax.model",
        ),
    )):
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-rs",
                "-p",
                "no:cacheprovider",
                f"--basetemp={tmp_path / f'bt_standalone_{idx}'}",
                nodeid,
            ],
            cwd=REPO,
            env=_child_env({"COMFYUI_DIR": str(checkout)}),
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        combined = completed.stdout + completed.stderr
        assert completed.returncode == 0, combined
        assert re.search(rf"(?m)^{re.escape(expected_outcome)} in [\d.]+s\b", combined), combined
        if expected_reason is not None:
            assert expected_reason in combined, combined
        assert "leaked" not in combined.lower() or "nanobind" in combined.lower(), combined
        assert "conftest.py" not in combined, combined


def test_wrappers_preserve_sys_modules_when_comfy_dir_config_is_invalid(tmp_path, monkeypatch):
    """Invalid COMFY_DIR / COMFYUI_DIR fails before popping pre-existing sys.modules entries."""
    bad_dir = tmp_path / "not_comfy"
    bad_dir.mkdir()
    sentinel = types.ModuleType("comfy")
    monkeypatch.setitem(sys.modules, "comfy", sentinel)
    monkeypatch.setenv("COMFY_DIR", str(bad_dir))
    monkeypatch.delenv("COMFYUI_DIR", raising=False)

    for fn in (
        seam_wrapper.test_seam_contracts_against_comfy,
        bake_wrapper.test_bake_equivalence_against_comfy,
        slab_wrapper.test_slab_hooks_against_comfy,
    ):
        with pytest.raises(ComfyDirError, match="not a ComfyUI checkout"):
            fn()
        assert sys.modules.get("comfy") is sentinel

    for fixture_fn in (
        lora_cast_wrapper.comfy_cpu,
        krea2_exactness.comfy_krea2,
        ltx_exactness.comfy_ltx,
    ):
        gen = fixture_fn.__wrapped__()
        try:
            with pytest.raises(ComfyDirError, match="not a ComfyUI checkout"):
                next(gen)
        finally:
            gen.close()
        assert sys.modules.get("comfy") is sentinel


def test_broken_comfy_options_fails_instead_of_skipping_across_loaders(tmp_path, monkeypatch):
    """Direct and indirect comfy.options loaders must fail on broken options rather than skipping."""
    broken = _make_comfy_checkout(tmp_path / "broken_comfy")
    (broken / "comfy" / "options.py").write_text("import missing_options_helper_dep\n", encoding="utf-8")
    monkeypatch.delenv("COMFY_DIR", raising=False)
    monkeypatch.delenv("COMFYUI_DIR", raising=False)

    def _expect_import_error(label: str, action) -> None:
        try:
            with pytest.raises(ModuleNotFoundError, match="missing_options_helper_dep"):
                action()
        except pytest.skip.Exception as skipped:
            pytest.fail(f"{label} skipped instead of failing on broken comfy.options: {skipped}")

    monkeypatch.setattr(real_comfy_helpers, "COMFY_DIR", None)
    monkeypatch.setattr(real_comfy_helpers, "optional_comfy_dir", lambda: broken)
    def _run_real_comfy() -> None:
        with real_comfy_helpers.real_comfy("broken-probe"):
            pass
    _expect_import_error("real_comfy_helpers.real_comfy", _run_real_comfy)

    for mod, fixture_name in (
        (krea2_exactness, "comfy_krea2"),
        (ltx_exactness, "comfy_ltx"),
        (auto_downscale_mod, "real_comfy"),
        (moss_support_mod, "real_comfy"),
    ):
        monkeypatch.setattr(mod, "optional_comfy_dir", lambda: broken)
        gen = getattr(mod, fixture_name).__wrapped__()
        try:
            _expect_import_error(f"{mod.__name__}.{fixture_name}", lambda gen=gen: next(gen))
        finally:
            gen.close()

    monkeypatch.setattr(render_price_mod, "optional_comfy_dir", lambda: broken)
    iso = render_price_mod.isolated_comfy_modules.__wrapped__()
    next(iso)
    try:
        _expect_import_error(
            "test_render_memory_price.test_the_bound_mirrors_comfys_own_formula",
            lambda: render_price_mod.test_the_bound_mirrors_comfys_own_formula(monkeypatch, tmp_path, None),
        )
    finally:
        iso.close()


def test_compile_surface_and_kitchen_fail_explicitly_on_incomplete_configured_checkout(tmp_path):
    incomplete = _make_comfy_checkout(tmp_path / "incomplete_comfy")
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / 'bt_incomplete'}",
            "tests/test_compile_surface.py::test_each_familys_comfy_dit_has_blocks_exactly_on_the_compiled_side",
            "tests/test_int8_gemm_kitchen_version.py::test_comfyuis_requirements_pin_a_validated_comfy_kitchen",
        ],
        cwd=REPO,
        env=_child_env({"COMFYUI_DIR": str(incomplete)}),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "lacks comfy/ldm directory" in combined, combined
    assert "lacks requirements.txt" in combined, combined
    assert "skipped" not in combined.splitlines()[-1], combined


@pytest.mark.parametrize("var_name", COMFY_ENV_VARS)
@pytest.mark.parametrize(
    "bad_value",
    ["", "   ", "\t/nonexistent", "/nonexistent ", "bad\npath", "bad\x00path", "bad\x7fpath"],
)
def test_empty_whitespace_or_control_char_values_fail(var_name, bad_value):
    with pytest.raises(ComfyDirError, match="empty or malformed"):
        optional_comfy_dir(env={var_name: bad_value})
    with pytest.raises(ComfyDirError, match="empty or malformed"):
        require_comfy_dir(env={var_name: bad_value})


@pytest.mark.parametrize("var_name", COMFY_ENV_VARS)
def test_nonexistent_or_non_directory_explicit_value_fails(tmp_path, var_name):
    missing = tmp_path / "missing"
    regular_file = tmp_path / "not_a_dir"
    regular_file.write_text("file", encoding="utf-8")

    for target in (missing, regular_file):
        with pytest.raises(ComfyDirError, match="does not exist or is not a directory"):
            optional_comfy_dir(env={var_name: str(target)})
        with pytest.raises(ComfyDirError, match="does not exist or is not a directory"):
            require_comfy_dir(env={var_name: str(target)})


@pytest.mark.parametrize("script", CANARY_SCRIPTS)
def test_direct_canary_scripts_fail_explicitly_on_conflicting_comfy_env(tmp_path, script):
    first = tmp_path / "comfy_one"
    second = tmp_path / "comfy_two"
    first.mkdir()
    second.mkdir()
    completed = subprocess.run(
        [sys.executable, "-B", str(REPO / script)],
        cwd=REPO,
        env=_child_env({"COMFY_DIR": str(first), "COMFYUI_DIR": str(second)}),
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "Conflicting COMFY_DIR" in combined, combined


def test_real_comfy_tests_fail_explicitly_on_conflicting_env_in_one_process(tmp_path):
    first = tmp_path / "comfy_one"
    second = tmp_path / "comfy_two"
    first.mkdir()
    second.mkdir()
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / 'bt'}",
            "tests/test_comfy_seam_contracts.py::test_seam_contracts_against_comfy",
            "tests/test_h3_sigma_shift_comfy.py",
        ],
        cwd=REPO,
        env=_child_env({"COMFY_DIR": str(first), "COMFYUI_DIR": str(second)}),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode != 0
    combined = completed.stdout + completed.stderr
    assert "Conflicting COMFY_DIR" in combined, combined
    assert "skipped" not in combined.splitlines()[-1], combined


def test_partial_load_divergence_uses_unified_comfy_resolution_and_fails_closed(tmp_path, monkeypatch):
    import test_partial_load_divergence as partial_mod

    first = tmp_path / "comfy_one"
    second = tmp_path / "comfy_two"
    (first / "comfy").mkdir(parents=True)
    (first / "comfy" / "options.py").write_text("", encoding="utf-8")
    (second / "comfy").mkdir(parents=True)
    (second / "comfy" / "options.py").write_text("", encoding="utf-8")

    # Conflicting env vars fail explicitly rather than picking one silently.
    monkeypatch.setenv("COMFY_DIR", str(first))
    monkeypatch.setenv("COMFYUI_DIR", str(second))
    try:
        with pytest.raises(ComfyDirError, match="Conflicting COMFY_DIR"):
            partial_mod.test_install_is_world_gated_and_idempotent(monkeypatch)
    except pytest.skip.Exception as exc:
        pytest.fail(f"conflicting COMFY_DIR/COMFYUI_DIR skipped instead of failing: {exc}")

    # Configured non-checkout directory fails explicitly rather than skipping.
    not_checkout = tmp_path / "not_a_checkout"
    not_checkout.mkdir()
    monkeypatch.delenv("COMFY_DIR", raising=False)
    monkeypatch.setenv("COMFYUI_DIR", str(not_checkout))
    try:
        with pytest.raises(ComfyDirError, match="not a ComfyUI checkout"):
            partial_mod.test_install_is_world_gated_and_idempotent(monkeypatch)
    except pytest.skip.Exception as exc:
        pytest.fail(f"configured non-checkout skipped instead of failing: {exc}")

    # Configured checkout missing comfy.patcher_extension fails explicitly rather than skipping.
    monkeypatch.setenv("COMFYUI_DIR", str(first))
    try:
        with pytest.raises(ModuleNotFoundError, match="patcher_extension"):
            partial_mod.test_install_is_world_gated_and_idempotent(monkeypatch)
    except pytest.skip.Exception as exc:
        pytest.fail(f"configured checkout missing comfy.patcher_extension skipped instead of failing: {exc}")


def _is_os_environ_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _const_comfy_var(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and node.value in COMFY_ENV_VARS:
        return str(node.value)
    return None


def test_no_other_test_or_studio_module_reads_comfy_dir_env_directly():
    offenders: list[str] = []
    allowed = {"tests/checkout_dir_helpers.py"}
    for root_name in ("tests", "studio"):
        for path in sorted((REPO / root_name).rglob("*.py")):
            rel = path.relative_to(REPO).as_posix()
            if rel in allowed:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if (
                        isinstance(func, ast.Attribute)
                        and func.attr == "getenv"
                        and isinstance(func.value, ast.Name)
                        and func.value.id == "os"
                        and node.args
                        and _const_comfy_var(node.args[0]) is not None
                    ):
                        offenders.append(f"{rel}:{node.lineno}: os.getenv({_const_comfy_var(node.args[0])!r})")
                    elif (
                        isinstance(func, ast.Attribute)
                        and func.attr in ("get", "pop")
                        and _is_os_environ_expr(func.value)
                        and node.args
                        and _const_comfy_var(node.args[0]) is not None
                    ):
                        offenders.append(f"{rel}:{node.lineno}: os.environ.{func.attr}({_const_comfy_var(node.args[0])!r})")
                elif (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.ctx, ast.Load)
                    and _is_os_environ_expr(node.value)
                    and _const_comfy_var(node.slice) is not None
                ):
                    offenders.append(f"{rel}:{node.lineno}: os.environ[{_const_comfy_var(node.slice)!r}]")
                elif isinstance(node, ast.Compare):
                    if _const_comfy_var(node.left) is not None and any(
                        isinstance(op, (ast.In, ast.NotIn)) and _is_os_environ_expr(comp)
                        for op, comp in zip(node.ops, node.comparators, strict=False)
                    ):
                        offenders.append(f"{rel}:{node.lineno}: {_const_comfy_var(node.left)!r} in os.environ")
    assert offenders == [], f"direct COMFY_DIR/COMFYUI_DIR reads bypass checkout_dir_helpers.py: {offenders}"


@pytest.mark.parametrize(
    "canary_name",
    ["bake_equivalence_canary", "slab_hook_canary", "comfy_seam_contracts"],
)
def test_canary_ensure_comfy_preserves_pythonpath_checkout_and_rejects_invalid_env(
    tmp_path, monkeypatch, canary_name
):
    import importlib

    canary_dir = str(REPO / "tests" / "canary")
    fake_comfy = _make_comfy_checkout(tmp_path / "pythonpath_comfy")
    (fake_comfy / "comfy" / "options.py").write_text(
        "CALLED = 0\ndef enable_args_parsing():\n    global CALLED\n    CALLED += 1\n",
        encoding="utf-8",
    )

    before_modules = dict(sys.modules)
    before_path = list(sys.path)
    before_argv = list(sys.argv)
    try:
        for name in [n for n in list(sys.modules) if n == "comfy" or n.startswith("comfy.") or n == canary_name]:
            sys.modules.pop(name, None)
        if canary_dir not in sys.path:
            sys.path.insert(0, canary_dir)
        canary_mod = importlib.import_module(canary_name)

        # 1. PYTHONPATH-only ComfyUI (env unset, default ~/ComfyUI absent): succeeds without ComfyDirError.
        clean_path = [entry for entry in sys.path if not (Path(entry or ".") / "comfy" / "options.py").is_file()]
        sys.path[:] = [str(fake_comfy), *clean_path]
        with monkeypatch.context() as mp:
            mp.delenv("COMFY_DIR", raising=False)
            mp.delenv("COMFYUI_DIR", raising=False)
            mp.setattr(canary_mod, "optional_comfy_dir", lambda: None)
            canary_mod._ensure_comfy()
            assert sys.modules["comfy.options"].CALLED == 1
            assert Path(sys.modules["comfy.options"].__file__).resolve() == (
                fake_comfy / "comfy" / "options.py"
            ).resolve()

        # 2. Invalid explicit COMFYUI_DIR still fails closed even when PYTHONPATH has a valid ComfyUI.
        with monkeypatch.context() as mp:
            mp.delenv("COMFY_DIR", raising=False)
            mp.setenv("COMFYUI_DIR", str(tmp_path / "missing_comfy"))
            with pytest.raises(ComfyDirError, match="does not exist"):
                canary_mod._ensure_comfy()

        # 3. Unset env, absent default ~/ComfyUI, and no ComfyUI on sys.path fails closed with ComfyDirError.
        for name in [n for n in list(sys.modules) if n == "comfy" or n.startswith("comfy.")]:
            sys.modules.pop(name, None)
        sys.path[:] = clean_path
        with monkeypatch.context() as mp:
            mp.delenv("COMFY_DIR", raising=False)
            mp.delenv("COMFYUI_DIR", raising=False)
            mp.setattr(canary_mod, "optional_comfy_dir", lambda: None)
            mp.setattr(
                canary_mod,
                "require_comfy_dir",
                lambda: require_comfy_dir(env={}, default=tmp_path / "absent_default"),
            )
            with pytest.raises(ComfyDirError, match="does not exist"):
                canary_mod._ensure_comfy()
    finally:
        sys.argv = before_argv
        sys.modules.pop(canary_name, None)
        real_comfy_helpers.restore_comfy_modules(before_modules, before_path, str(fake_comfy))
