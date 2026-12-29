"""Controls for collection freeze cleanup, ComfyUI import scoping, and torch thread restoration."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch

import test_dropped_scale_gate as _tdsg
from conftest_copy_helpers import copy_conftest

CONFTEST = Path(__file__).resolve().with_name("conftest.py")
SRC = Path(__file__).resolve().parents[1] / "src"


def _child_env() -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    inherited = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *inherited])
    return env


def _run_driver(tmp_path: Path, script: str) -> dict:
    done = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(script)],
        cwd=tmp_path,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert done.returncode == 0, f"driver rc={done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"
    return json.loads(done.stdout.strip().splitlines()[-1])


def _make_suite(root: Path, tests: dict[str, str]) -> Path:
    suite = root / "tests"
    suite.mkdir(parents=True)
    copy_conftest(suite)
    for name, body in tests.items():
        (suite / name).write_text(textwrap.dedent(body), encoding="utf-8")
    return suite


@pytest.mark.parametrize(
    "mode",
    [
        "normal", "failure", "collect_only", "partial_collect_error",
        "interrupt", "finish_hook_failure", "both_hooks_failure", "subsequent",
    ],
)
def test_collection_freeze_unfreezes_on_every_session_exit(tmp_path, mode):
    """A session-owned freeze is active during tests and released on every exit mode."""
    obs_path = tmp_path / "obs.json"
    extra_args: list[str] = []
    if mode == "normal":
        suite = _make_suite(tmp_path / "proj", {
            "test_ok.py": f'''
                import gc, json, sys
                from pathlib import Path
                def test_sees_frozen():
                    Path({str(obs_path)!r}).write_text(json.dumps({{
                        "during": gc.get_freeze_count(),
                        "tracked": any(o is sys.modules for o in gc.get_objects()),
                    }}))
                    assert gc.get_freeze_count() > 0
            ''',
        })
    elif mode == "failure":
        suite = _make_suite(tmp_path / "proj", {
            "test_fail.py": f'''
                import gc, json, sys
                from pathlib import Path
                def test_fails():
                    Path({str(obs_path)!r}).write_text(json.dumps({{
                        "during": gc.get_freeze_count(),
                        "tracked": any(o is sys.modules for o in gc.get_objects()),
                    }}))
                    assert False
            ''',
        })
    elif mode == "collect_only":
        suite = _make_suite(tmp_path / "proj", {
            "test_ok.py": "def test_one():\n    assert True\n",
        })
        extra_args = ["--collect-only"]
    elif mode == "partial_collect_error":
        suite = _make_suite(tmp_path / "proj", {
            "test_a_ok.py": "def test_one():\n    assert True\n",
            "test_b_broken.py": "raise RuntimeError('broken collection')\n",
        })
    elif mode == "interrupt":
        suite = _make_suite(tmp_path / "proj", {
            "test_int.py": f'''
                import gc, json, sys
                from pathlib import Path
                def test_interrupts():
                    Path({str(obs_path)!r}).write_text(json.dumps({{
                        "during": gc.get_freeze_count(),
                        "tracked": any(o is sys.modules for o in gc.get_objects()),
                    }}))
                    raise KeyboardInterrupt("simulated interrupt")
            ''',
        })
    elif mode in ("finish_hook_failure", "both_hooks_failure"):
        suite = _make_suite(tmp_path / "proj", {
            "test_finish_err.py": f'''
                import gc, json, sys
                from pathlib import Path
                def test_sees_frozen():
                    Path({str(obs_path)!r}).write_text(json.dumps({{
                        "during": gc.get_freeze_count(),
                        "tracked": any(o is sys.modules for o in gc.get_objects()),
                    }}))
                    assert gc.get_freeze_count() > 0
            ''',
        })
    else:
        suite = _make_suite(tmp_path / "proj", {
            "test_ok.py": f'''
                import gc, json, sys
                from pathlib import Path
                def test_sees_frozen():
                    p = Path({str(obs_path)!r})
                    rows = json.loads(p.read_text()) if p.exists() else []
                    rows.append({{
                        "during": gc.get_freeze_count(),
                        "tracked": any(o is sys.modules for o in gc.get_objects()),
                    }})
                    p.write_text(json.dumps(rows))
                    assert gc.get_freeze_count() > 0
            ''',
        })

    driver = f'''
        import gc, json, sys, pytest
        from pathlib import Path

        sentinel = ["mortal-pre-session-sentinel"]
        gc.collect()
        before = gc.get_freeze_count()
        before_tracked = any(o is sys.modules for o in gc.get_objects())
        before_sentinel = any(o is sentinel for o in gc.get_objects())
        args = [{str(suite)!r}, "-q", "-p", "no:cacheprovider", "--rootdir", {str(tmp_path / "proj")!r},
                "--basetemp", {str(tmp_path / "bt1")!r}, *{extra_args!r}]
        plugins = []
        if {mode!r} in ("collect_only", "partial_collect_error"):
            class _ObserveBeforeRelease:
                @pytest.hookimpl(tryfirst=True)
                def pytest_sessionfinish(self, session):
                    Path({str(obs_path)!r}).write_text(json.dumps({{
                        "during": gc.get_freeze_count(),
                        "tracked": any(o is sys.modules for o in gc.get_objects()),
                    }}))
            plugins.append(_ObserveBeforeRelease())
        if {mode!r} == "finish_hook_failure":
            class _FailFinish:
                @pytest.hookimpl(tryfirst=True)
                def pytest_sessionfinish(self, session):
                    raise RuntimeError("sessionfinish boom")
            plugins.append(_FailFinish())
        if {mode!r} == "both_hooks_failure":
            class _FailBoth:
                @pytest.hookimpl(tryfirst=True)
                def pytest_sessionfinish(self, session):
                    raise RuntimeError("sessionfinish boom")

                @pytest.hookimpl(tryfirst=True)
                def pytest_unconfigure(self, config):
                    raise RuntimeError("unconfigure boom")
            plugins.append(_FailBoth())
        rc1 = None
        caught_error = None
        try:
            rc1 = int(pytest.main(args, plugins=plugins))
        except RuntimeError as exc:
            caught_error = str(exc)
        after1 = gc.get_freeze_count()
        after1_tracked = any(o is sys.modules for o in gc.get_objects())
        after1_sentinel = any(o is sentinel for o in gc.get_objects())
        after2 = None
        after2_tracked = None
        rc2 = None
        if {mode!r} in ("subsequent", "both_hooks_failure"):
            args2 = [{str(suite)!r}, "-q", "-p", "no:cacheprovider", "--rootdir", {str(tmp_path / "proj")!r},
                     "--basetemp", {str(tmp_path / "bt2")!r}]
            rc2 = int(pytest.main(args2))
            after2 = gc.get_freeze_count()
            after2_tracked = any(o is sys.modules for o in gc.get_objects())
        obs = json.loads(Path({str(obs_path)!r}).read_text()) if Path({str(obs_path)!r}).exists() else None
        print("\\n" + json.dumps({{
            "before": before, "before_tracked": before_tracked, "before_sentinel": before_sentinel,
            "rc1": rc1, "caught_error": caught_error,
            "after1": after1, "after1_tracked": after1_tracked, "after1_sentinel": after1_sentinel,
            "rc2": rc2, "after2": after2, "after2_tracked": after2_tracked, "obs": obs,
        }}))
    '''
    res = _run_driver(tmp_path, driver)
    assert res["before_tracked"] is True and res["before_sentinel"] is True, res
    assert res["after1_tracked"] is True and res["after1_sentinel"] is True, res
    # Python 3.12's immortal objects return to <= before after gc.unfreeze() + gc.collect();
    # mortal objects like sys.modules and sentinel must all be tracked again.
    assert res["after1"] <= res["before"], res
    expected_rc = {
        "normal": 0,
        "failure": 1,
        "collect_only": 0,
        "partial_collect_error": 2,
        "interrupt": 2,
        "subsequent": 0,
    }
    if mode in expected_rc:
        assert res["caught_error"] is None, res
        assert res["rc1"] == expected_rc[mode], res
    elif mode == "finish_hook_failure":
        assert res["caught_error"] == "sessionfinish boom", res
    else:
        assert res["caught_error"] == "unconfigure boom", res
        assert res["rc2"] == 0 and res["after2"] <= res["before"] and res["after2_tracked"] is True, res
    if mode != "subsequent":
        assert res["obs"] is not None, res
        assert res["obs"]["during"] > res["before"], res
        assert res["obs"]["tracked"] is False, res
    else:
        assert res["rc2"] == 0, res
        assert res["after2"] <= res["before"] and res["after2_tracked"] is True, res
        assert len(res["obs"]) == 2
        assert all(row["during"] > res["before"] and row["tracked"] is False for row in res["obs"]), res


def test_collection_freeze_preserves_caller_prefrozen_and_outer_session_freeze(tmp_path):
    """Pre-frozen caller objects and an outer session around inner pytest stay frozen."""
    inner_suite = _make_suite(tmp_path / "inner", {
        "test_inner.py": "import gc, sys\ndef test_inner_runs():\n    assert not any(o is sys.modules for o in gc.get_objects())\n",
    })
    outer_obs = tmp_path / "outer_obs.json"
    outer_suite = _make_suite(tmp_path / "outer", {
        "test_outer.py": f'''
            import gc, json, os, sys, pytest
            from pathlib import Path

            _OUTER_SENTINEL = ["outer-mortal-sentinel"]

            def test_runs_inner_pytest_without_unfreezing_outer(isolated_environ):
                before_count = gc.get_freeze_count()
                before_tracked = any(o is _OUTER_SENTINEL for o in gc.get_objects())
                saved_path = list(sys.path)
                try:
                    rc = int(pytest.main([
                        {str(inner_suite)!r}, "-q", "-p", "no:cacheprovider",
                        "--rootdir", {str(tmp_path / "inner")!r},
                        "--basetemp", {str(tmp_path / "bt_inner")!r},
                    ]))
                finally:
                    sys.path[:] = saved_path
                after_count = gc.get_freeze_count()
                after_tracked = any(o is _OUTER_SENTINEL for o in gc.get_objects())
                Path({str(outer_obs)!r}).write_text(json.dumps({{
                    "before_count": before_count, "before_tracked": before_tracked,
                    "rc": rc, "after_count": after_count, "after_tracked": after_tracked,
                }}))
                assert rc == 0
                assert before_tracked is False and after_tracked is False
                assert after_count > 1000
        ''',
    })

    # 1. Nested inner pytest.main inside an outer session retains outer freeze, then outer unfreezes.
    nested_res = _run_driver(tmp_path, f'''
        import gc, json, sys, pytest
        from pathlib import Path
        before = gc.get_freeze_count()
        rc = int(pytest.main([
            {str(outer_suite)!r}, "-q", "-p", "no:cacheprovider",
            "--rootdir", {str(tmp_path / "outer")!r},
            "--basetemp", {str(tmp_path / "bt_outer")!r},
        ]))
        obs = json.loads(Path({str(outer_obs)!r}).read_text())
        print("\\n" + json.dumps({{
            "before": before, "rc": rc,
            "after_outer": gc.get_freeze_count(),
            "after_outer_tracked": any(o is sys.modules for o in gc.get_objects()),
            "obs": obs,
        }}))
    ''')
    assert nested_res["rc"] == 0, nested_res
    assert nested_res["obs"]["before_tracked"] is False and nested_res["obs"]["after_tracked"] is False, nested_res
    assert nested_res["after_outer"] <= nested_res["before"] and nested_res["after_outer_tracked"] is True, nested_res

    # 2. Caller pre-frozen generation stays frozen across a full pytest session.
    caller_res = _run_driver(tmp_path, f'''
        import gc, json, sys, pytest
        sentinel = ["caller-mortal-sentinel"]
        gc.collect()
        gc.freeze()
        pre_tracked = any(o is sentinel for o in gc.get_objects())
        rc = int(pytest.main([
            {str(inner_suite)!r}, "-q", "-p", "no:cacheprovider",
            "--rootdir", {str(tmp_path / "inner")!r},
            "--basetemp", {str(tmp_path / "bt_pre")!r},
        ]))
        post_tracked = any(o is sentinel for o in gc.get_objects())
        gc.unfreeze()
        after_unfreeze_tracked = any(o is sentinel for o in gc.get_objects())
        print("\\n" + json.dumps({{
            "rc": rc, "pre_tracked": pre_tracked,
            "post_tracked": post_tracked, "after_unfreeze_tracked": after_unfreeze_tracked,
        }}))
    ''')
    assert caller_res["rc"] == 0, caller_res
    assert caller_res["pre_tracked"] is False and caller_res["post_tracked"] is False, caller_res
    assert caller_res["after_unfreeze_tracked"] is True, caller_res


def _make_fake_comfy(root: Path) -> Path:
    (root / "comfy").mkdir(parents=True)
    (root / "comfy" / "options.py").write_text("args_parsing = False\n", encoding="utf-8")
    (root / "comfy" / "patcher_extension.py").write_text(
        textwrap.dedent('''
            import execution

            class WrappersMP:
                PREPARE_SAMPLING = "prepare_sampling"

            def add_wrapper_with_key(wrapper_type, key, fn, model_options, is_model_options=True):
                slot = model_options.setdefault("wrappers", {}).setdefault(wrapper_type, {})
                slot.setdefault(key, []).append(fn)

            def get_wrappers_with_key(wrapper_type, key, model_options, is_model_options=True):
                return list(model_options.get("wrappers", {}).get(wrapper_type, {}).get(key, ()))
        '''),
        encoding="utf-8",
    )
    (root / "execution.py").write_text("MARKER = 'checkout-execution'\n", encoding="utf-8")
    return root


def test_partial_load_divergence_comfy_import_restores_modules_and_path(tmp_path, monkeypatch):
    """Scoped ComfyUI import restores sys.modules (by identity), parent attrs, and sys.path."""
    import real_comfy_helpers as rch
    import test_partial_load_divergence as pld

    fake_checkout = _make_fake_comfy(tmp_path / "fake_comfy")
    before_comfy = {k: v for k, v in sys.modules.items() if rch._is_comfy_module(k)}
    before_path = list(sys.path)

    # 1. Configured directory (COMFYUI_DIR) fresh run.
    monkeypatch.setenv("COMFYUI_DIR", str(fake_checkout))
    monkeypatch.delenv("COMFY_DIR", raising=False)
    pld.test_install_is_world_gated_and_idempotent(monkeypatch)
    assert {k: v for k, v in sys.modules.items() if rch._is_comfy_module(k)} == before_comfy
    assert "execution" not in sys.modules
    assert list(sys.path) == before_path

    # 2. Direct sys.path through a symlinked checkout (env vars unset, no default ~/ComfyUI):
    # checkout-backed unprefixed module drops.
    symlink_checkout = tmp_path / "linked_comfy"
    symlink_checkout.symlink_to(fake_checkout, target_is_directory=True)
    monkeypatch.delenv("COMFYUI_DIR", raising=False)
    monkeypatch.delenv("COMFY_DIR", raising=False)
    sys.path.insert(0, str(symlink_checkout))
    try:
        with monkeypatch.context() as mp:
            mp.setattr(pld, "optional_comfy_dir", lambda: None)
            direct_path = list(sys.path)
            pld.test_install_is_world_gated_and_idempotent(monkeypatch)
            assert {k: v for k, v in sys.modules.items() if rch._is_comfy_module(k)} == before_comfy
            assert "execution" not in sys.modules
            assert list(sys.path) == direct_path
    finally:
        sys.path[:] = before_path

    # 3. Previously loaded comfy + comfy.patcher_extension keeps exact module object identities.
    old_comfy = types.ModuleType("comfy")
    old_pe = types.ModuleType("comfy.patcher_extension")
    old_pe.WrappersMP = types.SimpleNamespace(PREPARE_SAMPLING="prepare_sampling")
    old_pe.add_wrapper_with_key = lambda wt, k, fn, mo, is_model_options=True: mo.setdefault("wrappers", {}).setdefault(wt, {}).setdefault(k, []).append(fn)
    old_pe.get_wrappers_with_key = lambda wt, k, mo, is_model_options=True: list(mo.get("wrappers", {}).get(wt, {}).get(k, ()))
    old_comfy.patcher_extension = old_pe
    monkeypatch.setitem(sys.modules, "comfy", old_comfy)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", old_pe)
    pld.test_install_is_world_gated_and_idempotent(monkeypatch)
    assert sys.modules["comfy"] is old_comfy
    assert sys.modules["comfy.patcher_extension"] is old_pe

    # 4. Absent default ComfyUI skips cleanly while configured missing COMFYUI_DIR fails closed.
    import checkout_dir_helpers as cdh

    monkeypatch.delitem(sys.modules, "comfy.patcher_extension")
    monkeypatch.delitem(sys.modules, "comfy")
    clean_path = [entry for entry in before_path if not (Path(entry) / "comfy").exists()]
    sys.path[:] = clean_path
    try:
        with monkeypatch.context() as mp:
            mp.delenv("COMFY_DIR", raising=False)
            mp.delenv("COMFYUI_DIR", raising=False)
            mp.setattr(pld, "optional_comfy_dir", lambda: None)
            with pytest.raises(pytest.skip.Exception):
                pld.test_install_is_world_gated_and_idempotent(monkeypatch)
            assert {k: v for k, v in sys.modules.items() if rch._is_comfy_module(k)} == before_comfy
            assert list(sys.path) == clean_path

        with monkeypatch.context() as mp:
            mp.delenv("COMFY_DIR", raising=False)
            mp.setenv("COMFYUI_DIR", str(tmp_path / "missing_comfy"))
            with pytest.raises(cdh.ComfyDirError):
                pld.test_install_is_world_gated_and_idempotent(monkeypatch)
            assert {k: v for k, v in sys.modules.items() if rch._is_comfy_module(k)} == before_comfy
            assert list(sys.path) == clean_path
    finally:
        sys.path[:] = before_path

    # 5. Exception inside body still restores sys.modules and sys.path.
    monkeypatch.setenv("COMFYUI_DIR", str(fake_checkout))
    monkeypatch.setattr(pld.guard, "install", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        pld.test_install_is_world_gated_and_idempotent(monkeypatch)
    assert {k: v for k, v in sys.modules.items() if rch._is_comfy_module(k)} == before_comfy
    assert "execution" not in sys.modules
    assert list(sys.path) == before_path


def test_comfy_teardown_helpers_preserve_preloaded_unprefixed_modules_and_skip(tmp_path, monkeypatch):
    """restore_comfy_modules and the three independent fixtures keep preloaded execution/nodes/server."""
    import real_comfy_helpers as rch
    import test_comfy_seam_contracts as tsc
    import test_driver_uma_memory as tdum

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "execution.py").write_text("X = 1\n", encoding="utf-8")
    (checkout / "nodes.py").write_text("X = 1\n", encoding="utf-8")
    (checkout / "server.py").write_text("X = 1\n", encoding="utf-8")
    (checkout / "extra_unprefixed.py").write_text("X = 1\n", encoding="utf-8")

    preloaded = {name: types.ModuleType(name) for name in ("execution", "nodes", "server")}
    for name, mod in preloaded.items():
        monkeypatch.setitem(sys.modules, name, mod)
    path_before = list(sys.path)

    # Direct restore_comfy_modules check: replaced preloaded modules come back by identity, new ones drop.
    before = dict(sys.modules)
    sys.path.insert(0, str(checkout))
    for name in ("execution", "nodes", "server", "extra_unprefixed"):
        mod = types.ModuleType(name)
        mod.__file__ = str(checkout / f"{name}.py")
        sys.modules[name] = mod
    rch.restore_comfy_modules(before, path_before, str(checkout))
    for name, mod in preloaded.items():
        assert sys.modules[name] is mod
    assert "extra_unprefixed" not in sys.modules
    assert list(sys.path) == path_before

    # Skip path on all three fixtures/tests (isolated from ambient ComfyUI on sys.path).
    # Unset COMFY_DIR/COMFYUI_DIR and stub optional_comfy_dir to return None so absent-default
    # skips execute even on hosts with ~/ComfyUI, then also confirm explicit missing paths
    # fail closed with ComfyDirError without disturbing preloaded modules or sys.path.
    import checkout_dir_helpers as cdh

    missing = str(tmp_path / "absent_comfy")
    clean_path = [entry for entry in path_before if not (Path(entry) / "comfy").exists()]
    sys.path[:] = clean_path
    try:
        with monkeypatch.context() as mp:
            mp.delenv("COMFY_DIR", raising=False)
            mp.delenv("COMFYUI_DIR", raising=False)
            mp.setattr(tsc, "optional_comfy_dir", lambda: None)
            mp.setattr(tdum, "optional_comfy_dir", lambda: None)

            with pytest.raises(pytest.skip.Exception):
                tsc.test_seam_contracts_against_comfy()
            for name, mod in preloaded.items():
                assert sys.modules[name] is mod
            assert list(sys.path) == clean_path

            gen_uma = tdum.comfy_cpu.__wrapped__()
            with pytest.raises(pytest.skip.Exception):
                next(gen_uma)
            for name, mod in preloaded.items():
                assert sys.modules[name] is mod
            assert list(sys.path) == clean_path

            mp.setattr(_tdsg, "_comfy_checkout", lambda: (missing, False))
            gen_dsg = _tdsg.real_comfy.__wrapped__()
            with pytest.raises(pytest.skip.Exception):
                next(gen_dsg)
            for name, mod in preloaded.items():
                assert sys.modules[name] is mod
            assert list(sys.path) == clean_path

        with monkeypatch.context() as mp:
            mp.setenv("COMFY_DIR", missing)
            mp.setenv("COMFYUI_DIR", missing)
            with pytest.raises(cdh.ComfyDirError):
                tsc.test_seam_contracts_against_comfy()
            for name, mod in preloaded.items():
                assert sys.modules[name] is mod
            assert list(sys.path) == clean_path
    finally:
        sys.path[:] = path_before


def test_triton_shutdown_is_clean_with_release_and_no_cleanup_mutant_reproduces_diagnostic(tmp_path):
    """Compare real conftest release against an independent no-cleanup freeze mutant."""
    pytest.importorskip("triton")
    clean_suite = _make_suite(tmp_path / "clean_triton", {
        "test_triton.py": '''
            import gc, sys, triton
            def test_imported_triton_is_frozen_during_run():
                assert "triton._C.libtriton" in sys.modules
                assert not any(obj is sys.modules for obj in gc.get_objects())
        ''',
    })
    clean = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", str(clean_suite), "-q", "-p", "no:cacheprovider",
         "--rootdir", str(tmp_path / "clean_triton"), "--basetemp", str(tmp_path / "bt_clean")],
        cwd=tmp_path, env=_child_env(), capture_output=True, text=True, timeout=180, check=False,
    )
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert "nanobind: leaked" not in clean.stderr, clean.stderr

    mutant_suite = tmp_path / "mutant_triton" / "tests"
    mutant_suite.mkdir(parents=True)
    (mutant_suite / "conftest.py").write_text(
        "import gc\ndef pytest_collection_finish(session):\n    gc.collect()\n    gc.freeze()\n",
        encoding="utf-8",
    )
    (mutant_suite / "test_triton.py").write_text(
        "import triton\ndef test_triton_loaded():\n    assert triton.__version__\n",
        encoding="utf-8",
    )
    mutant = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", str(mutant_suite), "-q", "-p", "no:cacheprovider",
         "--rootdir", str(tmp_path / "mutant_triton"), "--basetemp", str(tmp_path / "bt_mutant")],
        cwd=tmp_path, env=_child_env(), capture_output=True, text=True, timeout=180, check=False,
    )
    assert mutant.returncode == 0, mutant.stdout + mutant.stderr
    assert "nanobind: leaked" in mutant.stderr, mutant.stderr


def test_torch_thread_setters_restore_distinct_incoming_count_on_exception(monkeypatch):
    """All five patched thread-setting tests restore a distinct incoming count even on exception."""
    import test_driver_uma_memory as tdum
    import test_vae_decode_relief as tvdr
    import test_vae_encode_item as tvei

    original = torch.get_num_threads()
    distinct = 3 if original != 3 else 4
    seen_inside: list[tuple[str, int]] = []

    def fail_after_set(label: str):
        def _boom(*_args, **_kwargs):
            seen_inside.append((label, torch.get_num_threads()))
            raise RuntimeError(f"boom:{label}")
        return _boom

    # Stub comfy modules via monkeypatch so every target executes past its imports and restores cleanly.
    comfy_pkg = types.ModuleType("comfy")
    comfy_sd = types.ModuleType("comfy.sd")
    comfy_sd.VAE = fail_after_set("driver_uma")
    comfy_pkg.sd = comfy_sd
    for mod_name in ("comfy.ldm", "comfy.ldm.anima", "comfy.ldm.anima.model",
                     "comfy.ops", "comfy.sample", "comfy.samplers"):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.sd", comfy_sd)

    torch.set_num_threads(distinct)
    try:
        with pytest.raises(RuntimeError, match="boom:driver_uma"):
            tdum.test_real_comfyuis_vae_takes_its_batch_from_the_installed_reading(None, monkeypatch)
        assert torch.get_num_threads() == distinct

        monkeypatch.setattr(tvei, "_toy_vae", fail_after_set("vae_encode"))
        with pytest.raises(RuntimeError, match="boom:vae_encode"):
            tvei.test_stocks_encode_follows_the_reading_and_the_rules_is_stocks_own_encode_of_each_image(None)
        assert torch.get_num_threads() == distinct

        for label, fn, args in (
            ("relief_decode", tvdr.test_on_real_comfyui_a_decode_is_the_same_tensor_with_the_relief_acting,
             (None, None, monkeypatch, None)),
            ("relief_sampler", tvdr.test_on_real_comfyui_a_whole_sampler_with_a_preview_decode_frees_nothing_while_it_runs,
             (None, None, monkeypatch, None)),
            ("relief_thread", tvdr.test_on_real_comfyui_a_preview_decoded_from_another_thread_frees_nothing,
             (None, None, monkeypatch)),
        ):
            monkeypatch.setattr(tvdr, "_toy_vae", fail_after_set(label))
            with pytest.raises(RuntimeError, match=f"boom:{label}"):
                fn(*args)
            assert torch.get_num_threads() == distinct
    finally:
        torch.set_num_threads(original)

    assert seen_inside == [
        ("driver_uma", 2), ("vae_encode", 2),
        ("relief_decode", 2), ("relief_sampler", 2), ("relief_thread", 2),
    ]


def test_no_test_module_imports_through_a_package_named_tests():
    """This folder is no package. A node pack's own ``tests`` in site-packages would answer such an import."""
    folder = CONFTEST.parent
    assert not (folder / "__init__.py").exists()
    found = []
    for path in sorted(folder.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level
                     else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            found += [f"{path.name}:{node.lineno} {name}" for name in names if name.split(".")[0] == "tests"]
    assert not found, found
