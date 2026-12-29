"""Safe launcher and optional desktop-entry contracts.

These tests use a fake interpreter or replace only the probe's network calls.
They do not start ComfyUI, a browser, or any dgx-monarch Worker service.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
LAUNCHER = ROOT / "scripts/comfy-driver.sh"
DESKTOP = ROOT / "scripts/dgxm-desktop.sh"
ICON = ROOT / "docs/media/dgx-monarch.svg"


def _checkout(path: Path, *, link_repository: bool = True) -> Path:
    path.mkdir(parents=True)
    (path / "comfy").mkdir()
    (path / "custom_nodes").mkdir()
    if link_repository:
        (path / "custom_nodes/dgx-monarch").symlink_to(ROOT, target_is_directory=True)
    (path / "main.py").write_text("raise SystemExit('launcher must not run this fixture')\n")
    (path / "comfy/cli_args.py").write_text("# checkout marker\n")
    return path


def _fake_python(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """#!/usr/bin/env bash
set -eu
if [ "${1:-}" = "-" ]; then
  BODY=$(cat)
  if [[ "$BODY" == *"webbrowser.open"* ]]; then
    printf 'browser:%s\\n' "${2:-}" >> "$DGXM_RECORD"
    exit "${DGXM_FAKE_BROWSER_STATUS:-0}"
  fi
  printf 'probe\\n' >> "$DGXM_RECORD"
  case "${DGXM_FAKE_PROBE_STATUS:-10}" in
    0) exit 0 ;;
    10) exit 10 ;;
    *) exit 11 ;;
  esac
fi
printf 'cwd:%s\\n' "$PWD" >> "$DGXM_RECORD"
for ARG in "$@"; do
  printf 'arg:%s\\n' "$ARG" >> "$DGXM_RECORD"
done
if [ -n "${DGXM_FAKE_MAIN_WAIT:-}" ]; then
  # Stands in for a serving ComfyUI: it prints its teardown when the signal comes.
  trap 'printf "teardown after %s\\n" "$DGXM_FAKE_MAIN_WAIT"; exit 0' "$DGXM_FAKE_MAIN_WAIT"
  printf 'serving\\n'
  while :; do sleep 0.05; done
fi
exit "${DGXM_FAKE_MAIN_STATUS:-0}"
"""
    )
    path.chmod(0o755)
    return path


def _run_launcher(
    comfy: Path,
    python: Path,
    record: Path,
    *args: str,
    probe: int = 10,
    main_status: int = 0,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "DGXM_RECORD": str(record),
            "DGXM_FAKE_PROBE_STATUS": str(probe),
            "DGXM_FAKE_MAIN_STATUS": str(main_status),
        }
    )
    return subprocess.run(
        [
            str(LAUNCHER),
            "--comfy-dir",
            str(comfy),
            "--python",
            str(python),
            *args,
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_launcher_accepts_repository_symlink_beneath_custom_nodes(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(comfy, python, record, "--check")

    assert result.returncode == 0, result.stderr
    assert "launcher check: ready" in result.stdout
    repository = comfy / "custom_nodes/dgx-monarch"
    assert repository.is_symlink()
    assert repository.resolve() == ROOT.resolve()
    assert not record.exists()


@pytest.mark.parametrize(("options", "exported", "accepted"), [
    (("--python",), ("VENV",), True), (("--venv",), ("PYTHON_BIN",), True), (("--venv",), ("VENV", "PYTHON_BIN"), True),
    ((), ("VENV",), True), ((), ("PYTHON_BIN",), True),
    (("--venv", "--python"), (), False), ((), ("VENV", "PYTHON_BIN"), False),
])
def test_an_option_stands_against_both_exported_interpreter_variables(
    tmp_path: Path, options: tuple[str, ...], exported: tuple[str, ...], accepted: bool,
) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    values = {}
    for kind in ("option", "variable"):
        python = _fake_python(tmp_path / kind / "bin/python")
        values[kind] = {"--venv": str(python.parents[1]), "--python": str(python),
                        "VENV": str(python.parents[1]), "PYTHON_BIN": str(python)}
    env = {key: value for key, value in os.environ.items() if key not in {"VENV", "PYTHON_BIN"}}
    result = subprocess.run(
        [str(LAUNCHER), "--comfy-dir", str(comfy), "--check",
         *(word for option in options for word in (option, values["option"][option]))],
        env={**env, **{name: values["variable"][name] for name in exported}}, text=True, capture_output=True, check=False)
    if accepted:
        assert result.returncode == 0, result.stderr
        assert str(tmp_path / ("option" if options else "variable") / "bin/python") in result.stdout
    else:
        assert result.returncode == 2 and "either --venv or --python" in result.stderr


def test_launcher_accepts_direct_repository_beneath_custom_nodes(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI", link_repository=False)
    repository = comfy / "custom_nodes/dgx-monarch"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    launcher = scripts / "comfy-driver.sh"
    shutil.copy2(LAUNCHER, launcher)
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = subprocess.run(
        [
            str(launcher),
            "--comfy-dir",
            str(comfy),
            "--python",
            str(python),
            "--check",
        ],
        env={**os.environ, "DGXM_RECORD": str(record)},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "launcher check: ready" in result.stdout
    assert repository.is_dir()
    assert not repository.is_symlink()
    assert not record.exists()


def test_launcher_refuses_checkout_without_this_repository_install(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI", link_repository=False)
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(comfy, python, record, "--check")

    assert result.returncode == 2
    assert "not discoverable" in result.stderr
    assert "clone it there or add a direct symlink" in result.stderr
    assert str(ROOT.resolve()) in result.stderr
    assert not record.exists()


def test_new_driver_execs_selected_python_and_propagates_its_exit(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "Comfy UI")
    python = _fake_python(tmp_path / "venv with spaces/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(
        comfy,
        python,
        record,
        "--no-browser",
        "--",
        "--preview-method",
        "auto",
        "--output-directory",
        str(tmp_path / "Comfy Output"),
        main_status=7,
    )

    assert result.returncode == 7
    calls = record.read_text().splitlines()
    assert calls[0] == "probe"
    assert f"cwd:{comfy}" in calls
    assert "arg:main.py" in calls
    assert "arg:--disable-auto-launch" in calls
    assert "arg:--auto-launch" not in calls
    assert f"arg:{tmp_path / 'Comfy Output'}" in calls
    assert "Worker services are not changed" in result.stdout


def test_new_driver_delegates_browser_open_to_comfy_readiness(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(comfy, python, record)

    assert result.returncode == 0
    calls = record.read_text().splitlines()
    assert "arg:--auto-launch" in calls
    assert "arg:--disable-auto-launch" not in calls
    assert not any(line.startswith("browser:") for line in calls)


def test_confirmed_existing_driver_is_reused_without_starting_another(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(comfy, python, record, "--no-browser", probe=0)

    assert result.returncode == 0
    assert record.read_text().splitlines() == ["probe"]
    assert "not starting a duplicate" in result.stdout


def test_confirmed_existing_driver_uses_explicit_browser_helper(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(comfy, python, record, probe=0)

    assert result.returncode == 0
    assert record.read_text().splitlines() == ["probe", "browser:http://127.0.0.1:8188"]


def test_unconfirmed_listener_is_refused_without_starting_driver(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    result = _run_launcher(comfy, python, record, probe=11)

    assert result.returncode == 2
    assert record.read_text().splitlines() == ["probe"]
    assert "not a confirmed DGX Monarch driver" in result.stderr


def _probe_environment(tmp_path: Path, payload: dict[str, object]) -> dict[str, str]:
    """Replace only the probe interpreter's network calls through sitecustomize."""
    site = tmp_path / "probe-site"
    site.mkdir(parents=True)
    (site / "sitecustomize.py").write_text(
        """import io
import os
import socket
import urllib.request

class _Context:
    def __init__(self, value=None):
        self.value = value

    def __enter__(self):
        return self.value if self.value is not None else self

    def __exit__(self, *_args):
        return False


class _Response(io.BytesIO):
    def __init__(self, value, url):
        super().__init__(value)
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def geturl(self):
        return os.environ.get("DGXM_TEST_FINAL_URL", self.url)


class _Opener:
    def open(self, url, **_kwargs):
        assert url.endswith("/api/object_info/DGXMonarchInit")  # ComfyUI logs the bare route as deprecated
        return _Response(os.environ["DGXM_TEST_SCHEMA"].encode(), url)


def _build_opener(*handlers):
    assert any(
        isinstance(handler, urllib.request.ProxyHandler) and handler.proxies == {}
        for handler in handlers
    )
    assert any(type(handler).__name__ == "_NoRedirect" for handler in handlers)
    return _Opener()

socket.create_connection = lambda *_args, **_kwargs: _Context()
urllib.request.build_opener = _build_opener
"""
    )
    return {
        **os.environ,
        "PYTHONPATH": str(site),
        "DGXM_TEST_SCHEMA": json.dumps(payload),
    }


def test_live_probe_requires_the_exact_dgx_monarch_init_schema(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    valid = {
        "DGXMonarchInit": {
            "name": "DGXMonarchInit",
            "category": "DGX Monarch",
            "output": ["DGXM_MESH"],
        }
    }
    result = subprocess.run(
        [
            str(LAUNCHER),
            "--comfy-dir",
            str(comfy),
            "--python",
            sys.executable,
            "--port",
            "49119",
            "--no-browser",
        ],
        env=_probe_environment(tmp_path, valid),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "not starting a duplicate" in result.stdout

    node = valid["DGXMonarchInit"]
    others = {
        "key": {"SomeOtherNode": node},
        "name": {"DGXMonarchInit": {**node, "name": "SomeOtherNode"}},
        "category": {"DGXMonarchInit": {**node, "category": "loaders"}},
        "output": {"DGXMonarchInit": {**node, "output": ["MODEL"]}},
    }
    for wrong, payload in others.items():
        refused = subprocess.run(
            [
                str(LAUNCHER),
                "--comfy-dir",
                str(comfy),
                "--python",
                sys.executable,
                "--port",
                "49120",
                "--no-browser",
            ],
            env=_probe_environment(tmp_path / wrong, payload),
            text=True,
            capture_output=True,
            check=False,
        )
        assert refused.returncode == 2, wrong
        assert "not a confirmed DGX Monarch driver" in refused.stderr, wrong


def test_live_probe_rejects_a_response_from_another_endpoint(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    valid = {
        "DGXMonarchInit": {
            "name": "DGXMonarchInit",
            "category": "DGX Monarch",
            "output": ["DGXM_MESH"],
        }
    }
    env = _probe_environment(tmp_path, valid)
    env["DGXM_TEST_FINAL_URL"] = "http://127.0.0.1:49122/redirected"

    result = subprocess.run(
        [
            str(LAUNCHER),
            "--comfy-dir",
            str(comfy),
            "--python",
            sys.executable,
            "--port",
            "49121",
            "--no-browser",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "not a confirmed DGX Monarch driver" in result.stderr


def test_launcher_requires_absolute_validated_paths_and_owns_network_flags(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"
    env = {**os.environ, "DGXM_RECORD": str(record)}

    relative = subprocess.run(
        [str(LAUNCHER), "--comfy-dir", "ComfyUI", "--python", str(python), "--check"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert relative.returncode == 2
    assert "absolute path" in relative.stderr
    assert not record.exists()

    conflict = _run_launcher(comfy, python, record, "--", "--port", "9000")
    assert conflict.returncode == 2
    assert "managed by this launcher" in conflict.stderr
    assert not record.exists()

    both = subprocess.run(
        [
            str(LAUNCHER),
            "--comfy-dir",
            str(comfy),
            "--venv",
            str(python.parent.parent),
            "--python",
            str(python),
            "--check",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert both.returncode == 2
    assert "either --venv or --python" in both.stderr


def test_desktop_installer_writes_owned_terminal_entry_and_uninstalls(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "Comfy $UI 100%")
    python = _fake_python(tmp_path / "venv with spaces/bin/python")
    xdg = tmp_path / "xdg data"
    env = {**os.environ, "XDG_DATA_HOME": str(xdg), "HOME": str(tmp_path / "home")}

    installed = subprocess.run(
        [
            str(DESKTOP),
            "install",
            "--comfy-dir",
            str(comfy),
            "--python",
            str(python),
            "--no-browser",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr
    entry = xdg / "applications/dgx-monarch.desktop"
    source = entry.read_text()
    assert "Terminal=true" in source
    assert "X-DGX-Monarch-Managed=true" in source
    assert f'Exec="{LAUNCHER}"' in source
    assert "--no-browser" in source
    assert "PREP" not in source
    assert "sudo" not in source
    assert "dgxm up" not in source
    assert str(ICON.resolve()) in source
    argv = _desktop_exec_argv(source)
    assert argv[argv.index("--comfy-dir") + 1] == str(comfy.resolve())

    validator = shutil.which("desktop-file-validate")
    if validator:
        checked = subprocess.run([validator, str(entry)], text=True, capture_output=True, check=False)
        assert checked.returncode == 0, checked.stderr

    removed = subprocess.run(
        [str(DESKTOP), "uninstall"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert removed.returncode == 0
    assert not entry.exists()


def test_desktop_installer_refuses_an_unowned_entry(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    xdg = tmp_path / "xdg"
    entry = xdg / "applications/dgx-monarch.desktop"
    entry.parent.mkdir(parents=True)
    entry.write_text("[Desktop Entry]\nType=Application\nName=Someone Else\n")
    env = {**os.environ, "XDG_DATA_HOME": str(xdg), "HOME": str(tmp_path / "home")}

    result = subprocess.run(
        [str(DESKTOP), "install", "--comfy-dir", str(comfy), "--python", str(python)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unmanaged desktop entry" in result.stderr
    assert "Someone Else" in entry.read_text()


def test_launcher_assets_have_no_hidden_lifecycle_or_unsafe_svg_surface() -> None:
    launcher = LAUNCHER.read_text()
    desktop = DESKTOP.read_text()
    prose = (ROOT / "scripts/README.md").read_text()
    icon = ICON.read_text()

    assert 'exec "$PYTHON_BIN" main.py' in launcher
    assert "--auto-launch" in launcher
    for forbidden in ("nohup", "systemctl", "dgxm up", "dgxm down", "dgxm restart", "sudo"):
        assert forbidden not in launcher
    assert "Terminal=true" in desktop
    assert "/home/" not in launcher + desktop + prose + icon
    assert "\u2014" not in launcher + desktop + prose + icon
    assert "\u2013" not in launcher + desktop + prose + icon

    assert '<svg xmlns="http://www.w3.org/2000/svg"' in icon
    assert 'viewBox="0 0 256 256"' in icon
    assert "<script" not in icon.lower()
    assert "href=" not in icon.lower()


def test_combined_launcher_binds_selected_config_host_and_python(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "Comfy UI")
    python = _fake_python(tmp_path / "venv/bin/python")
    config = tmp_path / "cluster space.toml"
    config.write_text("[cluster]\n")
    record = tmp_path / "calls"
    result = _run_launcher(comfy, python, record, "--with-top", "--cluster-config", str(config), "--port", "8189")
    assert result.returncode == 0, result.stderr
    calls = record.read_text().splitlines()
    assert calls.count("arg:dgx_monarch.cli.comfy_top") == 2
    assert "arg:127.0.0.1:8189" in calls
    assert f"arg:{config}" in calls
    assert calls.count("arg:main.py") == 1
    assert f"arg:{python}" in calls


def test_combined_reuses_driver_without_starting_main(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    config = tmp_path / "cluster.toml"
    config.write_text("[cluster]\n")
    record = tmp_path / "calls"
    result = _run_launcher(comfy, python, record, "--with-top", "--cluster-config", str(config), "--no-browser", probe=0)
    assert result.returncode == 0
    calls = record.read_text().splitlines()
    assert "arg:dgx_monarch.cli.comfy_top" in calls
    assert "arg:main.py" not in calls


def test_desktop_persists_combined_launch_config(tmp_path: Path) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    config = tmp_path / "cluster $ space.toml"
    config.write_text("[cluster]\n")
    xdg = tmp_path / "xdg"
    result = subprocess.run([
        str(DESKTOP), "install", "--comfy-dir", str(comfy), "--python", str(python),
        "--with-top", "--cluster-config", str(config),
    ], env={**os.environ, "XDG_DATA_HOME": str(xdg), "DGXM_RECORD": str(tmp_path / "calls")}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    source = (xdg / "applications/dgx-monarch.desktop").read_text()
    assert "--with-top" in source
    argv = _desktop_exec_argv(source)
    assert argv[argv.index("--cluster-config") + 1] == str(config.resolve())


def test_launcher_purges_host_memory_at_free_time() -> None:
    # torch's bundled mimalloc gives freed host memory back only at a purge; the
    # driver purges at free time, as the Workers do, unless the operator set a
    # delay (dgx_monarch.cli.worker_process_env.HOST_ALLOCATOR_PURGE_ENV).
    from dgx_monarch.cli.worker_process_env import HOST_ALLOCATOR_PURGE_DEFAULT, HOST_ALLOCATOR_PURGE_ENV

    text = LAUNCHER.read_text(encoding="utf-8")
    assert f"export {HOST_ALLOCATOR_PURGE_ENV}=${{{HOST_ALLOCATOR_PURGE_ENV}:-{HOST_ALLOCATOR_PURGE_DEFAULT}}}" in text


@pytest.mark.parametrize(("own", "expected"), [
    ({}, {"MIMALLOC_PURGE_DELAY": "0", "MIMALLOC_PURGE_DECOMMITS": "0"}),
    ({"MIMALLOC_PURGE_DECOMMITS": "1"}, {"MIMALLOC_PURGE_DELAY": "0", "MIMALLOC_PURGE_DECOMMITS": "1"}),
    ({"MIMALLOC_PURGE_DELAY": "25"}, {"MIMALLOC_PURGE_DELAY": "25", "MIMALLOC_PURGE_DECOMMITS": "0"}),
], ids=["defaults", "own_decommits", "own_delay"])
def test_comfyui_starts_with_both_allocator_settings_unless_the_user_chose(tmp_path: Path, monkeypatch, own, expected):
    for name in [name for name in os.environ if name.startswith("MIMALLOC_")]:
        monkeypatch.delenv(name)
    for name, value in own.items():
        monkeypatch.setenv(name, value)
    comfy, python, record = _checkout(tmp_path / "ComfyUI"), tmp_path / "python", tmp_path / "calls"
    # "-" is the launcher's probe for a running driver, and 10 says that there is none.
    python.write_text('#!/usr/bin/env bash\nif [ "${1:-}" = "-" ]; then cat > /dev/null; exit 10; fi\n'
                      'env | grep "^MIMALLOC_" > "$DGXM_RECORD"\n')
    python.chmod(0o755)

    result = _run_launcher(comfy, python, record)

    assert result.returncode == 0, result.stderr
    assert dict(line.split("=", 1) for line in record.read_text().splitlines()) == expected


def test_the_unit_example_carries_the_launchers_allocator_settings() -> None:
    defaults = re.findall(r"^export (MIMALLOC_\w+)=\$\{\1:-(\w+)\}$", LAUNCHER.read_text(encoding="utf-8"), re.M)
    assert [name for name, _ in defaults] == ["MIMALLOC_PURGE_DELAY", "MIMALLOC_PURGE_DECOMMITS"]
    unit = next(line for line in (ROOT / "docs/STUDIO.md").read_text(encoding="utf-8").splitlines()
                if line.startswith("Environment=CUDA_CACHE_MAXSIZE="))
    given = dict(word.split("=", 1) for word in unit.removeprefix("Environment=").split())
    assert {name: value for name, value in given.items() if name.startswith("MIMALLOC_")} == dict(defaults)


def _desktop_string(raw: str) -> str:
    """The string value type's escapes (\\s \\n \\t \\r \\\\); any other escape raises."""
    value, index = [], 0
    escapes = {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}
    while index < len(raw):
        char = raw[index]
        if char == "\\":
            follower = raw[index + 1]
            assert follower in escapes, f"undefined string escape \\{follower} in {raw!r}"
            value.append(escapes[follower])
            index += 2
            continue
        value.append(char)
        index += 1
    return "".join(value)


def _desktop_exec_argv(source: str) -> list[str]:
    """Parse the Exec key the way the Desktop Entry specification does, in its two layers.

    First the string value type's escapes (\\s \\n \\t \\r \\\\), then the Exec
    quoting rules, in which a quoted argument escapes ", `, $ and \\ with a
    backslash, then the %% field code. Anything the specification leaves
    undefined raises, so an entry that relies on a lenient reader fails here.
    """
    line = next(item for item in source.splitlines() if item.startswith("Exec="))
    text, argv, current, quoted, index = _desktop_string(line[len("Exec="):]), [], [], False, 0
    while index < len(text):
        char = text[index]
        if quoted and char == "\\":
            follower = text[index + 1]
            assert follower in '"`$\\', f"undefined quoted escape \\{follower} in {text!r}"
            current.append(follower)
            index += 2
            continue
        if char == '"':
            quoted = not quoted
        elif char == " " and not quoted:
            argv.append("".join(current))
            current = []
        else:
            assert quoted or char not in '"`$\\', f"reserved {char!r} outside quotes in {text!r}"
            current.append(char)
        index += 1
    assert not quoted
    argv.append("".join(current))
    fields = []
    for argument in argv:
        assert "%" not in argument.replace("%%", ""), f"field code in {argument!r}"
        fields.append(argument.replace("%%", "%"))
    return fields


def test_desktop_exec_round_trips_uncommon_path_characters(tmp_path: Path) -> None:
    """Every accepted path character must reach the launcher's argv unchanged.

    The literal backslash needs both escape layers: four backslashes in the file.
    """
    odd = 'a\\b "q" `t` $HOME 100% it\'s'
    comfy = _checkout(tmp_path / f"Comfy {odd}")
    python = _fake_python(tmp_path / f"venv {odd}/bin/python")
    config = tmp_path / f"cluster {odd}.toml"
    config.write_text("[cluster]\n")
    xdg = tmp_path / "xdg"
    result = subprocess.run(
        [str(DESKTOP), "install", "--comfy-dir", str(comfy), "--python", str(python),
         "--with-top", "--cluster-config", str(config)],
        env={**os.environ, "XDG_DATA_HOME": str(xdg), "DGXM_RECORD": str(tmp_path / "calls")},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    entry = xdg / "applications/dgx-monarch.desktop"
    source = entry.read_text()
    assert _desktop_exec_argv(source) == [
        str(LAUNCHER.resolve()), "--comfy-dir", str(comfy.resolve()), "--python", str(python.resolve()),
        "--listen", "127.0.0.1", "--port", "8188", "--with-top", "--cluster-config", str(config.resolve()),
    ]
    assert "a\\\\\\\\b" in source
    validator = shutil.which("desktop-file-validate")
    if validator:
        checked = subprocess.run([validator, str(entry)], text=True, capture_output=True, check=False)
        assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.parametrize("target", ["missing", "file", "directory"])
def test_a_log_path_that_is_a_link_is_refused_whatever_it_points_at(tmp_path: Path, target: str) -> None:
    """A dangling link passed the check, and the log then created the file it points at."""
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"
    pointed = tmp_path / "elsewhere" / "pointed-at"
    pointed.parent.mkdir()
    if target == "file":
        pointed.write_text("kept\n")
    elif target == "directory":
        pointed.mkdir()
    log = tmp_path / "driver.log"
    log.symlink_to(pointed)

    result = _run_launcher(comfy, python, record, "--no-browser", "--log", str(log))

    assert result.returncode == 2
    assert "log path must be a regular, non-symlink file" in result.stderr
    assert not record.exists()
    if target == "missing":
        assert not pointed.exists()
    elif target == "file":
        assert pointed.read_text() == "kept\n"

    plain = tmp_path / "plain.log"
    assert _run_launcher(comfy, python, record, "--no-browser", "--log", str(plain)).returncode == 0
    assert "Worker services are not changed" in plain.read_text()


@pytest.mark.parametrize("target", ["missing", "file", "directory"])
@pytest.mark.parametrize("spelling", ["/", "//", "/.", "/./"])
def test_no_spelling_of_a_linked_log_path_gets_past_the_check(tmp_path: Path, target: str, spelling: str) -> None:
    """The check read the path as typed and the log opened it without its trailing
    slash: with the slash the link tests follow the link and say no, and the log
    then went through the link."""
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    pointed = elsewhere / "pointed-at"
    if target == "file":
        pointed.write_text("kept\n")
    elif target == "directory":
        pointed.mkdir()
    log = tmp_path / "driver.log"
    log.symlink_to(pointed)
    before = sorted(path.relative_to(tmp_path) for path in elsewhere.rglob("*"))

    result = _run_launcher(comfy, python, record, "--no-browser", "--log", f"{log}{spelling}")

    assert result.returncode == 2, result.stdout + result.stderr
    assert not record.exists()
    assert sorted(path.relative_to(tmp_path) for path in elsewhere.rglob("*")) == before
    if target == "file":
        assert pointed.read_text() == "kept\n"
    if spelling in ("/", "//"):
        assert "log path must be a regular, non-symlink file" in result.stderr


def test_a_log_in_a_linked_folder_is_written_in_the_real_folder(tmp_path: Path) -> None:
    """A link among the parent folders is the user's own layout: only the log file
    itself may not be a link."""
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    real = tmp_path / "real logs"
    real.mkdir()
    (tmp_path / "logs").symlink_to(real, target_is_directory=True)

    result = _run_launcher(comfy, python, tmp_path / "calls", "--no-browser",
                           "--log", f"{tmp_path}/logs//driver.log")

    assert result.returncode == 0, result.stderr
    assert "Worker services are not changed" in (real / "driver.log").read_text()


def _capture_driver_shutdown(tmp_path: Path, name: str) -> tuple[Path, str]:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    log = tmp_path / "driver.log"
    env = {**os.environ, "DGXM_RECORD": str(tmp_path / "calls"), "DGXM_FAKE_PROBE_STATUS": "10",
           "DGXM_FAKE_MAIN_WAIT": name}
    number = getattr(signal, f"SIG{name}")
    # A session of its own stands in for the terminal's foreground group and keeps
    # the signal away from pytest. A suite started under nohup or in the background
    # hands its ignored signals on, and bash cannot take one back.
    process = subprocess.Popen(
        [str(LAUNCHER), "--comfy-dir", str(comfy), "--python", str(python), "--no-browser",
         "--log", str(log)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        preexec_fn=lambda: signal.signal(number, signal.SIG_DFL))
    try:
        deadline = time.monotonic() + 20
        while "serving" not in (log.read_text() if log.exists() else ""):
            assert time.monotonic() < deadline and process.poll() is None, "the fake driver never served"
            time.sleep(0.05)
        os.killpg(process.pid, number)
        screen, _ = process.communicate(timeout=20)
        return log, screen
    finally:
        # communicate or the readiness poll may have reaped the leader.
        # Avoid another poll while descendants might still hold the pipes.
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=10)


@pytest.mark.parametrize("name", ["INT", "QUIT", "HUP"])
def test_the_log_keeps_the_lines_printed_after_a_terminal_signal(tmp_path: Path, name: str) -> None:
    """The log writer receives the same signal as the driver and must copy its shutdown lines."""
    log, screen = _capture_driver_shutdown(tmp_path, name)
    wanted = f"teardown after {name}"
    deadline = time.monotonic() + 10
    while wanted not in log.read_text() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert wanted in log.read_text()
    assert wanted in screen


@pytest.mark.parametrize(("outcome", "code"), [
    ("communicated", 0), ("communicated", 8), ("communicated", -signal.SIGINT),
    ("exited early", 0), ("exited early", 7), ("exited early", -signal.SIGTERM),
    ("pipes open", None), ("group gone", None),
])
def test_launcher_cleanup_only_signals_an_unreaped_group(tmp_path, monkeypatch, outcome, code):
    events = []

    class Driver:
        pid = object()  # Cannot name a real group.
        returncode = None

        def poll(self):
            events.append("poll")
            self.returncode = code
            return code

        def communicate(self, timeout):
            events.append("communicate")
            self.returncode = code
            if code is None:
                raise subprocess.TimeoutExpired("stand-in", timeout)
            return "teardown after INT", None

        def wait(self, timeout=None):
            events.append(("wait", timeout))
            return self.returncode

    driver = Driver()

    def start(*args, **kwargs):
        assert kwargs["start_new_session"]
        if outcome != "exited early":
            (tmp_path / "driver.log").write_text("serving\nteardown after INT\n")
        return driver

    def record(pid, sig):
        assert pid is driver.pid
        events.append((sig, driver.returncode))
        if sig == signal.SIGKILL and outcome == "group gone":
            raise ProcessLookupError

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", start)
        patch.setattr(os, "killpg", record)
        if outcome == "exited early":
            with pytest.raises(AssertionError, match="never served"):
                _capture_driver_shutdown(tmp_path, "INT")
        elif code is None:
            with pytest.raises(subprocess.TimeoutExpired):
                _capture_driver_shutdown(tmp_path, "INT")
        else:
            _capture_driver_shutdown(tmp_path, "INT")

    expected = ["poll"] if outcome == "exited early" else [(signal.SIGINT, None), "communicate"]
    if code is None:
        expected.append((signal.SIGKILL, None))
    assert events[:-1] == expected
    action, timeout = events[-1]
    assert action == "wait" and timeout is not None and 0 < timeout <= 20


@pytest.mark.parametrize(("listen", "shown"), [
    ("::1", "http://[::1]:8190"), ("::", "http://[::]:8190"),
    ("2001:db8::1%eth0", "http://[2001:db8::1%eth0]:8190"),
    ("2001:db8:0:0:0:0:0:1", "http://[2001:db8:0:0:0:0:0:1]:8190"),
    ("127.0.0.1", "http://127.0.0.1:8190"), ("localhost", "http://localhost:8190"),
])
def test_an_ipv6_listen_address_is_printed_in_brackets(tmp_path: Path, listen: str, shown: str) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"

    checked = _run_launcher(comfy, python, record, "--listen", listen, "--port", "8190", "--check")
    assert checked.returncode == 0, checked.stderr
    assert f"  driver: {shown}\n" in checked.stdout

    started = _run_launcher(comfy, python, record, "--listen", listen, "--port", "8190", "--no-browser")
    assert started.returncode == 0, started.stderr
    assert f"Starting ComfyUI with DGX Monarch at {shown}\n" in started.stdout
    # ComfyUI itself still gets the bare address.
    calls = record.read_text().splitlines()
    assert calls[calls.index("arg:--listen") + 1] == f"arg:{listen}"


def test_every_line_of_the_legacy_extra_args_reaches_comfyui(tmp_path: Path) -> None:
    """Only the first line was read, and the rest was dropped without a word."""
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"
    env = {**os.environ, "DGXM_RECORD": str(record), "DGXM_FAKE_PROBE_STATUS": "10",
           "EXTRA_ARGS": "--preview-method auto\n\t--cache-none\n--output-directory /somewhere\n"}
    result = subprocess.run(
        [str(LAUNCHER), "--comfy-dir", str(comfy), "--python", str(python), "--no-browser",
         "--", "--after"],
        env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    args = [line[4:] for line in record.read_text().splitlines() if line.startswith("arg:")]
    assert args[-6:] == ["--preview-method", "auto", "--cache-none", "--output-directory", "/somewhere",
                         "--after"]


@pytest.mark.parametrize("extra", ["--preview-method auto\r\n--cache-none", "--cache-none\r"])
def test_a_carriage_return_in_the_legacy_extra_args_is_refused(tmp_path: Path, extra: str) -> None:
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"
    env = {**os.environ, "DGXM_RECORD": str(record), "EXTRA_ARGS": extra}
    result = subprocess.run(
        [str(LAUNCHER), "--comfy-dir", str(comfy), "--python", str(python), "--no-browser"],
        env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 2
    assert "EXTRA_ARGS" in result.stderr and "carriage return" in result.stderr
    assert not record.exists()


def test_the_legacy_extra_args_may_not_carry_a_flag_the_launcher_owns(tmp_path: Path) -> None:
    """A flag on a later line reaches the same check as one on the first."""
    comfy = _checkout(tmp_path / "ComfyUI")
    python = _fake_python(tmp_path / "venv/bin/python")
    record = tmp_path / "calls"
    env = {**os.environ, "DGXM_RECORD": str(record), "EXTRA_ARGS": "--cache-none\n--port 9000"}
    result = subprocess.run(
        [str(LAUNCHER), "--comfy-dir", str(comfy), "--python", str(python), "--no-browser"],
        env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 2 and "managed by this launcher" in result.stderr
    assert not record.exists()


def test_desktop_icon_keeps_a_backslash_in_the_checkout_path(tmp_path: Path) -> None:
    """Icon is a string-typed key: its value takes the string layer only."""
    root = tmp_path / "check\\out"
    (root / "scripts").mkdir(parents=True)
    (root / "docs/media").mkdir(parents=True)
    for name in ("dgxm-desktop.sh", "comfy-driver.sh"):
        shutil.copy2(ROOT / "scripts" / name, root / "scripts" / name)
    shutil.copy2(ICON, root / "docs/media/dgx-monarch.svg")
    comfy = _checkout(tmp_path / "ComfyUI", link_repository=False)
    (comfy / "custom_nodes/dgx-monarch").symlink_to(root, target_is_directory=True)
    python = _fake_python(tmp_path / "venv/bin/python")
    xdg = tmp_path / "xdg"
    result = subprocess.run(
        [str(root / "scripts/dgxm-desktop.sh"), "install", "--comfy-dir", str(comfy),
         "--python", str(python), "--no-browser"],
        env={**os.environ, "XDG_DATA_HOME": str(xdg), "DGXM_RECORD": str(tmp_path / "calls")},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    source = (xdg / "applications/dgx-monarch.desktop").read_text()
    icon = next(line for line in source.splitlines() if line.startswith("Icon="))
    assert _desktop_string(icon[len("Icon="):]) == str((root / "docs/media/dgx-monarch.svg").resolve())
    assert _desktop_exec_argv(source)[0] == str((root / "scripts/comfy-driver.sh").resolve())
