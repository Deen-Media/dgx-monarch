"""Test the xFuser step of scripts/setup_env.sh --comfy with fake python, pip and ssh binaries only."""
from __future__ import annotations

import csv
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import packaging
import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import Version

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "setup_env.sh"


def _write_executable(path: Path, source: str) -> None:
    path.write_text(source)
    path.chmod(0o755)


def _fake_home(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home with spaces"
    bindir = home / "monarch-env" / "bin"
    bindir.mkdir(parents=True)
    comfy = home / "ComfyUI"
    comfy.mkdir()
    (comfy / "requirements.txt").write_text("")
    log = tmp_path / "pip.log"
    _write_executable(
        bindir / "python",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$*" == *'from importlib.metadata import version; print(version("torch"))'* ]]; then
  [[ "${FAIL_TORCH_PROBE:-}" != 1 ]] || exit 7
  printf '%s\\n' "${TORCH_METADATA_VERSION:-2.15.0+cu132}"
elif [[ "$*" == *'sysconfig.get_paths'* ]]; then
  printf '%s\\n' "$HOME/site-packages"
elif [[ "$*" == *'torchaudio copy paths'* ]]; then
  if [[ -n "${AUDIO_RENAME_PROBE:-}" ]]; then
    exec "$REAL_PYTHON" -I -S "$AUDIO_RENAME_PROBE" "$@"
  fi
  if [[ -n "${UNREADABLE_DIR:-}" || -n "${FAIL_COPY:-}" ]]; then
    # Deny enumeration even if the tests run as a privileged user.
    exec "$REAL_PYTHON" -I -S -c 'import os, sys
def deny(event, args):
    if event == "shutil.rmtree" and os.environ.get("FAIL_STAGE_CLEANUP"):
        with open(os.environ["FAIL_STAGE_CLEANUP"], "w") as marker:
            marker.write(os.fsdecode(args[0]))
        raise PermissionError("cannot remove staging directory")
    if ((event in ("os.listdir", "os.scandir") and "UNREADABLE_DIR" in os.environ
         and args[0] == os.environ["UNREADABLE_DIR"])
            or (event == "shutil.copyfile" and os.fsdecode(args[0]) == os.environ.get("FAIL_COPY"))):
        with open(os.environ["DENIAL_LOG"], "w") as marker:
            marker.write(event)
        raise PermissionError("unreadable directory")
sys.addaudithook(deny)
sys.argv = sys.argv[sys.argv.index("-c", 1):]
code = sys.argv.pop(1)
exec(code)' "$@"
  fi
  exec "${REAL_PYTHON:-python3}" "$@"
elif [[ "$*" == *'comfyui_version.py'* || "$*" == *'import ipaddress'* ]]; then
  # The ComfyUI version check runs for real, on the fake ComfyUI's file, and
  # so does the check of the other box's address.
  exec "${REAL_PYTHON:-python3}" "$@"
elif [[ "$*" == *'torch companions'* ]]; then
  # The companion check runs for real, on the fake environment's packages only.
  [[ "${FAIL_COMPANION_PROBE:-}" != 1 ]] || exit 3
  # Only the parser is shared. Do not write bytecode through its link.
  PYTHONPATH="$HOME/site-packages:$HOME/reader" exec "${REAL_PYTHON:-python3}" -B -S "$@"
elif [[ "$*" == *'import monarch.actor'* ]]; then
  if [[ "${CHECK_ENDPOINTS:-}" == 1 ]]; then
    for name in OTEL_EXPORTER_OTLP_{,LOGS_,METRICS_,TRACES_}ENDPOINT; do
      [[ ! -v "$name" ]] || exit 21
    done
    echo "clean import on $FAKE_HOSTNAME" >&2
  fi
  [[ "${FAIL_MONARCH_IMPORT:-}" != 1 ]] || exit 5
elif [[ "$*" == *'import torchaudio'* ]]; then
  # Import for real, with no site directory: the environment's purelib, which
  # the fake sysconfig names, is all this interpreter can see.
  site="$HOME/site-packages"
  [[ "${NO_TORCHAUDIO:-}" != 1 ]] || site="$HOME/no-site"
  PYTHONPATH="$site" exec "${REAL_PYTHON:-python3}" -S "$@"
fi
""",
    )
    _torchaudio(home, "working")
    reader = home / "reader"
    reader.mkdir()
    (reader / "packaging").symlink_to(Path(packaging.__file__).parent, target_is_directory=True)
    _installed_torch(home, "2.15.0")
    _write_executable(
        bindir / "pip",
        """#!/usr/bin/env bash
set -euo pipefail
# FAIL_PIP_ON names a word of the one pip call that fails.
if [[ "${CHECK_ENDPOINTS:-}" == 1 ]]; then
  for name in OTEL_EXPORTER_OTLP_{,LOGS_,METRICS_,TRACES_}ENDPOINT; do
    [[ "${!name:-}" == inherited ]] || exit 22
  done
fi
[[ " $* " != *" ${FAIL_PIP_ON:-no call fails} "* ]] || exit 9
if [[ "${PIP_REPLACES_TORCHVISION:-}" == 1 && " $* " == *" -r "* ]]; then
  # pip's resolver replaces a torchvision whose record refuses the constrained torch.
  rm -rf "$HOME/site-packages"/torchvision-*.dist-info
  mkdir "$HOME/site-packages/torchvision-0.30.0.dist-info"
  printf 'Metadata-Version: 2.1\\nName: torchvision\\nVersion: 0.30.0\\nRequires-Dist: torch==2.15.0\\n' \\
    > "$HOME/site-packages/torchvision-0.30.0.dist-info/METADATA"
fi
printf 'pip'
while (($#)); do
  if [[ "$1" == --constraint ]]; then
    printf ' constraint=%s' "$(cat "$2")"
    shift 2
  else
    printf ' arg=%s' "$1"
    shift
  fi
done
printf '\\n'
""",
    )
    # Every run names a made-up box, never the machine the tests run on.
    (home / "fake-bin").mkdir()
    _write_executable(home / "fake-bin" / "hostname",
                      "#!/usr/bin/env bash\nprintf '%s\\n' \"${FAKE_HOSTNAME:-oakbox}\"\n")
    return home, log


def _installed_torch(home: Path, version: str | None) -> None:
    """Distribution visible to the companion reader after the fake torch install."""
    metadata = home / "reader" / "torch-2.15.0.dist-info" / "METADATA"
    metadata.parent.mkdir(exist_ok=True)
    if version is None:
        metadata.unlink()
    else:
        metadata.write_text(f"Metadata-Version: 2.1\nName: torch\nVersion: {version}\n")


def _path(home: Path, *more: Path) -> str:
    return os.pathsep.join([*(str(item) for item in more), str(home / "fake-bin"), os.environ["PATH"]])


def _torchaudio(home: Path, state: str) -> None:
    """Put torchaudio in the fake purelib: absent, working, or installed but broken.

    The broken build is the one INSTALL describes: a distribution pip installed
    whose import fails against this torch, here with an undefined symbol.
    """
    site = home / "site-packages"
    shutil.rmtree(site, ignore_errors=True)
    site.mkdir()
    if state == "absent":
        return
    metadata = site / "torchaudio-2.11.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: torchaudio\nVersion: 2.11.1\n")
    if state == "metadata-only":  # a leftover dist-info with no module
        return
    package = site / "torchaudio"
    package.mkdir()
    (package / "__init__.py").write_text(
        "" if state == "working" else
        "raise OSError('libtorchaudio.so: undefined symbol: _ZN3c1017RegisterOperators')\n")


def _run(
    home: Path, log: Path, *, fail_probe: bool, metadata_version: str = "2.15.0+cu132",
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ | {
        "HOME": str(home),
        "PIP_LOG": str(log),
        "TORCH_METADATA_VERSION": metadata_version,
        "REAL_PYTHON": sys.executable,
        "DGXM_TORCHAUDIO_DONOR": "",
        "PATH": _path(home),
    } | (extra_env or {})
    if fail_probe:
        env["FAIL_TORCH_PROBE"] = "1"
    result = subprocess.run(
        ["bash", str(SCRIPT), "--comfy"], cwd=REPO, env=env,
        text=True, capture_output=True,
    )
    # The fake pip prints its calls to stdout. Write the log from stdout after
    # the run, so it keeps the earlier pip calls when the torch probe fails.
    log.write_text(result.stdout)
    return result


@pytest.mark.parametrize("unusual", [False, True])
@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize("status", [0, 5])
def test_setup_import_clears_only_its_own_endpoints_in_any_home(tmp_path, unusual, worker, status):
    local, _ = _fake_home(tmp_path / "local")
    remote, _ = _fake_home(tmp_path / "remote")
    if unusual:
        if worker:
            remote = remote.rename(remote.with_name("home = remote"))
        else:
            local = local.rename(local.with_name("home = local"))
    _write_executable(
        local / "fake-bin" / "ssh",
        '#!/usr/bin/env bash\nexport HOME="$REMOTE_HOME" FAKE_HOSTNAME=elmbox\n'
        'export FAIL_MONARCH_IMPORT="$REMOTE_FAIL"\nexec bash -s\n',
    )
    env = os.environ | {
        "HOME": str(local), "REMOTE_HOME": str(remote), "DGXM_SIBLING": "192.0.2.12",
        "PATH": _path(local), "REAL_PYTHON": sys.executable, "DGXM_TORCHAUDIO_DONOR": "",
        "TORCH_METADATA_VERSION": "2.12.0+cu132", "FAKE_HOSTNAME": "oakbox", "CHECK_ENDPOINTS": "1",
        "FAIL_MONARCH_IMPORT": "1" if status and not worker else "0", "REMOTE_FAIL": "1" if status else "0",
    }
    for prefix in ("", "LOGS_", "METRICS_", "TRACES_"):
        env[f"OTEL_EXPORTER_OTLP_{prefix}ENDPOINT"] = "inherited"
    args = ["bash", str(SCRIPT), "--comfy"]
    if worker:
        args.append("--worker")
    result = subprocess.run(args, cwd=REPO, env=env, text=True, capture_output=True)
    assert result.returncode == status, result.stderr
    for box in (("oakbox", "elmbox") if worker else ("oakbox",)):
        note = _HEAD.replace("oakbox", box)
        assert result.stderr.count(note) == 2
        assert result.stderr.index(note) < result.stderr.index(f"clean import on {box}") < result.stderr.rindex(note)
    assert result.stdout.count("comfy layer done") == int(worker) + int(status == 0)


def test_comfy_bootstrap_installs_stock_xfuser_from_the_index_under_the_torch_constraint(tmp_path):
    home, log = _fake_home(tmp_path)
    result = _run(home, log, fail_probe=False)

    assert result.returncode == 0, result.stderr
    closure = next(
        line for line in log.read_text().splitlines()
        if "xfuser==0.8.0" in line
    )
    assert "constraint=torch==2.15.0+cu132" in closure
    # Stock 0.8.0 comes from the index: no local wheel directory, no builder.
    assert "--find-links" not in log.read_text()
    assert "arg=xfuser==0.8.0" in closure
    assert "arg=yunchang==0.6.4" in closure
    assert "npuimport1" not in log.read_text()


def test_missing_torch_metadata_stops_before_comfy_dependency_resolution(tmp_path):
    home, log = _fake_home(tmp_path)
    result = _run(home, log, fail_probe=True)

    assert result.returncode != 0
    assert "torch distribution metadata" in result.stderr
    assert "requirements.txt" not in log.read_text()
    assert "diffusers==" not in log.read_text()
    assert "xfuser==" not in log.read_text()


def test_worker_stream_installs_stock_xfuser_without_a_peer_checkout(tmp_path):
    local_home, _ = _fake_home(tmp_path / "local")
    remote_home, _ = _fake_home(tmp_path / "remote")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    stream = tmp_path / "worker-stream.sh"
    remote_output = tmp_path / "remote-output.log"
    _write_executable(
        fake_bin / "ssh",
        """#!/usr/bin/env bash
set -euo pipefail
cat > "$STREAM_CAPTURE"
env HOME="$REMOTE_HOME" bash -s < "$STREAM_CAPTURE" > "$REMOTE_OUTPUT" 2>&1
""",
    )
    env = os.environ | {
        "HOME": str(local_home),
        "DGXM_SIBLING": "192.0.2.12",
        "STREAM_CAPTURE": str(stream),
        "REMOTE_HOME": str(remote_home),
        "REMOTE_OUTPUT": str(remote_output),
        "PATH": _path(local_home, fake_bin),
    }

    result = subprocess.run(
        ["bash", str(SCRIPT), "--comfy", "--worker"],
        cwd=REPO,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    payload = stream.read_text()
    # The peer installs from the index, so the stream carries no builder or wheel.
    assert "XFUSER_PIN=xfuser==0.8.0" in payload
    assert "build_xfuser_compat_wheel" not in payload
    assert "OFFICIAL_SHA256" not in payload
    remote_pip = remote_output.read_text()
    closure = next(
        line for line in remote_pip.splitlines()
        if "xfuser==0.8.0" in line
    )
    assert "constraint=torch==2.15.0+cu132" in closure
    assert "--find-links" not in closure


def test_metadata_without_runtime_cuda_suffix_constrains_every_comfy_resolution(tmp_path):
    home, log = _fake_home(tmp_path)
    # The runtime may expose 2.12.0+cu130 while pip owns distribution 2.12.0.
    # Resolution must use metadata even when runtime reports a different string.
    python = home / "monarch-env" / "bin" / "python"
    source = python.read_text().replace(
        "elif [[",
        "elif [[ \"$*\" == *'print(torch.__version__)'* ]]; then\n"
        "  printf '2.12.0+cu130\\n'\nelif [[",
        1,
    )
    _write_executable(python, source)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0")

    assert result.returncode == 0, result.stderr
    resolutions = [
        line for line in log.read_text().splitlines()
        if any(package in line for package in ("requirements.txt", "diffusers==", "xfuser=="))
    ]
    assert len(resolutions) == 3
    assert all("constraint=torch==2.12.0 " in line for line in resolutions)


def _comfy(home: Path, version: str | None, requirements: str = "") -> None:
    """Give the fake ComfyUI a version file (None: none) and a requirements list."""
    comfy = home / "ComfyUI"
    (comfy / "requirements.txt").write_text(requirements)
    if version is not None:
        (comfy / "comfyui_version.py").write_text(
            f'# This file is automatically generated.\n__version__ = "{version}"\n')


@pytest.mark.parametrize(("version", "requirements"), [
    ("0.38.0", "torch\ntorchvision\n"),
    ("0.39.2", "numpy\n# torchaudio\ntorchaudiox\n"),
    ("1.0.0", ""),
    (None, ""),
])
def test_comfy_without_torchaudio_needs_no_donor_and_warns(tmp_path, version, requirements):
    home, log = _fake_home(tmp_path)
    _comfy(home, version, requirements)
    result = _run(home, log, fail_probe=False, extra_env={"NO_TORCHAUDIO": "1"})

    assert result.returncode == 0, result.stderr
    assert "WARNING: no working torchaudio; this ComfyUI does not list it" in result.stderr
    assert "FAIL" not in result.stderr
    assert "comfy layer done" in result.stdout


@pytest.mark.parametrize(("version", "requirements"), [
    ("0.37.1", ""),
    ("0.3.43", "numpy\n"),
    ("0.39.2", "torch\ntorchaudio\n"),
    ("0.39.2", "torchaudio>=2.0\n"),
])
def test_comfy_that_needs_torchaudio_refuses_without_a_donor(tmp_path, version, requirements):
    home, log = _fake_home(tmp_path)
    _comfy(home, version, requirements)
    result = _run(home, log, fail_probe=False, extra_env={"NO_TORCHAUDIO": "1"})

    assert result.returncode != 0
    assert "FAIL: no working torchaudio" in result.stderr
    assert "DGXM_TORCHAUDIO_DONOR" in result.stderr
    assert "WARNING" not in result.stderr


def test_working_torchaudio_skips_the_donor_step_and_the_warning(tmp_path):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1", "torchaudio\n")
    result = _run(home, log, fail_probe=False)

    assert result.returncode == 0, result.stderr
    assert "torchaudio" not in result.stderr
    assert "comfy layer done" in result.stdout


@pytest.mark.parametrize(("version", "requirements"), [
    ("0.39.2", ""),       # a ComfyUI that does not list torchaudio
    ("0.37.1", ""),       # one that still needs it
])
def test_an_installed_torchaudio_that_fails_to_import_is_not_treated_as_absent(
    tmp_path, version, requirements,
):
    """A broken build stays installed, and Transformers imports it when present.

    Skipping the donor step does not make it absent, so the helper must stop
    with the repair instead of printing done (docs/INSTALL.md).
    """
    home, log = _fake_home(tmp_path)
    _comfy(home, version, requirements)
    _torchaudio(home, "broken")
    result = _run(home, log, fail_probe=False)

    assert result.returncode != 0
    assert "torchaudio 2.11.1 is installed but does not import" in result.stderr
    assert "pip uninstall torchaudio" in result.stderr
    assert "pip uninstall torchaudio only if pip manages it with a complete RECORD" in result.stderr
    if version == "0.37.1":
        assert "needs a replacement" in result.stderr
    assert "WARNING" not in result.stderr
    assert "comfy layer done" not in result.stdout


@pytest.mark.parametrize("version", ["0.39.2", "0.37.1"])
@pytest.mark.parametrize("state", ["absent", "working"])
def test_absent_and_working_torchaudio_keep_their_outcomes(tmp_path, version, state):
    home, log = _fake_home(tmp_path)
    _comfy(home, version)
    _torchaudio(home, state)
    result = _run(home, log, fail_probe=False)

    if state == "working":
        assert result.returncode == 0, result.stderr
        assert "torchaudio" not in result.stderr
        assert "comfy layer done" in result.stdout
    elif version == "0.39.2":
        assert result.returncode == 0, result.stderr
        assert "WARNING: no working torchaudio; this ComfyUI does not list it" in result.stderr
        assert "comfy layer done" in result.stdout
    else:
        assert result.returncode != 0
        assert "FAIL: no working torchaudio" in result.stderr
        assert "is installed but does not import" not in result.stderr


@pytest.mark.parametrize("donor_state", ["working", "broken"])
def test_a_donor_copy_must_import_before_the_layer_reports_done(tmp_path, donor_state):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor = tmp_path / "donor env"
    donor_site = donor / "lib" / "site-packages"
    donor_site.mkdir(parents=True)
    (donor / "bin").mkdir()
    _write_executable(donor / "bin" / "python",
                      f"#!/usr/bin/env bash\nprintf '%s\\n' {shlex.quote(str(donor_site))}\n")
    package = donor_site / "torchaudio"
    package.mkdir()
    (package / "__init__.py").write_text(
        "" if donor_state == "working" else "raise OSError('undefined symbol')\n")
    (donor_site / "torchaudio-2.11.0.dist-info").mkdir()
    (donor_site / "torchaudio-2.11.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: torchaudio\nVersion: 2.11.0\n")
    result = _run(home, log, fail_probe=False,
                  extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})

    assert "torchaudio copied from" in result.stdout
    if donor_state == "working":
        assert result.returncode == 0, result.stderr
        assert "comfy layer done" in result.stdout
    else:
        assert result.returncode != 0
        assert "does not import after the copy" in result.stderr
        assert "comfy layer done" not in result.stdout


def test_a_leftover_dist_info_with_no_module_reads_absent(tmp_path):
    """Transformers checks the import system before it imports torchaudio, so a
    dist-info with no module is never imported and ComfyUI starts: absent."""
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.39.2")
    _torchaudio(home, "metadata-only")
    result = _run(home, log, fail_probe=False)

    assert result.returncode == 0, result.stderr
    assert "WARNING: no working torchaudio; this ComfyUI does not list it" in result.stderr
    assert "is installed but does not import" not in result.stderr
    assert "comfy layer done" in result.stdout


def test_the_helper_installs_the_torch_the_release_runs_on(tmp_path):
    home, log = _fake_home(tmp_path)
    result = _run(home, log, fail_probe=False)

    assert result.returncode == 0, result.stderr
    installs = [line for line in log.read_text().splitlines() if "arg=torch==" in line]
    assert installs == [
        "pip arg=install arg=-q arg=torch==2.15.0 arg=--index-url arg=https://download.pytorch.org/whl/cu132"]
    # A rerun over the same torch has nothing to announce.
    assert "replaces torch" not in result.stdout + result.stderr


@pytest.mark.parametrize("installed", ["2.12.0+cu132", "2.12.0", "2.16.0+cu132"])
def test_a_rerun_says_which_torch_it_replaces(tmp_path, installed):
    """The helper once put its own older torch over the release's without a word."""
    home, log = _fake_home(tmp_path)
    result = _run(home, log, fail_probe=False, metadata_version=installed)

    assert result.returncode == 0, result.stderr
    assert f"NOTE: this run replaces torch {installed} with torch 2.15.0 in ~/monarch-env on oakbox." in result.stderr
    assert f"NOTE: torch {installed} was replaced with torch 2.15.0 in ~/monarch-env on oakbox." in result.stderr


def test_a_torch_install_that_failed_claims_no_replacement(tmp_path):
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"FAIL_PIP_ON": "torch==2.15.0"})

    assert result.returncode == 9
    assert "NOTE: this run replaces torch 2.12.0+cu132" in result.stderr
    assert "was replaced" not in result.stderr and "asks for" not in result.stderr


def _companion(home: Path, name: str, version: str, requires: str | None) -> None:
    """Put a package beside torch in the fake environment, with the torch its record asks for."""
    site = home / "site-packages"
    shutil.rmtree(site / name, ignore_errors=True)
    for old in site.glob(f"{name}-*.dist-info"):
        shutil.rmtree(old)
    (site / name).mkdir()
    (site / name / "__init__.py").write_text("")
    record = site / f"{name}-{version}.dist-info"
    record.mkdir()
    (record / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nRequires-Dist: numpy\n"
        + (f"Requires-Dist: {requires}\n" if requires else ""))


_REMEDY = {
    "torchvision": "  - torchvision 0.27.0 asks for torch==2.12.0: install a torchvision build "
                   "compatible with torch 2.15.0 and its CUDA build",
    "torchaudio": "  - torchaudio 2.11.0 asks for torch==2.12.0: install a build that loads against torch "
                  "2.15.0, or remove it with ~/monarch-env/bin/pip uninstall torchaudio "
                  "only if it is optional and pip manages it with a complete RECORD",
    "sageattention": "  - sageattention 2.2.0 found: rebuild it "
                     "against torch 2.15.0 and leave --sage off until then",
}


_HEAD = "NOTE: torch 2.12.0+cu132 was replaced with torch 2.15.0 in ~/monarch-env on oakbox."
_NOTHING = (" No conflict found in readable, unmarked torch version requirements for torchvision or "
            "torchaudio. No sageattention found.")


def _place(home: Path, name: str) -> None:
    if name == "torchvision":
        _companion(home, name, "0.27.0", "torch==2.12.0")
    elif name == "torchaudio":
        _companion(home, name, "2.11.0", "torch==2.12.0")
    else:
        _companion(home, name, "2.2.0", None)


def _block(stderr: str) -> list[str]:
    """The lines of the last companion block on stderr."""
    lines = stderr.splitlines()
    start = max(index for index, line in enumerate(lines) if line.startswith("NOTE: torch "))
    return lines[start:]


@pytest.mark.parametrize("present", [
    ("torchvision",), ("torchaudio",), ("sageattention",), ("torchvision", "torchaudio", "sageattention"),
])
def test_a_replaced_torch_names_each_companion_it_can_see_and_its_remedy(tmp_path, present):
    """A note that only said torch changed left a broken environment with no remedy named."""
    home, log = _fake_home(tmp_path)
    for name in present:
        _place(home, name)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    block = [_HEAD + " Check these installed packages:",
             *(_REMEDY[name] for name in ("torchvision", "torchaudio", "sageattention") if name in present)]
    assert _block(result.stderr) == block
    # Once where it happens and once as the last lines of the run.
    assert result.stderr.count(block[0]) == 2
    for name, line in _REMEDY.items():
        assert result.stderr.count(line) == (2 if name in present else 0)


@pytest.mark.parametrize(("name", "requires"), [
    ("torchvision", "torch (>=2.14.0)"), ("torchvision", "torch>=2.11,<2.16"), ("torchaudio", "torch~=2.15.0"),
    ("torchaudio", "torch==2.15.0"), ("torchvision", "torch==2.15.*"), ("torchvision", "torchdata==0.1"),
    ("torchvision", None), ("torchaudio", 'torch==2.12.0; sys_platform == "win32"'),
    # The edges of each comparison: the new torch itself, a shorter version, a prefix.
    ("torchvision", "torch>=2.15.0"), ("torchvision", "torch<=2.15.0"), ("torchaudio", "torch==2.15"),
    ("torchvision", "torch~=2.14"), ("torchvision", "torch==2.*"), ("torchvision", "torch!=2.12.*"),
])
def test_a_companion_whose_record_accepts_the_new_torch_is_not_named(tmp_path, name, requires):
    home, log = _fake_home(tmp_path)
    _companion(home, name, "9.9.9", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert _block(result.stderr) == [_HEAD + _NOTHING]


@pytest.mark.parametrize("requires", [
    "torch==2.12.0", "torch (==2.12.0)", "torch<2.15", "torch>=2.16", "torch~=2.12.0", "torch!=2.15.0",
    "torch==2.12.*", "torch>2.15.0", "torch<=2.14.1", "torch~=2.15.1", "torch!=2.15.*",
])
def test_a_record_that_refuses_the_new_torch_is_named_with_what_it_asks_for(tmp_path, requires):
    home, log = _fake_home(tmp_path)
    _companion(home, "torchvision", "0.27.0", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    asked = requires.replace(" (", "").replace(")", "")
    assert _block(result.stderr)[1].startswith(f"  - torchvision 0.27.0 asks for {asked}: ")


@pytest.mark.parametrize("requires", [
    'torch<2.15,>=2; sys_platform == "win32"',
    'torch>=2,<2.15; sys_platform == "win32"',
    'torch>=2,!=2.15.*,<3; sys_platform == "linux"',
    "torch<2.15,unknown",
    "torch>=2,unknown,<2.15",
])
def test_an_unreadable_or_marked_requirement_is_skipped_as_a_whole(tmp_path, requires):
    home, log = _fake_home(tmp_path)
    _companion(home, "torchaudio", "2.11.0", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert result.stderr.count(_HEAD + _NOTHING) == 2
    assert "uninstall torchaudio" not in result.stderr


@pytest.mark.parametrize("requires", [
    'torch<2.15,>=2; sys_platform == "win32"\nRequires-Dist: torch==2.12.0',
    'torch==2.12.0\nRequires-Dist: torch>=2,<2.15; sys_platform == "linux"',
])
def test_a_marker_does_not_hide_a_separate_incompatible_requirement(tmp_path, requires):
    home, log = _fake_home(tmp_path)
    _companion(home, "torchaudio", "2.11.0", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert result.stderr.count(_REMEDY["torchaudio"]) == 2
    assert result.stderr.count("uninstall torchaudio") == 2


@pytest.mark.parametrize("requires", ["torch<2.15,>=2", "torch>=2,<2.15"])
def test_any_incompatible_clause_of_an_unmarked_requirement_counts(tmp_path, requires):
    home, log = _fake_home(tmp_path)
    _companion(home, "torchaudio", "2.11.0", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert result.stderr.count(f"torchaudio 2.11.0 asks for {requires}:") == 2


@pytest.mark.parametrize(("requires", "installed", "advice"), [
    ("torch==2.12.0,", "2.15.0", "torch==2.12.0"),
    ("torch!=2.15.0,", "2.15.0", "torch!=2.15.0"),
    ("torch==2.15.0,", "2.15.0", None),
    ("torch ( < 2.14, >= 2, )", "2.15.0", "torch<2.14,>=2"),
    ("torch>=2, <2.14,", "2.15.0", "torch>=2,<2.14"),
    ("ToRCH[extra] ( == 2.12 )", "2.15.0", "ToRCH[extra]==2.12"),
    ("TORCH != 2.15.*", "2.15.0", "TORCH!=2.15.*"),
    ("torch-other==2.12", "2.15.0", None),
    ("torch==2.15.*", "2.15.0+cu132", None),
    ("torch==2.15.0", "2.15.0+cu132", None),
    ("torch==2.15.0+cu132", "2.15.0+cu132", None),
    ("torch==2.15.0+cu132", "2.15.0", "torch==2.15.0+cu132"),
    ("torch!=2.15.0+cpu", "2.15.0+cu132", None),
    ("torch==2.15.0rc1", "2.15.0", "torch==2.15.0rc1"),
    ("torch>2.15.0rc1", "2.15.0", None),
    ("torch==2.15.0.post1", "2.15.0", "torch==2.15.0.post1"),
    ("torch @ https://example.org/archive.whl", "2.15.0", None),
    ('torch<2.14,>=2; python_version >= "3"', "2.15.0", None),
])
def test_the_companion_note_matches_the_installed_distribution(tmp_path, requires, installed, advice):
    parsed = Requirement(requires)
    incompatible = (parsed.name.lower() == "torch" and parsed.marker is None and parsed.url is None
                    and Version(installed) not in parsed.specifier)
    assert incompatible == (advice is not None)
    home, log = _fake_home(tmp_path)
    _installed_torch(home, installed)
    _companion(home, "torchaudio", "2.11.0", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")
    assert result.returncode == 0, result.stderr
    if advice is None:
        assert result.stderr.count(_HEAD + _NOTHING) == 2
        assert "uninstall torchaudio" not in result.stderr
    else:
        expected = _REMEDY["torchaudio"].replace("torch==2.12.0", advice)
        assert result.stderr.count(expected) == 2
        assert _block(result.stderr)[1:] == [expected]


@pytest.mark.parametrize("requires", [
    "torch<2.14,>=2garbage", "torch>=2garbage,<2.14", "torch (==2.12", "torch==2.12)",
    "torch==2.12.0,>=2.*", "torch<2.14,>=2+bad",
])
def test_a_malformed_version_never_justifies_an_uninstall(tmp_path, requires):
    with pytest.raises(InvalidRequirement):
        Requirement(requires)
    home, log = _fake_home(tmp_path)
    _companion(home, "torchaudio", "2.11.0", requires)
    _companion(home, "torchvision", "0.27.0", requires + "\nRequires-Dist: torch==2.12.0")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")
    assert result.returncode == 0, result.stderr
    assert "uninstall torchaudio" not in result.stderr
    assert result.stderr.count(_REMEDY["torchvision"]) == 2
    assert _block(result.stderr)[1:] == [_REMEDY["torchvision"]]


def test_the_companion_check_can_use_only_the_parser_bundled_with_pip(tmp_path):
    home, log = _fake_home(tmp_path)
    reader = home / "reader"
    vendor = reader / "pip" / "_vendor"
    vendor.mkdir(parents=True)
    (reader / "packaging").rename(vendor / "packaging")
    _companion(home, "torchvision", "0.27.0", "torch==2.12.0,")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")
    assert result.returncode == 0, result.stderr
    assert result.stderr.count(_REMEDY["torchvision"]) == 2
    assert "arg=packaging" not in log.read_text()


def test_a_legacy_pip_parser_cannot_justify_a_remedy(tmp_path):
    import pip
    from pip._vendor.packaging.requirements import InvalidRequirement as PipInvalidRequirement
    from pip._vendor.packaging.requirements import Requirement as PipRequirement

    home, log = _fake_home(tmp_path)
    reader = home / "reader"
    (reader / "packaging").unlink()
    (reader / "pip").symlink_to(Path(pip.__file__).parent, target_is_directory=True)
    malformed = "torch<2.14,>=2garbage"
    _companion(home, "torchaudio", "2.11.0", malformed)
    _companion(home, "torchvision", "0.27.0", "torch==2.12.0,")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")
    assert result.returncode == 0, result.stderr
    assert "uninstall torchaudio" not in result.stderr and "Traceback" not in result.stderr
    try:
        PipRequirement("torch==2.12.0,")
    except PipInvalidRequirement:
        assert result.stderr.count("did not run: check each against torch 2.15.0 by hand.") == 2
        assert _NOTHING not in result.stderr
    else:
        assert result.stderr.count(_REMEDY["torchvision"]) == 2


@pytest.mark.parametrize("problem", ["no parser", "missing", "invalid", "stale"])
@pytest.mark.parametrize("failure", [False, True])
def test_an_unavailable_reader_preserves_cleanup_and_install_status(tmp_path, problem, failure):
    home, log = _fake_home(tmp_path)
    if problem == "no parser":
        (home / "reader" / "packaging").unlink()
    else:
        _installed_torch(home, {"missing": None, "invalid": "broken", "stale": "2.12.0"}[problem])
    _place(home, "torchaudio")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    extra = {"TMPDIR": str(scratch)}
    if failure:
        extra["FAIL_PIP_ON"] = "diffusers==0.38.0"
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132", extra_env=extra)
    assert result.returncode == (9 if failure else 0), result.stderr
    assert not list(scratch.iterdir())
    assert result.stderr.count("did not run: check each against torch 2.15.0 by hand.") == 2
    assert _NOTHING not in result.stderr and "uninstall torchaudio" not in result.stderr
    assert "Traceback" not in result.stderr and "arg=packaging" not in log.read_text()


def test_a_record_with_two_torch_lines_names_its_package_once(tmp_path):
    home, log = _fake_home(tmp_path)
    _companion(home, "torchvision", "0.27.0", "torch==2.12.0\nRequires-Dist: torch<2.15")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert _block(result.stderr)[1:] == [_REMEDY["torchvision"]]


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("evidence", ["newer minimum", "present", "marked", "unknown"])
def test_the_companion_notes_distinguish_observations_from_build_history(tmp_path, evidence, failure):
    home, log = _fake_home(tmp_path)
    extra = {"FAIL_MONARCH_IMPORT": "1"} if failure else {}
    if evidence == "newer minimum":
        _companion(home, "torchaudio", "2.11.0", "torch>=2.16")
    elif evidence == "present":
        _place(home, "sageattention")
    elif evidence == "marked":
        _companion(home, "torchvision", "0.27.0", 'torch>=2.16; python_version >= "3.8"')
    else:
        extra["FAIL_COMPANION_PROBE"] = "1"

    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132", extra_env=extra)
    assert result.returncode == (5 if failure else 0), result.stderr
    assert result.stderr.count(_HEAD) == 2
    if evidence == "newer minimum":
        assert result.stderr.count("torchaudio 2.11.0 asks for torch>=2.16") == 2
    elif evidence == "present":
        assert result.stderr.count("sageattention 2.2.0") == 2
        assert result.stderr.count("leave --sage off") == 2
    elif evidence == "marked":
        assert "torch>=2.16" not in result.stderr
        assert result.stderr.count(_NOTHING) == 2
    else:
        assert result.stderr.count("did not run") == 2
    assert "compiled against the old torch" not in result.stderr.lower()
    assert "built for the old torch" not in result.stderr.lower()


def test_a_sageattention_with_no_package_record_is_still_named(tmp_path):
    """A build copied in by hand has compiled kernels and no record for pip to list."""
    home, log = _fake_home(tmp_path)
    package = home / "site-packages" / "sageattention"
    package.mkdir()
    (package / "__init__.py").write_text("")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert _block(result.stderr)[1:] == [
        "  - sageattention (no package record) found: rebuild it "
        "against torch 2.15.0 and leave --sage off until then"]


def test_a_companion_check_that_could_not_run_says_so_and_claims_nothing(tmp_path):
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"FAIL_COMPANION_PROBE": "1"})

    assert result.returncode == 0, result.stderr
    assert _block(result.stderr) == [
        _HEAD + " The check of torchvision, torchaudio and sageattention did not run: check each against "
        "torch 2.15.0 by hand."]
    assert result.stderr.count(_HEAD) == 2
    assert _NOTHING not in result.stderr


def test_an_unchanged_torch_checks_no_companion(tmp_path):
    home, log = _fake_home(tmp_path)
    for name in _REMEDY:
        _place(home, name)
    result = _run(home, log, fail_probe=False)

    assert result.returncode == 0, result.stderr
    assert "NOTE: torch" not in result.stderr and "asks for" not in result.stderr


def test_the_companion_block_is_last_when_a_later_step_fails_and_the_status_stands(tmp_path):
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"FAIL_PIP_ON": "diffusers==0.38.0"})

    assert result.returncode == 9
    assert _block(result.stderr)[1:] == [_REMEDY["torchvision"]]
    assert result.stderr.count(_REMEDY["torchvision"]) == 2


def test_the_companion_block_is_last_when_the_first_import_after_the_new_torch_fails(tmp_path):
    """The import that follows the torch install is the step most likely to fail once torch changed."""
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"FAIL_MONARCH_IMPORT": "1"})

    assert result.returncode == 5
    assert "constraint=" not in result.stdout  # the ComfyUI layer never started
    assert _block(result.stderr)[1:] == [_REMEDY["torchvision"]]
    assert result.stderr.count(_REMEDY["torchvision"]) == 2


def test_the_other_box_prints_its_own_companion_block_last(tmp_path):
    local_home, _ = _fake_home(tmp_path / "local")
    remote_home, _ = _fake_home(tmp_path / "remote")
    _place(remote_home, "sageattention")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    remote_errors = tmp_path / "remote-stderr.log"
    _write_executable(
        fake_bin / "ssh",
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "env HOME=\"$REMOTE_HOME\" FAKE_HOSTNAME=elmbox TORCH_METADATA_VERSION=2.12.0+cu132 bash -s"
        " > /dev/null 2> \"$REMOTE_ERRORS\"\n")
    env = os.environ | {
        "HOME": str(local_home), "DGXM_SIBLING": "192.0.2.12", "REMOTE_HOME": str(remote_home),
        "REMOTE_ERRORS": str(remote_errors), "REAL_PYTHON": sys.executable, "DGXM_TORCHAUDIO_DONOR": "",
        "TORCH_METADATA_VERSION": "2.15.0+cu132", "PATH": _path(local_home, fake_bin),
    }
    result = subprocess.run(["bash", str(SCRIPT), "--comfy", "--worker"], cwd=REPO, env=env, text=True,
                            capture_output=True)

    assert result.returncode == 0, result.stderr
    assert "NOTE: torch" not in result.stderr
    # A reader on this box sees the other box's lines: each note says which box it is about.
    remote = remote_errors.read_text()
    there = "NOTE: torch 2.12.0+cu132 was replaced with torch 2.15.0 in ~/monarch-env on elmbox."
    assert "NOTE: this run replaces torch 2.12.0+cu132 with torch 2.15.0 in ~/monarch-env on elmbox." in remote
    assert _block(remote) == [there + " Check these installed packages:", _REMEDY["sageattention"]]
    assert remote.count(there) == 2 and remote.count(_REMEDY["sageattention"]) == 2
    assert "oakbox" not in remote
    # The constraint folder of the other box is still removed by the same exit handler.
    assert "torch-constraint" not in remote


def test_each_box_that_replaced_torch_names_itself_in_its_own_block(tmp_path):
    local_home, _ = _fake_home(tmp_path / "local")
    remote_home, _ = _fake_home(tmp_path / "remote")
    _place(local_home, "torchvision")
    _place(remote_home, "sageattention")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    # ssh hands the other box's stderr to this terminal, between this box's own lines.
    _write_executable(
        fake_bin / "ssh",
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "env HOME=\"$REMOTE_HOME\" FAKE_HOSTNAME=elmbox bash -s > /dev/null\n")
    env = os.environ | {
        "HOME": str(local_home), "DGXM_SIBLING": "192.0.2.12", "REMOTE_HOME": str(remote_home),
        "REAL_PYTHON": sys.executable, "DGXM_TORCHAUDIO_DONOR": "",
        "TORCH_METADATA_VERSION": "2.12.0+cu132", "PATH": _path(local_home, fake_bin),
    }
    result = subprocess.run(["bash", str(SCRIPT), "--worker"], cwd=REPO, env=env, text=True,
                            capture_output=True)

    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    here = _HEAD + " Check these installed packages:"
    there = here.replace("oakbox", "elmbox")
    # This box's first block, the other box's two, then this box's again as the last lines.
    assert [line for line in lines if line.startswith(("NOTE: torch", "  - "))] == [
        here, _REMEDY["torchvision"], there, _REMEDY["sageattention"], there, _REMEDY["sageattention"],
        here, _REMEDY["torchvision"]]
    assert lines[-2:] == [here, _REMEDY["torchvision"]]


@pytest.mark.parametrize("fake_hostname", ["printf 'half a name'\nexit 1\n", "exit 0\n"])
def test_a_box_that_cannot_say_its_name_is_called_this_box(tmp_path, fake_hostname):
    """The helper stops at the first failing command: a name it cannot read must not be one."""
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    _write_executable(home / "fake-bin" / "hostname", "#!/usr/bin/env bash\n" + fake_hostname)
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132")

    assert result.returncode == 0, result.stderr
    assert ("NOTE: this run replaces torch 2.12.0+cu132 with torch 2.15.0 in ~/monarch-env on this box."
            in result.stderr)
    head = "NOTE: torch 2.12.0+cu132 was replaced with torch 2.15.0 in ~/monarch-env on this box."
    assert _block(result.stderr) == [head + " Check these installed packages:",
                                     _REMEDY["torchvision"]]
    assert result.stderr.count(head) == 2


def test_the_last_block_leaves_out_a_torchvision_the_requirements_step_replaced(tmp_path):
    """The repeat was the text computed before the ComfyUI layer, which can replace what it names."""
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    _place(home, "sageattention")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"PIP_REPLACES_TORCHVISION": "1"})

    assert result.returncode == 0, result.stderr
    assert _block(result.stderr) == [_HEAD + " Check these installed packages:",
                                     _REMEDY["sageattention"]]
    # Named once, where the torch step ended, while it was still the old build.
    assert result.stderr.count(_REMEDY["torchvision"]) == 1
    assert result.stderr.count(_REMEDY["sageattention"]) == 2


@pytest.mark.parametrize("donor_asks", [None, "torch==2.12.0"])
def test_the_last_block_never_says_to_remove_the_torchaudio_this_run_copied(tmp_path, donor_asks):
    """Following the repeated line removed the working copy the same run had just made."""
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _companion(home, "torchaudio", "2.9.0", "torch==2.9.0")
    site = home / "site-packages"
    (site / "torchaudio" / "__init__.py").write_text("raise OSError('undefined symbol')\n")
    donor, donor_site = _donor(tmp_path)
    if donor_asks:
        with (donor_site / "torchaudio-2.11.0.dist-info" / "METADATA").open("a") as record:
            record.write(f"Requires-Dist: {donor_asks}\n")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})

    assert result.returncode == 0, result.stderr
    assert "comfy layer done" in result.stdout
    remove = "remove it with ~/monarch-env/bin/pip uninstall torchaudio"
    old = "  - torchaudio 2.9.0 asks for torch==2.9.0: install a build that loads against torch 2.15.0, or " + remove
    # The old build is named once, before the layer replaced it, and never at the end.
    assert result.stderr.count(old) == 1
    assert result.stderr.count(old + " only if it is optional and pip manages it with a complete RECORD") == 1
    assert result.stderr.count(remove) == 1
    if donor_asks:
        assert _block(result.stderr) == [
            _HEAD + " Check these installed packages:",
            "  - torchaudio 2.11.0 asks for torch==2.12.0: this run copied it from DGXM_TORCHAUDIO_DONOR "
            "and it imports against torch 2.15.0. Check compatibility before use"]
    else:
        assert _block(result.stderr) == [_HEAD + _NOTHING]


def test_a_donor_import_does_not_certify_the_build_or_cancel_a_conflict(tmp_path):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "absent")
    donor, site = _donor(tmp_path)
    with (site / "torchaudio-2.11.0.dist-info" / "METADATA").open("a") as record:
        record.write("Requires-Dist: torch>=2.16\n")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})
    assert result.returncode == 0, result.stderr
    note = "\n".join(_block(result.stderr))
    assert "torchaudio 2.11.0 asks for torch>=2.16" in note
    assert "copied" in note and "import" in note
    assert "so keep it" not in note
    assert "built for the old torch" not in note.lower()
    assert "uninstall torchaudio" not in note


def test_a_copied_torchaudio_that_does_not_import_is_not_called_one_to_keep(tmp_path):
    """Do not claim an import succeeded when the donor failed."""
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor, donor_site = _donor(tmp_path)
    (donor_site / "torchaudio" / "__init__.py").write_text("raise OSError('undefined symbol')\n")
    with (donor_site / "torchaudio-2.11.0.dist-info" / "METADATA").open("a") as record:
        record.write("Requires-Dist: torch==2.12.0\n")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})

    assert result.returncode == 1
    assert "does not import after the copy" in result.stderr
    assert "and it imports against torch" not in result.stderr
    assert _block(result.stderr) == [_HEAD + " Check these installed packages:",
                                     _REMEDY["torchaudio"]]


def test_a_stale_torchvision_beside_a_copied_torchaudio_keeps_its_own_remedy(tmp_path):
    """The donor import says nothing about torchvision.
    Its conflicting requirement still needs a remedy."""
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _companion(home, "torchaudio", "2.9.0", "torch==2.9.0")
    (home / "site-packages" / "torchaudio" / "__init__.py").write_text("raise OSError('undefined symbol')\n")
    _place(home, "torchvision")
    donor, donor_site = _donor(tmp_path)
    with (donor_site / "torchaudio-2.11.0.dist-info" / "METADATA").open("a") as record:
        record.write("Requires-Dist: torch==2.12.0\n")
    result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                  extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})

    assert result.returncode == 0, result.stderr
    assert _block(result.stderr) == [
        _HEAD + " Check these installed packages:",
        _REMEDY["torchvision"],
        "  - torchaudio 2.11.0 asks for torch==2.12.0: this run copied it from DGXM_TORCHAUDIO_DONOR "
        "and it imports against torch 2.15.0. Check compatibility before use"]


def _pip_locks_the_constraint_folder(home: Path, *, fails: bool = True) -> None:
    """Make the fake pip put a folder the helper cannot empty inside the
    constraint folder in the diffusers call, and then fail with 9 or go on."""
    pip = home / "monarch-env" / "bin" / "pip"
    pip.write_text(pip.read_text().replace("set -euo pipefail\n", """set -euo pipefail
if [[ " $* " == *" diffusers==0.38.0 "* ]]; then
  for word in "$@"; do case "$word" in */torch-constraint.txt) folder="${word%/*}" ;; esac; done
  mkdir "$folder/locked"
  : > "$folder/locked/file"
  chmod 500 "$folder/locked"
  FAILS
fi
""".replace("FAILS", "exit 9" if fails else ":"), 1))


def _left(folder: Path, box: str = "oakbox") -> str:
    return f"NOTE: the temporary folder {folder} on {box} could not be removed: remove it by hand."


@pytest.mark.skipif(os.geteuid() == 0, reason="root empties a folder whatever its mode")
@pytest.mark.parametrize("box", ["oakbox", "this box"])
def test_a_constraint_folder_that_cannot_be_removed_costs_neither_the_status_nor_the_note(tmp_path, box):
    """A removal that failed in the exit handler ended the handler, so the run
    exited 1 in place of the failing step's status and the last note, wanted
    most when a step failed, was never printed. The line that names the folder
    names its box too, and a box that cannot say its name stops nothing."""
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    if box == "this box":
        _write_executable(home / "fake-bin" / "hostname", "#!/usr/bin/env bash\nexit 1\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _pip_locks_the_constraint_folder(home)
    try:
        result = _run(home, log, fail_probe=False, metadata_version="2.12.0+cu132",
                      extra_env={"TMPDIR": str(scratch)})
        (left,) = scratch.iterdir()
    finally:
        for locked in scratch.glob("*/locked"):
            locked.chmod(0o700)

    assert result.returncode == 9, result.stderr
    assert result.stderr.splitlines()[-3:] == [
        _HEAD.replace("oakbox", box) + " Check these installed packages:",
        _REMEDY["torchvision"],
        _left(left, box)]
    # The removal's own complaint is not shown: the one line says what to do.
    assert "rm:" not in result.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root empties a folder whatever its mode")
@pytest.mark.parametrize("installed", ["2.12.0+cu132", "2.15.0+cu132"])
def test_a_layer_that_went_well_goes_on_when_its_folder_cannot_be_removed(tmp_path, installed):
    """The removal after the three constrained installs stood bare under set -e:
    with every install passing, a folder that could not be removed stopped the
    run with exit 1 before the torchvision and torchaudio steps."""
    home, log = _fake_home(tmp_path)
    _place(home, "torchvision")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _pip_locks_the_constraint_folder(home, fails=False)
    try:
        result = _run(home, log, fail_probe=False, metadata_version=installed,
                      extra_env={"TMPDIR": str(scratch)})
        (left,) = scratch.iterdir()
    finally:
        for locked in scratch.glob("*/locked"):
            locked.chmod(0o700)

    assert result.returncode == 0, result.stderr
    # The steps after the removal ran: the torchvision install and the layer's last line.
    assert "pip arg=install arg=-q arg=--no-deps arg=torchvision" in result.stdout
    assert result.stdout.splitlines()[-1].startswith("comfy layer done")
    # The folder is named once, as the last line, after the note when there is one.
    lines = result.stderr.splitlines()
    assert lines[-1] == _left(left) and result.stderr.count("could not be removed") == 1
    if installed == "2.12.0+cu132":
        assert lines[-3:-1] == [_HEAD + " Check these installed packages:", _REMEDY["torchvision"]]
    assert "rm:" not in result.stderr


@pytest.mark.parametrize("signal_name", ["INT", "TERM", "HUP"])
def test_a_second_signal_during_the_last_note_leaves_no_constraint_folder(tmp_path, signal_name):
    """The last note reads the environment, which takes a while on a real one.
    When the handler printed it before it removed the folder, a second Ctrl-C
    in that while ended the handler and the folder stayed."""
    home, _ = _fake_home(tmp_path)
    _place(home, "torchvision")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # The helper leads a process group of its own, so that a fake can signal
    # the whole group, as a terminal does, and not the test run. The fake pip
    # sends the first signal from the diffusers call, where the folder exists;
    # the fake python sends the second from the companion check that follows.
    pip = home / "monarch-env" / "bin" / "pip"
    pip.write_text(pip.read_text().replace("set -euo pipefail\n", """set -euo pipefail
if [[ " $* " == *" diffusers==0.38.0 "* ]]; then
  : > "$HOME/first-signal-sent"
  kill -s "$SIGNAL_NAME" 0
  sleep 5
fi
""", 1))
    python = home / "monarch-env" / "bin" / "python"
    python.write_text(python.read_text().replace("set -euo pipefail\n", """set -euo pipefail
if [[ "$*" == *'torch companions'* && -e "$HOME/first-signal-sent" ]]; then
  : > "$HOME/second-signal-sent"
  kill -s "$SIGNAL_NAME" 0
  sleep 5
fi
""", 1))
    env = os.environ | {
        "HOME": str(home), "TORCH_METADATA_VERSION": "2.12.0+cu132", "REAL_PYTHON": sys.executable,
        "DGXM_TORCHAUDIO_DONOR": "", "PATH": _path(home), "TMPDIR": str(scratch), "SIGNAL_NAME": signal_name,
    }
    # A run started under nohup or in the background hands its ignored signals on, and bash cannot take one back.
    number = getattr(signal, f"SIG{signal_name}")
    result = subprocess.run(["bash", str(SCRIPT), "--comfy"], cwd=REPO, env=env, text=True,
                            capture_output=True, start_new_session=True, timeout=60,
                            preexec_fn=lambda: signal.signal(number, signal.SIG_DFL))

    assert result.returncode == -number, result.stderr
    assert (home / "second-signal-sent").exists()
    assert list(scratch.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root empties a folder whatever its mode")
def test_the_other_box_names_itself_in_the_line_about_its_folder(tmp_path):
    """--worker shows the other box's lines on this terminal: a folder line
    with no box in it sent the reader to a path on the wrong box."""
    local_home, _ = _fake_home(tmp_path / "local")
    remote_home, _ = _fake_home(tmp_path / "remote")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _write_executable(
        fake_bin / "ssh",
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "env HOME=\"$REMOTE_HOME\" FAKE_HOSTNAME=elmbox TMPDIR=\"$REMOTE_TMPDIR\" bash -s > /dev/null\n")
    _pip_locks_the_constraint_folder(remote_home, fails=False)
    env = os.environ | {
        "HOME": str(local_home), "DGXM_SIBLING": "192.0.2.12", "REMOTE_HOME": str(remote_home),
        "REMOTE_TMPDIR": str(scratch), "REAL_PYTHON": sys.executable, "DGXM_TORCHAUDIO_DONOR": "",
        "TORCH_METADATA_VERSION": "2.15.0+cu132", "PATH": _path(local_home, fake_bin),
    }
    try:
        result = subprocess.run(["bash", str(SCRIPT), "--comfy", "--worker"], cwd=REPO, env=env, text=True,
                                capture_output=True)
        (left,) = scratch.iterdir()
    finally:
        for locked in scratch.glob("*/locked"):
            locked.chmod(0o700)

    assert result.returncode == 0, result.stderr
    assert [line for line in result.stderr.splitlines() if "could not be removed" in line] == [_left(left, "elmbox")]


@pytest.mark.parametrize("stderr", ["2>&-", "2>/dev/full"])
@pytest.mark.parametrize("case", [
    "torch replaced", "a later step fails", "a later step fails and its folder stays",
    "a layer goes well and its folder stays", "no torchaudio", "donor with no record",
])
def test_a_stderr_that_cannot_be_written_does_not_change_the_exit_status(tmp_path, stderr, case):
    """The notes and the warning go to stderr under set -e: with stderr closed
    or full, the first one stopped a run that was going well with exit 1, and
    gave a failing step that status in place of its own."""
    home, _ = _fake_home(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = os.environ | {
        "HOME": str(home), "TORCH_METADATA_VERSION": "2.12.0+cu132", "REAL_PYTHON": sys.executable,
        "DGXM_TORCHAUDIO_DONOR": "", "PATH": _path(home), "TMPDIR": str(scratch),
    }
    if case == "no torchaudio":
        _comfy(home, "0.39.2")
        _torchaudio(home, "absent")
    elif case == "donor with no record":
        _comfy(home, "0.37.1")
        _torchaudio(home, "absent")
        donor, _ = _donor(tmp_path, metadata=False)
        env["DGXM_TORCHAUDIO_DONOR"] = str(donor)
    else:
        _place(home, "torchvision")
    if case == "a later step fails":
        env["FAIL_PIP_ON"] = "diffusers==0.38.0"
    elif case.endswith("its folder stays"):
        _pip_locks_the_constraint_folder(home, fails=case.startswith("a later step fails"))
    try:
        result = subprocess.run(["bash", "-c", f'bash "$0" --comfy {stderr}', str(SCRIPT)], cwd=REPO, env=env,
                                text=True, capture_output=True)
    finally:
        for locked in scratch.glob("*/locked"):
            locked.chmod(0o700)

    failing = case.startswith("a later step fails")
    assert result.returncode == (9 if failing else 0), result.stdout
    assert ("comfy layer done" in result.stdout) is not failing


def test_a_fresh_environment_has_no_torch_to_announce(tmp_path):
    home, log = _fake_home(tmp_path)
    result = _run(home, log, fail_probe=True)

    assert "replaces torch" not in result.stderr


@pytest.mark.parametrize("failing", ["diffusers==0.38.0", "yunchang==0.6.4", None])
def test_the_constraint_folder_is_gone_however_the_layer_ends(tmp_path, failing):
    home, log = _fake_home(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    extra = {"TMPDIR": str(scratch)}
    if failing:
        extra["FAIL_PIP_ON"] = failing
    result = _run(home, log, fail_probe=False, extra_env=extra)

    assert (result.returncode == 0) is (failing is None), result.stderr
    assert "constraint=torch==2.15.0+cu132" in result.stdout
    assert list(scratch.iterdir()) == []


def _donor(tmp_path: Path, *, metadata: bool = True) -> tuple[Path, Path]:
    donor = tmp_path / "donor env"
    site = donor / "lib" / "site-packages"
    site.mkdir(parents=True)
    (donor / "bin").mkdir()
    _write_executable(donor / "bin" / "python",
                      f"#!/usr/bin/env bash\nprintf '%s\\n' {shlex.quote(str(site))}\n")
    (site / "torchaudio").mkdir()
    (site / "torchaudio" / "__init__.py").write_text("")
    if metadata:
        (site / "torchaudio-2.11.0.dist-info").mkdir()
        (site / "torchaudio-2.11.0.dist-info" / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: torchaudio\nVersion: 2.11.0\n")
    return donor, site


def _package_tree(site: Path):
    """Include ownership, modes, link targets and bytes, excluding import caches."""
    snapshot = {}
    for path in site.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        state = path.lstat()
        value = path.readlink() if path.is_symlink() else path.read_bytes() if path.is_file() else None
        snapshot[path.relative_to(site)] = (state.st_uid, state.st_gid, state.st_mode, value)
    return snapshot


@pytest.mark.parametrize("case", [
    "linked folder", "linked record folder", "owned data", "owned comma", "relative",
    "broken chain", "link cycle", "directory cycle", "recipient link", "independent",
])
def test_audio_copy_preserves_resources_and_refuses_unverifiable_links(tmp_path, case):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor, source = _donor(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(donor)
    site = home / "site-packages"
    old = site / "torchaudio"
    record = site / "torchaudio-2.11.1.dist-info"
    module = source / "torchaudio"
    resource = module / "resource"
    extra = site / "torio"
    extra.mkdir()
    filename = "data,aux" if case == "owned comma" else "data"
    (extra / filename).write_bytes(b"wheel payload")
    (record / "RECORD").write_text(
        f'torchaudio/__init__.py,,\n"torio/{filename}",,\ntorchaudio-2.11.1.dist-info/RECORD,,\n')
    if case in ("linked folder", "linked record folder"):
        folder = source / "tables"
        folder.mkdir()
        original = (old if case == "linked folder" else record) / "table"
        original.write_bytes(b"original")
        (folder / "table").symlink_to(original)
        resource.symlink_to(folder)
        resource /= "table"
    elif case in ("owned data", "owned comma"):
        resource.symlink_to(extra / filename)
    elif case == "relative":
        (source / "adjacent").write_bytes(b"read only when used")
        resource.symlink_to("../adjacent")
    elif case == "broken chain":
        (module / "alias").symlink_to("missing")
        resource.symlink_to("alias")
    elif case == "link cycle":
        (module / "alias").symlink_to("resource")
        resource.symlink_to("alias")
    elif case == "directory cycle":
        resource.symlink_to(module)
    else:
        resource.write_bytes(b"ordinary resource")
        if case == "recipient link":
            (old / "table").symlink_to(extra / filename)

    before = _package_tree(site), _package_tree(source)
    contents = None if case in ("link cycle", "directory cycle", "broken chain") else resource.read_bytes()
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(alias)})
    if case == "relative" and result.returncode == 0:
        # A successful import does not open the package's optional resources.
        assert (old / "resource").is_file(), "the copy has a dangling relative link"
    assert _package_tree(source) == before[1]
    if contents is not None:
        assert resource.read_bytes() == contents
    assert (extra / filename).read_bytes() == b"wheel payload"
    if case == "independent":
        assert result.returncode == 0, result.stderr
        assert "comfy layer done" in result.stdout
        assert _package_tree(old) == _package_tree(module)
        info = "torchaudio-2.11.0.dist-info"
        assert _package_tree(site / info) == _package_tree(source / info)
        assert not record.exists()
    else:
        assert _package_tree(site) == before[0]
        assert result.returncode != 0 and "DGXM_TORCHAUDIO_DONOR" in result.stderr
        assert "torchaudio copied" not in result.stdout and "comfy layer done" not in result.stdout
    assert "arg=uninstall" not in log.read_text()


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize("part", ["site", "package", "metadata"])
def test_audio_copy_needs_a_complete_directory_listing(tmp_path, side, part):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor, source = _donor(tmp_path)
    site = home / "site-packages"
    denied = source if side == "source" else site
    if part == "package":
        denied /= "torchaudio"
    elif part == "metadata":
        denied = next(denied.glob("torchaudio-*.dist-info"))
    before = _package_tree(site), _package_tree(source)
    marker = tmp_path / "denied"
    result = _run(home, log, fail_probe=False, extra_env={
        "DGXM_TORCHAUDIO_DONOR": str(donor), "UNREADABLE_DIR": str(denied), "DENIAL_LOG": str(marker),
    })
    assert marker.read_text() in ("os.listdir", "os.scandir")
    assert "arg=uninstall" not in log.read_text()
    assert (_package_tree(site), _package_tree(source)) == before
    assert result.returncode != 0 and "DGXM_TORCHAUDIO_DONOR" in result.stderr
    assert "comfy layer done" not in result.stdout


@pytest.mark.parametrize("state", ["absent", "broken"])
@pytest.mark.parametrize("broad", [False, True])
def test_audio_copy_only_claims_files_it_transfers(tmp_path, state, broad):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, state)
    donor, source = _donor(tmp_path)
    alias = tmp_path / "usable donor"
    alias.symlink_to(donor)
    site = home / "site-packages"
    for root, data in ((site, b"already installed"), (source, b"separate module")):
        (root / "torio").mkdir()
        (root / "torio" / "tables,raw").write_bytes(data)
    info = "torchaudio-2.11.0.dist-info"
    record = source / info / "RECORD"
    (source / "torchaudio" / "data,part").write_bytes(b"sample")
    listing = (
        'torchaudio/__init__.py,,\n"torchaudio/data,part",,6\n'
        f'{info}/METADATA,,\n{info}/RECORD,,\n'
    )
    record.write_text(('"torio/tables,raw",,15\n' if broad else "") + listing)
    before = _package_tree(source), _package_tree(site / "torio")
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(alias)})
    assert result.returncode == 0, result.stderr
    assert "comfy layer done" in result.stdout
    assert (_package_tree(source), _package_tree(site / "torio")) == before
    assert (site / info / "METADATA").read_bytes() == (source / info / "METADATA").read_bytes()
    assert _package_tree(site / "torchaudio") == _package_tree(source / "torchaudio")
    assert {item.name for item in site.iterdir()} == {"torio", "torchaudio", info}
    copied = site / info / "RECORD"
    with copied.open(newline="") as rows:
        assert list(csv.reader(rows)) == list(csv.reader(listing.splitlines()))
    if broad:
        assert "RECORD" in result.stderr and "omitted" in result.stderr
    else:
        assert copied.read_bytes() == record.read_bytes()
        assert "RECORD" not in result.stderr
    assert "arg=uninstall" not in log.read_text()


@pytest.mark.parametrize("fault", [
    "bad quote", "empty path", "short row", "duplicate", "absolute", "parent", "indirect",
    "missing", "directory", "bad encoding", "copy error",
])
def test_audio_copy_rejects_uncertain_records_and_cleans_up_failed_copies(tmp_path, fault):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor, source = _donor(tmp_path)
    site = home / "site-packages"
    info = "torchaudio-2.11.0.dist-info"
    record = source / info / "RECORD"
    row = {
        "bad quote": b'"torchaudio/missing,,',
        "empty path": b",,",
        "short row": b"torchaudio/data,",
        "duplicate": b"torchaudio/__init__.py,,",
        "absolute": os.fsencode(source / "torchaudio" / "data") + b",,",
        "parent": b"../other,,",
        "indirect": b"torchaudio/../other,,",
        "missing": b"torchaudio/missing,,",
        "directory": b"torchaudio,,",
        "bad encoding": b"torchaudio/\xff,,",
        "copy error": b"torchaudio/data,,",
    }[fault]
    data = source / "torchaudio" / "data"
    data.write_bytes(b"payload")
    record.write_bytes(f"torchaudio/__init__.py,,\n{info}/METADATA,,\n{info}/RECORD,,\n".encode() + row + b"\n")
    extra = {"DGXM_TORCHAUDIO_DONOR": str(donor)}
    if fault == "copy error":
        extra.update(FAIL_COPY=str(data), DENIAL_LOG=str(tmp_path / "denied"))
    before = _package_tree(site), _package_tree(source)
    result = _run(home, log, fail_probe=False, extra_env=extra)
    assert result.returncode != 0 and "DGXM_TORCHAUDIO_DONOR" in result.stderr
    if fault == "copy error":
        assert (tmp_path / "denied").read_text() == "shutil.copyfile"
    assert "Traceback" not in result.stderr and "comfy layer done" not in result.stdout
    assert "arg=uninstall" not in log.read_text()
    assert (_package_tree(site), _package_tree(source)) == before


@pytest.mark.parametrize("fault", ["missing", "unrelated", "wrong version", "duplicate", "bad encoding"])
def test_invalid_audio_donor_metadata_stops_before_replacement(tmp_path, fault):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor, source = _donor(tmp_path)
    site = home / "site-packages"
    info = source / "torchaudio-2.11.0.dist-info"
    metadata = info / "METADATA"
    if fault == "missing":
        metadata.unlink()
    elif fault == "unrelated":
        metadata.write_text("Metadata-Version: 2.1\nName: unrelated\nVersion: 2.11.0\n")
    elif fault == "wrong version":
        metadata.write_text("Metadata-Version: 2.1\nName: torchaudio\nVersion: 2.10.0\n")
    elif fault == "duplicate":
        metadata.write_text(metadata.read_text() + "Name: unrelated\n")
    else:
        metadata.write_bytes(b"Name: torchaudio\nVersion: \xff\n")
    before = _package_tree(site), _package_tree(source)
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})
    assert result.returncode != 0 and "DGXM_TORCHAUDIO_DONOR" in result.stderr
    assert "arg=uninstall" not in log.read_text()
    assert (_package_tree(site), _package_tree(source)) == before


def test_failed_audio_copy_names_any_staging_folder_it_could_not_remove(tmp_path):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    donor, source = _donor(tmp_path)
    site = home / "site-packages"
    old = site / "torchaudio"
    info = site / "torchaudio-2.11.1.dist-info"
    before = _package_tree(old), _package_tree(info), _package_tree(source)
    cleanup = tmp_path / "cleanup"
    result = _run(home, log, fail_probe=False, extra_env={
        "DGXM_TORCHAUDIO_DONOR": str(donor), "FAIL_COPY": str(source / "torchaudio" / "__init__.py"),
        "DENIAL_LOG": str(tmp_path / "denied"), "FAIL_STAGE_CLEANUP": str(cleanup),
    })
    assert result.returncode != 0 and "DGXM_TORCHAUDIO_DONOR" in result.stderr
    assert (tmp_path / "denied").read_text() == "shutil.copyfile"
    folder = Path(cleanup.read_text())
    assert folder.parent == site and folder.is_dir()
    assert str(folder) in result.stderr and "Traceback" not in result.stderr
    assert "arg=uninstall" not in log.read_text() and "comfy layer done" not in result.stdout
    assert (_package_tree(old), _package_tree(info), _package_tree(source)) == before


_RENAME_PROBE = r"""
import os, shutil, sys
from pathlib import Path

def instrument():
    rename, remove = os.rename, shutil.rmtree
    calls = 0
    faults = os.environ["AUDIO_FAULTS"].split(",")
    trace = Path(os.environ["AUDIO_TRACE"])

    def checkpoint(point):
        with trace.open("a") as stream:
            print(point, file=stream)
        for fault in faults:
            location, _, error = fault.partition(":")
            if point == location:
                raise {"io": OSError, "cancel": KeyboardInterrupt, "memory": MemoryError}[error](fault)

    def move(old, new, *args, **kwargs):
        nonlocal calls
        calls += 1
        checkpoint(f"before-{calls}")
        rename(old, new, *args, **kwargs)
        checkpoint(f"after-{calls}")

    def cleanup(*args, **kwargs):
        checkpoint("before-cleanup")
        remove(*args, **kwargs)
        checkpoint("after-cleanup")

    os.rename, shutil.rmtree = move, cleanup

instrument()
sys.argv = sys.argv[sys.argv.index("-c", 1):]
exec(sys.argv.pop(1))
"""


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("payload", ["empty", "resource", "package"])
def test_audio_donor_needs_a_regular_package_before_any_move(tmp_path, metadata, payload):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    site = home / "site-packages"
    (site / "torchaudio" / "original").write_bytes(b"keep")
    donor, source = _donor(tmp_path, metadata=metadata)
    package = source / "torchaudio"
    if payload != "package":
        (package / "__init__.py").unlink()
    if payload == "resource":
        (package / "table").write_bytes(b"only data")
    before, incoming = _package_tree(site), _package_tree(source)
    probe, trace = tmp_path / "probe.py", tmp_path / "trace"
    probe.write_text(_RENAME_PROBE)
    result = _run(home, log, fail_probe=False, extra_env={
        "DGXM_TORCHAUDIO_DONOR": str(donor), "AUDIO_RENAME_PROBE": str(probe),
        "AUDIO_TRACE": str(trace), "AUDIO_FAULTS": "",
    })
    events = trace.read_text().splitlines() if trace.exists() else []
    assert _package_tree(source) == incoming
    assert "arg=uninstall" not in log.read_text()
    if payload == "package":
        assert result.returncode == 0 and "comfy layer done" in result.stdout
        assert "before-1" in events and _package_tree(site) == incoming
        assert ("no torchaudio package record" in result.stderr) == (not metadata)
    else:
        assert not any(event.startswith("before-") and event[7:].isdigit() for event in events), events
        assert _package_tree(site) == before
        assert result.returncode == 1 and "comfy layer done" not in result.stdout
        assert "__init__.py" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("metadata", [False, True])
def test_an_installed_audio_namespace_is_not_a_working_package(tmp_path, metadata):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.39.2")
    _torchaudio(home, "metadata-only" if metadata else "absent")
    site = home / "site-packages"
    (site / "torchaudio").mkdir()
    (site / "torchaudio" / "table").write_bytes(b"data")
    before = _package_tree(site)
    result = _run(home, log, fail_probe=False)
    assert result.returncode == 1 and "comfy layer done" not in result.stdout
    assert "torchaudio" in result.stderr and "namespace" in result.stderr.lower()
    assert _package_tree(site) == before


@pytest.mark.parametrize("requires", ["torch>=2.16", "torch>=2.15"])
def test_torch_downgrade_needs_matching_vision_advice(tmp_path, requires):
    home, log = _fake_home(tmp_path)
    _companion(home, "torchvision", "0.31.0", requires)
    result = _run(home, log, fail_probe=False, metadata_version="2.16.0+cu132")
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("torch 2.16.0+cu132 was replaced with torch 2.15.0") == 2
    if requires == "torch>=2.15":
        assert result.stderr.count(_NOTHING) == 2
        return
    lines = [line for line in result.stderr.splitlines() if "torchvision 0.31.0 asks for" in line]
    assert len(lines) == 2 and lines[0] == lines[1]
    assert "torch>=2.16" in lines[0]
    assert "torch 2.15.0" in lines[0] and "compatible" in lines[0]
    assert "--upgrade torchvision" not in lines[0]


@pytest.mark.parametrize("case", ["broken", "conflict", "failed copy"])
def test_recordless_audio_advice_qualifies_any_pip_removal(tmp_path, case):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1" if case == "failed copy" else "0.39.2")
    extra = {}
    if case == "failed copy":
        _torchaudio(home, "absent")
        donor, site = _donor(tmp_path)
        extra["DGXM_TORCHAUDIO_DONOR"] = str(donor)
        with (site / "torchaudio-2.11.0.dist-info" / "METADATA").open("a") as record:
            record.write("Requires-Dist: torch>=2.16\n")
    else:
        _companion(home, "torchaudio", "2.11.0", "torch>=2.16")
        site = home / "site-packages"
    assert not (site / "torchaudio-2.11.0.dist-info" / "RECORD").exists()
    if case != "conflict":
        (site / "torchaudio" / "__init__.py").write_text("raise OSError('broken')\n")
    result = _run(home, log, fail_probe=False, metadata_version="2.16.0+cu132", extra_env=extra)
    assert result.returncode == (0 if case == "conflict" else 1), result.stderr
    assert "arg=uninstall" not in log.read_text()
    if case == "failed copy":
        assert "does not import after the copy" in result.stderr
        assert "and it imports against torch" not in result.stderr
    notes = [line for line in result.stderr.splitlines() if "torchaudio 2.11.0 asks for torch>=2.16" in line]
    assert len(notes) == (1 if case == "failed copy" else 2)
    assert all("build" in line and "torch 2.15.0" in line for line in notes)
    for line in result.stderr.splitlines():
        if "pip uninstall torchaudio" in line:
            assert "RECORD" in line and "only if" in line.lower(), line


def _audio_replacement(tmp_path, old_record, donor_record, faults):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    site = home / "site-packages"
    record = site / "torchaudio-2.11.1.dist-info"
    if not old_record:
        shutil.rmtree(record)
    donor, source = _donor(tmp_path, metadata=bool(donor_record))
    if donor_record == "same":
        new_record = (source / "torchaudio-2.11.0.dist-info").rename(source / record.name)
        (new_record / "METADATA").write_bytes((record / "METADATA").read_bytes())
    for root, label in ((site, "original"), (source, "replacement")):
        for folder in root.iterdir():
            (folder / "identity").write_text(label)
    adjacent = site / "torio"
    adjacent.mkdir()
    (adjacent / "table").write_bytes(b"unrelated")
    before, incoming, other = _package_tree(site), _package_tree(source), _package_tree(adjacent)
    probe, trace = tmp_path / "probe.py", tmp_path / "trace"
    probe.write_text(_RENAME_PROBE)
    result = _run(home, log, fail_probe=False, extra_env={
        "DGXM_TORCHAUDIO_DONOR": str(donor), "AUDIO_RENAME_PROBE": str(probe),
        "AUDIO_TRACE": str(trace), "AUDIO_FAULTS": ",".join(faults),
    })
    events = trace.read_text().splitlines()
    for fault in faults:
        assert fault.partition(":")[0] in events, events
    assert _package_tree(source) == incoming and _package_tree(adjacent) == other
    assert "arg=uninstall" not in log.read_text()
    return site, before, incoming, result


@pytest.mark.parametrize(("old_record", "donor_record", "move"), [
    (old, new, index)
    for old, new in [(False, None), (True, None), (False, "new"), (True, "new"), (True, "same")]
    for index in range(1, 3 + int(old) + int(bool(new)))
])
@pytest.mark.parametrize(("side", "kind"), [
    ("before", "io"), ("after", "io"), ("before", "cancel"), ("after", "cancel"), ("after", "memory"),
])
def test_every_interrupted_audio_move_restores_the_original_trees(tmp_path, old_record, donor_record, move, side, kind):
    fault = f"{side}-{move}:{kind}"
    site, before, _, result = _audio_replacement(tmp_path, old_record, donor_record, [fault])
    assert _package_tree(site) == before
    assert result.returncode != 0 and "comfy layer done" not in result.stdout
    assert fault in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("extra", [
    "before-4:io", "before-4:cancel", "after-4:io", "after-4:cancel",
    "before-cleanup:io", "before-cleanup:cancel",
])
def test_a_second_failure_preserves_the_original_audio_files_and_names_the_folder(tmp_path, extra):
    # Both old directories have moved. The first installation fails before
    # writing, followed by an error restoring the old files or removing staging.
    primary = "before-3:io"
    site, before, _, result = _audio_replacement(tmp_path, True, "new", [primary, extra])
    assert result.returncode != 0 and "comfy layer done" not in result.stdout
    stage, = site.glob(".audio-*")
    assert str(stage) in result.stderr
    for relative, state in before.items():
        paths = (site / relative, stage / "previous" / relative)
        existing, = [path for path in paths if path.exists()]
        current = existing.stat()
        value = existing.read_bytes() if existing.is_file() else None
        assert (current.st_uid, current.st_gid, current.st_mode, value) == state
    assert primary in result.stderr and extra in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("fault", [None, "before-cleanup:cancel", "after-cleanup:cancel"])
def test_a_committed_audio_copy_survives_interrupted_cleanup(tmp_path, fault):
    site, _, incoming, result = _audio_replacement(tmp_path, True, "new", [fault] if fault else [])
    installed = {path: state for path, state in _package_tree(site).items()
                 if path.parts[0] != "torio" and not path.parts[0].startswith(".audio-")}
    assert installed == incoming
    if fault is None:
        assert result.returncode == 0 and "comfy layer done" in result.stdout
    else:
        assert result.returncode != 0 and fault in result.stderr
        assert "Traceback" not in result.stderr and "comfy layer done" not in result.stdout
    if fault == "before-cleanup:cancel":
        stage, = site.glob(".audio-*")
        assert str(stage) in result.stderr
    else:
        assert not list(site.glob(".audio-*"))


@pytest.mark.parametrize("relation", [
    "same env", "linked env", "linked site", "source package", "source record",
    "target package", "target record", "donor inside package", "donor inside record",
    "package inside record", "record inside package", "linked payload", "linked metadata",
])
def test_overlapping_audio_copy_stops_before_uninstall_or_removal(tmp_path, relation):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "metadata-only" if relation in ("target record", "linked metadata") else "broken")
    site = home / "site-packages"
    package = site / "torchaudio"
    record = site / "torchaudio-2.11.1.dist-info"
    if relation in ("same env", "linked env"):
        donor = home / "monarch-env"
        if relation == "linked env":
            link = tmp_path / "alias"
            link.symlink_to(donor)
            donor = link
        source = site
    elif relation == "donor inside package":
        donor, source = _donor(package)
    elif relation == "donor inside record":
        donor, source = _donor(record)
    else:
        donor, source = _donor(tmp_path)
        module = source / "torchaudio"
        info = source / "torchaudio-2.11.0.dist-info"
        if relation == "linked site":
            shutil.rmtree(source)
            source.symlink_to(site)
        elif relation == "source package":
            shutil.rmtree(module)
            module.symlink_to(package)
        elif relation == "source record":
            shutil.rmtree(info)
            info.symlink_to(record)
        elif relation == "target package":
            (module / "__init__.py").write_text("raise OSError('broken')\n")
            shutil.rmtree(package)
            package.symlink_to(module)
        elif relation == "target record":
            shutil.rmtree(record)
            record.symlink_to(info)
        elif relation == "package inside record":
            module.rename(record / "audio")
            module.symlink_to(record / "audio")
        elif relation == "linked payload":
            (package / "weights.dat").write_bytes(b"only copy")
            (module / "tables").mkdir()
            (module / "tables" / "data").symlink_to(package / "weights.dat")
        elif relation == "linked metadata":
            (info / "METADATA").unlink()
            (info / "METADATA").symlink_to(record / "METADATA")
        else:
            info.rename(package / "info")
            info.symlink_to(package / "info")

    before = _package_tree(site), _package_tree(source)
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})
    effects = {
        "uninstall": "arg=uninstall" in log.read_text(),
        "target changed": _package_tree(site) != before[0],
        "donor changed": _package_tree(source) != before[1],
    }
    assert not any(effects.values()), effects
    if relation == "linked payload":
        assert (source / "torchaudio" / "tables" / "data").read_bytes() == b"only copy"
    if relation == "linked metadata":
        assert (source / "torchaudio-2.11.0.dist-info" / "METADATA").read_bytes() == (record / "METADATA").read_bytes()
    assert result.returncode != 0
    assert "DGXM_TORCHAUDIO_DONOR" in result.stderr
    assert "overlap" in result.stderr.lower()
    assert "cp:" not in result.stderr
    assert "torchaudio copied" not in result.stdout and "comfy layer done" not in result.stdout


@pytest.mark.parametrize("state", ["working", "absent"])
def test_an_unused_donor_is_allowed_to_name_the_target(tmp_path, state):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1" if state == "working" else "0.39.2")
    _torchaudio(home, state)
    before = _package_tree(home / "site-packages")
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(home / "monarch-env")})
    assert result.returncode == 0, result.stderr
    assert "arg=uninstall" not in log.read_text()
    assert "torchaudio copied" not in result.stdout
    assert _package_tree(home / "site-packages") == before
    assert "comfy layer done" in result.stdout


@pytest.mark.parametrize("state", ["absent", "broken"])
def test_a_link_to_an_independent_audio_env_can_supply_a_copy(tmp_path, state):
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, state)
    donor, source = _donor(tmp_path)
    link = tmp_path / "donor = alias"
    link.symlink_to(donor)
    before = _package_tree(source)
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(link)})
    assert result.returncode == 0, result.stderr
    assert "torchaudio copied" in result.stdout and "comfy layer done" in result.stdout
    assert _package_tree(source) == _package_tree(home / "site-packages") == before


def test_the_donor_copy_replaces_the_old_torchaudio_and_does_not_merge_into_it(tmp_path):
    """pip cannot remove a package it has no record of, so the old folder stayed and
    the copy landed inside it: the old module was still the one imported."""
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    site = home / "site-packages"
    (site / "torchaudio" / "left_over.py").write_text("")
    donor, _ = _donor(tmp_path)
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})

    assert result.returncode == 0, result.stderr
    # The helper's check imports the copy, which may leave bytecode beside it.
    assert sorted(path.name for path in (site / "torchaudio").iterdir()
                  if path.name != "__pycache__") == ["__init__.py"]
    assert (site / "torchaudio" / "__init__.py").read_text() == ""
    assert not (site / "torchaudio" / "torchaudio").exists()
    assert sorted(path.name for path in site.glob("torchaudio-*.dist-info")) == ["torchaudio-2.11.0.dist-info"]
    assert "comfy layer done" in result.stdout


def test_a_donor_with_no_package_record_is_copied_and_the_helper_says_so(tmp_path):
    """The copy named a record folder that was not there, and cp stopped the helper."""
    home, log = _fake_home(tmp_path)
    _comfy(home, "0.37.1")
    _torchaudio(home, "broken")
    site = home / "site-packages"
    donor, _ = _donor(tmp_path, metadata=False)
    result = _run(home, log, fail_probe=False, extra_env={"DGXM_TORCHAUDIO_DONOR": str(donor)})

    assert result.returncode == 0, result.stderr
    assert "cp:" not in result.stderr
    assert "NOTE: the donor has no torchaudio package record" in result.stderr
    assert (site / "torchaudio" / "__init__.py").read_text() == ""
    assert list(site.glob("torchaudio-*.dist-info")) == []
    assert "comfy layer done" in result.stdout


@pytest.mark.parametrize(("address", "accepted"), [
    ("192.0.2.12", True), ("2001:db8::12", True), ("::ffff:192.0.2.12", True),
    ("0.0.0.0", False), ("::", False), ("224.0.0.1", False), ("ff02::1", False),  # noqa: S104
    ("::ffff:0.0.0.0", False), ("::ffff:224.0.0.1", False), ("not-an-address", False),
])
def test_the_other_box_address_is_judged_by_the_ipv4_address_inside_it(tmp_path, address, accepted):
    home, _ = _fake_home(tmp_path / "local")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    reached = tmp_path / "reached"
    _write_executable(fake_bin / "ssh", "#!/usr/bin/env bash\ncat > /dev/null\n: > \"$REACHED\"\n")
    env = os.environ | {
        "HOME": str(home), "DGXM_SIBLING": address, "REACHED": str(reached),
        "REAL_PYTHON": sys.executable, "PATH": _path(home, fake_bin),
    }
    result = subprocess.run(["bash", str(SCRIPT), "--worker"], cwd=REPO, env=env, text=True,
                            capture_output=True)

    assert (result.returncode == 0) is accepted, result.stderr
    assert reached.exists() is accepted
    if not accepted:
        assert "DGXM_SIBLING must be the other box's fabric IP address" in result.stderr
