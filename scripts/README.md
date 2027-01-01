# scripts/

`comfy-driver.sh` launches one ComfyUI driver with the validated DGX Spark flag
profile. It does not run `dgxm up`, `down`, or `restart`, and it never stops a
persistent Worker service. Without `--with-top`, ComfyUI replaces the launcher process, stays attached
to the terminal, and receives signals normally.

Pass an existing ComfyUI checkout explicitly. Select its virtual environment or
interpreter when the current shell is not already using it:

```bash
export COMFY_DIR="/absolute/path/to/ComfyUI"   # the checkout dgx-monarch installs under
bash "$COMFY_DIR/custom_nodes/dgx-monarch/scripts/comfy-driver.sh" \
  --comfy-dir "$COMFY_DIR" \
  --venv "$COMFY_DIR/.venv"
```

All checkout, venv, interpreter, and log paths must be absolute. Place or symlink
this repository directly under the selected ComfyUI checkout's `custom_nodes`
directory. The example uses that location and passes its parent checkout as
`$COMFY_DIR`.

The launcher verifies the installation path before checking the port. It reuses
a listener only if its live node schema exposes `DGXMonarchInit`. A new driver
uses ComfyUI's `--auto-launch` to open a browser after server setup. Use
`--no-browser` for terminal-only or remote launches.

Pass additional ComfyUI arguments after `--` to preserve spaces and shell
quoting:

```bash
bash scripts/comfy-driver.sh \
  --comfy-dir /opt/ComfyUI \
  --python /opt/ComfyUI/.venv/bin/python \
  --no-browser \
  -- --preview-method auto --output-directory "/srv/Comfy Output"
```

The launcher owns `--listen`, `--port`, `--auto-launch`, and
`--disable-auto-launch`. Supply its `--listen`, `--port`, `--no-browser`, and
`--log` options instead; `--log` appends the visible output to an absolute path
while leaving the terminal attached. The log path may not be a symlink, even
one that points at nothing. After Ctrl-C the log writer can keep copying
shutdown output while both the log and the original stdout remain writable.
The launcher refuses ComfyUI's TLS flags,
because its confirmation probe speaks plain HTTP. `EXTRA_ARGS` accepts a list
split on whitespace, newlines included; pass real arguments when a value
contains spaces. A carriage return in it is refused.

## FP8 compute flag

The flag is not recommended on GB10. On 2026-10-31 the FP8 matmul path it
selects rendered a plain FP8 checkpoint as noise there, in the driver and in
the actors alike ([VALIDATION](../docs/VALIDATION.md#fp8-compute-paths)), so
the launcher leaves it out.

`--fast fp8_matrix_mult` after `--` gives the models this ComfyUI process
builds, such as a stock graph's, ComfyUI's FP8 matmul path for plain FP8
checkpoints. It does not reach the DGX Monarch actors, which start ComfyUI
without its arguments: `[worker_args] fp8_matrix_mult` in cluster.toml is
their switch ([MODELS.md](../docs/MODELS.md#fp8-compute-paths)). Name the
feature: `--fast` alone turns on every ComfyUI performance feature, and
autotune among them keeps ComfyUI's asynchronous allocator off. Pass
`--fast fp8_matrix_mult` only to measure the path:

```bash
bash scripts/comfy-driver.sh \
  --comfy-dir /opt/ComfyUI \
  --python /opt/ComfyUI/.venv/bin/python \
  -- --fast fp8_matrix_mult
```

The launcher never passes `--bf16-unet`, which upcasts FP8 weights to BF16 at
load so that no FP8 path runs. Keep it out of any wrapper used to measure one.

## Optional dashboard alongside ComfyUI

Add `--with-top --cluster-config /absolute/path/to/cluster.toml` to the
foreground launcher. It uses installed GNOME Terminal (`--wait`) or falls
back to xterm. It requires a graphical display and an interactive terminal;
no terminal or Python packages are installed automatically. Install the TUI
extra through the constrained procedure in [INSTALL.md](../docs/INSTALL.md).

```bash
bash scripts/comfy-driver.sh \
  --comfy-dir /opt/ComfyUI --python /opt/comfyui-env/bin/python \
  --cluster-config /absolute/path/to/cluster.toml --with-top
```

The dashboard opens in a separate window using the exact selected Python,
config, and driver address/port. Wildcard bind addresses map to loopback for
local monitoring. Both processes use the same config. `--check` validates
paths, config, imports, and the supported terminal prerequisite without
opening a window or starting ComfyUI; graphical/interactive access is checked
when actually launching.

A new driver starts only after the dashboard process confirms its terminal
startup. ComfyUI retains the invoking terminal, visible logs, signals, shell
job control, and exit status. Closing the dashboard leaves ComfyUI running;
when ComfyUI exits, its dashboard closes. Cancellation gives the owned driver
group up to 180 seconds for graceful teardown (matching the mesh recycle
window, with a final TERM attempt), then forces only that group to stop and
bounds the final reap. A forced stop explicitly leaves Attached-mesh and actor
cleanup unconfirmed; inspect cluster state before reuse. Dashboard shutdown
and the local terminal-client reap are bounded separately. Shared terminal
servers and reused drivers are never termination targets. If a confirmed driver already
exists, only a dashboard opens and the launcher waits for that window; it
never acquires ownership of or stops the existing driver. Failure to open the
dashboard refuses a new driver start. Failures after startup are reported
without stopping ongoing ComfyUI work.

Cleanup uses a private connection to the dashboard created by this launch.
It never closes another terminal window or a shared terminal server. Worker
services remain unchanged. For headless use, keep the ordinary foreground
launcher and run `dgxm top` in a second terminal yourself.

## Optional desktop entry

The installer validates paths and creates a per-user desktop entry with the
repository icon. The shortcut opens a terminal and starts the foreground
ComfyUI driver without sudo or Worker-service actions.

```bash
bash scripts/dgxm-desktop.sh install \
  --comfy-dir /opt/ComfyUI \
  --venv /opt/ComfyUI/.venv

bash scripts/dgxm-desktop.sh uninstall
```

The desktop installer also accepts `--with-top --cluster-config PATH` and
persists the config in the shortcut, so later launches use the same selection.

The entry lives under `${XDG_DATA_HOME:-$HOME/.local/share}/applications`.
Install and uninstall refuse to replace or remove an entry they do not own.

Do not add wrapper scripts for cluster operations here: `dgxm` is the
interface for Worker-service lifecycle and setup.

## Developer environment helper

`scripts/setup_env.sh` is a developer-lab helper, not the portable installer.
It creates or changes `~/monarch-env`, assumes `~/ComfyUI` and requests
`torch==2.15.0` from the cu132 index. An installed 2.15.0 with a different
local build can already satisfy pip. The helper does not verify the CUDA
build. Both CI unit jobs separately assert `2.15.0+cu132` and CUDA 13.2.

When the helper replaces torch, the torch step itself upgrades no companion of
torch (pip does install the versions of triton and the CUDA libraries that
the new torch names). The helper reports conflicting torchvision and
torchaudio requirements and any sageattention module it finds. These checks
cannot identify the torch used at build time. With `--comfy`, the ComfyUI
requirements step that follows may replace a torchvision pinned to the old
torch, and the donor step may replace torchaudio. So the helper reads the
environment again when it ends and prints the note as it then stands as the
last lines on stderr: act on that one. Only one line can follow it, naming a
temporary folder the helper could not remove and the box it is on. A folder
it cannot remove, or a stderr that takes no note, does not change the exit
status: a step that failed keeps its own, and a run that went well goes on.
The torch replacement and constraint cleanup notes name their box, since
`--worker` shows both boxes' output. The helper reads torch requirements from package records
and checks the installed torch distribution version, including its
local build, with `packaging` or the copy in pip. It skips direct references,
marked requirements and malformed lines while checking the other lines in
the record. If neither parser supports modern version rules, or if the
installed version is missing, invalid or disagrees with the target release,
the note says the check did not run. It installs nothing for this check.
A companion whose record accepts both torches is not named, so an
import check after the run is still worth it. For a torchvision conflict,
choose a build compatible with the installed torch and its CUDA build.
Moving to an older torch can require an older torchvision.

With `--comfy`, a ComfyUI version that no longer needs torchaudio can
run without it. An installed torchaudio that fails to import still stops
setup in that case because Transformers can try to load it. A namespace
package alone also fails the check. Repair the installation or remove it
if optional. Use pip to uninstall only if it manages that installation
and has a complete `RECORD`.

When ComfyUI needs torchaudio and the local import fails, the helper can
copy it from `DGXM_TORCHAUDIO_DONOR`. Use separate, trusted environments
and keep them idle during the copy. The helper asks each interpreter for
its package directory. An alias for a separate environment works. The
fallback requires readable, disjoint package directories and refuses links
inside the package and metadata trees. The donor must have a regular
`torchaudio/__init__.py` file. The helper checks the distribution name and
version in each matching `dist-info` directory against its directory name.

This workaround stages and replaces only `torchaudio` and its matching
`dist-info` directories. Other wheel contents such as `torio` stay in
place. If the donor's `RECORD` lists files outside the copy, the helper
omits those entries from the copied record and prints a notice. A donor
without a `dist-info` directory gets a separate notice. Check compatibility
before use. The helper checks that the copy imports, which does not test
every resource. If this run replaced torch and the final check reads a
conflicting requirement for a copy that imported, it reports both facts.
If a directory move fails or is interrupted, the helper tries to restore
the old package and metadata together. If it cannot confirm restoration,
it leaves the staging directory and prints its location for recovery.
Check both that location and the package directory before retrying. Once
the replacement is complete, a cleanup interruption or failed import
leaves the new copy installed. A failed import stops setup. Recovery covers
only these moves in an idle environment. It cannot protect against a
process killed without cleanup or undo earlier installation steps.
Do not use this helper for agent onboarding.

Use [INSTALL.md](../docs/INSTALL.md) for dependency installation and
[the setup skill](../skills/dgx-monarch/SKILL.md) for discovery, approved
setup, verification and recovery. Missing ComfyUI or CUDA dependencies need a
separate reviewed prerequisite plan.

## CPU test wrapper

`bash scripts/test_cpu.sh` first runs the gate checks CI's `lint` job runs: the protected test inventory, the refusal ledger, the
TRUST citations, the leak check, ruff, mypy, compileall, the template,
brand-asset, card and artifact checks, the source archive census, shell
syntax and shellcheck, and the browser assets. Every gate runs even after one
fails, and one line counts them. A gate is skipped and named when CairoSVG,
the build module, a Git checkout, shellcheck or node is missing here; any
other missing tool fails its gate. The census builds the source archive from
a copy of the tracked files and holds it to that list, as CI does, so run
`git add` on a new file first. No gate writes a tracked file: each tool runs
in its check mode, which compares in memory, the refusal ledger's among them
(`tests/test_refusal_classes.py --check`, the command CI runs), so an
interrupt or a second run in the same checkout cannot leave one rewritten.
The gates keep their scratch files and compileall's caches in one temporary
folder outside the checkout and remove it at exit; ruff and mypy keep their
own ignored caches in the checkout, as they do when run by hand.

A green run covers those gates and the suite. It does not promise a green CI
run: `tests/test_cpu_gates.py` names the CI steps that cannot run here and
why, and CI's tools can be other versions than yours. The gates take under
two minutes; `DGXM_SKIP_GATES=1` skips
them, and CI skips them because it runs each as its own step. The wrapper then runs `pytest tests/ -q --durations=25` from the
checkout root with this checkout's `src` first on `PYTHONPATH`,
`HYPOTHESIS_PROFILE=ci`, and OMP and MKL at one thread unless already set.
It preserves the caller's umask and passes whether `PYTHONDONTWRITEBYTECODE` is
unset or `1`. Both CI unit jobs (`unit` on x64 and `unit-arm64` on ARM64)
invoke this wrapper after checking out full Git history (`fetch-depth: 0`),
each with one part of the suite. It prints the total time and the 25 slowest tests,
and exits non-zero when a gate or pytest failed. `DGXM_TEST_PYTHON` selects the
interpreter. The default is `python`, which some systems lack, so set it or
activate the environment first.

A part as the first argument, such as `bash scripts/test_cpu.sh 2/3`, runs that
share of the test files after the same gates; without one the whole suite runs.
A file always stays whole in one part. [tools/suite_parts.py](../tools/suite_parts.py)
decides the parts: it holds the measured seconds of the slow files and gives
each file, slowest first, to the part with the least time so far. A new test
file lands in a part by itself. `python tools/suite_parts.py 2/3 --files` lists
what a part runs. `tests/test_suite_parts.py` checks that the parts in
`.github/workflows/ci.yml` are the whole suite, each file once. When the parts
drift apart in CI, measure again and correct the table.

Extra arguments are added to `pytest tests/`. Options such as `-k` or
`--ignore` narrow the run, but a test file path does not, because `tests/` is
always collected; run pytest directly for a subset. A run longer than 120
seconds prints a warning, a workflow annotation in GitHub Actions. The
warning is advisory and leaves the exit status unchanged.
[CONTRIBUTING.md](../CONTRIBUTING.md#check-your-change) lists the other
checks.

## Optional normal-terminal CLI launcher

The package installs `dgxm` inside the selected Python environment. To make
that exact executable available from an ordinary terminal, use its local
launcher command. Planning performs no installation:

```bash
/opt/comfyui-env/bin/dgxm launcher \
  --executable /opt/comfyui-env/bin/dgxm \
  --cluster-config /absolute/path/to/cluster.toml \
  --destination "$HOME/.local/bin/dgxm"
```

Repeat with `--apply` to install. The default destination is
`~/.local/bin/dgxm`. Identical reruns leave the file unchanged. The command
refuses an unmanaged command, a modified launcher, or a symlink destination
or parent. It only replaces a recognized managed launcher after checking its
identity and contents under a cooperative lock. That lock does not prevent
manual writers; POSIX replacement still has a final check-to-rename window.
A newly created launcher is published atomically without overwriting any
existing command.

The launcher executes the selected environment's `dgxm`, forwards arguments,
and preserves exit status and signals. It passes the saved cluster config
explicitly, refusing a missing saved config instead of falling through to another
cluster. A leading global `--config PATH` or `--config=PATH` overrides the
saved selection. Explicit overrides pass unchanged to the CLI, preserving its
home-directory expansion and command-specific validation.

Inspect the PATH report, then verify in your ordinary terminal with
`command -v dgxm` and `dgxm version` (run `hash -r` first in Bash). Aliases,
functions, and an earlier PATH entry can shadow the file. If its directory is
absent from PATH, use the full path or add that directory in your own shell
configuration. The installer does not edit shell startup files, install
packages, start the dashboard, or change Worker services. This is entry-point
selection; cluster operations remain implemented only by the CLI itself.
