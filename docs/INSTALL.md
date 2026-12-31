# Install from source

dgx-monarch installs from a Git checkout inside ComfyUI's `custom_nodes`
directory. ComfyUI is a prerequisite. If it is missing, follow the
[official ComfyUI manual-install guide](https://docs.comfy.org/installation/manual_install)
before continuing. The dgx-monarch setup commands do not install ComfyUI.

## Inspect before installing

Requirements: Linux, Python 3.11 or newer, and the CUDA-enabled torch build
already used by ComfyUI, but not torch 2.16, on which this release does not run
([below](#torch-2-16)). The Python minimum alone does not guarantee compatible
wheels for every architecture. Check the selected interpreter, CUDA support and
available dependency wheels before changing an environment. Both Sparks need
matching Python, torch, torchmonarch and ComfyUI versions; guided setup also
requires clean Git ComfyUI checkouts except for the missing example files
described below. Use the current requirements in
`pyproject.toml` and `requirements.txt`, not a version copied from another rig.
Each Worker host also needs `/usr/bin/python3` at Python 3.9 or newer, because
the Worker lifecycle helpers run on it rather than on the configured `python`;
`dgxm doctor` checks it on every host ([CLUSTER.md](CLUSTER.md#hosts)).
This release needs ComfyUI 0.45.0 or newer on the driver and on every
Worker. Its hardware validation ran on 0.45.0 and, since 2026-12-26, on 0.50.0
([record](VALIDATION.md#first-candidate-runs-2026-12-26)). Records from before 1.5
name the ComfyUI they ran on; the latest of them ran on `8a98ecf58` (v0.44.0
code). On an older ComfyUI the node pack still imports, but a MiniMax H3 file
with a stacked output head refuses under sequence parallelism
([TROUBLESHOOTING #147](TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).

First discover the ComfyUI checkout and the interpreter that actually starts
it. Inspect its launcher or service configuration without printing credentials
or whole process environments. Record the ComfyUI commit and working-tree
status, Python version, torch version, `torch.version.cuda`, and package import
locations. Inspect the existing `custom_nodes/dgx-monarch` path, including any
symlink target, Git origin, commit and local changes. Confirm that an existing
import of `dgx_monarch` comes from that intended installation. Do not print a
Git remote URL containing a token; record only its host and repository name.

Reuse a matching, healthy installation. Check its configured cluster, model
files and health without reinstalling packages or repeating service setup.
If the checkout is unexpected, modified, broken or points elsewhere, explain
the difference and agree on a repair before writing to it. Never overwrite an
existing path or create a second copy to hide an import conflict.

Guided setup permits only unstaged deletions of ComfyUI's tracked regular
files `input/example.png` and `output/_output_images_will_be_put_here`.
It preserves those deletions, records the checkout as modified and emits a
warning. This exception does not cover staged changes, other missing files,
new files, renames, symlinks or Git flags that hide changes. Do not reset a
checkout just to remove this warning.

If ComfyUI is missing, treat its installation as a separate prerequisite phase
with the user's approval, included in the initial plan when known. Follow the
official guide linked above and verify
that it runs on CUDA before returning here. Do not replace system Python,
global torch, or another application's environment. Do not copy packages from
a donor environment. `scripts/setup_env.sh` is a developer-lab helper with
fixed environment and torch choices, not this onboarding procedure.

<a id="torch-2-16"></a>

The guide's NVIDIA command does not pin torch, and this release does not run on
torch 2.16. On 2026-12-29, on Linux ARM64, that command installed torch 2.16.0
from the Python Package Index, and 2.16.0 was the newest torch on PyTorch's cu132
index too. torch 2.16 has no `torch.jit.script`. yunchang 0.6.4, the newest
release on that day, uses it while it loads, and xFuser's attention needs
yunchang. So Worker setup refuses torch 2.16 beside such a yunchang, and
`dgxm doctor` fails its `yunchang` rows
([TROUBLESHOOTING #163](TROUBLESHOOTING.md#163-worker-setup-refuses-torch-216-or-doctors-yunchang-row-fails)).
This was seen without a GPU: yunchang did not load on that torch 2.16.0, and the
attention kernel could not be built on 2.16.0+cpu. No Worker was started on torch
2.16.

Name the versions instead. Run this line in place of the guide's command, with
`COMFY_PYTHON` set to ComfyUI's Python on each box:

```bash
"$COMFY_PYTHON" -m pip install torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu132
```

On 2026-12-29 it was tried on Linux ARM64, without a GPU, in an empty environment
and in one where the guide's command had just installed torch 2.16.0. Both ended
with torch 2.15.0+cu132, and torch, torchvision, torchaudio and yunchang loaded.
ComfyUI's `requirements.txt` names torch without a version, so pip then keeps
2.15.0; an install with `--upgrade` can replace it.

torch 2.15 maps the `nccl` backend name to a new
implementation that ends an actor at its first process group under ComfyUI's
cudaMallocAsync allocator
([TROUBLESHOOTING #143](TROUBLESHOOTING.md#143-under-torch-215-an-actor-dies-when-it-builds-its-first-process-group)).
This release starts every actor with `TORCH_DIST_USE_NCCL2=0`, which keeps
torch's legacy NCCL backend, the one torch 2.12 ships. This release ships on
torch 2.15.0+cu132: on 2026-11-05 and 06 its ladder passed on the pair
([VALIDATION](VALIDATION.md#torch-2-15)) with cuDNN 9.26, Triton 3.9.0,
torchvision 0.29.2 and torchaudio 2.11.1, and with NCCL 2.32.3 loaded through
a symlink from the wheel's `libnccl.so.2` to a 2.32.3 build, in place of the
2.30.7 torch 2.15 pins, and the release test ran whole on it on 2026-12-30 on the
release candidate: of 75 templates, 73 rendered in the main pass and the 2 LoRA
templates in its second leg, with LoRA files made up for the test, with no error
([VALIDATION](VALIDATION.md#release-test-2026-12-30)). Most of its other
hardware checks ran on torch 2.12.0+cu132, and the steps below complete with
either build.

To match another Spark, install its torch and torchvision builds by exact
version from the same PyTorch index. On 2026-11-03 neither the cu132 index nor
the Python Package Index offered a torchaudio that loads against torch
2.12.0+cu132: the cu132 index no longer serves 2.11.0+cu132, its 2.11.1+cu132
installs but fails to load with an undefined symbol, and the Python Package
Index's 2.11.0 is a CUDA 13.0 build that torchaudio refuses. Transformers'
audio utilities import torchaudio when it is installed, so a torchaudio that
does not load fails the import check below. ComfyUI's `requirements.txt` does
not list torchaudio.

When reviewing a prerequisite's dependency report, check each artifact's URL
and hash. An official Torch index can link to dependencies hosted by NVIDIA or
the Python Package Index as well as PyTorch. Verify those sources against the
selected official installation instructions rather than requiring every wheel
to share the index's hostname. Keep credentials out of saved URLs.

### Caches and scratch during an isolated test

This section applies to an explicitly requested isolated acceptance test on
a working pair. Normal installation reuses existing caches and does not
require a full environment archive or restoration afterward.

Agree on cache reuse before the first CUDA prerequisite check, since even that
check can create cache files. Set supported cache locations before importing
Torch or probing CUDA, and record which existing caches remain in use.
`~/.cache/dgx-monarch` holds consent and model-family memos by default. On
each Worker host it also holds `profiles/`, where the Init node's
`load_profile` option, off by default, writes its reports and keeps the
newest 20, and `inductor/`, the torch compile cache that the `compile_dit`
option fills, unless the Worker environment sets `TORCHINDUCTOR_CACHE_DIR`
(which reaches a Worker only from a unit that does not clear its environment:
[CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)).
These paths do not follow `XDG_CACHE_HOME`. Preserve them under the
approved test and restoration plan rather than assuming a new environment
isolates them.

Driver exports do not establish Worker cache isolation: Worker services filter
their inherited environment. They also replace caller `TMPDIR` with private
scratch under the trusted user runtime directory, falling back to the user's
home state directory or system temporary directory. Native dependencies can
write logs or caches at other default paths. Record the observed locations and
reuse; do not weaken the environment filter, edit a managed unit, or clear
unrelated caches to claim a cleaner installation.

<a id="install-from-source"></a>

## Install the node pack

Before changing an existing environment, choose a recovery plan matched to
the proposed changes, such as a backup of the affected environment or an
isolated copy. Include the known prerequisite, package, service and access
changes in one plan for approval. Reuse that approval for the same listed
work. Stop ComfyUI and any services using that environment only within the
approved maintenance window. Keep model files, credentials,
other custom nodes and unrelated work intact.

At each start the pack copies the demo images, clips and music its templates
name into ComfyUI's input folder, from `example_workflows/input`, when a name
is missing there. It never replaces a file, link or folder already there, so a
file of your own under one of those names stays, and it never creates the
folder. A demo file you delete comes back at the next start unless you set
`DGXM_DEMO_INPUTS=off` in the environment that starts ComfyUI; with it set,
the pack writes nothing there. The guided setup's clean-checkout check ignores
these files, since ComfyUI's own `.gitignore` covers `input/`.

Set these paths explicitly, and run this block and every block up to the
`DGXM` export in one shell, since later blocks read these exports and
`$INSTALL_TMP`. `COMFY_PYTHON` must be the interpreter that starts
this ComfyUI checkout. If the intended node-pack path is absent, clone
`https://github.com/Deen-Media/dgx-monarch.git` there and select the same reviewed
commit on both hosts. An existing checkout or symlink must pass the inspection
above before reuse.

```bash
export COMFY_DIR="/absolute/path/to/ComfyUI"
export COMFY_PYTHON="/absolute/path/to/python-used-by-ComfyUI"
export REPO_DIR="$COMFY_DIR/custom_nodes/dgx-monarch"
test -f "$COMFY_DIR/main.py" && test -x "$COMFY_PYTHON"
"$COMFY_PYTHON" -c 'import torch; assert torch.cuda.is_available(), torch.__version__; print(torch.__version__, torch.version.cuda, torch.__file__, "cuda ok")'
```

Stop if either check fails. Do not substitute another interpreter to make the
check pass. Prepare the torch constraint before any pip resolution, then save
a dry-run report:

```bash
INSTALL_TMP="$(mktemp -d)"
TORCH_DIST_VERSION="$("$COMFY_PYTHON" -c 'from importlib.metadata import version; print(version("torch"))')" &&
  printf 'torch==%s\n' "$TORCH_DIST_VERSION" > "$INSTALL_TMP/torch-constraint.txt" &&
  "$COMFY_PYTHON" -m pip install --dry-run \
    --report "$INSTALL_TMP/install-plan.json" -e "$REPO_DIR" \
    --constraint "$INSTALL_TMP/torch-constraint.txt"
```

Pip resolves the installed distribution metadata. A build from the Python
Package Index can report `torch.__version__ == "2.15.0+cu132"` while its
distribution version is `2.15.0`; a build from the PyTorch index reports
`2.12.0+cu132` for both. The constraint needs the distribution version, which
the block above reads. Record both versions and the CUDA version and import
location. A matching metadata version alone does not prove
that the existing CUDA Torch files stayed unchanged.

Review the report privately before applying it. Refuse a plan that installs,
replaces or removes torch, including a different build with the same public
version. Review other proposed dependency changes against ComfyUI's needs.
If resolution fails, diagnose the conflict; do not remove the constraint or
use `--no-deps` to bypass missing runtime dependencies. Do not put repository
or model-host tokens in commands, URLs or reports. Use an existing credential
helper or have the user authenticate through the provider's normal flow.

After reviewing the plan, run the matching install command:

```bash
"$COMFY_PYTHON" -m pip install -e "$REPO_DIR" \
  --constraint "$INSTALL_TMP/torch-constraint.txt"
```

In an environment without xFuser, pip takes stock 0.8.0 from the package
index. The requirement admits every 0.7 release and 0.8.0, so an environment
that already holds a 0.7 release keeps it: the patched `0.7.0+dgxm.npuimport1`
that an install of 1.4.0 built runs until you move it, and any other build,
stock 0.7.0 among them, makes `dgxm doctor` fail and Worker setup refuse, each
with the line that installs 0.8.0
([TROUBLESHOOTING #104](TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
The editable install also brings in the exact `torchmonarch` pin
([DESIGN.md §6.3](DESIGN.md#63-versioning-and-compatibility-policy)). First
installation needs network access; it must not replace ComfyUI's CUDA torch.
Use the same constraint and dry-run review for later optional extras too.

The Monarch upgrade preserves the project's existing Torch stack. The
[dated dependency check](VALIDATION.md#monarch-dependency-migration) records
the tested build and its limits. The dependency canary records native imports
and Torch build identity because public `monarch.rdma` classes can remain
importable when native bindings are unavailable. New transitive requirements
include `numpy>=1.26`, `pyarrow>=17` and `xxhash`. From 1.2.0 on, both plain
and verified updates check the candidate dependency contract before pin
installation; the update from 1.1.0 runs the 1.1.0 updater, which does not
([Upgrading from 1.1.0](#upgrading-from-110)).

After installation, compare torch version, CUDA version and import location
with the recorded values, confirm CUDA availability, and run the dependency
checker with this interpreter:

```bash
"$COMFY_PYTHON" "$REPO_DIR/tools/check_dependencies.py"
```

The checker verifies the [known cuSPARSELt platform-tag failure](TROUBLESHOOTING.md#109-pip-check-reports-cusparselt-is-not-supported-on-this-platform)
before accepting it on Linux ARM64. Pip 24.0, which a new Ubuntu 24.04 venv
starts with, does not check platform tags, so there the checker passes and
prints nothing. Pip 24.2 and later report the tag, and the checker prints one
`Known upstream platform-tag failure` line once it has verified the wheel.
Save any printed exception with the installation record. A failed check must
be resolved before continuing.

Then check imports for Monarch's native bindings, xFuser and ComfyUI, and
record the resolved package versions and node-pack commit. Public
`monarch.rdma` classes import even when the native bindings do not, so the
first line imports the bindings themselves. The ComfyUI line runs on the CPU
and starts no server:

```bash
"$COMFY_PYTHON" -c 'import monarch._rust_bindings.rdma, xfuser.core.long_ctx_attention, dgx_monarch; print("dgx_monarch", dgx_monarch.__version__, "imports")'
(cd "$COMFY_DIR" && CUDA_VISIBLE_DEVICES= "$COMFY_PYTHON" -c 'import comfy.cli_args; comfy.cli_args.args.cpu = True; import nodes, comfyui_version; print("ComfyUI", comfyui_version.__version__, "imports")')
"$COMFY_PYTHON" -m pip freeze --all
git -C "$REPO_DIR" rev-parse HEAD
```

Copy `$INSTALL_TMP/install-plan.json` into the private test record, then
remove only the temporary directory created above when it is no longer
needed. This procedure pins Monarch and installs stock xFuser 0.8.0 where no
xFuser is installed; it does not lock every transitive dependency.

The INT8 GEMM kernel, on by default for INT8 ConvRot checkpoints, needs the
Python development headers for `$COMFY_PYTHON` on the driver and on every
Worker host: Triton compiles a small C launcher against `Python.h`. Without
them each process runs comfy-kitchen's stock CUTLASS kernel and logs one
WARNING
([TROUBLESHOOTING #138](TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
Check for them, and install the system package for the interpreter's version
when the check prints `False` (`python3.12-dev` on Ubuntu 24.04):

```bash
"$COMFY_PYTHON" -c 'import os, sysconfig; path = os.path.join(sysconfig.get_paths()["include"], "Python.h"); print(path, os.path.isfile(path))'
```

`dgxm doctor` reports the same check, with Triton and the comfy-kitchen
release, in its `INT8 GEMM` rows ([MODELS.md](MODELS.md#int8-gemm-kernel)).

The installer places `dgxm` beside `$COMFY_PYTHON`. Invoke that executable so a
shell's unrelated `dgxm` cannot select another environment:

```bash
export DGXM="$(dirname "$COMFY_PYTHON")/dgxm"
```

Start ComfyUI with its normal foreground command. Do not hide or background
the process. The optional [driver launcher](../scripts/comfy-driver.sh) also
keeps ComfyUI attached to the invoking terminal. ComfyUI registers node packs
and their template folders when the server starts, so start it after the
install.

On a two-host rig, install on both hosts and run guided setup before you start
ComfyUI: setup refuses to install or start a Worker service while a driver
runs ("Multi-node source installation" below).

### Launch and handoff

Keep permanent files in the user's chosen locations. Reuse suitable existing
ComfyUI and Python installations; agree on durable paths for new ones during
planning. Temporary and chat-output folders are for evidence or explicitly
requested temporary tests, not the normal installation.

Offer normal-terminal CLI access separately from the ComfyUI launch script.
Once the selected environment and cluster config exist, the maintained local
launcher can make bare `dgxm` available without activating the environment:

```bash
"$DGXM" launcher --executable "$DGXM" \
  --cluster-config /absolute/path/to/cluster.toml \
  --destination "$HOME/.local/bin/dgxm" --check
```

Review that plan, and apply it only once the plan reads as intended:

```bash
"$DGXM" launcher --executable "$DGXM" \
  --cluster-config /absolute/path/to/cluster.toml \
  --destination "$HOME/.local/bin/dgxm" --apply
```

Use the actual resolved config path. The default is a read-only plan; only
`--apply` writes. An identical rerun is a no-op. Existing unmanaged commands,
edited launchers and symlinks are preserved and refused. The launcher binds
the chosen executable and config, forwards arguments, and allows an explicit
leading `--config` override, with the CLI's normal path expansion and validation.
A missing saved config refuses instead of falling through to another
installation. This command does not install
packages, edit shell startup files, or operate Worker services.

Verify from the user's ordinary terminal with `command -v dgxm` and
`dgxm version` (run `hash -r` first in Bash). Confirm the selected launcher is
on PATH and that no alias, function or earlier command shadows it. If its
directory is absent, explain the needed PATH addition; do not claim the bare
command works. Without the launcher, activate the chosen virtual environment
or use its full executable path. See [troubleshooting 111](TROUBLESHOOTING.md#111-dgxm-is-missing-from-an-ordinary-terminal-or-launcher-installation-refuses).

CLI config and the dashboard's ComfyUI endpoint are separate selections.
Verify `dgxm top` reaches the intended driver; use `dgxm top --host HOST:PORT`
when multiple drivers or a nonlocal endpoint require it. Installing the CLI
launcher does not start ComfyUI or open the TUI alongside it.

Offer an optional easy launch script and ask whether the user wants it and
where to save it. Their home directory, `~/.local/bin` or another folder they
choose can work; do not silently choose the Desktop or a chat folder. Check
for an existing file and ask before replacing it. The script should `exec bash` the maintained
`scripts/comfy-driver.sh` with the resolved repository, ComfyUI and Python
paths, `--cluster-config` and the selected launch options. Forward arguments with `"$@"` so
`--check` works. Preserve foreground execution and signals; do not add Worker
restarts or a second installer.

For a dashboard beside ComfyUI, select `--with-top` and the absolute config:

```bash
bash "$COMFY_DIR/custom_nodes/dgx-monarch/scripts/comfy-driver.sh" \
  --comfy-dir "$COMFY_DIR" --python "$COMFY_PYTHON" \
  --cluster-config /absolute/path/to/cluster.toml --with-top --check
```

Remove `--check` to launch from a visible terminal. This needs the TUI extra in
the selected environment and GNOME Terminal or xterm. ComfyUI remains in the
foreground; a separate dashboard window uses the same config and exact driver
endpoint. Closing that window leaves ComfyUI running. Exiting ComfyUI closes
the dashboard created by this launch. If the selected driver is already
running, only the dashboard opens. On a headless host, run `dgxm top` in a
second terminal. See [scripts/README.md](../scripts/README.md)
for ownership and shutdown behavior.

Validate the exact launch command, or the chosen script, with `--check` before
using the same paths, config and options for the first render. This checks
launcher arguments and paths; it does not prove a running browser service.
Keep any required user terminal open for normal use. If cleanup stops the
agent's test driver, tell the user that ComfyUI is stopped and provide the
working command to start it.

Lead the handoff with these details, before the test report:

- The exact start command or shortcut path, and which Spark runs it.
- Whether ComfyUI is currently running, plus the actual browser URL verified
  while it ran. A localhost URL is for a browser on that Spark. For another
  machine, use an approved SSH tunnel if needed and verify its endpoint; never
  widen listening addresses or firewall access silently. If stopped, label
  the URL as available after launch.
- If the user chose the TUI, lead with `dgxm top` after verifying that `dgxm`
  resolves to the selected environment and default discovery finds the intended
  config and driver. Give the exact environment-activation command once if
  needed. Use the full executable path or explicit `--config` and `--host`
  options only when that setup needs them, with actual values rather than
  placeholders. Live render data needs ComfyUI serving the Monarch telemetry
  endpoint; running Workers alone do not supply it. See [TUI](TUI.md).
- The saved selected workflow and configured render-output folder.
- The actual Monarch checkout, ComfyUI, Python environment and cluster config
  paths, separately from the private evidence directory.
- How to stop or restart ComfyUI from its foreground terminal. Worker services
  persist when ComfyUI closes; use `dgxm down` only for an intentional Worker
  stop, and report their observed state.

A normal installation remains installed and ready for use. Restoration belongs
to an explicitly requested temporary acceptance test or an approved rollback.

If the user wants a desktop entry with the project icon, install it after the
source install:

```bash
bash "$COMFY_DIR/custom_nodes/dgx-monarch/scripts/dgxm-desktop.sh" install \
  --comfy-dir "$COMFY_DIR" --python "$COMFY_PYTHON" \
  --cluster-config /absolute/path/to/cluster.toml --with-top
```

The shortcut saves these explicit options, opens a foreground terminal and
dashboard, and opens the browser once ComfyUI is ready. Omit `--with-top` for
ComfyUI alone. Neither mode changes Worker services. See
[scripts/README.md](../scripts/README.md) for options.

For the first distributed render, [choose a supported model and workflow](QUICKSTART.md#first-distributed-render)
you already have or want to use. Chroma is optional; its
[file list](QUICKSTART.md#first-render-files) is a starting point if you have no
preference. Use the selected workflow's files, download sources and access
requirements. Start ComfyUI with
the explicit cluster config selected below. `mode=auto` without a config can
run locally, so a saved image alone is not proof that both Sparks rendered it.
Keep the workflow, saved output and evidence of both ranks' participation.

Local mode is separate: it uses no persistent Worker service and creates its
actors on the driver. A local render is useful for diagnosis but does not
complete two-Spark installation acceptance.

Cluster mode has a separate lifecycle. `dgxm up`, guided setup with
`--start-worker-service`, auto-heal, and installed user services can leave
Worker services running after ComfyUI exits. The launcher neither starts nor
stops those services. Run `dgxm status` after a lifecycle action and use
`dgxm down` only for an intentional stop.

`dgxm up` succeeds only once the exact Worker process owns its configured
listener and its orphan-actor sweep has settled; `down` also settles the
stopped service's actor sweep. Every start first tells the old Worker loop to
end and waits up to 10 s for it. One that is still there is named with its pid,
and nothing is started beside it. The new loop then has up to 10 s to listen.
Each host says before its start how long that can take, 285 s at most, because
the old unit's own stop may take 90 s of it, and so may the stop of a new one
whose loop never listened. A start whose loop never listened ends that loop,
prints its last log lines and has failed. If the loop is still there 10 s after
it was told to end, or its unit could not be stopped, `dgxm` does not kill it
and the start is unknown: its line says that a loop may still be there. Finish
or stop every other render on these Workers, then run `dgxm up` again, which
first ends a loop that is left, or names it. Transport loss, a timeout or a
missing terminal marker produces an unknown result. A start that did not answer
in time may still finish on that host. `up`, `down`, `restart` and
`install-service` then exit 75, where a definite failure exits 1; an actor
sweep that could not run also exits 1. Read `dgxm status` before you decide
what to do next. `restart` copies the package to every host first and stops
nothing when a copy fails. It then names the hosts whose package may already be
new under a Worker that still runs the old one: do not render on an attached
mesh there, fix the copy, finish or stop every other render on these Workers,
then run `dgxm restart` again and press Reset attached mesh. When a stop does
not finish on every host, it starts again the Workers it began to stop, except
on a host where an old Worker loop did not end. `status` exits nonzero for a
dirty or replacement-blocked Attached mesh even when every per-host process and
listener row is healthy.

## Model files required by each template

`example_workflows/artifacts.toml` lists model files for the public examples
and generated test fixtures under `tests/fixtures/workflows/generated/`.
For installation, use the files listed for your selected public workflow;
rows that only test fixtures name are for contributors. Each file has a
models subfolder, and each workflow lists the files it needs. Each file you
download also has a source URL, size and sha256. Placeholder rows, described
below, name files you supply yourself. Shared files, such as the Flux VAE and
UMT5 text encoder, have one row each. Demo image, video and audio inputs are
excluded.

Check which files are already installed:

```bash
"$COMFY_PYTHON" "$REPO_DIR/tools/check_artifacts.py" --models-dir "$COMFY_DIR/models"
```

The check is offline: it opens no socket and downloads nothing. It prints one
line per row (present, absent, unpinned or placeholder), except a staged file
whose size disagrees with the manifest: the check names that file on stderr
and fails. `--hash` also hashes each staged file whose row carries a `sha256`,
reading each in full, and treats a hash mismatch the same way.
Without `--models-dir`, it performs CI's repository checks: valid rows, a row
for every template model file, and a template reference for every row.

Each `url` names a fixed Hugging Face commit, so it serves the bytes the
row's `sha256` describes even after the vendor replaces the file on its main
branch. The LTX 2.5 files and the FLUX.3 Klein DiT and INT8 encoder files
are in gated repos: accept each repo's license on Hugging Face, then download
its files with a Hugging Face token from that account.

ComfyUI builds FLUX.3 Klein from 0.41.0 on, below the 0.45.0 this release
needs. On a ComfyUI before 0.41.0 dgx-monarch names the family, and the load
fails in ComfyUI's own loader
([TROUBLESHOOTING #121](TROUBLESHOOTING.md#121-a-flux3-checkpoint-fails-to-load-on-comfyui-older-than-0410)).
The FLUX.3 Klein templates name the pinned Flux 2 VAE and Qwen3-VL-4B encoder
rows. The vendor's repository also ships `vae/flux2-vae.safetensors` and
`text_encoders/qwen3vl_4b_bf16.safetensors`: the encoder holds the same
tensors as the pinned file with different header metadata, and the VAE holds
the same weights in another key layout. Their bytes differ from the pinned
files, so `check_artifacts.py --models-dir` reports a vendor copy staged under
either name as a mismatch. Stage the files the manifest pins. The manifest's
links give the six DiT files under the names the templates use. On its main
branch the vendor has since renamed them: `-base-` marks the base model there,
and `flux3-image-klein-bf16.safetensors`, the name nearest to the base file's
pinned name, is the step-distilled model. Save such a file under the manifest's
name, or pick it in the loader;
[MODELS](MODELS.md#flux3-image-klein-vendor-files) lists both names of each.

MOSS-Image and Kromoss need the comfy-kitchen version that ComfyUI's
requirements name, on the driver and on every Worker. ComfyUI builds them from
0.42.0 on; on an older one dgx-monarch names the family, and the load fails in
ComfyUI's own loader
([TROUBLESHOOTING #125](TROUBLESHOOTING.md#125-a-moss-image-checkpoint-fails-to-load-on-comfyui-older-than-0420)).
The MOSS-Image and Kromoss templates name `flux2-vae_small.safetensors`, the
FLUX.2 small decoder, a row of its own, not the Flux 2 VAE row the Flux 2 and
FLUX.3 templates name. Comfy-Org's MOSS-Image repository also ships a
`vae/flux2-vae.safetensors` whose bytes differ from the pinned Flux 2 VAE, so
copying that repository's `vae` folder over `models/vae` replaces the pinned
file, and `check_artifacts.py --models-dir` reports it as a mismatch. Stage
the files the manifest pins. The lodestones/Kromoss repository ships its two
LoRAs as `8-steps-dmd2-lora.safetensors` and `8-steps-dmd-lora.safetensors`
at its root; save them in `models/loras` under the manifest's names,
`kromoss_8-steps-dmd2-lora.safetensors` and
`kromoss_8-steps-dmd-lora.safetensors`. The Kromoss files change under the
same names as training continues; the manifest pins one revision, and
`--hash` reports a file from another.

MiniMax-H3-Image needs ComfyUI 0.45.0 or newer on the driver and on every
Worker, as the whole release does. Its two templates load four files, all
from Comfy-Org/MiniMax-H3-Image: the INT8 ConvRot DiT, the INT8 ConvRot text
encoder, the FP16 VAE and `qwen3.5_9b_w4a8_gptq.safetensors`, the prompt
expander. Stage all four for either graph: ComfyUI checks every loader's file
name when a graph is queued. The expander takes memory from the first render
with a graph's expander switch true. Both templates ship it false, so as
shipped neither loads it. The expander's two prompt boxes hold this project's
own texts, so turning the switch on needs no further file
([MODELS](MODELS.md#model-minimax-h3-image) says what it costs). The BF16
and W4A8 DiTs and the
other two text encoders have no manifest row, because no template names them
([MODELS](MODELS.md#model-minimax-h3-image) lists all eight files).

A row with a blank `url` or `sha256`, or a `size` of 0, is pending. The check
reports pending rows and passes; `--pending` names them, and `--strict` fails
on them. Every committed row is filled or a placeholder, and CI runs the check
with `--strict`. `--capture` with the same `--models-dir` first syncs, then
sets `size` and `sha256` from each staged file, replacing any value already
there, and writes the manifest back; it never fills `url`. After `--sync` or
`--capture` has written the file, `--pending` and `--strict` mean the same:
the first names the rows still pending and the second fails on them. Rows marked
`placeholder = true` name files you supply yourself: the example and sweep
LoRA names, and local conversions with no public download, such as the
ComfyUI-layout CogVideoX checkpoints and the Kroma INT8 file. Each such row's
`note` says who supplies the file. They carry no url, size or sha256 and do
not count as pending.

After a template changes which files it loads, rebuild the rows and
per-template lists with `python tools/check_artifacts.py --sync`. Before you
commit the result, fill each new row's `url`, `size` and `sha256` from a
public file that matches the tested file byte for byte, or mark the row
`placeholder = true` with a `note`. CI runs the check with `--strict`, so a
new row left pending fails it.

## Multi-node source installation

On every host (driver and workers):

1. The source checkout and its `"$COMFY_PYTHON" -m pip install -e` command,
   each checkout directly under that host's ComfyUI `custom_nodes` directory.
   The ComfyUI path may differ per host, and `COMFY_PYTHON` names that host's
   ComfyUI interpreter. Every Worker service runs the one `python` path in
   `cluster.toml`, so the interpreters must share a path: absolute, or under
   each home (`~/`). Keep the torch and CUDA builds aligned: `dgxm doctor`
   reports `FAIL` for torch version skew across hosts or against the driver.
   It also reports `FAIL` for a torchmonarch version off the pin and for
   `NCCL_PROTO=LL` in the driver environment or a worker shell. Fabric
   profiles reject every `NCCL_PROTO` value at config load; leave protocol
   selection unset.
2. A ComfyUI checkout on every host. Workers import ComfyUI code but do not run
   its server.
3. The model files under the same relative names (`models/diffusion_models/…`,
   `models/loras/…`). Workers resolve model names against the folders of their
   own host's ComfyUI: its `models` folder, the folders
   `extra_model_paths.yaml` in the ComfyUI folder names, and the model folders
   under `output`. A Worker reads that file when it starts, so after a change
   click **Reset attached mesh**. It does not see ComfyUI's start flags, so a
   folder given only with `--extra-model-paths-config`, `--base-directory`,
   `--models-directory` or `--output-directory` also has to be named in that
   file, on every Worker host. Write each folder there without a shell variable
   such as `$MODELS`: the Worker service starts without your shell's variables,
   so the name would stay as it is written. Check all files required by the
   selected workflow on both hosts; the [Chroma file
   list](QUICKSTART.md#first-render-files) applies only to that optional
   recipe. Compare existing bytes before transferring anything, copy only
   missing approved files, and never replace a different file silently. Pass
   each required file to setup with `--artifact`, relative to ComfyUI.
4. Passwordless ssh from the driver to each worker host, to an account whose
   home folder is that host's own and is no symbolic link. The Worker's loop
   record and its systemd unit are kept in that folder, so two hosts that mount
   one home overwrite each other's ([TROUBLESHOOTING
   #2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)). A
   folder above the home may be a link, such as `/home` on another disk.
5. A dedicated, trusted network for all Monarch transport traffic, declared
   with `transport_security = "trusted_fabric"` under `[cluster]`; `dgxm doctor`
   fails without it. The attach API dgx-monarch calls has no peer
   authentication, and its control plane runs actor code.
   [SECURITY.md](../SECURITY.md#fabric-trust-boundary) gives the isolation
   rules, including why a rule for port 26600 alone is not enough.

### Inspect the cluster network

**Standard setup:** identify the selected fabric interfaces and addresses,
then reuse existing verified controls or obtain the operator's informed
confirmation that the [documented boundary](../SECURITY.md#fabric-trust-boundary)
is in place: the complete Monarch transport surface uses the dedicated fabric,
all traffic on that interface is source-restricted to the trusted driver and
peers, and it is not exposed to a shared LAN, Wi-Fi or the Internet. A direct
cable or private IP address alone is not that confirmation.

Record whether the basis is operator-confirmed or agent-verified. Operator
confirmation does not mean the agent audited the firewall. Standard setup does
not require a firewall dump, sudo collection or a new audit each time. The
trusted-fabric acknowledgement remains required and never configures isolation.

**Optional network audit:** use this when the user requests it, is unsure about
the boundary, or a specific observation raises a concern. Begin with the local
read-only collector from each host's repository checkout:

```bash
python3 tools/collect_network_state.py
```

It writes a private report and prints its path. The default uses no sudo and
may report incomplete firewall access. If the specific check needs
administrator access, give the user one command per host with that host's
actual checkout path:

```bash
python3 /absolute/path/to/dgx-monarch/tools/collect_network_state.py --sudo
```

The user runs it in their terminal and supplies the saved path or confirms
completion. The agent reads and interprets the report locally. Do not ask the
user to paste raw firewall rules into chat or decide whether the rules are
safe. Keep reports private. The collector makes no network or firewall changes.
The privileged read can time out after 60 seconds, including time spent
at the password prompt. The report then sets `status` to `timeout` and
uses the `stop` field to say whether the command ended, was killed or
refused the stop request. For this privileged read, `killed` means the
child exited on `SIGKILL`. The exit status cannot identify who sent it.
A refused request can leave the command running.
If the command ended or was killed, the collector tries to restore any
terminal settings it saved before the prompt.
Echo may already have been off, and restoration can fail.

A complete report is not a safety verdict. Interpret the configured rules,
routes, selected fabric interfaces and physical topology together against
SECURITY. Forwarding being enabled or UFW being off alone does not establish
exposure and does not require sudo collection. If a check is inconclusive,
name the specific missing fact. Known exposure or evidence contradicting the
required boundary cannot be overridden by an acknowledgement; explain it and
request approval for a narrow fix with rollback. Never apply firewall changes
as a side effect of collection.

Use guided setup below for the usual installation. As a manual alternative,
`cluster.example.toml` is a complete config for a back-to-back DGX Spark pair.
After checking that the destination is absent or approved for replacement, copy it to `~/.config/dgx-monarch/cluster.toml`, replace every `192.0.2.x`
address (six sites, `client_bind` and `nccl_master_addr` among them), and set
`python` to the shared interpreter path above and `ssh_key` to a key every
host accepts. The attach refuses a config with no `client_bind`, because the
default transport would advertise whatever the driver's hostname resolves to,
often loopback, and the attach would time out ([TROUBLESHOOTING #1](TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)). The
example names one QSFP port set's interfaces. Each worker detects its active
RDMA rails as it builds its actor environment and rewrites the names when the
other set is active; it logs the change, and the `fabric ifaces` doctor row
reports it.

### Guided multi-node setup

Choose one config writer: edit
`cluster.example.toml` by hand, run `dgxm setup`, or run the legacy
interactive `dgxm init`. After a hand-edited or `dgxm init` config, run
`dgxm up`, then `dgxm doctor`. `dgxm init` needs an answer to each question.
When it can read none, as with `</dev/null` or under `nohup`, it stops with
exit 2 and says whether the config was written; it installs and starts no
Worker service then. Over an existing file it shows what changes and asks before
it writes, keeps the tables that `dgxm setup` keeps, and leaves the earlier file
beside the new one under the name it prints. A yes to either question about the worker services restarts
a Worker that already runs, which ends every render on it. When that start is
not confirmed, `dgxm init` exits 75; read `dgxm status` before you start it
again.

Stop ComfyUI on the driver before an apply that installs or starts a Worker
service. Setup refuses that transaction while a local driver, a Render session
or a lease is active, and also whenever it cannot prove all three inactive.
Start ComfyUI again once `dgxm doctor` is green.

During discovery, check the [user service session](#check-the-agents-user-service-session)
and [process inspection capability](#protected-process-inspection) on each host.
Include any required helper in the installation plan before apply. For normal
setup, omit `--receipt` to use the maintained private receipt directory; do not
choose a path under the chat workspace. Check customized state paths using
[Operator receipts](#operator-receipts).

Review the setup plan on the driver before applying it:

```bash
export CLUSTER_CONFIG="/absolute/path/to/cluster.toml"
"$DGXM" setup \
  --host 'spark-a,192.0.2.11,1' \
  --host 'spark-b,192.0.2.12,1' \
  --client-ip 192.0.2.11 \
  --python-bin "$COMFY_PYTHON" \
  --comfy-dir "$COMFY_DIR" \
  --profile safe \
  --output "$CLUSTER_CONFIG" \
  --acknowledge-trusted-fabric       # probe + plan/diff; no mutation
```

Once approved, repeat the reviewed command with
`--apply --install-service --start-worker-service --verify`.
After it succeeds, check the installed cluster:

```bash
"$DGXM" --config "$CLUSTER_CONFIG" doctor
"$DGXM" --config "$CLUSTER_CONFIG" status
```

Use `safe` for the first setup. Both `safe` and `balanced` write
`auto_heal = true`, which can restart Worker services during attachment while no
actor runs on any host;
starting a render therefore needs the agreed service authority too. If a test
requires all restarts to remain manual, review an explicit config edit to
`auto_heal = false` after setup, before rendering. That edit is a separate
manual boundary, not a setup flag, and changes the config digest recorded by
the setup receipt. Record the edited config and rerun its validation.

Pass `--config "$CLUSTER_CONFIG"` to subsequent `dgxm` commands and select the
same config in the ComfyUI process:

```bash
DGXM_CLUSTER_TOML="$CLUSTER_CONFIG" \
  bash "$REPO_DIR/scripts/comfy-driver.sh" \
  --comfy-dir "$COMFY_DIR" --python "$COMFY_PYTHON"
```

Keep ComfyUI in this foreground terminal. Use existing approved SSH access and
verify the destination host identities. Ask before creating keys, changing
SSH access, enabling lingering, installing privileged helpers or changing
firewall rules. Explicitly listed actions may share the installation-plan
approval; already approved actions do not need another prompt. The trusted-fabric
acknowledgement does not configure or verify a firewall; follow [SECURITY.md](../SECURITY.md#fabric-trust-boundary)
before granting it. Never print credentials or copy them into a receipt.

The `192.0.2.x` values are documentation addresses; replace them with the
literal addresses on the dedicated, source-restricted cluster fabric. This
example makes `spark-a` a driver-colocated Worker. `dgxm update --verify`
supports this two-Spark layout (see [Updating](#updating)). The
[operator checks](VALIDATION.md#operator-checks) record its tested scope.

`dgxm setup` does not scan the LAN. You name every candidate host, fabric
address, GPU count and optional artifact path, and setup probes only those
targets, locally or over SSH. A dry run is the default: it validates the
strict rendered config, reports reachability, accelerator and UMA
observations, the fabric recommendation, service state and cross-host artifact
agreement, then prints the exact config diff. `--apply` makes the changes,
after a confirmation prompt unless `--yes` is given. Over an existing file it
keeps the tables setup never writes, such as `[fabric.<name>]`
([Re-running setup](CLUSTER.md#re-running-setup)).

Each `--host` value is `NAME,FABRIC_IP[,GPUS[,SSH_USER[,COMFY_DIR]]]`. `NAME`
cannot contain `@` and may contain `:` only as a literal IPv6 address, and it must
resolve on this machine, which an alias that only `~/.ssh/config` knows does not;
`SSH_USER` may contain neither. With no `--host`, setup asks for each host
interactively; it never discovers hosts. `--output` sets the config
destination, `--fabric-profile` overrides the inferred fabric profile, and
each `--artifact` names a path relative to ComfyUI whose bytes must match on
every host. Its resolved target must stay inside that ComfyUI tree; an external
model cache or symlink to one is rejected. Independently verify external model
files on both hosts and record that setup's artifact check did not cover them.
`--python-bin` sets the interpreter every host shares (default
`python3`; pass the interpreter that has torch and torchmonarch), `--ssh-key`
the SSH identity, and `--comfy-dir` the default ComfyUI path, which a
per-host `COMFY_DIR` field overrides. The terminal diff can show the key and
checkout paths, so keep it private. `--json` prints a reduced plan and result
without the config diff. When setup finds drop-ins for the Worker's unit,
`dropins` lists them there with host number, path and whether the user owns the
file. The answer still holds versions, commits, model
fingerprints, counts and artifact, config and source hashes: review it before
you share it. A JSON apply requires `--yes` so that stdout stays one JSON
object; read the terminal plan first. Use the default receipt destination
unless a custom path is needed; see [Operator receipts](#operator-receipts).

#### Check the agent's user service session

Before interpreting a Worker service warning or changing a service, verify
that the current shell can query the intended user's service manager:

```bash
systemctl --user show dgxm-worker.service \
  --property=LoadState,ActiveState,SubState,MainPID
```

If this fails with `Failed to connect to bus: No medium found`, the shell may
lack the login session's `XDG_RUNTIME_DIR` or `DBUS_SESSION_BUS_ADDRESS`.
An agent shell can have this problem while the Worker service is healthy.
In that case `dgxm status` prints `systemd, unit state unknown`, which is no
reason to restart, remove, or replace the service.

Repeat the read-only query through an existing approved SSH or login session
on that host, as the same user who owns the service. Keep normal SSH host-key
verification enabled. Alternatively, use session metadata to discover that
user's runtime directory and bus address, verify the directory and socket
belong to that user, and set only the current shell's session variables before
querying again. Do not guess a UID or borrow another user's bus. Compare the
reported service PID and state with the observed Worker process, then rerun
`dgxm status` with the explicit cluster config from the working session. If no
valid user session is available, ask the user to establish one; do not create
a replacement service or change lingering to hide a failed query.

#### Protected process inspection

Some Linux sessions cannot read the environment markers of protected
processes. Setup then reports `service_ownership_unknown`, because a process
name alone cannot prove a process is unrelated to Monarch. Keep the receipt
and leave the ownership guard in place.

Check the capability early on each host, from the selected repository:

```bash
python3 tools/process_inspection.py --check
```

Run the check as the installation user in the same approved host or SSH login
session used by setup. If an agent sandbox blocks `/proc`, retry through an
existing approved, unprivileged host session before concluding root access is
needed. Sandbox denial alone is not a host permission failure; do not disable
the sandbox or bypass access restrictions.

This checks whether the current session can read process metadata. It does not
prove process ownership or that no work is running. A denied or incomplete
check means the required ownership check may need privileged inspection; it
does not justify killing a process or weakening the guard.

When needed, include the read-only inspector in the approved installation
plan. Review `tools/process_inspection.py` and
`src/dgx_monarch/cli/process_inspector.py` first. Reuse an existing helper only
when its authenticated reply passes setup's identity and freshness checks;
a socket path or old ready message is not sufficient.

Otherwise, give the user this command with each host's actual repository path.
Run it as the normal user in a foreground terminal on each host that needs it:

```bash
python3 /absolute/path/to/dgx-monarch/tools/process_inspection.py --serve
```

The launcher prompts for sudo, copies the inspector to a private root-owned
directory, checks its hash and runs it with isolated system Python. It changes
no sudo policy or kernel setting. Protected process metadata can still require
one open foreground terminal per host; do not background the helper.

The agent should verify the authenticated reply through setup rather than
asking the user to confirm it when that reply is available. Add
`--privileged-process-inspection` to both the reviewed setup command and its
apply in the setup terminal. The plan and receipt record this choice; cluster.toml never does. The
helper reads only the invoking user's process markers and returns bounded
Worker and actor identities and endpoint fingerprints. It cannot start or stop
processes or expose command lines or environment values. Before setup uses a
reply, it checks that the peer is root, that the helper source hash, UID and
boot id match, and that the reply is fresh. Missing, expired, incompatible or
incomplete inspection stays unknown; nothing skips the protected processes.

The launcher defaults to 1800 seconds (30 minutes). For a longer
foreground session, run the same launcher with `--serve --lifetime 14400`;
14400 seconds (four hours) is the maximum. Ctrl-C stops it sooner. A running
helper keeps its original deadline; launching again cannot extend it.
Keep it running until setup and any recovery have
settled. If it expires during an uncertain transaction, keep that
transaction's receipt and recovery state: a new helper alone does not
authorize repeating an ambiguous change. Setup never runs sudo or starts the
helper itself.

The sidebar and `dgxm top` receive fresh passive service observations from
the driver. An initial, stale or failed observation can show UNKNOWN even
after a successful setup. Follow the [readiness explanation](CONCEPTS.md#operator-words)
and inspect the reported cause; UNKNOWN alone does not mean a privileged
helper or service restart is needed. A past setup result never replaces a
fresh service-identity check.

#### Prerequisites checked by setup

Guided setup does not install or repair Python, CUDA, torch, torchmonarch,
ComfyUI, rsync, systemd or lingering. Every candidate must already have
Python 3.11 or newer, the declared GPU count, CUDA-capable torch, the exact
torchmonarch pin and a clean Git ComfyUI checkout, apart from the
[narrow missing-example exception](#inspect-before-installing). The Python,
torch and torchmonarch versions and the ComfyUI commit must match across hosts. A unit
installation, started or not, also needs rsync, systemd user services and
lingering on each host. The dry run reports each missing prerequisite as a
blocker against its host; fix it there and rerun the dry run.

With two or more hosts and no `--fabric-profile`, setup picks the profile only
when every host answers, each has an active RDMA port and all those ports share
one link layer, Ethernet or InfiniBand. Otherwise the plan shows `generic-roce`
in its place and carries the blocker `fabric_profile_not_inferred`. A host that
gave no valid answer, has no interpreter or has no active RDMA port has its own
blocker beside it. Ports that differ in link layer have no blocker of their
own, so compare `link_layers` in the probes.

The plan also checks the path to the folder that will hold the cluster config,
before anything is installed. Each of these blocks the plan: a folder on that
path that its group or others can write (one with the sticky bit, such as
`/tmp`, passes above the last folder), a symbolic link on that path, a folder
on it that this account cannot read or enter, and a last folder that this
account does not own, cannot write or cannot make. Where setup cannot read an
existing config on such a path, the plan shows the config as new. A 0775 folder
passes when its group holds only this account and it carries no access list.

The plan does not check the folder that holds setup's own lock,
`~/.local/state/dgx-monarch/config-locks`, nor the folders of the service step.
Apply does. No folder on the lock's path may be writable by its group, whoever
is in it, and the service step holds `~/.local`, `~/.local/state` and
`~/.local/state/dgx-monarch` to the same; its other folders follow the rule
above. With `~/.local` at 0775 the plan has no blocker, and
apply stops before it changes anything there. It names the machine ("this
machine" at the lock, the host at a folder of the service step), the first such
folder, its mode and the `chmod go-w` command that clears it. At the lock the code
is `config_lock_unavailable`, with `_receipt_write_failed` behind it where the
receipt cannot be written there either. The same code also stands for another
`dgxm` command that holds the lock; setup's line for this machine says which.
Clear the cause, then run setup again.

Setup profiles (`--profile safe|balanced|advanced`, default `balanced`)
compile into existing strict config keys and graph advice; the receipt
records the profile and cluster.toml does not.
[CLUSTER.md](CLUSTER.md#guided-setup-profiles) holds the exact mapping and the
native-RDMA restrictions.

#### Service installation and verification

Writing the config alone does not install or start Worker services.
`--install-service` installs the unit and leaves it inactive;
`--start-worker-service` also starts it and requires `--install-service`;
`--verify` requires both. So the `--verify` smoke's attach may use configured
auto-heal to restart an unhealthy Worker service only as part of the service changes you approved. Every probed unit and enablement link must be definitely
absent and every Worker service definitely inactive. Setup never takes over a
pre-existing unit: an existing or stale enabled unit is kept and refused even
when inactive, because setup may start only the unit and remote source slot it
created, or the local source binding it verified, in the same transaction. The
managed `~/.local/share/dgx-monarch/src` path must be absent too: a `dgxm up`
deployment already there belongs to an earlier deployment, and setup does not take it over.
So must every drop-in systemd would read for the unit: a file in
`dgxm-worker.service.d`, `dgxm-.service.d` or the shared `service.d` under the
user's unit folders, or one the user manager lists outside the system's own
`/usr/lib/systemd/user` and `/usr/local/lib/systemd/user`, is refused as
`service_ownership_conflict` and named,
because an old override would shape the new Worker's command; remove it and
rerun. A drop-in only the manager sees after the reload stops the start and is
named, and compensation removes the unit.
If setup cannot determine the state, it makes no changes. A host can also
refuse at the last check, right before the unit is installed: lingering is off,
another `dgxm` command holds the lock, or a Worker appeared since the first
check. Setup then prints the reason and the next step for that host. `--yes`
skips only the final plan prompt; it bypasses no unreachable-host, trust,
artifact, profile, ownership or verification check.

A successful installation is not recreated on every rerun. Inspect and reuse
its exact config, source, interpreter and services, then run doctor, status and
model checks. Repeating `--apply --install-service` against it is expected to
refuse. If a fresh test is required, agree on the maintenance and rollback
plan first. A different config, virtual environment or `XDG_STATE_HOME` does
not isolate the fixed `dgxm-worker.service` name, managed source link,
generation markers or lifecycle locks under the same user. Preserve those
existing artifacts and the working installation before any approved changes;
never delete them just to get past a setup refusal.

With `--verify`, setup runs doctor and a short cluster test. The test attaches
a data-parallel mesh, establishes NCCL, and checks every rank's status and
source version before and after the collective. It then retires only the
ProcMesh it created. Cleanup never calls `hosts.shutdown()`.

After confirmation and the config lock, and before changing any config or service, setup repeats the checks on the
reviewed hosts, model files and local source manifest. A changed or missing
result stops the apply.
The config file itself is rechecked when it is published (below). A service
change also needs definite evidence that no Worker process, listener or actor
remains on any target host, and the driver activity check above is strict: an
incomplete local process scan reports `service_activity_unknown`, a
Comfy-shaped candidate process counts as busy, and only a complete scan that
finds none, with a definite answer from every ComfyUI port, proves the driver
idle. Setup never turns an unknown observation into cleanup authority. The dry
run already refuses a host that this machine cannot place as itself or another
one, and an entry for this machine that names another SSH user
([TROUBLESHOOTING #76](TROUBLESHOOTING.md#76-an-operator-workflow-refuses-reports-unknown-or-leaves-worker-services-stopped)).

When service changes are requested, setup finishes installing and starting
its source and units before writing the new config. Uncertain
activity or ownership, a failure to prepare or activate the source, or an unresolved
service outcome therefore leaves the old config bytes in place; the new config is written atomically only after service success is confirmed. A definite service
failure can settle as `failed`; owned state whose cleanup cannot be confirmed
settles as `partial` and stays for inspection.

#### Recovery after an interrupted setup

Service installation and rollback must refer to the same process generation. The private
marker binds the setup token to the host boot and the exact Worker PID birth;
its inactive form is accepted only after complete evidence of no Worker and no
listener. A persistent fence covers start-time revocation, marker publication,
and compensation readback and mutation. Before its first owned stop, setup
fsyncs a stop intent bound to the transaction. If that stop's outcome is lost,
later settlement only reads state back and never issues a second stop; exact
inactive readback (`inactive`/`dead`, `MainPID=0`, no queued job, and zero
Worker/actor/listener runtime) may finish removing owned artifacts. A replaced
marker, or a stop intent that does not match, stays `partial` and keeps the
artifacts for inspection. A missing marker has two meanings, because every
start of the unit removes it first: the Worker never came up, or it did and
somebody restarted it since. A record in setup's transaction folder,
`start.json`, tells them apart. Setup writes it before it asks systemd for the
start, and changes it once the Worker listens, before it writes the marker.
Setup takes a service without a marker back only when that record says that the
start was never proven, the unit file, its enable link and the `src` link are
the very ones this run wrote, systemd has loaded the unit file as it is on
disk, no drop-in outside `/usr/lib/systemd/user` and
`/usr/local/lib/systemd/user` shapes it, and nothing
else holds the Worker's port. Setup then names the log to read, and a second
setup can run once the cause is gone. In every other case, such as a Worker
that was restarted after its proven start, setup stops nothing and the result
stays `partial`. A stop that leaves the unit `failed` holds
nothing; setup clears that state and reads the unit again. On systemd 255 a
stop that runs past its timeout ends `failed` with `Result=timeout` until
`systemctl --user reset-failed`, while a crash on start under the Worker's
`Restart=on-failure` reads `activating` and then `inactive` after a stop, never
`failed`. `dgxm down`, a failed start's settlement and the verified update's
stop clear and report that state the same way. A cleanup renames its checked
transaction to `~/.local/state/dgx-monarch/.setup-cleanup-<token>-<number of the host>`
before it removes anything, so a cleanup cut off part way is finished by the
next cleanup of the same setup run. The token belongs to that run: after a
reboot or a killed setup the folder stays. It holds small records and blocks no
later setup; when no setup is running, you can delete it by hand.

When setup cannot prove that a service it started is still only its own, it
leaves the rest on that host. The unit can still be enabled there, and systemd
can start its Worker again. `dgxm uninstall` cannot help after a first setup,
because no config was written. Setup prints the commands for that host, with
the token of the run and the number of the host filled in. On that host, first
finish or stop every render on its Worker, then run them. For a host that got
its own copy of the source they are:

```bash
grep -q '^# dgxm-setup-token=TOKEN ordinal=NUMBER ' ~/.config/systemd/user/dgxm-worker.service && systemctl --user disable --now dgxm-worker.service && rm -- ~/.config/systemd/user/dgxm-worker.service && systemctl --user daemon-reload
[ "$(readlink ~/.local/share/dgx-monarch/src)" = releases/TOKEN-NUMBER/site ] && rm -- ~/.local/share/dgx-monarch/src
```

The first acts only on a unit
with the mark of that run in it, the second only on a link to that run's copy;
on the driver's own host the link names the source folder instead. If
`systemctl --user status dgxm-worker.service` still says `failed`, clear that
with `systemctl --user reset-failed dgxm-worker.service`. Then rerun setup.
The run's folders `~/.local/share/dgx-monarch/releases/TOKEN-NUMBER` and
`~/.local/state/dgx-monarch/setup/TOKEN-NUMBER` block no later setup.

To bring an existing managed source or unit under guided setup, finish or stop
every render on its Worker, stop and inspect that deployment, then use the
verified update where it applies, or
retire or move the managed source yourself before you rerun setup. Setup
automates neither the cleanup nor the migration.

When the Worker and driver share a host, guided setup copies no source. It
verifies the imported `dgx_monarch` tree, publishes an owned managed `src` link to that
tree's source directory (for an editable install, the checkout's `src`), and
binds the new unit to that directory. Remote hosts instead get exact copies in
immutable release slots named for the transaction token, before their owned
`src` links and units are published. Verified update can migrate the
colocated unit to an immutable release slot ([Updating](#updating)).

The plan warns before confirmation whenever setup would change the config
file. Only a change that alters the Gate configuration fingerprint
([DESIGN.md](DESIGN.md) §5.2) changes the Gate capability context: earlier
contextual `PASS` or `INCONCLUSIVE` results then cannot authorize optimized
residency with the new config. A FAIL stays durable and
source-independent only for the same canonical model and configuration context, so an
old-context FAIL does not govern the new configuration fingerprint.

Once mutation has begun, a `KeyboardInterrupt` or `SystemExit` first settles
any owned cleanup setup can prove, records unresolved steps as `unknown`,
attempts the receipt, and then re-raises the original interruption.
Cancellation after the smoke is dispatched neither erases a compensation
already observed nor authorizes a new rollback. A failed publication, or Ctrl-C
while the last receipt is being written, can still leave settled state without
a receipt: keep the private output and inspect config, unit and source state
before you retry. Ctrl-C while a finished setup writes its receipt also undoes
that setup before the command ends. "Operator receipts" below says
when setup must write a receipt and when it may return without one.

Verification distinguishes failure from uncertainty. A doctor result of exactly
`False`, or a typed smoke failure with confirmed smoke cleanup, is
`verification_failed`: setup may compensate its owned services and, after
exact settlement, roll back the config. A critical doctor check that gets no
answer (ssh lost or timed out) while no check fails, a doctor exception or
non-boolean result, a smoke transport exception, malformed or incomplete evidence, or
unconfirmed smoke cleanup is `verification_unknown`: the result is `partial`,
config and Worker service stay in place for inspection, and nothing is
compensated or rolled back. For a doctor check without an answer, setup prints
its name and the `dgxm doctor` command that asks again, and `--json` lists it
under `unanswered`.

#### Locks and config recovery

Worker service changes share one owner-only lifecycle lock per user on each
target host. `up`, `down` and `restart`, service install and removal, package
and pin syncs, guided setup publication and compensation, and the stop and
start legs of updates all take it. It serializes one host-side effect at a
time, not a whole multi-host command, and it cannot exclude a manual
`systemctl`, a signal, or hostile code under the same account. Status, plain
doctor, readiness and planning change nothing. Guided setup also binds remote
rsync to the exact reserved transaction and slot with a separate lock.
Contention, or lock evidence that is unsafe or changed, stops the operation before overlapping changes can occur.

Config changes use a separate owner-only lock for the normalized absolute
config path. Commands refuse if another writer holds it; they do not wait. Guided setup, `dgxm init`, safe doctor repair
and `dgxm uninstall` share it; uninstall holds it across service removal and
any confirmed, checked config unlink. Contention or an unsafe lock refuses
before any config or service change, and setup and repair also attempt a
failure receipt. Setup takes the lock after confirmation and holds it through
the recheck, the config and service effects, verification, the final config
readback, the receipt and any rollback. Its lock file and state directory are
private, opened without following symlinks and owned by the current user, and
every parent directory is checked for safe traversal.

An absent config is published atomically, without overwrite. For an existing
config, setup rechecks the device and inode, mode, digest and bytes just
before replacing it, and both publication and the final success check require
exact readback. Setup records the prepared inode before publication, so an
interruption between the call and its return can still recover the installed
file, and rollback runs only while that inode and digest are still current
under the same lock. Setup retains its private config and lock directories and
the exclusive `0600` backup of a replaced config, named by digest. Rollback
restores the active config and service state without deleting these recovery
artifacts.

This guarantee covers cooperating `dgxm` writers under a trusted account, not
any change under that account. The checks reject the drift they observe, but
Linux has no portable replace-if-inode-still-equals primitive: a manual or
hostile writer under the same account that lands between the final check and
the rename (or the checked unlink) of an existing target can be overwritten or
removed.

### Optional dashboard and Worker services

Install the final safetensors release (>= 0.8.0), not a pre-release. ComfyUI
brings safetensors in, and diffusers 0.38.0, which xFuser pulls in, requires
`safetensors>=0.8.0-rc.0`, which `0.8.0rc0` satisfies; a check of only the
first two version numbers also reads it as 0.8. That pre-release lacks the
pread backend. The `safetensors pread` doctor row looks for the backend
parameter itself and names the fix.

Offer the optional dgxm TUI during the initial setup questions, alongside the
launch-script choice. If accepted, prefer one combined install with the `tui`
extra. Follow the same dry-run and constrained installation procedure above,
using the preserved Torch constraint, changing
`-e "$REPO_DIR"` to
`-e "$REPO_DIR[tui]"` in both commands. If the temporary constraint directory
has already been removed, prepare it again first. Review the dependency plan and
verify torch afterward; do not run an unconstrained extras install. If the
user declines, leave the extra out. Use the chosen ComfyUI environment rather
than creating or overwriting another one.

`dgxm update` installs with `--no-deps`, so it never adds the extra.

### Optional Studio companion

The optional Studio companion (`dgxm-studio`) needs the `studio` extra, which
adds aiohttp and Pillow. Install it with the same dry-run and constrained
installation procedure, using the preserved Torch
constraint, and change `-e "$REPO_DIR"` to `-e "$REPO_DIR[studio]"` in both
commands, or to `-e "$REPO_DIR[tui,studio]"` to add both extras at once.
Review the dependency plan and verify torch afterward; do not run an
unconstrained extras install. Node is needed only to rebuild the frontend,
never to install or run the companion. `dgxm update` installs with
`--no-deps`, so it never adds this extra either.

Then tell Studio once where ComfyUI listens, in the `[studio]` table of
cluster.toml ([CLUSTER.md](CLUSTER.md#studio-optional)), and start it on the
computer that runs ComfyUI with `dgxm studio`, which runs the companion
(`dgxm-studio`) with those settings:

```toml
[studio]
driver = "http://127.0.0.1:8188"
```

```bash
dgxm studio
```

Use the address your ComfyUI listens on; Studio keeps its records for the
first driver address it uses. [STUDIO.md](STUDIO.md#install-and-start) covers
starting the companion, signing in and keeping it running.

### Optional Sol-Attention

Sol is approximate and requires the explicit accuracy waiver before a workflow
can select it. The shipped MiniMax templates use `TORCH_FLASH`; installing Sol
does not change that default or grant the waiver. Doctor reports availability
and prerequisites separately for every configured interpreter.

The optional installer pins Sol 0.5.0 to the documented Sana revision, CUTLASS
DSL 4.7.0 and apache-tvm-ffi 0.1.14.post1. Stop ComfyUI and settle its attached
actors before planning; the command checks for active drivers, actors and GPU
clients and refuses incomplete observations.

```bash
dgxm sol-install
```

Review the per-host package changes, then apply with the token and digest
the plan printed in place of `TOKEN` and `SHA256`:

```bash
dgxm sol-install --apply --plan TOKEN --plan-digest SHA256 --idle-maintenance
```

Planning downloads and builds wheels in private directories on every host but
does not install them. Existing Torch, Triton, TorchMonarch, xFuser, yunchang
and CUDA runtime packages are protected by version and file checks. A required
change to another existing dependency, such as protobuf, refuses until it is
explicitly named with `--allow-change protobuf` in both plan and apply. Review
that new plan before applying it. New dependency conflicts, file collisions,
changed plans and unsafe environments refuse. So does a `sol-attn` of the
pinned version that was installed without `-e` from another commit of its
repository, because pip would keep it: uninstall it with that host's Worker
Python (`python -m pip uninstall sol-attn`) and plan again. A `sol-attn` whose
installation records no commit, such as one installed from a wheel file or from
a local folder without `-e`, is accepted by its version alone. The command
never repairs system headers or cache ownership, restarts services, or rolls
back a partial package change; an incomplete apply needs inspection before
retrying.

Editable installations can expose both installed `.dist-info` and source
`.egg-info` metadata. The installer accepts that pair only when the recorded
editable project and versions match, and uses only the installed metadata for
file ownership. Other duplicate distributions still require inspection.

A protected runtime file may be a symbolic link. The installer checks the
link and its regular-file target before and after installation without gaining
permission to modify either. Directory links and links in distributions
selected for replacement remain unsupported.

After installation, an optional explicit GPU check runs a bounded 4,096-token
BF16 dense control on each configured single-GPU host:

```bash
dgxm sol-smoke --idle-maintenance
```

This verifies kernel execution, finite output and a dense SDPA comparison. It
does not validate approximate attention or a full model render. On each host
it imports dgx-monarch from the source that host's Worker service runs, after
the same ownership check `dgxm up` makes and under the same lifecycle lock, so
it needs no editable install in `cluster.python`; a source that check refuses
stops the smoke there, and so does a lifecycle operation that holds the lock. New actors
must start after dependency changes; keep existing meshes stopped, and follow
[troubleshooting 84](TROUBLESHOOTING.md#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call)
for prerequisites and recycling.

### Worker services

Guided setup or `dgxm install-service` installs the systemd user units. If
lingering is absent, ask the user before enabling it with
`sudo loginctl enable-linger "$USER"`; it lets Worker services survive logout. With the unit in place, lifecycle commands go through systemd and verify its state; without it they fall back to `nohup`. `dgxm install-service` stops the old Worker as a start does and reports the unit active only once its loop owns the configured listener. A unit that runs and is not seen listening within 10 s is a failure; it stays enabled and running, and its last log lines are printed. Plain remote package
syncs write to `~/.local/share/dgx-monarch/src`, which guided setup instead
publishes as an owned link to its release slot.

`dgxm install-service` and `dgxm uninstall` act only on an absent unit, or on
a regular, non-symlink unit whose first line is the dgx-monarch managed-unit
marker or whose bytes match the pre-marker canonical unit for this
configuration. A symlink or any other `dgxm-worker.service` is kept and
refused before any source sync or lifecycle change on that host; uninstall
checks every host first. Install also refuses while a drop-in for the unit
exists in one of the user's own systemd unit directories, the shared
`service.d` included, or in any directory the user manager lists other than the
system's own `/usr/lib/systemd/user` and `/usr/local/lib/systemd/user`, because
a
drop-in can replace `ExecStart`, and while the manager runs the unit from
another file; each refusal names the files it found. `dgxm down` and `dgxm up`
hold a unit to the same ownership proof before they stop or start it; a Worker
run without a unit reads no drop-in, so none stops its start. Install rewrites a
pre-marker unit to the marked form, whose marker allows normal config
migration, and publishes by replacing the unit path, never by writing through
a symlink. A unit that keeps the marker counts as dgxm's own whatever was edited
in it, and install writes over the edit. An edited or older unit without the marker
takes the manual path in [TROUBLESHOOTING #90](TROUBLESHOOTING.md#90-install-service-or-uninstall-refuses-an-existing-worker-unit), which also names
both pre-marker shapes, every drop-in directory the check reads, and why
install refuses a unit that setup or a verified update wrote.

The one exception is a unit that `dgxm setup` or `dgxm update --verify` wrote:
`dgxm uninstall`, guided setup's only teardown, removes it, while
`dgxm install-service` refuses it.
Uninstall leaves setup's `~/.local/share/dgx-monarch/src` link into the release
slot in place, and names it as `left behind:` with the command that removes it,
`rm ~/.local/share/dgx-monarch/src`. Run that on every host that named it
before you rerun either installer: `dgxm setup` refuses an existing
managed source path, and plain sync refuses a release link without its
matching unit. Both source layouts
belong to the SSH target user and never assume the driver's checkout path
exists on a remote host.

Both launch modes, systemd and `nohup`, filter the Worker service's
environment before Monarch is imported. Only runtime identity, locale and path
settings and a short exact list of reviewed GPU and runtime knobs reach actor
launch options; unknown and secret-looking names are dropped without reading
their values. Keep the generated unit's explicit `PYTHONPATH` assignment and
add no broad `PassEnvironment=` rule. Put NCCL, GLOO and UCX tuning in
`cluster.toml`, which validates it and applies it inside each actor; never put
service or cloud credentials in a Worker unit. The unit a verified update
writes goes further and starts the loop through `/usr/bin/env -i`, so nothing a
drop-in sets reaches it. A Worker's six diagnostic switches are set in one
file its user owns instead, on any unit
([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)).

Give a Worker that runs in a container with process numbers of its own a
`~/.local/state/dgx-monarch` of its own too, not the host's. It keeps its record
of the processes it started there, by process number. A `dgxm` sweep or another
Worker on the host that shares the folder finds none of those processes in its
own process table, and removes or replaces the record.

Set the Init node's `mode` to `cluster`, or leave it on `auto`, which picks
cluster mode whenever it finds a cluster.toml.

### Swap on unified-memory hosts

Consider disabling swap on every Spark; `dgxm` does not require it.
Unified memory is the only memory the box has. A load or render near the
limit pages the model's own weights through the 16 GiB `/swap.img` that DGX
OS enables and can freeze the box; with swap off, the same overrun is a clean
OOM kill of one process.
`dgxm doctor` warns while swap is active on the driver or any worker host. To
turn swap off and keep it off across reboots:

```bash
sudo bash -c 'set -euo pipefail
  f=/etc/sysctl.d/99-dgxm-swap.conf
  if [ -L "$f" ]; then echo "Refusing symlink $f" >&2; exit 1; fi
  if [ -e "$f" ]; then
    [ -f "$f" ] && printf "vm.swappiness=10\n" | cmp -s - "$f" \
      || { echo "Refusing unexpected $f" >&2; exit 1; }
  else
    (set -C; printf "vm.swappiness=10\n" > "$f")
  fi' \
  && sudo swapoff -a \
  && sudo sed -i 's|^/swap\.img\([[:space:]]\)|#/swap.img\1|' /etc/fstab \
  && sudo sysctl -q -p /etc/sysctl.d/99-dgxm-swap.conf && swapon --show
```

`swapon --show` prints nothing once swap is off. The script checks or creates
`/etc/sysctl.d/99-dgxm-swap.conf` exclusively before disabling swap or editing
`/etc/fstab`, refusing symlinks, non-regular files and any existing file whose
content differs from `vm.swappiness=10`. The fstab edit comments out only the
line for `/swap.img` itself, so no other setting is touched. To undo, uncomment
only that line, re-enable swap, and remove the sysctl file only when it is a
regular non-symlink file holding exactly `vm.swappiness=10` (including the
legacy `/etc/sysctl.d/99-swap.conf` name written by an earlier version of this
guide):

```bash
sudo sed -i 's|^#/swap\.img\([[:space:]]\)|/swap.img\1|' /etc/fstab \
  && sudo swapon -a \
  && sudo bash -c 'set -euo pipefail
    for f in /etc/sysctl.d/99-dgxm-swap.conf /etc/sysctl.d/99-swap.conf; do
      if [ ! -L "$f" ] && [ -f "$f" ] && printf "vm.swappiness=10\n" | cmp -s - "$f"; then
        rm -- "$f"
      fi
    done'
```

## Updating

Stop ComfyUI first. Both modes refuse while a local driver answers, and also
when the driver probe gets no answer, because a running driver would keep the
old Python modules while restarted workers load the new ones. Start ComfyUI
again afterwards; that restart loads the updated modules, so the node set on
the canvas matches the tree.

### Upgrading from 1.5.0

Stop ComfyUI, run `dgxm update --verify`, and start ComfyUI again. No dependency,
`cluster.toml` key or Worker unit changes. Three things differ afterwards:

1. Every combination runs its first-use Gate again, and a consent that you gave for
   memory is asked for once more, as after any update.
2. The Ideogram 4.6 workflows need ComfyUI 0.48.0 or newer on every host. The rest of this
   release keeps 0.45.0 as its minimum.
3. On four Sparks `auto` takes `uly4` in place of `uly2+ring2` for more renders, so one
   that ran there gives another picture for the same seed: now the picture of one GPU
   ([MODELS](MODELS.md#checking-the-four-spark-uly4-fold)). One and two Sparks keep
   their layouts.

### Upgrading from 1.4.0

Read this before the first update from 1.4.0, in this order. An install on
1.3.0 or older follows the sections below as well.

1. The first update from 1.4.0 runs the 1.4.0 updater, the `dgxm` installed
   now, so its release-slot refusal, dependency checks, ownership check and
   process scan govern that update; what this release changes in the verified
   update applies from the next one. Before you start it, install
   `nvidia-ml-py` into the driver's Python, `"$COMFY_PYTHON" -m pip install nvidia-ml-py`,
   and the same into the Python cluster.toml names on every Worker host; it is
   pure Python and needs nothing else. A torchmonarch pin of 0.8.0 or newer
   requires it, neither update mode installs it, and until every Python holds
   it an update to such a pin stops before any change. With `--verify` the
   1.4.0 updater names only the first Python that lacks it, so install it on
   every one before you start; this release's updater names each. If the
   1.4.0 updater stops with "foreign distribution inventory is ambiguous",
   reinstall the package it names as
   [TROUBLESHOOTING #155](TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)
   says, or run this release's updater from a checkout of this release with
   [the recovery procedure](TROUBLESHOOTING.md#recover-an-installation-with-an-older-verifier).

   With three or more hosts, check that each one answers ssh at once. The 1.4.0
   updater starts the Workers one host after another under one limit of 180 s
   for all of them. Two hosts that stop answering at that point can use it up,
   the Workers after them are then not started, and the update ends with
   `start_unknown`
   ([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).

   Three things can keep the 1.4.0 updater from putting 1.4.0 back and starting
   it again when the new release fails its start or a check:

   - The loss of its terminal. Run `dgxm update --verify` inside `tmux`, or keep
     its terminal and SSH session open until it ends.
   - A change to your files. Until the update has ended, do not save
     cluster.toml and put no file into the driver's checkout. Such a change can
     end the update with every Worker stopped, on the new release or on 1.4.0.
   - On a machine that several accounts use, another account's Worker on the
     address of yours. Look for one on every host before you start:

     ```bash
     ps -eo user:32,pid,args | grep '[w]orker_loop --address'
     ```

     Run it a few times, because a Worker that cannot get its address ends and
     starts again every few seconds. If a line shows another account and this
     host's `address` from cluster.toml, finish or stop every render on that
     Worker, then run `systemctl --user disable --now dgxm-worker.service` as
     that account.

   That updater also ends without a sentence that says where each host stands
   ([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)
   reads it from the receipt).

   Read your cluster.toml with this release's rules before you start it. These
   entries passed 1.4.0 and are refused now:

   - one ssh name or one fabric IP in two `[[hosts]]` entries;
   - with two or more hosts, a loopback address, such as 127.0.0.1, as a host's
     `address`, `client_bind` or `nccl_master_addr` (a file whose every host is on
     loopback passes);
   - in a `[fabric.<name>]` table, a key with `LIB`, `DEST`, `DIR` or `COMMAND`
     among the words of its name, such as `NCCL_IBVERBS_LIB` or `UCX_CONFIG_DIR`
     (`NCCL_GIN_GDAKI_MAX_DEST_RD_ATOMIC` alone still passes), and a number that is
     `inf` or `nan`;
   - an `ssh_key` below `~name` where this machine has no account of that name;
   - an `ssh_user` other than your own account on the entry of the machine you run
     `dgxm` on. 1.4.0 ran that host's commands as you and did not read the entry;
     this release's `dgxm up`, `dgxm restart` and other Worker commands refuse it.

   The verified update of 1.4.0 refuses the first and the last of these itself,
   while it prepares and with nothing changed. It prints `verified update could not
   prove a supported Worker installation` and names no entry. It
   does not apply the other rules. With such an entry a `dgxm update --verify`
   would stop every Worker, meet the refusal when the new Workers are to start, and
   put 1.4.0 back with `start_failed`, without printing which entry it was; with a
   refused `ssh_key` it would end with `start_unknown` and leave every Worker
   stopped. With any of these entries a plain `dgxm update` would stop at its
   restart, with the checkout and the packages already moved.
   This check changes nothing in your installation. It prints `accepted`,
   or a last line that names the entry; correct each one and run it again:

   ```bash
   REPO_DIR=/absolute/path/to/the/installed/dgx-monarch
   CONFIG_PATH=/absolute/path/to/cluster.toml
   CHECK_DIR="$(mktemp -d)"
   git clone --depth 1 --branch v1.5.1 "$(git -C "$REPO_DIR" remote get-url origin)" "$CHECK_DIR"
   PYTHONPATH="$CHECK_DIR/src" "$COMFY_PYTHON" -B -c 'import sys; from dgx_monarch.cli.lifecycle_host import local_other_account as other; from dgx_monarch.config import load_cluster_config as load; print(other(load(sys.argv[1])) or "accepted")' "$CONFIG_PATH"
   ```

   Three more checks before you start it. On the driver, while nothing else
   uses the GPU, run `dgxm doctor`: its `sageattention` row must not fail. Then
   run `"$COMFY_PYTHON" -c 'import sageattention'`. No output is fine, and so
   is `No module named 'sageattention'`. Any other error means the installed
   build cannot load on this torch, and the 1.4.0 doctor does not always say
   so: it reads a build that stops with an ImportError, such as an undefined
   symbol, as `not installed`. If either check fails, rebuild the package, or
   uninstall it, first, because this release's doctor fails on such a build.
   `dgxm update --verify` would then stop the new Workers, restore 1.4.0 and
   name the cause only as `doctor diagnostics: other fail (1)`, and a plain
   `dgxm update` would install this release and exit 1 at its doctor
   ([TROUBLESHOOTING #89](TROUBLESHOOTING.md#89-doctors-sageattention-row-fails-its-kernel-probe-or-counts-fallbacks)).

   On each Worker host that has a Worker unit, run `systemctl --user cat
   dgxm-worker.service`. After the unit it lists every drop-in that changes it.
   Move away each one that is not under `/usr/lib/systemd/user` or
   `/usr/local/lib/systemd/user`. Then look into the folders
   `dgxm-worker.service.d`, `dgxm-.service.d` and `service.d` under each of
   `~/.config/systemd/user`, `~/.local/share/systemd/user` and
   `$XDG_RUNTIME_DIR/systemd/user`, and move every file out of them: systemd
   reads only names that end in `.conf`, so `cat` does not show a renamed or
   backup copy, but it is refused too. This release's `dgxm up` and `dgxm
   restart` refuse to start a unit while any of these files is there, where
   1.4.0 started it on a plain source directory. A plain `dgxm update` would
   stop there with the checkout, the driver's package and the torchmonarch pin
   on every host already moved, and the Workers still on the old loop. If yours
   stopped there, remove the files the refusal names, finish or stop every other
   render on these Workers, then run `dgxm restart`
   ([TROUBLESHOOTING #90](TROUBLESHOOTING.md#90-install-service-or-uninstall-refuses-an-existing-worker-unit)).
   A diagnostic switch that a drop-in or an edit of the unit set goes into
   `worker.env` (item 22).
   On a plain source directory this release's `dgxm up`, `dgxm restart` and `dgxm
   down` also refuse a `dgxm-worker.service` that dgxm did not write, an old one
   without the first line `# dgxm-managed-unit-v1` that was edited, a masked one,
   and one that the user manager runs from another file than
   `~/.config/systemd/user/dgxm-worker.service`; 1.4.0 checked none of these. The
   same entry says what to do for each, so put the unit right before the update.
   An edited unit that still begins with that line is not refused by these three:
   your edit runs on until the next `dgxm install-service` writes the whole file
   anew. A verified update refuses it with no Worker stopped: 1.4.0 prints `worker
   hosts do not exactly match the current driver release`, and 1.5.0 and later put the
   code `prior_worker_drift` in front. The one exception is a unit in which only a
   policy value in the `ExecStart` line was changed, which it writes anew
   ([TROUBLESHOOTING #113](TROUBLESHOOTING.md#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)).
   To take the edit out, finish or stop every render on these Workers, then
   run `dgxm install-service`.

   On every Worker host other than the driver, run `echo ~; readlink -f ~`. If
   it prints two different paths, the home lies below a symlink, such as
   `/home` on another disk, and the 1.4.0 updater cannot confirm the new
   release there: it ends with `doctor_unknown`, every Worker stopped and
   nothing restored. Do not run it there; run this release's updater with the
   same recovery procedure instead. If it already ended that way, use the
   `doctor_unknown` case of [TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update).
   In step 6 of its repair, run the recovery procedure in place of `dgxm update
   --verify`.
2. If your Workers run from release slots, update only with
   `dgxm update --verify`, as [Upgrading from 1.2.0](#upgrading-from-120)
   describes
   ([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
3. This release moves the torchmonarch pin from 0.7.0 to 0.8.0, which
   requires two packages 0.7.0 did not: `nvidia-ml-py`, which item 1 installs
   before the update, and `psutil`, which ComfyUI's own requirements already
   bring. Gate protocol 14 does not change. Its xFuser requirement admits the
   patched build 1.4.0 installed as well as stock 0.8.0, so the update keeps
   the xFuser you have; stock 0.8.0 goes in after it (item 30). A saved Gate
   grant also names the package version, so the 1.4.0 grants go stale and each
   model, residency and LoRA combination runs its first-use Gate again, once
   ([TROUBLESHOOTING #114](TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)).
4. This release needs ComfyUI 0.45.0 or newer on the driver and on every
   Worker, at the same commit on each. Neither update mode moves ComfyUI, so
   update it your own way on every host, then restart ComfyUI: its next load or
   render starts new Workers, which load the new code too. A reset of the
   attached mesh alone renews only the Workers, and the next load or render
   then refuses ([TROUBLESHOOTING #8](TROUBLESHOOTING.md#8-version-skew-between-hosts)).
   On an older ComfyUI the node pack still imports, but
   a MiniMax H3 file with a stacked output head refuses under sequence
   parallelism
   ([TROUBLESHOOTING #147](TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).
   A Gate PASS names the ComfyUI commit, so after any ComfyUI update each
   combination runs its first-use Gate again
   ([TROUBLESHOOTING #114](TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)),
   and a sweep reference rendered on the old commit reads as rendered on
   another build ([SWEEP](SWEEP.md#5-reading-results)). Fleet KSampler takes
   its residency grant from that PASS and cannot run the Gate itself, so
   until one single-model DGX Monarch KSampler render on a topology resolving
   without FSDP passes the Gate on the new commit, a Fleet job runs with
   `slab_weights` and `lora_low_rss` off, or refuses under comfy-managed
   residency. A capacity-rescue consent for a render without a LoRA does not
   ask again: its key holds no ComfyUI commit, and each render stamps the
   commit it runs on, which a Worker refuses only when its own commit differs
   from the driver's. Two kinds of 1.4.0 consent no longer count, because their
   keys now name more, so a render that needs one asks once more: a Sol-Attn
   waiver, whose key now names the exact kernels with their parameters, and any
   consent given for a render with a LoRA, whose key now names each LoRA file.
   Answer them before you leave a queue alone. The old Sol-Attn waiver is gone
   from the panel's list; an old consent for a LoRA render stays listed until
   you revoke it, and it covers nothing.
   ComfyUI's `--max-concurrent-workflows` stays at 1 by default, and there
   nothing changes. Above 1 a second prompt can run while the first waits on an
   async node, such as an API node. What the UNET Loader priced for a prompt
   then no longer counts once another has run beside it: each MiniMax H3 guide or
   reference video encode and each stock loader node the pack prices is checked
   against the memory free at that moment, and, with the Init node's topology at
   `auto`, the sampler prices the graph again. With any other topology only the
   checks at render time run again. So a prompt that renders alone can be refused
   beside another, and a memory reading in the log counts what both prompts hold.
   Keep it at 1 for a render that nearly fills the box: a VAE decode after the
   sampler is never refused, and it gets only the room the other prompt left.
5. INT8 ConvRot linears now run a Triton GEMM kernel by default, in the
   ComfyUI process and in every actor, with the same output as
   comfy-kitchen's CUTLASS kernel. Triton builds a launcher against the
   Python headers, so check for them on the driver and on every Worker host,
   as [Install the node pack](#install-the-node-pack) shows. It runs with
   comfy-kitchen 0.2.40, 0.2.41, 0.2.44 and 0.2.45 only. ComfyUI 0.47
   and 0.48 install 0.2.42 and 0.2.43, where a process runs CUTLASS and logs a
   WARNING.
   Where the headers are missing, install the system package for the
   interpreter's version, `python3.12-dev` on Ubuntu 24.04. Without them a
   process runs CUTLASS and logs one WARNING, and the new `INT8 GEMM` rows of
   `dgxm doctor` warn. To keep CUTLASS, set `int8_gemm = "cutlass"` in
   `[worker_args]` and start ComfyUI with `DGXM_INT8_GEMM=cutlass`
   ([TROUBLESHOOTING #138](TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
6. `[worker_args]` takes three new keys, `int8_gemm`, `fp8_matrix_mult` and
   `worker_vae_decode`. A 1.4.0 checkout refuses a cluster.toml that holds
   any of them, so add them only after the driver and every checkout that
   reads the file run this release. Writing `int8_gemm` or `fp8_matrix_mult`,
   with any value, changes every render's capability context and re-proves
   every PASS; `worker_vae_decode` reaches only the driver and re-proves none
   ([CLUSTER](CLUSTER.md#worker_args-optional)).
7. On GB10, leave `fp8_matrix_mult` out or at `"auto"`. `"on"` sends plain
   FP8 checkpoints in the actors down ComfyUI's FP8 matmul path, which
   renders them as noise there, as `--fast fp8_matrix_mult` does in the
   driver. Every model build now logs one `FP8 compute:` line that names the
   path ComfyUI picked
   ([TROUBLESHOOTING #141](TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)).
8. Worker-assisted VAE decode is off by default. With `worker_vae_decode =
   "auto"` ComfyUI's VAE Decode (Tiled) node splits a video decode over the
   Workers, byte-identical to the one-host tiled decode. Plain VAE Decode
   splits on MiniMax H3 alone; on every other family it stays on the driver. A
   decode too small to get faster stays on the driver, as do
   LTX 2.3 and LTX 2.5's convolutional VAE. A decode splits on Python 3.11,
   3.12, 3.13 and 3.14 only; on another version it stays on the driver. Wan
   2.1, Wan 2.2 TI2V 5B, HunyuanVideo 1.0, HunyuanVideo 1.5, LTX 2.5 and
   MiniMax H3 (which this release does not split
   under `--use-sage-attention`) passed the hardware compare on development
   builds from 2026-10-31 to 2026-12-08. The split of this release passed it on
   2026-12-27 for Wan 2.2 TI2V 5B, MiniMax H3, LTX 2.5 and HunyuanVideo 1.5.
   For the decode a Worker takes over the driver's float32 matmul precision; how torch keeps that
   setting was measured on 2.12.0 and 2.15.0, not on 2.13 and 2.14
   ([MODELS](MODELS.md#worker-assisted-vae-decode),
   [TROUBLESHOOTING #140](TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
9. The MiniMax H3 activation preflight charges each rank an 11.0 GiB floor
   and 129,024 bytes per row on the rank, in place of 1,032,192 bytes per row
   with no floor. Long clips now fit where 1.4.0 refused them, such as the
   15 second clip, 362 frames at 1344x768, on one Spark, while every render
   pays the floor, so a short one is charged more than on 1.4.0. Before a
   render-site capacity check refuses, the driver unloads the models ComfyUI
   holds on its host, then asks the actors to release their allocator caches,
   and checks again; `DGXM_DISABLE_DRIVER_UNLOAD=1` turns both steps off. Once
   those checks pass, the driver also prices a model load still to come at
   the Workers' own price, and where the Worker on its box would stop the
   load, it frees the same way first, so a first use whose text models were
   staged before the model's load no longer fails for room the driver held;
   the same switch turns that off, and it adds no refusal
   ([TROUBLESHOOTING #93](TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
   The identity gate runs the same checks before its proof render, and a request
   that cannot fit the slab path records one INCONCLUSIVE capacity row and
   renders on stock residency
   ([TROUBLESHOOTING #56](TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
10. A capacity-rescue consent now keeps slab residency when stock residency
    cannot load the checkpoint. The gate records INCONCLUSIVE with
    `cross_mode=CAPACITY` and the render proceeds under slab, where 1.4.0
    switched slab off and refused under stock. `DGXM_ALLOW_SLAB_RESCUE=1`,
    `DGXM_AUTO_RESCUE=1` and the panel's Auto-allow toggle give the same
    consent as a click on the card
    ([TROUBLESHOOTING #5](TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc),
    [#53](TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
11. The driver's deadline for a render's sample call grows with the work for
    MiniMax H3 and Wan SCAIL, SCAIL-2 and Animate 2, up to six hours.
    `DGXM_SAMPLE_TIMEOUT` stays the floor, 3600 s unless set, and wins over
    that cap. Fleet KSampler jobs now follow the same rule; 1.4.0 gave them 900
    s or 120 s a step, whatever the setting. A floor you raised on 1.4.0 for
    long clips still applies to every render, so a hung render holds the queue
    that long; drop it once the new deadline covers your clips. Above 180 steps
    the cap gives those families less time than 1.4.0 did, so raise the floor
    for such a render ([TROUBLESHOOTING #139](TROUBLESHOOTING.md#139-a-long-render-fails-with-timeouterror-when-the-sample-deadline-passes)).
12. `compile_dit` no longer forces stock residency on the families it leaves
    eager, such as Qwen-Image, Qwen Image 2.1, LTX and Ideogram4, so their
    slab residency stays available. Worker services keep torch inductor's
    compile cache in `~/.cache/dgx-monarch/inductor`, so a reboot no longer
    repeats the autotune; `TORCHINDUCTOR_CACHE_DIR` places it elsewhere
    ([TROUBLESHOOTING #14](TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).
    The Init node's `sync_ulysses` input has no effect on xfuser 0.7.0 or
    0.8.0, though changing it still reruns setup and the identity gate
    ([Adapters](ADAPTERS.md#what-an-adapter-provides)). The Ideogram 4
    template now leaves it on, as every other shipped template does, so the
    first Ideogram 4 render after the update runs its identity gate once
    more. A workflow saved from the older template keeps the setting off;
    turn it on in its Init node to match
    ([MODELS](MODELS.md#model-ideogram4)).
13. A Gate PASS now names the torch, CUDA and xFuser build it was proven
    under. Neither update mode replaces torch or xFuser. Do not move to torch
    2.16, on which this release does not run ([above](#torch-2-16)), and keep the driver
    and every Worker on one build: a pair on two builds refuses a risky render
    until they match, and a torch or xFuser change proves each gated
    combination again on first use
    ([TROUBLESHOOTING #8](TROUBLESHOOTING.md#8-version-skew-between-hosts)).
    Update every Worker to this release before the first render, too: a
    fleet whose Workers run two builds of dgx-monarch, such as one still on
    1.4.0 beside one on this release, refuses before its first load or
    render, naming each Worker's build. Update each box, restart its Worker
    and reset the attached mesh
    ([DESIGN](DESIGN.md#55-model-store-reuse--lora-hot-swap)). A ComfyUI on
    another build than its Workers gets a warning and no refusal
    ([TROUBLESHOOTING #8](TROUBLESHOOTING.md#8-version-skew-between-hosts)).
    The Gate's ledger, `dgxm_gate_ledger.jsonl` in ComfyUI's output folder,
    may no longer be a link itself. If yours is one, move the file it leads to
    into its place. An output folder that is a link still works
    ([TROUBLESHOOTING #5](TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).
    The Worker loop and `scripts/comfy-driver.sh` now set
    `MIMALLOC_PURGE_DELAY=0`, so a process on torch 2.15 gives freed host
    memory back at once. The driver script also sets
    `MIMALLOC_PURGE_DECOMMITS=0`, because the first setting alone slows a VAE
    decode on one GPU. A driver you start by hand or from your own unit needs
    both variables
    ([TROUBLESHOOTING #146](TROUBLESHOOTING.md#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short)).
14. On a DGX Spark the driver's ComfyUI now reads free memory as MemAvailable
    less a 7.6 GiB floor, where it read the device figure that follows
    MemFree, and it encodes a batch of images one image a VAE call. Every
    conditioning of several images changes once against 1.4.0, and a stock
    render recorded with little MemFree can change once, since its batches
    no longer split. With DynamicVRAM off (`--disable-dynamic-vram`,
    `--highvram`, `--gpu-only` or `--novram`), ComfyUI's own loader follows
    the new reading too, so a model that streamed may now load whole and
    fewer models are unloaded. Before a VAE decode that ComfyUI prices above its free
    memory, the driver frees the decode's price from the text encoders it
    holds and asks the Workers for the device memory they hold idle, and its
    line says whether they released it; an encoder that gave up memory loads
    it again when a prompt's text next changes. Each has a switch on the driver:
    `DGXM_DISABLE_DRIVER_UMA_MEMORY=1`, `DGXM_DISABLE_VAE_ENCODE_ITEM=1` and
    `DGXM_DISABLE_VAE_DECODE_RELIEF=1`. The new `driver memory reading` row
    of `dgxm doctor` says which reading the running driver has
    ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
15. On a DGX Spark a Worker that finds less than 16 GiB free while 21 GiB or
    more is available makes room for its CUDA context before it creates one,
    and logs one line. `DGXM_DISABLE_CONTEXT_ROOM=1` in the Worker's
    `worker.env` (step 22), then a recycle, turns that off, for diagnosis. A Worker that still cannot make
    its context refuses in plain words, `this Worker could not start on its
    GPU`, where it showed a traceback; on a pair the words name the machine,
    the head or the sibling, and show after about ten minutes, once the other
    machine stops waiting for it
    ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
16. With `lora_low_rss` off, a LoRA stack's load is now priced with its
    classic bake, by the checkpoint's format, so a load the earlier price
    admitted can refuse with the new figure. Where the classic bake does not
    fit and a bake in place would, the Worker bakes in place, but only when
    the identity gate holds a PASS for that combination's in-place bake.
    Render the combination once with `lora_low_rss` on to record that PASS.
    The Init node's default is `auto`, which a Worker on a DGX Spark reads
    as on, and that default is priced as before
    ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
17. A load that replaces a stock model in its own slot now counts the copy
    the Worker drops first, at the loader and at the render-site checks, so
    a change of model in one session meets the Old model in the way card
    less often. On unified memory that drop copies nothing to the host.
    `DGXM_DISABLE_SWAP_CREDIT=1` on the driver turns the count off, and
    `DGXM_DISABLE_COPY_FREE_DROP=1` in the Worker's `worker.env`, set the
    same way, turns the copy-free drop off
    ([TROUBLESHOOTING #53](TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
18. Two things that need ComfyUI 0.45.0 or newer run on the Workers.
    MiniMax-H3-Image is a new family on its own sharded adapter, with a text
    to image template and an edit template: `auto` takes uly2 for it, and
    cfg2, dp2, a padded ring and a batch above one refuse. Both templates
    wire ComfyUI's prompt expander behind a switch that ships off, and a
    graph that turns it on with an empty task prompt, or with one that lacks
    the `{input text}` marker, refuses before the model loads
    ([MODELS](MODELS.md#model-minimax-h3-image),
    [TROUBLESHOOTING #153](TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt)).
    UltraTex, the FLUX.2 Klein 9B LoRAs that paint a mesh texture, runs on
    one GPU, uly2 and uly2+fsdp, and refuses on cfg2, dp2, ring and any wider
    mesh
    ([TROUBLESHOOTING #148](TROUBLESHOOTING.md#148-a-render-with-ultratex-conditioning-refuses-on-cfg2-dp2-ring-or-a-wider-mesh)).
19. Some renders now take another path than on 1.4.0. Each case in this list
    can give another picture once for the same seed. Step 14 adds the
    conditionings of several images, and step 26 MiniMax H3 on four Sparks.
    - **Any render with a LoRA**, on any topology and in local mode, because
      the Workers now compute the weights stock ComfyUI computes
      ([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
    - **Anima renders**, on any topology and in local mode, because the
      Workers now prepare the text as stock ComfyUI does
      ([TROUBLESHOOTING #151](TROUBLESHOOTING.md#151-an-anima-render-on-the-workers-differs-from-stock-comfyui)).
    - **`auto` takes another layout.** Anima renders on `uly2` at every size,
      where it took cfg2 below 1.2 MP on BF16. A prompt and a negative that encode to the same number of text rows take
      Ulysses on Boogu FP8 below 1.2 MP, on Chroma below 1.64 MP, on Krea 2
      BF16 from 1.2 to 2.36 MP and on Qwen-Image FP8 from 1.2 to 1.77 MP.
      There a pair takes Ulysses at any length if a side has several prompts,
      or if a side carries a ControlNet, an area, a mask set on the
      conditioning, a hook, a CLIP hook schedule that changes during the
      render or a timestep range other than 0 to 1, because cfg2 was measured
      there on plain pairs only.
      Plain pairs of different length keep cfg2, and so does every pair on an
      MXFP8 or NVFP4 file and on a full-precision file loaded as fp8. Chroma
      FP8 from 1.2 to 1.64 MP keeps cfg2 for every pair too, as on 1.4.0,
      since Ulysses there runs SAGE, which does not read bytes equal to one GPU
      ([VALIDATION](VALIDATION.md#campaign-k-equal-pairs)). On these files too, a
      list of prompts that cfg2 might refuse takes Ulysses, without SAGE, such
      as a list on a Kroma FP8 file from 1.2 to 2.36 MP. So does one prompt
      with one negative where a ControlNet, a hook, an area or a mask on one
      side only, a default conditioning, or gligen boxes could make cfg2 refuse
      ([TROUBLESHOOTING #97](TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)).
      Radiance takes Ulysses for every pair on a full-precision file loaded
      without a cast, on an INT8 file, and on an FP8 file below 1.2 MP, so its
      template moves from cfg2 to Ulysses. On its other files, below 1.64 MP, a
      plain pair of different length takes Ulysses, and one of equal length
      keeps cfg2.
      On four Sparks with an odd batch, such as one picture, cfg2 would leave
      two Sparks without work. `auto` still refuses a plain pair of different
      length there if it takes cfg2 on two Sparks. The other pairs named here
      take `uly2+ring2` or `uly4` in place of the refusal of 1.4.0, unless
      Ulysses refuses what they carry. From 1.2 MP they run SAGE on Chroma,
      Radiance and Krea 2 files that are FP8, MXFP8, NVFP4 or loaded as fp8,
      unless cfg2 might refuse the pair
      ([MODELS](MODELS.md#checking-the-four-spark-uly4-fold)).
      On four Sparks an odd batch whose rows pad takes `uly4` in place of
      `uly2+ring2`, so a render that ran there changes: on Qwen-Image,
      Ernie-Image, CogVideoX, Wan, Anima and Kandinsky 5, where 1.4.0 attended
      the padding without a word, and on the other families under the padded
      ring's waiver
      ([TROUBLESHOOTING #21](TROUBLESHOOTING.md#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid)).
    - **Small renders under sequence parallelism, and LTX at any size.** Flux
      1, Flux 2, Chroma, Radiance, LongCat, Qwen Image 2.1 and LTX run
      comfy-kitchen's fused AdaLN, and LTX's gate projection, at the row count
      one GPU uses, because those calls pick their kernel by row count, the
      AdaLN with comfy-kitchen 0.2.41 or older, which ComfyUI requires up to
      0.46.0. Small means up to about 720 square on two Sparks, and up to 1024 on four
      ([VALIDATION](VALIDATION.md#fused-adaln-switch-other-families)).
    - **Padded rows on Ulysses** no longer take part in attention. That
      changes a Wan 2.1, Wan 2.2, SCAIL, SCAIL-2, WanDancer, Anima or Kandinsky
      5 render whose rows do not divide across the ranks. Every CogVideoX
      render on Ulysses changes, padded or not, because its attention now also
      takes its keys in stock's order. Ideogram 4 changes where the prompt's mask pads text
      rows, because Ulysses now keeps that mask. It was dropped with a warning
      before.
    - **cfg2 where the prompt and the negative encode to different text
      rows.** On HunyuanImage 2.1, HunyuanVideo 1.5, Flux 1, Flux 2 and
      LongCat-Image the Worker no longer pads the shorter text, and on Lens
      the shorter text now runs at its own rows. Chroma, Qwen-Image and
      Mage-Flow change where such a pair carries a ControlNet. Krea 2,
      Qwen-Image, Mage-Flow, Z-Image and Kandinsky 5 change where the negative
      is zeroed and shorter than the prompt, such as a Conditioning Zero Out
      of an empty prompt.
    - **An NVFP4 file with no static input scale**, in these cases:
      - where the ranks share an activation scale and a stream is padded: the
        padding no longer counts in the scale, as on Mage-Flow in 1.4.0;
      - on cfg2, for Krea 2, Qwen-Image, Mage-Flow or Lens, where several
        combined prompts of different length meet a negative of the same
        lengths, such as their Conditioning Zero Out copy;
      - on cfg2, for these four, Z-Image or Kandinsky 5, where one text of the
        pair is twice, three or four times as long as the other, or 3 to 2 or
        4 to 3, where the texts that run change length between timestep
        ranges, and where as many negatives of other lengths meet several
        combined prompts;
      - on a sequence-parallel topology with more than 8,192 rows in total,
        for Kandinsky 5, and on ComfyUI 0.48.0 and later for MiniMax H3;
      - on `uly2` with UltraTex token masks, on ComfyUI 0.47.0 and later, for
        a FLUX file with more than 16,384 kept image and text rows together.
        Any other FLUX file with those masks can change there too, on `uly2`
        or `uly2+fsdp`, because ComfyUI normalizes and rotates q and k in one
        kernel.
    - **Data parallelism** (`dp2`, `dp2+fsdp`, or `single` on more than one
      Spark): a batch rendered with a sampler that adds noise while it runs,
      such as `euler_ancestral`, an SDE sampler or `lcm`, and the other cases
      that
      [TROUBLESHOOTING #159](TROUBLESHOOTING.md#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)
      lists.
    - **Files with `w3a8_int8` or `w5a8_int8` layers**, which ComfyUI 0.47.0
      and later load: the Workers now give stock's values.
    - **Two templates.** Wan FlowRVS runs its checkpoint in BF16 where
      ComfyUI's default picked FP16; set `weight_dtype` to `bf16` in a
      workflow saved from the older template to match. Its default prompt
      changed too. WanDancer adds the frame-rate phrase to its global prompt
      and gives CLIP Vision the whole picture, as ComfyUI's own graph does.
    - **Six corrected faults.** On 1.4.0 these differed from one GPU, or from
      the first render ([changelog](../CHANGELOG.md)):
      - the norms of the Wan models, with Wan 2.2 TI2V 5B, WanDancer, SCAIL and
        Wan-Animate 2, where sequence parallelism splits a stream that reaches
        16,777,216 values (batch x tokens x width) whole and not in parts, such
        as TI2V 5B at 1280x704 and 41 frames on two Sparks;
      - the norms of HunyuanImage 2.1 and HunyuanVideo 1.5 at small sizes on
        ComfyUI 0.45.0 and 0.46.0, by the source and not by a render;
      - a later ring render of a seed in one ComfyUI
        ([TROUBLESHOOTING #161](TROUBLESHOOTING.md#161-a-later-ring2-render-of-a-seed-differs-slightly-from-the-first-one));
      - a tiled decode that two Sparks share, and upscaled reference latents,
        which lost their memory order on the way to a Worker, both by the source
        and not by a render;
      - the second stage of a split schedule in Sampler Custom, which began
        without noise;
      - two models on `cfg2`, as in Ideogram 4, where an area is set on the
        negative alone, or where the negative carries a hook LoRA, which has no
        effect in ComfyUI and reached the second model here; both by the source
        and not by a render.
    - **Ideogram 4 on ComfyUI 0.48.0 or later** does not match a render made
      on an older ComfyUI, stock or sharded, because ComfyUI changed a text
      encoder layer the model reads.

    Three more paths changed. In a world of one GPU a checkpoint's own
    attention pins run as stock ComfyUI runs them, with no Sol-Attn waiver
    card
    ([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
    A forced `family_adapter` binds a model only where its adapter would take
    it under `auto`
    ([TROUBLESHOOTING #154](TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)).
    Sampler Custom renders and dual-model renders run the first-use identity
    gate, so the first render of a new combination on the six LTX graphs, on
    p-h3-image and on Ideogram 4 runs its check first
    ([TROUBLESHOOTING #61](TROUBLESHOOTING.md#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).
20. The pack now ships the demo images, clips and music its templates name,
    in `example_workflows/input`. At start it copies each one ComfyUI's
    input folder lacks and never replaces a file, link or folder already
    there; `DGXM_DEMO_INPUTS=off` skips the copy
    ([Install the node pack](#install-the-node-pack)).
21. `dgxm doctor`'s Worker service row reads unobserved, not FAIL, when a
    host answered but could not tell whether the loop runs or listens. Doctor
    then exits 75, and `dgxm update --verify` keeps the new release instead
    of restoring the old one
    ([TROUBLESHOOTING #1](TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)).
    `dgxm setup`'s cleanup of a reserved release slot refuses, and keeps the
    slot, when its site holds anything beside the package. From this release
    a verified update accepts the bytecode entries pip records under
    `PYTHONPYCACHEPREFIX`. Every package-ownership refusal names its cause,
    on the driver and per Worker host, and four also say what clears it: an
    entry outside site-packages, a malformed RECORD, a package installed
    twice and a missing shared file; the others ask you to inspect that
    package. A Worker host whose release differs is named on a line of its
    own even when no package check refused
    ([TROUBLESHOOTING #155](TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).
    The attach refuses, before it dials, a Worker loop on a torchmonarch other
    than the one the driver loaded, and doctor's `listener generation` row
    shows the torchmonarch each running loop imported. The driver keeps the
    version it loaded, so after the pin is installed under a running ComfyUI,
    restart ComfyUI
    ([TROUBLESHOOTING #8](TROUBLESHOOTING.md#8-version-skew-between-hosts)).
22. A Worker's six diagnostic switches, `DGXM_DISABLE_CONTEXT_ROOM`,
    `DGXM_DISABLE_COPY_FREE_DROP` and `DGXM_DISABLE_BACKUP_FREE` among them,
    are set in `~/.config/dgx-monarch/worker.env` on that Worker's box, as
    `NAME=value` lines, then a recycle. The unit a verified update writes
    clears every variable a drop-in sets, so a drop-in never reached such a
    Worker. The file must belong to the Worker's user and be writable by no
    one else, and the Worker logs `Worker switches set on this box: ...` at
    each start
    ([CLUSTER](CLUSTER.md#setting-a-worker-side-variable)).
23. With `lora_low_rss` off, as the five Wan-Animate 2 templates ship it (three
    of them with a LoRA), a Worker that loads a model whole under a classic
    LoRA bake frees ComfyUI's
    weight backup before the first step where the load leaves less room than
    the sampler is estimated to need, and logs a line that starts
    `LoRA bake: ComfyUI loaded this model whole`; the next LoRA change on
    that model reloads it from disk. On a pair the ranks decide together, and
    the room a rank needs now counts the shared memory a fresh Worker maps in
    its first forward, about 2.7 GiB. On a Spark short enough to free, the
    first step can take longer, on a pair up to 96 s longer on 2026-11-13, with
    the same latent.
    Where a rank is still short after the free, the render refuses before its
    first step with `pair_backup_room`, naming the short rank's box; clear the
    Sparks and queue again, shorten the clip, or free memory on that box.
    `DGXM_DISABLE_BACKUP_FREE=1` in the Worker's `worker.env` turns the step
    off
    ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
24. The loader charges a MiniMax H3 still guide and the render activations
    as alternatives, the larger of the two, where the guide's file proves it
    a still and the guide encodes before every sampler; a clip still pays
    both
    ([TROUBLESHOOTING #82](TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)).
    It now charges a reference video's 40 GiB encode on a first queue where
    ComfyUI holds models, and Load LTXV Audio Text Encoder for its text
    encoder and the checkpoint's text projection where it charged the whole
    checkpoint
    ([DESIGN](DESIGN.md#the-residency-ladder)).
    LTX is charged 6.75 GiB more on each Spark where Sparks share a render, so
    a long or large clip that 1.4.0 admitted can refuse. By that price, two
    Sparks with 110 GiB free take up to 241 frames of a silent 3840x2176 text
    to video clip, where it was 281, and 113 at a CFG above 1, where it was 137.
    That is worked out for the 21.9 GiB FP8 file of LTX 2.3 that holds the
    transformer alone, with the BF16 text encoder. A noise mask, which a start image or a guide
    sets too, and the second clip that a negative adds without audio, are charged too
    ([TROUBLESHOOTING #52](TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)).
    The render memory check counts a model that Sparks sharing a render have
    yet to load. A 1024x1024 picture on two Sparks needs 26.9 GiB free for
    Krea 2 FP8 and 49.4 GiB for FLUX.2 dev FP8
    ([TROUBLESHOOTING #79](TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
25. The driver prices what a node spends on its box before the sampler where
    the loader did not: Add Guide for MiniMax H3, MiniMax H3 Reference to
    Video with a reference video, and the stock loader nodes of a text encoder,
    CLIP Vision file, checkpoint or model, on a re-queue whose loader ComfyUI
    kept and on a first queue where ComfyUI runs those nodes first. A spend
    that would take
    the box under the loader's floor after the driver's unload and the
    Workers' release where they can run refuses before anything is spent.
    That is a new refusal
    for a queue that renders today only by dipping under the floor; use a
    shorter clip, a smaller canvas or file, or free memory on the box.
    `DGXM_DISABLE_DRIVER_SPEND_PRICE=1` on the driver turns it off, for
    diagnosis
    ([TROUBLESHOOTING #82](TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode),
    [#56](TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
26. MiniMax H3 under `auto` at four Sparks folds to `uly4`, on reports from
    community four-Spark users. Where H3 or MiniMax-H3-Image lands on ring, a
    padded packed total refuses on the driver at the sampler node or the
    Identity Gate node, before any proof render, setup and the `auto` load,
    and names the Ulysses preset that fits; on a pair an explicit `ring2` on
    a padded sequence refuses there too
    ([TROUBLESHOOTING #49](TROUBLESHOOTING.md#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)).
    A report from a cluster larger than two Sparks carries what
    [CONTRIBUTING](../CONTRIBUTING.md#reports-from-clusters-larger-than-ours)
    lists.
27. On a graph with one model, no LoRA stack and no slab residency, the
    first-use gate no longer renders twice before the first render: every
    rank unloads and loads the file, and the Workers' swap cycle decides. A
    first-use check that compared nothing no longer blocks a later capacity
    rescue for that model. The Identity Gate node always renders
    ([TROUBLESHOOTING #66](TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).
28. A graph that renders `dpm_adaptive` under an explicit `+fsdp` preset that
    leaves data parallelism now refuses: `dp2+fsdp` from two Sparks up, and
    `uly2+fsdp` or `cfg2+fsdp` from four Sparks up. `auto` never resolves FSDP
    and is not affected. On 1.4.0 such a render could wait until the sample
    deadline once the data-parallel groups' step counts parted. Pick another
    sampler; a preset without data parallelism, which on more than two Sparks
    holds the whole model on every rank and so serves only where it fits
    resident; or one without `+fsdp` where the model fits resident
    ([TROUBLESHOOTING #156](TROUBLESHOOTING.md#156-dpm_adaptive-refuses-under-a-data-parallel-layout-with-fsdp)).
29. Studio is a supported interface from this release, beside the CLI, the
    TUI and the ComfyUI panel. Generate now checks the draft and starts the
    job in one action, and Grids, Fleet and Operations sit under Utilities.
    The tester's fourth round renamed the Operation select Job category and
    changed Send to edit, the viewer and the telemetry panel
    ([Studio](STUDIO.md#working-with-workflows)). The `studio` extra does not
    change and neither update mode installs it
    ([Optional Studio companion](#optional-studio-companion)).
30. Stock xFuser 0.8.0 replaces the patched `0.7.0+dgxm.npuimport1` build
    that an install of 1.4.0 made with `tools/build_xfuser_compat_wheel.py`,
    which is gone. The patched build still runs, so the update needs nothing
    from you here, and `dgxm doctor`'s `xfuser` rows warn on each box that has
    it and give the line that moves it. Stock xFuser 0.8.0 goes in after the
    first update from 1.4.0, never before it: xFuser 0.8.0 installs a
    `tests/conftest.py` that torchmonarch also ships, and the 1.4.0 updater,
    which runs that update, refuses it in verified mode as a pinned claim
    with `foreign distribution claims pinned payload` (its plain mode runs no
    ownership check); this release's updater accepts it
    ([TROUBLESHOOTING #155](TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).
    Neither update mode installs xFuser. After a
    verified update, first run
    `"$COMFY_PYTHON" -m pip install -e "$REPO_DIR" --no-deps` on the driver,
    as item 7 of [Upgrading from 1.1.0](#upgrading-from-110) says: until then
    its install metadata still names the requirement of release 1.4.0,
    `xfuser==0.7.0+dgxm.npuimport1`, and pip reports the move as a conflict.
    Then, while no render runs, on the driver:
    `"$COMFY_PYTHON" -m pip install --upgrade-strategy only-if-needed xfuser==0.8.0`,
    and the same line on each Worker host with cluster.toml's `python` in
    place of `COMFY_PYTHON`; then restart the Workers (in local mode, reset
    the attached mesh or restart ComfyUI). On a Worker host whose Python still
    holds the package record of 1.4.0, pip prints the same conflict as an
    error, installs 0.8.0 all the same and ends with code 0. Nothing has to be
    done there: the Worker takes its code from the copy that `dgxm update` puts
    on the host, not from that record. Move every box: a pair on two
    builds refuses a risky render until they match (item 13), and the move
    runs each gated combination's first-use Gate again, once. Worker setup
    refuses any other build, such as stock 0.7.0, with that line
    ([TROUBLESHOOTING #104](TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
31. A saved CogVideoX graph needs one more node. Both CogVideoX 1.5 templates
    rendered noise, on 1.4.0 too, because ComfyUI's ordinary samplers do not
    fit the sampling class it gives this model. A DGX Monarch render of a
    CogVideoX model with an ordinary sampler now refuses without the node, or
    with the node at another `sampling` than `v_prediction`. Open the template
    again, or put Model Sampling Discrete (DGX Monarch) between the model
    loader and the sampler, with `sampling` at `v_prediction` and `zsnr` on
    ([TROUBLESHOOTING #160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)).
32. The Chroma template now sets shift 1, with the node Model Sampling
    AuraFlow (DGX Monarch); it ran at ComfyUI's default, about 3.16. The new
    template gives another picture with the same seed. A graph that you saved
    keeps its shift. To move it to the new setting, put that node between the
    model loader and the sampler, with `shift` at 1. The picture of the Wan
    Bernini-R template changes too: its prompt now starts with the fixed task
    sentence of ComfyUI's own graphs. A graph that you saved keeps its prompt;
    copy the sentence from the template to use it there.
33. The CogVideoX 1.5 image to video template now gives the model its start
    image at the strength that the vendor's configuration sets; before, it was
    about 2 times too weak. The node of step 31 does not change that in a
    graph that you saved, and nothing refuses such a graph. Open the template
    again, or rewire the start image as the entry says
    ([TROUBLESHOOTING #160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)).

### Going back to 1.4.0

The updater goes forward only: `dgxm update --verify --target v1.4.0` refuses with
`not_fast_forward`. To return after a finished update to 1.5.0, take these steps in
order. They were followed in the code of both releases and not run on two Sparks.
`REPO_DIR` and `COMFY_PYTHON` are the paths from
[Install the node pack](#install-the-node-pack). On a Worker host, take the `python`
path of cluster.toml's `[cluster]` table in place of `COMFY_PYTHON`.

1. Stop ComfyUI, and Studio if it runs: the always-on one with `dgxm studio down`,
   because the next step refuses while its service is installed. Finish or stop every
   other render on these Workers: the next step stops every Worker service.
2. While 1.5.0 is still installed, run `dgxm uninstall` and answer `N` when it asks
   whether to remove the config file. Ignore its closing hint to remove the
   checkout. Then remove the link to the release slot on every configured host, the
   driver's own host included; the test leaves a plain directory alone:

   ```bash
   if [ -L ~/.local/share/dgx-monarch/src ]; then rm ~/.local/share/dgx-monarch/src; fi
   ```

3. Keep a copy of cluster.toml, then take `int8_gemm`, `fp8_matrix_mult` and
   `worker_vae_decode` out of its `[worker_args]`: 1.4.0 refuses a file with a key
   it does not know. Leave the rest. 1.4.0 does not read
   `~/.config/dgx-monarch/worker.env` on a Worker, so a switch set there has no
   effect. A drop-in for `dgxm-worker.service` can set it, but write that after step
   7, which refuses while one exists; step 8 refuses it too.
4. Move the driver's checkout. The command refuses rather than drop local changes:

   ```bash
   git -C "$REPO_DIR" fetch --tags origin
   git -C "$REPO_DIR" reset --keep v1.4.0
   ```

5. If stock xFuser 0.8.0 went in (item 30 of
   [Upgrading from 1.4.0](#upgrading-from-140)), put the patched build back, before
   step 6, because both packages ship one file of the same name. 1.4.0 requires that
   build, and its verified updater refuses stock 0.8.0. On the driver:

   ```bash
   XFUSER_WHEELS="$(mktemp -d)"
   "$COMFY_PYTHON" "$REPO_DIR/tools/build_xfuser_compat_wheel.py" --output-dir "$XFUSER_WHEELS"
   "$COMFY_PYTHON" -m pip install --no-deps "$XFUSER_WHEELS"/xfuser-*.whl
   ```

   Copy that wheel to each Worker host and run the last line there too, with that
   host's Python and the path of the copy.
6. Install the torchmonarch pin of 1.4.0 and the package on the driver, then run the
   first line on each Worker host too, with that host's Python:

   ```bash
   "$COMFY_PYTHON" -m pip install --no-deps torchmonarch==0.7.0
   "$COMFY_PYTHON" -m pip install -e "$REPO_DIR" --no-deps
   ```

7. Start the Workers from the package of 1.4.0 and check them. Then start Studio
   again if you use it, the always-on one with `dgxm studio up`:

   ```bash
   dgxm install-service
   dgxm doctor
   ```

8. If your Workers ran from release slots, put them back with
   `dgxm update --verify --target HEAD`. Leave them on plain directories where a
   Worker's home lies below a symlink (item 1 of
   [Upgrading from 1.4.0](#upgrading-from-140)): there the 1.4.0 updater cannot
   confirm what it starts and ends with every Worker stopped. A plain
   `dgxm update`, or a verified one without that target, goes forward to the
   newest release again.

ComfyUI stays where it is. For the pictures you had on 1.4.0, also go back to the
ComfyUI commit you ran it on, on every host. A saved graph that holds a node or a
setting that 1.4.0 does not have, such as Model Sampling Discrete (DGX Monarch),
does not run there.

### Upgrading from 1.3.0

Read this before the first update from 1.3.0, in this order. An install on
1.2.0 or older follows the sections below as well.

1. The first update from 1.3.0 runs the 1.3.0 updater, the `dgxm` installed
   now. Its release-slot refusal and dependency checks apply in both modes.
   Its ComfyUI process scan counts a zombie or just-exited process as a
   running driver and refuses an idle host; when that happens, wait until no
   ComfyUI process shows in `ps`, then run the update again. From the next
   update on, the scan skips zombie and exited processes.
2. If your Workers run from release slots, update only with
   `dgxm update --verify`, as [Upgrading from 1.2.0](#upgrading-from-120)
   describes
   ([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
3. Release 1.4.0 kept the torchmonarch pin, the required dependencies and the
   Gate protocol of 1.3.0. The pin and dependencies that 1.5.0 moves are in
   [Upgrading from 1.4.0](#upgrading-from-140). A saved Gate grant also
   names the package version, so the 1.3.0 grants go stale and each model,
   residency and LoRA combination runs its first-use Gate again, once
   ([TROUBLESHOOTING #114](TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)).
4. Two renders that 1.3.0 ran now refuse before dispatch. SCAIL and SCAIL-2
   refuse `cfg2` and every cfg composite class P, and ring attention at any
   sequence-parallel world above two; `uly2` and `ring2` at world 2 still run
   ([TROUBLESHOOTING #136](TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)).
   On every ComfyUI from 0.43.0 on a MOSS-Image edit whose `image_strength` is
   above 0 and
   other than 1.0 refuses under sequence parallelism, where 1.3.0 rendered it
   as if the strength were 1.0; a strength of 0 attaches no bias and runs, and
   `single`, `cfg2` and `dp2` still run every strength
   ([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)).
5. `dgxm setup --apply` over an existing cluster.toml now keeps the
   `[fabric.<name>]`, `[monarch]` and `[studio]` tables and your own
   `[worker_args]` keys, so stop adding them back after setup. A kept table
   that fails the checks blocks the apply until you correct it
   ([Re-running setup](CLUSTER.md#re-running-setup)).
6. Studio's new screens ship in the package; the `studio` extra is unchanged
   and neither update mode installs it
   ([Optional Studio companion](#optional-studio-companion)).

### Upgrading from 1.2.0

Read this before the first update from 1.2.0, in this order. An install on
1.1.0 follows [Upgrading from 1.1.0](#upgrading-from-110) as well.

1. The first update from 1.2.0 runs the 1.2.0 updater, the `dgxm` installed
   now. Its release-slot refusal and dependency checks apply in both modes.
   The check of the packaged Studio files, which release 1.3.0 brought to
   verified update, release staging and setup, applies from the next update
   on.
2. If your Workers run from release slots, update only with
   `dgxm update --verify`. A Worker runs from a slot when its host's
   `~/.local/share/dgx-monarch/src` resolves into
   `~/.local/share/dgx-monarch/releases/` (`readlink -f` shows it). Plain
   update on 1.2.0 refuses such a host with `release_slot_worker` before it
   fetches
   ([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
3. Release 1.3.0 kept the torchmonarch pin and the required dependencies of
   1.2.0. The pin and dependencies that 1.5.0 moves are in
   [Upgrading from 1.4.0](#upgrading-from-140).
4. The optional Studio companion needs the `studio` extra, which adds aiohttp
   and Pillow. Neither update mode installs an extra. To use Studio, install
   it as [Optional Studio companion](#optional-studio-companion) describes.
   Plain update reruns the editable install with `--no-deps`, which creates
   the `dgxm-studio` command. A verified update does not, so until you rerun
   that install, `pip show` reports 1.2.0 and `dgxm-studio` is missing,
   although the code that runs is already the new release.
5. ComfyUI 0.45.0 or newer is needed on the driver and on every Worker, for
   every family, with the comfy-kitchen version that ComfyUI's requirements
   name; a ComfyUI before 0.42.0 cannot build MOSS-Image or Kromoss at all
   ([TROUBLESHOOTING #125](TROUBLESHOOTING.md#125-a-moss-image-checkpoint-fails-to-load-on-comfyui-older-than-0420)).
   `dgxm update` never moves ComfyUI, so update it your own way.
6. The new version and Gate protocol 14 make each model, residency and LoRA
   combination run its first-use Gate again, once
   ([TROUBLESHOOTING #114](TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)).
7. Some saved graphs behave differently. A graph that wires Model Sampling SD3
   (DGX Monarch) to a checkpoint whose ComfyUI config samples at multiplier
   1.0, such as Chroma, Qwen-Image or Krea 2, rendered noise on 1.2.0 and now
   refuses before dispatch
   ([TROUBLESHOOTING #128](TROUBLESHOOTING.md#128-model-sampling-sd3-dgx-monarch-refuses-on-a-family-whose-comfyui-sampling-multiplier-is-10)).
   A LoRA whose patch changes a weight's shape now refuses before any bake
   ([TROUBLESHOOTING #127](TROUBLESHOOTING.md#127-a-lora-that-changes-a-weights-shape-refuses-before-any-bake)).
   On ComfyUI 503d785f0 or later, a Qwen Image 2.1 render on a Ulysses
   topology with the cache device `auto` refuses class P; `gpu`, `cpu` and
   `off` still run
   ([TROUBLESHOOTING #134](TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)).
8. FLUX.3 Klein INT8 renders on uly2 can differ at the same seed from renders
   on 1.2.0. On 1.2.0 a Worker sent FLUX.3 Klein's `qkv` (or `q`, `k` and `v`)
   and `mlp_in` on an INT8 weight down a route that dequantizes the weight and
   skips activation quantization. From release 1.3.0 on they run through
   comfy-kitchen's INT8 GEMM, as stock does, and on 2026-10-21 FLUX.3 Klein
   INT8 uly2 renders were bit-identical to the pin-stripped one-GPU render. No
   hardware run rendered FLUX.3 Klein INT8 on uly2 under 1.2.0. The only
   hardware measurement of the old route is MOSS-Image INT8 on uly2, at
   one-step NRMS 0.027 to 0.036 against the pin-stripped one-GPU render
   ([changelog](../CHANGELOG.md),
   [VALIDATION](VALIDATION.md#evidence-moss-image-sft)).
9. Add the optional `[studio]` table to cluster.toml only after the driver
   and every checkout that reads the file run 1.3.0 or newer, and when no
   render runs. Releases before 1.3.0 refuse a cluster.toml that holds it
   ([Optional Studio companion](#optional-studio-companion)).
10. Run the driver and the Workers on the same release. `dgxm doctor` fails
    the `worker release version` row of a host whose release slot carries
    another version.

### Upgrading from 1.1.0

Read this before the first update from 1.1.0, in this order.

1. The first update from 1.1.0 runs the 1.1.0 updater, the `dgxm` installed
   now. The checks release 1.2.0 brought to both update modes apply from the
   next update on, so check the points below yourself.
2. If your Workers run from release slots, update only with
   `dgxm update --verify`. A Worker runs from a slot when its host's
   `~/.local/share/dgx-monarch/src` resolves into
   `~/.local/share/dgx-monarch/releases/` (`readlink -f` shows it). That is
   true on every remote host of a guided multi-node setup and on every host
   after a verified update. Plain update leaves those Workers on 1.1.0 while
   the driver moves on, and
   [TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)
   is the repair. If `--verify` refuses with `prior_worker_drift`, the Workers
   already differ from the driver, as after a guided setup followed by a plain
   update; repair that first with the same entry. The 1.1.0 verified updater
   has no `--privileged-process-inspection`, so where protected process
   environments are unreadable it refuses with `activity_unknown`; run the
   update from a checkout of the release you update to with the
   [recovery procedure](TROUBLESHOOTING.md#recover-an-installation-with-an-older-verifier)
   and that flag instead.
3. If cluster.toml sets `rdma_latent_return = true`, set it to `false` before
   you update, in either mode. From release 1.2.0 on, native return needs a
   `nic:` target in `[monarch.rdma]`, and the 1.1.0 loader rejects that
   table. After the update, add the target
   ([CLUSTER.md](CLUSTER.md#monarchrdma)), turn native return back on, and
   make the Workers start with the new policy. On an install whose Workers
   run from release slots, run `dgxm update --verify --target HEAD`, as
   [Changing policy after install](CLUSTER.md#changing-policy-after-install)
   describes. With plain systemd Worker units, run `dgxm install-service`,
   which rewrites them. With `nohup` Workers, run `dgxm restart`. Both end
   every render on these Workers, so finish or stop the others first.
4. Do not add a `[monarch]` table before you update: the 1.1.0 loader rejects
   it. If a plain update stopped with "unsupported key(s): monarch", install
   `xxhash` as point 6 says, finish or stop every other render on these
   Workers, then rerun `dgxm update` to finish it; on an install whose Workers
   run from release slots, follow TROUBLESHOOTING #118 instead. Remove the
   table again before any return to 1.1.0.
5. From release 1.2.0 on, a mesh build refuses three kinds of ambient
   environment variable: `OTEL_EXPORTER_OTLP_ENDPOINT` while export is off, a
   `MONARCH_RDMA_*` name the policy does not set, and a variable the policy
   sets, such as `DGXM_RDMA_QP_SPLIT` or a `MONARCH_RDMA_*` name, set to
   another value; 1.5.0 also refuses the per-signal OTLP endpoint variables
   ([TROUBLESHOOTING #119](TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
   1.1.0 read `DGXM_RDMA_QP_SPLIT` as a user setting, and a Worker of 1.2.0
   or newer refuses to start on a value that differs from the
   policy, so the update's own Worker start would fail. Clear
   `DGXM_RDMA_QP_SPLIT` from each Worker's environment before you update: the
   systemd user manager (`systemctl --user show-environment`), any hand edit
   to the unit, and the shell that starts a `nohup` Worker. Clear the others
   before the first render
   ([TROUBLESHOOTING #119](TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
6. The torchmonarch pin of every release from 1.2.0 on requires `xxhash`,
   `pyarrow` 17 or newer and `numpy` 1.26 or newer, and from release 1.5.0 on
   it also requires `nvidia-ml-py` and `psutil`
   ([Upgrading from 1.4.0](#upgrading-from-140)). The 1.1.0 updater installs the pin with
   `--no-deps` and checks none of them, so `pip check` and
   `tools/check_dependencies.py` then name any that is missing or too old; on
   the tested stack only `xxhash` was. Install what they name on the driver,
   reviewing `"$COMFY_PYTHON" -m pip install --dry-run xxhash` before you run
   it without `--dry-run`, and on each Worker host with the `python` path from
   cluster.toml's `[cluster]` table in place of `COMFY_PYTHON`. Until you do,
   the next update in either mode refuses, because from 1.2.0 on both modes
   check these requirements on every interpreter. Nothing on the render path
   imports `xxhash`, so renders do not depend on it.
7. After a verified update, the driver's editable install metadata still
   reads the earlier version, so `pip show` and `pip check` report it, until
   the next `"$COMFY_PYTHON" -m pip install -e "$REPO_DIR" --no-deps`. Run that
   once after the update; the code that runs is already the new release.
8. Run the driver and the Workers on the same release. A driver on 1.2.0 or
   newer refuses Workers still on 1.1.0 before it dials, with an error that
   starts `no attach ran`, and `dgxm doctor` fails each such host's
   `listener generation` row. A ComfyUI started on 1.1.0 cannot attach to
   Workers on 1.2.0 or newer; restart it
   ([TROUBLESHOOTING #2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).

### Update commands

```bash
dgxm update    # Workers outside release slots only: fetch,
               # dependency check, fast-forward, the repo's exact torchmonarch
               # pin on the driver and workers, package install and sync,
               # restart, doctor
dgxm update --verify --help  # transactional cluster path and exact target options
```

`--host HOST:PORT` adds that address to the ComfyUI activity guard in either
mode; discovery of other local driver ports still runs. In plain mode it also
stands in for a process list that could not be read in full, which refuses the
update otherwise ([TROUBLESHOOTING
#70](TROUBLESHOOTING.md#70-dgxm-update-gate-or-top-misses-a-comfyui-driver-on-a-custom-port)).
In verified mode an explicit `--host` with no confirmed driver behind it counts
as unknown activity, so `dgxm update --verify --host ...` always refuses, with
`activity_unknown` when no driver answers and nothing else blocks. The other
flags need `--verify`: `--target` selects the exact commit or ref (default:
origin's current default branch), `--yes` skips only the final activation
prompt, and `--receipt` selects an absolute path for the sanitized receipt.
None of them bypasses an activity, source, config, dependency, or ownership
guard. Without `--yes`, a prompt that can read no answer, as with `</dev/null`
or under `nohup`, counts as no: the update removes what it staged, changes
nothing else and exits 2.

Releases before 1.3.0 refuse a cluster.toml that holds the optional
`[studio]` table, in every reader of the file, so update every checkout that
reads it first. Add the `[studio]` table to cluster.toml only after the driver
has restarted on 1.3.0 or newer, and when no render runs. If
`dgxm studio up` installed the Studio service, run `dgxm studio up` again after
an update; the service keeps running the code it started with until it
restarts.

Plain `dgxm update` is the compatibility path. Its Worker restart ends every
actor on every host, whoever started it, so finish or stop every other render on
these Workers first; a verified update refuses while an actor runs. When that
restart, or the `dgxm doctor` after it, cannot confirm its outcome, plain update
exits 1 and says so; read `dgxm status` before you run it again. It installs
both torchmonarch
and dgx-monarch with `--no-deps`. Neither mode resolves or replaces torch,
NCCL, xfuser, yunchang, or optional extras; each moves only torchmonarch, to
the repository's exact pin. Upgrade other dependencies separately.
From 1.2.0 on, plain update first reads every configured host's
`~/.local/share/dgx-monarch/src` link and, before it fetches, refuses with
`release_slot_worker` when one resolves into a release slot, or with
`release_slot_unknown` when a host's link cannot be read
([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
A link that guided setup made to a colocated checkout follows the update and
passes. Also from 1.2.0 on, before any pin install or Worker change, plain
update checks the candidate's dependency requirements on the driver and every
configured host. A changed
pin downloads a compatible wheel into a temporary directory for metadata
inspection; an unchanged pin uses installed metadata and needs no download.
Missing or incompatible prerequisites refuse the update with bounded package
details. From a checkout whose `.git` is a directory, plain update fetches
first and reads these requirements from the fetched commit, then fast-forwards
to that commit only after the check passes, so a refusal leaves the checkout at
its current commit. A checkout that already contains its fetched upstream, as
one with local commits does, stays where it is and plain update checks its
HEAD. A checkout that has diverged from its upstream, or a branch with no
upstream, refuses. So does a staged, unstaged or index-hidden edit to
`pyproject.toml`, before the fetch, because the fast-forward would install it
without checking it; commit or discard the edit first. Plain update acts on
the checkout `dgxm` was installed from, not on the current directory. When
that checkout is a linked worktree, whose `.git` is a file, plain update
refuses with a message that names it, because it fetches and fast-forwards
only a main checkout. Run `dgxm update --verify`, which fetches origin itself
and fast-forwards that worktree to a verified release, or reinstall
dgx-monarch from the main checkout and run plain update from that install. A
submodule, whose `.git` is also a file, and a copy without Git skip the fetch
and check the working tree's requirements instead. This check does not add
verified update's rollback or receipt guarantees to the plain path.
Plain and verified updates share one file lock per driver checkout, so a second
update from any process, in either mode, refuses before it changes anything.

A pin check that encounters a conflicting distribution or invalid inventory
reports a bounded package name and relative path locally when they are safe
to show, with what clears it where the cause is known. An inventory listing
files outside site-packages that are not pip's bytecode for its own sources
names them as the `../` rows of its RECORD, which a reinstall writes again;
a malformed inventory asks for a reinstall; a distribution installed twice
asks you to remove every copy and install one; a missing file torchmonarch
shares with another distribution asks for a torchmonarch reinstall
([TROUBLESHOOTING #155](TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous));
a driver whose torchmonarch is not its checkout's pin, or has changed files,
gets the one command that puts the pin back
([TROUBLESHOOTING #8](TROUBLESHOOTING.md#8-version-skew-between-hosts)).
A Worker whose check refuses the same way prints its host name, the cause and
the remedy above `prior_worker_drift`, and a Worker whose release differs for
another reason, such as its payload digest, prints its host name, that its
release differs, and the entry with the repair
([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
Otherwise inspect that distribution in
the selected environment and plan its repair separately; the updater does not
repair third-party packages. The sanitized receipt retains the stable
`driver_pin_drift` or `prior_worker_drift` message, without those local
details.

For a cluster running from a Git source checkout, `dgxm update --verify`
supports remote Workers and one Worker on the driver's host. It first copies
the running update code into a private controller snapshot and launches an
isolated process from it. That process keeps using the captured code while
the live checkout and local Worker release change. The controller verifies
the saved config and source before starting. See the
[recorded update results and limits](VALIDATION.md#operator-checks).

When protected process environments are unreadable, start the reviewed
[read-only process inspectors](#protected-process-inspection) on every
configured host, then pass `--privileged-process-inspection` with `--verify`.
The same flag is available on `tools/update_from_checkout.py`. Both activity
checks require fresh authenticated inspector reports with no unknown processes;
an absent, expired, mismatched or incomplete helper blocks activation. This
option never starts a helper and does not replace ComfyUI, lease, source or
Worker ownership checks. Without it, the existing unprivileged scan is unchanged.

It fetches `origin` and
resolves the requested ref to one full commit. By default it reads origin's
current default branch directly from the remote, rather than a cached local
`origin/HEAD`. The fetch reaches origin as your own `git fetch` does: it uses
the account's proxy and certificate variables, its git configuration and its ssh
agent. It can ask you nothing, so a key with a passphrase must be in the agent
and a password must come from a credential helper. A fetch that fails refuses the
update before any change, with exit code 2 and git's own words. The commands that
check out and merge the target read no git configuration of the user or the
system. The update requires a clean driver checkout that the target fast-forwards and an
unchanged config, and refuses while ComfyUI, a Render session, a lease, or an
actor is active, or when the evidence to decide that is missing. It then puts
the target in a detached private worktree, reads cluster.toml with the target's own
loader and asks what the target's start would refuse before its first host (a file
that either does not accept ends the update there with the reason
and `target_config_refused`), confirms that every declared target
dependency other than torchmonarch is already satisfied on the driver and on
every host (otherwise it names each requirement and the interpreter that
failed it, `driver` or `host_<n>`, and refuses with
`target_dependencies_unsatisfied`), builds a private release of the package and its exact torchmonarch
pin, stages it on every Worker host, and reads each copy back. It downloads the
prior and target exact torchmonarch wheels and installs each into a private
verification site with offline `--no-index --no-deps`. The live driver pin
must match the current checkout. Every host's live release must match the
prior driver's version, source and complete torchmonarch package. If that
check fails or cannot finish, the updater refuses: it cannot safely restore
an unverified release. Last,
the command asks for final confirmation, rechecks the checkout and activity and,
on each host, whether a Worker could start there again, and only then stops Worker
services.

If an older verifier refuses an intact TorchMonarch installation because of
color-matcher 0.6.0, follow [the compatibility recovery procedure](TROUBLESHOOTING.md#110-verified-update-refuses-color-matcher-test-files).
Keep the original checkout at its current commit until the verified update
finishes.

### Verified activation and recovery

Before stopping services, the updater captures each existing unit and source
layout and matches the full unit against supported generated forms. This
includes recognized legacy, hardened and guided-setup units. A marker alone
does not establish ownership; changed units, overrides or uncertain ownership
refuse migration.

Activation journals the exact prior unit and source layout, then switches
each stopped Worker to its staged release and writes a unit bound to that
release. A prior source directory moves to a backup; a prior link's target is
recorded. The live driver checkout stays at its prior commit. Activation
switches one host at a time, in the order cluster.toml lists them, and sends
no host an activation before the host ahead of it reads back as switched.
When a switch's reply is lost, or the switch never ran, the updater reads
that host back under the same locks before it touches the next one. A switch
that never began is marked cancelled there, so a copy still waiting on the
lock cannot run later. A host that reads back switched lets the next one
switch; one that reads back unchanged, or in a state compensation restores,
is a definite failure. Only a host that still cannot be read leaves the
outcome unknown, and every host after it still holds the old release on disk
with its Worker stopped. The command
starts Workers without syncing, prints what that start says of each host, runs
target-code doctor and the client-owned
cluster smoke, and checks release, dependency and all-rank source agreement.
Only after those checks pass does it promote the verified driver pin,
fast-forward and read back the driver checkout, then finalize the transaction.
Source backups and installation journals are retained.

On a Worker host other than the driver, a folder above the account's home
may be a symlink, such as `/home` on another disk. From the home down to the
release, the only link the checks accept is
`~/.local/share/dgx-monarch/src` itself. The driver's own home must have no
symlink above it: there the command refuses before it changes anything. The
1.4.0 updater does not accept a symlink above a Worker home;
[Upgrading from 1.4.0](#upgrading-from-140) says how to update from it.

Once every host is finalized, the update has succeeded, and a separate
`release_retirement` step removes old release slots under
`~/.local/share/dgx-monarch/releases`. On each host it holds the lifecycle
lock, which every update, setup and lifecycle command takes, and first repeats
finalize's own check: the journal, the unit bytes and the source link must
still name this update's slot, and a running Worker must import from it. It
leaves the Worker generation lock free, so a Worker that restarts meanwhile
starts from the kept slot. It then removes only a slot it can prove dead:

- named like a release slot, owned by you, and not a symlink;
- neither this update's slot nor the slot it replaced, compared by real path,
  so a rollback still has the old release;
- its own transaction is over: an update's journal holds `finalized` or
  `compensated`, or a failed guided setup's `closed.json`. A slot that guided
  setup installed has no such mark and stays;
- no process of yours works in it, runs or maps a file from it, holds a file
  open in it, or names it in `PYTHONPATH` or in its arguments. A path that a
  running interpreter added by itself cannot be seen. Where a process's own
  reads fail, retirement reads those facts again through each of its threads: a
  process whose first thread has exited while others run (a Monarch actor
  shutting down) shows nothing itself, and its live threads still show where
  they work. The kernel shows all but the arguments only for a process that
  allows inspection, and some of yours do not, such as the `sftp-server` of an open
  file transfer. Such a process can have a file of any slot open, so every old
  slot stays while it runs, whatever its name or its arguments say. The same
  holds when its threads fail any other way or its thread list cannot be read.
  On a host whose `/proc` hides such processes (the `hidepid` mount option),
  every old slot stays. A slot that a container or sandbox shows under another
  path is not recognised, so stop such a process before a verified update.

Four processes refuse inspection on an ordinary host and hold only a slot that
their arguments name, each once the system proves what it is, before and after
the check:

- your user manager, as the main process of the service the system runs it in;
- the helper it starts for your login session, by its parent, its control group
  and its start time;
- the process of an ssh login, whose parent runs as root and was started by the
  system's ssh service. If that service restarted since you logged in, your
  login no longer proves itself and holds the slots until you log out;
- an `ssh-agent`, whoever started it, by the group that only the system's own
  `/usr/bin/ssh-agent` gives a process. That program needs no file of a slot.
  Where the program has no such group, or you are a member of it, the agent
  holds the slots like any other process.

All of this, and finalize's check with it, is read again right before each
rename and each removal. A Worker without a process counts as stopped only when
the user manager says it is stopped, and any doubt ends the removals.

Every other folder stays, including a slot another update is still staging.
Each slot is renamed to `.retiring-<name>` before removal, so a stop halfway
leaves nothing that looks like a slot, and the next update removes that
leftover first, unless it is what is left of a slot that must stay. A slot is
never renamed over such a leftover. When slots stay, the update names the
process or the reason that held them.
A host starts no new removal after 120 seconds, or once the
updater stops reading its output, and the updater waits up to 240 seconds for
it, the wait for the lifecycle lock included. The receipt step counts the slots
removed, their bytes, the slots kept back for now and the hosts that did not
confirm. Its status is `partial` when slots were kept back and `unknown` when
a host did not confirm or you stopped the step; some slots may then remain,
and the next update tries again. This step never changes the update's
outcome: a Ctrl+C during it is recorded as an `unknown` step, and the update
still ends `updated` with exit 0. Earlier releases kept every slot.

Migrated units include the canonical generation-invalidating `ExecStartPre`.
Compensation restores the captured unit bytes, mode and source layout before
a guarded prior start. It does not replace an unknown installation with an
assumed default. A failed start becomes definite only after two fence-held
readbacks both prove `inactive`/`dead`, `MainPID=0`, and no queued job.
Activating/deactivating state, malformed manager output, or a manager error
remains `unknown`.

A Worker stop that is not confirmed ends the update before activation, as
`stop_unknown`, and starts nothing; any host that did stop stays down. A failed activation
compensates the hosts it reached and, if that succeeds, starts the prior
release on every host without syncing; a host it never reached still holds
its prior unit and link, which the prior start reads back first. A failed start, doctor, smoke, readback, or driver commit first confirms the new
services stopped (for a driver commit, also that the driver still reads back at
its prior commit and pin), then compensates the slots and starts the prior
release; each recovery step runs only after the one before it succeeded. The
prior start is tried on every host, so one host that does not confirm leaves
no later host stopped, and a prior start that definitely fails gets one more stop;
one that a host does not confirm counts as unknown.
Neither a cluster.toml saved during the update nor a new or changed file in the
driver's checkout stops this restore: after a saved cluster.toml the old Workers
start with the settings from before the update, and the command says so. Where a file
in the checkout is the cause, the message says that too. The update leaves such files as
they are, so the driver runs them beside the old Workers until you undo or move them. Once the
update has begun to change the driver itself, nothing is restored for either. A
cluster.toml saved then lets the update finish, with the new Workers on the settings
from before it, and the command says that too. A new or changed file in the driver's
checkout then ends it as `driver_commit_unknown` or `finalize_unknown`
([TROUBLESHOOTING #118](TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
A doctor or smoke whose
process ended with no verdict also counts as a
failed check here, each under its own code: killed by a signal
(`doctor_killed`, `cluster_smoke_killed`) or stopped at its time limit, 180
seconds for doctor and 600 for the smoke (`doctor_timed_out`,
`cluster_smoke_timed_out`); so does a smoke whose checks all passed while it
could not confirm the stop of the ProcMesh it started
(`cluster_smoke_cleanup_unconfirmed`). The restore is safe for all of them: it
waits for the confirmed stop of every new Worker, the Worker unit stops its
whole control group, so that stop ends every actor a check left on a Worker
host, and the check's process has already exited or was stopped and reaped.
It leaves the pair working on the old release, where an unknown result would
leave the new Workers stopped for the forward repair. A doctor that reports
unknown (exit 75) and a smoke that lost its evidence stay unknown. When the
update ends short after it began to stop the Workers, a Ctrl+C included, it says
which release each host is on,
whether its Worker runs, and the repair: `dgxm up` where that one command repairs
it, otherwise the case in TROUBLESHOOTING entry 118 for its code; the lines above
name the hosts. An end before that stop left every Worker and its release as they
were. An update that a restart, a power loss or a killed controller cut
off leaves neither that sentence nor a receipt, and entry 118 has a case for it.
If a stop, activation,
target start, compensation, or prior restart is unknown or throws, the command
performs no later mutation; the one exception is the readback of an
unanswered switch above, which writes only its cancel mark and runs the
service-manager reload a finished switch would have run itself. After an
unknown activation the command prints each host's state while every Worker
stays stopped: the hosts before the one it could not read hold the new release
on disk, and the hosts after it were never sent an activation and still hold
the old release.

The update runs in a session of its own. From the updater of 1.5.0 on it goes on
when the terminal, SSH session or pipe that shows its lines is gone, and it still
restores the prior release after a definite failure; the updater of 1.4.0, which
runs the first update to 1.5.0, does not
([Upgrading from 1.4.0](#upgrading-from-140)). Lines it can no longer print are
lost; the receipt records every step. If the terminal or SSH session is lost
before you answer the final confirmation, the command ends without a change, as
after a no: exit 2, and status `planned` in the receipt.
If only a pipe is lost, it keeps waiting for the answer on the terminal. With
`--yes` there is no question, so the update goes on.

After target start is confirmed, an unknown, thrown, or cancelled doctor,
cluster smoke, exact readback, or driver-commit step authorizes exactly one
generation-bound Worker-service stop attempt to stop the newly started Workers.
Under the lifecycle lock, every host must still carry the exact update
generation recorded after its listener became ready, bound to that host boot
and exact listener-owner PID birth. A persistent generation fence stays held
across marker validation, stop/readback, and settlement. A changed or
ABA-mismatched marker makes the stop `unknown` and authorizes no mutation. A
Worker that restarted by itself has no marker, because its start removed it. There
the unit counts instead, when its first line carries this update's token, systemd
runs exactly that file with no drop-in over it, and this account's only Worker loop
on the address is the unit's main process, or there is neither; otherwise the stop
is `unknown`. The
attempt is recorded as `fail_closed_stop`. An interruption can land before that
step or the receipt is published; it is re-raised unchanged, and the latch set
before the stop is dispatched still forbids a second stop. After that stop the
command never compensates release slots, restarts the prior release, or cleans
the retained stage/journal, and it never retries an interrupted stop. A
finalization/cleanup failure after the driver commit reports a partial update
rather than undoing an already verified running release. These unknown paths use
schema-v2 step status `unknown` and top-level `partial`; v1 receipts remain
readable. The updater can restore only the release and service state it changed. It
cannot roll back unrelated third-party dependencies.

Verified update refuses unknown host locality, duplicate Worker aliases and
a local Worker configured for a different SSH user. A separate controller is
not required for the two-Spark layout.

`dgxm up` and package sync check a managed release link against its exact
setup or update unit, owner, parent directories and release target. Sync
leaves an authenticated release unchanged. It refuses foreign links or unit
overrides rather than writing into a release slot. Plain source directories
retain the normal sync path. A unit whose only difference is a well-formed
`[monarch]` or `rdma_latent_return` policy other than the current one reads
`POLICY_STALE`. `dgxm restart` refuses it before stopping any Worker,
`dgxm up` refuses that host, and `dgxm update --verify --target HEAD` renders
the current policy
([TROUBLESHOOTING #113](TROUBLESHOOTING.md#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)).
When a host's check goes unanswered, as after an SSH transport error, restart
exits 75 before it stops any Worker: that host could not be stopped either,
and the others would be left down. Restart also runs the start's own checks
before any stop (a failed process lookup, another account's loop on the
address, and for a unit the user manager running it from another file or
with a drop-in), and copies the package before any stop, so it never stops a
Worker its start would then refuse. When a stop still does not finish on
every host, restart starts again every Worker whose stop began, even when the
connection then dropped or the stop did not answer in time, and reports the
others. The one exception is a host where a loop started without a unit is still
there 10 s after it was told to end: that loop is named, not killed, and no
Worker is started beside it, an installed unit included. Once the loop is gone,
finish or stop every other render on these Workers, then run `dgxm restart`. A
stop waits long enough for the longest unit stop (systemd's default of 90 s for
a unit `dgxm install-service` wrote) and the actor sweep after it; the hosts
stop one after the other, and each says before its stop how long it can take. A
start has the same room for the old unit's stop, and says so in the same way. A
syncing `dgxm up` runs the same checks on each host before it copies the
package there, so a host whose start will refuse gets no new package under its
running Worker.

A clean successful update removes its temporary controller snapshot. Failed
or interrupted runs retain it and print its recovery location. Preserve it
with the installation journals until the transaction is understood; retained
state is not permission to restart services or delete prior releases.

Source activation invalidates Gate results tied to the previous source, and the
next use runs the check again. A FAIL keeps its quarantine across a source change
within one package version. A release update changes the package version, and
that expires context-scoped FAIL rows too (DESIGN.md, invariant 2 under
"Consent, waivers, and what they can never buy"), so keep
`auto_gate=first_use`: a combination that failed before then proves itself
again before it renders.
Once it holds the per-checkout lock, every verified attempt that returns
normally writes a sanitized receipt, including a planned refusal or a partial
or fail-closed settlement. `KeyboardInterrupt` and `SystemExit` are
re-raised after best-effort settlement. Before that the command prints the
update's code, where the update left the hosts, and the receipt's path, or says
that the receipt could not be published; such a failure never replaces the
original interruption. Preserve the private terminal log and inspect
service/release state before retrying an interrupted update.

### A saved workflow refuses after an update

A saved workflow can fail at queue time with `missing_node_type` even after
installation and doctor succeed. The message gives the node title and id; the
title may differ from its registered class. Find that id in the saved JSON and
read `type` (`class_type` in an API export). Rewire it to the replacement in
the release's CHANGELOG.

Node mapping keys remain registered throughout a major version. Only a major
release removes one, and its CHANGELOG must name the removed class. This error
indicates an unavailable class, not a damaged workflow file.

## Safe doctor repair

For a managed Worker service, Doctor's host environment row checks its owned
release rather than the base interpreter's TorchMonarch package. The base pin
can differ during a verified update. Doctor still checks the driver's pin
separately and refuses an unrecognized managed source or service unit. Plain
installations and hosts awaiting setup retain their configured-interpreter check.

`dgxm doctor` stays passive around live GPU state. It runs no load for a clock
reading, so on a box with a CUDA device the `GPU clock under load` row reports
its load probe as **NOT RUN**. Its one GPU workload is the `sageattention`
row's kernel probe, a bounded child process that runs only when `sageattention`
imports and no GPU compute process is running. A busy GPU skips the probe, and
a GPU-process check that does not answer reports it as **NOT RUN**. Run any
invasive diagnostic only in an operator-controlled maintenance window.

`dgxm doctor --repair` repairs only one allowlisted local condition: group or
other permission bits on the exact regular `cluster.toml` inode. It hashes and
inspects the file without following a symlink. A `--receipt` path it cannot use
is refused first, and nothing changes. After confirmation it takes the
shared config lock, rechecks the inode, bytes, and prior mode, and changes only
the mode, to `0600`; it reruns doctor only after the receipt is published. If
the mode change runs but its sync or readback fails, the receipt records the
step as `unknown` with one change and the run as `partial`, since the file may
already be private; run `dgxm doctor --repair` again to inspect it. A readback
that still shows the prior mode records the repair as not applied.
Lock contention refuses and attempts a failed receipt instead of racing another
cooperating config writer. Network, SSH, packages, services, processes, meshes,
and power remain manual. `--yes` confirms without a prompt and `--receipt`
selects an absolute receipt path; `--repair` cannot be combined with `--json`.

## Operator receipts

Setup, safe repair, and verified update use the versioned
`dgx-monarch.operator-receipt` JSON schema. Schema v2 adds the step status
`unknown` so transport loss, malformed/incomplete evidence, cancellation, or
unconfirmed cleanup is not mislabeled `failed` or `partial`; the top-level
operation status remains `planned`, `succeeded`, `failed`, or `partial`.
A setup receipt carries the cluster-smoke step when setup ran with `--verify`;
a verified update records it whenever the update reaches the smoke. The default
destination is `$XDG_STATE_HOME/dgx-monarch/receipts/`, falling back to
`~/.local/state/dgx-monarch/receipts/`. The directory is private and owned by
the current user; publication is atomic, no-follow, non-overwriting, and the
file mode is `0600`.

Use this default for normal setup. During discovery, inspect any customized
`XDG_STATE_HOME` and the existing directory ancestry before applying changes.
Do not redirect receipts into a chat workspace just to keep reports together.
The default destination uses the same safe-parent checks as a custom path.

For a normally returned applied setup, safe repair, or verified update, receipt
publication is required before the command reports success. If the operation settles but its
required receipt cannot be published, the command exits nonzero and reports a
partial/receipt failure; it does not call an unrecorded mutation fully
successful. When the write fails after the receipt was published, the command
says the receipt may be on disk at its path; read it before you rerun
anything. Doctor may already have tightened the config mode before receipt
publication fails; the permission change is not undone. A setup dry-run makes
no config, service, or cluster change and writes a local audit receipt only
when one was explicitly requested. These may return without a default receipt:
early setup validation, a declined setup confirmation, a repair refused by its
arguments or unable to inspect the config, and a verified update given a
`--receipt` it refuses before any step (below) or unable to acquire its
per-checkout lock. After setup
confirmation, a config-lock refusal or interruption still attempts the required
setup receipt before returning or re-raising. An applied setup or verified
update interrupted by `KeyboardInterrupt` or `SystemExit` may settle without a
published receipt, as its section above describes.

Receipts keep stable step names, outcomes, counts, timestamps, selected
profile or exact target hash when applicable, and bounded source/config
hashes. They also distinguish an unattempted publication from a rollback: when
a pre-config service refusal or unknown outcome settles owned service cleanup,
`setup_compensation` counts record `config_unchanged` and
`service_compensated`, not `config_rolled_back`. They reject or redact
host/network identity, commands, environment assignments, credentials, paths,
URLs, and raw exceptions. Timing, operation names, counts, target commits, and
hashes can still reveal deployment metadata. Review receipts before sharing
them. `dgxm doctor --json` is different: it is a full diagnostic
snapshot rather than a receipt. It can include host names, addresses, paths,
versions and raw check details; keep it private or redact it by hand before sharing.

If the user needs a custom `--receipt`, check its absolute path and existing
ancestors before apply. No parent may be a symlink. Group- or world-writable
ancestors are rejected unless sticky; the final directory must belong to the
current user. The command creates missing parents with mode `0700` and never
changes the mode of a directory that already exists, so a receipt in a home
or group-shared directory leaves that directory as it was; the receipt file
itself is `0600`. Never change permissions on a shared or unrelated directory
to make receipt publication pass. An optional dry-run receipt has the same
path requirements. `dgxm setup` checks its `--receipt` before it reads a host,
and `dgxm update --verify` before the
update lock and any update step, walking the path as publication does: a
path that already exists, a parent that is a symlink or a file, a parent it
cannot enter, an unsafe ancestor, a final directory of another user, or one it
cannot read or write refuses with exit 2 and changes nothing.
A path taken by something else after that check is still never overwritten:
the update then reports that its receipt could not be published. A receipt
directory on a filesystem without hard links, such as a vfat or exFAT stick,
gets its receipt created exclusively under its final name instead of linked
into place, still never over an existing file. Such a filesystem also has no
permission bits of its own: its mount options give every folder and file the
same mode. A folder the command creates there shows that mode instead of
`0700`, and is accepted when it is no more open than the folder it was made
in.

## Uninstalling

Uninstall in two steps, and start the second only after the first exits 0.

1. Remove the Worker services and units. That ends every render on these
   Workers, whoever started it, so finish or stop them first. Run this line on
   its own, since it asks before it removes the config file. When it can read
   no answer, as in a
   script without a terminal or under nohup, it keeps that file, says so and
   still exits 0:

   ```bash
   dgxm uninstall
   ```

   Go by its exit status, which `echo $?` prints right after it: `0` means
   it finished. On success it prints `worker services and units removed`
   and then asks you to remove the checkout, or, with nothing to remove, it
   prints `no cluster config was found`. Any other status is a refusal or an
   incomplete removal, and the lines above it name the cause. Status 75
   means a host did not answer, or did not confirm its Worker stop or its
   unit removal: the config is kept, so run it again once that host answers.
   When a host refuses or does not answer the first check, no Worker is stopped
   on any host. A cause that names `dgxm-studio.service` asks you to run
   `dgxm studio down` first. Keep the checkout until it succeeds, since the
   `dgxm` command runs from it: clear the cause and run `dgxm uninstall` again.
   Step 2 checks again on its own and removes nothing while a dgx-monarch
   service unit is still installed on this machine.

2. Remove the node pack. It deletes any local work in the checkout, so look
   first with `git -C "$COMFY_DIR/custom_nodes/dgx-monarch" status --short`.
   The block removes nothing while a dgx-monarch service unit is still
   installed on this machine, or while `COMFY_DIR` is unset; a symlink there
   is removed alone and the folder it names stays:

   ```bash
   if [ -e "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/dgxm-studio.service" ] \
     || [ -L "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/dgxm-studio.service" ] \
     || [ -e ~/.config/systemd/user/dgxm-studio.service ] || [ -L ~/.config/systemd/user/dgxm-studio.service ] \
     || [ -e ~/.config/systemd/user/dgxm-worker.service ] || [ -L ~/.config/systemd/user/dgxm-worker.service ]; then
     echo "a dgx-monarch service unit is still installed: finish step 1 first"; false
   else
     rm -rf -- "${COMFY_DIR:?set COMFY_DIR to your ComfyUI folder}/custom_nodes/dgx-monarch"
   fi
   ```

Uninstall holds the shared config lock across service/unit removal, rereads the
config, and asks separately before its checked unlink. Lock contention or
observed config drift refuses; the trusted-account limit on the final
check-to-unlink window, described under guided setup, still applies. If any
host's unit is not one it owns, or not the file that host's user manager runs
(another file, a masked unit, or a folder the manager does not read), uninstall
refuses before a Worker stops on any host. It removes no unit or config unless
`dgxm down` definitely succeeds on every host; a failed or unknown stop leaves
the installation in place for inspection. Models and venvs are left alone. So
is a `~/.local/share/dgx-monarch/src` link that guided setup or a verified
update made: uninstall names it for each host with the command that removes it,
and until then the next start or install there refuses it.

These stay after both steps, on each machine that has them. Remove by hand what you
no longer want:

- The `dgxm` launcher, by default `~/.local/bin/dgxm`, and the desktop entry.
  `scripts/dgxm-desktop.sh uninstall` in the checkout removes the entry
  ([scripts/README.md](../scripts/README.md)), so run it before step 2.
- The package in ComfyUI's Python environment, with its own `dgxm` command:
  `"$COMFY_PYTHON" -m pip uninstall dgx-monarch`. Its dependencies stay too,
  and other packages may use them.
- On each Worker host its checkout, and under `~/.local/share/dgx-monarch` the
  `src` link and the release slots in `releases/`.
- `~/.config/dgx-monarch`: `worker.env`, and the cluster config and its backups
  where you kept them.
- `~/.local/state/dgx-monarch`: receipts, logs and Studio's records.
  `~/.cache/dgx-monarch`: consents, the family memo and compiled kernels.
- In ComfyUI's folder the demo inputs that the pack copied into `input`, and in
  `output` your pictures and the gate ledger, `dgxm_gate_ledger.jsonl`.

---
See [VALIDATION.md](VALIDATION.md) for setup, repair and cluster test results
and their limits. FSDP with sequence parallelism requires NCCL >= 2.26.
