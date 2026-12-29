#!/usr/bin/env bash
# Create or refresh ~/monarch-env on a Spark. Idempotent.
#   bash scripts/setup_env.sh                     # this box (actors + torch layer)
#   bash scripts/setup_env.sh --comfy             # + the ComfyUI and xFuser layer
#   bash scripts/setup_env.sh --comfy --worker    # same on both boxes
set -euo pipefail
MONARCH_PIN="torchmonarch==0.8.0"   # the 0.x API changes between releases; bump on purpose
# Stock xFuser from the package index; src/dgx_monarch/xfuser_build.py lists
# the builds Worker setup accepts.
XFUSER_PIN="xfuser==0.8.0"
# --worker needs DGXM_SIBLING, the other box's fabric IP. It has no default
# because the address is your rig's. DGXM_SSH_KEY names an ssh key the sibling
# accepts; empty uses your ssh config or agent.
KEY="${DGXM_SSH_KEY:-}"
SIB="${DGXM_SIBLING:-}"
# Optional separate donor env for the aarch64 torchaudio workaround.
TORCHAUDIO_DONOR="${DGXM_TORCHAUDIO_DONOR:-}"

# TORCH_WAS and TORCH_IS hold the torch setup_base replaced and the one it
# installed (both empty until a replacement succeeded), COPIED the companion
# this run copied in and saw import, and CLEANUP_DIR a temporary folder still
# to remove. finish runs however the shell ends, on this box and on the
# other, so the note closes the run and a failed install leaves no folder
# behind.
TORCH_WAS=""
TORCH_IS=""
COPIED=""
CLEANUP_DIR=""

finish() {
  # The shell ends with the status it had when this handler began, unless a
  # command here fails under set -e: then the handler stops at once and its
  # status replaces a failing step's, or a success. So every command here is
  # guarded, a stderr that cannot be written included.
  # The folder goes first: the note reads the environment, which takes a
  # while, and a second signal in that while ends this handler.
  local LEFT="" BOX
  if [ -n "${CLEANUP_DIR:-}" ] && ! rm -rf -- "$CLEANUP_DIR" 2>/dev/null; then LEFT="$CLEANUP_DIR"; fi
  # The note, wanted most when a step failed. Read the environment again: a
  # later step may have replaced what the note named when the torch step
  # ended.
  if [ -n "${TORCH_WAS:-}" ]; then torch_note || true; fi
  # A folder that stayed is named after the note, with its box: --worker
  # shows the other box's line on this terminal.
  if [ -n "$LEFT" ]; then
    BOX="$(hostname 2>/dev/null)" || BOX=""
    printf '%s\n' "NOTE: the temporary folder $LEFT on ${BOX:-this box} could not be removed: remove it by hand." >&2 || true
  fi
}

torch_note() {
  # Say which box replaced which torch and what needs checking now.
  local SEEN HEAD BOX
  BOX="$(hostname 2>/dev/null)" || BOX=""
  HEAD="NOTE: torch $TORCH_WAS was replaced with torch $TORCH_IS in ~/monarch-env on ${BOX:-this box}."
  if ! SEEN="$(torch_companions "$HOME/monarch-env/bin/python" "$TORCH_IS" "${COPIED:-}")"; then
    HEAD="$HEAD The check of torchvision, torchaudio and sageattention did not run: check each against torch $TORCH_IS by hand."
  elif [ -n "$SEEN" ]; then
    HEAD="$HEAD Check these installed packages:"$'\n'"$SEEN"
  else
    HEAD="$HEAD No conflict found in readable, unmarked torch version requirements for torchvision or torchaudio. No sageattention found."
  fi
  printf '%s\n' "$HEAD" >&2
}

torch_companions() {
  # Report torchvision and torchaudio requirements that exclude the installed
  # torch, and any sageattention module this interpreter can find. None of
  # these observations identifies a build. $3 names a copy we saw import.
  # Skip markers, direct references and malformed
  # requirements. A failed reader gets the same notice as a failed probe.
  "$1" -c '# torch companions
import importlib.metadata as md, importlib.util as iu, sys
from importlib import import_module

new, copied = sys.argv[1], sys.argv[2]

# The first note can precede installation of standalone packaging. Try
# the copy in pip too. Older parsers with LegacyVersion accept malformed
# versions and reject valid trailing commas.
for package in ("packaging", "pip._vendor.packaging"):
    try:
        versions = import_module(package + ".version")
        requirements = import_module(package + ".requirements")
    except ImportError:
        continue
    if not hasattr(versions, "LegacyVersion"):
        break
else:
    sys.exit(1)

# Compare against the installed distribution, including its local build.
# Stale metadata cannot justify advice about the requested replacement.
installed = versions.Version(md.version("torch"))
if versions.Version(installed.public) != versions.Version(new):
    sys.exit(1)


REMEDY = {
    "torchvision": "install a torchvision build compatible with torch " + new
                   + " and its CUDA build",
    "torchaudio": "install a build that loads against torch " + new
                  + ", or remove it with ~/monarch-env/bin/pip uninstall torchaudio "
                  "only if it is optional and pip manages it with a complete RECORD",
}
for name, remedy in REMEDY.items():
    try:
        version, requires = md.version(name), md.requires(name) or []
    except md.PackageNotFoundError:
        continue
    for requirement in requires:
        try:
            parsed = requirements.Requirement(requirement)
        except requirements.InvalidRequirement:
            continue
        if parsed.name.lower() != "torch" or parsed.marker is not None or parsed.url is not None:
            continue
        if installed not in parsed.specifier:
            # Keep the order of the clauses as printed in the record.
            asked = "".join(requirement.split()).replace("(", "").replace(")", "").rstrip(",")
            if name == copied:
                remedy = ("this run copied it from DGXM_TORCHAUDIO_DONOR and it imports against torch "
                          + new + ". Check compatibility before use")
            print(f"  - {name} {version} asks for {asked}: {remedy}")
            break
if iu.find_spec("sageattention") is not None:
    try:
        version = md.version("sageattention")
    except md.PackageNotFoundError:
        version = "(no package record)"
    print(f"  - sageattention {version} found: "
          f"rebuild it against torch {new} and leave --sage off until then")
' "$2" "${3:-}" 2>/dev/null
}

setup_base() {
  local PY="$HOME/monarch-env/bin/python"
  local P="$HOME/monarch-env/bin/pip"
  if [ ! -x "$PY" ]; then
    python3 -m venv "$HOME/monarch-env"
  fi
  "$P" install -q --upgrade pip
  "$P" install -q "$MONARCH_PIN" numpy
  # Announce a torch change before installing the release pin.
  local TORCH_PIN="2.15.0" TORCH_BEFORE
  TORCH_BEFORE="$("$PY" -c 'from importlib.metadata import version; print(version("torch"))' 2>/dev/null)" || TORCH_BEFORE=""
  local TORCH_REPLACED=0
  if [ -n "$TORCH_BEFORE" ] && [ "${TORCH_BEFORE%%+*}" != "$TORCH_PIN" ]; then
    TORCH_REPLACED=1
    local BOX
    BOX="$(hostname 2>/dev/null)" || BOX=""
    # A note that cannot be written (stderr closed or full) stops nothing.
    echo "NOTE: this run replaces torch $TORCH_BEFORE with torch $TORCH_PIN in ~/monarch-env on ${BOX:-this box}." >&2 || true
  fi
  "$P" install -q "torch==$TORCH_PIN" --index-url https://download.pytorch.org/whl/cu132
  if [ "$TORCH_REPLACED" = 1 ]; then
    # Report companions now and again when finish rereads the environment.
    TORCH_WAS="$TORCH_BEFORE"
    TORCH_IS="$TORCH_PIN"
    torch_note || true
  fi
  # This import applies no dgx-monarch policy: keep any OTLP endpoint in the
  # installer's shell from starting Monarch's export from this one process.
  # env interprets an executable path containing '=' as an assignment.
  (
    unset OTEL_EXPORTER_OTLP_ENDPOINT OTEL_EXPORTER_OTLP_LOGS_ENDPOINT \
      OTEL_EXPORTER_OTLP_METRICS_ENDPOINT OTEL_EXPORTER_OTLP_TRACES_ENDPOINT
    exec "$PY" -c "import monarch.actor, monarch.rdma, torch; import monarch.rdma as r; print('monarch+torch OK on', __import__('socket').gethostname(), '| ibverbs:', r.is_ibverbs_available())"
  )
}

setup_comfy_layer() {
  # Install ComfyUI requirements, diffusers and xFuser without replacing torch.
  # torchvision is not pinned here; its explicit install uses --no-deps and
  # is skipped when requirements already installed it. ComfyUI before v0.38.0
  # lists torchaudio in requirements.txt and imports it at startup; v0.38.0 and
  # later need none. Only for an older ComfyUI: a torchaudio built for another
  # torch installs and then fails to load (on 2026-11-03 the cu132 index's
  # 2.11.1+cu132 did so against torch 2.12.0), so copy one that loads from
  # DGXM_TORCHAUDIO_DONOR (the donor build tested with torch 2.12 was
  # 2.11.0+cu132; docs/INSTALL.md records torchaudio 2.11.1 beside torch 2.15.0;
  # either way the copy must import before the layer reports done), and refuse a missing donor rather
  # than leave that ComfyUI unable to start. A newer ComfyUI only
  # gets a warning when torchaudio is missing. A torchaudio that is installed
  # but does not import is never treated as missing: Transformers imports an
  # installed torchaudio, so the helper stops with the repair instead.
  local PY="$HOME/monarch-env/bin/python"
  local P="$HOME/monarch-env/bin/pip"
  local SP CONSTRAINT_DIR TORCH_CONSTRAINT TORCH_DIST_VERSION
  SP="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  # Install xFuser's declared dependencies (distvae, peft, av and others) while
  # a constraint holds pip to the installed torch distribution version. Do not
  # use --no-deps here: xFuser adds required runtime distributions.
  # Runtime torch.__version__ can include a CUDA suffix absent from pip's
  # distribution metadata. Probe before any Comfy dependency resolution and
  # refuse missing metadata; never guess a version or remove the constraint.
  if ! TORCH_DIST_VERSION="$("$PY" -c 'from importlib.metadata import version; print(version("torch"))')" || [ -z "$TORCH_DIST_VERSION" ]; then
    echo "FAIL: cannot read installed torch distribution metadata; repair the dedicated bootstrap environment before installing ComfyUI dependencies" >&2
    return 1
  fi
  # finish removes the folder however this shell ends: a failed install stops
  # the script under set -e before the rm below. Where that rm fails the run
  # goes on, and finish tries once more and names a folder that stayed.
  CLEANUP_DIR="$(mktemp -d)"
  CONSTRAINT_DIR="$CLEANUP_DIR"
  TORCH_CONSTRAINT="$CONSTRAINT_DIR/torch-constraint.txt"
  printf 'torch==%s\n' "$TORCH_DIST_VERSION" > "$TORCH_CONSTRAINT"
  "$P" install -q --constraint "$TORCH_CONSTRAINT" -r "$HOME/ComfyUI/requirements.txt"
  "$P" install -q --constraint "$TORCH_CONSTRAINT" diffusers==0.38.0 accelerate
  "$P" install -q --upgrade-strategy only-if-needed \
    --constraint "$TORCH_CONSTRAINT" "$XFUSER_PIN" yunchang==0.6.4
  if rm -rf -- "$CONSTRAINT_DIR" 2>/dev/null; then CLEANUP_DIR=""; fi
  "$P" install -q --no-deps torchvision --index-url https://download.pytorch.org/whl/cu132
  local NEEDS_TORCHAUDIO=0
  if grep -Eiq '^[[:space:]]*torchaudio([^A-Za-z0-9_.-]|$)' "$HOME/ComfyUI/requirements.txt"; then
    NEEDS_TORCHAUDIO=1
  elif "$PY" -c 'import re,sys
try: text = open(sys.argv[1], encoding="utf-8").read()
except OSError: sys.exit(1)
m = re.search(r"__version__\s*=\s*[\x27\x22](\d+)\.(\d+)", text)
sys.exit(0 if m and (int(m[1]), int(m[2])) < (0, 38) else 1)' "$HOME/ComfyUI/comfyui_version.py"; then
    NEEDS_TORCHAUDIO=1
  fi
  local AUDIO
  AUDIO="$(torchaudio_state "$PY")"
  if [ "$AUDIO" = unknown ]; then
    echo "FAIL: the torchaudio check did not run in ~/monarch-env; repair that interpreter first" >&2
    return 1
  fi
  if [ "${AUDIO%% *}" = broken ]; then
    # Read the state word, the installed version and the import error class.
    # shellcheck disable=SC2086
    set -- $AUDIO
    if [ "$NEEDS_TORCHAUDIO" = 0 ] || [ -z "$TORCHAUDIO_DONOR" ]; then
      local AUDIO_NAME="torchaudio $2"
      [ "$2" != unknown ] || AUDIO_NAME="a torchaudio package with no pip metadata"
      if [ "$3" = namespace ]; then
        echo "FAIL: $AUDIO_NAME imports only as a namespace. Check for a missing __init__.py." >&2
      else
        echo "FAIL: $AUDIO_NAME is installed but does not import ($3) against torch $TORCH_DIST_VERSION." >&2
        echo "      Transformers imports an installed torchaudio, so ComfyUI's import chain breaks." >&2
      fi
      echo "      Install a build that loads against torch $TORCH_DIST_VERSION." >&2
      echo "      To remove the broken build, use ~/monarch-env/bin/pip uninstall torchaudio only if pip manages it with a complete RECORD." >&2
      if [ "$NEEDS_TORCHAUDIO" = 1 ]; then
        echo "      This ComfyUI needs a replacement. You can supply one through DGXM_TORCHAUDIO_DONOR." >&2
      fi
      return 1
    fi
  fi
  if [ "$AUDIO" = absent ] && [ "$NEEDS_TORCHAUDIO" = 0 ]; then
    echo "WARNING: no working torchaudio; this ComfyUI does not list it (v0.38.0 and later need none), so the donor step is skipped" >&2 || true
  elif [ "$AUDIO" != working ]; then
    local DONOR_PY="$TORCHAUDIO_DONOR/bin/python"
    local DONOR_SP=""
    if [ -n "$TORCHAUDIO_DONOR" ] && [ -x "$DONOR_PY" ]; then
      DONOR_SP="$("$DONOR_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    fi
    if [ -n "$DONOR_SP" ] && [ -d "$DONOR_SP/torchaudio" ]; then
      # This is a directory copy, not a wheel installation. Restrict the
      # change to torchaudio and its records, even if pip also owns torio.
      if ! "$PY" -I -S -c '# torchaudio copy paths
import csv, os, re, shutil, stat, sys, tempfile
from email.parser import Parser
from pathlib import Path


def note(message):
    try:
        os.write(2, (message + "\n").encode())
    except OSError:
        pass


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inspect_tree(path):
    # A directory link can hide a second link. Even a working relative
    # link can break at the destination. Support ordinary trees only.
    mode = path.lstat().st_mode
    require(stat.S_ISDIR(mode), "linked or overlapping package paths")
    for child in path.iterdir():
        mode = child.lstat().st_mode
        if stat.S_ISDIR(mode):
            inspect_tree(child)
        else:
            require(stat.S_ISREG(mode), "linked, special or overlapping package paths")


def packages(site):
    entries = []
    for path in site.iterdir():
        if path.name == "torchaudio":
            inspect_tree(path)
        elif path.match("torchaudio-*.dist-info"):
            inspect_tree(path)
            text = (path / "METADATA").read_text(encoding="utf-8")
            headers = Parser().parsestr(text, headersonly=True)
            names, versions = headers.get_all("Name", []), headers.get_all("Version", [])
            require(not headers.defects and len(names) == len(versions) == 1
                    and names[0].lower() == "torchaudio" and re.fullmatch(r"[0-9][A-Za-z0-9.+!_]*", versions[0])
                    and path.name == "torchaudio-" + versions[0] + ".dist-info", "invalid torchaudio metadata")
        else:
            continue
        entries.append(path)
    return entries


def limit_record(stage, info):
    record = stage / info / "RECORD"
    if not record.exists():
        return
    kept, seen = [], set()
    with record.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, strict=True):
            require(len(row) == 3, "invalid RECORD row")
            name, digest, size = row
            parts = name.split("/")
            require(not any(part in ("", ".", "..") for part in parts)
                    and not any(ch in name for ch in "\\\0\r\n") and name not in seen
                    and (not size or re.fullmatch(r"[0-9]+", size))
                    and (not digest or re.fullmatch(r"[A-Za-z0-9_]+=[A-Za-z0-9_-]+", digest)),
                    "invalid RECORD path or fields")
            seen.add(name)
            if parts[0] in ("torchaudio", info):
                require((stage / name).is_file(), "missing file named in RECORD")
                kept.append(row)
    require(info + "/RECORD" in seen, "missing RECORD entry")
    if len(kept) < len(seen):
        with record.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(kept)
        note("NOTE: omitted RECORD entries outside the torchaudio copy")


def identity(path):
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return None
    return entry.st_dev, entry.st_ino


def restore(plan):
    # A rename may have completed even if it raised. Undo installations
    # before restoring displaced directories with the same names.
    for original, current, expected in reversed(plan):
        found = identity(original)
        if found == expected:
            continue
        require(found is None and identity(current) == expected, "uncertain directory identity")
        current.rename(original)
    require(all(identity(path) == expected for path, _, expected in plan), "incomplete restoration")


def replace(source, target, donor):
    require(source.is_absolute() and target.is_absolute(), "expected absolute package paths")
    source, target = source.resolve(strict=True), target.resolve(strict=True)
    require(not source.is_relative_to(target) and not target.is_relative_to(source)
            and not donor.absolute().is_relative_to(target) and not donor.resolve().is_relative_to(target),
            "overlapping donor and target")
    incoming, outgoing = packages(source), packages(target)
    require(source / "torchaudio" in incoming and len(incoming) <= 2, "ambiguous donor package")
    require((source / "torchaudio" / "__init__.py").is_file(),
            "donor torchaudio needs a regular __init__.py")
    stage = Path(tempfile.mkdtemp(dir=target, prefix=".audio-"))
    clean = True
    try:
        for path in incoming:
            shutil.copytree(path, stage / path.name)
        for path in incoming:
            if path.name != "torchaudio":
                limit_record(stage, path.name)
        saved = stage / "previous"
        saved.mkdir()
        # Prepare every move and its identity before touching the old copy.
        moves = [(path, saved / path.name) for path in outgoing]
        moves += [(stage / path.name, target / path.name) for path in incoming]
        plan = [(old, new, identity(old)) for old, new in moves]
        require(all(key is not None for _, _, key in plan), "missing directory before replacement")
        clean = False
        try:
            for old, new, _ in plan:
                old.rename(new)
            require(all(identity(path) == key for _, path, key in plan), "incomplete replacement")
        except BaseException:
            try:
                restore(plan)
                clean = True
            except BaseException as error:
                note("WARNING: could not restore torchaudio: " + repr(error))
            raise
        clean = True
    finally:
        if not clean:
            note("WARNING: recover torchaudio from the remaining staging folder " + str(stage))
        else:
            # Preserve an earlier failure. After commit even an interrupted
            # cleanup must leave the installed directories where they are.
            failed = sys.exc_info()[0] is not None
            try:
                shutil.rmtree(stage)
            except BaseException as error:
                note("WARNING: check torchaudio staging folder " + str(stage) + ": " + repr(error))
                if not failed and not isinstance(error, OSError):
                    raise
    if len(incoming) == 1:
        note("NOTE: the donor has no torchaudio package record (dist-info), so pip will not list the copy")


try:
    replace(*map(Path, sys.argv[1:]))
except (OSError, ValueError, csv.Error, RuntimeError, KeyboardInterrupt, MemoryError) as exc:
    note("FAIL: torchaudio replacement or cleanup failed: " + repr(exc))
    sys.exit(1)
' "$DONOR_SP" "$SP" "$TORCHAUDIO_DONOR"; then
        echo "FAIL: check DGXM_TORCHAUDIO_DONOR for a separate, readable torchaudio package." >&2
        return 1
      fi
      echo "torchaudio copied from $TORCHAUDIO_DONOR"
      AUDIO="$(torchaudio_state "$PY")"
      if [ "$AUDIO" != working ]; then
        echo "FAIL: torchaudio from DGXM_TORCHAUDIO_DONOR does not import after the copy ($AUDIO);" >&2
        echo "      choose a donor whose torchaudio loads against torch $TORCH_DIST_VERSION" >&2
        return 1
      fi
      # The closing note must not tell the reader to remove this copy.
      COPIED="torchaudio"
    else
      echo "FAIL: no working torchaudio, and this ComfyUI lists it in requirements.txt or imports it at startup" >&2
      echo "      set DGXM_TORCHAUDIO_DONOR to a venv whose torchaudio loads against" >&2
      echo "      torch $TORCH_DIST_VERSION (docs/INSTALL.md records 2.11.1 beside torch 2.15.0)" >&2
      return 1
    fi
  fi
  echo "comfy layer done on $(hostname)"
}

torchaudio_state() {
  # Print `working`, `absent`, `broken <version> <reason>` (the import
  # failed or found only a namespace), or `unknown` when the check
  # itself could not run. pip's metadata gives only the version: a leftover
  # dist-info with no module is absent. Only the last line counts, in case an
  # import writes to stdout.
  { "$1" -c 'import importlib.metadata as md, importlib.util as iu

def broken(reason):
    try:
        version = md.version("torchaudio")
    except md.PackageNotFoundError:
        version = "unknown"
    print(f"broken {version} {reason}")

try:
    import torchaudio
except Exception as exc:
    if iu.find_spec("torchaudio") is None:
        print("absent")
    else:
        broken(type(exc).__name__)
else:
    if getattr(torchaudio, "__file__", None) is None:
        broken("namespace")
    else:
        print("working")' 2>/dev/null || echo unknown; } | tail -n 1
}

WANT_COMFY=0
WANT_WORKER=0
for a in "$@"; do
  case "$a" in
    --comfy) WANT_COMFY=1 ;;
    --worker) WANT_WORKER=1 ;;
    *) echo "FAIL: unknown argument: $a (the options are --comfy and --worker)" >&2; exit 2 ;;
  esac
done

if [ "$WANT_WORKER" = 1 ]; then
  if [ -z "$SIB" ]; then
    echo "FAIL: --worker needs DGXM_SIBLING=<other box's fabric IP>" >&2
    exit 1
  fi
  PY_CHECK="${HOME}/monarch-env/bin/python"
  [ -x "$PY_CHECK" ] || PY_CHECK=python3
  if ! "$PY_CHECK" -c \
    'import ipaddress,sys; ip=ipaddress.ip_address(sys.argv[1]); ip=getattr(ip,"ipv4_mapped",None) or ip; sys.exit(ip.is_unspecified or ip.is_multicast)' \
    "$SIB"; then
    echo "FAIL: DGXM_SIBLING must be the other box's fabric IP address, not a hostname; unspecified and multicast addresses are refused" >&2
    exit 1
  fi
fi

trap finish EXIT
setup_base
if [ "$WANT_COMFY" = 1 ]; then
  setup_comfy_layer
fi

if [ "$WANT_WORKER" = 1 ]; then
  SSH_ARGS=(-o BatchMode=yes)
  [ -n "$KEY" ] && SSH_ARGS+=(-i "$KEY")
  # Send the program over stdin and quote each value with bash's %q, so no
  # env-provided path lands in the remote command line, where a quote or
  # newline would become code.
  {
    printf '%s\n' 'set -euo pipefail'
    printf 'MONARCH_PIN=%q\n' "$MONARCH_PIN"
    printf 'XFUSER_PIN=%q\n' "$XFUSER_PIN"
    printf 'TORCHAUDIO_DONOR=%q\n' "$TORCHAUDIO_DONOR"
    printf 'WANT_COMFY=%q\n' "$WANT_COMFY"
    printf '%s\n' 'TORCH_WAS=""' 'TORCH_IS=""' 'COPIED=""' 'CLEANUP_DIR=""'
    declare -f finish torch_note torch_companions setup_base setup_comfy_layer torchaudio_state
    printf '%s\n' 'trap finish EXIT' 'setup_base' \
      "if [ \"\$WANT_COMFY\" = 1 ]; then setup_comfy_layer; fi"
  } | ssh "${SSH_ARGS[@]}" -- "$SIB" bash -s
fi
