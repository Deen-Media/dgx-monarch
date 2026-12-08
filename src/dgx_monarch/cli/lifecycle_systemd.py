"""Canonical legacy systemd unit rendering and ownership evidence."""

from __future__ import annotations

import re
import shlex
from collections.abc import Collection, Sequence
from pathlib import Path

from ..config import ClusterConfig, HostConfig
from ..runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX
from .lifecycle_generation import invalidate_generation_shell, systemd_generation_invalidator
from .lifecycle_hardened import hardened_worker_unit
from .lifecycle_host import is_local, validated_ssh_identity
from .systemd_unit import quote as systemd_quote
from .systemd_unit import resolve_python
from .update_installation_remote import VENDOR_DROPIN_DIRS

UNIT_NAME = "dgxm-worker.service"
MANAGED_SRC_REL = ".local/share/dgx-monarch/src"
UNIT_OWNERSHIP_MARKER = "# dgxm-managed-unit-v1"
# The first line guided setup writes; remote source sync reads the same prefix.
SETUP_UNIT_MARKER = "# dgxm-setup-token=s-"


def package_src_dir() -> Path:
    """The checkout ``src`` directory used by a colocated Worker service."""
    return Path(__file__).resolve().parent.parent.parent


def unit_exec_args(config: ClusterConfig, host: HostConfig) -> str:
    """Quote the unit's ExecStart arguments; this needs no locality answer."""
    from ..monarch_launch import worker_policy_args

    python_uses_home = config.python_bin == "~" or config.python_bin.startswith("~/")
    return " ".join([
        systemd_quote(resolve_python(config.python_bin),
                      preserve_home_specifier=python_uses_home),
        systemd_quote("-m"), systemd_quote("dgx_monarch.cli.worker_loop"),
        systemd_quote("--address"), systemd_quote(host.address),
        *(systemd_quote(arg) for arg in worker_policy_args(config, host)),
    ])


def validate_unit_arguments(config: ClusterConfig) -> None:
    """Validate unit install or removal arguments before contacting any host.

    Check Python paths and listener addresses for control characters and validate
    SSH names and users for all hosts before resolving or changing any host.
    """
    for host in config.hosts:
        unit_exec_args(config, host)
        validated_ssh_identity(host)


def systemd_worker_unit(
    config: ClusterConfig, host: HostConfig, *, marked: bool = True,
    managed_source: bool = False, update_token: str | None = None,
    site_packages: str | None = None, local: bool | None = None,
) -> str:
    """Render the exact unit this lifecycle installs for one host.

    ``local`` renders the colocated or the remote form without a locality
    lookup; left None, the lookup decides.
    """
    if update_token is not None:
        if re.fullmatch(r"u-[0-9a-f]{12}-[0-9a-f]{16}", update_token) is None:
            raise ValueError("invalid update token")
        if not managed_source or not marked:
            raise ValueError("update token requires a marked managed-source unit")
    if site_packages is not None:
        if not managed_source:
            raise ValueError("explicit dependency path requires managed source")
        return hardened_worker_unit(
            config, host, source=f"%h/{MANAGED_SRC_REL}", site_packages=site_packages,
            home="%h", user="%u", marked=marked, update_token=update_token,
        )
    if managed_source:
        local = False
    elif local is None:
        local = is_local(host)
    pythonpath = str(package_src_dir()) if local else f"%h/{MANAGED_SRC_REL}"
    exec_args = unit_exec_args(config, host)
    environment = systemd_quote(
        f"PYTHONPATH={pythonpath}", preserve_home_specifier=not local)
    bytecode_environment = " ".join((
        systemd_quote("PYTHONDONTWRITEBYTECODE=1"),
        systemd_quote(f"PYTHONPYCACHEPREFIX={SOURCE_ONLY_PYCACHE_PREFIX}"),
    ))
    marker = f"{UNIT_OWNERSHIP_MARKER}\n" if marked else ""
    if update_token is not None:
        marker = f"# dgxm-update-token={update_token}\n" + marker
    return f"""\
{marker}[Unit]
Description=dgx-monarch worker service
Wants=network-online.target
After=network-online.target

[Service]
{systemd_generation_invalidator()}
Environment={environment}
Environment={bytecode_environment}
ExecStart={exec_args}
UMask=0077
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
"""


# Scan dgxm-worker.service.d, the dash-prefix dgxm-.service.d and the shared
# service.d in user-owned search paths: a drop-in in any of them shapes the
# command systemd runs for the Worker, as the verified update also holds.
# Include XDG_RUNTIME_DIR: runtime overrides survive canonical unit
# replacement. Exclude /etc and /usr/lib, which this user-level lifecycle
# cannot manage; the manager's own DropInPaths answer covers those
# (``manager_unit_check_shell``). An unset XDG_RUNTIME_DIR falls back to an
# absent path.
_UNIT_SEARCH_DIRS = ("$HOME/.config/systemd/user", "$HOME/.local/share/systemd/user",
                     "${XDG_RUNTIME_DIR:-/nonexistent}/systemd/user")
DROPIN_DIRS = (f"{UNIT_NAME}.d", f"{UNIT_NAME.split('-', 1)[0]}-.service.d", "service.d")
_DROPIN_DIRS = DROPIN_DIRS
# The first words of a host script's refusal of the Worker unit or its overrides.
UNIT_REFUSALS = ("REFUSED_FOREIGN_UNIT", "REFUSED_FOREIGN_FRAGMENT", "REFUSED_FOREIGN_DROPIN")
MANAGER_VIEW_UNKNOWN = "UNKNOWN_MANAGER_VIEW"
MANAGER_VIEW_UNKNOWN_DETAIL = (
    "the systemd user manager did not answer (daemon-reload or show failed), so nothing "
    "is reported stopped or started; check the user manager on that host, then rerun"
)


def manager_unit_check_shell(*, refuse_dropins: bool) -> str:
    """Refuse when the user manager runs the Worker unit from another file, or with drop-ins.

    A redirected config folder can make systemd load a unit other than the
    one checked by path, and the manager also lists drop-ins in folders this
    lifecycle does not scan. A drop-in the distribution ships under
    ``/usr/lib`` or ``/usr/local/lib`` (``VENDOR_DROPIN_DIRS``, which the
    verified update and guided setup share) is no leftover of an install and
    cannot be removed by this account: it is noted, never refused. Expects
    ``UNIT`` set. A manager that does not answer, or whose answer names no
    load state (a working one always prints it, ``not-found`` included),
    fails closed as unknown.
    """
    vendor = "|".join(f"{folder}*" for folder in VENDOR_DROPIN_DIRS)
    dropins = """
DGXM_VIEW_FOREIGN=""
for DGXM_VIEW_PATH in $DGXM_VIEW_DROPINS; do
  case "$DGXM_VIEW_PATH" in
    """ + vendor + """) echo "NOTE_VENDOR_DROPIN $DGXM_VIEW_PATH";;
    *) DGXM_VIEW_FOREIGN="$DGXM_VIEW_FOREIGN $DGXM_VIEW_PATH";;
  esac
done
if [ -n "$DGXM_VIEW_FOREIGN" ]; then
  echo "REFUSED_FOREIGN_DROPIN$DGXM_VIEW_FOREIGN"
""" + dropin_owner_lines("DGXM_VIEW_FOREIGN") + """
  exit 1
fi""" if refuse_dropins else ""
    return f"""
if ! DGXM_VIEW=$(systemctl --user show {UNIT_NAME} --property=LoadState --property=FragmentPath --property=DropInPaths --no-pager 2>/dev/null); then
  echo {MANAGER_VIEW_UNKNOWN}
  exit 75
fi
DGXM_VIEW_LOAD=$(printf '%s\\n' "$DGXM_VIEW" | sed -n 's/^LoadState=//p')
if [ -z "$DGXM_VIEW_LOAD" ]; then
  echo {MANAGER_VIEW_UNKNOWN}
  exit 75
fi
DGXM_VIEW_FRAGMENT=$(printf '%s\\n' "$DGXM_VIEW" | sed -n 's/^FragmentPath=//p')
DGXM_VIEW_DROPINS=$(printf '%s\\n' "$DGXM_VIEW" | sed -n 's/^DropInPaths=//p')
if [ "$DGXM_VIEW_LOAD" = loaded ] && [ "$DGXM_VIEW_FRAGMENT" != "$UNIT" ]; then
  echo "REFUSED_FOREIGN_FRAGMENT $DGXM_VIEW_FRAGMENT"
  exit 1
fi{dropins}
"""


def dropin_owner_lines(variable: str) -> str:
    """Print ``DROPIN_NOT_OWNED <path>`` for each drop-in in ``$variable`` this account does not own.

    A path is home relative, or absolute outside home. The refusal then says
    who can remove each file: this account, with the command, or only the
    machine's administrator.
    """
    return f"""for DGXM_OWNER_PATH in ${variable}; do
  case "$DGXM_OWNER_PATH" in /*) DGXM_OWNER_ABS=$DGXM_OWNER_PATH;; *) DGXM_OWNER_ABS=$HOME/$DGXM_OWNER_PATH;; esac
  [ -O "$DGXM_OWNER_ABS" ] || echo "DROPIN_NOT_OWNED $DGXM_OWNER_PATH"
done"""


def dropin_removal(paths: Sequence[str], not_owned: Collection[str]) -> str:
    """Say who can remove each drop-in: this account, with the command, or only the administrator.

    A path is absolute, or home relative with or without a leading ``~/``.
    """
    def shown(path: str) -> str:
        return path if path.startswith("/") else f"~/{path.removeprefix('~/')}"

    def argument(path: str) -> str:
        return shlex.quote(path) if path.startswith("/") else f"~/{shlex.quote(path.removeprefix('~/'))}"

    yours = [path for path in paths if path not in not_owned]
    theirs = [path for path in paths if path in not_owned]
    steps = []
    if yours:
        steps.append("remove " + ("it" if len(yours) == 1 else "them") + " with: rm -- "
                     + " ".join(map(argument, yours)))
    if theirs:
        steps.append("only the machine's administrator can remove " + ", ".join(map(shown, theirs))
                     + ", which this account does not own")
    return "; ".join(steps) + ". Then run systemctl --user daemon-reload and rerun"


def unit_dropin_scan() -> str:
    """Build shell code that lists the unit's drop-in files in ``DGXM_DROPINS``.

    Drop-ins can replace ExecStart even when the unit body matches the canonical
    bytes. This lifecycle creates none, so every discovered file needs review.
    Ignore missing or empty directories. Report paths relative to home, or full
    paths for runtime drop-ins, to distinguish files across search directories.
    """
    candidates = " ".join(f'"{base}/{name}"'
                          for base in _UNIT_SEARCH_DIRS for name in _DROPIN_DIRS)
    return f"""
UNIT_DIR="{_UNIT_SEARCH_DIRS[0]}"
UNIT="$UNIT_DIR/{UNIT_NAME}"
DGXM_DROPINS=""
for DGXM_DROPIN_DIR in {candidates}; do
  [ -d "$DGXM_DROPIN_DIR" ] || continue
  for DGXM_DROPIN in "$DGXM_DROPIN_DIR"/*; do
    [ -e "$DGXM_DROPIN" ] || continue
    DGXM_DROPINS="$DGXM_DROPINS ${{DGXM_DROPIN#"$HOME"/}}"
  done
done
"""


def unit_ownership_probe(legacy_unit: str, *, allow_setup_token: bool = False) -> str:
    """Accept a non-symlink marked unit or an exact pre-marker unit.

    Pre-marker units must match the current renderer, with an optional trailing
    newline from the legacy heredoc writer. Older, unreproducible bodies do not
    establish ownership.

    ``allow_setup_token`` permits removal of a setup-managed unit. Installation
    must refuse it: replacing the body would drop the token used with the managed
    link to skip source sync, allowing a later sync to overwrite the release slot.
    """
    setup_verdict = "UNIT_OWNED\n" if allow_setup_token else "REFUSED_SETUP_UNIT\n  exit 1\n"
    # Check drop-ins even when the unit is absent: a later install activates
    # leftover overrides. Removal reports them but proceeds to remove the unit.
    dropin_verdict = "" if allow_setup_token else """
if [ -n "$DGXM_DROPINS" ]; then
  echo "REFUSED_FOREIGN_DROPIN$DGXM_DROPINS"
""" + dropin_owner_lines("DGXM_DROPINS") + """
  exit 1
fi
"""
    return f"""{unit_dropin_scan()}{dropin_verdict}
DGXM_UNIT_HEAD=""
DGXM_SETUP_UNIT=no
if [ -f "$UNIT" ] && [ ! -L "$UNIT" ]; then
  DGXM_UNIT_HEAD=$(head -n 1 -- "$UNIT")
  case "$DGXM_UNIT_HEAD" in {SETUP_UNIT_MARKER!r}*|'# dgxm-update-token=u-'*) DGXM_SETUP_UNIT=yes;; esac
fi
if [ -L "$UNIT" ]; then
  echo REFUSED_FOREIGN_UNIT
  exit 1
elif [ ! -e "$UNIT" ]; then
  echo UNIT_ABSENT
elif [ ! -f "$UNIT" ]; then
  echo REFUSED_FOREIGN_UNIT
  exit 1
elif [ "$DGXM_UNIT_HEAD" = {UNIT_OWNERSHIP_MARKER!r} ]; then
  echo UNIT_OWNED
elif [ "$DGXM_SETUP_UNIT" = yes ]; then
  echo {setup_verdict}elif cmp -s -- "$UNIT" - <<'DGXM_PRE_MARKER_UNIT'
{legacy_unit}DGXM_PRE_MARKER_UNIT
then
  echo UNIT_OWNED
elif cmp -s -- "$UNIT" - <<'DGXM_PRE_MARKER_UNIT'
{legacy_unit}
DGXM_PRE_MARKER_UNIT
then
  echo UNIT_OWNED
else
  echo REFUSED_FOREIGN_UNIT
  exit 1
fi
"""


def unit_refusal(stdout: str) -> str:
    """Name the cause the probe printed, so an operator reads more than FAILED."""
    for line in stdout.splitlines():
        if line.startswith("REFUSED_FOREIGN_FRAGMENT"):
            return (
                f"REFUSED_FOREIGN_FRAGMENT (systemd runs {UNIT_NAME} from "
                f"{line[len('REFUSED_FOREIGN_FRAGMENT'):].strip() or 'no file'}, not from the "
                "file this lifecycle manages; a redirected config folder or a copy in another "
                "unit folder does this. Remove or rename that file, run systemctl --user "
                "daemon-reload, then rerun)"
            )
        if line.startswith("REFUSED_FOREIGN_DROPIN"):
            names = line[len("REFUSED_FOREIGN_DROPIN"):].split()
            not_owned = {other[len("DROPIN_NOT_OWNED "):] for other in stdout.splitlines()
                         if other.startswith("DROPIN_NOT_OWNED ")}
            return (
                f"REFUSED_FOREIGN_DROPIN (systemd reads these drop-ins for "
                f"{UNIT_NAME} and this lifecycle wrote none of them: "
                + ", ".join(name if name.startswith("/") else f"~/{name}" for name in names)
                + ". A drop-in can replace ExecStart, so the unit body alone proves nothing "
                "about the command systemd runs. " + dropin_removal(names, not_owned) + ")"
            )
    if "REFUSED_SETUP_UNIT" in stdout:
        return (
            "REFUSED_SETUP_UNIT (setup or verified update wrote this unit; publishing the "
            "canonical body would drop the token its source link needs. Run "
            "`dgxm uninstall`, then remove the managed source link it leaves "
            "behind, before you rerun either installer)"
        )
    return (
        f"REFUSED_FOREIGN_UNIT (the existing unit ~/.config/systemd/user/{UNIT_NAME}, or a link "
        "at that path, is not this lifecycle's canonical unit; no source, generation, service, or "
        "unit change)"
    )


def unit_publish_script(unit: str) -> str:
    """Publish the reviewed unit by replacing its path, never its symlink target."""
    return f"""
UNIT_DIR="$HOME/.config/systemd/user"
UNIT="$UNIT_DIR/{UNIT_NAME}"
mkdir -p -- "$UNIT_DIR"
UNIT_TMP=$(mktemp "$UNIT_DIR/.{UNIT_NAME}.tmp.XXXXXX") || exit 1
trap 'rm -f -- "$UNIT_TMP"' EXIT
chmod 0600 -- "$UNIT_TMP"
cat > "$UNIT_TMP" <<'UNIT'
{unit}UNIT
mv -T -- "$UNIT_TMP" "$UNIT"
"""


def unit_remove_script(legacy_unit: str) -> str:
    """Prove ownership, then disable and remove the unit and read the removal back."""
    return f"""
set -u
{unit_ownership_probe(legacy_unit, allow_setup_token=True)}
if [ -f "$UNIT" ]; then
{invalidate_generation_shell()}
  systemctl --user disable --now {UNIT_NAME} || exit 1
  rm -f -- "$UNIT" || exit 1
  systemctl --user daemon-reload || exit 1
fi
if [ -e "$UNIT" ] || systemctl --user is-active --quiet {UNIT_NAME}; then
  echo FAILED_STILL_PRESENT
  exit 1
fi
if [ -n "$DGXM_DROPINS" ]; then
  echo "LEFT_DROPIN$DGXM_DROPINS"
fi
echo DONE
"""


def unit_removal_leftovers(stdout: str) -> str:
    """Return the drop-in paths left after unit removal, or an empty string.

    A later unit install would activate these overrides again, so report each path
    to the operator.
    """
    for line in stdout.splitlines():
        if line.startswith("LEFT_DROPIN"):
            names = line[len("LEFT_DROPIN"):].split()
            if names:
                return (f"systemd still reads these drop-ins for {UNIT_NAME}: "
                        + ", ".join(names)
                        + "; remove those before the next install, which refuses "
                          "a drop-in it did not write")
    return ""
