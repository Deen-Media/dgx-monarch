"""Identify the process holding a worker's listener, its generation and its id.

A LISTEN row alone does not show whether a worker restarted. Hash the boot ID,
owner PID and process start time into a short generation token that changes
with listener ownership without disclosing host identity.

The same line carries the id that process serves (``proc_id``) and the
torchmonarch version it imported (``monarch``), read from its actor ledger
loop record. The driver runs this probe on every host before every attach,
dials only that id, and refuses a loop on another torchmonarch, so the
reading gates the attach (``worker_proc_id.py``); doctor fails a listening
loop without an id, and one whose running version differs from the pin.

Read procfs, the generation marker, the actor ledger and ``systemctl --user
show`` fields passively; never open the worker's protocol socket.
"""
from __future__ import annotations

import subprocess
from collections.abc import Mapping
from typing import Any

from .. import worker_proc_id
from ..config import ClusterConfig, HostConfig
from .actor_ledger import HEARTBEAT_S, LEDGER_REL, LEDGER_VERSION, TRACKER_TICK_S
from .lifecycle_generation import GENERATION_FORMAT, GENERATION_MARKER_REL
from .probe_certainty import FAIL, OK, UNOBSERVED, WARN
from .worker_health import _UNIT_NAME, _proc_listener_target

GEN_FIELD = "listener_gen"
LINE_PREFIX = GEN_FIELD + "="
ENTRY = "docs/TROUBLESHOOTING.md #101"
NAME_SUFFIX = "listener generation"
# A loop's tracker writes its record within a tick of any change and at least once
# a heartbeat (actor_ledger), so a loop younger than both may not be named in it
# yet: doctor read one unpublished 25 s after `dgxm restart`, and published 21 s later.
FRESH_LOOP_S = HEARTBEAT_S + TRACKER_TICK_S

_BODY = '''
import hashlib as _gh, json as _gj, os as _go, pathlib as _gp, re as _gr, subprocess as _gs

def _gen_owner(proc_path, endpoint):
    inodes = set()
    for _row in _gp.Path(proc_path).read_text().splitlines()[1:]:
        _parts = _row.split()
        if len(_parts) > 9 and _parts[1] == endpoint and _parts[3] == "0A":
            inodes.add(_parts[9])
    if not inodes:
        return ""
    for _entry in _gp.Path("/proc").iterdir():
        if not _entry.name.isdigit():
            continue
        try:
            _items = list((_entry / "fd").iterdir())
        except OSError:
            continue
        _owned = set()
        for _item in _items:
            try:
                _link = _go.readlink(_item)
            except OSError:
                continue
            if _link.startswith("socket:["):
                _owned.add(_link[8:-1])
        if inodes & _owned:
            return _entry.name
    return None

def _gen_unit():
    try:
        _row = _gs.run(
            ["systemctl", "--user", "show", _gen_unit_name, "--no-pager",
             "--property=NRestarts", "--property=ExecMainStartTimestamp",
             "--property=ActiveState"],
            capture_output=True, text=True, timeout=5)
    except Exception:
        return "unknown", "unknown", "unknown"
    if _row.returncode:  # no answer; a manager that answers exits 0 for a unit it does not know too
        return "unknown", "unknown", "unknown"
    _fields = {}
    for _entry in _row.stdout.splitlines():
        _key, _sep, _value = _entry.partition("=")
        if _sep:
            _fields[_key] = "_".join(_value.split()) or "none"
    return (_fields.get("ActiveState", "unknown"),
            _fields.get("NRestarts", "unknown"),
            _fields.get("ExecMainStartTimestamp", "unknown"))

def _gen_marker(identity):
    try:
        _lines = (_gp.Path.home() / _gen_marker_rel).read_text().splitlines()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unreadable"
    if len(_lines) != 4 or _lines[0] != _gen_marker_format:
        return "malformed"
    return "match" if _lines[3] == identity else "stale"

def _gen_proc_id(pid, born, boot):
    try:
        _raw = _gj.loads((_gp.Path.home() / _gen_ledger_rel).read_text())
    except FileNotFoundError:
        return "unpublished", "unpublished"
    except (OSError, ValueError):
        return "unreadable", "unreadable"
    _loop = _raw.get("loop") if isinstance(_raw, dict) else None
    if not isinstance(_loop, dict) or _raw.get("version") != _gen_ledger_version:
        return "unpublished", "unpublished"
    if str(_raw.get("boot_id", "")) != boot:
        return "other_boot", "other_boot"
    if str(_loop.get("pid")) != pid or str(_loop.get("starttime")) != born:
        return "unpublished", "unpublished"
    _value, _monarch = _loop.get("proc_id"), _loop.get("monarch")
    if _monarch is None:
        _monarch = "absent"
    elif not (isinstance(_monarch, str) and _gr.fullmatch("[0-9][0-9A-Za-z.+!_-]{0,63}", _monarch)):
        _monarch = "malformed"
    if _value is None:
        return "bare", _monarch
    if isinstance(_value, str) and _gr.fullmatch("[0-9a-f]{16}", _value):
        return _value, _monarch
    return "malformed", _monarch

def _gen_report():
    _pid = _gen_owner(_gen_proc, _gen_endpoint)
    _state, _restarts, _started = _gen_unit()
    _tail = f"unit_state={_state} unit_restarts={_restarts} unit_started={_started}"
    if _pid == "":
        return (f"{_gen_prefix}none loop_pid=none age_s=none listening=false {_tail} "
                "marker=none proc_id=none monarch=none")
    if _pid is None:
        return (f"{_gen_prefix}unknown loop_pid=unknown age_s=unknown listening=true {_tail} "
                "marker=unknown proc_id=unknown monarch=unknown")
    _born = (_gp.Path("/proc") / _pid / "stat").read_text().rsplit(") ", 1)[1].split()[19]
    _boot = _gp.Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    _up = float(_gp.Path("/proc/uptime").read_text().split()[0])
    _age = _up - int(_born) / _go.sysconf("SC_CLK_TCK")
    _gen = _gh.sha256(f"{_boot}|{_pid}|{_born}".encode()).hexdigest()[:12]
    _proc_id, _monarch = _gen_proc_id(_pid, _born, _boot)
    return (f"{_gen_prefix}{_gen} loop_pid={_pid} age_s={_age:.0f} listening=true "
            f"{_tail} marker={_gen_marker(_pid + ':' + _born)} "
            f"proc_id={_proc_id} monarch={_monarch}")

try:
    print(_gen_report())
except Exception as _exc:
    print(f"{_gen_prefix}unknown error={type(_exc).__name__}")
'''


def probe_source(address: str) -> str:
    """The stdlib-only snippet one host runs, with its endpoint set in the header."""
    proc_path, endpoint = _proc_listener_target(address)
    header = (
        f"_gen_proc = {proc_path!r}\n"
        f"_gen_endpoint = {endpoint!r}\n"
        f"_gen_prefix = {LINE_PREFIX!r}\n"
        f"_gen_unit_name = {_UNIT_NAME!r}\n"
        f"_gen_marker_rel = {GENERATION_MARKER_REL!r}\n"
        f"_gen_marker_format = {GENERATION_FORMAT!r}\n"
        f"_gen_ledger_rel = {LEDGER_REL!r}\n"
        f"_gen_ledger_version = {LEDGER_VERSION!r}\n"
    )
    return header + _BODY


def parse(text: str) -> dict[str, str]:
    """Read the probe's line into fields; an empty dict means no line.

    The leading field is renamed to `gen`, which is what the attach trace and
    the doctor row both call it. The wire keeps the longer spelling so the
    prefix stays unique among the several lines one host script prints.
    """
    if not text.startswith(LINE_PREFIX):
        return {}
    fields: dict[str, str] = {}
    for part in text.split():
        key, separator, value = part.partition("=")
        if separator and key:
            fields.setdefault("gen" if key == GEN_FIELD else key, value)
    return fields


def select(lines: list[str]) -> dict[str, str]:
    """Pick this probe's line out of the several a per-host script prints."""
    for text in lines:
        if text.startswith(LINE_PREFIX):
            return parse(text)
    return {}


def probe(
    config: ClusterConfig,
    host: HostConfig,
    *,
    runner: Any,
    timeout: float = 3.0,
) -> dict[str, str]:
    """Probe one host; return transport and execution faults as result fields.

    Attach recovery calls this probe, so an unreachable host must add only a
    bounded wait and must not raise another error.
    """
    from .lifecycle import _pybin_shell

    script = (f"{_pybin_shell(config.python_bin)}\n\"$PYBIN\" - <<'DGXMGEN'\n"
              f"{probe_source(host.address)}\nDGXMGEN\n")
    try:
        result = runner(config, host, script, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"gen": "unknown", "error": type(exc).__name__}
    if result.returncode != 0:
        return {"gen": "unknown", "error": f"exit_{result.returncode}"}
    fields = select(result.stdout.splitlines())
    return fields or {"gen": "unknown", "error": "no_line"}


def fleet(config: ClusterConfig, *, runner: Any,
          timeout: float = 3.0) -> dict[str, dict[str, str]]:
    """One generation reading per configured loop, keyed by worker address."""
    return {host.address: probe(config, host, runner=runner, timeout=timeout)
            for host in config.hosts}


def unobserved_row(host_name: str,
                   reason: str) -> tuple[str, str, str, str, bool]:
    """Build the generation row for a failed or unanswered host check.

    Include failed hosts so doctor reports their unknown generation explicitly.
    Reuse the probe's fault fields for ``doctor_row``.
    """
    return doctor_row(host_name, {"gen": "unknown", "error": reason})


def doctor_row(host_name: str,
               fields: Mapping[str, str]) -> tuple[str, str, str, str, bool]:
    """Return (status, name, detail, reason, critical) for listener generation.

    The row identifies the listener, its age, the id it serves and the
    torchmonarch version the running loop imported, as against the version
    on disk that the env row reads. It fails a listening loop whose record
    definitely publishes no id, or a version other than this checkout's pin,
    because the driver refuses to attach to it; an unread id or version stays
    an unobserved warning. The Worker service row already fails when the loop
    is not listening.
    """
    name = f"{host_name} {NAME_SUFFIX}"
    generation = str(fields.get("gen", ""))
    if not fields or generation in ("", "unknown"):
        silent = ("a process holds the worker port, but this account cannot read which one"
                  if fields.get("listening") == "true" else "the probe printed no reading")
        reason = str(fields.get("error", silent))
        return (WARN, name,
                f"unobserved: {reason}; the live listener generation is unknown "
                f"({ENTRY})", UNOBSERVED, False)
    if generation == "none":
        return (WARN, name,
                f"no process holds the worker LISTEN socket ({ENTRY})", "", False)
    proc_id = str(fields.get(worker_proc_id.FIELD, worker_proc_id.UNKNOWN))
    monarch = str(fields.get(worker_proc_id.MONARCH_FIELD, worker_proc_id.UNKNOWN))
    detail = (
        f"gen={generation} pid={fields.get('loop_pid', 'unknown')} "
        f"age_s={fields.get('age_s', 'unknown')} "
        f"restarts={fields.get('unit_restarts', 'unknown')} "
        f"started={fields.get('unit_started', 'unknown')} "
        f"marker={fields.get('marker', 'unknown')} proc_id={proc_id} "
        f"running torchmonarch={monarch}"
    )
    if worker_proc_id.is_value(proc_id):
        from .. import TORCHMONARCH_PIN  # read now: the pin this checkout's driver admits

        skew = worker_proc_id.version_problem(monarch, TORCHMONARCH_PIN)
        if skew is None:
            return OK, name, detail, "", False
        reason, remedy = skew
        detail = (f"{detail}; {reason}, so the driver refuses to attach: {remedy} "
                  f"({worker_proc_id.VERSION_ENTRY})")
        if worker_proc_id.version_definite(monarch):
            return FAIL, name, detail, "", False
        return WARN, name, detail, UNOBSERVED, False
    age = _age_s(fields)
    if (proc_id in (worker_proc_id.UNPUBLISHED, worker_proc_id.OTHER_BOOT)
            and age is not None and age < FRESH_LOOP_S):
        return WARN, name, (
            f"{detail}; this loop started {age:.0f} s ago and its record does not name it "
            f"yet, which it does within about {FRESH_LOOP_S:.0f} s of its start; a render "
            f"before then is refused and reads the id again. Re-run doctor in a minute "
            f"({worker_proc_id.ENTRY})"), "", False
    reason, remedy = worker_proc_id.problem(fields)
    detail = (f"{detail}; {reason}, so the driver refuses to attach: {remedy} "
              f"({worker_proc_id.ENTRY})")
    if proc_id in worker_proc_id.DEFINITE:
        return FAIL, name, detail, "", False
    return WARN, name, detail, UNOBSERVED, False


def _age_s(fields: Mapping[str, str]) -> float | None:
    """The listening loop's age in seconds, or None when the probe did not read one."""
    try:
        age = float(str(fields.get("age_s", "")))
    except ValueError:
        return None
    return age if age >= 0 else None
