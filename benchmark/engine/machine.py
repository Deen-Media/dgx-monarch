"""What this machine says about itself. Everything here only reads."""
from __future__ import annotations

import glob
import importlib.metadata
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CAP_UNIT = "gb10-clock-cap.service"
CAP_MHZ = 2100.0  # the most the cap allows
GIB = 1 << 30
PACKAGES = ("torch", "triton", "numpy", "sageattention", "torchmonarch")
SAGE_COMMIT_FILE = "sageattention-commit.txt"  # written by env/make_env.sh


@dataclass(frozen=True)
class CapState:
    """The clock cap service: is it active, and is it meant for this machine?

    ``problem`` says why neither is known. Then nothing may start, in any role.
    """

    meant_for_this_machine: bool
    active: bool
    problem: str | None = None


def _output(command: list[str], timeout_s: float = 20.0) -> str | None:
    """Return what a command prints, or None if it fails or hangs.

    ``subprocess.run`` waits without a limit for a command it has killed. One that is
    stuck in the GPU driver never ends, so here it is left behind.
    """
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None
    try:
        shown, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        if process.stdout is not None:
            process.stdout.close()
        return None
    return shown if process.returncode == 0 else None


def memory() -> dict[str, int]:
    """Return MemTotal and MemAvailable in bytes."""
    found = {}
    with open("/proc/meminfo", encoding="ascii") as lines:
        for line in lines:
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                found[name] = int(rest.split()[0]) * 1024
    return found


def cap_state() -> CapState:
    """Read the clock cap service. It is never started, stopped or changed from here."""
    shown = _output(["systemctl", "show", CAP_UNIT, "-p", "LoadState", "-p", "ActiveState"])
    if shown is None:
        return CapState(False, False, "systemctl does not answer")
    values = dict(line.split("=", 1) for line in shown.splitlines() if "=" in line)
    state = values.get("LoadState", "missing")
    if state == "not-found":
        return CapState(False, False)
    if state != "loaded":
        return CapState(False, False, f"its load state is {state}")
    unit = _output(["systemctl", "cat", CAP_UNIT])
    if not unit:
        return CapState(False, False, "its unit file cannot be read")
    return CapState(unit_names_host(unit, socket.gethostname()), values.get("ActiveState") == "active")


def unit_names_host(unit: str, host: str) -> bool:
    """Return whether a unit file is meant for ``host``; one without a host condition is meant for all."""
    hosts = [line.partition("=")[2].strip() for line in unit.splitlines() if line.startswith("ConditionHost=")]
    return not hosts or host in hosts


def gpu_programs() -> tuple[str, ...] | None:
    """Return "pid name" of every compute program on the GPU, or None if the driver does not answer."""
    shown = _output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    if shown is None:
        return None
    rows = [line.split(",", 1) for line in shown.splitlines() if line.strip()]
    return tuple(f"{row[0].strip()} {os.path.basename(row[-1].strip())}" for row in rows)


def gpu_now() -> dict[str, float | None]:
    """Return temperature, clock, power and load of the GPU; None where the driver gives no number."""
    names = {"temperature.gpu": "gpu_c", "clocks.sm": "gpu_mhz", "power.draw": "gpu_w", "utilization.gpu": "gpu_load"}
    shown = _output(["nvidia-smi", f"--query-gpu={','.join(names)}", "--format=csv,noheader,nounits"])
    fields = shown.splitlines()[0].split(",") if shown else []
    fields += [""] * (len(names) - len(fields))
    return {name: _number(field) for name, field in zip(names.values(), fields, strict=False)}


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def temperatures() -> dict[str, float]:
    """Return the warmest thermal zone and the drive's own sensor in degrees Celsius, where they exist."""
    found: dict[str, float] = {}
    zones = [_milli(path) for path in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    known = [zone for zone in zones if zone is not None]
    if known:
        found["zone_max_c"] = max(known)
    for name in glob.glob("/sys/class/hwmon/hwmon*/name"):
        folder = Path(name).parent
        try:
            kind = Path(name).read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            continue
        if kind == "nvme":
            drive = _milli(str(folder / "temp1_input"))
            if drive is not None:
                found["drive_c"] = max(drive, found.get("drive_c", drive))
    return found


def _milli(path: str) -> float | None:
    try:
        return int(Path(path).read_text(encoding="ascii")) / 1000
    except (OSError, ValueError):
        return None


def rail_bytes() -> dict[str, int]:
    """Return the bytes each network adapter has sent and received since it was started."""
    found = {}
    for port in sorted(glob.glob("/sys/class/infiniband/*/ports/1/counters")):
        adapter = port.split("/")[4]
        for way in ("xmit", "rcv"):
            try:
                found[f"{adapter}.{way}"] = int(Path(port, f"port_{way}_data").read_text(encoding="ascii")) * 4
            except (OSError, ValueError):
                continue
    return found


def sage_commit() -> str | None:
    """Return the commit SageAttention was built from, as ``make_env.sh`` wrote it down, or None."""
    try:
        text = Path(sys.prefix, SAGE_COMMIT_FILE).read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return None
    return text if len(text) == 40 and set(text) <= set("0123456789abcdef") else None


def versions() -> dict[str, str]:
    """Return the versions that can change a result."""
    found = {"python": platform.python_version(), "kernel": platform.release()}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "absent"
    found["sageattention_commit"] = sage_commit() or "not recorded"
    driver = _output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    found["driver"] = driver.strip() if driver else "unknown"
    return found


def git_state() -> dict[str, object]:
    """Return the commit of this code and how many files differ from it."""
    root = str(Path(__file__).resolve().parents[2])
    commit = _output(["git", "-C", root, "rev-parse", "HEAD"])
    changed = _output(["git", "-C", root, "status", "--porcelain"])
    return {"commit": commit.strip() if commit else None,
            "changed_files": len(changed.splitlines()) if changed is not None else None}
